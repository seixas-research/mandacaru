//! A quantum problem on a Z2-tapered register: the Hamiltonian, the pool, the reference and the
//! basis reduced together by one [`Taper`], and the state-vector route back to the fermionic
//! register that the density matrices read.
use super::{
    algebra::{choose, CrystalMomentum, CrystalPointSymmetry, Generator, SectorLabels, Term},
    amplitude::Scalar,
    pools::{self, label_conserves_momentum, label_conserves_point_symmetry},
    properties::{self, Rdms, SpatialRdms},
    solver::{QuantumProblem, Register, SectorSymmetry},
    tapering::Taper,
    Basis, Encoding, Operator,
};
use mandacaru_math::{product, Buffer, Error, Result, C64};
use num_complex::Complex;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}

/// What the point group did to the ADAPT pool of a problem, the record the run log states
/// (`pool_point_group` of `[OPTIMIZATION SETUP]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolPruning {
    /// `dropped` of the `built` generators changed a character of `generators` (the names of the
    /// point-group generators that separate the orbitals) and were removed.
    Pruned {
        built: usize,
        dropped: usize,
        generators: Vec<String>,
    },
    /// The pool was left whole, and why.
    Skipped(String),
}

enum ResolvedFermion<'a, T: Scalar> {
    // Boxed: the basis (its kets and its sector invariance data) dwarfs the other variants.
    Wide(Box<Basis>, Buffer<Complex<T>>),
    Local(Buffer<Complex<T>>),
    Borrowed(&'a [Complex<T>]),
}

impl<T: Scalar> QuantumProblem<T> {
    /// Filter `(pool, pool_screenable, growth_members, _pool_metadata)` via `map` (`Ok(None)`
    /// drops the generator, `Ok(Some(op))` keeps and transforms it), remapping CEO members
    /// consistently without leaving dangling indices.
    fn retain_and_map_pool(
        &mut self,
        mut map: impl FnMut(&Generator<T>) -> Result<Option<Operator<T>>>,
    ) -> Result<Vec<(usize, String)>> {
        let ctx = &self.context;
        let mut renumber = vec![None; self.pool.len()];
        let mut pool = Vec::with_capacity(self.pool.len());
        let mut screenable = Vec::with_capacity(self.pool.len());
        let mut dropped = Vec::new();
        for (index, generator) in self.pool.iter().enumerate() {
            let Some(operator) = map(generator)? else {
                dropped.push((index, generator.label.clone()));
                continue;
            };
            renumber[index] = Some(pool.len());
            pool.push(Generator {
                label: generator.label.clone(),
                operator,
            });
            screenable.push(self.pool_screenable[index]);
        }
        let mut growth_members = vec![Vec::new(); pool.len()];
        for (index, members) in self.growth_members.iter().enumerate() {
            if let Some(new) = renumber[index] {
                growth_members[new] = members.iter().filter_map(|&m| renumber[m]).collect();
            }
        }
        let memory = ctx.reserve(product(&[pool.len(), 256])?)?;
        self.pool = pool;
        self.pool_screenable = screenable;
        self.growth_members = growth_members;
        self._pool_metadata = memory;
        Ok(dropped)
    }

    /// The problem a symmetry step restricts, copied: the same Hamiltonian, register kind, pool,
    /// symmetry records and factorized measurement plan, so that no restriction changes what the
    /// problem measures or silently loses how. Refused after a taper, a symmetry sector or an HVA.
    fn clone_for_symmetry(&self, what: &str) -> Result<Self> {
        if self.taper.is_some() {
            return Err(invalid(&format!(
                "apply {what} before Z2 tapering the register"
            )));
        }
        if self.symmetry_sector.is_some() {
            return Err(invalid(&format!(
                "apply {what} before the symmetry sector: a copy would rebuild the whole number \
                 sector and lose the restriction"
            )));
        }
        if self.hva.is_some() {
            return Err(invalid(&format!(
                "{what} applies to excitation/Pauli pools, not HVA (restrict crystal symmetry before calling use_hva)"
            )));
        }
        let ctx = &self.context;
        let encoding = Encoding::new(
            &self.encoding.mapping,
            self.encoding.modes,
            self.encoding.particles,
        )?;
        let sector = self
            .basis
            .as_ref()
            .is_some_and(|b| b.len() < (1usize << b.n));
        let space = if self.is_register_free() {
            super::Space::Pauli {
                number_conserving: !self.conserved.is_empty(),
            }
        } else if sector {
            super::Space::Sector
        } else {
            super::Space::Register
        };
        let hamiltonian = self.hamiltonian.copy_into(ctx)?;
        let dense = self.dense.is_some();
        let mut out = if self.total_number {
            Self::spinor_in(ctx, encoding, hamiltonian, space, dense, false)?
        } else {
            Self::new_in(ctx, encoding, hamiltonian, space, dense, false)?
        };
        let mut copied_pool = Vec::with_capacity(self.pool.len());
        for g in &self.pool {
            copied_pool.push(Generator {
                label: g.label.clone(),
                operator: g.operator.copy_into(ctx)?,
            });
        }
        out.pool = copied_pool;
        out.pool_screenable = self.pool_screenable.clone();
        out.growth_members = self.growth_members.clone();
        out.pool_name = self.pool_name.clone();
        out.momentum = self.momentum.clone();
        out.point_symmetry = self.point_symmetry.clone();
        out.pool_pruning = self.pool_pruning.clone();
        out._pool_metadata = ctx.reserve(product(&[out.pool.len(), 256])?)?;
        // The restrictions built on this copy filter the pool and record the symmetry; none of
        // them touches the Hamiltonian, so the plan that measures it stays the plan of the copy.
        // `taper` refuses a plan by name (the plan reads the untapered register), as `copy` does.
        if let Some(plan) = &self.factorized {
            out.factorize(plan.copy_into(ctx)?)?;
        }
        if self.sparse.is_some() {
            out.sparse = Some(super::sparse::SparseMatrix::new(
                &out.context,
                out.register("a sparse Hamiltonian matrix")?,
                &out.hamiltonian,
            )?);
        }
        Ok(out)
    }

    /// An independent copy of this problem, tapered or not, in this problem's `Context`: the
    /// operators and the pool are copied (the decomposition groups with them), the taper is
    /// cloned, the register is rebuilt as the kind this one is (the whole register, its
    /// symmetry restriction, or the number sector, each on the tapered register when tapered)
    /// and the dense and sparse matrices are rebuilt when this problem holds them.
    ///
    /// A problem with a Hamiltonian-variational ansatz is refused: the copy exists to give the
    /// ansatz a problem of its own.
    pub fn copy(&self) -> Result<Self> {
        if self.hva.is_some() {
            return Err(invalid(
                "a problem with a Hamiltonian-variational ansatz cannot be copied",
            ));
        }
        let ctx = &self.context;
        let encoding = Encoding::new(
            &self.encoding.mapping,
            self.encoding.modes,
            self.encoding.particles,
        )?;
        let mut pool = Vec::with_capacity(self.pool.len());
        for g in &self.pool {
            pool.push(Generator {
                label: g.label.clone(),
                operator: g.operator.copy_into(ctx)?,
            });
        }
        let mut conserved = Vec::with_capacity(self.conserved.len());
        for number in &self.conserved {
            conserved.push(number.copy_into(ctx)?);
        }
        let hamiltonian = self.hamiltonian.copy_into(ctx)?;
        let mut out = Self {
            context: ctx.clone(),
            encoding,
            hamiltonian,
            basis: None,
            conserved,
            pool,
            dense: None,
            sparse: None,
            pool_screenable: self.pool_screenable.clone(),
            growth_members: self.growth_members.clone(),
            hva: None,
            pool_name: self.pool_name.clone(),
            total_number: self.total_number,
            taper: self.taper.clone(),
            dropped: self.dropped.clone(),
            factorized: match &self.factorized {
                Some(plan) => Some(plan.copy_into(ctx)?),
                None => None,
            },
            momentum: self.momentum.clone(),
            point_symmetry: self.point_symmetry.clone(),
            pool_pruning: self.pool_pruning.clone(),
            symmetry_sector: self.symmetry_sector.clone(),
            _pool_metadata: ctx.reserve(product(&[self.pool.len(), 256])?)?,
        };
        if let Some(old) = &self.basis {
            let kind = if old.is_register() {
                Register::Whole
            } else if self.symmetry_sector.is_some() {
                Register::Symmetry
            } else {
                Register::Number
            };
            let basis = out.build_basis(kind)?;
            if self.dense.is_some() {
                out.dense = Some(out.hamiltonian.dense(ctx, &basis)?);
            }
            out.basis = Some(basis);
            if self.sparse.is_some() {
                out.attach_sparse()?;
            }
        }
        Ok(out)
    }

    fn filter_pool_by_charge<C: Clone>(
        &mut self,
        what: &str,
        orbital_count: usize,
        charge_bytes: usize,
        label_check: impl Fn(&str) -> Option<bool>,
        charge_of_occ: impl Fn(u64) -> C,
        same_charge: impl Fn(&C, &C) -> bool,
    ) -> Result<Vec<(usize, String)>> {
        if self.encoding.modes % 2 != 0
            || (self.encoding.modes / 2 != orbital_count && self.encoding.modes != orbital_count)
        {
            return Err(invalid(&format!(
                "{what} orbital count must match the problem's spatial or spin orbitals"
            )));
        }
        // A label that names its excitation needs no basis: the charge of every determinant is
        // listed (and charged to the context) only when a generator or the HVA has none.
        let needs_charges = self.hva.is_some()
            || self
                .pool
                .iter()
                .any(|generator| label_check(&generator.label).is_none());
        let mut _charge_memory = None;
        let basis_charges: Option<Vec<C>> = if self.taper.is_none() && needs_charges {
            match self.basis.as_ref() {
                Some(b) => {
                    _charge_memory =
                        Some(self.context.reserve(product(&[b.len(), charge_bytes])?)?);
                    Some(
                        b.indices
                            .as_slice()
                            .iter()
                            .map(|&enc| charge_of_occ(self.encoding.decode(enc)))
                            .collect(),
                    )
                }
                None => None,
            }
        } else {
            None
        };
        if self.hva.is_some() {
            if let Some((basis, charges)) = self.basis.as_ref().zip(basis_charges.as_ref()) {
                let mut scratch = Vec::new();
                for generator in &self.pool {
                    let ok = charges.iter().enumerate().all(|(row, ch_in)| {
                        generator.operator.apply_sparse_state_into(
                            basis,
                            &[(row, Complex::new(T::ONE, T::ZERO))],
                            &mut scratch,
                        );
                        scratch
                            .iter()
                            .filter(|&&(_, amp)| amp.re.hyp(amp.im) > T::ZERO_COEFFICIENT)
                            .all(|&(out_row, _)| same_charge(ch_in, &charges[out_row]))
                    });
                    if !ok {
                        return Err(invalid(&format!(
                            "HVA generator {} does not conserve {what}",
                            generator.label
                        )));
                    }
                }
            }
            return Ok(Vec::new());
        }
        let ctx = self.context.clone();
        let keep_flags: Vec<bool> = {
            let basis_ref = self.basis.as_ref().zip(basis_charges.as_ref());
            let mut scratch = Vec::new();
            self.pool
                .iter()
                .map(|generator| match label_check(&generator.label) {
                    Some(flag) => flag,
                    None => {
                        if let Some((basis, charges)) = basis_ref {
                            charges.iter().enumerate().all(|(row, ch_in)| {
                                generator.operator.apply_sparse_state_into(
                                    basis,
                                    &[(row, Complex::new(T::ONE, T::ZERO))],
                                    &mut scratch,
                                );
                                scratch
                                    .iter()
                                    .filter(|&&(_, amp)| {
                                        amp.re.hyp(amp.im) > T::ZERO_COEFFICIENT
                                    })
                                    .all(|&(out_row, _)| same_charge(ch_in, &charges[out_row]))
                            })
                        } else {
                            false
                        }
                    }
                })
                .collect()
        };
        let mut idx = 0usize;
        self.retain_and_map_pool(|generator| {
            let keep = keep_flags[idx];
            idx += 1;
            if keep {
                Ok(Some(generator.operator.copy_into(&ctx)?))
            } else {
                Ok(None)
            }
        })
    }

    /// Construct a derived problem with its operator pool restricted to crystal-momentum
    /// conserving generators (`Bloch-*` domain extension for all variational solvers and subspace
    /// methods).
    pub fn with_momentum(&self, momentum: &CrystalMomentum) -> Result<Self> {
        let mut out = self.clone_for_symmetry("momentum pool filtering")?;
        out.restrict_momentum(momentum)?;
        Ok(out)
    }

    /// Construct a derived problem restricted to generators conserving Abelian crystal
    /// point-/space-group characters `symmetry`.
    pub fn with_point_symmetry(&self, symmetry: &CrystalPointSymmetry) -> Result<Self> {
        let mut out = self.clone_for_symmetry("crystal point-symmetry pool filtering")?;
        out.restrict_point_symmetry(symmetry)?;
        Ok(out)
    }

    /// Construct a derived problem restricted by optional `CrystalMomentum` and/or
    /// `CrystalPointSymmetry`.
    pub fn with_crystal_symmetry(
        &self,
        momentum: Option<&CrystalMomentum>,
        symmetry: Option<&CrystalPointSymmetry>,
    ) -> Result<Self> {
        let mut out = self.clone_for_symmetry("crystal symmetry pool filtering")?;
        if let Some(m) = momentum {
            out.restrict_momentum(m)?;
        }
        if let Some(s) = symmetry {
            out.restrict_point_symmetry(s)?;
        }
        Ok(out)
    }

    /// Construct a Z2-tapered copy of this problem (after all pool / crystal-symmetry filters).
    pub fn with_taper(&self) -> Result<Self> {
        let had_sparse = self.sparse.is_some();
        let mut out = self.clone_for_symmetry("Z2 tapering")?;
        out.sparse = None;
        out.taper()?;
        if had_sparse {
            out.sparse = Some(super::sparse::SparseMatrix::new(
                &out.context,
                out.register("a sparse Hamiltonian matrix")?,
                &out.hamiltonian,
            )?);
        }
        Ok(out)
    }

    /// Filter the problem's operator pool to generators conserving crystal momentum `momentum`,
    /// decoupling periodic Bloch symmetry once so VQE, ADAPT-VQE, VASQA, VALSQA, and all subspace
    /// variants automatically search/screen only momentum-allowed excitations.
    pub fn restrict_momentum(
        &mut self,
        momentum: &CrystalMomentum,
    ) -> Result<Vec<(usize, String)>> {
        let m = momentum.orbital_k.len();
        let modes = self.encoding.modes;
        let dropped = self.filter_pool_by_charge(
            "crystal momentum",
            m,
            std::mem::size_of::<[i64; 3]>(),
            |label| label_conserves_momentum(label, momentum),
            |occ| momentum.total(modes, occ),
            |k_in, k_out| {
                (0..3).all(|a| (k_out[a] - k_in[a]).rem_euclid(momentum.mesh[a] as i64) == 0)
            },
        )?;
        self.momentum = Some(momentum.clone());
        Ok(dropped)
    }

    /// Filter the problem's operator pool to generators conserving Abelian crystal
    /// point-/space-group characters `symmetry`.
    ///
    /// The one owner of the point-group pruning of every model: a crystal's characters arrive with
    /// its momentum (`ModelProblem::problem_with`; a spinor crystal's only for a method whose pool
    /// the point group prunes), a molecule's through [`Self::prune_by_point_group`]. It records
    /// the count in [`PoolPruning`] (counted from the pool as it stands, after the momentum), which
    /// the run log quotes. A generator that does not conserve the characters has a zero gradient at the
    /// reference, a determinant, so dropping it is exact there.
    pub fn restrict_point_symmetry(
        &mut self,
        symmetry: &CrystalPointSymmetry,
    ) -> Result<Vec<(usize, String)>> {
        let m = symmetry.n_orbitals();
        let modes = self.encoding.modes;
        let built = self.pool.len();
        let dropped = self.filter_pool_by_charge(
            "crystal point symmetry",
            m,
            // One `Vec<C64>` of characters per determinant: its header and its heap.
            std::mem::size_of::<Vec<C64>>()
                + std::mem::size_of::<C64>() * symmetry.occupation_characters(modes, 0).len(),
            |label| label_conserves_point_symmetry(label, symmetry),
            |occ| symmetry.occupation_characters(modes, occ),
            |c_in, c_out| c_in.iter().zip(c_out).all(|(a, b)| (b - a).norm() <= 1e-4),
        )?;
        self.point_symmetry = Some(symmetry.clone());
        self.pool_pruning = Some(PoolPruning::Pruned {
            built,
            dropped: dropped.len(),
            generators: symmetry.labels.clone(),
        });
        Ok(dropped)
    }

    /// Prune the pool of a molecule by the characters of its point group
    /// ([`Self::restrict_point_symmetry`]), in place. A pool whose generators carry no excitation
    /// label is tested on the determinants of the register, so a register-free problem holding one
    /// is not pruned (the filter would drop every generator it cannot test): the record says so.
    pub fn prune_by_point_group(&mut self, symmetry: &CrystalPointSymmetry) -> Result<()> {
        let untestable = self.basis.is_none()
            && self
                .pool
                .iter()
                .any(|g| label_conserves_point_symmetry(&g.label, symmetry).is_none());
        if untestable {
            self.pool_pruning = Some(PoolPruning::Skipped(format!(
                "the {} pool has generators with no excitation label and a register-free problem \
                 holds no determinants to test them on",
                self.pool_name
            )));
            return Ok(());
        }
        self.restrict_point_symmetry(symmetry)?;
        Ok(())
    }

    /// The Z2 generators of the attached symmetry sector as `I`/`Z` strings, `None` without a
    /// sector: the one writer of that text (the checkpoint record and the binding's
    /// `symmetry_sector` read it). The masks are over the untapered register, so the width is the
    /// encoding's, never a tapered problem's own.
    pub fn sector_z2_labels(&self) -> Option<Vec<String>> {
        let sector = self.symmetry_sector.as_ref()?;
        let n = self.encoding.n_qubits();
        Some(
            sector
                .labels
                .z2()
                .iter()
                .map(|&tau| {
                    Term::<T> {
                        x: 0,
                        z: tau,
                        coefficient: Complex::new(T::ONE, T::ZERO),
                    }
                    .label(n)
                })
                .collect(),
        )
    }

    /// The labels of the symmetry sector of the reference determinant: the Z2 parities of the
    /// Hamiltonian (`Taper::find`, with no Clifford applied), the crystal momentum and the
    /// Abelian point characters the problem carries. `None` when every determinant of the
    /// number sector has the same label (nothing to restrict). A tapered problem's Z2 labels are
    /// the generators it was tapered by (its Hamiltonian is on the tapered register, where
    /// nothing is left to find), in the untapered register's bit order.
    ///
    /// The search is the tapering's: it ignores the terms below `TAPER_CUT`, so the
    /// sector and `taper=True` find the same generators. The terms it ignored that break a label
    /// are removed by [`Self::attach_register`] ([`Self::symmetry_search`] returns them).
    pub fn symmetry_labels(&self) -> Result<Option<SectorLabels>> {
        Ok(self.symmetry_search()?.0)
    }

    /// [`Self::symmetry_labels`] and, for an untapered problem, the search that found its Z2
    /// labels (its report counts the terms the sector drops).
    fn symmetry_search(&self) -> Result<(Option<SectorLabels>, Option<Taper>)> {
        let (z2, found) = match &self.taper {
            Some(taper) => (taper.generators.clone(), None),
            None => {
                let found =
                    Taper::find(&self.context, &self.hamiltonian, self.encoding.reference())?;
                (
                    found
                        .as_ref()
                        .map_or_else(Vec::new, |taper| taper.generators.clone()),
                    found,
                )
            }
        };
        let labels = SectorLabels::new(
            &self.encoding,
            &z2,
            self.momentum.as_ref(),
            self.point_symmetry.as_ref(),
        )?;
        Ok(if labels.is_trivial() {
            (None, None)
        } else {
            (Some(labels), found)
        })
    }

    /// The number of determinants of the particle-number sector (the electron count alone for a
    /// spinor problem), from the binomials: no determinant is listed.
    pub fn number_dimension(&self) -> Result<usize> {
        let modes = self.encoding.modes;
        let [na, nb] = self.encoding.particles;
        if self.total_number {
            choose(modes, na + nb)
        } else {
            product(&[choose(modes / 2, na)?, choose(modes / 2, nb)?])
        }
    }

    /// The dimension of the space the problem's states live in, the Haar dimension of its
    /// expressivity: the particle-number sector's, or the size of the basis when the problem
    /// restricts it (a symmetry sector, a tapered sector). A whole tapered register holds the
    /// states of the tapered sector, which is counted, not the `2^(n-k)` kets of the register.
    pub fn haar_dimension(&self) -> Result<usize> {
        let basis = self.register("the Haar dimension")?;
        match &self.taper {
            Some(taper) if basis.is_register() => {
                Ok(self.tapered_basis(taper, Register::Number)?.len())
            }
            Some(_) => Ok(basis.len()),
            None if self.symmetry_sector.is_some() => Ok(basis.len()),
            None => self.number_dimension(),
        }
    }

    /// The one owner of a state-vector register of this problem: the basis of `kind`, built from
    /// the encoding (and, for the symmetry sector, from `symmetry_sector`'s labels). A tapered
    /// problem's basis is the image of the same sector on the tapered register
    /// ([`Self::tapered_basis`]).
    fn build_basis(&self, kind: Register) -> Result<Basis> {
        let ctx = &self.context;
        if let Some(taper) = &self.taper {
            return self.tapered_basis(taper, kind);
        }
        match kind {
            Register::Whole => Basis::new(ctx, &self.encoding, false),
            Register::Number if self.total_number => Basis::total_number(ctx, &self.encoding),
            Register::Number => Basis::new(ctx, &self.encoding, true),
            Register::Symmetry => {
                let sector = self
                    .symmetry_sector
                    .as_ref()
                    .ok_or_else(|| invalid("the symmetry sector has no labels"))?;
                Basis::in_sector(ctx, &self.encoding, &sector.labels, self.total_number)
            }
        }
    }

    /// The register of `kind` on the register `taper` leaves.
    ///
    /// * `Whole`: every `2^(n-k)` ket, the reference at the image of the encoded one.
    /// * `Number`: the image of the number sector's determinants in the reference's Z2 sector. The
    ///   tapered ket of a determinant of that sector is the ket `Taper::bits` gives, the map is
    ///   injective there, and the Clifford sends the determinant to the tapered ket up to a sign
    ///   ([`Taper::lift_phase`]), so the sector is closed under the tapered operators.
    /// * `Symmetry`: the same with the momentum and point labels the problem carries.
    ///
    /// The kets are listed through `Basis::sector_kets`, which never lists the number sector, and
    /// mapped in place: one buffer.
    fn tapered_basis(&self, taper: &Taper, kind: Register) -> Result<Basis> {
        let ctx = &self.context;
        let width = taper.width();
        let reference = taper.bits(self.encoding.reference());
        let labels = match kind {
            Register::Whole => return Basis::register_at(ctx, width, reference),
            Register::Number => SectorLabels::new(&self.encoding, &taper.generators, None, None)?,
            Register::Symmetry => self
                .symmetry_sector
                .as_ref()
                .map(|sector| sector.labels.clone())
                .ok_or_else(|| invalid("the symmetry sector has no labels"))?,
        };
        let mut kets = Basis::sector_kets(ctx, &self.encoding, &labels, self.total_number)?;
        for ket in kets.as_mut_slice() {
            *ket = taper.bits(*ket);
        }
        kets.as_mut_slice().sort_unstable();
        Basis::from_kets(ctx, width, kets, reference)
    }

    /// Drop the pool generators with a term that `leaks` (a Pauli flip that leaves the sector),
    /// renumbering the pool metadata and returning `(index, label)` of each. A generator that
    /// leaks has a zero gradient at the reference, a state of the sector, so dropping it is
    /// exact there: the rule `taper` applies to the Z2 symmetries.
    fn drop_leaking(&mut self, leaks: impl Fn(u64) -> bool) -> Result<Vec<(usize, String)>> {
        let ctx = self.context.clone();
        self.retain_and_map_pool(|generator| {
            if generator.operator.terms.iter().any(|t| leaks(t.x)) {
                Ok(None)
            } else {
                Ok(Some(generator.operator.copy_into(&ctx)?))
            }
        })
    }

    /// Give a problem that was built without a register (`Space::Pauli`) the state-vector
    /// register `kind`, with `dense` as the stored Hamiltonian matrix.
    ///
    /// For `Register::Symmetry` the basis holds the determinants of the number sector that share
    /// the reference's labels ([`Self::symmetry_labels`]), counted before they are listed. The
    /// pool generators that change a Z2 parity are dropped (`drop_leaking`, recorded in
    /// `dropped`, exact at the reference); the momentum and character labels were applied to the
    /// pool before: the momentum by [`Self::restrict_momentum`] and the characters by
    /// [`Self::restrict_point_symmetry`], both run from `ModelProblem::problem_with` (a crystal's
    /// through `with_crystal_symmetry`, a molecule's through `prune_by_point_group` where the
    /// method prunes). Then the Hamiltonian and every kept generator are
    /// checked against the basis, so a restriction that would truncate silently raises instead.
    /// When no label restricts anything the number sector is attached and `symmetry_sector`
    /// stays `None`.
    ///
    /// On a tapered problem (a register-free one, tapered, then given its register) the sector is
    /// the image of the same one on the tapered register ([`Self::tapered_basis`]): the Z2 labels
    /// are the generators the problem was tapered by, the pool already lost the generators that
    /// change them (`taper`), and the Hamiltonian and every kept generator are checked all the
    /// same.
    ///
    /// Refused: a problem that already has a register, one with a sparse matrix.
    /// On an error the problem is left as it was.
    pub fn attach_register(&mut self, kind: Register, dense: bool) -> Result<()> {
        if self.basis.is_some() {
            return Err(invalid("this problem already holds a register"));
        }
        if self.sparse.is_some() {
            return Err(invalid(
                "attach the register before building the sparse matrix",
            ));
        }
        let (labels, found) = match kind {
            Register::Symmetry => self.symmetry_search()?,
            _ => (None, None),
        };
        // The Hamiltonian without the terms the search ignored (nothing found: none to drop).
        let cleaned = match &found {
            Some(taper) => Some(taper.cleaned(&self.context, &self.hamiltonian)?),
            None => None,
        };
        let kind = match (&labels, kind) {
            (None, Register::Symmetry) => Register::Number,
            (_, kind) => kind,
        };
        let number_dimension = self.number_dimension()?;
        self.symmetry_sector = labels.map(|labels| SectorSymmetry {
            labels,
            number_dimension,
            cut: found.map(|taper| taper.report),
        });
        let attached = self.attach_built(kind, dense, cleaned);
        if attached.is_err() {
            self.symmetry_sector = None;
        }
        attached
    }

    /// Builds the basis of `kind` and checks the Hamiltonian and the pool against it. `cleaned`
    /// is the Hamiltonian without the terms the symmetry search ignored: it replaces
    /// `self.hamiltonian` only when the restriction stays, and the Hamiltonian is as it was on
    /// an error.
    fn attach_built(
        &mut self,
        kind: Register,
        dense: bool,
        cleaned: Option<Operator<T>>,
    ) -> Result<()> {
        let basis = self.build_basis(kind)?;
        // Every determinant of the number sector shares the reference's labels: the restriction
        // gains nothing ("none found"), so the problem holds the plain number sector and arms
        // none of the refusals of a restricted one. (A tapered register's sector is always the
        // image of a restriction.) Nothing is dropped then, so there is no report to lose: the
        // Hamiltonian stays whole.
        if self.taper.is_none()
            && self
                .symmetry_sector
                .as_ref()
                .is_some_and(|sector| basis.len() == sector.number_dimension)
        {
            self.symmetry_sector = None;
        }
        let cleaned = cleaned.filter(|_| self.symmetry_sector.is_some());
        let whole = cleaned.map(|cleaned| std::mem::replace(&mut self.hamiltonian, cleaned));
        let attached = self.attach_checked(basis, dense);
        if let (Err(_), Some(whole)) = (&attached, whole) {
            self.hamiltonian = whole;
        }
        attached
    }

    fn attach_checked(&mut self, basis: Basis, dense: bool) -> Result<()> {
        let ctx = self.context.clone();
        basis.check_invariant(&self.hamiltonian)?;
        // The leaking generators of an untapered problem are dropped below; a tapered problem's
        // pool lost them when it was tapered (its terms are on the tapered register, where the
        // Z2 labels are not defined), so every generator it holds is checked.
        let labels = self
            .symmetry_sector
            .as_ref()
            .filter(|_| self.taper.is_none())
            .map(|s| &s.labels);
        let leaks = |x: u64| labels.is_some_and(|l| l.leaks(x));
        basis.check_invariants(
            self.pool
                .iter()
                .filter(|generator| !generator.operator.terms.iter().any(|t| leaks(t.x)))
                .map(|generator| &generator.operator),
        )?;
        let dense = if dense {
            Some(self.hamiltonian.dense(&ctx, &basis)?)
        } else {
            None
        };
        let dropped = match labels.cloned() {
            Some(labels) => Some(self.drop_leaking(|x| labels.leaks(x))?),
            None => None,
        };
        self.basis = Some(basis);
        self.conserved = Vec::new();
        self.dense = dense;
        if let Some(dropped) = dropped {
            self.dropped = dropped;
        }
        Ok(())
    }

    /// Remove the Z2 symmetries of the encoded Hamiltonian from the register, in the sector of the
    /// reference determinant. Call it after the final pool is chosen: the symmetries depend on the
    /// mapping, so they are found on the Hamiltonian as the encoding wrote it.
    ///
    /// * The Hamiltonian is tapered; the reference is `Taper::bits` of the encoded one.
    /// * A pool generator is tapered with `Taper::operator`, which refuses a leaking term.
    ///   A generator that does not commute with the symmetries connects different sectors, so it
    ///   cannot contribute in the sector the reference fixes: it is dropped (and listed in
    ///   `dropped`), which is exact there. The pool metadata follows the renumbering.
    /// * The basis follows the one the problem held: the whole `2^(n-k)` register for a whole
    ///   register, the image of the particle-number sector in the reference's Z2 sector
    ///   ([`Self::tapered_basis`]) for a sector, so the state vector has the sector's size, not
    ///   the register's. A register-free problem stays register-free.
    /// * The Hamiltonian-variational groups are tapered with the Hamiltonian
    ///   (`Taper::reduce` carries the decomposition); each commutes with the generators, so no
    ///   stage leaves the sector.
    ///
    /// Leaves the problem as it was when the Hamiltonian has no symmetry beyond the identity
    /// (`taper` stays `None`). A register-based pool, a built sparse matrix, a symmetry sector
    /// already attached and a second tapering are refused (the tapered symmetry sector is
    /// attached to the tapered problem: [`Self::attach_register`]).
    pub fn taper(&mut self) -> Result<()> {
        if self.taper.is_some() {
            return Err(invalid("the register is already tapered"));
        }
        if pools::needs_untapered_register(&self.pool_name) {
            return Err(pools::untapered_register(&self.pool_name));
        }
        if self.hva.is_some() {
            return Err(invalid(
                "the Hamiltonian-variational ansatz was built from the untapered groups: taper \
                 first and build the ansatz on the tapered problem",
            ));
        }
        if self.symmetry_sector.is_some() {
            return Err(invalid(
                "the symmetry sector was attached to the untapered register: taper first and \
                 attach the symmetry sector to the tapered problem",
            ));
        }
        if self.sparse.is_some() {
            return Err(invalid(
                "taper the register before building its sparse matrix",
            ));
        }
        let ctx = self.context.clone();
        let Some(taper) = Taper::find(&ctx, &self.hamiltonian, self.encoding.reference())? else {
            return Ok(());
        };
        // Everything fallible first: a failure leaves the problem untouched.
        // The Hamiltonian is the one operator that may drop terms (the integral noise below
        // `TAPER_CUT`, counted in `taper.report`); a pool generator below goes through
        // `Taper::operator`, which refuses a leak of any size.
        let hamiltonian = taper.hamiltonian(&ctx, &self.hamiltonian)?;
        // A register-free problem stays register-free (no basis of any size), and the generators
        // it kept are algebraically exact in the reference's sector by construction
        // (`Taper::operator` refuses a leak). A problem with a register keeps its kind: a whole
        // register becomes the whole tapered one, a sector its tapered image. The number
        // sector's invariance under `hamiltonian` and the kept generators was checked when the
        // problem was built, and the tapered image of a determinant is a determinant.
        let basis = match &self.basis {
            None => None,
            Some(old) => {
                let kind = if old.is_register() {
                    Register::Whole
                } else {
                    Register::Number
                };
                Some(self.tapered_basis(&taper, kind)?)
            }
        };
        let dense = match (&basis, self.dense.is_some()) {
            (Some(basis), true) => Some(hamiltonian.dense(&ctx, basis)?),
            _ => None,
        };
        let factorized = match &self.factorized {
            Some(plan) => Some(plan.map_taper(&ctx, &taper)?),
            None => None,
        };
        let taper_ref = &taper;
        let ctx_ref = &ctx;
        let dropped = self.retain_and_map_pool(|generator| {
            if generator
                .operator
                .terms
                .iter()
                .any(|t| taper_ref.leaks(t.x))
            {
                Ok(None)
            } else {
                Ok(Some(taper_ref.operator(ctx_ref, &generator.operator)?))
            }
        })?;
        self.hamiltonian = hamiltonian;
        self.basis = basis;
        self.conserved = Vec::new();
        self.dense = dense;
        self.dropped = dropped;
        self.factorized = factorized;
        self.taper = Some(taper);
        Ok(())
    }

    fn resolve_fermionic_state<'a>(
        &self,
        purpose: &str,
        state: &'a [Complex<T>],
    ) -> Result<ResolvedFermion<'a, T>> {
        let ctx = &self.context;
        let basis = self.register(purpose)?;
        if let Some(taper) = &self.taper {
            if basis.is_register() {
                // The whole tapered register: lifted through the Cliffords (`2^n` amplitudes).
                let lifted = taper.lift(ctx, state)?;
                let sector = Basis::new(ctx, &self.encoding, true)?;
                let compressed = sector.compress_state(ctx, lifted.as_slice())?;
                return Ok(ResolvedFermion::Wide(Box::new(sector), compressed));
            }
            // A tapered sector: each row is a determinant of the reference's Z2 sector up to a
            // sign (`expand_bits`, `lift_phase`), so the lifted state is the same amplitudes
            // signed, on the sector of the untapered kets. No `2^n` object exists.
            if state.len() != basis.len() {
                return Err(invalid(&format!(
                    "a state of the tapered sector has {} amplitudes, got {}",
                    basis.len(),
                    state.len()
                )));
            }
            let _order = ctx.reserve(product(&[basis.len(), 16])?)?;
            // 16 bytes per row: the sort key and the row.
            let mut order: Vec<(u64, usize)> = basis
                .indices
                .as_slice()
                .iter()
                .enumerate()
                .map(|(row, &kept)| (taper.expand_bits(kept), row))
                .collect();
            order.sort_unstable();
            let mut kets = ctx.allocate::<u64>(order.len())?;
            let mut lifted = ctx.allocate::<Complex<T>>(order.len())?;
            for (at, &(ket, row)) in order.iter().enumerate() {
                kets.as_mut_slice()[at] = ket;
                lifted.as_mut_slice()[at] = state[row] * taper.lift_phase::<T>(ket);
            }
            let sector = Basis::from_kets(
                ctx,
                self.encoding.n_qubits(),
                kets,
                self.encoding.reference(),
            )?;
            return Ok(ResolvedFermion::Wide(Box::new(sector), lifted));
        }
        if state.len() != basis.len() {
            Ok(ResolvedFermion::Local(basis.compress_state(ctx, state)?))
        } else {
            Ok(ResolvedFermion::Borrowed(state))
        }
    }

    /// Spin-orbital density matrices of `state`, a state of this problem's register: the sector or
    /// whole register of an untapered problem, or the tapered register. A tapered state is first
    /// lifted to the fermionic register (`Taper::lift`, `2^n` amplitudes, state-vector only) and
    /// read there in the particle-number sector; one that leaves the sector raises.
    pub fn rdms(&self, state: &[Complex<T>], two_body: bool) -> Result<Rdms<T>> {
        let resolved = self.resolve_fermionic_state("density matrices", state)?;
        let basis = self.register("density matrices")?;
        match &resolved {
            ResolvedFermion::Wide(sector, buf) => properties::rdms(
                &self.context,
                &self.encoding,
                sector,
                buf.as_slice(),
                two_body,
            ),
            ResolvedFermion::Local(buf) => properties::rdms(
                &self.context,
                &self.encoding,
                basis,
                buf.as_slice(),
                two_body,
            ),
            ResolvedFermion::Borrowed(slice) => {
                properties::rdms(&self.context, &self.encoding, basis, slice, two_body)
            }
        }
    }

    /// Total spin expectation `<psi | S^2 | psi> / <psi | psi>` for a state in this problem's
    /// register (lifted to the fermionic particle sector when tapered).
    pub fn spin_squared(&self, state: &[Complex<T>]) -> Result<T> {
        let resolved = self.resolve_fermionic_state("spin expectation", state)?;
        let basis = self.register("spin expectation")?;
        match &resolved {
            ResolvedFermion::Wide(sector, buf) => {
                properties::spin_squared(&self.context, &self.encoding, sector, buf.as_slice())
            }
            ResolvedFermion::Local(buf) => {
                properties::spin_squared(&self.context, &self.encoding, basis, buf.as_slice())
            }
            ResolvedFermion::Borrowed(slice) => {
                properties::spin_squared(&self.context, &self.encoding, basis, slice)
            }
        }
    }

    /// Spin-summed spatial transition density matrices `(<bra | E_pq | ket>, ...)` between two
    /// states in this problem's register (lifted when tapered).
    pub fn transition_rdms(
        &self,
        bra: &[Complex<T>],
        ket: &[Complex<T>],
    ) -> Result<SpatialRdms<T>> {
        let resolved_b = self.resolve_fermionic_state("transition RDMs", bra)?;
        let resolved_k = self.resolve_fermionic_state("transition RDMs", ket)?;
        let basis = self.register("transition RDMs")?;
        let (sector_opt, bra_buf) = match &resolved_b {
            ResolvedFermion::Wide(sector, buf) => (Some(sector.as_ref()), buf.as_slice()),
            ResolvedFermion::Local(buf) => (None, buf.as_slice()),
            ResolvedFermion::Borrowed(slice) => (None, *slice),
        };
        let ket_buf = match &resolved_k {
            ResolvedFermion::Wide(_, buf) => buf.as_slice(),
            ResolvedFermion::Local(buf) => buf.as_slice(),
            ResolvedFermion::Borrowed(slice) => *slice,
        };
        properties::spatial_transition_rdms(
            &self.context,
            &self.encoding,
            sector_opt.unwrap_or(basis),
            bra_buf,
            ket_buf,
        )
    }

    /// Rows of the lowest determinants of the particle sector, for the subspace methods: the
    /// determinants as `(excitation rank, occupation, row in the basis)` sorted, lowest first,
    /// restricted to the reference's symmetry sector when tapered.
    pub(super) fn sector_determinants(&self) -> Result<Vec<(u32, std::cmp::Reverse<u64>, usize)>> {
        let ctx = &self.context;
        let basis = self.register("subspace determinants")?;
        if !basis.is_register() {
            // The basis is the sector (the number sector, its symmetry restriction, or their
            // image on the tapered register): its rows are the determinants, read back to the
            // untapered encoding when tapered. A restricted sector confines the excited states to
            // the reference's labels.
            let _sort = ctx.reserve(product(&[basis.len(), 32])?)?;
            let hf = self.encoding.decode(self.encoding.reference());
            let mut states = Vec::with_capacity(basis.len());
            for (row, &stored) in basis.indices.as_slice().iter().enumerate() {
                let encoded = match &self.taper {
                    Some(taper) => taper.expand_bits(stored),
                    None => stored,
                };
                let occupation = self.encoding.decode(encoded);
                states.push((
                    (occupation & !hf).count_ones(),
                    std::cmp::Reverse(occupation),
                    row,
                ));
            }
            states.sort_unstable();
            return Ok(states);
        }
        // A spinor problem's sector is the total-number one (the electron count is the only
        // conserved number); a collinear problem's, its per-spin counts.
        let sector = if self.total_number {
            Basis::total_number(ctx, &self.encoding)?
        } else {
            Basis::new(ctx, &self.encoding, true)?
        };
        let _sort = ctx.reserve(product(&[sector.len(), 32])?)?;
        let hf = self.encoding.decode(self.encoding.reference());
        let mut states = Vec::with_capacity(sector.len());
        for &encoded in sector.indices.as_slice() {
            let register = match &self.taper {
                Some(taper) if !taper.in_sector(encoded) => continue,
                Some(taper) => taper.bits(encoded),
                None => encoded,
            };
            let row = basis
                .indices
                .as_slice()
                .binary_search(&register)
                .map_err(|_| invalid("subspace determinant is absent from basis"))?;
            let occupation = self.encoding.decode(encoded);
            states.push((
                (occupation & !hf).count_ones(),
                std::cmp::Reverse(occupation),
                row,
            ));
        }
        states.sort_unstable();
        Ok(states)
    }
}
