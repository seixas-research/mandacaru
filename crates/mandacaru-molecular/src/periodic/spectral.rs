use super::momentum::BlochBasis;
use super::*;
use mandacaru_algebra::Scalar;
use mandacaru_math::gemm::running_sum;
use num_complex::Complex;

/// The Lehmann spectral function of a correlated supercell state at the mesh points:
/// `A_{nu nu}(k, omega)` for every primitive orbital `nu` (the diagonal of the spectral
/// matrix in the Lowdin orbitals of the primitive cell), both spins.
///
/// The poles and weights are of the run's real scalar `T`; the k-points are fractional
/// coordinates of the geometry and stay `f64`.
pub struct BlochSpectral<T: Scalar = f64> {
    pub kpoints: Vec<[f64; 3]>,
    pub n_primitive: usize,
    /// `parts[k * n_primitive + nu]`.
    pub parts: crate::spectral::Spectral<T>,
}

/// `A(k, omega)` of `state` (occupation form, the model's spin-orbital order) in the supercell
/// model `model` built on the orbitals of `mean_field`. The model must span every supercell
/// orbital with no frozen core and no rotation, since the Bloch operators are expansions over
/// all of them; `kpoints` must be mesh points (the commensurate ones are the only ones a
/// supercell state resolves).
pub fn bloch_spectral<T: MolecularReal>(
    ctx: &Context,
    integrals: &MolecularIntegrals<T>,
    mean_field: &crate::MeanField<T>,
    model: &crate::transform::Model<T>,
    state: &crate::spectral::OccupationState<T>,
    kpoints: &[[f64; 3]],
    krylov: usize,
) -> Result<BlochSpectral<T>> {
    let reference = super::BlochReference::from_molecular(integrals, mean_field)?;
    bloch_spectral_on(ctx, &reference, model, state, kpoints, krylov)
}

/// [`bloch_spectral`] on the reference of any engine.
pub fn bloch_spectral_on<T: MolecularReal>(
    ctx: &Context,
    reference: &super::BlochReference<T>,
    model: &crate::transform::Model<T>,
    state: &crate::spectral::OccupationState<T>,
    kpoints: &[[f64; 3]],
    krylov: usize,
) -> Result<BlochSpectral<T>> {
    let supercell = &reference.supercell;
    let m = reference.m();
    // A spinor model lists its 2m spinors.
    let side = if model.spinor { 2 * m } else { m };
    let full: Vec<usize> = (0..side).collect();
    if model.m != m
        || !model.frozen_indices.is_empty()
        || model.orbital_rotation.is_some()
        || model.orbital_indices != full
    {
        return Err(invalid(
            "the spectral function needs the full orbital space of the supercell: run without active_space",
        ));
    }
    if reference.model_orbitals.shape() != (side, side) {
        return Err(invalid("the mean field does not span the supercell basis"));
    }
    for k in kpoints {
        mandacaru_math::finite(k, "k-point")?;
        for axis in 0..3 {
            let x = k[axis] * supercell.mesh[axis] as f64;
            if (x - x.round()).abs() > 1e-9 {
                return Err(invalid(format!(
                    "k = {k:?} is not a point of the {}x{}x{} mesh: a supercell state resolves the spectral function at its commensurate k-points only",
                    supercell.mesh[0], supercell.mesh[1], supercell.mesh[2]
                )));
            }
        }
    }
    let cells = &reference.cells;
    if model.spinor {
        // A spin-orbit crystal: the Bloch orbital `(k, nu)` of each spin is an expansion over the
        // model's `2m` spinors, through the spin block of their Lowdin coefficients.
        let spinors = model
            .bloch_orbitals
            .as_ref()
            .unwrap_or(&reference.model_orbitals);
        let blocks: Vec<Vec<DMatrix<Complex<T>>>> = (0..2)
            .map(|s| {
                let rows = spinors.rows(s * m, m).into_owned();
                supercell.bloch_operators(cells, &rows, kpoints)
            })
            .collect::<Result<_>>()?;
        let mut rows = Vec::with_capacity(kpoints.len() * cells.n_primitive);
        for k in 0..kpoints.len() {
            for nu in 0..cells.n_primitive {
                let row = |s: usize| {
                    (0..2 * m)
                        .map(|p| blocks[s][k][(nu, p)])
                        .collect::<Vec<_>>()
                };
                rows.push([row(0), row(1)]);
            }
        }
        let electrons = model.particles[0] + model.particles[1];
        let parts = ctx
            .run(|| crate::spectral::lehmann_spinor(ctx, model, electrons, state, &rows, krylov))?;
        return Ok(BlochSpectral {
            kpoints: kpoints.to_vec(),
            n_primitive: cells.n_primitive,
            parts,
        });
    }
    let orbitals = model
        .bloch_orbitals
        .as_ref()
        .unwrap_or(&reference.model_orbitals);
    let operators = supercell.bloch_operators(cells, orbitals, kpoints)?;
    let mut rows = Vec::with_capacity(kpoints.len() * cells.n_primitive);
    for w in &operators {
        for nu in 0..cells.n_primitive {
            rows.push((0..m).map(|p| w[(nu, p)]).collect::<Vec<_>>());
        }
    }
    let parts =
        ctx.run(|| crate::spectral::lehmann(ctx, model, model.particles, state, &rows, krylov))?;
    Ok(BlochSpectral {
        kpoints: kpoints.to_vec(),
        n_primitive: cells.n_primitive,
        parts,
    })
}

impl<T: Scalar> BlochSpectral<T> {
    /// Per `(k, nu, spin)`, first axis slowest: the energy and weight of the strongest pole of
    /// `A_{nu nu}(k, omega)` (addition and removal together), and the total weight, which is
    /// 1 by the sum rule.
    pub fn summary(&self) -> (Vec<T>, Vec<T>, Vec<T>) {
        let rows = self.parts.addition.len();
        let mut energy = Vec::with_capacity(rows * 2);
        let mut weight = Vec::with_capacity(rows * 2);
        let mut total = Vec::with_capacity(rows * 2);
        for (add, remove) in self.parts.addition.iter().zip(&self.parts.removal) {
            for s in 0..2 {
                let mut best = (T::constant(f64::NAN), T::ZERO);
                for poles in [&add[s], &remove[s]] {
                    for (e, w) in poles.energies.iter().zip(&poles.weights) {
                        if *w > best.1 {
                            best = (*e, *w);
                        }
                    }
                }
                energy.push(best.0);
                weight.push(best.1);
                total.push(add[s].weight() + remove[s].weight());
            }
        }
        (energy, weight, total)
    }
}

impl<T: Scalar> BlochSpectral<T> {
    /// The highest removal pole and the lowest addition pole carrying weight above
    /// `threshold`, over every k, orbital and spin: `-IP` and `-EA` relative to `E0`. Their
    /// midpoint is the chemical potential of the state.
    pub fn edges(&self, threshold: f64) -> (T, T) {
        let threshold = T::constant(threshold);
        let mut removal = T::constant(f64::NEG_INFINITY);
        let mut addition = T::constant(f64::INFINITY);
        for (add, remove) in self.parts.addition.iter().zip(&self.parts.removal) {
            for s in 0..2 {
                for (e, w) in remove[s].energies.iter().zip(&remove[s].weights) {
                    if *w > threshold && *e > removal {
                        removal = *e;
                    }
                }
                for (e, w) in add[s].energies.iter().zip(&add[s].weights) {
                    if *w > threshold && *e < addition {
                        addition = *e;
                    }
                }
            }
        }
        (removal, addition)
    }

    /// The chemical potential of the state: the midpoint of the two [`edges`](Self::edges).
    pub fn chemical_potential(&self, threshold: f64) -> T {
        let (removal, addition) = self.edges(threshold);
        T::constant(0.5) * (removal + addition)
    }

    /// The fundamental gap of the state: the lowest addition pole minus the highest removal pole.
    pub fn gap(&self, threshold: f64) -> T {
        let (removal, addition) = self.edges(threshold);
        addition - removal
    }
}

impl<T: Scalar> BlochSpectral<T> {
    /// `points` energies spanning every pole with `8 eta` of margin on each side.
    pub fn default_axis(&self, eta: T, points: usize) -> Result<Vec<T>> {
        if !eta.is_finite_value() || eta <= T::ZERO || points < 2 {
            return Err(invalid(
                "the axis needs a positive broadening and at least two points",
            ));
        }
        let mut low = T::constant(f64::INFINITY);
        let mut high = T::constant(f64::NEG_INFINITY);
        for part in self.parts.addition.iter().chain(&self.parts.removal) {
            for poles in part {
                for e in &poles.energies {
                    if *e < low {
                        low = *e;
                    }
                    if *e > high {
                        high = *e;
                    }
                }
            }
        }
        if !low.is_finite_value() {
            return Err(invalid("the spectral function has no poles"));
        }
        let margin = T::constant(8.) * eta;
        let (low, high) = (low - margin, high + margin);
        let last = T::constant((points - 1) as f64);
        Ok((0..points)
            .map(|i| low + (high - low) * T::constant(i as f64) / last)
            .collect())
    }
    /// `(nk, axis)`: the trace of `A(k, omega)` over orbitals and spins, Lorentzian of
    /// half-width `eta` (per energy unit, per cell).
    pub fn broadened(&self, axis: &[T], eta: T) -> Result<Vec<T>> {
        let n = self.n_primitive;
        let mut out = Vec::with_capacity(self.kpoints.len() * axis.len());
        for k in 0..self.kpoints.len() {
            let mut parts = Vec::with_capacity(4 * n);
            for row in k * n..(k + 1) * n {
                for s in 0..2 {
                    parts.push(&self.parts.addition[row][s]);
                    parts.push(&self.parts.removal[row][s]);
                }
            }
            out.extend(crate::spectral::lorentzian(&parts, axis, eta)?);
        }
        Ok(out)
    }
}

impl<R: MolecularReal> crate::MeanField<R> {
    /// The `k`-space Bloch model of a generalized (spinor) reference of a spin-orbit crystal: the
    /// Bloch sums of each spin block (`I2 x U`) block-diagonalize its `2m x 2m` Fock by crystal
    /// momentum (checked; spin-orbit coupling conserves it, not the spin), each `2n x 2n` block
    /// gives `2n` Bloch spinors of one momentum, sorted by energy into Kramers-pair slots
    /// (`[0..m]` first partner, `[m..2m]` second partner), and the model is built on them with one
    /// momentum label per spinor. Supports energy-ordered Kramers-pair active spaces (`frozen`,
    /// `orbitals`) and both dense and double-factorized (`SpinorFactorized`) two-body
    /// representations. With `symmetry` in the active space (the dense two-body tensor, any mesh)
    /// each degenerate cluster of spinors is turned, one crystal momentum at a time, into
    /// eigenvectors of the supercell's operations that keep the momentum, lifted to spinors (only
    /// the operations that send every momentum of the mesh to itself are offered, so the group
    /// is a subgroup of the little group of each `k`, read in its double group,
    /// [`super::symmetry::spinor_periodic_representations`]) and the characters every operation
    /// leaves diagonal and conserved are attached; without it none is.
    fn spinor_bloch_model(
        &self,
        integrals: &MolecularIntegrals<R>,
        specification: Option<&str>,
        representation: crate::double_factorized::Representation,
    ) -> Result<(
        Arc<crate::transform::Model<R>>,
        mandacaru_algebra::CrystalMomentum,
    )> {
        use crate::active::{core_orbitals, indices, ActiveSpaceMethod};
        use crate::double_factorized::Representation;
        use crate::frame::clusters;
        use crate::spinor_factorized::SpinorFactorized;
        use serde_json::Value;

        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let supercell = integrals.supercell.as_ref().ok_or_else(|| {
            invalid("crystal_orbitals='k-space' needs a periodic supercell calculation")
        })?;
        let wants_symmetry = match specification {
            None => false,
            Some(text) => {
                let spec: Value = serde_json::from_str(text).map_err(|e| invalid(e.to_string()))?;
                match &spec["symmetry"] {
                    Value::Null => false,
                    Value::Bool(flag) => *flag,
                    _ => return Err(invalid("active-space symmetry must be a boolean")),
                }
            }
        };
        if wants_symmetry {
            super::symmetry::require_dense_spinor_labels(matches!(
                representation,
                Representation::Dense
            ))?;
        }
        let m = integrals.m();
        let n = 2 * m;
        let cells = supercell.orbital_cells(&integrals.basis)?;
        let (np, mesh) = (cells.n_primitive, supercell.mesh);
        let nk = supercell.n_cells();
        let coefficients = self
            .coefficients
            .first()
            .filter(|c| c.shape() == (n, n))
            .ok_or_else(|| invalid("the spinor mean field does not span the supercell basis"))?;
        if self.model_orbitals.shape() != (n, n)
            || self.energies.len() != 1
            || self.energies[0].len() != n
        {
            return Err(invalid(
                "the spinor mean field does not span the supercell basis",
            ));
        }
        // `I2 x U`: column `s m + q n + b` is the Bloch sum of primitive orbital `b`, momentum `q`,
        // spin `s`.
        let translations = supercell.cell_translations();
        let norm = R::ONE / R::constant(nk as f64).root();
        let mut u = DMatrix::<Complex<R>>::zeros(n, n);
        let mut momenta = Vec::with_capacity(nk);
        for q0 in 0..mesh[0] {
            for q1 in 0..mesh[1] {
                for q2 in 0..mesh[2] {
                    let q = momenta.len();
                    momenta.push([q0, q1, q2]);
                    for mu in 0..m {
                        let t = translations[cells.cell[mu]];
                        // The angle is the geometry of the mesh, rounded once; the phase is
                        // formed in the scalar of the run.
                        let angle = R::constant(
                            2. * PI
                                * (q0 as f64 * t[0] / mesh[0] as f64
                                    + q1 as f64 * t[1] / mesh[1] as f64
                                    + q2 as f64 * t[2] / mesh[2] as f64),
                        );
                        let phase = Complex::new(norm * angle.cos(), norm * angle.sin());
                        for s in 0..2 {
                            u[(s * m + mu, s * m + q * np + cells.orbital[mu])] = phase;
                        }
                    }
                }
            }
        }
        let levels = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            n,
            self.energies[0].iter().map(|v| Complex::new(*v, R::ZERO)),
        ));
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let fock = u.adjoint() * coefficients * levels * coefficients.adjoint() * &u;
        let momentum_of = |r: usize| (r % m) / np;
        // A block coupling the rounding of the scalar's arithmetic is not a broken symmetry.
        let coupling = mandacaru_math::gemm::raised_tolerance::<R>(1e-6, 64);
        for r in 0..n {
            for c in 0..n {
                if momentum_of(r) != momentum_of(c)
                    && nalgebra::ComplexField::modulus(fock[(r, c)]) > coupling
                {
                    return Err(invalid(
                        "the spinor mean-field Fock matrix breaks crystal translation symmetry across k-blocks",
                    ));
                }
            }
        }
        let mut orbitals = Vec::with_capacity(n);
        for (q, &k) in momenta.iter().enumerate() {
            let slots: Vec<usize> = (0..2)
                .flat_map(|s| (0..np).map(move |b| s * m + q * np + b))
                .collect();
            let block = DMatrix::from_fn(2 * np, 2 * np, |i, j| fock[(slots[i], slots[j])]);
            let (values, vectors) = eigen((&block + block.adjoint()) * half)?;
            for b in 0..2 * np {
                let column: Vec<Complex<R>> = (0..n)
                    .map(|row| {
                        slots
                            .iter()
                            .enumerate()
                            .map(|(i, &slot)| u[(row, slot)] * vectors[(i, b)])
                            .sum()
                    })
                    .collect();
                orbitals.push((values[b], k, b, column));
            }
        }
        orbitals.sort_by(|a, b| {
            a.0.total_order(b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        // Canonical spinor slot layout: pair `p` occupies slots `p` and `m + p`, so the reference
        // determinant occupies `[0..n_a, m..m + n_b]`, the `n_e` lowest-energy Bloch spinors.
        let mut bloch = DMatrix::<Complex<R>>::zeros(n, n);
        let mut labels = vec![[0i64; 3]; n];
        let mut sorted_energies = Vec::with_capacity(n);
        for (idx, (energy, k, _, values)) in orbitals.into_iter().enumerate() {
            sorted_energies.push(energy);
            let slot = if idx % 2 == 0 { idx / 2 } else { m + idx / 2 };
            labels[slot] = [k[0] as i64, k[1] as i64, k[2] as i64];
            for (row, v) in values.into_iter().enumerate() {
                bloch[(row, slot)] = v;
            }
        }

        // The double-group characters of the Bloch spinors (`symmetry` in the active space).
        let mut characters = None;
        if wants_symmetry {
            // Each exactly degenerate cluster of occupied, or of empty, spinors is turned into
            // eigenvectors of the point-group operations (as the spin-free bands are), in the
            // order of the energies; the occupied and the empty spinors of one cluster (an odd
            // electron count) are told apart, as turning them would change the reference.
            let electrons = self.particles[0] + self.particles[1];
            let order: Vec<usize> = (0..n)
                .map(|s| if s % 2 == 0 { s / 2 } else { m + s / 2 })
                .collect();
            // The levels as reported (the clusters are read off numbers, not computed with).
            let keyed: Vec<f64> = sorted_energies
                .iter()
                .enumerate()
                .map(|(s, e)| {
                    if s < electrons {
                        e.report()
                    } else {
                        e.report() + 1e3
                    }
                })
                .collect();
            let detection = super::symmetry::supercell_detection(integrals)?;
            let mut sorted = DMatrix::from_fn(n, n, |r, c| bloch[(r, order[c])]);
            let initial =
                super::symmetry::spinor_periodic_representations(integrals, &detection, &sorted)?;
            let sorted_momenta: Vec<[i64; 3]> = order.iter().map(|&c| labels[c]).collect();
            // Every cluster is offered the operations that keep all the momenta, so that two
            // clusters never pick different spin axes among the lifts that anticommute.
            let kept = super::symmetry::operations_keeping_every_momentum(
                &initial.matrices,
                &sorted_momenta,
            );
            super::symmetry::symmetrize_degenerate_blocks(
                &keyed,
                Some(&sorted_momenta),
                &mut sorted,
                &kept,
            )?;
            for (a, &c) in order.iter().enumerate() {
                bloch.set_column(c, &sorted.column(a));
            }
            characters = Some(super::symmetry::spinor_periodic_representations(
                integrals, &detection, &bloch,
            )?);
        }
        let attach = |model: &mut crate::transform::Model<R>, active: &[usize]| -> Result<()> {
            if let Some(reps) = &characters {
                model.crystal_point_symmetry = super::symmetry::verified_point_symmetry(
                    &reps.labels,
                    &reps.matrices,
                    active,
                    model,
                )?;
            }
            Ok(())
        };

        if specification.is_none() && matches!(representation, Representation::Dense) {
            let basis = BlochBasis {
                mesh,
                sums: &u,
                momentum_of: &momentum_of,
            };
            let mut model = self.build_model_from_orbitals(integrals, &bloch, Some(&basis))?;
            attach(&mut model, &(0..n).collect::<Vec<_>>())?;
            model.bloch_orbitals = Some(bloch);
            let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, labels)?;
            return Ok((Arc::new(model), momentum));
        }

        let spec_str = specification.unwrap_or("{}");
        let spec: Value = serde_json::from_str(spec_str).map_err(|e| invalid(e.to_string()))?;
        let object = spec
            .as_object()
            .ok_or_else(|| invalid("active_space must be an object"))?;
        if object.keys().any(|k| {
            ![
                "method",
                "orbitals",
                "threshold",
                "frozen",
                "symmetry",
                "correlating_pairs",
                "pno_cutoff",
                "full_domains",
                "amplitude_tolerance",
            ]
            .contains(&k.as_str())
        }) {
            return Err(invalid("unknown active_space option"));
        }
        let unsupported = |what: &str| {
            mandacaru_math::Error::Unsupported(format!(
                "{what} is not available for an active space of a k-space spinor reference"
            ))
        };
        let method_name = if spec["method"].is_null() {
            "energy"
        } else {
            spec["method"]
                .as_str()
                .ok_or_else(|| invalid("active-space method must be a string"))?
        };
        let Some(method) = ActiveSpaceMethod::parse(method_name) else {
            return Err(invalid(format!(
                "unknown active-space method {method_name:?}; expected 'energy' or 'mp2'"
            )));
        };
        if method == ActiveSpaceMethod::DlpnoMp2 {
            return Err(unsupported("the selection method \"dlpno-mp2\""));
        }
        let threshold = match &spec["threshold"] {
            Value::Null | Value::Bool(false) => None,
            Value::Bool(true) => Some(1e-3),
            v => Some(
                v.as_f64()
                    .filter(|v| v.is_finite() && *v > 0. && *v < 2.)
                    .ok_or_else(|| {
                        invalid("occupation threshold must be positive and below two")
                    })?,
            ),
        };
        if threshold.is_some() && method == ActiveSpaceMethod::Energy {
            return Err(invalid("an occupation threshold requires MP2 ranking"));
        }
        if method != ActiveSpaceMethod::Energy && spec["orbitals"].is_array() {
            return Err(invalid("explicit orbital indices require energy ordering"));
        }
        if method != ActiveSpaceMethod::Energy && wants_symmetry {
            return Err(unsupported(
                "point-group symmetry labeling with MP2 natural-orbital selection",
            ));
        }
        for key in [
            "correlating_pairs",
            "pno_cutoff",
            "full_domains",
            "amplitude_tolerance",
        ] {
            if !matches!(spec[key], Value::Null | Value::Bool(false)) {
                return Err(unsupported(&format!("the option {key:?}")));
            }
        }
        if specification.is_some() && !self.converged {
            return Err(invalid(
                "active spaces require a converged mean-field state",
            ));
        }
        let electrons = self.particles[0] + self.particles[1];
        let full = electrons / 2;
        let occupied_pairs = electrons.div_ceil(2);
        let mut frozen = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(s) if s == "auto" => (0..core_orbitals(integrals)).collect(),
            value => indices(value, m)?,
        };
        if frozen.iter().any(|&k| k >= full) {
            return Err(invalid("frozen Kramers pairs must be fully occupied"));
        }
        let mut mp2_rotation = DMatrix::<Complex<R>>::identity(n, n);
        let mut mp2_occupations = Vec::new();
        let mut mp2_energy = None;
        let mut mp2_occ_density = None;
        if method == ActiveSpaceMethod::Mp2 {
            let eri = R::whole_eri(integrals)?;
            let mp2 = crate::correlation::spinor_natural_orbitals(
                &integrals.context,
                &eri,
                &bloch,
                &sorted_energies,
                electrons,
                R::constant(integrals.exchange_madelung()?),
                Some((mesh, &labels)),
            )?;
            bloch = &bloch * &mp2.rotation;
            if let Some(rm) = mp2.rotated_momenta {
                labels = rm;
            }
            mp2_rotation = mp2.rotation;
            mp2_occupations = mp2.pair_occupations;
            mp2_energy = Some(mp2.correlation_energy);
            mp2_occ_density = Some(mp2.occupied_density);
            if let Some(t) = threshold {
                for (k, &occ) in mp2_occupations[..full].iter().enumerate() {
                    if R::constant(2.) - occ < R::constant(t) && !frozen.contains(&k) {
                        frozen.push(k);
                    }
                }
                frozen.sort_unstable();
            }
        }
        let candidates: Vec<usize> = (0..m).filter(|k| !frozen.contains(k)).collect();
        let mut active: Vec<usize> = match &spec["orbitals"] {
            Value::Null => candidates,
            Value::Array(_) => indices(&spec["orbitals"], m)?,
            Value::Number(num) => {
                let count = num
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&c| c > 0 && c <= candidates.len())
                    .ok_or_else(|| {
                        invalid("active count exceeds remaining Kramers pairs or is zero")
                    })?;
                candidates[..count].to_vec()
            }
            Value::Object(counts) => {
                if counts
                    .keys()
                    .any(|k| !["occupied", "virtual"].contains(&k.as_str()))
                {
                    return Err(invalid("orbital counts accept occupied and virtual"));
                }
                let available = occupied_pairs - frozen.len();
                let get = |key: &str, default: usize| -> Result<usize> {
                    counts.get(key).map_or(Ok(default), |v| {
                        v.as_u64()
                            .and_then(|i| usize::try_from(i).ok())
                            .filter(|&i| i <= default)
                            .ok_or_else(|| invalid("active count exceeds available Kramers pairs"))
                    })
                };
                let keep = get("occupied", available)?;
                let virtuals = get("virtual", m - occupied_pairs)?;
                let extra: Vec<usize> = (0..full)
                    .filter(|k| !frozen.contains(k))
                    .take(available - keep)
                    .collect();
                if extra.len() != available - keep {
                    return Err(invalid(
                        "the half-filled Kramers pair cannot be frozen: keep at least one occupied pair",
                    ));
                }
                frozen.extend(extra);
                frozen.sort_unstable();
                (0..occupied_pairs + virtuals)
                    .filter(|k| !frozen.contains(k))
                    .collect()
            }
            _ => return Err(invalid("invalid active orbital selection")),
        };
        if let Some(t) = threshold {
            active.retain(|&k| k < occupied_pairs || mp2_occupations[k] >= R::constant(t));
        }
        if active.is_empty()
            || active.iter().any(|k| frozen.contains(k))
            || (0..occupied_pairs).any(|k| !frozen.contains(&k) && !active.contains(&k))
        {
            return Err(invalid(
                "occupied Kramers pairs must be frozen or active, and the active space must be nonempty",
            ));
        }
        let _ = mp2_occ_density;
        // No exactly degenerate group of Bloch spinors / natural pairs may be cut.
        if method == ActiveSpaceMethod::Mp2 {
            let role_pair = |k: usize| {
                if frozen.contains(&k) {
                    0
                } else if active.contains(&k) {
                    1
                } else {
                    2
                }
            };
            for group in clusters(&mp2_occupations, &[(0..m).collect()])? {
                if group.iter().any(|&k| role_pair(k) != role_pair(group[0])) {
                    return Err(mandacaru_math::Error::Unsupported(format!(
                        "the active space splits an exactly degenerate group of Bloch natural \
                         spinor pairs (Kramers pairs {group:?}, occupation {:.9}): choose an \
                         active space that keeps the group whole",
                        mp2_occupations[group[0]].report(),
                    )));
                }
            }
        } else {
            let role = |spinor: usize| {
                let k = spinor / 2;
                if frozen.contains(&k) {
                    0
                } else if active.contains(&k) {
                    1
                } else {
                    2
                }
            };
            for group in clusters(&sorted_energies, &[(0..n).collect()])? {
                if group.iter().any(|&s| role(s) != role(group[0])) {
                    return Err(mandacaru_math::Error::Unsupported(format!(
                        "the active space splits an exactly degenerate group of Bloch spinors \
                         (spinors {group:?}, level {:.9} Ha, Kramers pairs {:?}): choose an active \
                         space that keeps the group whole",
                        sorted_energies[group[0]].report(),
                        group
                            .iter()
                            .map(|s| s / 2)
                            .collect::<std::collections::BTreeSet<_>>()
                    )));
                }
            }
        }
        let ctx = &integrals.context;
        let slots = |pairs: &[usize]| -> Vec<usize> {
            pairs
                .iter()
                .copied()
                .chain(pairs.iter().map(|&k| m + k))
                .collect()
        };
        let (core, kept) = (slots(&frozen), slots(&active));
        let mut model = match representation {
            Representation::Dense => {
                let mut selected: Vec<usize> = frozen.iter().chain(&active).copied().collect();
                selected.sort_unstable();
                let columns = slots(&selected);
                let selected_orbitals =
                    DMatrix::from_fn(n, columns.len(), |r, c| bloch[(r, columns[c])]);
                let basis = BlochBasis {
                    mesh,
                    sums: &u,
                    momentum_of: &momentum_of,
                };
                let (one, two) = self.model_tensors(integrals, &selected_orbitals, Some(&basis))?;
                let mut reference = crate::transform::Model::with_two(
                    ctx,
                    selected.len(),
                    [electrons.div_ceil(2), electrons / 2],
                    one,
                    two,
                    integrals.nuclear,
                    true,
                )?;
                reference.exchange_madelung = R::constant(integrals.exchange_madelung()?);
                let position = |k: &usize| selected.iter().position(|s| s == k).unwrap_or(0);
                reference.reduce(
                    ctx,
                    &frozen.iter().map(position).collect::<Vec<_>>(),
                    &active.iter().map(position).collect::<Vec<_>>(),
                )?
            }
            Representation::DoubleFactorized { truncation } => {
                let columns: Vec<usize> = core.iter().chain(&kept).copied().collect();
                let selected_orbitals =
                    DMatrix::from_fn(n, columns.len(), |r, c| bloch[(r, columns[c])]);
                let eri = R::whole_eri(integrals)?;
                let basis = BlochBasis {
                    mesh,
                    sums: &u,
                    momentum_of: &momentum_of,
                };
                let blocks = basis.blocks(&selected_orbitals)?;
                let (factorized, terms) = SpinorFactorized::from_eri_in_blocks(
                    ctx,
                    &eri,
                    &selected_orbitals,
                    core.len(),
                    truncation,
                    &blocks,
                )?;
                let size = kept.len();
                let h = selected_orbitals.adjoint()
                    * integrals.core_operator(self.method)?
                    * &selected_orbitals;
                let mut constant = integrals.nuclear + terms.constant;
                constant += running_sum((0..core.len()).map(|i| h[(i, i)].re));
                let mut one = ctx.allocate::<Complex<R>>(product(&[size, size])?)?;
                for p in 0..size {
                    for q in 0..size {
                        one.as_mut_slice()[p * size + q] =
                            h[(core.len() + p, core.len() + q)] + terms.one[p * size + q];
                    }
                }
                let rest = electrons - core.len();
                let mut model = crate::transform::Model::spinor_double_factorized(
                    ctx,
                    [rest.div_ceil(2), rest / 2],
                    one,
                    factorized,
                    constant,
                )?;
                model.exchange_madelung = R::constant(integrals.exchange_madelung()?);
                model
            }
        };
        let active_k: Vec<[i64; 3]> = kept.iter().map(|&idx| labels[idx]).collect();
        attach(&mut model, &kept)?;
        model.orbital_indices = kept;
        model.frozen_indices = core;
        model.bloch_orbitals = Some(bloch);
        if let Some(energy) = mp2_energy {
            model.orbital_rotation = Some(Arc::new(crate::transform::OrbitalRotation {
                matrix: mp2_rotation,
                occupations: mp2_occupations,
                correlation_energy: energy,
                local: None,
                _memory: ctx.reserve(
                    product(&[n, n, 16])?
                        .checked_add(product(&[m, 8])?)
                        .ok_or(mandacaru_math::Error::Overflow)?,
                )?,
            }));
        }
        let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, active_k)?;
        Ok((Arc::new(model), momentum))
    }

    /// Builds the `k`-space Bloch [`Model`] and [`CrystalMomentum`] supporting both `rhf` and `uhf`
    /// references as well as optional active-space JSON specifications and two-body representations.
    pub fn bloch_model(
        &self,
        integrals: &MolecularIntegrals<R>,
        specification: Option<&str>,
        representation: crate::double_factorized::Representation,
    ) -> Result<(
        Arc<crate::transform::Model<R>>,
        mandacaru_algebra::CrystalMomentum,
    )> {
        use crate::double_factorized::{DoubleFactorized, Representation};
        use crate::{scf, transform};
        use serde_json::Value;

        if self.method == SpinRep::Spinor {
            return self.spinor_bloch_model(integrals, specification, representation);
        }
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let supercell = integrals.supercell.as_ref().ok_or_else(|| {
            invalid("crystal_orbitals='k-space' needs a periodic supercell calculation")
        })?;
        let m = integrals.m();
        let cells = supercell.orbital_cells(&integrals.basis)?;
        let np = cells.n_primitive;
        let nk = supercell.n_cells();
        let mesh = supercell.mesh;
        if self.model_orbitals.shape() != (m, m)
            || self.energies.is_empty()
            || self.energies[0].len() != m
        {
            return Err(invalid("the mean field does not span the supercell basis"));
        }
        let translations = supercell.cell_translations();
        let norm = R::ONE / R::constant(nk as f64).root();
        let mut u = DMatrix::<Complex<R>>::zeros(m, m);
        let mut q_coords = Vec::with_capacity(nk);
        for q0 in 0..mesh[0] {
            for q1 in 0..mesh[1] {
                for q2 in 0..mesh[2] {
                    let q_idx = q_coords.len();
                    q_coords.push([q0, q1, q2]);
                    for mu in 0..m {
                        let t = translations[cells.cell[mu]];
                        // The angle is the geometry of the mesh, rounded once; the phase is
                        // formed in the scalar of the run.
                        let angle = R::constant(
                            2. * PI
                                * (q0 as f64 * t[0] / mesh[0] as f64
                                    + q1 as f64 * t[1] / mesh[1] as f64
                                    + q2 as f64 * t[2] / mesh[2] as f64),
                        );
                        u[(mu, q_idx * np + cells.orbital[mu])] =
                            Complex::new(norm * angle.cos(), norm * angle.sin());
                    }
                }
            }
        }
        let half = Complex::new(R::constant(0.5), R::ZERO);
        // A block coupling the rounding of the scalar's arithmetic is not a broken symmetry.
        let coupling = mandacaru_math::gemm::raised_tolerance::<R>(1e-6, 64);
        let check_bloch_symmetry = |op_bloch: &DMatrix<Complex<R>>, label: &str| -> Result<()> {
            for r in 0..m {
                for col in 0..m {
                    if r / np != col / np
                        && nalgebra::ComplexField::modulus(op_bloch[(r, col)]) > coupling
                    {
                        return Err(invalid(format!(
                            "{label} breaks crystal translation symmetry across k-blocks"
                        )));
                    }
                }
            }
            Ok(())
        };
        let op_bloch = if self.method == SpinRep::Unrestricted {
            if self.densities.len() != 2 {
                return Err(invalid(
                    "unrestricted Bloch model requires alpha and beta densities",
                ));
            }
            let d_alpha = u.adjoint() * &self.densities[0] * &u;
            let d_beta = u.adjoint() * &self.densities[1] * &u;
            check_bloch_symmetry(&d_alpha, "unrestricted alpha density")?;
            check_bloch_symmetry(&d_beta, "unrestricted beta density")?;
            -(d_alpha + d_beta)
        } else {
            let diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                self.energies[0].iter().map(|v| Complex::new(*v, R::ZERO)),
            ));
            let f_low = &self.model_orbitals * diag * self.model_orbitals.adjoint();
            let f_bloch = u.adjoint() * f_low * &u;
            check_bloch_symmetry(&f_bloch, "mean-field Fock matrix")?;
            f_bloch
        };
        let mut orbitals = Vec::with_capacity(m);
        for (q_idx, &k) in q_coords.iter().enumerate() {
            let block = op_bloch.view((q_idx * np, q_idx * np), (np, np));
            let herm = (block + block.adjoint()) * half;
            let (vals, vecs) = eigen(herm)?;
            let full_vecs = u.columns(q_idx * np, np) * vecs;
            for b in 0..np {
                let col: Vec<Complex<R>> = (0..m).map(|row| full_vecs[(row, b)]).collect();
                orbitals.push((vals[b], k, b, col));
            }
        }
        orbitals.sort_by(|a, b| {
            a.0.total_order(b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut c_bloch = DMatrix::<Complex<R>>::zeros(m, m);
        let mut orbital_k = Vec::with_capacity(m);
        let mut sorted_vals = Vec::with_capacity(m);
        for (col_idx, (val, k, _, col)) in orbitals.into_iter().enumerate() {
            sorted_vals.push(val);
            orbital_k.push([k[0] as i64, k[1] as i64, k[2] as i64]);
            for (row_idx, v) in col.into_iter().enumerate() {
                c_bloch[(row_idx, col_idx)] = v;
            }
        }
        // The supercell's operations are detected once (`space_group::detect`) for both passes.
        let detection = super::symmetry::supercell_detection(integrals)?;
        let initial_reps =
            super::symmetry::periodic_representations(integrals, &detection, &c_bloch)?;
        // The levels as reported: the clusters are read off numbers, not computed with.
        let reported: Vec<f64> = sorted_vals.iter().map(|v| v.report()).collect();
        super::symmetry::symmetrize_degenerate_blocks(
            &reported,
            Some(&orbital_k),
            &mut c_bloch,
            &initial_reps.matrices,
        )?;
        let reps = super::symmetry::periodic_representations(integrals, &detection, &c_bloch)?;
        let attach_crystal_symmetry = |model: &mut crate::transform::Model<R>,
                                       reps: &super::symmetry::PeriodicRepresentations<R>,
                                       active_indices: &[usize]|
         -> Result<()> {
            let mut pos_of = vec![None; m];
            for (local, &orig) in active_indices.iter().enumerate() {
                pos_of[orig] = Some(local);
            }
            model.orbital_symmetry_sets = reps
                .orbital_symmetry
                .sets
                .iter()
                .filter_map(|set| {
                    let mapped: Vec<usize> = set.iter().filter_map(|&idx| pos_of[idx]).collect();
                    (!mapped.is_empty()).then_some(mapped)
                })
                .collect();
            model.crystal_point_symmetry = super::symmetry::verified_point_symmetry(
                &reps.labels,
                &reps.matrices,
                active_indices,
                model,
            )?;
            Ok(())
        };

        // The k-space tensors skip the elements the crystal momentum forbids.
        let block_of = |column: usize| column / np;
        let basis = BlochBasis {
            mesh,
            sums: &u,
            momentum_of: &block_of,
        };

        if specification.is_none() && matches!(representation, Representation::Dense) {
            let mut model = self.build_model_from_orbitals(integrals, &c_bloch, Some(&basis))?;
            let full_active: Vec<usize> = (0..m).collect();
            attach_crystal_symmetry(&mut model, &reps, &full_active)?;
            model.bloch_orbitals = Some(c_bloch);
            let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, orbital_k)?;
            return Ok((Arc::new(model), momentum));
        }

        let spec_str = specification.unwrap_or("{}");
        let spec: Value = serde_json::from_str(spec_str).map_err(|e| invalid(e.to_string()))?;
        let object = spec
            .as_object()
            .ok_or_else(|| invalid("active_space must be an object"))?;
        if object.keys().any(|k| {
            !["method", "orbitals", "threshold", "frozen", "symmetry"].contains(&k.as_str())
        }) {
            return Err(invalid(
                "crystal_orbitals='k-space' active_space accepts method, orbitals, threshold, frozen, and symmetry",
            ));
        }
        let method_name = if spec["method"].is_null() {
            "energy"
        } else {
            spec["method"]
                .as_str()
                .ok_or_else(|| invalid("active-space method must be a string"))?
        };
        let Some(method) = crate::active::ActiveSpaceMethod::parse(method_name) else {
            return Err(invalid(format!(
                "unknown active-space method {method_name:?}; expected 'energy' or 'mp2'"
            )));
        };
        if method == crate::active::ActiveSpaceMethod::DlpnoMp2 {
            return Err(mandacaru_math::Error::Unsupported(
                "crystal_orbitals='k-space' active spaces support method='energy' and method='mp2'"
                    .into(),
            ));
        }
        let threshold = match &spec["threshold"] {
            Value::Null | Value::Bool(false) => None,
            Value::Bool(true) => Some(1e-3),
            v => Some(
                v.as_f64()
                    .filter(|v| v.is_finite() && *v > 0. && *v < 2.)
                    .ok_or_else(|| {
                        invalid("occupation threshold must be positive and below two")
                    })?,
            ),
        };
        if threshold.is_some() && method == crate::active::ActiveSpaceMethod::Energy {
            return Err(invalid("an occupation threshold requires MP2 ranking"));
        }
        if method != crate::active::ActiveSpaceMethod::Energy && spec["orbitals"].is_array() {
            return Err(invalid("explicit orbital indices require energy ordering"));
        }
        if method != crate::active::ActiveSpaceMethod::Energy
            && self.method == SpinRep::Unrestricted
        {
            return Err(mandacaru_math::Error::Unsupported(
                "crystal_orbitals='k-space' MP2 active spaces require a restricted or spinor reference"
                    .into(),
            ));
        }
        let symmetry = spec["symmetry"].as_bool().unwrap_or(false);
        if !spec["symmetry"].is_null() && spec["symmetry"].as_bool().is_none() {
            return Err(invalid("active-space symmetry must be a boolean"));
        }
        let occupied = self.particles[0].max(self.particles[1]);
        let doubly = self.particles[0].min(self.particles[1]);
        let mut frozen: Vec<usize> = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(s) if s == "auto" => vec![],
            Value::Array(items) => {
                let mut seen = vec![false; m];
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let i = item
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|&i| i < m)
                        .ok_or_else(|| invalid("frozen orbital index out of range"))?;
                    if seen[i] {
                        return Err(invalid("duplicate frozen orbital index"));
                    }
                    seen[i] = true;
                    out.push(i);
                }
                out
            }
            _ => {
                return Err(invalid(
                    "frozen must be a list of orbital indices or 'auto'",
                ))
            }
        };
        if frozen.iter().any(|&i| i >= doubly) {
            return Err(invalid("frozen orbitals must be doubly occupied"));
        }
        let mut mp2_rotation = DMatrix::<Complex<R>>::identity(m, m);
        let mut mp2_occupations = Vec::new();
        let mut mp2_energy = None;
        let mut mp2_occ_density = None;
        if method == crate::active::ActiveSpaceMethod::Mp2 {
            let eri = R::whole_eri(integrals)?;
            let mp2 = crate::correlation::complex_natural_orbitals(
                &integrals.context,
                &eri,
                &c_bloch,
                &sorted_vals,
                occupied,
                R::constant(integrals.exchange_madelung()?),
                Some((mesh, &orbital_k)),
            )?;
            c_bloch = &c_bloch * &mp2.rotation;
            if let Some(vm) = mp2.virtual_momenta {
                for (a, k) in vm.into_iter().enumerate() {
                    orbital_k[occupied + a] = k;
                }
            }
            mp2_rotation = mp2.rotation;
            mp2_occupations.extend_from_slice(&mp2.occupied_occupations);
            mp2_occupations.extend_from_slice(&mp2.virtual_occupations);
            mp2_energy = Some(mp2.correlation_energy);
            mp2_occ_density = Some(mp2.occupied_density);
            if let Some(t) = threshold {
                for (i, &occ) in mp2_occupations[..doubly].iter().enumerate() {
                    if R::constant(2.) - occ < R::constant(t) && !frozen.contains(&i) {
                        frozen.push(i);
                    }
                }
                frozen.sort_unstable();
            }
        }
        let mut active: Vec<usize> = match &spec["orbitals"] {
            Value::Null => (0..m).filter(|i| !frozen.contains(i)).collect(),
            Value::Array(items) => {
                let mut seen = vec![false; m];
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let i = item
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|&i| i < m)
                        .ok_or_else(|| invalid("active orbital index out of range"))?;
                    if seen[i] {
                        return Err(invalid("duplicate active orbital index"));
                    }
                    seen[i] = true;
                    out.push(i);
                }
                out.sort_unstable();
                out
            }
            Value::Number(num) => {
                let count = num
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&n| n > 0 && n <= m - frozen.len())
                    .ok_or_else(|| invalid("active orbital count is out of range"))?;
                let mut selected: Vec<usize> =
                    (0..occupied).filter(|i| !frozen.contains(i)).collect();
                if selected.len() > count {
                    return Err(invalid(
                        "active orbital count must hold every unfrozen occupied orbital",
                    ));
                }
                for virt in occupied..m {
                    if selected.len() >= count {
                        break;
                    }
                    if !frozen.contains(&virt) {
                        selected.push(virt);
                    }
                }
                selected
            }
            _ => {
                return Err(invalid(
                    "active orbitals must be a count or list of indices",
                ))
            }
        };
        if let Some(t) = threshold.filter(|_| !symmetry) {
            active.retain(|&i| i < occupied || mp2_occupations[i] >= R::constant(t));
        }
        // Two levels are one cluster within 1e-7 as entered, never within less than the rounding
        // of the scalar that made them.
        let degenerate = mandacaru_math::gemm::raised_tolerance::<R>(1e-7, 64);
        if symmetry && !active.is_empty() {
            let mut expanded = active.clone();
            if method == crate::active::ActiveSpaceMethod::Mp2 {
                for &idx in &active {
                    let occ = mp2_occupations[idx];
                    for j in 0..m {
                        if !frozen.contains(&j)
                            && (mp2_occupations[j] - occ).mag() <= degenerate
                            && !expanded.contains(&j)
                        {
                            expanded.push(j);
                        }
                    }
                }
            } else {
                for &idx in &active {
                    let e = sorted_vals[idx];
                    if let Some(set) = reps.orbital_symmetry.sets.iter().find(|s| s.contains(&idx))
                    {
                        for &j in set {
                            if !frozen.contains(&j) && !expanded.contains(&j) {
                                expanded.push(j);
                            }
                        }
                    }
                    for j in 0..m {
                        if !frozen.contains(&j)
                            && (sorted_vals[j] - e).mag() <= degenerate
                            && !expanded.contains(&j)
                        {
                            expanded.push(j);
                        }
                    }
                }
            }
            expanded.sort_unstable();
            active = expanded;
        }
        if active.is_empty()
            || active.iter().any(|i| frozen.contains(i))
            || (0..occupied).any(|i| !frozen.contains(&i) && !active.contains(&i))
        {
            return Err(invalid(
                "occupied orbitals must be frozen or active, and the Bloch active space must be nonempty",
            ));
        }
        if let Some(density) = mp2_occ_density {
            let keep: Vec<usize> = (0..doubly).filter(|i| !frozen.contains(i)).collect();
            if !keep.is_empty() {
                let mut by_k: std::collections::BTreeMap<[i64; 3], Vec<usize>> =
                    std::collections::BTreeMap::new();
                for &i in &keep {
                    by_k.entry(orbital_k[i]).or_default().push(i);
                }
                let orig_bloch = c_bloch.clone();
                let orig_rot = mp2_rotation.clone();
                for (_, indices) in by_k {
                    let sub = DMatrix::from_fn(indices.len(), indices.len(), |r, c| {
                        density[(indices[r], indices[c])]
                    });
                    let herm = (&sub + sub.adjoint()) * half;
                    let (vals, vecs) = eigen(herm)?;
                    let len = indices.len();
                    for (j, &target) in indices.iter().enumerate() {
                        let src_col = len - 1 - j;
                        mp2_occupations[target] = vals[src_col];
                        let mut new_col = DMatrix::<Complex<R>>::zeros(m, 1);
                        let mut new_rot = DMatrix::<Complex<R>>::zeros(m, 1);
                        for (r, &source) in indices.iter().enumerate() {
                            new_col += orig_bloch.column(source) * vecs[(r, src_col)];
                            new_rot += orig_rot.column(source) * vecs[(r, src_col)];
                        }
                        c_bloch.set_column(target, &new_col.column(0));
                        mp2_rotation.set_column(target, &new_rot.column(0));
                    }
                }
            }
        }

        // Levels of different momenta that are one degenerate level (`k` with `-k`, a star of
        // `k`) differ by rounding alone, so their order is the rounding's. Where the frozen,
        // active and deleted orbitals cut such a level, its members are put in momentum order,
        // so that the cut takes the same ones on every run; a level kept whole is not touched.
        let mut reordered = false;
        if method == crate::active::ActiveSpaceMethod::Energy {
            let tolerance = crate::frame::degeneracy_tolerance::<R>();
            let class = |i: usize| (frozen.contains(&i), active.contains(&i));
            let mut order: Vec<usize> = (0..m).collect();
            let mut start = 0;
            for end in 1..=m {
                if end == m || (sorted_vals[end] - sorted_vals[end - 1]).mag() > tolerance {
                    if (start..end).any(|i| class(i) != class(start)) {
                        order[start..end].sort_by_key(|&i| orbital_k[i]);
                    }
                    start = end;
                }
            }
            if order.iter().enumerate().any(|(to, &from)| to != from) {
                c_bloch = DMatrix::from_fn(m, m, |r, c| c_bloch[(r, order[c])]);
                orbital_k = order.iter().map(|&i| orbital_k[i]).collect();
                reordered = true;
            }
        }

        let ctx = &integrals.context;
        let eri = R::whole_eri(integrals)?;
        let c_active = DMatrix::from_fn(m, active.len(), |r, c| c_bloch[(r, active[c])]);
        let h_full = DMatrix::from_fn(m, m, |i, j| {
            Complex::new(integrals.one.as_slice()[i * m + j], R::ZERO)
        });
        let mut effective = h_full.clone();
        let mut constant = integrals.nuclear;
        if !frozen.is_empty() {
            let core = DMatrix::from_fn(m, frozen.len(), |r, c| c_bloch[(r, frozen[c])]);
            let d_core = &core * core.adjoint();
            let (j_mat, k_mat) = scf::jk(&eri, m, &d_core);
            let two = Complex::new(R::constant(2.), R::ZERO);
            let potential = j_mat * two - k_mat;
            constant += (d_core.clone() * (h_full * two + &potential)).trace().re;
            effective += potential;
        }
        let n = active.len();
        let h_act = c_active.adjoint() * effective * &c_active;
        let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
        for i in 0..n {
            for j in 0..n {
                one.as_mut_slice()[i * n + j] = h_act[(i, j)];
            }
        }
        let particles = [
            self.particles[0] - frozen.len(),
            self.particles[1] - frozen.len(),
        ];
        let mut model = match representation {
            Representation::Dense => {
                let two = basis.two_electron(ctx, &eri, &c_active)?;
                transform::Model::with_two(ctx, n, particles, one, two, constant, false)?
            }
            Representation::DoubleFactorized { truncation } => {
                let blocks = basis.blocks(&c_active)?;
                let factorized = DoubleFactorized::from_eri_in_blocks(
                    ctx, &eri, &c_active, truncation, &blocks,
                )?;
                transform::Model::double_factorized(ctx, particles, one, factorized, constant)?
            }
        };
        model.orbital_indices = active.clone();
        model.frozen_indices = frozen;
        model.exchange_madelung = R::constant(integrals.exchange_madelung()?);
        if method == crate::active::ActiveSpaceMethod::Energy {
            let moved = if reordered {
                Some(super::symmetry::periodic_representations(
                    integrals, &detection, &c_bloch,
                )?)
            } else {
                None
            };
            attach_crystal_symmetry(&mut model, moved.as_ref().unwrap_or(&reps), &active)?;
        }
        model.bloch_orbitals = Some(c_bloch);
        if let Some(energy) = mp2_energy {
            model.orbital_rotation = Some(Arc::new(transform::OrbitalRotation {
                matrix: mp2_rotation,
                occupations: mp2_occupations,
                correlation_energy: energy,
                local: None,
                _memory: ctx.reserve(
                    product(&[m, m, 16])?
                        .checked_add(product(&[m, 8])?)
                        .ok_or(mandacaru_math::Error::Overflow)?,
                )?,
            }));
        }
        let active_k: Vec<[i64; 3]> = active.iter().map(|&i| orbital_k[i]).collect();
        let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, active_k)?;
        Ok((Arc::new(model), momentum))
    }
}

/// Correlated quasiparticle bands interpolated from the commensurate mesh onto arbitrary
/// `kpoints` by Fourier-interpolating the quasiparticle shift
/// `Delta_eps(k_mesh) = E^QP(k_mesh) - eps^MF(k_mesh)` over the minimum-image Wigner-Seitz
/// supercell vectors `R` and adding it onto the unfolded mean-field bands `eps^MF(k)`
/// (Decision 2: no clipping, no gap floor).
pub struct CorrelatedBands<T: Scalar = f64> {
    pub eigenvalues: Vec<T>,
    pub spins: usize,
    pub bands: usize,
    pub chemical_potential: T,
    pub removal_edge: T,
    pub addition_edge: T,
}

/// Interpolate the correlated quasiparticle bands onto `kpoints` (fractional, primitive
/// reciprocal lattice) from the Lehmann spectral function on the commensurate mesh. The
/// spectral function, the shift of the quasiparticle energies off the mean-field bands, its
/// Fourier interpolation and the bands are numbers of the run's type `T`, the type of the
/// reference and the model too; the angles of the lattice vectors (geometry) are rounded once and
/// their phases formed in it.
pub fn correlated_bands<T: MolecularReal>(
    ctx: &Context,
    integrals: &MolecularIntegrals<T>,
    mean_field: &crate::MeanField<T>,
    model: &crate::transform::Model<T>,
    state: &crate::spectral::OccupationState<T>,
    kpoints: &[[f64; 3]],
    krylov: usize,
) -> Result<CorrelatedBands<T>> {
    let reference = super::BlochReference::from_molecular(integrals, mean_field)?;
    correlated_bands_on(ctx, &reference, model, state, kpoints, krylov)
}

/// [`correlated_bands`] on the reference of any engine.
pub fn correlated_bands_on<T: MolecularReal>(
    ctx: &Context,
    reference: &super::BlochReference<T>,
    model: &crate::transform::Model<T>,
    state: &crate::spectral::OccupationState<T>,
    kpoints: &[[f64; 3]],
    krylov: usize,
) -> Result<CorrelatedBands<T>> {
    if kpoints.is_empty() {
        return Err(invalid("kpoints cannot be empty"));
    }
    let supercell = &reference.supercell;
    let mesh_kpoints = supercell.kpoints();
    let nk_mesh = mesh_kpoints.len();
    let nk_target = kpoints.len();
    let spectral = bloch_spectral_on(ctx, reference, model, state, &mesh_kpoints, krylov)?;
    let mf_mesh = reference.bands(&mesh_kpoints)?;
    let mf_target = reference.bands(kpoints)?;
    let (qp_energy, _, _) = spectral.summary();
    let (spins, bands, n_prim) = (mf_target.spins, mf_target.bands, spectral.n_primitive);
    let mut delta_mesh = vec![T::ZERO; spins * nk_mesh * bands];
    for s in 0..spins {
        for k_idx in 0..nk_mesh {
            let mut qp_at_k = Vec::with_capacity(bands);
            if model.spinor {
                for nu in 0..n_prim {
                    for spin in 0..2 {
                        qp_at_k.push(qp_energy[(k_idx * n_prim + nu) * 2 + spin]);
                    }
                }
            } else {
                for nu in 0..n_prim {
                    qp_at_k.push(qp_energy[(k_idx * n_prim + nu) * 2 + s]);
                }
            }
            qp_at_k.sort_by(|a, b| a.total_order(*b));
            for b in 0..bands {
                let idx = (s * nk_mesh + k_idx) * bands + b;
                delta_mesh[idx] = qp_at_k[b] - mf_mesh.eigenvalues[idx];
            }
        }
    }
    let ws = supercell.wigner_seitz_vectors();
    let inv_nk = T::ONE / T::constant(nk_mesh as f64);
    let mut eigenvalues: Vec<T> = mf_target.eigenvalues.clone();
    // The phases of the lattice vectors at the mesh and at the target points (the angle is
    // geometry, rounded once into `T`; the phase is formed in it), the same for every band.
    let phase = |k: &[f64; 3], r: &[f64; 3], sign: f64| -> Complex<T> {
        let angle = T::constant(sign * 2.0 * PI * (k[0] * r[0] + k[1] * r[1] + k[2] * r[2]));
        Complex::new(angle.cos(), angle.sin())
    };
    let _phases = ctx.reserve(product(&[
        ws.len(),
        nk_mesh + nk_target,
        size_of::<Complex<T>>(),
    ])?)?;
    let on_mesh: Vec<Vec<Complex<T>>> = ws
        .iter()
        .map(|(r, _)| mesh_kpoints.iter().map(|km| phase(km, r, -1.)).collect())
        .collect();
    let on_target: Vec<Vec<Complex<T>>> = ws
        .iter()
        .map(|(r, _)| kpoints.iter().map(|kt| phase(kt, r, 1.)).collect())
        .collect();
    for s in 0..spins {
        for b in 0..bands {
            let mut delta_r = Vec::with_capacity(ws.len());
            for (w, &(r, weight)) in ws.iter().enumerate() {
                let mut sum = Complex::new(T::ZERO, T::ZERO);
                for k_idx in 0..nk_mesh {
                    let d = delta_mesh[(s * nk_mesh + k_idx) * bands + b];
                    let unit = on_mesh[w][k_idx];
                    sum += Complex::new(d * unit.re, d * unit.im);
                }
                delta_r.push((r, weight, sum * inv_nk));
            }
            for k_idx in 0..nk_target {
                let mut shift = T::ZERO;
                for (w, &(_, weight, dr)) in delta_r.iter().enumerate() {
                    shift += T::constant(weight) * (dr * on_target[w][k_idx]).re;
                }
                eigenvalues[(s * nk_target + k_idx) * bands + b] += shift;
            }
        }
    }
    let (removal_edge, addition_edge) = spectral.edges(1e-8);
    let chemical_potential = spectral.chemical_potential(1e-8);
    Ok(CorrelatedBands {
        eigenvalues,
        spins,
        bands,
        chemical_potential,
        removal_edge,
        addition_edge,
    })
}
