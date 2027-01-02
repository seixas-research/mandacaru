//! The PAW pieces of a screened hybrid on a molecule: the augmentation of the
//! pair densities under `erfc(omega R)/R`, the one-center exchange of the
//! spheres and the frozen short-range semilocal exchange they replace.
//!
//! A pair density of the PAW-LCAO basis is the smooth one on the grid plus the
//! compensation charges `Q g_L Y_LM` plus the one-center remainder `Delta W`.
//! The grid part is screened by the Poisson solver of the hybrid. Here the
//! other two are screened the same way: the shape potential, and with it the
//! grid matrices `W` and the compensation-compensation matrix `U`, is the bare
//! one minus the `erf` part, and `Delta W` is built with the screened radial
//! kernel (see [`mandacaru_paw::screened_atom::screened`]). The semilocal short-range exchange
//! of the reference atom's one-center densities, linearized at its occupations,
//! is the one-body matrix `C V C^T` and the constant `X0 - V . D0`; the hybrid
//! adds `-fraction` times both.
use super::{atom_terms::view, *};
use crate::real::MolecularReal;
use mandacaru_paw::{
    multipole::shape_at, multipole::shape_potential_at_in,
    onecenter_radial::long_range_shape_potential_in, screened_atom::ScreenedAtom,
};

/// What a screened hybrid adds to the Kohn-Sham model of a PAW-LCAO molecule,
/// in the Loewdin-orthonormal frame of the integrals it was built from.
pub struct Screened {
    /// The factors of the short-range augmentation: the compensation charges
    /// under `erfc` and the screened one-center tensor. They extend the grid's
    /// screened Cholesky factors as an `Eri::Augmented` correction.
    pub pairs: Arc<PairCorrection>,
    /// `C V C^T`: the frozen short-range semilocal exchange potential in the basis.
    pub one_body: DMatrix<f64>,
    /// `X0 - V . D0`, summed over the atoms.
    pub constant: f64,
    /// What an open shell adds to the spheres' semilocal exchange.
    pub spin: SpinTerms,
}

/// The spin dependence of the spheres' semilocal short-range exchange: each
/// atom's species tables and its projection on the Loewdin-orthonormal basis.
pub struct SpinTerms {
    atoms: Arc<Vec<ScreenedAtom>>,
    /// `(species, L^T C)` per atom, with `C` the projector coefficients of the basis.
    spheres: Vec<(usize, DMatrix<f64>)>,
    _memory: mandacaru_math::Reservation,
}
impl SpinTerms {
    /// The projection of atom `a`'s frame on the density in the scalar `R`: the stored frame
    /// (the exact widening of a number formed in the scalar of the calculation) rounded once.
    fn frame<R: MolecularReal>(c: &DMatrix<f64>) -> DMatrix<R> {
        c.map(R::constant)
    }

    /// The polarization energy of the spheres (see
    /// [`mandacaru_paw::screened_polarization`]) and its Fock matrices `C V_s C^T`
    /// for the spin densities `up` and `down` of the orthonormal frame, all in the scalar `R` of
    /// the densities.
    pub fn polarization<R: MolecularReal>(
        &self,
        ctx: &Context,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
    ) -> Result<(R, [DMatrix<R>; 2])> {
        let m = up.nrows();
        let mut energy = R::ZERO;
        let mut fock = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
        for (species, c) in &self.spheres {
            let c = Self::frame::<R>(c);
            let terms = R::polarization(
                &self.atoms[*species].polarization,
                ctx,
                &(c.transpose() * up * &c),
                &(c.transpose() * down * &c),
            )?;
            energy += terms.energy;
            fock[0] += &c * terms.up * c.transpose();
            fock[1] += &c * terms.down * c.transpose();
        }
        Ok((energy, fock))
    }

    /// The kernels of the spheres' polarization at the spin densities `up`, `down` of the
    /// orthonormal frame, for [`SphereKernels::apply`].
    pub fn polarization_kernel<R: MolecularReal>(
        &self,
        ctx: &Context,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
    ) -> Result<SphereKernels<R>> {
        let kernels = self
            .spheres
            .iter()
            .map(|(species, c)| {
                let c = Self::frame::<R>(c);
                R::polarization_kernel(
                    &self.atoms[*species].polarization,
                    ctx,
                    &(c.transpose() * up * &c),
                    &(c.transpose() * down * &c),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SphereKernels {
            atoms: self.atoms.clone(),
            spheres: self.spheres.clone(),
            kernels,
        })
    }

    /// The second change of [`Self::polarization`]'s Fock matrices along the spin density
    /// changes `d_up`, `d_down` from `up`, `down` (orthonormal frame): the `t^2` coefficient of
    /// the Fock matrices at `(up + t d_up, down + t d_down)`, half the third derivative of the
    /// polarization contracted twice with the change (before the hybrid's `-fraction`).
    pub fn polarization_second_change<R: MolecularReal>(
        &self,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
        d_up: &DMatrix<R>,
        d_down: &DMatrix<R>,
    ) -> Result<[DMatrix<R>; 2]> {
        let m = up.nrows();
        let mut fock = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
        for (species, c) in &self.spheres {
            let c = Self::frame::<R>(c);
            let project = |d: &DMatrix<R>| c.transpose() * d * &c;
            let [a, b] = R::polarization_second_change(
                &self.atoms[*species].polarization,
                &project(up),
                &project(down),
                &project(d_up),
                &project(d_down),
            )?;
            fock[0] += &c * a * c.transpose();
            fock[1] += &c * b * c.transpose();
        }
        Ok(fock)
    }

    /// The non-collinear polarization energy of the spheres (see
    /// [`mandacaru_paw::screened_polarization`]'s `vector`, the noncollinear gradient functional of
    /// the grid on the radial fields of each sphere) and its channel Fock matrices `C O^a C^T`,
    /// for the four real Pauli components `pauli` (`D_0 = D_uu + D_dd`, ...) of a spinor density
    /// in the orthonormal frame. The energy depends on the state through the components alone, so
    /// the operators are its whole derivative. A collinear density along `z` gives
    /// [`Self::polarization`] with `O^0 +- O^3` its spin matrices.
    pub fn vector_polarization<R: MolecularReal>(
        &self,
        ctx: &Context,
        pauli: &[DMatrix<R>; 4],
    ) -> Result<(R, [DMatrix<R>; 4])> {
        let m = pauli[0].nrows();
        let mut energy = R::ZERO;
        let mut fock: [DMatrix<R>; 4] = std::array::from_fn(|_| DMatrix::zeros(m, m));
        for (species, c) in &self.spheres {
            let c = Self::frame::<R>(c);
            let projected: [DMatrix<R>; 4] =
                std::array::from_fn(|a| c.transpose() * &pauli[a] * &c);
            let terms =
                R::polarization_vector(&self.atoms[*species].polarization, ctx, &projected)?;
            energy += terms.energy;
            for (f, o) in fock.iter_mut().zip(&terms.operators) {
                *f += &c * o * c.transpose();
            }
        }
        Ok((energy, fock))
    }

    /// The kernels of the spheres' non-collinear remainder at the Pauli components `pauli` of the
    /// orthonormal frame, for [`VectorSphereKernels::apply`].
    pub fn vector_polarization_kernel<R: MolecularReal>(
        &self,
        ctx: &Context,
        pauli: &[DMatrix<R>; 4],
    ) -> Result<VectorSphereKernels<R>> {
        let kernels = self
            .spheres
            .iter()
            .map(|(species, c)| {
                let c = Self::frame::<R>(c);
                let projected: [DMatrix<R>; 4] =
                    std::array::from_fn(|a| c.transpose() * &pauli[a] * &c);
                R::polarization_vector_kernel(&self.atoms[*species].polarization, ctx, &projected)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(VectorSphereKernels {
            spin: VectorFrames {
                atoms: self.atoms.clone(),
                spheres: self.spheres.clone(),
            },
            kernels,
        })
    }

    /// Half the second change of [`Self::vector_polarization`]'s channel matrices along `change`
    /// from `pauli` (orthonormal frame): the `t^2` coefficient of the matrices at
    /// `pauli + t change` (before the hybrid's `-fraction`).
    pub fn vector_polarization_second_change<R: MolecularReal>(
        &self,
        ctx: &Context,
        pauli: &[DMatrix<R>; 4],
        change: &[DMatrix<R>; 4],
    ) -> Result<[DMatrix<R>; 4]> {
        let m = pauli[0].nrows();
        let mut fock: [DMatrix<R>; 4] = std::array::from_fn(|_| DMatrix::zeros(m, m));
        for (species, c) in &self.spheres {
            let c = Self::frame::<R>(c);
            let project = |d: &[DMatrix<R>; 4]| -> [DMatrix<R>; 4] {
                std::array::from_fn(|a| c.transpose() * &d[a] * &c)
            };
            let second = R::polarization_vector_second_change(
                &self.atoms[*species].polarization,
                ctx,
                &project(pauli),
                &project(change),
            )?;
            for (f, o) in fock.iter_mut().zip(&second) {
                *f += &c * o * c.transpose();
            }
        }
        Ok(fock)
    }

    /// The spheres' short-range semilocal exchange (all-electron minus smooth,
    /// spherically averaged) at the spin densities `up` and `down`, summed over
    /// the atoms: `(exact, frozen)`, where `exact` evaluates the functional on the
    /// current density and `frozen` is the linearization `X0 + V . (D - D0)` the
    /// hybrid actually uses. Their difference is the frozen model's error.
    pub fn semilocal<R: MolecularReal>(
        &self,
        ctx: &Context,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
    ) -> Result<(R, R)> {
        let (mut exact, mut frozen) = (R::ZERO, R::ZERO);
        for (species, c) in &self.spheres {
            let c = Self::frame::<R>(c);
            let atom = &self.atoms[*species];
            let (p_up, p_down) = (c.transpose() * up * &c, c.transpose() * down * &c);
            exact += R::polarization(&atom.polarization, ctx, &p_up, &p_down)?.unpolarized;
            let linear =
                (atom.v.map(R::constant) + atom.core_exchange.map(R::constant)) * (&p_up + &p_down);
            frozen += R::constant(atom.constant) + linear.trace();
        }
        Ok((exact, frozen))
    }
}

/// The shape potential of the compensation multipole `(l)` of radius `radius` at
/// `distances`, under `erfc(omega r)/r`: the bare potential minus the `erf` part, in the scalar
/// `R` of the distances (the radius and the screening enter rounded once).
fn short_range_potential<R: MolecularReal>(
    ctx: &Context,
    distances: &[R],
    radius: f64,
    l: usize,
    omega: f64,
) -> Result<Vec<R>> {
    let long = long_range_shape_potential_in::<R>(ctx, distances, radius, l, omega)?;
    let radius = R::constant(radius);
    Ok(distances
        .iter()
        .zip(long)
        .map(|(r, long)| shape_potential_at_in(*r, radius, l) - long)
        .collect())
}

impl Setup {
    /// The species-level screened terms at `omega`, built once per value.
    pub(super) fn screened_atoms<R: MolecularReal>(
        &self,
        ctx: &Context,
        omega: f64,
        fraction: f64,
    ) -> Result<Arc<Vec<ScreenedAtom>>> {
        // The terms are formed in the scalar of the calculation: one set per precision.
        let key = (
            omega,
            fraction,
            <R as mandacaru_math::Real>::PRECISION == mandacaru_math::storage::Precision::Float32,
        );
        let mut cache = self
            .screened
            .lock()
            .map_err(|_| invalid("the screened PAW cache is poisoned"))?;
        if let Some((_, atoms)) = cache.iter().find(|(value, _)| *value == key) {
            return Ok(atoms.clone());
        }
        let atoms = Arc::new(
            self.species
                .iter()
                .zip(&self.species_terms)
                .map(|(species, terms)| {
                    R::screened_hybrid_atom(ctx, &view(species), &terms.projectors, omega, fraction)
                })
                .collect::<Result<Vec<_>>>()?,
        );
        cache.push((key, atoms.clone()));
        Ok(atoms)
    }

    /// The screened-hybrid terms of this setup at the geometry of `integrals`.
    pub fn screened_exchange<R: MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
    ) -> Result<Screened> {
        let ctx = &integrals.context;
        let (geometry, grid, basis) = (&integrals.geometry, &integrals.grid, &integrals.basis);
        let (species, atoms, terms) = (&self.species, &self.atoms, &self.species_terms);
        let m = basis.orbitals.len();
        let screened = self.screened_atoms::<R>(ctx, omega, fraction)?;
        let c = atoms
            .iter()
            .enumerate()
            .map(|(a, &s)| {
                projection::<R>(ctx, basis, &species[s], &terms[s], geometry.positions()[a])
            })
            .collect::<Result<Vec<_>>>()?;
        // The terms are formed in the scalar `R` of the calculation: the setup's tables enter
        // rounded once, the geometry (atom positions, grid points) rounded once as it enters, and
        // the products, sums and the eigenproblem are `R`'s; what is kept is stored widened.
        let lift = |matrix: &DMatrix<f64>| matrix.map(R::constant);
        let widen = |matrix: &DMatrix<R>| matrix.map(|v| v.report());
        let c_r: Vec<DMatrix<R>> = c.iter().map(&lift).collect();
        let pos: Vec<[R; 3]> = geometry
            .positions()
            .iter()
            .map(|p| p.map(R::constant))
            .collect();
        let mut multipoles = Vec::new();
        let mut q_r: Vec<DMatrix<R>> = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            for ch in &terms[s].multipoles {
                let q = &c_r[a] * lift(&ch.block) * c_r[a].transpose();
                multipoles.push(GlobalMultipole {
                    atom: a,
                    l: ch.l,
                    m: ch.m,
                });
                q_r.push(q);
            }
        }
        let nch = multipoles.len();
        // What the leaves hold: a frame per atom and a core per one-center leaf, then at most
        // `2 nch` dense matrices, and four matrices of scratch.
        let mut held = product(&[2 * nch + 4, m, m, 8])?;
        for (a, &s) in atoms.iter().enumerate() {
            let r = c[a].ncols();
            held = held
                .checked_add(product(&[m * r + screened[s].factors.len() * r * r, 8])?)
                .ok_or(mandacaru_math::Error::Overflow)?;
        }
        let memory = ctx.reserve(held)?;
        let _workspace = ctx.reserve(
            product(&[nch, m, m, 8, 5])?
                .checked_add(product(&[nch, nch, 8, 12])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let frames: Vec<Arc<DMatrix<f64>>> = c.iter().map(|c| Arc::new(c.clone())).collect();
        let mut leaves: Vec<(f64, Leaf)> = Vec::new();
        let mut one_body = DMatrix::<R>::zeros(m, m);
        let mut constant = R::ZERO;
        for (a, &s) in atoms.iter().enumerate() {
            let atom = &screened[s];
            for (factor, &weight) in atom.factors.iter().zip(&atom.weights) {
                leaves.push((weight, Leaf::centered(frames[a].clone(), factor.clone())?));
            }
            one_body += &c_r[a] * lift(&atom.v) * c_r[a].transpose();
            constant += R::constant(atom.constant);
        }
        // W: the short-range shape potentials on the grid, projected on the pairs.
        let mut ws = vec![DMatrix::<R>::zeros(m, m); nch];
        if let Some(engine) = integrals.atomic.as_ref() {
            let n_pts = engine.grid.len();
            let mut distances = Vec::with_capacity(n_pts);
            let mut offsets = Vec::with_capacity(n_pts);
            let mut field = vec![R::ZERO; n_pts];
            for (a, ch) in multipoles.iter().enumerate() {
                let sp = &species[atoms[ch.atom]];
                let center = pos[ch.atom];
                distances.clear();
                offsets.clear();
                for &pt in &engine.grid.points {
                    let point = pt.map(R::constant);
                    let off = std::array::from_fn(|i| point[i] - center[i]);
                    distances.push(distance(off, [R::ZERO; 3]));
                    offsets.push(off);
                }
                let values = short_range_potential::<R>(
                    ctx,
                    &distances,
                    sp.compensation_radius,
                    ch.l,
                    omega,
                )?;
                for k in 0..n_pts {
                    field[k] = values[k] * harmonic(ch.l, ch.m, offsets[k]);
                }
                ws[a] = engine.matrix_of(&field);
            }
        } else {
            let g = grid.index.points();
            let mut distances = ctx.allocate::<R>(g)?;
            let mut offsets = vec![[R::ZERO; 3]; g];
            let stored = R::view(&integrals.samples).ok_or_else(|| {
                invalid("the orbital samples are not in the precision of the calculation")
            })?;
            let mut projector = if m >= 16 {
                Some(mandacaru_math::projection::RealProjector::new(
                    ctx, stored, m, g,
                )?)
            } else {
                None
            };
            // The field is of the stack's type: a float32 stack is projected in float32.
            let mut field = field_like(ctx, stored, g)?;
            let dv = R::constant(grid.index.dv());
            for (a, ch) in multipoles.iter().enumerate() {
                let sp = &species[atoms[ch.atom]];
                let center = pos[ch.atom];
                for (k, offset) in offsets.iter_mut().enumerate() {
                    let point = grid.point(k).map(R::constant);
                    *offset = std::array::from_fn(|i| point[i] - center[i]);
                    distances.as_mut_slice()[k] = distance(*offset, [R::ZERO; 3]);
                }
                let values = short_range_potential::<R>(
                    ctx,
                    distances.as_slice(),
                    sp.compensation_radius,
                    ch.l,
                    omega,
                )?;
                for k in 0..g {
                    let weight = values[k] * harmonic(ch.l, ch.m, offsets[k]) * dv;
                    if projector.is_some() {
                        field.as_mut_slice()[k] = weight;
                    } else {
                        for i in 0..m {
                            for j in 0..m {
                                ws[a][(i, j)] += weight * stored[i * g + k] * stored[j * g + k];
                            }
                        }
                    }
                }
                if let Some(projector) = projector.as_mut() {
                    for (to, from) in ws[a]
                        .as_mut_slice()
                        .iter_mut()
                        .zip(projector.project(field.as_slice())?)
                    {
                        *to = *from;
                    }
                }
            }
        }
        // U: each shape's short-range potential integrated over the partner shapes.
        let mut electrostatic = PointAccumulator::<R>::new(ctx, nch, nch)?;
        for (b, &s) in atoms.iter().enumerate() {
            let sp = &species[s];
            let radius = R::constant(sp.compensation_radius);
            let mut points: Vec<([R; 3], R, R)> = Vec::new();
            sphere(
                sp.compensation_radius,
                0.,
                50,
                24,
                48,
                |offset: [R; 3], r: R, weight: R| {
                    points.push((offset, r, weight));
                    Ok(())
                },
            )?;
            let _scratch = ctx.reserve(product(&[points.len(), nch + 2, 8])?)?;
            let mut potentials = Vec::with_capacity(nch);
            for ci in &multipoles {
                let center = pos[ci.atom];
                let deltas: Vec<[R; 3]> = points
                    .iter()
                    .map(|(offset, _, _)| {
                        std::array::from_fn(|k| pos[b][k] + offset[k] - center[k])
                    })
                    .collect();
                let radii: Vec<R> = deltas.iter().map(|d| distance(*d, [R::ZERO; 3])).collect();
                let values = short_range_potential::<R>(
                    ctx,
                    &radii,
                    species[atoms[ci.atom]].compensation_radius,
                    ci.l,
                    omega,
                )?;
                potentials.push(
                    values
                        .iter()
                        .zip(&deltas)
                        .map(|(v, d)| *v * harmonic(ci.l, ci.m, *d))
                        .collect::<Vec<_>>(),
                );
            }
            let mut left = vec![R::ZERO; nch];
            let mut densities = vec![R::ZERO; nch];
            for (k, (offset, r, weight)) in points.iter().enumerate() {
                for (slot, values) in left.iter_mut().zip(&potentials) {
                    *slot = values[k];
                }
                densities.fill(R::ZERO);
                for (j, cj) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                    densities[j] =
                        shape_at(*r, radius, cj.l) * harmonic(cj.l, cj.m, *offset) * *weight;
                }
                electrostatic.push(&left, &densities)?;
            }
        }
        let values = electrostatic.finish()?;
        let u = DMatrix::<R>::from_column_slice(nch, nch, values.as_slice());
        drop(values);
        if nch > 0 {
            for (weight, factor) in coupled_leaves(&u, &q_r, &ws, m)? {
                leaves.push((weight.report(), Leaf::dense(widen(&factor))));
            }
        }
        // The Loewdin-orthonormal frame, as the integrals' own corrections: the Loewdin matrix
        // of the calculation is in the calculation's scalar.
        let lowdin = &integrals.lowdin;
        let spin_memory = ctx.reserve(
            atoms
                .iter()
                .map(|&s| product(&[m, terms[s].projectors.len(), 8, 2]))
                .sum::<Result<usize>>()?,
        )?;
        let spheres = atoms
            .iter()
            .zip(&c_r)
            .map(|(&s, c)| (s, widen(&(lowdin.transpose() * c))))
            .collect();
        let mut pairs = PairCorrection::new(leaves, memory)?;
        PairCorrection::congruence_in(&mut [&mut pairs], lowdin);
        Ok(Screened {
            pairs: Arc::new(pairs),
            one_body: widen(&(lowdin.transpose() * one_body * lowdin)),
            constant: constant.report(),
            spin: SpinTerms {
                atoms: screened,
                spheres,
                _memory: spin_memory,
            },
        })
    }
}

/// The spheres' polarization kernels at one ground state ([`SpinTerms::polarization_kernel`]), in
/// the scalar `R` of the densities they were formed from.
pub struct SphereKernels<R: MolecularReal = f64> {
    atoms: Arc<Vec<ScreenedAtom>>,
    spheres: Vec<(usize, DMatrix<f64>)>,
    kernels: Vec<mandacaru_paw::screened_polarization::Kernel<R>>,
}
impl<R: MolecularReal> SphereKernels<R> {
    /// The first-order change of [`SpinTerms::polarization`]'s Fock matrices along the spin
    /// density changes `d_up`, `d_down` (orthonormal frame): the spheres' part of the kernel of a
    /// spin-polarizing response (before the hybrid's `-fraction`).
    pub fn apply(&self, d_up: &DMatrix<R>, d_down: &DMatrix<R>) -> Result<[DMatrix<R>; 2]> {
        let m = d_up.nrows();
        let mut fock = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
        for ((species, c), kernel) in self.spheres.iter().zip(&self.kernels) {
            let c = c.map(R::constant);
            let project = |d: &DMatrix<R>| c.transpose() * d * &c;
            let [a, b] = R::polarization_linear_response(
                &self.atoms[*species].polarization,
                kernel,
                &project(d_up),
                &project(d_down),
            )?;
            fock[0] += &c * a * c.transpose();
            fock[1] += &c * b * c.transpose();
        }
        Ok(fock)
    }
}

/// The species tables and frames a sphere kernel reads.
struct VectorFrames {
    atoms: Arc<Vec<ScreenedAtom>>,
    spheres: Vec<(usize, DMatrix<f64>)>,
}

/// The spheres' non-collinear kernels at one ground state
/// ([`SpinTerms::vector_polarization_kernel`]).
pub struct VectorSphereKernels<R: MolecularReal = f64> {
    spin: VectorFrames,
    kernels: Vec<mandacaru_paw::screened_polarization::vector::VectorKernel<R>>,
}
impl<R: MolecularReal> VectorSphereKernels<R> {
    /// The first-order change of [`SpinTerms::vector_polarization`]'s channel matrices along the
    /// Pauli component changes `change` (orthonormal frame, before the hybrid's `-fraction`).
    pub fn apply(&self, ctx: &Context, change: &[DMatrix<R>; 4]) -> Result<[DMatrix<R>; 4]> {
        let m = change[0].nrows();
        let mut fock: [DMatrix<R>; 4] = std::array::from_fn(|_| DMatrix::zeros(m, m));
        for ((species, c), kernel) in self.spin.spheres.iter().zip(&self.kernels) {
            let c = c.map(R::constant);
            let projected: [DMatrix<R>; 4] =
                std::array::from_fn(|a| c.transpose() * &change[a] * &c);
            let first = R::polarization_vector_linear_response(
                &self.spin.atoms[*species].polarization,
                ctx,
                kernel,
                &projected,
            )?;
            for (f, o) in fock.iter_mut().zip(&first) {
                *f += &c * o * c.transpose();
            }
        }
        Ok(fock)
    }
}
