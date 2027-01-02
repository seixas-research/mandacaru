//! The spinor (noncollinear, spin-orbit) Kohn-Sham solution of a crystal: `2m x 2m` Bloch Fock
//! matrices at every k-point, one electron per spinor band, the four-component density
//! `(n, m_x, m_y, m_z)` at the points with the noncollinear point functional, the charge-only
//! Hartree potential of the lattice electrostatics and the scalar-relativistic (ZORA) spin-orbit
//! operator `sum_c sigma_c x (-i A_c(k))` with the Bloch sums
//! `A_c(k)[a, b] = int chi_a^* (grad K x grad chi_b)_c`.
use super::super::bloch::{self, Bloch, Cx, CHUNK};
use super::fock::{average_scalar, average_vector};
use super::{flatten, hermitian, Matrix, Options, Output, ScfRow, Solid};
use crate::atom_centered::double_group::Solver;
use crate::atom_centered::spinor::xc_point_fields_weighted;
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{projection::long_sum, smearing::fermi_gapped as fermi, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

/// The average of the magnetization (an axial vector field) and its gradient over the operations
/// of a magnetic space group: `m(g p) = det(S) S m(p)` for a unitary operation and the reverse
/// for one combined with time reversal (the sign `-1`), so
/// `m_sym(p) = (1/|G|) sum_g det(S_g) S_g^T m(g p)` and the gradient tensor
/// `d_i m_a` is rotated on both indices the same way.
pub(super) fn average_axial<R: MolecularReal>(
    sym: &super::super::grid::Symmetric,
    rho: &mut [Vec<R>],
    slope: &mut [[Vec<R>; 3]],
    gradient: bool,
) {
    let inverse = R::constant(1. / sym.len() as f64);
    let n = rho[0].len();
    let source: Vec<Vec<R>> = rho[1..4].to_vec();
    let tensor: Vec<[Vec<R>; 3]> = slope[1..4].to_vec();
    for p in 0..n {
        for a in 0..3 {
            let mut total = R::ZERO;
            for ((perm, s), anti) in sym.perm.iter().zip(&sym.rotations).zip(&sym.reversal) {
                let q = perm[p] as usize;
                let d = det(s) * if *anti { -1. } else { 1. };
                for b in 0..3 {
                    total += R::constant(d * s[b][a]) * source[b][q];
                }
            }
            rho[a + 1][p] = total * inverse;
        }
        if !gradient {
            continue;
        }
        for a in 0..3 {
            for i in 0..3 {
                let mut total = R::ZERO;
                for ((perm, s), anti) in sym.perm.iter().zip(&sym.rotations).zip(&sym.reversal) {
                    let q = perm[p] as usize;
                    let d = det(s) * if *anti { -1. } else { 1. };
                    for j in 0..3 {
                        for b in 0..3 {
                            total += R::constant(d * s[j][i] * s[b][a]) * tensor[b][j][q];
                        }
                    }
                }
                slope[a + 1][i][p] = total * inverse;
            }
        }
    }
}

/// The sign of the determinant of an operation's rotation.
fn det(s: &[[f64; 3]; 3]) -> f64 {
    let d = s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
        - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
        + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0]);
    if d < 0. {
        -1.
    } else {
        1.
    }
}

/// [`average_axial`] of one axial vector per atom, `spin[c][atom]`.
fn average_axial_atoms<R: MolecularReal>(sym: &super::super::grid::Symmetric, spin: &mut [Vec<R>]) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source: Vec<Vec<R>> = spin.to_vec();
    for (a, _) in source[0].iter().enumerate() {
        for i in 0..3 {
            let mut total = R::ZERO;
            for ((image, s), anti) in sym.atom.iter().zip(&sym.rotations).zip(&sym.reversal) {
                let b = image[a] as usize;
                let d = det(s) * if *anti { -1. } else { 1. };
                for j in 0..3 {
                    total += R::constant(d * s[j][i]) * source[j][b];
                }
            }
            spin[i][a] = total * inverse;
        }
    }
}

/// Zeroed four-component density, gradient and kinetic-density arrays of `n` points.
pub(super) fn spinor_arrays<R: MolecularReal>(
    n: usize,
    gradient: bool,
    meta: bool,
) -> (Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>) {
    (
        (0..4).map(|_| vec![R::ZERO; n]).collect(),
        (0..4)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; if gradient { n } else { 0 }]))
            .collect(),
        (0..4)
            .map(|_| vec![R::ZERO; if meta { n } else { 0 }])
            .collect(),
    )
}

pub(super) fn blkdiag<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    let m = a.nrows();
    let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
    out.view_mut((0, 0), (m, m)).copy_from(a);
    out.view_mut((m, m), (m, m)).copy_from(a);
    out
}

/// The occupations of the spinor levels of every k-point (one electron per band: the smeared
/// filling, or the aufbau of [`super::aufbau`]: per k-point, or over the mesh with `global`) and
/// the Fermi level.
fn fill_spinor_bands<R: MolecularReal>(
    levels: &[Vec<R>],
    weights: &[R],
    electrons: f64,
    options: &Options,
    smeared: bool,
    m2: usize,
    global: bool,
) -> Result<(Vec<Vec<R>>, R)> {
    if smeared {
        let width = R::constant(options.smearing);
        let mu = fermi(
            levels,
            weights,
            R::constant(electrons),
            options.scheme,
            width,
            R::ONE,
        )?;
        let occupations = levels
            .iter()
            .map(|e| {
                e.iter()
                    .map(|&v| options.scheme.occupation((v - mu) / width))
                    .collect()
            })
            .collect();
        return Ok((occupations, mu));
    }
    let filled = electrons.round() as usize;
    if filled > m2 {
        return Err(invalid("the basis has fewer spinors than occupied bands"));
    }
    Ok(super::aufbau(levels, weights, filled, global))
}

/// The `2m x 2m` matrix `f_0 + sigma . f` of four Hermitian `m x m` blocks `(f_0, f_x, f_y, f_z)`.
pub(in crate::atom_centered::periodic) fn assemble<R: MolecularReal>(
    f: &[Matrix<R>; 4],
) -> Matrix<R> {
    let m = f[0].nrows();
    let i = Complex::new(R::ZERO, R::ONE);
    let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
    out.view_mut((0, 0), (m, m)).copy_from(&(&f[0] + &f[3]));
    out.view_mut((m, m), (m, m)).copy_from(&(&f[0] - &f[3]));
    let lower = &f[1] + f[2].map(|z| z * i);
    let upper = &f[1] - f[2].map(|z| z * i);
    out.view_mut((0, m), (m, m)).copy_from(&upper);
    out.view_mut((m, 0), (m, m)).copy_from(&lower);
    out
}

/// The spinors of a single Fock build ([`Solid::spinor_fock_of`]) and what it returns.
pub(super) struct Fixed<'a, R: MolecularReal> {
    orbitals: &'a Matrix<R>,
    occupied: usize,
    built: Option<(Matrix<R>, R)>,
}

/// What the analytic forces of a converged spinor crystal differentiate: the spinors (`2m` per
/// k-point), their levels and filling, the Hartree potential, the potentials and fluxes of the
/// four-component exchange-correlation functional and its energy density at the points, and the
/// charge that sources the Hartree fields.
pub struct SpinorState<R: MolecularReal> {
    pub coefficients: Vec<Matrix<R>>,
    pub occupations: Vec<Vec<R>>,
    pub eigenvalues: Vec<Vec<R>>,
    pub hartree: Vec<R>,
    pub potential: Vec<Vec<R>>,
    pub flux: Vec<[Vec<R>; 3]>,
    pub energy_density: Vec<R>,
    pub adjoint_density: Vec<R>,
    /// `dE / d tau_c` of the four kinetic densities of a meta-GGA (empty otherwise).
    pub tau: Vec<Vec<R>>,
    /// Whether the run had a start moment: without one the state is time-reversal symmetric.
    pub magnetic: bool,
    /// The exact-exchange fraction and range of a hybrid functional (zero: none).
    pub exchange_fraction: f64,
    pub exchange_omega: f64,
    /// The rVV10 parameter `b` (None: no nonlocal term), its pair-sum reach and the gradient of
    /// the total density it was evaluated at.
    pub nonlocal_b: Option<f64>,
    pub nonlocal_reach: f64,
    pub total_gradient: Vec<Vec<R>>,
    /// Implicit continuum solvation fields at the converged spinor state.
    pub solvation: Option<super::super::solvation::CrystalSolvationEval>,
}

impl<R: MolecularReal> Solid<R> {
    /// The spin-orbit channels `-i A_c(k)` (Hermitian) of every k-point, `A_c` the antisymmetric
    /// part of `int chi^* (grad K x grad chi)_c`.
    pub(super) fn spin_orbit_channels(&self, basis: &Basis) -> Vec<[Matrix<R>; 3]> {
        let nk = self.kpoints.len();
        let m = self.m();
        let slope = bloch::zora_gradient(basis, &self.grid);
        if slope.is_empty() {
            let zero = Matrix::<R>::zeros(m, m);
            return (0..nk)
                .map(|_| [zero.clone(), zero.clone(), zero.clone()])
                .collect();
        }
        let n = self.grid.len();
        let field = |axis: usize| -> Vec<R> {
            (0..n)
                .map(|g| {
                    let k = self.kernel[g];
                    let scale = k * k * R::constant(0.5 / mandacaru_basis::TWO_C2);
                    scale * R::constant(slope[g][axis]) * self.weight[g]
                })
                .collect()
        };
        let [wx, wy, wz] = [field(0), field(1), field(2)];
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let minus_i = Complex::new(R::ZERO, -R::ONE);
        let n_chunks = n.div_ceil(CHUNK);
        let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
        let mut raw: Vec<[Matrix<R>; 3]> = (0..nk)
            .map(|_| std::array::from_fn(|_| Matrix::<R>::zeros(m, m)))
            .collect();
        for base in (0..n_chunks).step_by(batch) {
            let stop = (base + batch).min(n_chunks);
            let partials: Vec<Vec<[Matrix<R>; 3]>> = (base..stop)
                .into_par_iter()
                .map(|ci| {
                    let first = ci * CHUNK;
                    let end = (first + CHUNK).min(n);
                    let pts: Vec<usize> = (first..end).collect();
                    let real = self.bloch.eval_real(&self.grid, &pts, true);
                    let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                    let (fx, fy, fz) = (&wx[first..end], &wy[first..end], &wz[first..end]);
                    (0..nk)
                        .map(|k| {
                            self.bloch.project_k(&real, k, &mut buf);
                            let part = |w: &[R], axis: usize| {
                                Cx::cross(&buf.value, &buf.gradient[axis], w)
                            };
                            [
                                part(fy, 2) - part(fz, 1),
                                part(fz, 0) - part(fx, 2),
                                part(fx, 1) - part(fy, 0),
                            ]
                        })
                        .collect()
                })
                .collect();
            for part in partials {
                for k in 0..nk {
                    for ax in 0..3 {
                        raw[k][ax] += &part[k][ax];
                    }
                }
            }
        }
        raw.into_iter()
            .map(|r| {
                r.map(|mat| {
                    let anti = (&mat - mat.adjoint()).map(|z| z * half);
                    hermitian(&anti.map(|z| z * minus_i))
                })
            })
            .collect()
    }

    /// The four-component density and its gradients at the points of the spinors `coefficients`
    /// (`2m x bands` per k-point) filled as `occupations` say.
    pub(in crate::atom_centered::periodic) fn spinor_density(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        gradient: bool,
        meta: bool,
    ) -> (Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>) {
        let n = self.grid.len();
        let need_grad = gradient || meta;
        let parts: Vec<(Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>)> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let pts: Vec<usize> = (first..end).collect();
                let real = self.bloch.eval_real(&self.grid, &pts, need_grad);
                let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                let (mut r, mut s, mut t) = spinor_arrays::<R>(pts.len(), gradient, meta);
                for (k, c) in coefficients.iter().enumerate() {
                    self.bloch.project_k(&real, k, &mut buf);
                    self.accumulate_spinor_density(
                        k,
                        c,
                        &occupations[k],
                        (&buf.value, &buf.gradient),
                        (&mut r, &mut s, &mut t),
                        (gradient, meta),
                    );
                }
                (r, s, t)
            })
            .collect();
        let (mut rho, mut slope, mut tau) = spinor_arrays::<R>(n, gradient, meta);
        for (ci, (pr, ps, pt)) in parts.into_iter().enumerate() {
            let first = ci * CHUNK;
            let count = pr[0].len();
            for comp in 0..4 {
                rho[comp][first..first + count].copy_from_slice(&pr[comp]);
                if gradient {
                    for ax in 0..3 {
                        slope[comp][ax][first..first + count].copy_from_slice(&ps[comp][ax]);
                    }
                }
                if meta {
                    tau[comp][first..first + count].copy_from_slice(&pt[comp]);
                }
            }
        }
        (rho, slope, tau)
    }

    /// The contribution of the spinors of k-point `k` to the four-component density, its
    /// gradients and the Pauli kinetic densities at the points of the Bloch tables `tables`
    /// (the whole grid, or the irreducible points of the little group of `k`).
    pub(super) fn accumulate_spinor_density(
        &self,
        k: usize,
        c: &Matrix<R>,
        occupation: &[R],
        tables: (&Cx<R>, &[Cx<R>; 3]),
        (rho, slope, tau): (&mut [Vec<R>], &mut [[Vec<R>; 3]], &mut [Vec<R>]),
        (gradient, meta): (bool, bool),
    ) {
        let m = self.m();
        let two = R::constant(2.);
        let half = R::constant(0.5);
        let used: Vec<usize> = (0..c.ncols())
            .filter(|&i| occupation[i].mag() > R::constant(1e-14))
            .collect();
        if used.is_empty() {
            return;
        }
        let n = rho[0].len();
        let up = DMatrix::from_fn(m, used.len(), |a, i| c[(a, used[i])]);
        let dn = DMatrix::from_fn(m, used.len(), |a, i| c[(m + a, used[i])]);
        let wk = R::constant(self.kpoints[k].weight);
        let (value, derivative) = tables;
        let (ur, ui) = value.bands(&up);
        let (vr, vi) = value.bands(&dn);
        for (i, &band) in used.iter().enumerate() {
            let f = wk * occupation[band];
            for g in 0..n {
                let (a, bb, cc, d) = (ur[(g, i)], ui[(g, i)], vr[(g, i)], vi[(g, i)]);
                rho[0][g] += f * (a * a + bb * bb + cc * cc + d * d);
                rho[1][g] += f * two * (a * cc + bb * d);
                rho[2][g] += f * two * (a * d - bb * cc);
                rho[3][g] += f * (a * a + bb * bb - cc * cc - d * d);
            }
        }
        if !gradient && !meta {
            return;
        }
        for ax in 0..3 {
            let (gur, gui) = derivative[ax].bands(&up);
            let (gvr, gvi) = derivative[ax].bands(&dn);
            for (i, &band) in used.iter().enumerate() {
                let f = two * wk * occupation[band];
                for g in 0..n {
                    let (ar, ai, br, bi) = (ur[(g, i)], ui[(g, i)], vr[(g, i)], vi[(g, i)]);
                    let (cr, ci, dr, di) = (gur[(g, i)], gui[(g, i)], gvr[(g, i)], gvi[(g, i)]);
                    if gradient {
                        let upu = ar * cr + ai * ci;
                        let dnd = br * dr + bi * di;
                        slope[0][ax][g] += f * (upu + dnd);
                        slope[3][ax][g] += f * (upu - dnd);
                        slope[1][ax][g] += f * ((cr * br + ci * bi) + (ar * dr + ai * di));
                        slope[2][ax][g] += f * ((cr * bi - ci * br) + (ar * di - ai * dr));
                    }
                    if meta {
                        // The Pauli kinetic densities tau_c = 1/2 sum_i grad psi^+ sigma_c grad psi.
                        let fh = half * wk * occupation[band];
                        let (uu, dd) = (cr * cr + ci * ci, dr * dr + di * di);
                        tau[0][g] += fh * (uu + dd);
                        tau[1][g] += fh * two * (cr * dr + ci * di);
                        tau[2][g] += fh * two * (cr * di - ci * dr);
                        tau[3][g] += fh * (uu - dd);
                    }
                }
            }
        }
    }

    /// The scalar-relativistic spin-orbit solution of the crystal (a noncollinear spinor state):
    /// the energy, the spinor levels per k-point (`2m` each), the four-component density
    /// reported through the moment. `starts` is the initial magnetic moment vector of each atom
    /// (empty: none; a nonzero start biases the first iterations along it). The moment is free.
    /// Needs the solid built without a space group (`Solid::with_symmetry(..., None)`): the
    /// spinor rotation of the density over a star is not built yet. A semilocal functional
    /// only.
    pub fn solve_spinor(
        &self,
        basis: &Basis,
        options: &Options,
        starts: &[[f64; 3]],
    ) -> Result<Output> {
        Ok(self.solve_spinor_state(basis, options, starts)?.0)
    }

    /// [`Solid::solve_spinor`] with the converged [`SpinorState`] the forces differentiate.
    pub fn solve_spinor_state(
        &self,
        basis: &Basis,
        options: &Options,
        starts: &[[f64; 3]],
    ) -> Result<(Output, SpinorState<R>)> {
        self.solve_spinor_pass(basis, options, starts, None)
    }

    /// [`Solid::solve_spinor_state`]; with `cycle = (defect, energy)` a step of the V-cycle: the
    /// defect is added to every Fock matrix built (no start bias, no damping), and the first
    /// iteration measures its energy change from `energy`.
    pub(super) fn solve_spinor_pass(
        &self,
        basis: &Basis,
        options: &Options,
        starts: &[[f64; 3]],
        cycle: Option<(&[Matrix<R>], R)>,
    ) -> Result<(Output, SpinorState<R>)> {
        self.solve_spinor_run(basis, options, starts, cycle, None)
    }

    /// The Fock matrix (`2m x 2m`), the electronic energy (no ion-ion term) and the point fields
    /// of the time-reversal symmetric state that fills the first `occupied` of the spinors
    /// `orbitals` (`2m x 2m`, S-orthonormal and complete, so that the exact exchange forms its
    /// operator between all of them), at Gamma: one Fock build of [`Self::solve_spinor_pass`].
    pub(super) fn spinor_fock_of(
        &self,
        basis: &Basis,
        options: &Options,
        orbitals: &Matrix<R>,
        occupied: usize,
    ) -> Result<(Matrix<R>, R, SpinorState<R>)> {
        let mut fixed = Fixed {
            orbitals,
            occupied,
            built: None,
        };
        let (_, state) = self.solve_spinor_run(basis, options, &[], None, Some(&mut fixed))?;
        let (fock, energy) = fixed
            .built
            .ok_or_else(|| invalid("the spinor Fock build ran no iteration"))?;
        Ok((fock, energy, state))
    }

    fn solve_spinor_run(
        &self,
        basis: &Basis,
        options: &Options,
        starts: &[[f64; 3]],
        cycle: Option<(&[Matrix<R>], R)>,
        mut fixed: Option<&mut Fixed<'_, R>>,
    ) -> Result<(Output, SpinorState<R>)> {
        let magnetic_start = starts.iter().any(|v| v.iter().any(|c| c.abs() > 1e-12));
        if self.flip.is_some() || (self.sym.is_some() && magnetic_start && !self.axial) {
            return Err(invalid(
                "a magnetic spinor crystal needs the plain grid or the magnetic space group of its moments: build the solid with Solid::with_magnetic_symmetry",
            ));
        }
        // A non-magnetic crystal (no start moment) keeps time reversal: its magnetization is
        // zero, the density is a scalar field of the space group, and the double group acts on
        // the spinor bands of every k-point through the symmetric Fock matrix alone.
        let definition = mandacaru_models::functional(&options.functional)?;
        if definition.double_hybrid.is_some() {
            return Err(invalid(
                "the periodic NAO engine has no second-order (MP2) correlation: a double-hybrid functional is not built for a crystal",
            ));
        }
        // A hybrid solves its exact exchange of one k-point on the plain point set (the pair
        // densities are not symmetric), the semilocal part and rVV10 as in the collinear route.
        let nonlocal_b = definition.nonlocal_b;
        let mut omega = 0.;
        let exact = match definition.screened_exchange {
            None if self.fit.is_some() => {
                return Err(invalid(
                    "a density fit (two_body ri-v, ri-lvl) fits the exact exchange, and the functional has none: use a hybrid",
                ))
            }
            None => 0.,
            Some((range, fraction)) => {
                omega = range;
                if omega > 0. && self.screened.get().is_none() {
                    // On a grid with a space group the kernel can evaluate the pair potentials at
                    // the irreducible points (the exchange on the pair classes of the group).
                    let mut kernel = match self.sym.as_ref() {
                        Some(sym) => super::super::ewald::Electrostatics::<R>::screened_symmetric(
                            &self.grid,
                            self.es.lmax,
                            omega,
                            sym,
                        )?,
                        None => super::super::ewald::Electrostatics::<R>::screened(
                            &self.grid,
                            self.es.lmax,
                            omega,
                        )?,
                    };
                    if options.gygi_baldereschi && self.grid.cell.is_isolated() {
                        return Err(invalid(
                            "exxdiv_treatment='gygi-baldereschi' is built for three periodic directions: a chain or a layer takes the point limit of the truncated kernel",
                        ));
                    }
                    kernel.gygi_baldereschi = options.gygi_baldereschi;
                    kernel.k_mesh_size = self.full_kpoints.len().max(1);
                    let _ = self.screened.set(kernel);
                }
                if self.kpoints.len() != 1 && !self.fit_on_mesh() && !self.exact_on_mesh() {
                    return Err(invalid(
                        "the periodic NAO engine builds the exact exchange of one k-point (the mesh 1x1x1) only, or of a mesh by the Coulomb-metric density fit",
                    ));
                }
                fraction
            }
        };
        if nonlocal_b.is_some() && !definition.semilocal.gradient() {
            return Err(invalid("rVV10 needs a gradient functional"));
        }
        // The group averages the density of the semilocal part and the electrostatics; the exact
        // exchange of a closed-shell state (an invariant density matrix) is invariant itself and is
        // built from the pair densities of the bands on every point.
        let sym = self.sym.as_ref();
        let meta = definition.semilocal.meta();
        let gradient = definition.semilocal.gradient();
        let (m, n, nk) = (self.m(), self.grid.len(), self.kpoints.len());
        let m2 = 2 * m;
        let electrons = self.electrons(options.charge);
        let smeared = options.smearing > 0.;
        // A hybrid mesh without smearing is filled over all k-points, as its supercell is.
        let global = exact != 0. && self.full_kpoints.len() > 1;
        if !smeared && (electrons - electrons.round()).abs() > 1e-6 {
            return Err(invalid(
                "a fractional electron count needs a smearing width",
            ));
        }
        let x: Vec<Matrix<R>> = (0..nk)
            .map(|k| self.orthogonalizer(k).map(|x| blkdiag(&x)))
            .collect::<Result<_>>()?;
        let s2: Vec<Matrix<R>> = self.overlap.iter().map(blkdiag).collect();
        // The spinor Fock matrix of a k-point in the blocks of its double group (the operations
        // of the space group that keep k) and Kramers pairs, the whole matrix when the solid has
        // no group.
        let group_data = self.double_group(basis);
        let solvers: Vec<Solver<R>> = (0..nk).map(|_| Solver::new()).collect();
        let blocked_eigen = |k: usize, transformed: Matrix<R>| -> Result<(Vec<R>, Matrix<R>)> {
            match &group_data {
                Some(data) => {
                    let make = |g: usize, adjoint: bool| -> Matrix<R> {
                        let u = self.bloch_lift(data, k, g, adjoint);
                        x[k].adjoint() * &s2[k] * u * &x[k]
                    };
                    solvers[k].eigen(transformed, true, &data.little[k], &make)
                }
                // No space group: the plain solver, timed.
                None => solvers[k].eigen(transformed, false, &[], &|_, _| Matrix::<R>::zeros(0, 0)),
            }
        };
        let channels = self.spin_orbit_channels(basis);
        let zero = Matrix::<R>::zeros(m, m);
        let t_full: Vec<Matrix<R>> = self.kinetic.iter().map(blkdiag).collect();
        let v_full: Vec<Matrix<R>> = self.nuclear.iter().map(blkdiag).collect();
        let so_full: Vec<Matrix<R>> = channels
            .iter()
            .map(|c| assemble(&[zero.clone(), c[0].clone(), c[1].clone(), c[2].clone()]))
            .collect();
        let core: Vec<Matrix<R>> = (0..nk)
            .map(|k| hermitian(&(&t_full[k] + &v_full[k] + &so_full[k])))
            .collect();
        let weights: Vec<R> = self.kpoints.iter().map(|k| R::constant(k.weight)).collect();
        let half = R::constant(0.5);
        let biased = starts.len() == self.numbers.len()
            && starts.iter().any(|v| v.iter().any(|c| c.abs() > 1e-12));
        let scale = starts
            .iter()
            .flat_map(|v| v.iter())
            .fold(0., |a: f64, v| a.max(v.abs()))
            .max(1e-12);
        let mut fock = if fixed.is_some() {
            core.clone()
        } else if options.guess.is_empty() {
            if options.solvent.is_some() {
                let mut pre_opts = options.clone();
                pre_opts.solvent = None;
                pre_opts.tolerance = 1e-2;
                pre_opts.max_iterations = 20;
                if let Ok(pre_out) = self.solve_spinor(basis, &pre_opts, starts) {
                    super::blocks_of::<R>(&pre_out.fock, nk, m2).unwrap_or_else(|_| core.clone())
                } else {
                    core.clone()
                }
            } else {
                core.clone()
            }
        } else if options.load_state.is_none() {
            super::blocks_of::<R>(&options.guess, nk, m2).unwrap_or_else(|_| core.clone())
        } else {
            super::blocks_of::<R>(&options.guess, nk, m2)?
        };
        let mut previous: Option<Vec<Matrix<R>>> = None;
        let mut history: Vec<(Vec<R>, Vec<R>)> = vec![];
        let mut energy_old = cycle.map_or(R::ZERO, |(_, energy)| energy);
        let mut out = Output {
            energy: 0.,
            kinetic: 0.,
            electron_nuclear: 0.,
            hartree: 0.,
            exchange_correlation: 0.,
            nuclear_repulsion: self.es.nuclear_repulsion,
            entropy_term: 0.,
            second_order: 0.,
            exact_exchange: 0.,
            hubbard_energy: 0.,
            hubbard: vec![],
            grid_electrons: 0.,
            atomic_charges: vec![],
            mulliken_charges: vec![],
            mulliken_spin: vec![],
            magnetic_moment: 0.,
            fermi: 0.,
            iterations: 0,
            symmetry_operations: 1,
            spin_flip_operations: 0,
            antiunitary_operations: 0,
            converged: false,
            eigenvalues: vec![],
            kpoints: self
                .full_kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            irreducible_kpoints: self
                .kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            scaled_zora: None,
            spin_orbit: 0.,
            eigensolve: Default::default(),
            fock: super::StateBlocks::Empty,
            grid_points: n,
            exchange_points: 0,
            collinear_sweep_points: 0,
            orbitals: m,
            bloch_memory_mib: self.bloch.working_bytes() as f64 / (1024. * 1024.),
            scf_iterations: vec![],
            solvation: None,
            multigrid: None,
        };
        let mut levels: Vec<Vec<R>> = vec![];
        let mut captured: Option<SpinorState<R>> = None;
        for iteration in 0..options.max_iterations {
            self.ctx.check_cancelled()?;
            let mut damped: Vec<Matrix<R>> = match (&previous, iteration) {
                (Some(p), 1..=2) if cycle.is_none() => fock
                    .iter()
                    .zip(p)
                    .map(|(f, p)| (f + p).map(|z| z * Complex::new(half, R::ZERO)))
                    .collect(),
                _ => fock.clone(),
            };
            if biased && cycle.is_none() && iteration < 3 {
                for (k, f) in damped.iter_mut().enumerate() {
                    let s = &self.overlap[k];
                    for i in 0..m {
                        for j in 0..m {
                            let (ai, aj) = (self.function_atom[i], self.function_atom[j]);
                            let v: [f64; 3] = std::array::from_fn(|c| {
                                -0.05 * 0.5 * (starts[ai][c] + starts[aj][c]) / scale
                            });
                            let sij = s[(i, j)];
                            let mut block = |r: usize, c: usize, z: Complex<f64>| {
                                f[(r, c)] +=
                                    sij * Complex::new(R::constant(z.re), R::constant(z.im));
                            };
                            block(i, j, Complex::new(v[2], 0.));
                            block(m + i, m + j, Complex::new(-v[2], 0.));
                            block(i, m + j, Complex::new(v[0], -v[1]));
                            block(m + i, j, Complex::new(v[0], v[1]));
                        }
                    }
                }
            }
            let solved_k: Vec<Result<(Matrix<R>, Vec<R>)>> = if fixed.is_none() && nk > 1 {
                let diag_k = |k: usize| -> Result<(Matrix<R>, Vec<R>)> {
                    let transformed = hermitian(&(x[k].adjoint() * &damped[k] * &x[k]));
                    let (values, vectors) = blocked_eigen(k, transformed)?;
                    Ok((&x[k] * vectors, values.to_vec()))
                };
                match self.ctx.pool() {
                    Some(pool) => pool.install(|| (0..nk).into_par_iter().map(diag_k).collect()),
                    None => (0..nk).map(diag_k).collect(),
                }
            } else {
                (0..nk)
                    .map(|k| {
                        if let Some(f) = fixed.as_deref() {
                            return Ok((f.orbitals.clone(), vec![R::ZERO; m2]));
                        }
                        let transformed = hermitian(&(x[k].adjoint() * &damped[k] * &x[k]));
                        let (values, vectors) = blocked_eigen(k, transformed)?;
                        Ok((&x[k] * vectors, values.to_vec()))
                    })
                    .collect()
            };
            let mut coefficients = Vec::with_capacity(nk);
            levels.clear();
            for item in solved_k {
                let (c, vals) = item?;
                coefficients.push(c);
                levels.push(vals);
            }
            let (occupations, mu) = match fixed.as_deref() {
                Some(f) => (
                    vec![(0..m2)
                        .map(|i| if i < f.occupied { R::ONE } else { R::ZERO })
                        .collect::<Vec<R>>()],
                    R::ZERO,
                ),
                None => {
                    fill_spinor_bands(&levels, &weights, electrons, options, smeared, m2, global)?
                }
            };
            // The k-points whose little group the spinors keep sweep the points irreducible under
            // it; the others the whole grid. When streaming (`!fast_cache()`), only use little
            // groups when their combined point count is strictly below one shared grid sweep.
            let active = if sym.is_some() && self.flip.is_none() {
                let groups = self.active_k_groups_spinor(&coefficients, &occupations);
                let kg_points: usize = groups.iter().flatten().map(|(kg, _)| kg.points.len()).sum();
                if !self.bloch.fast_cache() && kg_points >= n {
                    (0..nk).map(|_| None).collect()
                } else {
                    groups
                }
            } else {
                (0..nk).map(|_| None).collect()
            };
            let (mut rho_c, mut slope_c, mut tau_c) = if active.iter().any(|a| a.is_some()) {
                self.spinor_density_groups(
                    &coefficients,
                    &occupations,
                    &active,
                    (gradient, meta, magnetic_start),
                )
            } else {
                self.spinor_density(&coefficients, &occupations, gradient, meta)
            };
            if let Some(sym) = sym {
                // The scalar density is averaged over the space group.
                average_scalar(sym, &mut rho_c[0]);
                if gradient {
                    average_vector(sym, &mut slope_c[0]);
                }
                if meta {
                    average_scalar(sym, &mut tau_c[0]);
                }
                if magnetic_start {
                    average_axial(sym, &mut rho_c, &mut slope_c, gradient);
                    if meta {
                        let mut none: Vec<[Vec<R>; 3]> = (0..4)
                            .map(|_| std::array::from_fn(|_| Vec::new()))
                            .collect();
                        average_axial(sym, &mut tau_c, &mut none, false);
                    }
                }
            }
            // A non-magnetic state keeps time reversal, with a space group or without: its
            // magnetization is zero (`k` and `-k` cancel, and the merged mesh lists only one).
            if !magnetic_start {
                for c in 1..4 {
                    if meta {
                        tau_c[c].iter_mut().for_each(|v| *v = R::ZERO);
                    }
                    rho_c[c].iter_mut().for_each(|v| *v = R::ZERO);
                    for a in 0..3 {
                        slope_c[c][a].iter_mut().for_each(|v| *v = R::ZERO);
                    }
                }
            }
            let rho = rho_c[0].clone();
            let mut v_h: Vec<R> = {
                let (a, b) = match sym {
                    Some(sym) => (
                        self.es.hartree_sym(&self.grid, sym, &rho)?,
                        self.es.hartree_adjoint_sym(&self.grid, sym, &rho)?,
                    ),
                    None => (
                        self.es.hartree(&self.grid, &rho)?,
                        self.es.hartree_adjoint(&self.grid, &rho)?,
                    ),
                };
                a.iter().zip(&b).map(|(a, b)| (*a + *b) * half).collect()
            };
            let mut e_h: R = long_sum((0..n).map(|g| self.weight[g] * rho[g] * v_h[g])) * half;
            // A quantum method's fitted integrals: the Coulomb term is the fit's too (both spin
            // components of the spinors make its density).
            let mut fitted_matrix = None;
            if self.fit_coulomb {
                let parts: Vec<Matrix<R>> = coefficients
                    .iter()
                    .flat_map(|c| [c.rows(0, m).into_owned(), c.rows(m, m).into_owned()])
                    .collect();
                let filled: Vec<Vec<R>> = occupations
                    .iter()
                    .flat_map(|f| [f.clone(), f.clone()])
                    .collect();
                let fitted = self.fitted_coulomb(&rho, &parts, &filled)?;
                v_h = fitted.potential;
                e_h = fitted.energy;
                fitted_matrix = fitted.matrix;
            }
            let mut xc = xc_point_fields_weighted(
                &self.weight,
                &options.functional,
                gradient,
                &rho_c,
                &slope_c,
                &tau_c,
            )?;
            // The rVV10 pair sum depends on the charge density alone: its potential joins the
            // charge channel, its flux the charge gradient field, its weight derivative the
            // energy per unit weight.
            if let Some(b) = nonlocal_b {
                let sigma: Vec<R> = (0..n)
                    .map(|g| (0..3).map(|a| slope_c[0][a][g] * slope_c[0][a][g]).sum())
                    .collect();
                let geo = self.nonlocal_geo(options.nonlocal_reach);
                let nl = super::super::nonlocal::evaluate_cached(
                    &geo,
                    &self.weight,
                    (&rho, &sigma),
                    (b, R::WEIGHT_CUTOFF),
                );
                xc.energy += nl.energy;
                for g in 0..n {
                    xc.potential[0][g] += nl.density[g];
                    xc.density[g] += nl.weight_derivative[g];
                    for a in 0..3 {
                        xc.flux[0][a][g] += R::constant(2.) * nl.sigma[g] * slope_c[0][a][g];
                    }
                }
            }
            let mut e_solvation = R::ZERO;
            let mut solvation_eval = None;
            if let Some(model) = &options.solvent {
                let ws = if let Some(existing) = self.solvation.get() {
                    existing
                } else {
                    let created = super::super::solvation::CrystalSolvation::new(
                        &self.grid.cell,
                        model.clone(),
                    )?;
                    let _ = self.solvation.set(created);
                    self.solvation.get().unwrap()
                };
                // Spin-summed AO density matrix D(k) = D_aa(k) + D_bb(k)
                let mut density_k: Vec<Matrix<R>> =
                    (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
                for k in 0..nk {
                    let c = &coefficients[k];
                    for (i, &f) in occupations[k].iter().enumerate() {
                        if f.mag() > R::constant(1e-14) {
                            let ca = c.view((0, i), (m, 1));
                            let cb = c.view((m, i), (m, 1));
                            density_k[k] +=
                                (ca * ca.adjoint() + cb * cb.adjoint()) * Complex::new(f, R::ZERO);
                        }
                    }
                }
                let eval = ws.evaluate_with_forces(
                    &self.ctx,
                    self,
                    &rho,
                    &density_k,
                    mandacaru_periodic::solvation::REACTION_TOLERANCE,
                    false,
                )?;
                e_solvation = R::constant(eval.state.e_total);
                for g in 0..n {
                    xc.potential[0][g] += R::constant(eval.v_solv_atom[g]);
                }
                solvation_eval = Some(eval);
            }
            let grid_electrons = (0..n).map(|g| self.weight[g] * rho[g]).sum::<R>();
            let moment: [R; 3] = std::array::from_fn(|c| {
                (0..n).map(|g| self.weight[g] * rho_c[c + 1][g]).sum::<R>()
            });
            // The energies of the density just diagonalized.
            let (mut e_kin, mut e_en, mut e_so) = (R::ZERO, R::ZERO, R::ZERO);
            for k in 0..nk {
                for (i, f) in occupations[k].iter().enumerate() {
                    if f.mag() <= R::constant(1e-14) {
                        continue;
                    }
                    let c = coefficients[k].column(i);
                    let wf = weights[k] * *f;
                    e_kin += wf * (c.adjoint() * &t_full[k] * c)[(0, 0)].re;
                    e_en += wf * (c.adjoint() * &v_full[k] * c)[(0, 0)].re;
                    e_so += wf * (c.adjoint() * &so_full[k] * c)[(0, 0)].re;
                }
            }
            let mut entropy = R::ZERO;
            if smeared {
                for (k, e) in levels.iter().enumerate() {
                    for v in e {
                        entropy += weights[k]
                            * options
                                .scheme
                                .entropy((*v - mu) / R::constant(options.smearing));
                    }
                }
                entropy *= R::constant(options.smearing);
            }
            let (exchange_operators, e_exact) = if exact > 0. {
                // The pair classes of the double group when the occupied space is invariant under
                // it, the whole grid otherwise.
                match self.spinor_exchange_matrices_group(
                    group_data.as_ref(),
                    &coefficients,
                    &occupations,
                    (exact, omega),
                )? {
                    Some(done) => done,
                    None => {
                        self.spinor_exchange_matrices(&coefficients, &occupations, (exact, omega))?
                    }
                }
            } else {
                (vec![], R::ZERO)
            };
            // The part of the solvation potential that acts on the box-sampled density.
            let box_fock: Vec<Matrix<R>> = match (&solvation_eval, self.solvation.get()) {
                (Some(eval), Some(ws)) => (0..nk)
                    .map(|k| Ok(blkdiag(&ws.box_fock(k, &eval.box_potential)?)))
                    .collect::<Result<_>>()?,
                _ => vec![],
            };
            let mut exchange_operators = exchange_operators;
            if let Some(matrix) = &fitted_matrix {
                let coulomb = blkdiag(matrix);
                if exchange_operators.is_empty() {
                    exchange_operators = vec![coulomb; nk];
                } else {
                    for operator in &mut exchange_operators {
                        *operator += &coulomb;
                    }
                }
            }
            captured = Some(SpinorState {
                magnetic: magnetic_start,
                exchange_fraction: exact,
                exchange_omega: omega,
                nonlocal_b,
                nonlocal_reach: options.nonlocal_reach,
                total_gradient: if nonlocal_b.is_some() {
                    slope_c[0].to_vec()
                } else {
                    vec![]
                },
                coefficients: coefficients.clone(),
                occupations: occupations.clone(),
                eigenvalues: levels.clone(),
                hartree: v_h.clone(),
                potential: xc.potential.clone(),
                flux: xc.flux.clone(),
                energy_density: xc.density.clone(),
                adjoint_density: rho.clone(),
                tau: xc.tau.clone(),
                solvation: solvation_eval.clone(),
            });
            // The `+U` shells: occupations of the Loewdin shells (spin blocks), energy and the
            // potential each k-point receives.
            let (mut e_hubbard, mut hubbard_v) = (R::ZERO, vec![]);
            if self.has_hubbard() {
                let hubbard_n = self.hubbard_spinor_occupations(
                    &coefficients,
                    &occupations,
                    exact,
                    magnetic_start,
                );
                let shifts = self.hubbard_shifts(&options.hubbard_shift);
                (e_hubbard, hubbard_v) = self.hubbard_spinor_potentials(&hubbard_n, &shifts)?;
                out.hubbard = self.hubbard_spinor_report(&hubbard_n);
            }
            out.hubbard_energy = e_hubbard.report();
            // The new Fock matrices, streamed in chunks.
            let need_grad = gradient || meta;
            let plain_ks: Vec<usize> = (0..nk).filter(|&k| active[k].is_none()).collect();
            let ncomp_plain = if magnetic_start { 4 } else { 1 };
            let mut plain_parts: Vec<Vec<Matrix<R>>> = plain_ks
                .iter()
                .map(|_| (0..4).map(|_| Matrix::<R>::zeros(m, m)).collect())
                .collect();
            if !plain_ks.is_empty() {
                let pot_full: Vec<Vec<R>> = (0..ncomp_plain)
                    .map(|c| {
                        (0..n)
                            .map(|g| {
                                let v = xc.potential[c][g] + if c == 0 { v_h[g] } else { R::ZERO };
                                v * self.weight[g]
                            })
                            .collect()
                    })
                    .collect();
                let tau_full: Vec<Vec<R>> = if meta {
                    (0..ncomp_plain)
                        .map(|c| {
                            (0..n)
                                .map(|g| xc.tau[c][g] * half * self.weight[g])
                                .collect()
                        })
                        .collect()
                } else {
                    vec![]
                };
                let flux_full: Vec<[Vec<R>; 3]> = if gradient {
                    (0..ncomp_plain)
                        .map(|c| {
                            std::array::from_fn(|a| {
                                (0..n).map(|g| xc.flux[c][a][g] * self.weight[g]).collect()
                            })
                        })
                        .collect()
                } else {
                    vec![]
                };
                let n_chunks = n.div_ceil(CHUNK);
                let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
                for base in (0..n_chunks).step_by(batch) {
                    let stop = (base + batch).min(n_chunks);
                    let partials: Vec<Vec<Vec<Matrix<R>>>> = (base..stop)
                        .into_par_iter()
                        .map(|ci| {
                            let first = ci * CHUNK;
                            let end = (first + CHUNK).min(n);
                            let count = end - first;
                            let pts: Vec<usize> = (first..end).collect();
                            let real = self.bloch.eval_real(&self.grid, &pts, need_grad);
                            let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                            let ones = vec![R::ONE; count];
                            plain_ks
                                .iter()
                                .map(|&k| {
                                    self.bloch.project_k(&real, k, &mut buf);
                                    (0..ncomp_plain)
                                        .map(|c| {
                                            let mut f = Cx::cross(
                                                &buf.value,
                                                &buf.value,
                                                &pot_full[c][first..end],
                                            );
                                            if meta {
                                                let factor = &tau_full[c][first..end];
                                                for a in 0..3 {
                                                    f += Cx::cross(
                                                        &buf.gradient[a],
                                                        &buf.gradient[a],
                                                        factor,
                                                    );
                                                }
                                            }
                                            if gradient {
                                                let grad = Cx::combine_slices(
                                                    &buf.gradient,
                                                    [
                                                        &flux_full[c][0][first..end],
                                                        &flux_full[c][1][first..end],
                                                        &flux_full[c][2][first..end],
                                                    ],
                                                );
                                                let cross = Cx::cross(&buf.value, &grad, &ones);
                                                f += &cross + cross.adjoint();
                                            }
                                            f
                                        })
                                        .collect()
                                })
                                .collect()
                        })
                        .collect();
                    for part in partials {
                        for (ik, mats) in part.into_iter().enumerate() {
                            for (c, mat) in mats.into_iter().enumerate() {
                                plain_parts[ik][c] += mat;
                            }
                        }
                    }
                }
            }
            let mut plain_pos = 0usize;
            let mut next = Vec::with_capacity(nk);
            let batch_kg = (rayon::current_num_threads() * 2).clamp(4, 32);
            for k in 0..nk {
                if let Some((kg, lifts)) = &active[k] {
                    // The matrix elements on the points irreducible under the little group of
                    // k, completed over its operations (`U F U^dagger`, with the conjugate
                    // for an antiunitary one).
                    let pk = &kg.points;
                    let npk = pk.len();
                    let ncomp_kg = if magnetic_start { 4 } else { 1 };
                    let n_chunks = npk.div_ceil(CHUNK);
                    let mut parts: Vec<Matrix<R>> =
                        (0..4).map(|_| Matrix::<R>::zeros(m, m)).collect();
                    for base in (0..n_chunks).step_by(batch_kg) {
                        let stop = (base + batch_kg).min(n_chunks);
                        let partials: Vec<Vec<Matrix<R>>> = (base..stop)
                            .into_par_iter()
                            .map(|ci| {
                                let first = ci * CHUNK;
                                let end = (first + CHUNK).min(npk);
                                let slice = &pk[first..end];
                                let count = slice.len();
                                let bch = self.bloch.chunk(&self.grid, k, slice, need_grad);
                                let ones = vec![R::ONE; count];
                                (0..ncomp_kg)
                                    .map(|c| {
                                        let potential: Vec<R> = (0..count)
                                            .map(|i| {
                                                let p = slice[i];
                                                let v = xc.potential[c][p]
                                                    + if c == 0 { v_h[p] } else { R::ZERO };
                                                v * kg.share[first + i]
                                            })
                                            .collect();
                                        let mut f = Cx::cross(&bch.value, &bch.value, &potential);
                                        if meta {
                                            let factor: Vec<R> = (0..count)
                                                .map(|i| {
                                                    xc.tau[c][slice[i]] * half * kg.share[first + i]
                                                })
                                                .collect();
                                            for a in 0..3 {
                                                f += Cx::cross(
                                                    &bch.gradient[a],
                                                    &bch.gradient[a],
                                                    &factor,
                                                );
                                            }
                                        }
                                        if gradient {
                                            let u: [Vec<R>; 3] = std::array::from_fn(|a| {
                                                (0..count)
                                                    .map(|i| {
                                                        xc.flux[c][a][slice[i]]
                                                            * kg.share[first + i]
                                                    })
                                                    .collect()
                                            });
                                            let grad = Cx::combine(&bch.gradient, &u);
                                            let cross = Cx::cross(&bch.value, &grad, &ones);
                                            f += &cross + cross.adjoint();
                                        }
                                        f
                                    })
                                    .collect()
                            })
                            .collect();
                        for part in partials {
                            for (c, mat) in part.into_iter().enumerate() {
                                parts[c] += mat;
                            }
                        }
                    }
                    let wedge_full = assemble(&[
                        parts[0].clone(),
                        parts[1].clone(),
                        parts[2].clone(),
                        parts[3].clone(),
                    ]);
                    let conjugate = wedge_full.map(|z| z.conj());
                    let mut done = Matrix::<R>::zeros(m2, m2);
                    for (u, anti) in lifts {
                        if *anti {
                            done += u * &conjugate * u.adjoint();
                        } else {
                            done += u * &wedge_full * u.adjoint();
                        }
                    }
                    let mut full = hermitian(&done) + &core[k];
                    if exact > 0. {
                        full += &exchange_operators[k];
                    }
                    if !hubbard_v.is_empty() {
                        full += self.hubbard_spinor_fock(k, &hubbard_v);
                    }
                    if let Some(v) = box_fock.get(k) {
                        full += v;
                    }
                    next.push(hermitian(&full));
                    continue;
                }
                let parts = std::mem::take(&mut plain_parts[plain_pos]);
                plain_pos += 1;
                let mut f0 = &parts[0] + &self.kinetic[k] + &self.nuclear[k];
                f0 = hermitian(&f0);
                let [p0, p1, p2, p3] = [f0, parts[1].clone(), parts[2].clone(), parts[3].clone()];
                let channel = &channels[k];
                let full = assemble(&[
                    p0,
                    hermitian(&(&p1 + &channel[0])),
                    hermitian(&(&p2 + &channel[1])),
                    hermitian(&(&p3 + &channel[2])),
                ]);
                let full = if exact > 0. {
                    full + &exchange_operators[k]
                } else {
                    full
                };
                let full = match box_fock.get(k) {
                    Some(v) => full + v,
                    None => full,
                };
                let full = if hubbard_v.is_empty() {
                    full
                } else {
                    full + self.hubbard_spinor_fock(k, &hubbard_v)
                };
                next.push(hermitian(&full));
            }
            if let Some((defect, _)) = cycle {
                for (f, d) in next.iter_mut().zip(defect) {
                    *f += d;
                }
            }
            let total = e_kin
                + e_en
                + e_so
                + e_h
                + xc.energy
                + e_exact
                + e_hubbard
                + e_solvation
                + R::constant(self.es.nuclear_repulsion)
                - entropy;
            if let Some(f) = fixed.as_deref_mut() {
                let electronic =
                    e_kin + e_en + e_so + e_h + xc.energy + e_exact + e_hubbard + e_solvation;
                f.built = Some((next.swap_remove(0), electronic));
                break;
            }
            out.exact_exchange = e_exact.report();
            out.energy = total.report();
            out.solvation = solvation_eval.map(|s| s.state);
            out.kinetic = e_kin.report();
            out.electron_nuclear = e_en.report();
            out.spin_orbit = e_so.report();
            out.hartree = e_h.report();
            out.exchange_correlation = xc.energy.report();
            out.entropy_term = entropy.report();
            out.grid_electrons = grid_electrons.report();
            out.fermi = mu.report();
            out.iterations = iteration + 1;
            out.magnetic_moment = moment
                .iter()
                .map(|v| v.report() * v.report())
                .sum::<f64>()
                .sqrt();
            // The Mulliken charges of the spinor populations.
            out.mulliken_charges = self.charges.clone();
            for (k, c) in coefficients.iter().enumerate() {
                let sc = &s2[k] * c;
                for (band, occupation) in occupations[k].iter().enumerate() {
                    let f = *occupation * weights[k];
                    for mu_i in 0..m2 {
                        let gross = (c[(mu_i, band)].conj() * sc[(mu_i, band)]).re;
                        out.mulliken_charges[self.function_atom[mu_i % m]] -= (f * gross).report();
                    }
                }
            }
            if sym.is_some() {
                let mut population: Vec<f64> = self
                    .charges
                    .iter()
                    .zip(&out.mulliken_charges)
                    .map(|(z, q)| z - q)
                    .collect();
                self.average_atoms(&mut population, 0.);
                for ((q, z), p) in out
                    .mulliken_charges
                    .iter_mut()
                    .zip(&self.charges)
                    .zip(&population)
                {
                    *q = z - p;
                }
            }
            // The Mulliken spin vector of each atom, one signed moment along the total one.
            let mut spin: Vec<Vec<R>> = (0..3).map(|_| vec![R::ZERO; self.charges.len()]).collect();
            for (k, c) in coefficients.iter().enumerate() {
                let sc = &s2[k] * c;
                for (band, occupation) in occupations[k].iter().enumerate() {
                    let f = *occupation * weights[k];
                    for (mu, &atom) in self.function_atom.iter().enumerate() {
                        let (up, down) = (c[(mu, band)], c[(m + mu, band)]);
                        let (s_up, s_down) = (sc[(mu, band)], sc[(m + mu, band)]);
                        let flip = up.conj() * s_down;
                        let back = down.conj() * s_up;
                        spin[0][atom] += f * (flip + back).re;
                        spin[1][atom] += f * (flip - back).im;
                        spin[2][atom] += f * (up.conj() * s_up - down.conj() * s_down).re;
                    }
                }
            }
            if let Some(sym) = sym {
                average_axial_atoms(sym, &mut spin);
            }
            out.mulliken_spin = mandacaru_math::partial_charges::project_moments(&spin);
            out.symmetry_operations = sym.map_or(1, |s| s.reversal.iter().filter(|r| !**r).count());
            out.antiunitary_operations =
                sym.map_or(0, |s| s.reversal.iter().filter(|r| **r).count());
            // Convergence: the commutator error and the energy change.
            let mut error = vec![];
            let mut size = R::ZERO;
            for k in 0..nk {
                let c = &coefficients[k];
                let occupied = DMatrix::from_fn(m2, m2, |i, j| {
                    if i == j {
                        Complex::new(occupations[k][i], R::ZERO)
                    } else {
                        Complex::new(R::ZERO, R::ZERO)
                    }
                });
                let d = c * occupied * c.adjoint();
                let commutator = &next[k] * &d * &s2[k] - &s2[k] * &d * &next[k];
                let e = x[k].adjoint() * commutator * &x[k];
                size += e.iter().map(|z| z.re * z.re + z.im * z.im).sum::<R>();
                error.extend(flatten(&e));
            }
            let size = size.root();
            let diff = total - energy_old;
            let change = diff.mag();
            let delta = (iteration > 0).then_some(diff.report());
            energy_old = total;
            out.scf_iterations.push(ScfRow {
                iteration: iteration + 1,
                energy: total.report(),
                delta,
                residual: size.report(),
                moment: Some(out.magnetic_moment),
            });
            self.ctx.report(|| {
                mandacaru_math::progress::Progress::new("crystal_scf")
                    .count("iteration", iteration + 1)
                    .energy("energy", total.report())
                    .energy_if("delta", delta)
                    .number("residual", size.report())
                    .number("moment", out.magnetic_moment)
            });
            // The energy of a float32 solve is known to a few units of its precision: a tolerance
            // below that is unreachable and is met at the precision the type has (float64 keeps
            // the tolerance it is given).
            let reach = if std::mem::size_of::<R>() == 4 {
                options
                    .tolerance
                    .max(4. * f64::from(f32::EPSILON) * (1. + total.report().abs()))
            } else {
                options.tolerance
            };
            if size.report() < reach.sqrt() * 1e-1 && change.report() < reach {
                // The levels of the Fock matrix of the converged density. The orbitals and levels
                // the forces read are its eigenvectors too (the loop's own come from the Fock
                // matrix of the step before, which a symmetric dimer's start already diagonalizes
                // to the converged orbitals with stale levels: the energy-weighted overlap term
                // of the forces needs the levels of the converged Fock matrix).
                let mut solved = Vec::with_capacity(nk);
                for k in 0..nk {
                    let transformed = hermitian(&(x[k].adjoint() * &next[k] * &x[k]));
                    solved.push(blocked_eigen(k, transformed)?);
                }
                let fresh: Vec<Vec<R>> = solved.iter().map(|(v, _)| v.to_vec()).collect();
                // A density that commutes with its Fock matrix may still fill the wrong bands
                // (an extrapolated Fock matrix with huge weights can lead the iteration to such a
                // state): its band energy then lies above that of the filling of the same Fock
                // matrix, and the iteration goes on from that filling with a new window.
                let (refilled, _) =
                    fill_spinor_bands(&fresh, &weights, electrons, options, smeared, m2, global)?;
                let mut excess = R::ZERO;
                for k in 0..nk {
                    for (i, f) in occupations[k].iter().enumerate() {
                        let c = coefficients[k].column(i);
                        excess += weights[k] * *f * (c.adjoint() * &next[k] * c)[(0, 0)].re;
                    }
                    for (f, e) in refilled[k].iter().zip(&fresh[k]) {
                        excess -= weights[k] * *f * *e;
                    }
                }
                if excess.report() < 1e-3 {
                    out.converged = true;
                    out.fock = super::numbers_of(&next);
                    levels = fresh;
                    for (k, (values, vectors)) in solved.into_iter().enumerate() {
                        if let Some(state) = captured.as_mut() {
                            state.coefficients[k] = crate::scf::linalg::cx_mul(&x[k], &vectors);
                            state.eigenvalues[k] = values.to_vec();
                        }
                    }
                    break;
                }
                history.clear();
                previous = None;
                fock = next;
                continue;
            }
            previous = Some(fock.clone());
            let max_history = options.history.unwrap_or(8).clamp(1, 32);
            history.push((next.iter().flat_map(flatten).collect(), error));
            if history.len() > max_history {
                history.remove(0);
            }
            let count = history.len();
            let mixing = if count > 1 && iteration >= 2 {
                crate::scf::mixer::pulay_weighted_coefficients(&history, 2 * m2 * m2, &weights)
            } else {
                None
            };
            fock = match mixing {
                Some(w) => {
                    let mut mixed = vec![R::ZERO; history[0].0.len()];
                    for (wi, (f, _)) in w.iter().zip(&history) {
                        for (a, b) in mixed.iter_mut().zip(f) {
                            *a += *wi * *b;
                        }
                    }
                    let mut it = mixed.chunks(2 * m2 * m2);
                    (0..nk)
                        .map(|_| {
                            let chunk = it.next().unwrap_or(&[]);
                            Matrix::<R>::from_fn(m2, m2, |i, j| {
                                let p = 2 * (j * m2 + i);
                                Complex::new(chunk[p], chunk[p + 1])
                            })
                        })
                        .collect()
                }
                _ => next,
            };
        }
        if out.fock.is_empty() {
            out.fock = super::numbers_of(&fock);
        }
        let reported: Vec<Vec<f64>> = levels
            .iter()
            .map(|e| e.iter().map(|v| v.report()).collect())
            .collect();
        out.eigenvalues = self.unfold_blocks(&reported, 1);
        out.eigensolve = Self::eigensolve_report(&solvers);
        out.exchange_points = self.exchange_points();
        let state = captured.ok_or_else(|| invalid("the spinor solve ran no iteration"))?;
        Ok((out, state))
    }
}
