//! The analytic force and stress of a variational state of an embedded spinor (spin-orbit)
//! crystal model at Gamma: the spinor form of [`super::embedding_gradient`]. Every density of the
//! problem is time-reversal even, so the functional, the rVV10 term, the reaction field and the
//! Coulomb terms act on the charge density alone (the collinear sweeps), the exact exchange,
//! the Hubbard term and the spin-orbit operator on the whole spinor density (the spinor sweeps).
//! The model spinors are the S-complement of the environment; the canonical, localization
//! (quaternion Pipek-Mezey or SPADE) and coupled-perturbed conditions carry complex multipliers.
use super::embedding_gradient::{Embedded, Energy, Ground};
use super::spinor::{blkdiag, SpinorState};
use super::spinor_embedding::SpinorPartition;
use super::spinor_model::Frame;
use super::{Matrix, Options, Solid, State};
use crate::atom_centered::periodic::gradient::Part;
use crate::atom_centered::periodic::response::gradient::NonlocalGround;
use crate::atom_centered::periodic::spinor_gradient::{derivatives_passes, spin_orbit_derivatives};
use crate::embedding::{spinor_localization_multipliers, EmbeddingSpec};
use crate::spinor_factorized::SpinorFactorized;
use crate::variational_gradient::{embed_active_state, pair_density_forms, pair_frame_source};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, raised_tolerance, Context, Result};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// The spin blocks of the `+U` shell potentials.
type Occupations<R> = Vec<[Matrix<R>; 4]>;

fn zero<R: MolecularReal>() -> Complex<R> {
    Complex::new(R::ZERO, R::ZERO)
}

fn herm<R: MolecularReal>(x: &Matrix<R>) -> Matrix<R> {
    super::hermitian(x)
}

fn largest<R: MolecularReal>(x: &Matrix<R>) -> R {
    x.iter().fold(R::ZERO, |m, z| m.larger(z.re.hyp(z.im)))
}

/// `Re tr(a^+ b)`.
fn dot<R: MolecularReal>(a: &Matrix<R>, b: &Matrix<R>) -> R {
    a.iter()
        .zip(b.iter())
        .fold(R::ZERO, |s, (a, b)| s + a.re * b.re + a.im * b.im)
}

/// The charge density `Re (x_uu + x_dd)`, symmetrized, of a spinor density matrix.
fn charge<R: MolecularReal>(x: &Matrix<R>) -> DMatrix<R> {
    let m = x.nrows() / 2;
    let block = DMatrix::from_fn(m, m, |p, q| x[(p, q)].re + x[(m + p, m + q)].re);
    (&block + block.transpose()) * R::constant(0.5)
}

/// The largest violation of time-reversal evenness: `x_uu = conj(x_dd)`, `x_ud = -conj(x_du)`.
fn odd_part<R: MolecularReal>(x: &Matrix<R>) -> R {
    let m = x.nrows() / 2;
    let mut worst = R::ZERO;
    for p in 0..m {
        for q in 0..m {
            let d = x[(p, q)] - x[(m + p, m + q)].conj();
            let o = x[(p, m + q)] + x[(m + p, q)].conj();
            worst = worst.larger(d.re.hyp(d.im)).larger(o.re.hyp(o.im));
        }
    }
    worst
}

impl<R: MolecularReal> Solid<R> {
    /// The collinear point fields of the charge density `d` (spin summed): what the functional,
    /// the rVV10 pair sum and the reaction field of a time-reversal even state read.
    fn ground_of_charge<'a>(
        &'a self,
        options: &Options,
        state: &'a State<R>,
        nonlocal_reach: f64,
        d: &DMatrix<R>,
    ) -> Result<Ground<'a, R>> {
        let (orbitals, values) = self.decomposed(d)?;
        let pass = self.fock_pass(options, (0., 0.), &[orbitals], &[values], (1, 2.), None)?;
        let definition = mandacaru_models::functional(&options.functional)?;
        let kind = definition.semilocal;
        let density = self.spin_halves(d, kind.gradient() || kind.meta())?;
        let nonlocal = definition
            .nonlocal_b
            .map(|b| NonlocalGround::new(self, b, nonlocal_reach, &density));
        Ok(Ground {
            state,
            kind,
            pass,
            density,
            nonlocal,
            matrix: d.clone(),
            spinor: true,
        })
    }

    /// The eigen-decomposition of a Hermitian spinor density matrix: a complete S-orthonormal set
    /// of spinors and their (signed) occupations.
    fn decomposed_spinor(&self, x: &Matrix<R>) -> Result<(Matrix<R>, Vec<R>)> {
        let inverse = blkdiag(&self.orthogonalizer(0)?);
        let root = blkdiag(self.overlap_k(0)) * &inverse;
        let (values, vectors) = eigen(herm(&(root.adjoint() * x * &root)))?;
        Ok((inverse * vectors, values.to_vec()))
    }

    /// `dF/dD . x` of the spinor Kohn-Sham operator at the charge density of `ground` for a
    /// time-reversal even spinor density `x`.
    fn spinor_kernel(
        &self,
        ground: &Ground<'_, R>,
        exact: (f64, f64),
        x: &Matrix<R>,
    ) -> Result<Matrix<R>> {
        let x = herm(x);
        let local = self.kernel(ground, &charge(&x))?;
        let mut matrix = blkdiag(&local.map(|v| Complex::new(v, R::ZERO)));
        if exact.0 > 0. && largest(&x) > R::ZERO {
            let (c, f) = self.decomposed_spinor(&x)?;
            let k = self.signed_weights(|| self.spinor_exchange_matrices(&[c], &[f], exact))?;
            matrix += &k.0[0];
        }
        if self.has_hubbard() {
            let v = self.hubbard_spinor_field(&x, exact.0, true)?;
            matrix += self.hubbard_spinor_fock(0, &v);
        }
        Ok(herm(&matrix))
    }

    /// The `+U` potentials of the spinor density `x`, without the constant part when `linear`.
    fn hubbard_spinor_field(
        &self,
        x: &Matrix<R>,
        exact: f64,
        linear: bool,
    ) -> Result<Occupations<R>> {
        let potential = |x: &Matrix<R>| -> Result<Occupations<R>> {
            let (c, f) = self.decomposed_spinor(x)?;
            let n = self.hubbard_spinor_occupations(&[c], &[f], exact, false);
            Ok(self.hubbard_spinor_potentials(&n, &[])?.1)
        };
        let mut v = potential(x)?;
        if linear {
            let size = x.nrows();
            let at_zero = potential(&Matrix::<R>::zeros(size, size))?;
            for (v, v0) in v.iter_mut().zip(at_zero) {
                for (v, v0) in v.iter_mut().zip(v0) {
                    *v -= v0;
                }
            }
        }
        Ok(v)
    }

    /// The spinor form of `hubbard_overlap_weight`.
    fn hubbard_spinor_overlap_weight(
        &self,
        exact: f64,
        total: (&Matrix<R>, &Matrix<R>),
        active: (&Matrix<R>, &Matrix<R>),
    ) -> Result<DMatrix<R>> {
        let mut out = Matrix::<R>::zeros(self.m(), self.m());
        for ((d, response), sign) in [(total, R::ONE), (active, -R::ONE)] {
            let v = self.hubbard_spinor_field(d, exact, false)?;
            let dv = self.hubbard_spinor_field(response, exact, true)?;
            let z = self.hubbard_spinor_overlap_response(0, &herm(&(d + response)), &v)
                + self.hubbard_spinor_overlap_response(0, &herm(d), &dv);
            out += z * Complex::new(sign, R::ZERO);
        }
        let out = out.map(|z| z.re);
        Ok((&out + out.transpose()) * R::constant(0.5))
    }

    /// The force (and stress) of the state whose densities `densities` (over the model's spinor
    /// slots) belong to the embedded spinor model of `state`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn embedded_spinor_forces(
        &self,
        ctx: &Context,
        basis: &Basis,
        options: &Options,
        state: &SpinorState<R>,
        (active_atoms, spec): (&[usize], &EmbeddingSpec),
        orbitals: (&[usize], &[usize]),
        densities: (&[Complex<R>], &[Complex<R>]),
        factorized: Option<&SpinorFactorized<R>>,
        stress: bool,
    ) -> Result<Embedded<R>> {
        let single = std::mem::size_of::<R>() == 4;
        let (frame, _, report, partition) =
            self.embed_spinor(ctx, basis, options, state, active_atoms, spec)?;
        if !partition.converged {
            return Err(invalid(
                "the force of an embedded crystal needs a converged localization",
            ));
        }
        let SpinorPartition {
            levels_frame: model,
            active: local_active,
            environment,
            extra: partition_extra,
            slot_of,
            ..
        } = partition;
        let (m, na) = (self.m(), report.active_orbitals);
        let m2 = 2 * m;
        let (n_model, nae) = (model.ncols(), 2 * na);
        let nbe = environment.ncols();
        let nocc = nae + nbe;
        if n_model + nbe != m2 {
            return Err(invalid(
                "the embedded model and its environment do not span the basis",
            ));
        }
        // The canonical basis `[model occupied, environment, model virtual]` and the localized
        // one `basis_l = basis_c T`; `at(l)` is the canonical column of the model level `l`.
        let at = |level: usize| if level < nae { level } else { level + nbe };
        let column = |i: usize| -> DVector<Complex<R>> {
            if i < nae {
                model.column(i).into_owned()
            } else if i < nocc {
                environment.column(i - nae).into_owned()
            } else {
                model.column(i - nbe).into_owned()
            }
        };
        let basis_c =
            Matrix::<R>::from_columns(&(0..m2).map(column).collect::<Vec<DVector<Complex<R>>>>());
        let overlap2 = blkdiag(self.overlap_k(0));
        let mut turn = Matrix::<R>::identity(m2, m2);
        let p = model.columns(0, nae).adjoint() * &overlap2 * &local_active;
        turn.view_mut((0, 0), (nae, nae)).copy_from(&p);
        let basis_l = &basis_c * &turn;
        let occupied_l = basis_l.columns(0, nocc).into_owned();
        let active_l = basis_l.columns(0, nae).into_owned();
        let d_t = &occupied_l * occupied_l.adjoint();
        let d_a = &active_l * active_l.adjoint();
        let (f_t, _, ground_state) = self.fock_of_spinors(basis, options, &occupied_l)?;
        let gas = options.without_solvent();
        let (f_a, _, _) = self.fock_of_spinors(basis, &gas, &active_l)?;
        let exact = (ground_state.exchange_fraction, ground_state.exchange_omega);
        let mut pseudo = self.pseudo_state(&DMatrix::zeros(m, m))?;
        pseudo.degeneracy = 2.;
        let ground_t =
            self.ground_of_charge(options, &pseudo, ground_state.nonlocal_reach, &charge(&d_t))?;
        let ground_a =
            self.ground_of_charge(&gas, &pseudo, ground_state.nonlocal_reach, &charge(&d_a))?;

        // The densities of the state over the model spinors it occupies, in canonical columns.
        let (frozen, active) = orbitals;
        let size = active.len();
        if densities.0.len() != size * size || densities.1.len() != size.pow(4) {
            return Err(invalid(
                "the spinor densities must be N^2 and N^4 over the model's spinors",
            ));
        }
        let _memory = ctx.reserve(mandacaru_math::product(&[m2, m2, m2, m2, 16 * 12])?)?;
        let mut part = Model::canonical_view(ctx, n_model / 2, [na, na])?;
        part.spinor = true;
        part.orbital_indices = active.to_vec();
        part.frozen_indices = frozen.to_vec();
        let (one_full, two_full) = embed_active_state(&part, n_model, densities.0, densities.1)?;
        let used: Vec<usize> = frozen.iter().chain(active).copied().collect();
        let t = used.len();
        let mut level_of = vec![0; n_model];
        for (level, &slot) in slot_of.iter().enumerate() {
            level_of[slot] = level;
        }
        let columns: Vec<usize> = used.iter().map(|&s| at(level_of[s])).collect();
        let one = Matrix::<R>::from_fn(t, t, |a, b| one_full[used[a] * n_model + used[b]]);
        let one = herm(&one);
        let two: Vec<Complex<R>> = {
            let nm = n_model;
            (0..t.pow(4))
                .map(|k| {
                    let (a, b, c, d) = (k / (t * t * t), (k / (t * t)) % t, (k / t) % t, k % t);
                    two_full[((used[a] * nm + used[b]) * nm + used[c]) * nm + used[d]]
                })
                .collect()
        };
        let orbitals_t = Matrix::<R>::from_columns(
            &columns
                .iter()
                .map(|&c| basis_c.column(c).into_owned())
                .collect::<Vec<_>>(),
        );
        let d = &orbitals_t * one.transpose() * orbitals_t.adjoint();
        let d = herm(&d);
        // `<q b|c e>`, `q` any canonical spinor, `b`, `c`, `e` the model's.
        let rows = if self.fit_coulomb {
            let full = self.fitted_pair_tensor(ctx, &basis_c)?;
            let mut rows = ctx.allocate::<Complex<R>>(mandacaru_math::product(&[m2, t, t, t])?)?;
            for (k, v) in rows.as_mut_slice().iter_mut().enumerate() {
                let (q, b, c, e) = (k / (t * t * t), (k / (t * t)) % t, (k / t) % t, k % t);
                *v = full.as_slice()[((q * m2 + columns[b]) * m2 + columns[c]) * m2 + columns[e]];
            }
            rows
        } else {
            self.spinor_pair_tensor_rows(ctx, &basis_c, &columns)?
        };
        let g =
            |q: usize, b: usize, c: usize, e: usize| rows.as_slice()[((q * t + b) * t + c) * t + e];
        let core = self.spinor_one_body(basis);
        let h = basis_c.adjoint() * (&core + &f_t - &f_a) * &basis_c;

        // The energy of the model at these densities.
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let mut energy = R::constant(self.es.nuclear_repulsion + vm * na as f64) + partition_extra;
        for a in 0..t {
            for b in 0..t {
                energy += (h[(columns[a], columns[b])] * one[(a, b)]).re;
            }
        }
        let half = R::constant(0.5);
        for a in 0..t {
            for b in 0..t {
                for c in 0..t {
                    for e in 0..t {
                        energy +=
                            half * (two[((a * t + b) * t + c) * t + e] * g(columns[a], b, c, e)).re;
                    }
                }
            }
        }

        // `W_qp = 2 (generalized Fock)`, so that `dE = Re <W, kappa>` over the canonical basis.
        let mut w = Matrix::<R>::zeros(m2, m2);
        let h_one = Matrix::<R>::from_fn(m2, t, |q, b| h[(q, columns[b])]) * one.transpose();
        let two_ = Complex::new(R::constant(2.), R::ZERO);
        for (a, &p) in columns.iter().enumerate() {
            ctx.check_cancelled()?;
            for q in 0..m2 {
                let mut sum = h_one[(q, a)];
                for b in 0..t {
                    for c in 0..t {
                        for e in 0..t {
                            sum += two[((a * t + b) * t + c) * t + e] * g(q, b, c, e);
                        }
                    }
                }
                w[(q, p)] = two_ * sum;
            }
        }

        // A truncated double factorization adds the response of its leaves.
        let truncation = match factorized.filter(|f| f.truncation > 0.) {
            Some(df) if densities.1.iter().any(|v| *v != zero()) => {
                // The model slots first, the environment behind them.
                let full = Matrix::<R>::from_fn(m2, m2, |i, j| {
                    if j < n_model {
                        frame.coefficients[(i, j)]
                    } else {
                        environment[(i, j - n_model)]
                    }
                });
                let all = Frame {
                    coefficients: full,
                    energies: frame.energies.clone(),
                    occupied: frame.occupied.clone(),
                    root: frame.root.clone(),
                    inverse: frame.inverse.clone(),
                };
                let parts = self.loewdin(ctx, &all)?;
                let response = crate::cholesky_force::spinor_truncation_response(
                    ctx,
                    &parts.factors,
                    df,
                    &parts.spinors,
                    active,
                    densities.1,
                )?;
                let added = self.truncation_densities(ctx, &all, &parts, &response)?;
                // Rows of the response over `[model slots, environment]` to canonical columns.
                let row = |r: usize| {
                    if r < n_model {
                        at(level_of[r])
                    } else {
                        nae + (r - n_model)
                    }
                };
                for (k, &slot) in active.iter().enumerate() {
                    let p = at(level_of[slot]);
                    for r in 0..m2 {
                        w[(row(r), p)] += response.fock[(r, k)] * two_;
                    }
                }
                energy += response.energy;
                Some(added)
            }
            _ => None,
        };

        // The pair frame of the model spinors.
        let fock = basis_c.adjoint() * &f_t * &basis_c;
        let resolution = crate::frame::degeneracy_tolerance::<R>();
        let eps: Vec<R> = (0..m2)
            .map(|p| {
                if (nae..nocc).contains(&p) {
                    // The localized environment spinors are no eigenvectors: no partners.
                    R::constant(-1e6 - (p as f64))
                } else {
                    fock[(p, p)].re
                }
            })
            .collect();
        {
            let root = frame.root.map(|v| Complex::new(v, R::ZERO));
            let lowdin = blkdiag(&root) * &basis_c;
            let mut anti = (&w - w.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
            let original = anti.clone();
            let occupied = |p: usize| p < nocc;
            pair_frame_source(&lowdin, &eps, &occupied, &[], &mut anti)?;
            for p in 0..m2 {
                for q in 0..m2 {
                    if p != q && occupied(p) == occupied(q) && (eps[p] - eps[q]).mag() < resolution
                    {
                        anti[(p, q)] = zero();
                    }
                }
            }
            w += anti - original;
        }

        // Multipliers of the canonical conditions of the model spinors, `<p|F|q> = 0`.
        let degenerate = resolution;
        let mixing = R::constant(if single { 1e-4 } else { 1e-9 });
        let mut zc = Matrix::<R>::zeros(m2, m2);
        for (start, end) in [(0, nae), (nocc, m2)] {
            for p in start..end {
                for q in p + 1..end {
                    let slope = w[(p, q)] - w[(q, p)].conj();
                    let gap = fock[(p, p)].re - fock[(q, q)].re;
                    if gap.mag() < degenerate {
                        if slope.re.hyp(slope.im) > mixing {
                            return Err(invalid(
                                "the variational force of a crystal state that mixes exactly degenerate spinors is not built",
                            ));
                        }
                        continue;
                    }
                    zc[(p, q)] = -slope / Complex::new(gap, R::ZERO);
                }
            }
        }
        // Their derivative of the orbitals, at fixed `F`.
        let zc_sym = (&zc + zc.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
        w += &fock * &zc_sym * two_;
        let zc_ao = herm(&(&basis_c * &zc_sym * basis_c.adjoint()));

        let delta = &d - &d_a;
        let delta_t = &delta + &zc_ao;
        let tr_tolerance = R::constant(if single { 1e-3 } else { 1e-6 });
        if odd_part(&d) > tr_tolerance {
            return Err(invalid(
                "the force of an embedded spin-orbit crystal needs a time-reversal even variational state",
            ));
        }
        let m_t = &f_t + self.spinor_kernel(&ground_t, exact, &delta_t)?;
        let m_a = -&f_t - self.spinor_kernel(&ground_a, exact, &delta)?;
        let add_columns = |w: &mut Matrix<R>, operator: &Matrix<R>, count: usize| {
            let image = basis_c.adjoint() * operator * basis_c.columns(0, count);
            let turned = turn.view((0, 0), (count, count)).into_owned();
            // `tr[M D]` with `D = L L^+`, `L` the localized columns.
            let image = image * &turned * turned.adjoint() * two_;
            for p in 0..count {
                for q in 0..m2 {
                    w[(q, p)] += image[(q, p)];
                }
            }
        };
        add_columns(&mut w, &m_t, nocc);
        add_columns(&mut w, &m_a, nae);
        let mut w = turn.adjoint() * w * &turn;
        let fock_l = basis_l.adjoint() * &f_t * &basis_l;

        // The localization conditions among the occupied Kramers pairs.
        let spade = spec.options.localizer == "spade";
        let n_atoms = self.numbers.len();
        let overlap_real = self.overlap_k(0).map(|z| z.re);
        let lowdin = spade
            || matches!(
                spec.options.population,
                crate::embedding::localize::Population::Lowdin
            );
        let regions: Vec<Vec<bool>> = if spade {
            vec![self
                .function_atom
                .iter()
                .map(|a| active_atoms.contains(a))
                .collect()]
        } else {
            (0..n_atoms)
                .map(|atom| self.function_atom.iter().map(|&a| a == atom).collect())
                .collect()
        };
        let overlap_weight = spinor_localization_multipliers(
            &overlap_real,
            &regions,
            (lowdin, spade),
            (na, nocc / 2),
            &basis_l,
            &mut w,
        )?;
        let occupied_l = basis_l.columns(0, nocc).into_owned();

        // The coupled-perturbed solve `A z = -(W_vo - W_ov^+)` over virtual-occupied pairs.
        let nv = m2 - nocc;
        let virtuals = basis_l.columns(nocc, nv).into_owned();
        let f_oo = fock_l.view((0, 0), (nocc, nocc)).into_owned();
        let e_v: Vec<R> = (0..nv).map(|a| fock_l[(nocc + a, nocc + a)].re).collect();
        let density_of = |z: &Matrix<R>| herm(&(&virtuals * z * occupied_l.adjoint()));
        let apply = |z: &Matrix<R>| -> Result<Matrix<R>> {
            let dd = density_of(z) * two_;
            let kernel = self.spinor_kernel(&ground_t, exact, &dd)?;
            let mut out = virtuals.adjoint() * kernel * &occupied_l - z * &f_oo;
            for a in 0..nv {
                for r in 0..nocc {
                    out[(a, r)] += z[(a, r)] * e_v[a];
                }
            }
            Ok(out)
        };
        let rhs = Matrix::<R>::from_fn(nv, nocc, |a, r| {
            -(w[(nocc + a, r)] - w[(r, nocc + a)].conj())
        });
        let precondition = |x: &Matrix<R>| -> Matrix<R> {
            Matrix::<R>::from_fn(x.nrows(), x.ncols(), |a, r| {
                x[(a, r)] / (e_v[a] - f_oo[(r, r)].re).larger(R::constant(0.05))
            })
        };
        let floor = if ground_t.pass.solvation_eval.is_some() {
            1e-9
        } else {
            1e-11
        };
        let tolerance = raised_tolerance::<R>(floor, 16);
        let mut z = Matrix::<R>::zeros(nv, nocc);
        if nv > 0 && largest(&rhs) > R::ZERO {
            let mut r = rhs.clone();
            let mut s = precondition(&r);
            let mut p = s.clone();
            let mut rs = dot(&r, &s);
            let mut best = largest(&r);
            let mut stalled = 0;
            for _ in 0..200 {
                ctx.check_cancelled()?;
                let ap = apply(&p)?;
                let curvature = dot(&p, &ap);
                if curvature <= R::ZERO {
                    if largest(&r) <= tolerance.root() {
                        break;
                    }
                    return Err(invalid(
                        "the orbital Hessian of the Kohn-Sham state is not positive definite",
                    ));
                }
                let step = rs / curvature;
                z += &p * Complex::new(step, R::ZERO);
                r -= ap * Complex::new(step, R::ZERO);
                let size = largest(&r);
                if size <= tolerance {
                    break;
                }
                if size < best * R::constant(0.5) {
                    (best, stalled) = (size, 0);
                } else {
                    stalled += 1;
                    if (single || ground_t.pass.solvation_eval.is_some()) && stalled > 12 {
                        break;
                    }
                }
                s = precondition(&r);
                let next = dot(&r, &s);
                p = &s + p * Complex::new(next / rs, R::ZERO);
                rs = next;
            }
        }
        let z_ao = density_of(&z);
        // The explicit orbital derivative of `tr[Z F]` and its density dependence.
        let kernel_z = self.spinor_kernel(&ground_t, exact, &z_ao)?;
        let added = fock_l.columns(0, nocc) * z.adjoint();
        for a in 0..nv {
            for q in 0..m2 {
                w[(q, nocc + a)] += added[(q, a)];
            }
        }
        let added = fock_l.columns(nocc, nv) * &z;
        let image = basis_l.adjoint() * &kernel_z * &occupied_l * two_;
        for r in 0..nocc {
            for q in 0..m2 {
                w[(q, r)] += added[(q, r)] + image[(q, r)];
            }
        }
        let residual = largest(&(&w - w.adjoint()));
        if !single && residual > R::constant(1e-4) {
            return Err(invalid(format!(
                "the embedded force Lagrangian is not stationary (residual {:e})",
                residual.report()
            )));
        }
        let weighted_ao = herm(&(&basis_l * herm(&w) * basis_l.adjoint()));
        let mut weighted = charge(&weighted_ao) * half - overlap_weight;
        if let Some((_, motion)) = &truncation {
            weighted += motion;
        }

        // The explicit derivative at fixed coefficients.
        let response = &delta_t + &z_ao;
        if self.has_hubbard() {
            weighted -=
                self.hubbard_spinor_overlap_weight(exact.0, (&d_t, &response), (&d_a, &delta))?;
        }
        let one_ao = &d_t - &d_a + &zc_ao + &z_ao + &d;
        let mut forms = vec![
            (R::ONE, charge(&(&response + &d_t))),
            (-R::ONE, charge(&response)),
            (-R::ONE, charge(&d)),
            (R::ONE, charge(&delta)),
        ];
        let pivot_pairs = truncation.as_ref().map(|(pairs, _)| pairs.as_slice());
        for form in pair_density_forms(&orbitals_t, two, pivot_pairs)? {
            forms.push((form.lambda, form.dense()));
        }
        let (along_t, _) = self.kernel_fields(&ground_t, &charge(&response))?;
        let (along_a, _) = self.kernel_fields(&ground_a, &charge(&delta))?;
        let one_ = Some(R::ONE);
        let mut extra = vec![
            // `E_xc[D_t]` and the kernel along the response density.
            self.field_pass(
                &ground_t,
                &charge(&d_t),
                one_,
                Some((&along_t, R::ONE)),
                Energy::Own(R::ONE),
            )?,
            self.field_pass(
                &ground_a,
                &charge(&d_a),
                Some(-R::ONE),
                Some((&along_a, -R::ONE)),
                Energy::Own(-R::ONE),
            )?,
            self.field_pass(&ground_t, &charge(&response), one_, None, Energy::Potential)?,
            self.field_pass(
                &ground_a,
                &charge(&delta),
                Some(-R::ONE),
                None,
                Energy::Potential,
            )?,
        ];
        let reaction = ground_t.pass.solvation_eval.clone();
        let reaction_response = self.solvent_response(&ground_t, &charge(&response))?;
        if let Some(own) = &reaction {
            let mut of_ground = own.clone();
            let mut of_response = own.clone();
            of_response.v_solv_atom.iter_mut().for_each(|v| *v = 0.);
            if let Some(change) = &reaction_response {
                for (v, d) in of_ground.v_solv_atom.iter_mut().zip(&change.v_solv_atom) {
                    *v += *d;
                }
                for (g, d) in of_ground
                    .grad_v_solv_atom
                    .iter_mut()
                    .zip(&change.grad_v_solv_atom)
                {
                    for k in 0..3 {
                        g[k] += d[k];
                    }
                }
            }
            extra[0].0.solvation = Some(of_ground);
            extra[2].0.solvation = Some(of_response);
        }
        let along_total =
            self.nonlocal_response(&ground_t, &charge(&response), R::ONE, &mut extra[2].0)?;
        let along_active =
            self.nonlocal_response(&ground_a, &charge(&delta), -R::ONE, &mut extra[3].0)?;
        let electrons = 2. * na as f64;
        let (mut forces, mut sigma) = self.variational_forces_with(
            basis,
            &charge(&one_ao),
            &weighted,
            &forms,
            stress.then_some(electrons),
            extra,
        )?;
        // The spin-orbit operator along the one-body density, and the exact exchange of a
        // hybrid along the polarization of its four densities.
        let (orbit_forces, orbit_sigma) = spin_orbit_derivatives(self, &one_ao, basis, stress)?;
        let mut pieces = vec![(orbit_forces, orbit_sigma)];
        if exact.0 > 0. {
            let n = self.grid.len();
            let zeros = || vec![R::ZERO; n];
            let mut states = vec![];
            for (x, sign) in [
                (&d_t + &response, 1.),
                (response.clone(), -1.),
                (d.clone(), -1.),
                (delta.clone(), 1.),
            ] {
                // A density of rounding noise (no virtual spinor, so `delta = 0`) takes no pass.
                if largest(&x) <= raised_tolerance::<R>(1e-12, 16) {
                    continue;
                }
                let (orbitals, values) = self.decomposed_spinor(&x)?;
                states.push(SpinorState {
                    eigenvalues: vec![vec![R::ZERO; values.len()]],
                    occupations: vec![values],
                    coefficients: vec![orbitals],
                    hartree: zeros(),
                    potential: (0..4).map(|_| zeros()).collect(),
                    flux: vec![],
                    energy_density: zeros(),
                    adjoint_density: zeros(),
                    tau: vec![],
                    magnetic: true,
                    exchange_fraction: sign * exact.0,
                    exchange_omega: exact.1,
                    nonlocal_b: None,
                    nonlocal_reach: 0.,
                    total_gradient: vec![],
                    solvation: None,
                });
            }
            let passes: Vec<(&SpinorState<R>, Part)> =
                states.iter().map(|s| (s, Part::Field)).collect();
            if !passes.is_empty() {
                // One pass per density: the weights keep their signs.
                pieces.push(self.signed_weights(|| {
                    derivatives_passes(self, &passes, basis, stress, Some([[0.; 3]; 3]), false)
                })?);
            }
        }
        for (f, s) in pieces {
            for (total, f) in forces.iter_mut().zip(&f) {
                for k in 0..3 {
                    total[k] += f[k];
                }
            }
            if let (Some(total), Some(s)) = (sigma.as_mut(), s) {
                for i in 0..3 {
                    for j in 0..3 {
                        total[i][j] += s[i][j];
                    }
                }
            }
        }
        let mut pairs_nl: Vec<(Vec<R>, [[R; 3]; 3], R)> = vec![];
        for (ground, sign) in [(&ground_t, R::ONE), (&ground_a, -R::ONE)] {
            if let Some(nl) = &ground.nonlocal {
                let (gradient, virial) = nl.pair();
                pairs_nl.push((gradient, virial, sign));
            }
        }
        for (curve, sign) in [(along_total, R::ONE), (along_active, -R::ONE)] {
            if let Some(curve) = curve {
                pairs_nl.push((curve.force, curve.virial, sign));
            }
        }
        let volume = self.grid.cell.given_volume();
        for field in [&reaction, &reaction_response].into_iter().flatten() {
            for (force, f) in forces.iter_mut().zip(&field.nuclear_forces) {
                for k in 0..3 {
                    force[k] += f[k];
                }
            }
            if let Some(sigma) = &mut sigma {
                let v = &field.continuum_virial;
                for i in 0..3 {
                    for j in 0..3 {
                        sigma[i][j] += 0.5 * (v[i][j] + v[j][i]) / volume;
                    }
                }
            }
        }
        for (gradient, virial, sign) in &pairs_nl {
            for (a, force) in forces.iter_mut().enumerate() {
                for k in 0..3 {
                    force[k] -= (*sign * gradient[3 * a + k]).report();
                }
            }
            if let Some(sigma) = &mut sigma {
                for i in 0..3 {
                    for j in 0..3 {
                        sigma[i][j] +=
                            (*sign * (virial[i][j] + virial[j][i])).report() * 0.5 / volume;
                    }
                }
            }
        }
        Ok((forces, sigma, energy, residual))
    }
}
