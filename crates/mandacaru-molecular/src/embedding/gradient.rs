//! The analytic force of a variational state of an embedded molecule (`NAO`): the molecular form
//! of the crystal's embedded force.
//!
//! The model orbitals of each spin span the space orthogonal to the environment orbitals `cb`:
//! the active localized orbitals `ca` turned into the eigenvectors of the whole system's
//! Kohn-Sham Fock operator `F` among themselves, and the virtual Kohn-Sham orbitals. With `D_t` the
//! Kohn-Sham density, `D_a` that of `ca` and `D` the variational one (all per spin channel), the
//! energy is
//! `E = E_nn + E_KS[D_t] - E_KS[D_a] + tr[(D - D_a)(F[D_t] - F[D_a])] + tr[D h] + two-body(D2)`
//! (the projector vanishes in the complement). It is made stationary in the orbitals by
//! multipliers on the canonical conditions of the model orbitals, on the localization conditions
//! (Pipek-Mezey or SPADE) and on the Kohn-Sham conditions (a coupled-perturbed solve with the
//! functional's kernel). The derivative at fixed coefficients is that of the fixed-density
//! energy of the model's densities plus that of the whole system and of A.
//!
//! A restricted embedding has one channel (spin-summed matrices, occupation two), an unrestricted
//! one an alpha and a beta channel with their own localization.
use super::{
    conjugate_gradient, localization_multipliers, Embedding, EmbeddingSpec, SpinKind, SpinorRecord,
};
use crate::atom_centered::periodic::solid::factorized_density;
use crate::excitations::gradient::KsResponse;
use crate::transform::Model;
use crate::variational_gradient::{
    extended_rdms, two_body_forms, FixedDensities, VariationalDensities,
};
use crate::{invalid, real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{product, raised_tolerance, Error, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// One spin channel of an embedded model, orthonormal frame.
#[derive(Clone, Debug)]
pub struct Channel<R: MolecularReal> {
    /// The orbitals of the space of A (orthogonal to the environment), ascending in the level of
    /// the embedded operator: A's occupied ones first.
    pub space: DMatrix<R>,
    /// The column of `space` of each frozen and active orbital of the model, in the model's order.
    pub order: Vec<usize>,
    /// The localized occupied orbitals of A.
    pub active: DMatrix<R>,
    /// The localized occupied orbitals of the environment.
    pub environment: DMatrix<R>,
}

/// What a force needs of the embedding an embedded model was built from.
#[derive(Clone, Debug)]
pub struct EmbeddedResponse<R: MolecularReal> {
    pub spec: EmbeddingSpec,
    pub functional: String,
    pub kind: SpinKind,
    /// The embedding's frozen orbitals per spin (folded into the model's constant).
    pub frozen: usize,
    pub channels: Vec<Channel<R>>,
    /// The record of a spinor (spin-orbit) embedding, which has no collinear channels.
    pub spinor: Option<SpinorRecord<R>>,
}

impl<R: MolecularReal> EmbeddedResponse<R> {
    /// The record of `embedding` whose model space is `space` per channel (before any swap),
    /// the model's frozen and active orbitals being the columns `order` of it.
    pub(crate) fn new(
        embedding: &Embedding<R>,
        spec: &EmbeddingSpec,
        frozen: usize,
        space: &[DMatrix<Complex<R>>],
        order: Vec<Vec<usize>>,
    ) -> Result<Self> {
        let tolerance = R::constant(if std::mem::size_of::<R>() == 4 {
            1e-4
        } else {
            1e-7
        });
        let partition = &embedding.partition;
        let mut channels = Vec::with_capacity(partition.channels);
        for (s, (space, order)) in space.iter().zip(order).enumerate() {
            if space.iter().any(|z| z.im.mag() > tolerance) {
                return Err(invalid("the embedded force needs real orbitals"));
            }
            let columns = |wanted: bool| -> DMatrix<R> {
                let mut list = Vec::new();
                for shell in partition.shells.iter().filter(|sh| sh.spins[s]) {
                    for (i, &active) in shell.active.iter().enumerate() {
                        if active == wanted {
                            list.push(shell.orbitals.column(i).into_owned());
                        }
                    }
                }
                if list.is_empty() {
                    DMatrix::zeros(space.nrows(), 0)
                } else {
                    DMatrix::from_columns(&list)
                }
            };
            channels.push(Channel {
                space: space.map(|z| z.re),
                order,
                active: columns(true),
                environment: columns(false),
            });
        }
        Ok(Self {
            spec: spec.clone(),
            functional: embedding.functional.clone(),
            kind: embedding.kind,
            frozen,
            channels,
            spinor: None,
        })
    }

    /// This record in the scalar `S`.
    pub(crate) fn converted<S: MolecularReal>(&self) -> EmbeddedResponse<S> {
        let to = |x: &DMatrix<R>| x.map(|v| S::constant(v.widen()));
        EmbeddedResponse {
            spec: self.spec.clone(),
            functional: self.functional.clone(),
            kind: self.kind,
            frozen: self.frozen,
            spinor: self.spinor.as_ref().map(SpinorRecord::converted),
            channels: self
                .channels
                .iter()
                .map(|c| Channel {
                    space: to(&c.space),
                    order: c.order.clone(),
                    active: to(&c.active),
                    environment: to(&c.environment),
                })
                .collect(),
        }
    }
}

fn sym<R: MolecularReal>(x: &DMatrix<R>) -> DMatrix<R> {
    (x + x.transpose()) * R::constant(0.5)
}

fn largest<R: MolecularReal>(x: &DMatrix<R>) -> R {
    x.iter().fold(R::ZERO, |m, v| m.larger(v.mag()))
}

/// One channel's canonical basis `[model occupied, environment, model virtual]` and the
/// localized one `[ca, cb, virtual] = canonical * turn`.
struct Frame<R: MolecularReal> {
    /// Occupied orbitals of A, of the environment, and both.
    na: usize,
    nocc: usize,
    /// Columns in the orthonormal frame and in the atomic basis, canonical and localized.
    canonical: DMatrix<R>,
    basis_c: DMatrix<R>,
    basis_l: DMatrix<R>,
    turn: DMatrix<R>,
}

impl<R: MolecularReal> Frame<R> {
    /// The position in the canonical basis of the space column `j`.
    fn at(&self, j: usize) -> usize {
        if j < self.na {
            j
        } else {
            j + (self.nocc - self.na)
        }
    }

    fn new(lowdin: &DMatrix<R>, channel: &Channel<R>) -> Result<Self> {
        let m = lowdin.nrows();
        let (na, nb) = (channel.active.ncols(), channel.environment.ncols());
        if channel.space.ncols() + nb != m {
            return Err(Error::Unsupported(
                "the force of an embedded state needs the whole space of A (a buffer truncates \
                 the virtual orbitals and is not differentiated)"
                    .into(),
            ));
        }
        let nocc = na + nb;
        let canonical = DMatrix::from_fn(m, m, |i, j| {
            if j < na {
                channel.space[(i, j)]
            } else if j < nocc {
                channel.environment[(i, j - na)]
            } else {
                channel.space[(i, j - nb)]
            }
        });
        let mut turn = DMatrix::<R>::identity(m, m);
        let p = channel.space.columns(0, na).transpose() * &channel.active;
        let leak = largest(&(&p * p.transpose() - DMatrix::<R>::identity(na, na)));
        if leak > R::constant(1e-6) {
            return Err(Error::Unsupported(format!(
                "the embedded Kohn-Sham problem of A converged to another state than the whole \
                 system's (deviation {:e}): the embedded force is not built",
                leak.report()
            )));
        }
        turn.view_mut((0, 0), (na, na)).copy_from(&p);
        let basis_c = lowdin * &canonical;
        let basis_l = &basis_c * &turn;
        Ok(Self {
            na,
            nocc,
            canonical,
            basis_c,
            basis_l,
            turn,
        })
    }
}

/// The relaxed densities of the variational state of density matrices `one` and `two` over the
/// orbitals of the embedded `model` (spin-free for a restricted embedding, spin-blocked, alpha
/// first, for an unrestricted one) of the Kohn-Sham `reference`.
pub fn relaxed_embedded_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &crate::MeanField<R>,
    model: &Model<R>,
    one: &[R],
    two: &[R],
) -> Result<VariationalDensities<R>> {
    let ctx = &integrals.context;
    let data = model
        .embedded
        .as_deref()
        .ok_or_else(|| invalid("the model is not an embedded one"))?;
    if std::mem::size_of::<R>() == 4 {
        return Err(Error::Unsupported(
            "analytic forces of a projection-based embedded quantum state are not implemented at \
             precision='float32'"
                .into(),
        ));
    }
    if integrals.atomic.is_none()
        || integrals.corrections.is_some()
        || integrals.paw_supercell.is_some()
    {
        let msg = if integrals.atomic.is_some() && integrals.corrections.is_some() {
            "analytic forces of a projection-based embedded quantum state are not implemented for PAW-NAO yet"
        } else {
            "analytic forces of a projection-based embedded quantum state of a molecule are built \
             for the all-electron NAO basis"
        };
        return Err(Error::Unsupported(msg.into()));
    }
    if data.kind == SpinKind::RestrictedOpenShell {
        return Err(Error::Unsupported(
            "analytic forces of an embedded state with a restricted open-shell reference are not \
             built"
                .into(),
        ));
    }
    let options = &data.spec.options;
    if options.localizer != "pipek-mezey" && options.localizer != "spade" {
        return Err(Error::Unsupported(format!(
            "analytic forces of a projection-based embedded quantum state are built for \
             localization 'pipek-mezey' and 'spade', not {:?}",
            options.localizer
        )));
    }
    if reference.functional.as_deref() != Some(data.functional.as_str()) || !reference.converged {
        return Err(invalid(
            "the embedded force needs the converged Kohn-Sham reference of the embedding",
        ));
    }
    let nch = data.channels.len();
    let spinor = model.spinor;
    if nch != if spinor { 2 } else { 1 } {
        return Err(invalid("the embedded model and its channels disagree"));
    }
    // Spin-summed matrices of one restricted channel; per spin with two.
    let occupation = R::constant(if nch == 1 { 2. } else { 1. });
    let n = model.m;
    let m = integrals.m();
    let lowdin = &integrals.lowdin;
    let overlap = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    let transform = &overlap * lowdin;
    // An orthonormal-frame operator in the atomic basis, `S L F L^T S`.
    let atomic = |x: &DMatrix<Complex<R>>| -> DMatrix<R> {
        sym(&(&transform * x.map(|z| z.re) * transform.transpose()))
    };
    let frames: Vec<Frame<R>> = data
        .channels
        .iter()
        .map(|c| Frame::new(lowdin, c))
        .collect::<Result<_>>()?;

    // The densities of the state over the frozen and active orbitals of each channel.
    let frozen_model = model.frozen_indices.len();
    let spin_orbitals: Vec<Vec<usize>> = (0..nch)
        .map(|s| {
            let column = |p: usize| frames[s].at(data.channels[s].order[data.frozen + p]);
            (0..data.frozen)
                .map(|j| frames[s].at(data.channels[s].order[j]))
                .chain(model.frozen_indices.iter().map(|&p| column(p)))
                .chain(model.orbital_indices.iter().take(n).map(|&p| column(p)))
                .collect()
        })
        .collect();
    if nch == 2 && (model.orbital_indices.len() != 2 * n || frozen_model != 0) {
        return Err(Error::Unsupported(
            "the force of an unrestricted embedded state is built for its whole active space"
                .into(),
        ));
    }
    if model.orbital_indices.len() < n {
        return Err(invalid("the model's orbitals are inconsistent"));
    }
    let t = spin_orbitals[0].len();
    if spin_orbitals.iter().any(|u| u.len() != t) {
        return Err(invalid("both spins need the same number of orbitals"));
    }
    let frozen = data.frozen + frozen_model;
    let total = nch * t;
    // Integrals `<q b|c e>` over the canonical basis of spins (s1, s2): `q` any orbital, `b`,
    // `c`, `e` used ones.
    let eri = integrals.same_level_eri()?;
    let complex_columns = |c: &DMatrix<R>, at: &[usize]| -> DMatrix<Complex<R>> {
        DMatrix::from_fn(c.nrows(), at.len(), |i, j| {
            Complex::new(c[(i, at[j])], R::ZERO)
        })
    };
    let all: Vec<usize> = (0..m).collect();
    let mut blocks = Vec::with_capacity(nch * nch);
    for s1 in 0..nch {
        for s2 in 0..nch {
            let q = complex_columns(&frames[s1].canonical, &all);
            let used1 = complex_columns(&frames[s1].canonical, &spin_orbitals[s1]);
            let used2 = complex_columns(&frames[s2].canonical, &spin_orbitals[s2]);
            blocks.push(crate::transform::four(
                ctx,
                &eri,
                [&q, &used2, &used1, &used2],
            )?);
        }
    }
    // `<q b | c e>` with q, c of spin s1 and b, e of spin s2 (positions among the used ones).
    let g = |s1: usize, s2: usize, q: usize, b: usize, c: usize, e: usize| -> R {
        blocks[s1 * nch + s2].as_slice()[((q * t + b) * t + c) * t + e].re
    };
    let used_at = |s: usize, p: usize| spin_orbitals[s][p];

    let mut offset = R::ZERO;
    // The densities: `gamma[s]` (t x t) and `gamma2[s1, s2]` (t^4) over the used orbitals.
    let mut gamma: Vec<DMatrix<R>> = Vec::with_capacity(nch);
    let mut gamma2: Vec<Vec<R>> = Vec::with_capacity(nch * nch);
    if nch == 1 {
        if one.len() != n * n || two.len() != n.pow(4) {
            return Err(invalid("the densities and the embedded model disagree"));
        }
        // A double-factorized model's energy is the dense one at the densities with the
        // response of its truncation, plus `offset`.
        let active_two = match &model.factorized {
            None => std::borrow::Cow::Borrowed(two),
            Some(factorized) => {
                let (density, shift) = factorized_density(
                    ctx,
                    factorized,
                    n,
                    |p, r, q, s| {
                        g(
                            0,
                            0,
                            used_at(0, frozen + p),
                            frozen + q,
                            frozen + r,
                            frozen + s,
                        )
                    },
                    two,
                )?;
                offset = shift;
                std::borrow::Cow::Owned(density)
            }
        };
        let (a, b) = extended_rdms(frozen, one, &active_two)?;
        gamma.push(sym(&DMatrix::from_row_slice(t, t, &a)));
        gamma2.push(b);
    } else {
        if model.factorized.is_some() || model.spinor_factorized.is_some() {
            return Err(Error::Unsupported(
                "the force of an unrestricted embedded state is not built for a double-factorized \
                 model"
                    .into(),
            ));
        }
        let size = 2 * n;
        if one.len() != size * size || two.len() != size.pow(4) {
            return Err(invalid("the densities and the embedded model disagree"));
        }
        // The frozen orbitals of each spin are singly occupied and uncorrelated.
        let active = |s: usize, p: usize| p - frozen + s * n;
        let gamma_of = |s: usize, p: usize, q: usize| -> R {
            if p < frozen || q < frozen {
                if p == q {
                    R::ONE
                } else {
                    R::ZERO
                }
            } else {
                one[active(s, p) * size + active(s, q)]
            }
        };
        for s in 0..2 {
            gamma.push(sym(&DMatrix::from_fn(t, t, |p, q| gamma_of(s, p, q))));
        }
        for s1 in 0..2 {
            for s2 in 0..2 {
                let mut out = vec![R::ZERO; t.pow(4)];
                for p in 0..t {
                    for q in 0..t {
                        for r in 0..t {
                            for u in 0..t {
                                let core = [p < frozen, q < frozen, r < frozen, u < frozen];
                                let value = if core.iter().any(|c| *c) {
                                    // Wick with an uncorrelated frozen orbital: `<a+_p a+_q a_u
                                    // a_r> = gamma_pr gamma_qu - delta(s1, s2) gamma_pu gamma_qr`.
                                    let direct = gamma_of(s1, p, r) * gamma_of(s2, q, u);
                                    let swapped = if s1 == s2 {
                                        gamma_of(s1, p, u) * gamma_of(s1, q, r)
                                    } else {
                                        R::ZERO
                                    };
                                    direct - swapped
                                } else {
                                    two[((active(s1, p) * size + active(s2, q)) * size
                                        + active(s1, r))
                                        * size
                                        + active(s2, u)]
                                };
                                out[((p * t + q) * t + r) * t + u] = value;
                            }
                        }
                    }
                }
                gamma2.push(out);
            }
        }
    }
    // The two-body densities with the eightfold symmetry of the integrals.
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * t + q) * t + r) * t + s;
    let eighth = R::constant(0.125);
    let mut symmetric2: Vec<Vec<R>> = Vec::with_capacity(nch * nch);
    for s1 in 0..nch {
        for s2 in 0..nch {
            let x = &gamma2[s1 * nch + s2];
            let y = &gamma2[s2 * nch + s1];
            let mut out = vec![R::ZERO; t.pow(4)];
            for p in 0..t {
                for q in 0..t {
                    for r in 0..t {
                        for u in 0..t {
                            out[at(p, q, r, u)] = eighth
                                * (x[at(p, q, r, u)]
                                    + y[at(q, p, u, r)]
                                    + x[at(r, q, p, u)]
                                    + x[at(p, u, r, q)]
                                    + x[at(r, u, p, q)]
                                    + y[at(u, r, q, p)]
                                    + y[at(q, r, u, p)]
                                    + y[at(u, p, q, r)]);
                        }
                    }
                }
            }
            symmetric2.push(out);
        }
    }
    let gamma2 = symmetric2;

    // The whole system's Kohn-Sham state and A's, per channel.
    let densities_of = |columns: &dyn Fn(usize) -> usize| -> Vec<DMatrix<R>> {
        (0..nch)
            .map(|s| {
                let c = frames[s].basis_l.columns(0, columns(s));
                c * c.transpose()
            })
            .collect()
    };
    let spin_t = densities_of(&|s| frames[s].nocc);
    let spin_a = densities_of(&|s| frames[s].na);
    let functional = data.functional.as_str();
    let fock_of = |densities: &[DMatrix<R>]| -> Result<(Vec<DMatrix<R>>, R)> {
        let inverse = transform.transpose();
        let orth: Vec<DMatrix<Complex<R>>> = densities
            .iter()
            .map(|d| (&inverse * d * inverse.transpose()).map(|v| Complex::new(v, R::ZERO)))
            .collect();
        let (fock, energy) = integrals.kohn_sham_fock(functional, &orth)?;
        Ok((fock.iter().map(atomic).collect(), energy))
    };
    let (fock_t, energy_t) = fock_of(&spin_t)?;
    let (fock_a, energy_a) = fock_of(&spin_a)?;
    let both = |v: &[DMatrix<R>]| [v[0].clone(), v[nch - 1].clone()];
    let ground_t = KsResponse::new(integrals, functional, both(&spin_t))?;
    let ground_a = KsResponse::new(integrals, functional, both(&spin_a))?;
    // `dF/dD . x` of channel densities `x` (spin-summed for one channel): per-channel Fock changes.
    let kernel = |ground: &KsResponse<'_, R>, x: &[DMatrix<R>]| -> Result<Vec<DMatrix<R>>> {
        let half = R::constant(0.5);
        let mut out = if nch == 1 {
            let c = sym(&x[0]) * half;
            ground.fock([&c, &c])?.to_vec()
        } else {
            let (a, b) = (sym(&x[0]), sym(&x[1]));
            ground.fock([&a, &b])?.to_vec()
        };
        out.truncate(nch);
        Ok(out.iter().map(sym).collect())
    };
    let core = atomic(&integrals.same_level_core(functional)?);

    // The variational densities in the atomic basis and `h_eff = h + F_t - F_a`.
    let used_orbitals: Vec<DMatrix<R>> = (0..nch)
        .map(|s| {
            DMatrix::from_columns(
                &spin_orbitals[s]
                    .iter()
                    .map(|&p| frames[s].basis_c.column(p).into_owned())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let d: Vec<DMatrix<R>> = (0..nch)
        .map(|s| &used_orbitals[s] * &gamma[s] * used_orbitals[s].transpose())
        .collect();
    let h: Vec<DMatrix<R>> = (0..nch)
        .map(|s| {
            let ao = &core + &fock_t[s] - &fock_a[s];
            frames[s].basis_c.transpose() * ao * &frames[s].basis_c
        })
        .collect();

    // The energy of the model at these densities.
    let environment: usize = (0..nch)
        .map(|s| (frames[s].nocc - frames[s].na) * if nch == 1 { 2 } else { 1 })
        .sum();
    let active_electrons: usize = (0..nch)
        .map(|s| frames[s].na * if nch == 1 { 2 } else { 1 })
        .sum();
    let nuclear = integrals.nuclear_for(active_electrons + environment);
    let mut energy = nuclear + (energy_t - energy_a) + offset;
    for s in 0..nch {
        // `-tr[d_a (F_t - F_a)]` of the constant.
        let d_a = &spin_a[s] * occupation;
        energy -= d_a.component_mul(&(&fock_t[s] - &fock_a[s])).sum();
    }
    let half = R::constant(0.5);
    for s in 0..nch {
        for a in 0..t {
            for b in 0..t {
                energy += h[s][(used_at(s, a), used_at(s, b))] * gamma[s][(a, b)];
            }
        }
    }
    for s1 in 0..nch {
        for s2 in 0..nch {
            let x = &gamma2[s1 * nch + s2];
            for a in 0..t {
                for b in 0..t {
                    for c in 0..t {
                        for e in 0..t {
                            energy += half * x[at(a, b, c, e)] * g(s1, s2, used_at(s1, a), b, c, e);
                        }
                    }
                }
            }
        }
    }

    // `W_qp = c_q . dE/dc_p` over each channel's canonical basis.
    let two_ = R::constant(2.);
    let mut w: Vec<DMatrix<R>> = Vec::with_capacity(nch);
    for s in 0..nch {
        let mut out = DMatrix::<R>::zeros(m, m);
        let h_one = DMatrix::from_fn(m, t, |q, b| h[s][(q, used_at(s, b))]) * &gamma[s];
        for a in 0..t {
            ctx.check_cancelled()?;
            let p = used_at(s, a);
            for q in 0..m {
                let mut sum = h_one[(q, a)];
                for s2 in 0..nch {
                    let x = &gamma2[s * nch + s2];
                    for b in 0..t {
                        for c in 0..t {
                            for e in 0..t {
                                sum += x[at(a, b, c, e)] * g(s, s2, q, b, c, e);
                            }
                        }
                    }
                }
                out[(q, p)] = two_ * sum;
            }
        }
        w.push(out);
    }

    // Multipliers of the canonical conditions of the model orbitals, `<p|F|q> = 0`.
    let fock: Vec<DMatrix<R>> = (0..nch)
        .map(|s| frames[s].basis_c.transpose() * &fock_t[s] * &frames[s].basis_c)
        .collect();
    let degenerate = R::constant(1e-7);
    let mixing = R::constant(1e-9);
    let mut zc_ao = Vec::with_capacity(nch);
    for s in 0..nch {
        let (na, nocc) = (frames[s].na, frames[s].nocc);
        let mut zc = DMatrix::<R>::zeros(m, m);
        for (start, end) in [(0, na), (nocc, m)] {
            for p in start..end {
                for q in p + 1..end {
                    let slope = w[s][(p, q)] - w[s][(q, p)];
                    let gap = fock[s][(p, p)] - fock[s][(q, q)];
                    if gap.mag() < degenerate {
                        if slope.mag() > mixing {
                            return Err(Error::Unsupported(
                                "the variational force of an embedded state that mixes exactly \
                                 degenerate orbitals is not built"
                                    .into(),
                            ));
                        }
                        continue;
                    }
                    zc[(p, q)] = -slope / gap;
                }
            }
        }
        let zc_sym = (&zc + zc.transpose()) * half;
        w[s] += &fock[s] * (&zc_sym * two_);
        zc_ao.push(sym(&(&frames[s].basis_c
            * &zc_sym
            * frames[s].basis_c.transpose())));
    }

    let delta: Vec<DMatrix<R>> = (0..nch).map(|s| &d[s] - &spin_a[s] * occupation).collect();
    let delta_t: Vec<DMatrix<R>> = (0..nch).map(|s| &delta[s] + &zc_ao[s]).collect();
    let k_t = kernel(&ground_t, &delta_t)?;
    let k_a = kernel(&ground_a, &delta)?;
    let factor = two_ * occupation;
    for s in 0..nch {
        let (na, nocc) = (frames[s].na, frames[s].nocc);
        let m_t = &fock_t[s] + &k_t[s];
        let m_a = -&fock_t[s] - &k_a[s];
        for (operator, columns) in [(&m_t, nocc), (&m_a, na)] {
            let image =
                frames[s].basis_c.transpose() * operator * frames[s].basis_c.columns(0, columns);
            let turned = frames[s].turn.view((0, 0), (columns, columns)).into_owned();
            // `tr[M D]` with `D = g L L^T`, `L` the localized columns.
            let image = image * &turned * turned.transpose() * factor;
            for p in 0..columns {
                for q in 0..m {
                    w[s][(q, p)] += image[(q, p)];
                }
            }
        }
        w[s] = frames[s].turn.transpose() * &w[s] * &frames[s].turn;
    }
    let fock_l: Vec<DMatrix<R>> = (0..nch)
        .map(|s| frames[s].basis_l.transpose() * &fock_t[s] * &frames[s].basis_l)
        .collect();

    // The localization conditions among the occupied orbitals of each channel.
    let spade = options.localizer == "spade";
    let population_lowdin = spade || matches!(options.population, super::Population::Lowdin);
    let localization_frame = super::LocalizationFrame::from_integrals(integrals);
    let rows = options.region.rows(&localization_frame)?;
    let regions: Vec<Vec<bool>> = if spade {
        vec![rows]
    } else {
        (0..localization_frame.n_atoms)
            .map(|atom| {
                localization_frame
                    .atoms
                    .iter()
                    .map(|&a| a == atom)
                    .collect()
            })
            .collect()
    };
    let mut overlap_weight = DMatrix::<R>::zeros(m, m);
    for s in 0..nch {
        if frames[s].nocc == 0 {
            continue;
        }
        overlap_weight += localization_multipliers(
            &overlap,
            &regions,
            (population_lowdin, spade),
            (frames[s].na, frames[s].nocc),
            &frames[s].basis_l,
            &mut w[s],
        )?;
    }

    // The coupled-perturbed solve `A z = -(W_ar - W_ra)` over virtual-occupied pairs of every
    // channel, stacked in one column.
    let size = |s: usize| (m - frames[s].nocc) * frames[s].nocc;
    let starts: Vec<usize> = (0..nch)
        .scan(0, |a, s| {
            let v = *a;
            *a += size(s);
            Some(v)
        })
        .collect();
    let length: usize = (0..nch).map(size).sum();
    let block = |z: &DMatrix<R>, s: usize| -> DMatrix<R> {
        let (nocc, nv) = (frames[s].nocc, m - frames[s].nocc);
        DMatrix::from_fn(nv, nocc, |a, r| z[(starts[s] + a * nocc + r, 0)])
    };
    let occupied_l: Vec<DMatrix<R>> = (0..nch)
        .map(|s| frames[s].basis_l.columns(0, frames[s].nocc).into_owned())
        .collect();
    let virtuals: Vec<DMatrix<R>> = (0..nch)
        .map(|s| {
            let nocc = frames[s].nocc;
            frames[s].basis_l.columns(nocc, m - nocc).into_owned()
        })
        .collect();
    let density_of = |z: &DMatrix<R>| -> Vec<DMatrix<R>> {
        (0..nch)
            .map(|s| sym(&(&virtuals[s] * block(z, s) * occupied_l[s].transpose())))
            .collect()
    };
    let gap = |s: usize, a: usize, r: usize| {
        fock_l[s][(frames[s].nocc + a, frames[s].nocc + a)] - fock_l[s][(r, r)]
    };
    let apply = |z: &DMatrix<R>| -> Result<DMatrix<R>> {
        let k = kernel(&ground_t, &density_of(z))?;
        let mut out = DMatrix::<R>::zeros(length, 1);
        for s in 0..nch {
            let nocc = frames[s].nocc;
            let nv = m - nocc;
            let zs = block(z, s);
            let f_oo = fock_l[s].view((0, 0), (nocc, nocc)).into_owned();
            let mut o = virtuals[s].transpose() * &k[s] * &occupied_l[s] * factor - &zs * &f_oo;
            for a in 0..nv {
                for r in 0..nocc {
                    o[(a, r)] += fock_l[s][(nocc + a, nocc + a)] * zs[(a, r)];
                    out[(starts[s] + a * nocc + r, 0)] = o[(a, r)];
                }
            }
        }
        Ok(out)
    };
    let mut rhs = DMatrix::<R>::zeros(length, 1);
    for s in 0..nch {
        let nocc = frames[s].nocc;
        for a in 0..m - nocc {
            for r in 0..nocc {
                rhs[(starts[s] + a * nocc + r, 0)] = -(w[s][(nocc + a, r)] - w[s][(r, nocc + a)]);
            }
        }
    }
    let precondition = |x: &DMatrix<R>| -> DMatrix<R> {
        let mut out = x.clone();
        for s in 0..nch {
            let nocc = frames[s].nocc;
            for a in 0..m - nocc {
                for r in 0..nocc {
                    out[(starts[s] + a * nocc + r, 0)] /= gap(s, a, r).larger(R::constant(0.05));
                }
            }
        }
        out
    };
    let z = if length > 0 {
        conjugate_gradient(
            ctx,
            &rhs,
            apply,
            precondition,
            raised_tolerance::<R>(1e-11, 16),
            false,
        )?
    } else {
        DMatrix::<R>::zeros(0, 1)
    };
    let cphf_residual = if length > 0 {
        largest(&(apply(&z)? - &rhs))
    } else {
        R::ZERO
    };
    let z_ao = density_of(&z);
    // The explicit orbital derivative of `tr[Z F]` and its density dependence.
    let kernel_z = kernel(&ground_t, &z_ao)?;
    let mut residual = R::ZERO;
    let mut weighted = DMatrix::<R>::zeros(m, m);
    for s in 0..nch {
        let nocc = frames[s].nocc;
        let nv = m - nocc;
        let zs = block(&z, s);
        let columns = fock_l[s].columns(0, nocc) * zs.transpose();
        for a in 0..nv {
            for q in 0..m {
                w[s][(q, nocc + a)] += columns[(q, a)];
            }
        }
        let columns = fock_l[s].columns(nocc, nv) * &zs;
        let image = frames[s].basis_l.transpose() * &kernel_z[s] * &occupied_l[s] * factor;
        for r in 0..nocc {
            for q in 0..m {
                w[s][(q, r)] += columns[(q, r)] + image[(q, r)];
            }
        }
        residual = residual.larger(largest(&(&w[s] - w[s].transpose())));
        weighted += sym(&(&frames[s].basis_l * sym(&w[s]) * frames[s].basis_l.transpose())) * half;
    }
    if residual > R::constant(1e-4) {
        return Err(invalid(format!(
            "the embedded force Lagrangian is not stationary (residual {:e})",
            residual.report()
        )));
    }
    weighted -= overlap_weight;

    // The whole system's and A's Kohn-Sham energies, differentiated at fixed coefficients.
    let x: Vec<DMatrix<R>> = (0..nch).map(|s| &zc_ao[s] + &z_ao[s]).collect();
    let response: Vec<DMatrix<R>> = (0..nch).map(|s| &delta[s] + &x[s]).collect();
    let halves = |v: &[DMatrix<R>]| -> [DMatrix<R>; 2] {
        if nch == 1 {
            let c = sym(&v[0]) * half;
            [c.clone(), c]
        } else {
            [sym(&v[0]), sym(&v[1])]
        }
    };
    let occupied: [DMatrix<R>; 2] = [occupied_l[0].clone(), occupied_l[nch - 1].clone()];
    let occupied_a: [DMatrix<R>; 2] = [0, 1].map(|s| {
        let s = s.min(nch - 1);
        frames[s].basis_l.columns(0, frames[s].na).into_owned()
    });
    let (response_spin, delta_spin) = (halves(&response), halves(&delta));
    let whole = ground_t.explicit(
        [&occupied[0], &occupied[1]],
        [&response_spin[0], &response_spin[1]],
    )?;
    let part = ground_a.explicit(
        [&occupied_a[0], &occupied_a[1]],
        [&delta_spin[0], &delta_spin[1]],
    )?;
    let atoms = integrals.geometry.numbers().len();
    let kohn_sham: Vec<R> = (0..3 * atoms)
        .map(|k| (whole.0[k] + whole.1[k] + whole.2[k]) - (part.0[k] + part.1[k] + part.2[k]))
        .collect();
    if let (Some(zt), Some(za)) = (
        ground_t.hubbard_overlap([&response_spin[0], &response_spin[1]])?,
        ground_a.hubbard_overlap([&delta_spin[0], &delta_spin[1]])?,
    ) {
        weighted -= &zt[0] + &zt[1] - &za[0] - &za[1];
    }

    // The model's own one- and two-body energy at fixed coefficients, `h` of the response
    // density included.
    let mut one_ao = DMatrix::<R>::zeros(m, m);
    for s in 0..nch {
        one_ao += &d[s] + &x[s];
    }
    let frame = DMatrix::from_fn(m, nch * t, |i, j| used_orbitals[j / t][(i, j % t)]);
    // The two-body density over both spins' orbitals, spin conserving.
    let mut joint = vec![R::ZERO; total.pow(4)];
    let _joint = ctx.reserve(product(&[
        total,
        total,
        total,
        total,
        std::mem::size_of::<R>(),
    ])?)?;
    for s1 in 0..nch {
        for s2 in 0..nch {
            let values = &gamma2[s1 * nch + s2];
            for p in 0..t {
                for q in 0..t {
                    for r in 0..t {
                        for u in 0..t {
                            joint[(((s1 * t + p) * total + s2 * t + q) * total + s1 * t + r)
                                * total
                                + s2 * t
                                + u] = values[at(p, q, r, u)];
                        }
                    }
                }
            }
        }
    }
    let densities = FixedDensities {
        one: sym(&one_ao),
        weighted,
        frame,
        two: two_body_forms(&joint, total)?,
        cluster_frame: None,
    };
    let stationarity = (0..nch).fold(R::ZERO, |worst, s| {
        let nocc = frames[s].nocc;
        (0..m - nocc)
            .flat_map(|a| (0..nocc).map(move |r| (a, r)))
            .fold(worst, |w, (a, r)| w.larger(fock_l[s][(nocc + a, r)].mag()))
    });
    if stationarity > R::constant(1e-6) {
        return Err(invalid(format!(
            "the Kohn-Sham reference is not stationary (occupied-virtual Fock {:e})",
            stationarity.report()
        )));
    }
    Ok(VariationalDensities {
        densities,
        energy,
        stationarity,
        cphf_residual,
        factorized: None,
        spin_orbit: None,
        orbital_response: None,
        boys_gradient: None,
        kohn_sham_gradient: Some(kohn_sham),
    })
}
