//! The exact one-center Hartree of the PAW spheres.
//!
//! A dataset stores its sphere Hartree term linearized at the reference atom: the coupling
//! matrix `D_ion` holds `Delta W . D0` and the SCF never adds the energy the density matrix
//! `D` gains beyond first order. The exact one-center Hartree energy of PAW is
//! `E_H[n1] - E_H[n1~ + n^]` of the sphere, quadratic in `D` through
//! `Delta W[a, b, c, d]` ([`onsite_remainder_in`](mandacaru_paw::onecenter_dataset::onsite_remainder_in), the
//! all-electron pair-pair Coulomb energy less the compensated smooth one). Its expansion about the
//! reference density `D0` is
//!
//! `E = E(D0) + Tr[V(D0) (D - D0)] + (1/2) dD . Delta W . dD`,
//!
//! and the first two terms are what the dataset and the crystal's constant already hold. This
//! module is the third: the energy `(1/2) dD . Delta W . dD` and the operator `Delta W . dD`
//! (zero at `D = D0`), entering the Hamiltonian through the same `C O C^dagger` seam as the PAW
//! moment operator and the DFT+U operator.
//!
//! Convention. The crystal's projected matrix is `P = sum_k w_k C^dagger M_k C`, the density of
//! a sphere is `n = sum_ab X_ab phi_a^* phi_b` with `X_ab = P[b, a]` (the moments of the
//! crystal are `q_{LM} = sum_ij P[i, j] B^{LM}[j, i]`), and `Delta W[a, b, c, d]` couples the
//! pair densities `phi_a^* phi_b` and `phi_c^* phi_d`:
//!
//! `E = (1/2) sum dX_ab Delta W[a, b, c, d] dX_cd`, `O[a, b] = sum_cd Delta W[a, b, c, d] dX_cd`.
//!
//! The reference `X0` is diagonal in `(l, m)`: the record's `occupation_i / (2l + 1)` for the
//! dual projectors, `B^T diag B` (`B` the Vanderbilt matrix) for the raw ones.
//!
//! The Hartree part depends on the total density only. The exchange-correlation part
//! ([`mandacaru_paw::onecenter_xc`]) is the exact semilocal sphere energy less what the dataset
//! already holds to first order, `E_xc(D) - E_xc(D0) - Tr[V_stored (D - D0)]`, and needs the spin
//! channels: a collinear spin-polarized crystal keeps one projected matrix per atom and spin.
//! A functional the evaluator does not cover (a meta-GGA) keeps the dataset's linearized xc
//! ([`SphereHartree::exact_xc`] is `false`); a magnetic spinor carries the four Pauli channels.
use super::{
    description::Description,
    hubbard::{OpticalKernel, OpticalShell},
    invalid,
    point_group::PointGroup,
    setup::symmetry::rotation_tables,
    Crystal,
};
use crate::{real::PeriodicReal, sphere_xc::XcRemainder};
use mandacaru_communications::Ranks;
use mandacaru_math::{storage::MatrixSource, storage::Precision, Context, Real, Result};
use mandacaru_models::noncollinear::component;
use mandacaru_paw::{
    atom_terms::view,
    onecenter::Basis,
    onecenter::Projector,
    onecenter_dataset::{contract_row, exact_terms_refusal, onsite_remainder_in},
    onecenter_xc::{lattice_sphere_rule, real_from_complex, AngularRule},
    pair_tables::layout,
    record::PawDataset,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::{Complex, Complex64};
use std::{collections::HashMap, path::Path, sync::Arc};

/// The largest projector angular momentum of a dataset, whose rotation and harmonic tables the
/// sphere terms tabulate (those of `l = 0..=max_l`; the tables exist for any `l`).
fn largest_l(locals: &[(usize, i32, usize)]) -> usize {
    locals.iter().map(|&(l, _, _)| l).max().unwrap_or(0)
}
/// The blocks per atom of a full-vector spinor state: the Pauli channels `[n, m_x, m_y, m_z]`.
pub(crate) const PAULI_CHANNELS: usize = 4;
/// The rotation of an operation is orthogonal to this (Cartesian entries).
const ORTHOGONALITY: f64 = 1e-6;

/// The density residual (electrons) below which an SCF switches the exact sphere terms on. The
/// one-center operators are stiff (entries of tens of Hartree in the raw projector layout, for a
/// state a fraction of an electron from the reference atom); from the first iterations of a hard
/// start (a field, an antiferromagnet) they drive the density to a state of their own, and the
/// run needs a settled density to start from. Measured: a bilayer in a field of 0.5 V/A leaves
/// the first iterations at residuals of 4 to 14, and at 0.1 (the residual dips there in the
/// middle of the run) the exact terms drove a field of 1 V/A to a different state.
pub(crate) const SPHERE_START_RESIDUAL: f64 = 1e-2;

/// One species: the tensor and the reference in its own order of projectors, `(l, m, radial)`.
struct Species<R: Real> {
    locals: Vec<(usize, i32, usize)>,
    /// `Delta W[a, b, c, d]`, `n^4` entries, rounded once to the scalar of the run when the
    /// dataset's table is turned into it.
    tensor: Vec<Complex<R>>,
    /// `X0[a, b]`, row-major `n x n`.
    reference: Vec<R>,
    /// The exact semilocal sphere, when the run asks for it and the evaluator covers it.
    xc: Option<XcSphere<R>>,
}

/// The exact xc sphere of one species in the crystal's layout: the shared remainder
/// ([`XcRemainder`], the evaluator's real-harmonic dual layout) and the unitary that carries a
/// crystal block to it.
struct XcSphere<R> {
    remainder: XcRemainder<R>,
    /// `T[x, a]`: the evaluator's real-harmonic dual layout from the crystal's complex-harmonic
    /// projector order (`D_real = T rho^T T^dagger`, `rho` the crystal's projected matrix): the
    /// real-from-complex unitary, times the inverse Vanderbilt matrix of a raw projector basis.
    unitary: DMatrix<Complex<R>>,
}

impl<R: PeriodicReal> XcSphere<R> {
    fn build(
        ctx: &Context,
        record: &PawDataset,
        basis: Basis,
        locals: &[(usize, i32, usize)],
        functional: &str,
        rule: Option<&AngularRule>,
    ) -> Result<Self> {
        // The evaluator works on the dual partial waves; a raw projector basis is carried to them
        // by the inverse Vanderbilt matrix below.
        let species = R::species(ctx, record, false)?;
        let real = layout(&view(&species));
        let n = locals.len();
        if species
            .channels
            .iter()
            .enumerate()
            .any(|(c, a)| species.channels.iter().skip(c + 1).any(|b| a.l == b.l))
        {
            return Err(invalid(
                "the exact sphere xc needs one channel per angular momentum",
            ));
        }
        if real.len() != n {
            return Err(invalid(
                "the projector layout of the dataset is not the crystal's projector list",
            ));
        }
        // `U[x, a]` between the complex-harmonic projector `a` and the real-harmonic `x`.
        let max_l = largest_l(locals);
        let tables: Vec<DMatrix<Complex64>> =
            (0..=max_l).map(real_from_complex).collect::<Result<_>>()?;
        // `V^{-1}` of a raw projector basis (`X_raw = V^T X_dual V`), per angular momentum (an
        // angular momentum without a channel has no projector either).
        let inverses: Vec<Option<DMatrix<R>>> = (0..=max_l)
            .map(|l| {
                if basis == Basis::Raw {
                    Ok(crate::projector_carry::vanderbilt_pair::<R>(record, l)?.map(|(_, g)| g))
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<_>>()?;
        let round = |z: Complex64| Complex::new(R::constant(z.re), R::constant(z.im));
        let mut unitary = DMatrix::<Complex<R>>::zeros(n, n);
        for (x, q) in real.iter().enumerate() {
            for (a, &(l, m, radial)) in locals.iter().enumerate() {
                if l != q.l {
                    continue;
                }
                let mix = tables[l][((q.m + l as i32) as usize, (m + l as i32) as usize)];
                unitary[(x, a)] = match &inverses[l] {
                    None if radial == q.radial => round(mix),
                    None => Complex::new(R::ZERO, R::ZERO),
                    Some(v) => {
                        let mix = round(mix);
                        let g = v[(radial, q.radial)];
                        Complex::new(mix.re * g, mix.im * g)
                    }
                };
            }
        }
        Ok(Self {
            remainder: XcRemainder::new(ctx, &species, functional, rule)?,
            unitary,
        })
    }

    fn real_density(&self, rho: &DMatrix<Complex<R>>) -> DMatrix<R> {
        let d = &self.unitary * rho.transpose() * self.unitary.adjoint();
        d.map(|z| z.re)
    }

    /// `(E_xc(D) - E_xc(D0) - Tr[v (D - D0)], O_s)` per spin channel for the blocks `rho` (one
    /// per channel, the crystal's `P` of the atom): the operator of channel `s` in the crystal's
    /// layout, `O = (T^dagger (V_s - v) T)^T`.
    fn evaluate(
        &self,
        ctx: &Context,
        rho: &[DMatrix<Complex<R>>],
    ) -> Result<(R, Vec<DMatrix<Complex<R>>>)> {
        let d: Vec<DMatrix<R>> = rho.iter().map(|r| self.real_density(r)).collect();
        let (energy, potentials) = if let Ok(pauli) = <&[DMatrix<R>; 4]>::try_from(d.as_slice()) {
            // The four Pauli channels `[n, m_x, m_y, m_z]` of a full-vector spinor.
            let (energy, potentials) = self.remainder.evaluate_pauli(ctx, pauli)?;
            (energy, Vec::from(potentials))
        } else {
            self.remainder.evaluate(ctx, &d)?
        };
        let operators = potentials
            .iter()
            .map(|v| {
                let v = v.map(|x| Complex::new(x, R::ZERO));
                (self.unitary.adjoint() * v * &self.unitary).transpose()
            })
            .collect();
        Ok((energy, operators))
    }
}

/// One atom: its species and, for each projector of the species, the crystal's column.
#[derive(Clone)]
struct Atom {
    species: usize,
    columns: Vec<usize>,
}

/// The sphere Hartree of every atom of a crystal.
pub struct SphereHartree<R: Real = f64> {
    species: Vec<Species<R>>,
    atoms: Vec<Atom>,
    /// Blocks per atom: the spin channels of a collinear spin-polarized crystal, else 1.
    channels: usize,
    /// Why the crystal keeps the dataset's linearized terms (a dataset the exact terms cannot be
    /// trusted with, [`mandacaru_paw::generate::assemble::PROJECTOR_CONDITION_MAXIMUM`]); the spheres are then empty.
    gated: Option<String>,
    /// The companion in the dual projector layout of a float32 crystal in a raw projector basis
    /// ([`crate::projector_carry`]); `None` otherwise.
    dual: Option<DualRoute<R>>,
}

/// The same spheres in the dual projector layout, and the maps between the two layouts.
///
/// A raw-basis float32 SCF forms the projected matrix from the dual projections of the crystal
/// (`C G`, rounded once from float64): the raw ones carry entries `cond(V)` times larger that
/// cancel in `V^-1 P V^-T`, which a float32 product of the raw projections cannot keep (levels
/// 2.7e-5 Ha off the float64 ones on LiH, 1.2e-6 Ha through the dual layout). The state the SCF
/// mixes, the tensor, the reference and the exchange-correlation evaluator of this route are the
/// dual ones; what a result stores and every other reader of the spheres keep the raw layout.
struct DualRoute<R: Real> {
    sphere: Box<SphereHartree<R>>,
    /// Per species, `V` and `G = V^-1` in the species' projector order, `P_raw = V^T P_dual V`
    /// and `P_dual = G^T P_raw G`.
    carry: Vec<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)>,
}

/// The energies and operators of one density: `operators` holds the crystal's `p x p` matrix of
/// each spin channel (one for a restricted or spinor crystal), block diagonal in the atoms.
pub struct Evaluation<R: Real> {
    /// `(1/2) dX . Delta W . dX` (the Hartree slot).
    pub hartree: R,
    /// The exact xc less its first-order part (the xc slot), zero without the exact xc.
    pub xc: R,
    pub operators: Vec<DMatrix<Complex<R>>>,
    /// The xc part of `operators` alone (what [`SphereHartree::energies_toward`] steps with).
    pub xc_operators: Vec<DMatrix<Complex<R>>>,
}

impl<R: Real> Evaluation<R> {
    /// The energy both parts make.
    pub fn energy(&self) -> R {
        self.hartree + self.xc
    }
}

/// What a converged run keeps of the sphere Hartree: the matrices, the energy and the operator they
/// make (what the bands, forces and response of the result rebuild the Hamiltonian with).
#[derive(Clone)]
pub struct Report<R: Real> {
    /// The projected matrix of each atom ([`SphereHartree::blocks`]).
    pub state: Vec<Vec<Complex<R>>>,
    /// The `p x p` operator of each spin channel, in the raw projector layout of the crystal.
    pub operators: Vec<DMatrix<Complex<R>>>,
    /// The same operator in the dual projector layout (`O_raw = G O_dual G^T`,
    /// [`crate::projector_carry`]) when the run formed it there: applied through the dual
    /// projections it is the term the raw operator stands for, without the cancellation of the
    /// raw layout. Only a float32 crystal in a raw projector basis has it.
    pub dual_operators: Option<Vec<DMatrix<Complex<R>>>>,
    /// `(1/2) dX . Delta W . dX`, Hartree (already inside the result's energy).
    pub hartree: R,
    /// The xc part (already inside the result's energy).
    pub xc: R,
    /// The projectors of the crystal: a scalar crystal's operators are `p x p`, a spinor's `2p x 2p`.
    pub p: usize,
}

/// `sphere` as the projector-space operator of the run (`p` projectors): itself, or `diag(sphere,
/// sphere)` for a spinor's `2p x 2p` when it is the `p x p` one; a Pauli state's spinor operator
/// is `2p x 2p` already.
pub(crate) fn lifted<R: Real>(
    spinor: bool,
    p: usize,
    sphere: &DMatrix<Complex<R>>,
) -> DMatrix<Complex<R>> {
    if !spinor || sphere.nrows() != p {
        return sphere.clone();
    }
    let mut out = DMatrix::zeros(2 * p, 2 * p);
    add_to(&mut out, sphere);
    out
}

impl<R: Real> Report<R> {
    /// The same report in the scalar `S`: each value rounded once.
    pub fn converted<S: Real>(&self) -> Report<S> {
        let one =
            |z: &Complex<R>| Complex::new(S::constant(z.re.report()), S::constant(z.im.report()));
        Report {
            state: self
                .state
                .iter()
                .map(|block| block.iter().map(one).collect())
                .collect(),
            operators: self.operators.iter().map(|o| o.map(|z| one(&z))).collect(),
            // The dual layout is the float32 crystal's own: a float64 one has no dual projections.
            dual_operators: self
                .dual_operators
                .as_ref()
                .filter(|_| {
                    R::PRECISION == Precision::Float32 && S::PRECISION == Precision::Float32
                })
                .map(|ops| ops.iter().map(|o| o.map(|z| one(&z))).collect()),
            hartree: S::constant(self.hartree.report()),
            xc: S::constant(self.xc.report()),
            p: self.p,
        }
    }
}

/// `sphere` added to the projector-space operator `operator` of a crystal: to it as it is when
/// they have the same size (a `p x p` one of a scalar crystal, a Pauli state's `2p x 2p` of a
/// spinor), or to both spin blocks of a spinor's `2p x 2p` one for a `p x p` sphere.
pub(crate) fn add_to<R: Real>(operator: &mut DMatrix<Complex<R>>, sphere: &DMatrix<Complex<R>>) {
    let p = sphere.nrows();
    if operator.nrows() == p {
        *operator += sphere;
    } else {
        for block in 0..2 {
            let mut part = operator.view_mut((block * p, block * p), (p, p));
            part += sphere;
        }
    }
}

/// The projector-space operators of a converged run: per spin channel (one for a spinor) the DFT+U
/// operator and the sphere Hartree operator, summed; empty without either.
pub(crate) fn combined_operators<R: Real>(
    spinor: bool,
    hubbard: Option<&crate::hubbard::Report<R>>,
    sphere: Option<&Report<R>>,
) -> Vec<DMatrix<Complex<R>>> {
    match (hubbard, sphere) {
        (None, None) => Vec::new(),
        (Some(h), None) => h.operators.clone(),
        (hubbard, Some(sphere)) => {
            let size = if spinor { 2 * sphere.p } else { sphere.p };
            (0..sphere.operators.len())
                .map(|s| {
                    let mut sum = match hubbard {
                        Some(h) => h.operators[s].clone(),
                        None => DMatrix::zeros(size, size),
                    };
                    add_to(&mut sum, &sphere.operators[s]);
                    sum
                })
                .collect()
        }
    }
}

impl<R: PeriodicReal> crate::solver::PeriodicResult<R> {
    /// The projector-space operator the converged Hamiltonian adds to the dataset's own coupling
    /// for spin channel `channel` (a spinor's single `2p x 2p` one for any channel): DFT+U plus
    /// the sphere Hartree. `None` when the run had neither.
    pub fn projector_operator(&self, channel: usize) -> Option<&DMatrix<Complex<R>>> {
        let operators = &self.projector_operators;
        operators.get(if operators.len() == 1 { 0 } else { channel })
    }

    /// [`Self::projector_operator`] as the pair `(raw, dual)` of
    /// [`Potentials`](crate::terms::Potentials): the combined raw-layout operator, or, for a
    /// float32 raw-basis result that formed its sphere terms in the dual layout, the DFT+U
    /// operator alone and the dual-layout sphere operator.
    pub fn projector_operator_parts(
        &self,
        channel: usize,
    ) -> (Option<&DMatrix<Complex<R>>>, Option<&DMatrix<Complex<R>>>) {
        fn pick<T>(operators: &[T], channel: usize) -> Option<&T> {
            operators.get(if operators.len() == 1 { 0 } else { channel })
        }
        match self
            .sphere
            .as_ref()
            .and_then(|sphere| sphere.dual_operators.as_deref())
        {
            Some(dual) => (
                self.hubbard
                    .as_ref()
                    .and_then(|h| pick(&h.operators, channel)),
                pick(dual, channel),
            ),
            None => (self.projector_operator(channel), None),
        }
    }

    /// The operators `H(k)` of this result is rebuilt with for spin channel `spin`, as the pair
    /// `(raw, dual)` of [`Potentials`](crate::terms::Potentials): `operator` (a per-k DFT+U
    /// operator, `None` without +U) with the sphere operator added in the raw projector layout
    /// ([`Self::with_sphere`]), or, for a float32 raw-basis result that formed its sphere terms in
    /// the dual layout, `operator` alone and the dual-layout sphere operator, which
    /// [`crate::terms`] applies through the dual projections of each point.
    pub fn operator_parts(
        &self,
        operator: Option<DMatrix<Complex<R>>>,
        spin: usize,
        spinor: bool,
    ) -> (Option<DMatrix<Complex<R>>>, Option<&DMatrix<Complex<R>>>) {
        let dual = self
            .sphere
            .as_ref()
            .and_then(|sphere| sphere.dual_operators.as_ref())
            .map(|ops| &ops[spin.min(ops.len() - 1)]);
        match dual {
            Some(dual) => (operator, Some(dual)),
            None => (self.with_sphere(operator, spin, spinor), None),
        }
    }

    /// `operator` (a per-k DFT+U operator, `None` without +U) with the sphere Hartree operator of
    /// this state added.
    pub fn with_sphere(
        &self,
        operator: Option<DMatrix<Complex<R>>>,
        spin: usize,
        spinor: bool,
    ) -> Option<DMatrix<Complex<R>>> {
        let Some(sphere) = self.sphere.as_ref() else {
            return operator;
        };
        let own = &sphere.operators[spin.min(sphere.operators.len() - 1)];
        let mut sum = operator.unwrap_or_else(|| {
            let size = if spinor { 2 * sphere.p } else { sphere.p };
            DMatrix::zeros(size, size)
        });
        add_to(&mut sum, own);
        Some(sum)
    }
}

impl<R: PeriodicReal> SphereHartree<R> {
    /// The report of the converged `state`, in the layout the SCF mixes it in ([`Self::working`]):
    /// the result keeps the raw layout whatever the route formed it in.
    pub fn report(
        &self,
        ctx: &Context,
        p: usize,
        state: Vec<Vec<Complex<R>>>,
        energies: (R, R),
    ) -> Result<Report<R>> {
        let Some(route) = &self.dual else {
            let operators = self.evaluate(ctx, p, &state)?.operators;
            return Ok(Report {
                state,
                operators,
                dual_operators: None,
                hartree: energies.0,
                xc: energies.1,
                p,
            });
        };
        let dual = route.sphere.evaluate(ctx, p, &state)?.operators;
        Ok(Report {
            state: self.convert_blocks(&state, true),
            operators: self.operators_to_raw(p, &dual),
            dual_operators: Some(dual),
            hartree: energies.0,
            xc: energies.1,
            p,
        })
    }

    /// The spheres the SCF is run on: the dual-layout companion of a float32 crystal in a raw
    /// projector basis, else these. Blocks, state, evaluation and completion of the SCF are the
    /// working spheres'; [`Self::to_working`] and [`Self::report`] carry the raw layout of a
    /// result to and from it.
    pub fn working(&self) -> &SphereHartree<R> {
        self.dual.as_ref().map_or(self, |route| &*route.sphere)
    }

    /// Whether the working spheres are the dual-layout companion (the projected matrix is then
    /// formed from the dual projections of the crystal).
    pub fn is_dual(&self) -> bool {
        self.dual.is_some()
    }

    /// The raw-layout blocks `raw` (a result's state) in the working layout.
    pub fn to_working(&self, raw: &[Vec<Complex<R>>]) -> Vec<Vec<Complex<R>>> {
        if self.dual.is_some() {
            self.convert_blocks(raw, false)
        } else {
            raw.to_vec()
        }
    }

    /// The working-layout blocks `working` in the raw layout.
    pub fn to_raw(&self, working: &[Vec<Complex<R>>]) -> Vec<Vec<Complex<R>>> {
        if self.dual.is_some() {
            self.convert_blocks(working, true)
        } else {
            working.to_vec()
        }
    }

    /// `P_raw = V^T P_dual V` of every block (`to_raw`), or `P_dual = G^T P_raw G` (not).
    fn convert_blocks(&self, blocks: &[Vec<Complex<R>>], to_raw: bool) -> Vec<Vec<Complex<R>>> {
        let Some(route) = &self.dual else {
            return blocks.to_vec();
        };
        let channels = self.channels;
        self.atoms
            .iter()
            .enumerate()
            .flat_map(|(index, atom)| {
                let (v, g) = &route.carry[atom.species];
                let map = if to_raw { v } else { g };
                let n = atom.columns.len();
                blocks[index * channels..(index + 1) * channels]
                    .iter()
                    .map(move |block| {
                        let p = DMatrix::from_row_slice(n, n, block);
                        let out = map.transpose() * p * map;
                        (0..n * n).map(|k| out[(k / n, k % n)]).collect()
                    })
            })
            .collect()
    }

    /// `O_raw = G O_dual G^T` of the operators `dual` (`p x p`, block diagonal in the atoms): the
    /// dual-layout operator in the raw projector layout of the crystal.
    pub(crate) fn operators_to_raw(
        &self,
        p: usize,
        dual: &[DMatrix<Complex<R>>],
    ) -> Vec<DMatrix<Complex<R>>> {
        let Some(route) = &self.dual else {
            return dual.to_vec();
        };
        dual.iter()
            .map(|operator| {
                let mut raw = DMatrix::<Complex<R>>::zeros(operator.nrows(), operator.ncols());
                // A spinor's `2p x 2p` operator carries the carry in each of its spin blocks.
                for (row, column) in (0..operator.nrows() / p)
                    .flat_map(|r| (0..operator.ncols() / p).map(move |c| (r * p, c * p)))
                {
                    for atom in &self.atoms {
                        let g = &route.carry[atom.species].1;
                        let n = atom.columns.len();
                        let block = DMatrix::from_fn(n, n, |a, b| {
                            operator[(row + atom.columns[a], column + atom.columns[b])]
                        });
                        let moved = g * block * g.transpose();
                        for (a, &i) in atom.columns.iter().enumerate() {
                            for (b, &j) in atom.columns.iter().enumerate() {
                                raw[(row + i, column + j)] = moved[(a, b)];
                            }
                        }
                    }
                }
                raw
            })
            .collect()
    }

    /// The sphere terms of the crystal described by `description` (its projector list, dataset
    /// files and projector basis), each file read once and refused when its content digest is
    /// not the recorded one. `cell` is the crystal's lattice (the columns), whose point group
    /// the exact xc sphere's angular rule is invariant under
    /// ([`mandacaru_paw::onecenter_xc::lattice_sphere_rule`]).
    pub fn build(
        ctx: &Context,
        description: &Description,
        xc: Option<&str>,
        channels: usize,
        cell: &Matrix3<f64>,
    ) -> Result<Self> {
        Self::build_with(ctx, description, xc, channels, false, cell)
    }

    /// [`Self::build`], with the dual-layout companion of a raw projector basis when `carried`
    /// ([`DualRoute`]): the crystal holds the dual projections the SCF forms its blocks from.
    pub fn build_with(
        ctx: &Context,
        description: &Description,
        xc: Option<&str>,
        channels: usize,
        carried: bool,
        cell: &Matrix3<f64>,
    ) -> Result<Self> {
        let rule = match xc {
            Some(_) => lattice_sphere_rule(ctx, cell)?,
            None => None,
        };
        let rule = rule.as_ref();
        let basis = Basis::parse(&description.projector_basis)?;
        let carried = carried && basis == Basis::Raw;
        let mut species: Vec<Species<R>> = Vec::new();
        let mut companions: Vec<Species<R>> = Vec::new();
        let mut carry: Vec<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> = Vec::new();
        let mut known: HashMap<(String, String), usize> = HashMap::new();
        let mut atoms = Vec::new();
        for (atom, (file, digest)) in description.datasets.iter().enumerate() {
            let mut own: Vec<(usize, usize, i32, usize)> = description
                .projectors
                .iter()
                .enumerate()
                .filter(|(_, p)| p.0 == atom)
                .map(|(column, p)| (column, p.1, p.2, p.3))
                .collect();
            if own.is_empty() {
                return Err(invalid(format!("atom {atom} has no projectors")));
            }
            let key = (file.clone(), digest.clone());
            let which = match known.get(&key) {
                Some(&which) => which,
                None => {
                    // The file the setup read; its digest is the identity checkpoints and
                    // snapshots compare, and is checked there.
                    let record = PawDataset::read(ctx, Path::new(file))?;
                    if basis == Basis::Raw {
                        let name = Path::new(file)
                            .file_stem()
                            .map_or_else(|| file.clone(), |n| n.to_string_lossy().into_owned());
                        if let Some(why) =
                            exact_terms_refusal(&record, &format!("{name} (atom {atom})"))
                        {
                            return Ok(Self {
                                species: Vec::new(),
                                atoms: Vec::new(),
                                channels,
                                gated: Some(why),
                                dual: None,
                            });
                        }
                    }
                    let locals: Vec<(usize, i32, usize)> =
                        own.iter().map(|&(_, l, m, i)| (l, m, i)).collect();
                    if carried {
                        companions.push(Species::build(
                            ctx,
                            &record,
                            Basis::Dual,
                            locals.clone(),
                            xc,
                            rule,
                        )?);
                        carry.push(species_carry(&record, &locals)?);
                    }
                    species.push(Species::build(ctx, &record, basis, locals, xc, rule)?);
                    known.insert(key, species.len() - 1);
                    species.len() - 1
                }
            };
            let order: HashMap<(usize, i32, usize), usize> = species[which]
                .locals
                .iter()
                .enumerate()
                .map(|(k, &local)| (local, k))
                .collect();
            if own.len() != order.len() {
                return Err(invalid(format!(
                    "atom {atom} has {} projectors, its dataset's species has {}",
                    own.len(),
                    order.len()
                )));
            }
            let mut columns = vec![usize::MAX; own.len()];
            for (column, l, m, i) in own.drain(..) {
                let k = *order.get(&(l, m, i)).ok_or_else(|| {
                    invalid(format!(
                        "atom {atom} has a projector (l = {l}, m = {m}, index {i}) its species lacks"
                    ))
                })?;
                columns[k] = column;
            }
            atoms.push(Atom {
                species: which,
                columns,
            });
        }
        let dual = carried.then(|| DualRoute {
            sphere: Box::new(Self {
                species: companions,
                atoms: atoms.clone(),
                channels,
                gated: None,
                dual: None,
            }),
            carry,
        });
        Ok(Self {
            species,
            atoms,
            channels,
            gated: None,
            dual,
        })
    }

    /// Whether the exact sphere xc is part of the term (else the dataset's linearized xc stays).
    pub fn exact_xc(&self) -> bool {
        self.species.iter().all(|s| s.xc.is_some())
    }

    /// The spin channels of the state (blocks per atom).
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The number of atoms.
    pub fn atoms(&self) -> usize {
        self.atoms.len()
    }

    /// The projector columns of one atom.
    pub fn columns(&self, atom: usize) -> &[usize] {
        &self.atoms[atom].columns
    }

    /// The blocks per spin channel of the crystal's `p x p` matrices `projected` (one per spin
    /// channel): `[atom * channels + s]`, each row-major in the species' projector order. This is
    /// the state the SCF mixes.
    pub fn blocks(&self, projected: &[DMatrix<Complex<R>>]) -> Vec<Vec<Complex<R>>> {
        let mut out = Vec::with_capacity(self.atoms.len() * self.channels);
        for atom in &self.atoms {
            let n = atom.columns.len();
            for matrix in projected {
                let mut block = Vec::with_capacity(n * n);
                for &i in &atom.columns {
                    for &j in &atom.columns {
                        block.push(matrix[(i, j)]);
                    }
                }
                out.push(block);
            }
        }
        out
    }

    /// The reference state: the blocks of `D0` (shared among the spin channels), where the
    /// sphere's remainder is zero.
    pub fn reference_blocks(&self) -> Vec<Vec<Complex<R>>> {
        // The reference is unpolarized: a Pauli state holds it all in its charge channel.
        let share = R::constant(if self.pauli() {
            1.
        } else {
            1. / self.channels as f64
        });
        let mut out = Vec::with_capacity(self.atoms.len() * self.channels);
        for atom in &self.atoms {
            // `X0[a, b] = P0[b, a]` and `X0` is real symmetric.
            let block: Vec<Complex<R>> = self.species[atom.species]
                .reference
                .iter()
                .map(|x| Complex::new(*x * share, R::ZERO))
                .collect();
            for channel in 0..self.channels {
                if self.pauli() && channel > 0 {
                    out.push(vec![Complex::new(R::ZERO, R::ZERO); block.len()]);
                } else {
                    out.push(block.clone());
                }
            }
        }
        out
    }

    /// Whether the state is the four Pauli channels `[n, m_x, m_y, m_z]` of a full-vector spinor
    /// (no time reversal): the exchange-correlation of the sphere is then the noncollinear one.
    pub fn pauli(&self) -> bool {
        self.channels == PAULI_CHANNELS
    }

    /// `dX[a * n + b] = Q[b, a] - X0[a, b]` of the blocks of one atom: `Q` is the sum of the
    /// collinear channels, or the charge channel of a Pauli state.
    fn charge_change(
        &self,
        species: &Species<R>,
        blocks: &[Vec<Complex<R>>],
        n: usize,
    ) -> Vec<Complex<R>> {
        let charged = if self.pauli() { &blocks[..1] } else { blocks };
        (0..n * n)
            .map(|ab| {
                let (a, b) = (ab / n, ab % n);
                let charge = charged
                    .iter()
                    .fold(Complex::new(R::ZERO, R::ZERO), |sum, block| {
                        sum + block[b * n + a]
                    });
                charge - Complex::new(species.reference[ab], R::ZERO)
            })
            .collect()
    }

    /// The Hartree and xc energies and the per-channel operators of the blocks `state`
    /// ([`Self::blocks`]).
    pub fn evaluate(
        &self,
        ctx: &Context,
        p: usize,
        state: &[Vec<Complex<R>>],
    ) -> Result<Evaluation<R>> {
        let channels = self.channels;
        if state.len() != self.atoms.len() * channels {
            return Err(invalid(
                "a sphere state needs one block per atom and spin channel",
            ));
        }
        let mut operators = vec![DMatrix::<Complex<R>>::zeros(p, p); channels];
        let mut xc_operators = vec![DMatrix::<Complex<R>>::zeros(p, p); channels];
        let mut hartree = R::ZERO;
        let mut xc = R::ZERO;
        let half = R::constant(0.5);
        for (index, atom) in self.atoms.iter().enumerate() {
            let species = &self.species[atom.species];
            let n = atom.columns.len();
            let blocks = &state[index * channels..(index + 1) * channels];
            if blocks.iter().any(|b| b.len() != n * n) {
                return Err(invalid("a sphere block has the wrong size"));
            }
            // dX[a * n + b] = Q[b, a] - X0[a, b], `Q` the charge (the collinear channels' sum, or
            // the Pauli charge channel).
            let delta = self.charge_change(species, blocks, n);
            let mut y = vec![Complex::new(R::ZERO, R::ZERO); n * n];
            for (ab, y) in y.iter_mut().enumerate() {
                *y = contract_row(&species.tensor[ab * n * n..(ab + 1) * n * n], &delta);
            }
            for ab in 0..n * n {
                hartree += half * (delta[ab] * y[ab]).re;
            }
            // The Hartree term depends on the charge alone: the Pauli state has it in channel 0.
            let hartree_channels = if self.pauli() { 1 } else { channels };
            for operator in operators.iter_mut().take(hartree_channels) {
                for (a, &i) in atom.columns.iter().enumerate() {
                    for (b, &j) in atom.columns.iter().enumerate() {
                        operator[(i, j)] += y[a * n + b];
                    }
                }
            }
            if let Some(exact) = &species.xc {
                let rho: Vec<DMatrix<Complex<R>>> = blocks
                    .iter()
                    .map(|block| DMatrix::from_fn(n, n, |a, b| block[a * n + b]))
                    .collect();
                let (energy, ops) = exact.evaluate(ctx, &rho)?;
                xc += energy;
                for ((operator, own), local) in
                    operators.iter_mut().zip(xc_operators.iter_mut()).zip(&ops)
                {
                    for (a, &i) in atom.columns.iter().enumerate() {
                        for (b, &j) in atom.columns.iter().enumerate() {
                            operator[(i, j)] += local[(a, b)];
                            own[(i, j)] += local[(a, b)];
                        }
                    }
                }
            }
        }
        // The operator is Hermitian in exact arithmetic; the rounding of the sums at float32 leaves an
        // antisymmetric part of 1e-5 (measured, against entries of 1 to 4) that the eigensolver's
        // Hermitian pair does not admit, so the Hermitian part is what is returned.
        let half = R::constant(0.5);
        for operator in operators.iter_mut().chain(xc_operators.iter_mut()) {
            *operator = (&*operator + operator.adjoint()).map(|z| z * half);
        }
        // A Pauli state's operator is the one `2p x 2p` spinor operator `sum_c sigma_c x O_c`; its
        // `xc_operators` stay the four channel matrices the energy steps with.
        if self.pauli() {
            let mut spinor = DMatrix::<Complex<R>>::zeros(2 * p, 2 * p);
            mandacaru_models::noncollinear::assemble_into(&mut spinor, &operators, p);
            operators = vec![spinor];
        }
        Ok(Evaluation {
            hartree,
            xc,
            operators,
            xc_operators,
        })
    }

    /// The energies `(Hartree, xc)` of the blocks `toward`, from the evaluation `at` of the blocks
    /// `state`: the Hartree is exact (it is quadratic); the xc is its value at `state` plus the
    /// first-order step `Tr[O_xc (toward - state)]` with the operator just made. The error is
    /// second order in the step, which for an SCF's output state is its residual: the exact
    /// evaluation at the output is not repeated per iteration, the converged state's is
    /// [`Self::report`]'s.
    pub fn energies_toward(
        &self,
        at: &Evaluation<R>,
        state: &[Vec<Complex<R>>],
        toward: &[Vec<Complex<R>>],
    ) -> Result<(R, R)> {
        let channels = self.channels;
        if state.len() != toward.len() || state.len() != self.atoms.len() * channels {
            return Err(invalid(
                "a sphere state needs one block per atom and spin channel",
            ));
        }
        let half = R::constant(0.5);
        let (mut hartree, mut xc) = (R::ZERO, at.xc);
        for (index, atom) in self.atoms.iter().enumerate() {
            let species = &self.species[atom.species];
            let n = atom.columns.len();
            let own = &toward[index * channels..(index + 1) * channels];
            let before = &state[index * channels..(index + 1) * channels];
            if own.iter().chain(before).any(|b| b.len() != n * n) {
                return Err(invalid("a sphere block has the wrong size"));
            }
            let delta = self.charge_change(species, own, n);
            for ab in 0..n * n {
                let sum = contract_row(&species.tensor[ab * n * n..(ab + 1) * n * n], &delta);
                hartree += half * (delta[ab] * sum).re;
            }
            if species.xc.is_some() {
                for (s, operator) in at.xc_operators.iter().enumerate() {
                    for (a, &i) in atom.columns.iter().enumerate() {
                        for (b, &j) in atom.columns.iter().enumerate() {
                            let step = own[s][a * n + b] - before[s][a * n + b];
                            xc += (operator[(j, i)] * step).re;
                        }
                    }
                }
            }
        }
        Ok((hartree, xc))
    }

    /// Completes the blocks over the operations the crystal's mesh was reduced by and, where the
    /// k-points are not closed under `k -> -k`, over time reversal, as the moments are completed
    /// (`Crystal::qsym`): `P^a <- (1/|G|) sum_g T_g P^{g(a)} T_g^dagger` for the complex
    /// Condon-Shortley harmonics the projectors use (`T^l`, `setup::symmetry::rotation_tables`),
    /// and `P_{lm, l'm'} <- (P_{lm, l'm'} + (-1)^{m+m'} conj(P_{l-m, l'-m'})) / 2`. An
    /// anti-unitary operation of a magnetic spinor crystal (`Theta g`) acts on the time-reversed
    /// image block. The rules are those of the DFT+U occupations
    /// ([`hubbard_symmetry`](crate::hubbard_symmetry)).
    pub fn complete(&self, c: &Crystal<R>, state: &mut [Vec<Complex<R>>]) -> Result<()> {
        self.complete_with(c, state, false)
    }

    /// [`Self::complete`] for the propagation in a uniform vector potential: the field breaks
    /// time reversal, which would average away the imaginary part the evolution drives, so a
    /// reduced mesh is completed by the unitary operations of its group only (as
    /// [`Averager::in_field`](crate::hubbard_symmetry::Averager::in_field)), and a whole mesh not
    /// at all.
    pub fn complete_in_field(&self, c: &Crystal<R>, state: &mut [Vec<Complex<R>>]) -> Result<()> {
        self.complete_with(c, state, true)
    }

    fn complete_with(
        &self,
        c: &Crystal<R>,
        state: &mut [Vec<Complex<R>>],
        in_field: bool,
    ) -> Result<()> {
        let reduced = !c.permutations.is_empty();
        let closed = || crate::hubbard_symmetry::closed_under_time_reversal(c);
        let time_reversal = if in_field {
            false
        } else if c.spinor {
            c.time_reversal && (reduced || !closed())
        } else {
            reduced || !closed()
        };
        let anti_unitary: Option<&[bool]> = if c.spinor && !c.time_reversal && reduced && !in_field
        {
            Some(
                c.description
                    .as_ref()
                    .and_then(|d| d.operations.as_ref())
                    .and_then(|o| o.anti_unitary.as_deref())
                    .ok_or_else(|| {
                        invalid(
                            "the sphere Hartree on a magnetic spinor reduced mesh needs the \
                             anti_unitary operation flags of the setup block",
                        )
                    })?,
            )
        } else {
            None
        };
        if !reduced && !time_reversal {
            return Ok(());
        }
        let zero = Complex::new(R::ZERO, R::ZERO);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        // The time-reversed image of each atom's block (`K` with `conj(p_lm) = (-1)^m p_l-m`).
        let reverse = |atom: &Atom, block: &[Complex<R>]| -> Result<Vec<Complex<R>>> {
            let species = &self.species[atom.species];
            let n = atom.columns.len();
            let partner: Vec<usize> = species
                .locals
                .iter()
                .map(|&(l, m, i)| {
                    species
                        .locals
                        .iter()
                        .position(|&other| other == (l, -m, i))
                        .ok_or_else(|| invalid("a projector has no (l, -m) partner"))
                })
                .collect::<Result<_>>()?;
            let mut out = vec![zero; n * n];
            for a in 0..n {
                for b in 0..n {
                    let sign = if (species.locals[a].1 + species.locals[b].1) % 2 == 0 {
                        R::ONE
                    } else {
                        -R::ONE
                    };
                    let image = block[partner[a] * n + partner[b]].conj();
                    out[a * n + b] = Complex::new(sign * image.re, sign * image.im);
                }
            }
            Ok(out)
        };
        let channels = self.channels;
        if state.len() != self.atoms.len() * channels {
            return Err(invalid(
                "a sphere state needs one block per atom and spin channel",
            ));
        }
        let flips: Option<&[bool]> = if channels == 2 {
            crate::solver::spin_flips(c)?
        } else {
            None
        };
        // The magnetization channels of a Pauli state turn as an axial vector, with the sign of
        // time reversal for an anti-unitary operation (what the grid's Pauli fields do,
        // [`crate::solver::sym_pauli_fields`]): the transpose of `sigma det(R) R` takes the image
        // atom's channels back to the frame of the atom.
        let axial: Vec<nalgebra::Matrix3<f64>> = if self.pauli() {
            crate::solver::magnetic_axial_rotations(c)?
                .iter()
                .map(|m| m.transpose())
                .collect()
        } else {
            Vec::new()
        };
        let mut plain: Vec<Vec<Complex<R>>> = Vec::with_capacity(state.len());
        let mut turned: Vec<Vec<Complex<R>>> = Vec::with_capacity(state.len());
        for (atom, block) in self
            .atoms
            .iter()
            .flat_map(|atom| std::iter::repeat_n(atom, channels))
            .zip(state.iter())
        {
            if time_reversal || anti_unitary.is_some() {
                let pure = reverse(atom, block)?;
                if time_reversal {
                    plain.push(
                        block
                            .iter()
                            .zip(&pure)
                            .map(|(a, b)| (*a + *b) * half)
                            .collect(),
                    );
                } else {
                    plain.push(block.clone());
                }
                turned.push(pure);
            } else {
                plain.push(block.clone());
                turned.push(Vec::new());
            }
        }
        if !reduced {
            state.clone_from_slice(&plain);
            return Ok(());
        }
        let group: &PointGroup = c
            .description
            .as_ref()
            .and_then(|d| d.point_group.as_ref())
            .ok_or_else(|| {
                invalid(
                    "the sphere Hartree on a symmetry-reduced mesh needs the symmetry operations \
                     of the setup block, which this crystal does not carry",
                )
            })?;
        let share = Complex::new(R::constant(1. / group.rotations().len() as f64), R::ZERO);
        let mut sums: Vec<DMatrix<Complex<R>>> = self
            .atoms
            .iter()
            .flat_map(|a| std::iter::repeat_n(a, channels))
            .map(|a| DMatrix::zeros(a.columns.len(), a.columns.len()))
            .collect();
        let max_l = self
            .species
            .iter()
            .map(|s| largest_l(&s.locals))
            .max()
            .unwrap_or(0);
        for (op, (rotation, map)) in group.rotations().iter().zip(group.atom_maps()).enumerate() {
            let tables = rotation_tables(rotation, max_l, ORTHOGONALITY)?;
            let anti = anti_unitary.is_some_and(|flags| flags[op]);
            let flip = usize::from(flips.is_some_and(|f| f[op]));
            for (index, atom) in self.atoms.iter().enumerate() {
                let image = *map
                    .get(index)
                    .ok_or_else(|| invalid("an atom map is shorter than the atom list"))?;
                let other = self
                    .atoms
                    .get(image)
                    .ok_or_else(|| invalid("an atom map sends an atom outside the atom list"))?;
                if other.species != atom.species {
                    return Err(invalid(
                        "a symmetry operation maps an atom to an atom of another species",
                    ));
                }
                let species = &self.species[atom.species];
                let n = atom.columns.len();
                // `T` of the whole block: `T^l` on the (l, m) of each radial index.
                let mut t = DMatrix::<Complex<R>>::zeros(n, n);
                for (a, &(l, m, i)) in species.locals.iter().enumerate() {
                    for (b, &(l2, m2, i2)) in species.locals.iter().enumerate() {
                        if l == l2 && i == i2 {
                            let v = tables[l][((m + l as i32) as usize, (m2 + l as i32) as usize)];
                            t[(a, b)] = Complex::new(R::constant(v.re), R::constant(v.im));
                        }
                    }
                }
                if self.pauli() {
                    let images: Vec<DMatrix<Complex<R>>> = (0..channels)
                        .map(|c| {
                            let at = image * channels + c;
                            let source = if anti { &turned[at] } else { &plain[at] };
                            &t * DMatrix::from_row_slice(n, n, source) * t.adjoint()
                        })
                        .collect();
                    sums[index * channels] += &images[0];
                    // The rotation is geometry (float64), rounded once to the scalar of the run.
                    let matrix = axial[op];
                    for a in 0..3 {
                        for b in 0..3 {
                            let weight = Complex::new(R::constant(matrix[(a, b)]), R::ZERO);
                            sums[index * channels + 1 + a] += &images[1 + b] * weight;
                        }
                    }
                    continue;
                }
                for s in 0..channels {
                    // A spin flip maps channel `s` onto the other channel of the image atom.
                    let at = image * channels + (s ^ flip);
                    let source = if anti { &turned[at] } else { &plain[at] };
                    let image_block = DMatrix::from_row_slice(n, n, source);
                    sums[index * channels + s] += &t * image_block * t.adjoint();
                }
            }
        }
        for (block, sum) in state.iter_mut().zip(sums) {
            let n = sum.nrows();
            for a in 0..n {
                for b in 0..n {
                    block[a * n + b] = sum[(a, b)] * share;
                }
            }
        }
        Ok(())
    }
}

impl<R: PeriodicReal> Species<R> {
    fn build(
        ctx: &Context,
        record: &PawDataset,
        basis: Basis,
        locals: Vec<(usize, i32, usize)>,
        xc: Option<&str>,
        rule: Option<&AngularRule>,
    ) -> Result<Self> {
        let projectors: Vec<Projector> = locals
            .iter()
            .map(|&(l, m, index)| Projector {
                l,
                m,
                index,
                real: false,
            })
            .collect();
        let tensor =
            onsite_remainder_in::<R>(ctx, record, basis, &projectors)?.exchange_symmetrized();
        let n = locals.len();
        let mut reference = vec![0.; n * n];
        for (a, &(l, m, i)) in locals.iter().enumerate() {
            for (b, &(l2, m2, j)) in locals.iter().enumerate() {
                if l != l2 || m != m2 {
                    continue;
                }
                let channel = record
                    .channels
                    .get(&(l as u32))
                    .ok_or_else(|| invalid(format!("the dataset has no channel l = {l}")))?;
                let occupations = channel.occupations.data();
                let refs = occupations.len();
                let scale = (2 * l + 1) as f64;
                reference[a * n + b] = match basis {
                    Basis::Dual => {
                        if i == j {
                            occupations[i] / scale
                        } else {
                            0.
                        }
                    }
                    Basis::Raw => {
                        let v = channel.vanderbilt.data();
                        (0..refs)
                            .map(|k| v[k * refs + i] * occupations[k] / scale * v[k * refs + j])
                            .sum()
                    }
                };
            }
        }
        let xc = match xc {
            Some(name) => Some(XcSphere::build(ctx, record, basis, &locals, name, rule)?),
            None => None,
        };
        Ok(Self {
            locals,
            xc,
            tensor: tensor.data,
            reference: reference.into_iter().map(R::constant).collect(),
        })
    }
}

/// `V` and `V^-1` of a species in its projector order (`(l, m, radial)` of `locals`): the
/// Vanderbilt matrix of each angular momentum on the pairs of equal `(l, m)`.
fn species_carry<R: Real>(
    record: &PawDataset,
    locals: &[(usize, i32, usize)],
) -> Result<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    let n = locals.len();
    let mut forward = DMatrix::<Complex<R>>::zeros(n, n);
    let mut inverse = DMatrix::<Complex<R>>::zeros(n, n);
    // The file's `V` rounded once to `R` and inverted in `R`.
    let mut by_l: HashMap<usize, (DMatrix<R>, DMatrix<R>)> = HashMap::new();
    for &(l, _, _) in locals {
        if by_l.contains_key(&l) {
            continue;
        }
        let pair = crate::projector_carry::vanderbilt_pair::<R>(record, l)?
            .ok_or_else(|| invalid(format!("the dataset has no channel l = {l}")))?;
        by_l.insert(l, pair);
    }
    for (a, &(l, m, i)) in locals.iter().enumerate() {
        for (b, &(l2, m2, j)) in locals.iter().enumerate() {
            if l == l2 && m == m2 {
                let (v, g) = &by_l[&l];
                forward[(a, b)] = Complex::new(v[(i, j)], R::ZERO);
                inverse[(a, b)] = Complex::new(g[(i, j)], R::ZERO);
            }
        }
    }
    Ok((forward, inverse))
}

impl<R: PeriodicReal> XcSphere<R> {
    /// The second derivative of the sphere's exchange-correlation remainder in the crystal's pair
    /// space at the blocks `rho` (one per spin channel): the spin blocks `(uu, ud, du, dd)` of
    /// `d2E / dX_ab dX_cd`, `X = P^T`, each `n^2 x n^2` with the pair `(a, b)` at `a n + b`. It is
    /// the evaluator's real-layout kernel ([`mandacaru_paw::onecenter_xc::SphereXc::hessian`]) carried through the real-harmonic
    /// unitary, `K = M^T H M` with `M[(x y), (a b)] = U[x, a] conj(U[y, b])`: `D = U X U^dagger` is
    /// linear in `X`, and the energy depends on the symmetric part of its real part only through
    /// the product of two real partial waves, so the complex extension is exact. Formed in the
    /// scalar `R` throughout.
    fn pair_kernel(
        &self,
        ctx: &Context,
        rho: &[DMatrix<Complex<R>>],
    ) -> Result<[DMatrix<Complex<R>>; 4]> {
        let d: Vec<DMatrix<R>> = rho.iter().map(|r| self.real_density(r)).collect();
        let hessian = self.remainder.hessian(ctx, &d)?;
        let n = self.unitary.nrows();
        let m = DMatrix::<Complex<R>>::from_fn(n * n, n * n, |xy, ab| {
            self.unitary[(xy / n, ab / n)] * self.unitary[(xy % n, ab % n)].conj()
        });
        let carry = |h: &DMatrix<R>| -> DMatrix<Complex<R>> {
            let h = h.map(|x| Complex::new(x, R::ZERO));
            m.transpose() * (h * &m)
        };
        let ud = carry(&hessian.ud);
        Ok([
            carry(&hessian.uu),
            ud.clone(),
            ud.transpose(),
            carry(&hessian.dd),
        ])
    }
}

impl<R: PeriodicReal> XcSphere<R> {
    /// [`Self::pair_kernel`] of a Pauli state at the blocks `rho` (`[n, m_x, m_y, m_z]`): the second
    /// derivative of the sphere's energy in the charge matrix at fixed magnetization,
    /// `d2E / dD_n dD_n`, `n^2 x n^2`. The evaluator's analytic change of the charge operator along
    /// each symmetric unit change of `D_n` ([`XcRemainder::pauli_first`], the Hessian tapes of
    /// the state kept) is its column; the pair `(x, y)` and `(y, x)` share it.
    fn pair_kernel_pauli(
        &self,
        ctx: &Context,
        rho: &[DMatrix<Complex<R>>],
    ) -> Result<DMatrix<Complex<R>>> {
        let d: [DMatrix<R>; 4] = std::array::from_fn(|c| self.real_density(&rho[c]));
        let n = self.unitary.nrows();
        let zero = || DMatrix::<R>::zeros(n, n);
        let mut tapes = None;
        let mut hessian = DMatrix::<R>::zeros(n * n, n * n);
        for x in 0..n {
            for y in x..n {
                let mut unit = zero();
                unit[(x, y)] = R::ONE;
                unit[(y, x)] = R::ONE;
                let delta = [unit, zero(), zero(), zero()];
                let change = self.remainder.pauli_first(ctx, &d, &delta, &mut tapes)?;
                // `delta` is `E_xy + E_yx` (once for `x = y`): the column of either order is half
                // the response of a pair off the diagonal.
                let share = R::constant(if x == y { 1. } else { 0.5 });
                for a in 0..n {
                    for b in 0..n {
                        let value = change[0][(a, b)] * share;
                        hessian[(a * n + b, x * n + y)] = value;
                        hessian[(a * n + b, y * n + x)] = value;
                    }
                }
            }
        }
        let m = DMatrix::<Complex<R>>::from_fn(n * n, n * n, |xy, ab| {
            self.unitary[(xy / n, ab / n)] * self.unitary[(xy % n, ab % n)].conj()
        });
        let h = hessian.map(|x| Complex::new(x, R::ZERO));
        Ok(m.transpose() * (h * &m))
    }
}

impl<R: PeriodicReal> SphereHartree<R> {
    /// The response kernel of the spheres' one-center Hartree and exchange-correlation remainders
    /// at the converged blocks `state` ([`Self::blocks`]), for the optical pair space
    /// ([`OpticalKernel`]): `dO / dn` of the operator `O_ab = dE / dX_ba`, with the conventions of
    /// the +U kernel (the column `(a, b)` is `dn_ba = 1` of the occupation matrix, the row `(c, d)`
    /// the operator element `O_dc`). The Hartree term depends on the charge alone, so every spin
    /// channel responds to the sum of the channels' perturbations; the exchange-correlation
    /// remainder is the analytic second derivative of the sphere's energy
    /// ([`mandacaru_paw::onecenter_xc::SphereXc::hessian`]) in each spin channel. A restricted crystal's pair density is one
    /// spin's: its singlet kernel is `2 W + (E_uu + E_ud)` and its triplet kernel `E_uu - E_ud`
    /// (the Hartree term has none); a spinor's shell is the spin-traced `p x p` occupation
    /// (`OpticalShell::of_columns`) and the functional is evaluated on the charge, so its kernel
    /// is `W + (E_uu + E_ud) / 2`, the second derivative in the spin-summed matrix.
    pub fn optical_kernel(
        &self,
        ctx: &Context,
        state: &[Vec<Complex<R>>],
        spinor: bool,
        spins: usize,
    ) -> Result<Option<OpticalKernel>> {
        let channels = self.channels;
        if state.len() != self.atoms.len() * channels {
            return Err(invalid(
                "a sphere state needs one block per atom and spin channel",
            ));
        }
        let spin_slots = if spinor { 1 } else { spins };
        let size: usize = self
            .atoms
            .iter()
            .map(|atom| spin_slots * atom.columns.len().pow(2))
            .sum();
        if size == 0 {
            return Ok(None);
        }
        let restricted = !spinor && spins == 1;
        let mut singlet = DMatrix::<Complex<R>>::zeros(size, size);
        let mut triplet = restricted.then(|| DMatrix::<Complex<R>>::zeros(size, size));
        let mut shells = Vec::with_capacity(self.atoms.len());
        let mut offset = 0;
        for (index, atom) in self.atoms.iter().enumerate() {
            let species = &self.species[atom.species];
            let n = atom.columns.len();
            let block = n * n;
            let scale = R::constant(if restricted { 2. } else { 1. });
            // The exchange-correlation blocks `[(c, d), (a, b)] = K[(d, c), (a, b)]`.
            let xc = match &species.xc {
                Some(exact) => {
                    let rho: Vec<DMatrix<Complex<R>>> = state
                        [index * channels..(index + 1) * channels]
                        .iter()
                        .map(|b| DMatrix::from_fn(n, n, |a, c| b[a * n + c]))
                        .collect();
                    let [uu, ud, du, dd] = if self.pauli() {
                        // A Pauli state's pair density is the charge's: the kernel is the
                        // charge-charge second derivative (`(uu + ud) / 2` below).
                        let nn = exact.pair_kernel_pauli(ctx, &rho)?;
                        [nn.clone(), nn.clone(), nn.clone(), nn]
                    } else {
                        exact.pair_kernel(ctx, &rho)?
                    };
                    let swap = |m: DMatrix<Complex<R>>| {
                        DMatrix::from_fn(block, block, |row, col| m[((row % n) * n + row / n, col)])
                    };
                    Some([swap(uu), swap(ud), swap(du), swap(dd)])
                }
                None => None,
            };
            for (c, d, a, b) in (0..n).flat_map(|c| {
                (0..n)
                    .flat_map(move |d| (0..n).flat_map(move |a| (0..n).map(move |b| (c, d, a, b))))
            }) {
                let w = species.tensor[(d * n + c) * n * n + a * n + b];
                let (row, col) = (c * n + d, a * n + b);
                for s_out in 0..spin_slots {
                    for s_in in 0..spin_slots {
                        let at = (offset + s_out * block + row, offset + s_in * block + col);
                        let mut value = w * scale;
                        if let Some([uu, ud, du, dd]) = &xc {
                            if restricted {
                                value += uu[(row, col)] + ud[(row, col)];
                            } else if spinor {
                                value += (uu[(row, col)] + ud[(row, col)]) * R::constant(0.5);
                            } else {
                                value += match (s_out, s_in) {
                                    (0, 0) => uu[(row, col)],
                                    (1, 1) => dd[(row, col)],
                                    (0, 1) => ud[(row, col)],
                                    _ => du[(row, col)],
                                };
                            }
                        }
                        singlet[at] = value;
                        if let (Some(t), Some([uu, ud, _, _])) = (triplet.as_mut(), &xc) {
                            t[at] = uu[(row, col)] - ud[(row, col)];
                        }
                    }
                }
            }
            shells.push(OpticalShell::of_columns(
                offset,
                atom.columns.clone(),
                spinor,
            ));
            offset += spin_slots * block;
        }
        // The kernel is formed in the scalar of the crystal; the optical pair space
        // ([`OpticalKernel`]) holds it as `Complex64`, the one place it is carried to that type.
        let hermitian = |m: DMatrix<Complex<R>>| {
            let half = R::constant(0.5);
            let h = (&m + m.adjoint()).map(|z| z * half);
            h.map(|z| Complex64::new(z.re.report(), z.im.report()))
        };
        Ok(Some(OpticalKernel::from_parts(
            spinor,
            spins,
            size,
            hermitian(singlet),
            triplet.map(hermitian),
            shells,
        )))
    }
}

impl<R: PeriodicReal> Crystal<R> {
    /// `P_s = sum_k w_k C^dagger M_{s,k} C` of each spin channel of a collinear spin-polarized
    /// crystal, `P` for a restricted one (the matrices carry the degeneracy) and the charge
    /// channel of a spinor. `dual` forms it from the dual projections `C G` of the points
    /// ([`KPoint::dual_projections`]) instead of the raw ones: the projected matrix of the dual
    /// layout, which a float32 raw-basis SCF takes without the cancellation of the raw layout
    /// ([`SphereHartree::working`]).
    pub(crate) fn projected_on<M: MatrixSource<R>>(
        &self,
        ranks: Ranks<'_>,
        matrices: &[M],
        dual: bool,
    ) -> Result<Vec<DMatrix<Complex<R>>>> {
        let (p, nk) = (self.p, self.points.len());
        // The density matrices: one per spin channel of a scalar crystal, one spinor matrix per
        // k-point of a spinor; the projected matrices: the spin channels, or for a spinor without
        // time reversal the four Pauli channels (the charge alone with it).
        let inputs = if self.spinor { 1 } else { self.spins };
        let channels = self.sphere_channels();
        if matrices.len() != inputs * nk {
            return Err(invalid(
                "the projected matrix needs one density matrix per spin channel and k-point",
            ));
        }
        let add = |projected: &mut [DMatrix<Complex<R>>]| -> Result<()> {
            for k in self.share.points.clone() {
                let point = &self.points[k];
                let projections = if dual {
                    point.dual_projections.as_ref().ok_or_else(|| {
                        invalid("the crystal holds no dual projections for its sphere terms")
                    })?
                } else {
                    &point.projections
                };
                for (s, slot) in projected.iter_mut().enumerate() {
                    let d = matrices[(if self.spinor { 0 } else { s }) * nk + k]
                        .matrix(&self.context)?;
                    let channel = if self.spinor {
                        component(&d, self.m, s)
                    } else {
                        (*d).clone()
                    };
                    *slot += projections.adjoint()
                        * channel
                        * projections
                        * Complex::new(point.weight, R::ZERO);
                }
            }
            Ok(())
        };
        let mut projected = vec![DMatrix::<Complex<R>>::zeros(p, p); channels];
        if ranks.is_whole() {
            add(&mut projected)?;
            return Ok(projected);
        }
        // The wire word is the scalar of the run (`PeriodicReal: Wire`): nothing is widened.
        let mut state = self.context.allocate::<R>(2 * p * p * channels)?;
        ranks.fold(state.as_mut_slice(), &mut |state| {
            for (s, slot) in projected.iter_mut().enumerate() {
                for (j, z) in slot.iter_mut().enumerate() {
                    let at = 2 * (s * p * p + j);
                    *z = Complex::new(state[at], state[at + 1]);
                }
            }
            add(&mut projected)?;
            for (s, slot) in projected.iter().enumerate() {
                for (j, z) in slot.iter().enumerate() {
                    let at = 2 * (s * p * p + j);
                    state[at] = z.re;
                    state[at + 1] = z.im;
                }
            }
            Ok(())
        })?;
        for (s, slot) in projected.iter_mut().enumerate() {
            for (j, z) in slot.iter_mut().enumerate() {
                let at = 2 * (s * p * p + j);
                *z = Complex::new(state.as_slice()[at], state.as_slice()[at + 1]);
            }
        }
        Ok(projected)
    }

    /// The energy and operator of the sphere Hartree of the density matrices `matrices`, `None`
    /// for a crystal without its setup block.
    pub(crate) fn sphere_terms<M: MatrixSource<R>>(
        &self,
        ranks: Ranks<'_>,
        matrices: &[M],
    ) -> Result<Option<Evaluation<R>>> {
        let Some(spheres) = self.sphere_hartree()? else {
            return Ok(None);
        };
        let mut blocks = spheres.blocks(&self.projected_on(ranks, matrices, false)?);
        spheres.complete(self, &mut blocks)?;
        spheres.evaluate(&self.context, self.p, &blocks).map(Some)
    }
}

impl<R: PeriodicReal> Crystal<R> {
    /// The energy and operators of the sphere terms of density matrices propagated in a uniform
    /// vector potential: summed over the whole mesh with no time reversal (a propagated density
    /// carries imaginary parts the average would drop), and on a mesh reduced by operations
    /// completed by those unitary operations only
    /// ([`SphereHartree::complete_in_field`]).
    pub(crate) fn sphere_terms_in_field<M: MatrixSource<R>>(
        &self,
        matrices: &[M],
    ) -> Result<Option<Evaluation<R>>> {
        let Some(spheres) = self.sphere_hartree()? else {
            return Ok(None);
        };
        let mut blocks = spheres.blocks(&self.projected_on(Ranks::whole(), matrices, false)?);
        spheres.complete_in_field(self, &mut blocks)?;
        spheres.evaluate(&self.context, self.p, &blocks).map(Some)
    }
}

impl<R: PeriodicReal> Crystal<R> {
    /// Whether this crystal carries the sphere term (a setup block to build it from; a build
    /// failure surfaces where the term is evaluated).
    pub(crate) fn has_sphere(&self) -> bool {
        self.sphere_hartree().is_ok_and(|s| s.is_some())
    }

    /// The blocks per atom of the sphere state: the spin channels of a collinear spin-polarized
    /// crystal (one when restricted), the charge of a spinor with time reversal, and the four
    /// Pauli channels of a spinor without it (a magnetic one).
    pub(crate) fn sphere_channels(&self) -> usize {
        match (self.spinor, self.time_reversal) {
            (false, _) => self.spins,
            (true, true) => 1,
            (true, false) => PAULI_CHANNELS,
        }
    }

    /// Why the sphere exchange-correlation of this crystal is not the exact one (`None` when it
    /// is): a functional the evaluator does not cover keeps the dataset's linearized term.
    fn exact_xc_reason(&self) -> Result<Option<String>> {
        Ok(
            mandacaru_paw::onecenter_xc::linearization_reason(&self.functional)?
                .map(|why| why.to_string()),
        )
    }

    /// What the SCF of this crystal leaves at the dataset's linearization at the reference atom,
    /// `None` when the sphere Hartree and exchange-correlation are both exact. It is reported in
    /// the result, so that a run never takes the linear sphere silently.
    pub fn sphere_linearization(&self) -> Option<String> {
        if self.recorded_description().is_none() {
            return (self.p > 0).then(|| {
                "the crystal has no setup block with its dataset files, or has a ghost atom: the \
                 sphere Hartree and exchange-correlation stay linearized at the reference atom"
                    .to_string()
            });
        }
        // The spheres are built (once) by the first ask: a dataset the exact terms are not applied
        // to says so here.
        let _ = self.sphere_hartree();
        if let Some(why) = self.sphere.get().and_then(|built| built.gated.clone()) {
            return Some(why);
        }
        match self.exact_xc_reason() {
            Ok(Some(why)) => Some(format!(
                "the sphere exchange-correlation of {why} stays linearized at the reference atom"
            )),
            _ => None,
        }
    }

    /// The setup block, when it names the dataset files of its atoms (a digest each): the spheres
    /// are rebuilt from those files. A crystal built without that provenance carries the symbol
    /// of each dataset and no digest, and has nothing to rebuild them from; a ghost atom (basis
    /// functions only) has no projectors, so the atom lists of the spheres and of the symmetry
    /// would differ: a crystal with one keeps the linearized terms.
    pub(crate) fn recorded_description(&self) -> Option<&Description> {
        self.description.as_ref().filter(|d| {
            d.datasets.iter().all(|(_, digest)| !digest.is_empty())
                && (0..d.datasets.len()).all(|atom| d.projectors.iter().any(|p| p.0 == atom))
        })
    }

    /// The sphere Hartree of this crystal, built once from its setup block.
    pub fn sphere_hartree(&self) -> Result<Option<Arc<SphereHartree<R>>>> {
        let Some(description) = self.recorded_description() else {
            return Ok(None);
        };
        if let Some(built) = self.sphere.get() {
            return Ok(built.gated.is_none().then(|| built.clone()));
        }
        // The exact sphere xc covers the semilocal functionals; a meta-GGA and a hybrid
        // keep the dataset's linearized xc.
        let exact_xc = self.exact_xc_reason()?.is_none();
        let channels = self.sphere_channels();
        // A float32 crystal in a raw projector basis holds the dual projections of its points
        // (projected on the file's dual radial projectors, in float32): its SCF runs on the dual-layout companion.
        // A plane-wave medium has no orbitals and no projections of its points: its run forms
        // the dual projections itself ([`crate::plane_waves::Projections::dual`]).
        let carried = R::PRECISION == Precision::Float32
            && (self
                .points
                .iter()
                .any(|point| point.dual_projections.is_some())
                || (self.m == 0 && !self.points.is_empty()));
        let built = Arc::new(SphereHartree::build_with(
            &self.context,
            description,
            exact_xc.then_some(self.functional.as_str()),
            channels,
            carried,
            &(self.grid.step
                * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| {
                    self.grid.index.shape()[i] as f64
                }))),
        )?);
        // Two threads that race build the same tables; the first one stays.
        let _ = self.sphere.set(built);
        Ok(self
            .sphere
            .get()
            .filter(|built| built.gated.is_none())
            .cloned())
    }
}
