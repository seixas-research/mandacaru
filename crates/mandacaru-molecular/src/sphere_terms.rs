//! The exact one-center terms of the PAW spheres of a molecule: the Hartree and the
//! exchange-correlation of the projected density matrix `P_a = Q_a^T d Q_a` of every atom.
//!
//! A dataset stores the sphere's Hartree and exchange-correlation linearized at the reference
//! atom (`Channel::coupling`), which the Kohn-Sham model of a setup carries in its frozen
//! one-body matrix (`PawKohnSham::one`). That is the first order in `P - D0`. This module adds
//! what the linearization leaves out, both exact:
//!
//! - the Hartree remainder `(1/2) sum_k w_k (Tr[F_k dP])^2`, `dP = P - D0`, of the eigen-decomposed
//!   pair tensor of the species (`atom_terms::AtomTerms::factors`), the very tensor the
//!   Hartree-Fock model carries whole; it is independent of the functional;
//! - the exchange-correlation remainder `E_xc(D) - E_xc(D0) - Tr[v (D - D0)]` of the semilocal
//!   functionals the evaluator covers: the crystal's own
//!   [`XcRemainder`](mandacaru_periodic::sphere_xc::XcRemainder), here carried from the molecule's
//!   projector layout to the evaluator's by the inverse Vanderbilt matrix of a raw projector basis;
//!   a meta-GGA, a hybrid other than a PBE-based one and a functional with nonlocal correlation
//!   keep the linear term. A PBE-based hybrid (`hse06`, `pbe0`) takes the PBE remainder, so that it
//!   and its PBE parent differ by the exchange terms only; its short-range exchange stays linear
//!   in the sphere's charge (its spin dependence is exact, `Polarization`).
//!
//! A dataset whose raw projectors are ill conditioned
//! ([`mandacaru_paw::onecenter_dataset::exact_terms_refusal`], the crystal's gate) keeps both
//! linear terms and says so in [`MolecularSpheres::xc_linearization`].
//!
//! The tensors and tables are float64 data read once; they are rounded once into the scalar of
//! the run, which does every sum.
//!
//! Besides the value, the sphere gives the first and second change of its operators along a
//! density change ([`MolecularSpheres::changes`], [`MolecularSpheres::spinor_changes`]): the
//! response kernel and the third-order term of the excited-state Lagrangian.
use crate::{
    paw::{Setup, XcSpheres},
    real::MolecularReal,
    terms::{MolecularFields, Molecule},
};
use mandacaru_math::{Context, Result};
use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices, MatrixSlot};
use mandacaru_paw::onecenter_xc::{Hessian, PauliTapes};
use mandacaru_paw::{
    atom_terms::AtomTerms,
    data::Species,
    onecenter_dataset::exact_terms_refusal,
    onecenter_terms::vanderbilt_inverse_in,
    onecenter_xc::{hybrid_pbe_base, linearization_reason},
    pair_tables::layout,
    record::PawDataset,
    screened_polarization::{vector::VectorTerms, Polarization},
};
use mandacaru_periodic::{real::PeriodicReal, sphere_xc::XcRemainder};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::{Arc, Mutex};

use crate::invalid;

/// The exact xc sphere of one species in the scalar `R`: the shared remainder and the map from
/// the molecule's projector layout to the evaluator's.
pub struct Built<R: PeriodicReal> {
    remainder: XcRemainder<R>,
    /// `T[x, a]` from the molecule's projector layout to the evaluator's dual one:
    /// `D_dual = T P T^T`.
    transform: DMatrix<R>,
}

/// The Hessians of the exchange-correlation remainders of every atom at a fixed density, each
/// formed at its first use: a response applies the kernel to many trial changes of one ground
/// state, and every application after the first is a matrix-vector product.
pub(crate) struct SphereHessians<R: PeriodicReal> {
    atoms: Vec<std::sync::OnceLock<Option<Hessian<R>>>>,
}

impl<R: PeriodicReal> SphereHessians<R> {
    pub(crate) fn new(atoms: usize) -> Self {
        Self {
            atoms: (0..atoms).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }
}

impl<R: PeriodicReal> Built<R> {
    fn dual(&self, p: &DMatrix<R>) -> DMatrix<R> {
        &self.transform * p * self.transform.transpose()
    }

    /// `T^T O T`: an operator of the evaluator's layout carried back to the molecule's.
    fn back(&self, o: &DMatrix<R>) -> DMatrix<R> {
        self.transform.transpose() * o * &self.transform
    }

    /// `(E_xc(D) - E_xc(D0) - Tr[v (D - D0)], O_s)` of the projected matrices `p` (one per spin
    /// channel; a restricted state's single matrix is the charge): `O = T^T (V_s - v) T`.
    fn evaluate(&self, ctx: &Context, p: &[DMatrix<R>]) -> Result<(R, Vec<DMatrix<R>>)> {
        let d: Vec<DMatrix<R>> = p.iter().map(|p| self.dual(p)).collect();
        let (energy, potentials) = self.remainder.evaluate(ctx, &d)?;
        Ok((energy, potentials.iter().map(|v| self.back(v)).collect()))
    }

    /// [`Self::evaluate`] for the four Pauli channels `[n, m_x, m_y, m_z]` of a spinor state.
    fn evaluate_pauli(&self, ctx: &Context, p: &[DMatrix<R>; 4]) -> Result<(R, [DMatrix<R>; 4])> {
        let d: [DMatrix<R>; 4] = std::array::from_fn(|c| self.dual(&p[c]));
        let (energy, potentials) = self.remainder.evaluate_pauli(ctx, &d)?;
        Ok((energy, std::array::from_fn(|c| self.back(&potentials[c]))))
    }

    /// The first and second change (`t` and `t^2` coefficients) of the two spin operators at the
    /// projected spin matrices `p` along `delta`, in the molecule's layout.
    #[allow(clippy::type_complexity)]
    fn series(
        &self,
        ctx: &Context,
        p: &[DMatrix<R>; 2],
        delta: &[DMatrix<R>; 2],
        with_second: bool,
    ) -> Result<([DMatrix<R>; 2], [DMatrix<R>; 2])> {
        let d: [DMatrix<R>; 2] = std::array::from_fn(|s| self.dual(&p[s]));
        let x: [DMatrix<R>; 2] = std::array::from_fn(|s| self.dual(&delta[s]));
        let series = self.remainder.series(ctx, &d, &x, with_second)?;
        Ok((
            std::array::from_fn(|s| self.back(&series.first[s])),
            std::array::from_fn(|s| self.back(&series.second[s])),
        ))
    }

    /// The second derivative of the sphere's energy at the projected spin matrices `p`, in the
    /// evaluator's layout ([`XcRemainder::hessian`]): formed once, it gives every first change of
    /// the operators at `p` by a matrix-vector product.
    fn hessian(&self, ctx: &Context, p: &[DMatrix<R>; 2]) -> Result<Hessian<R>> {
        let d: [DMatrix<R>; 2] = std::array::from_fn(|s| self.dual(&p[s]));
        self.remainder.hessian(ctx, &d)
    }

    /// The first change of the two spin operators along `delta` from the sphere's `hessian`, in
    /// the molecule's layout: `dV_s = sum_t H_st dD_t` on the symmetric dual-layout changes.
    fn first_from(&self, hessian: &Hessian<R>, delta: &[DMatrix<R>; 2]) -> [DMatrix<R>; 2] {
        let x: [DMatrix<R>; 2] = std::array::from_fn(|s| self.dual(&delta[s]));
        let p = x[0].nrows();
        // A symmetric change: its column-major entries are its row-major ones (`a * p + b`).
        let vec = |m: &DMatrix<R>| nalgebra::DVector::from_column_slice(m.as_slice());
        let (xu, xd) = (vec(&x[0]), vec(&x[1]));
        let up = &hessian.uu * &xu + &hessian.ud * &xd;
        let down = hessian.ud.transpose() * &xu + &hessian.dd * &xd;
        let shape = |v: nalgebra::DVector<R>| DMatrix::from_column_slice(p, p, v.as_slice());
        [self.back(&shape(up)), self.back(&shape(down))]
    }

    /// The first change of the four operators along `delta` with the point function's tapes of
    /// `p` kept in `tapes` ([`XcRemainder::pauli_first`]).
    fn pauli_first(
        &self,
        ctx: &Context,
        p: &[DMatrix<R>; 4],
        delta: &[DMatrix<R>; 4],
        tapes: &mut Option<PauliTapes<R>>,
    ) -> Result<[DMatrix<R>; 4]> {
        let d: [DMatrix<R>; 4] = std::array::from_fn(|c| self.dual(&p[c]));
        let x: [DMatrix<R>; 4] = std::array::from_fn(|c| self.dual(&delta[c]));
        let first = self.remainder.pauli_first(ctx, &d, &x, tapes)?;
        Ok(std::array::from_fn(|c| self.back(&first[c])))
    }

    /// [`Self::series`] for the four Pauli channels.
    #[allow(clippy::type_complexity)]
    fn pauli_series(
        &self,
        ctx: &Context,
        p: &[DMatrix<R>; 4],
        delta: &[DMatrix<R>; 4],
        with_second: bool,
    ) -> Result<([DMatrix<R>; 4], [DMatrix<R>; 4])> {
        let d: [DMatrix<R>; 4] = std::array::from_fn(|c| self.dual(&p[c]));
        let x: [DMatrix<R>; 4] = std::array::from_fn(|c| self.dual(&delta[c]));
        let series = self.remainder.pauli_series(ctx, &d, &x, with_second)?;
        Ok((
            std::array::from_fn(|c| self.back(&series.first[c])),
            std::array::from_fn(|c| self.back(&series.second[c])),
        ))
    }
}

/// The scalars the exact xc sphere is built in: where a species keeps its sphere of each.
pub trait SphereScalar: PeriodicReal {
    #[doc(hidden)]
    fn cache(xc: &SpeciesXc) -> &Mutex<Vec<(String, Arc<Built<Self>>)>>;

    /// The noncollinear sphere polarization and its operators in this scalar (reached only
    /// here, as the point functionals' scalar trait stays out of [`PeriodicReal`]).
    #[doc(hidden)]
    fn vector_gradient(
        polarization: &Polarization,
        ctx: &Context,
        q: &[DMatrix<Self>; 4],
    ) -> Result<VectorTerms<Self>>;

    /// The one-center response spheres formed in this scalar.
    #[doc(hidden)]
    fn xc_spheres(setup: &Setup, functional: &str) -> Result<XcSpheres>;
}
impl SphereScalar for f64 {
    fn xc_spheres(setup: &Setup, functional: &str) -> Result<XcSpheres> {
        setup.xc_spheres_in::<f64>(functional)
    }
    fn cache(xc: &SpeciesXc) -> &Mutex<Vec<(String, Arc<Built<f64>>)>> {
        &xc.built64
    }
    fn vector_gradient(
        polarization: &Polarization,
        ctx: &Context,
        q: &[DMatrix<f64>; 4],
    ) -> Result<VectorTerms<f64>> {
        polarization.evaluate_vector_gradient(ctx, q)
    }
}
impl SphereScalar for f32 {
    fn xc_spheres(setup: &Setup, functional: &str) -> Result<XcSpheres> {
        setup.xc_spheres_in::<f32>(functional)
    }
    fn vector_gradient(
        polarization: &Polarization,
        ctx: &Context,
        q: &[DMatrix<f32>; 4],
    ) -> Result<VectorTerms<f32>> {
        polarization.evaluate_vector_gradient(ctx, q)
    }
    fn cache(xc: &SpeciesXc) -> &Mutex<Vec<(String, Arc<Built<f32>>)>> {
        &xc.built32
    }
}

/// The exact xc sphere of one species, in float64 tables: built per functional and scalar when a
/// run asks.
pub struct SpeciesXc {
    /// The dataset on its dual partial waves, the layout the evaluator works in.
    species: Species,
    transform: DMatrix<f64>,
    /// Why the exact terms are not applied to this dataset's raw projectors, if they are not.
    refusal: Option<String>,
    built64: Mutex<Vec<(String, Arc<Built<f64>>)>>,
    built32: Mutex<Vec<(String, Arc<Built<f32>>)>>,
}

impl SpeciesXc {
    /// The sphere of `record` for a molecule whose projectors are `raw` or dual, with the
    /// reference atom's terms of its species formed in the scalar `R` of the calculation.
    pub(crate) fn new<R: mandacaru_math::Real + mandacaru_models::xc::Scalar>(
        ctx: &Context,
        record: &PawDataset,
        raw: bool,
    ) -> Result<Self> {
        let species = Species::from_dataset_in::<R>(ctx, record, false, None)?;
        let real = layout(&mandacaru_paw::atom_terms::view(&species));
        let n = real.len();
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
        // `V^{-1}` of a raw projector basis (`P_raw = V^T P_dual V`), per channel.
        let mut transform = DMatrix::<f64>::zeros(n, n);
        for (x, q) in real.iter().enumerate() {
            let inverse = if raw {
                Some(
                    vanderbilt_inverse_in::<R>(record, q.l)?
                        .ok_or_else(|| invalid("a dataset channel has no Vanderbilt matrix"))?,
                )
            } else {
                None
            };
            for (a, p) in real.iter().enumerate() {
                if p.channel != q.channel || p.m != q.m {
                    continue;
                }
                transform[(x, a)] = match &inverse {
                    Some(inverse) => inverse[(p.radial, q.radial)].report(),
                    None => f64::from(u8::from(p.radial == q.radial)),
                };
            }
        }
        let refusal = if raw {
            exact_terms_refusal(record, &record.symbol)
        } else {
            None
        };
        Ok(Self {
            species,
            transform,
            refusal,
            built64: Mutex::new(Vec::new()),
            built32: Mutex::new(Vec::new()),
        })
    }

    fn built<R: SphereScalar>(&self, ctx: &Context, functional: &str) -> Result<Arc<Built<R>>> {
        let mut held = R::cache(self)
            .lock()
            .map_err(|_| invalid("the sphere cache is poisoned"))?;
        if let Some((_, built)) = held.iter().find(|(name, _)| name == functional) {
            return Ok(built.clone());
        }
        let built = Arc::new(Built {
            remainder: XcRemainder::new(ctx, &self.species, functional, None)?,
            transform: self.transform.map(R::constant),
        });
        held.push((functional.to_string(), built.clone()));
        Ok(built)
    }
}

/// One species of the molecule: what its spheres' Hartree and xc remainders read.
pub struct SphereSpecies {
    factors: Vec<DMatrix<f64>>,
    weights: Vec<f64>,
    /// `D0` in the species' projector layout.
    reference: DMatrix<f64>,
    /// The exact xc, `None` for a species given as radial tables without its record.
    xc: Option<Arc<SpeciesXc>>,
}

impl SphereSpecies {
    pub(crate) fn new(species: &Species, terms: &AtomTerms, xc: Option<Arc<SpeciesXc>>) -> Self {
        let p = terms.projectors.len();
        let mut reference = DMatrix::<f64>::zeros(p, p);
        for (a, pa) in terms.projectors.iter().enumerate() {
            for (b, pb) in terms.projectors.iter().enumerate() {
                if pa.channel == pb.channel && pa.m == pb.m {
                    reference[(a, b)] =
                        species.channels[pa.channel].reference[(pa.radial, pb.radial)];
                }
            }
        }
        Self {
            factors: terms.factors.clone(),
            weights: terms.weights.clone(),
            reference,
            xc,
        }
    }

    /// Why this species keeps the dataset's linear terms (its raw projectors are ill conditioned).
    fn refusal(&self) -> Option<&str> {
        self.xc.as_ref().and_then(|xc| xc.refusal.as_deref())
    }

    /// `((1/2) sum_k w_k (Tr[F_k dP])^2, sum_k w_k F_k Tr[F_k dP])` of the change `delta` of the
    /// charge matrix from the reference: the Hartree remainder and its operator.
    fn hartree<R: MolecularReal>(&self, delta: &DMatrix<R>) -> (R, DMatrix<R>) {
        let n = self.reference.nrows();
        let mut energy = R::ZERO;
        let mut operator = DMatrix::<R>::zeros(n, n);
        for (factor, &weight) in self.factors.iter().zip(&self.weights) {
            let factor = factor.map(R::constant);
            let mut moment = R::ZERO;
            for (f, d) in factor.iter().zip(delta.iter()) {
                moment += *f * *d;
            }
            let weight = R::constant(weight);
            energy += R::constant(0.5) * weight * moment * moment;
            operator += factor * (weight * moment);
        }
        (energy, operator)
    }
}

/// One atom: its species and its projection frame `Q` (`m x p`, the AO frame until the integrals
/// map it to the orthonormal one).
struct SphereAtom {
    species: Arc<SphereSpecies>,
    q: DMatrix<f64>,
}

/// What one atom's sphere gives at its projected matrices.
pub(crate) struct AtomRemainders<R> {
    pub hartree: R,
    pub xc: R,
    /// The operator of every spin channel in the projector layout (the same Hartree for each).
    pub operators: Vec<DMatrix<R>>,
}

/// The first and second change of one atom's operators along a density change, in the projector
/// layout: `first` is the kernel acting on the change, `second` the `t^2` coefficient (half the
/// second change; the Hartree remainder is quadratic, so it adds nothing to it).
pub(crate) struct AtomChange<R> {
    pub first: Vec<DMatrix<R>>,
    pub second: Vec<DMatrix<R>>,
}

/// The sphere terms of every atom of a molecule.
pub struct MolecularSpheres {
    atoms: Vec<SphereAtom>,
    /// Whether the remainders enter the Fock matrices. Always so, except while a cold SCF has them
    /// deferred ([`Self::defer`]): the stiff one-center operators of a state far from the
    /// reference atom drive the first iterations to a state of their own.
    live: std::sync::atomic::AtomicBool,
}

/// The density residual (largest entry of the change of the orthonormal-frame density matrix)
/// below which a cold SCF switches the exact sphere terms on, the crystal's rule
/// (`mandacaru_periodic::sphere_hartree`'s start residual): until then the dataset's linearized
/// one-center terms alone act, which the frozen one-body matrix carries.
pub(crate) const SPHERE_START_RESIDUAL: f64 = 1e-2;

/// The density residual above which the first iteration with the remainders on proves the linearized
/// state was not near the exact one (an open d shell whose exact configuration differs: Ni2 jumps by
/// 0.5, a closed-shell molecule by a fraction of its previous residual): the SCF then starts over
/// with the remainders on from its first iteration, which the linearized iterations before the
/// switch cost almost nothing to throw away.
pub(crate) const SPHERE_RESTART_RESIDUAL: f64 = 0.1;

/// The deferral of a cold SCF's sphere remainders: they are off from [`MolecularSpheres::defer`]
/// until [`Self::release`] or the drop of the guard, whichever comes first.
pub(crate) struct Deferral<'a> {
    spheres: &'a MolecularSpheres,
}

impl Deferral<'_> {
    /// Switches the remainders on (the SCF has settled).
    pub(crate) fn release(&self) {
        self.spheres.set_live(true);
    }
}

impl Drop for Deferral<'_> {
    fn drop(&mut self) {
        self.spheres.set_live(true);
    }
}

type Fock<R> = DMatrix<Complex<R>>;

/// The spheres' exchange-correlation frozen about a reference (the real-time Hartree kernel): per
/// atom the projected reference matrices, the operators of the exact remainder there (empty where
/// the atom keeps the dataset's linear one) and its energy.
pub(crate) struct FrozenSpheres<R> {
    atoms: Vec<(Vec<DMatrix<R>>, Vec<DMatrix<R>>, R)>,
}

impl MolecularSpheres {
    pub(crate) fn new(atoms: Vec<(Arc<SphereSpecies>, DMatrix<f64>)>) -> Self {
        Self {
            atoms: atoms
                .into_iter()
                .map(|(species, q)| SphereAtom { species, q })
                .collect(),
            live: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// Defers the remainders (a cold SCF runs on the linearized terms) until the guard is
    /// released or dropped.
    pub(crate) fn defer(&self) -> Deferral<'_> {
        self.set_live(false);
        Deferral { spheres: self }
    }

    /// Whether the remainders are on.
    pub(crate) fn is_live(&self) -> bool {
        self.live.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_live(&self, live: bool) {
        self.live.store(live, std::sync::atomic::Ordering::Relaxed);
    }

    /// The frames in the orthonormal basis `lowdin` (`C^T X`), the products formed in the scalar
    /// `R` of `lowdin` (each frame
    /// enters `R` rounded once, an exact number when it was formed in `R`) and stored as the exact
    /// float64 widening of the result.
    pub(crate) fn set_frame_in<R: MolecularReal>(&mut self, lowdin: &DMatrix<R>) {
        for atom in &mut self.atoms {
            atom.q = (lowdin.transpose() * atom.q.map(R::constant))
                .map(mandacaru_math::storage::Sample::widen);
        }
    }

    /// The number of atoms.
    pub(crate) fn len(&self) -> usize {
        self.atoms.len()
    }

    /// The projection frame of atom `atom` in the scalar `R`.
    fn frame<R: MolecularReal>(&self, atom: usize) -> DMatrix<R> {
        self.atoms[atom].q.map(R::constant)
    }

    /// Why a run with `functional` keeps part of the spheres' terms linearized, `None` when both
    /// are exact: a dataset whose raw projectors are ill conditioned, a functional the evaluator
    /// does not cover, or a species given as radial tables without its record.
    pub fn xc_linearization(&self, functional: &str) -> Result<Option<String>> {
        if let Some(why) = self.atoms.iter().find_map(|a| a.species.refusal()) {
            return Ok(Some(why.to_string()));
        }
        if hybrid_pbe_base(functional)?.is_some() {
            return Ok(Some(
                "the short-range exchange of a hybrid functional stays linearized in the charge of \
                 the sphere (its PBE part and its spin dependence are exact)"
                    .to_string(),
            ));
        }
        if let Some(why) = linearization_reason(functional)? {
            return Ok(Some(format!(
                "the sphere exchange-correlation of {why} stays linearized at the reference atom"
            )));
        }
        Ok(self.atoms.iter().any(|a| a.species.xc.is_none()).then(|| {
            "a species given as radial tables has no record: its sphere exchange-correlation \
             stays linearized at the reference atom"
                .to_string()
        }))
    }

    /// The exact xc sphere of `atom` for `functional`, `None` where the xc stays linear or the
    /// atom's dataset keeps both linear terms.
    fn exact<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        atom: usize,
    ) -> Result<Option<Arc<Built<R>>>> {
        let species = &self.atoms[atom].species;
        // A PBE-based hybrid takes its PBE part's remainder; every other hybrid keeps the linear term.
        let name = match hybrid_pbe_base(functional)? {
            Some(base) => base,
            None if linearization_reason(functional)?.is_some() => return Ok(None),
            None => functional,
        };
        match &species.xc {
            Some(exact) if exact.refusal.is_none() => exact.built::<R>(ctx, name).map(Some),
            _ => Ok(None),
        }
    }

    /// The Hartree and exchange-correlation remainders and operators of atom `atom` at its
    /// projected matrices `p` (per spin channel; the charge of a restricted state).
    pub(crate) fn atom<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        atom: usize,
        p: &[DMatrix<R>],
    ) -> Result<AtomRemainders<R>> {
        self.atom_with(ctx, functional, atom, p, true)
    }

    /// [`Self::atom`] with the exchange-correlation remainder only if `xc_on` (the Hartree one
    /// alone otherwise).
    fn atom_with<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        atom: usize,
        p: &[DMatrix<R>],
        xc_on: bool,
    ) -> Result<AtomRemainders<R>> {
        let species = &self.atoms[atom].species;
        let n = species.reference.nrows();
        if species.refusal().is_some() {
            return Ok(AtomRemainders {
                hartree: R::ZERO,
                xc: R::ZERO,
                operators: vec![DMatrix::zeros(n, n); p.len()],
            });
        }
        let mut delta = DMatrix::<R>::zeros(n, n);
        for matrix in p {
            delta += matrix;
        }
        delta -= species.reference.map(R::constant);
        let (hartree, operator) = species.hartree(&delta);
        let mut operators = vec![operator; p.len()];
        let mut xc = R::ZERO;
        let exact = if xc_on {
            self.exact::<R>(ctx, functional, atom)?
        } else {
            None
        };
        if let Some(built) = exact {
            let (energy, ops) = built.evaluate(ctx, p)?;
            xc = energy;
            for (operator, local) in operators.iter_mut().zip(&ops) {
                *operator += local;
            }
        }
        Ok(AtomRemainders {
            hartree,
            xc,
            operators,
        })
    }

    /// The spheres' Hartree remainder `(1/2) sum_k w_k (Tr[G_k d] - x0_k)^2` of the whole density
    /// `d` in the orthonormal frame, as the leaves `(w_k, G_k = Q F_k Q^T, x0_k = Tr[F_k D0])`:
    /// the form an operator Hamiltonian takes (a pair term, a one-body operator and a constant).
    /// An atom whose dataset keeps the linear term has none, as in [`Self::evaluate`].
    pub(crate) fn hartree_leaves<R: MolecularReal>(&self) -> Vec<(R, DMatrix<R>, R)> {
        let mut leaves = Vec::new();
        let half = R::constant(0.5);
        for (atom, sphere) in self.atoms.iter().enumerate() {
            let species = &sphere.species;
            if species.refusal().is_some() {
                continue;
            }
            let q = self.frame::<R>(atom);
            let reference = species.reference.map(R::constant);
            for (factor, &weight) in species.factors.iter().zip(&species.weights) {
                let factor = factor.map(R::constant);
                let g = &q * &factor * q.transpose();
                let g = (&g + g.transpose()) * half;
                let x0 = factor
                    .iter()
                    .zip(reference.iter())
                    .fold(R::ZERO, |sum, (f, d)| sum + *f * *d);
                leaves.push((R::constant(weight), g, x0));
            }
        }
        leaves
    }

    /// The projected matrices `Q^T d Q` of atom `atom` from the real parts of the orthonormal-frame
    /// spin densities `d` (a restricted state's single matrix is per spin: the charge is twice it).
    /// The imaginary part of a Hermitian density is antisymmetric, and the density of a sphere
    /// is symmetric in the pair of projectors, so it drops out.
    fn projected<R: MolecularReal>(
        &self,
        atom: usize,
        d: &[DMatrix<Complex<R>>],
    ) -> Vec<DMatrix<R>> {
        let q = self.frame::<R>(atom);
        let restricted = d.len() == 1;
        d.iter()
            .map(|d| {
                let p = q.transpose() * d.map(|z| z.re) * &q;
                if restricted {
                    p * R::constant(2.)
                } else {
                    p
                }
            })
            .collect()
    }

    /// `Q^T Re(c) Q` of atom `atom` for a Hermitian matrix `c` (its imaginary part is
    /// antisymmetric, which a sphere's density does not see).
    pub(crate) fn project_real<R: MolecularReal>(
        &self,
        atom: usize,
        c: &DMatrix<Complex<R>>,
    ) -> DMatrix<R> {
        let q = self.frame::<R>(atom);
        q.transpose() * c.map(|z| z.re) * &q
    }

    /// `Q O Q^T` of a projector-layout operator, added to a Fock matrix of the orthonormal frame.
    fn add_fock<R: MolecularReal>(&self, atom: usize, operator: &DMatrix<R>, fock: &mut Fock<R>) {
        let q = self.frame::<R>(atom);
        *fock += (&q * operator * q.transpose()).map(|x| Complex::new(x, R::ZERO));
    }

    /// The sphere energies and the Fock matrices (orthonormal frame, one per density in `d`) of
    /// the whole molecule.
    pub(crate) fn evaluate<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        d: &[DMatrix<Complex<R>>],
    ) -> Result<(R, R, Vec<Fock<R>>)> {
        self.evaluate_with(ctx, functional, d, None)
    }

    /// [`Self::evaluate`] with the exchange-correlation frozen about a reference
    /// ([`Self::freeze_xc`]) when `frozen` is given: its operator is the reference's and its energy
    /// the first-order expansion about it; the Hartree remainder stays exact.
    pub(crate) fn evaluate_with<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        d: &[DMatrix<Complex<R>>],
        frozen: Option<&FrozenSpheres<R>>,
    ) -> Result<(R, R, Vec<Fock<R>>)> {
        let m = d[0].nrows();
        let (mut hartree, mut xc) = (R::ZERO, R::ZERO);
        let mut focks = vec![Fock::<R>::zeros(m, m); d.len()];
        if !self.is_live() {
            return Ok((hartree, xc, focks));
        }
        for atom in 0..self.atoms.len() {
            let p = self.projected(atom, d);
            let at = match frozen {
                None => self.atom(ctx, functional, atom, &p)?,
                Some(frozen) => {
                    // The Hartree remainder alone: the exchange-correlation is the frozen one.
                    let mut at = self.atom_with(ctx, functional, atom, &p, false)?;
                    let (reference, operators, energy) = &frozen.atoms[atom];
                    if !operators.is_empty() {
                        let mut linear = R::ZERO;
                        for (s, operator) in operators.iter().enumerate() {
                            for ((o, x), x0) in
                                operator.iter().zip(p[s].iter()).zip(reference[s].iter())
                            {
                                linear += *o * (*x - *x0);
                            }
                        }
                        at.xc = *energy + linear;
                        for (op, o0) in at.operators.iter_mut().zip(operators) {
                            *op += o0;
                        }
                    }
                    at
                }
            };
            hartree += at.hartree;
            xc += at.xc;
            for (fock, operator) in focks.iter_mut().zip(&at.operators) {
                self.add_fock(atom, operator, fock);
            }
        }
        Ok((hartree, xc, focks))
    }

    /// The spheres' exchange-correlation at the reference densities `d`, to freeze it
    /// ([`Self::evaluate_with`]): per atom the projected matrices, the operators of the exact
    /// remainder (empty where the atom keeps the linear one) and its energy.
    pub(crate) fn freeze_xc<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        d: &[DMatrix<Complex<R>>],
    ) -> Result<FrozenSpheres<R>> {
        let mut atoms = Vec::with_capacity(self.atoms.len());
        for atom in 0..self.atoms.len() {
            let p = self.projected(atom, d);
            let exact = self.exact::<R>(ctx, functional, atom)?;
            atoms.push(match exact {
                Some(built) => {
                    let (energy, operators) = built.evaluate(ctx, &p)?;
                    (p, operators, energy)
                }
                None => (p, Vec::new(), R::ZERO),
            });
        }
        Ok(FrozenSpheres { atoms })
    }

    /// The first and second change of atom `atom`'s operators at the projected spin matrices `p`
    /// along `delta` ([`AtomChange`]). With `xc_on` false the exchange-correlation stays at its
    /// ground-state operator (a Hartree-only kernel).
    pub(crate) fn atom_change<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        xc_on: bool,
        with_second: bool,
        atom: usize,
        p: &[DMatrix<R>; 2],
        delta: &[DMatrix<R>; 2],
        hessians: Option<&SphereHessians<R>>,
    ) -> Result<AtomChange<R>> {
        let species = &self.atoms[atom].species;
        let n = species.reference.nrows();
        if species.refusal().is_some() {
            return Ok(AtomChange {
                first: vec![DMatrix::zeros(n, n); 2],
                second: vec![DMatrix::zeros(n, n); 2],
            });
        }
        // The Hartree remainder is quadratic: its change is the operator of the charge change.
        let (_, operator) = species.hartree(&(&delta[0] + &delta[1]));
        let mut first = vec![operator; 2];
        let mut second = vec![DMatrix::<R>::zeros(n, n); 2];
        if xc_on {
            if let Some(built) = self.exact::<R>(ctx, functional, atom)? {
                // A first change alone at a ground state that is held: the Hessian is formed once.
                let (f, s) = match hessians {
                    Some(cache) if !with_second => {
                        let slot = &cache.atoms[atom];
                        if slot.get().is_none() {
                            let _ = slot.set(Some(built.hessian(ctx, p)?));
                        }
                        let hessian = slot.get().and_then(Option::as_ref).expect("set above");
                        (
                            built.first_from(hessian, delta),
                            [DMatrix::zeros(n, n), DMatrix::zeros(n, n)],
                        )
                    }
                    _ => built.series(ctx, p, delta, with_second)?,
                };
                for spin in 0..2 {
                    first[spin] += &f[spin];
                    second[spin] += &s[spin];
                }
            }
        }
        Ok(AtomChange { first, second })
    }

    /// The change of the spheres' Fock matrices (orthonormal frame, per spin) of the reference spin
    /// densities `d` under the spin density changes `delta`: the first order of the Hartree
    /// remainder and of the exchange-correlation, and, with `second`, the `t^2` coefficients of
    /// the operators along `delta` (half their second change).
    #[allow(clippy::type_complexity)]
    pub(crate) fn changes<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        xc_on: bool,
        with_second: bool,
        d: &[DMatrix<Complex<R>>; 2],
        delta: &[DMatrix<Complex<R>>; 2],
    ) -> Result<([Fock<R>; 2], [Fock<R>; 2])> {
        self.changes_with(ctx, functional, xc_on, with_second, d, delta, None)
    }

    /// [`Self::changes`] with the Hessians of the ground state `d` held in `hessians`, when the
    /// caller applies the first-order kernel to many `delta`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn changes_with<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        xc_on: bool,
        with_second: bool,
        d: &[DMatrix<Complex<R>>; 2],
        delta: &[DMatrix<Complex<R>>; 2],
        hessians: Option<&SphereHessians<R>>,
    ) -> Result<([Fock<R>; 2], [Fock<R>; 2])> {
        let shape = d[0].shape();
        let mut first = [
            Fock::<R>::zeros(shape.0, shape.1),
            Fock::<R>::zeros(shape.0, shape.1),
        ];
        let mut second = first.clone();
        for atom in 0..self.atoms.len() {
            let take = |x: &[DMatrix<Complex<R>>; 2]| -> [DMatrix<R>; 2] {
                std::array::from_fn(|s| self.project_real(atom, &x[s]))
            };
            let change = self.atom_change(
                ctx,
                functional,
                xc_on,
                with_second,
                atom,
                &take(d),
                &take(delta),
                hessians,
            )?;
            for s in 0..2 {
                self.add_fock(atom, &change.first[s], &mut first[s]);
                self.add_fock(atom, &change.second[s], &mut second[s]);
            }
        }
        Ok((first, second))
    }

    /// The Hartree and exchange-correlation remainders and operators of atom `atom` at the
    /// projected Pauli channels `p = [n, m_x, m_y, m_z]` of a spinor state: the Hartree is the
    /// charge's, the exchange-correlation the exact noncollinear sphere's
    /// ([`mandacaru_paw::onecenter_xc::SphereXc::evaluate_pauli`]) when the functional is
    /// covered. The operators are the four channels' (`dE/dP_c`, the Hartree one in the charge
    /// channel).
    pub(crate) fn atom_pauli<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        atom: usize,
        p: &[DMatrix<R>; 4],
    ) -> Result<(R, R, [DMatrix<R>; 4])> {
        let n = p[0].nrows();
        let mut operators: [DMatrix<R>; 4] = std::array::from_fn(|_| DMatrix::<R>::zeros(n, n));
        let species = &self.atoms[atom].species;
        if species.refusal().is_some() {
            return Ok((R::ZERO, R::ZERO, operators));
        }
        let mut xc = R::ZERO;
        // The Hartree is the charge channel's.
        let mut delta = p[0].clone();
        delta -= species.reference.map(R::constant);
        let (hartree, operator) = species.hartree(&delta);
        operators[0] = operator;
        if let Some(built) = self.exact::<R>(ctx, functional, atom)? {
            let (energy, ops) = built.evaluate_pauli(ctx, p)?;
            xc = energy;
            for (operator, local) in operators.iter_mut().zip(&ops) {
                *operator += local;
            }
        }
        Ok((hartree, xc, operators))
    }

    /// The first and second change of atom `atom`'s four Pauli-channel operators at the projected
    /// channels `p` along `delta` ([`AtomChange`] of four channels: the Hartree in the charge).
    #[allow(clippy::type_complexity)]
    pub(crate) fn atom_pauli_change<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        xc_on: bool,
        with_second: bool,
        atom: usize,
        p: &[DMatrix<R>; 4],
        delta: &[DMatrix<R>; 4],
    ) -> Result<([DMatrix<R>; 4], [DMatrix<R>; 4])> {
        let species = &self.atoms[atom].species;
        let n = species.reference.nrows();
        let mut first: [DMatrix<R>; 4] = std::array::from_fn(|_| DMatrix::<R>::zeros(n, n));
        let mut second = first.clone();
        if species.refusal().is_some() {
            return Ok((first, second));
        }
        first[0] = species.hartree(&delta[0]).1;
        if xc_on {
            if let Some(built) = self.exact::<R>(ctx, functional, atom)? {
                let (f, s) = built.pauli_series(ctx, p, delta, with_second)?;
                for c in 0..4 {
                    first[c] += &f[c];
                    second[c] += &s[c];
                }
            }
        }
        Ok((first, second))
    }

    /// The sphere energies and the `2m x 2m` Fock matrix (orthonormal frame) of the whole
    /// molecule at the spinor density `d` (`2m x 2m`, alpha block first).
    pub(crate) fn evaluate_spinor<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        d: &Fock<R>,
    ) -> Result<(R, R, Fock<R>)> {
        let m = d.nrows() / 2;
        let components: [Fock<R>; 4] =
            std::array::from_fn(|c| mandacaru_models::noncollinear::component(d, m, c));
        let (mut hartree, mut xc) = (R::ZERO, R::ZERO);
        let mut channels: Vec<Fock<R>> = vec![Fock::<R>::zeros(m, m); 4];
        if !self.is_live() {
            return Ok((hartree, xc, Fock::<R>::zeros(2 * m, 2 * m)));
        }
        for atom in 0..self.atoms.len() {
            let p: [DMatrix<R>; 4] =
                std::array::from_fn(|c| self.project_real(atom, &components[c]));
            let (h, x, operators) = self.atom_pauli(ctx, functional, atom, &p)?;
            hartree += h;
            xc += x;
            for (channel, operator) in channels.iter_mut().zip(&operators) {
                self.add_fock(atom, operator, channel);
            }
        }
        let mut fock = Fock::<R>::zeros(2 * m, 2 * m);
        mandacaru_models::noncollinear::assemble_into(&mut fock, &channels, m);
        Ok((hartree, xc, fock))
    }

    /// The change of the spinor spheres' `2m x 2m` Fock matrix of the density `d` along the
    /// Hermitian change `delta` (both `2m x 2m`, orthonormal frame), and the `t^2` coefficient of
    /// the operators along it (half the second change): the response kernel and the third-order
    /// term of the spinor excited-state Lagrangian.
    pub(crate) fn spinor_changes<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        xc_on: bool,
        with_second: bool,
        d: &Fock<R>,
        delta: &Fock<R>,
    ) -> Result<(Fock<R>, Fock<R>)> {
        let m = d.nrows() / 2;
        let channels = |x: &Fock<R>| -> [Fock<R>; 4] {
            std::array::from_fn(|c| mandacaru_models::noncollinear::component(x, m, c))
        };
        let (dc, xc) = (channels(d), channels(delta));
        let mut first: Vec<Fock<R>> = vec![Fock::<R>::zeros(m, m); 4];
        let mut second = first.clone();
        for atom in 0..self.atoms.len() {
            let p: [DMatrix<R>; 4] = std::array::from_fn(|c| self.project_real(atom, &dc[c]));
            let x: [DMatrix<R>; 4] = std::array::from_fn(|c| self.project_real(atom, &xc[c]));
            let (f, s) =
                self.atom_pauli_change(ctx, functional, xc_on, with_second, atom, &p, &x)?;
            for c in 0..4 {
                self.add_fock(atom, &f[c], &mut first[c]);
                self.add_fock(atom, &s[c], &mut second[c]);
            }
        }
        let (mut a, mut b) = (
            Fock::<R>::zeros(2 * m, 2 * m),
            Fock::<R>::zeros(2 * m, 2 * m),
        );
        mandacaru_models::noncollinear::assemble_into(&mut a, &first, m);
        mandacaru_models::noncollinear::assemble_into(&mut b, &second, m);
        Ok((a, b))
    }

    /// The first-change Fock matrix of [`Self::spinor_changes`] alone, the exchange-correlation
    /// part replaying the point function's tapes kept per atom in `tapes` (empty on the first
    /// call): a response applies the kernel to hundreds of changes of the one reference `d`, and
    /// the tapes depend on `d` only.
    pub(crate) fn spinor_first<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        d: &Fock<R>,
        delta: &Fock<R>,
        tapes: &mut Vec<Option<PauliTapes<R>>>,
    ) -> Result<Fock<R>> {
        let m = d.nrows() / 2;
        let channels = |x: &Fock<R>| -> [Fock<R>; 4] {
            std::array::from_fn(|c| mandacaru_models::noncollinear::component(x, m, c))
        };
        let (dc, xc) = (channels(d), channels(delta));
        tapes.resize_with(self.atoms.len(), || None);
        let mut first: Vec<Fock<R>> = vec![Fock::<R>::zeros(m, m); 4];
        for (atom, held) in tapes.iter_mut().enumerate() {
            let species = &self.atoms[atom].species;
            if species.refusal().is_some() {
                continue;
            }
            let p: [DMatrix<R>; 4] = std::array::from_fn(|c| self.project_real(atom, &dc[c]));
            let x: [DMatrix<R>; 4] = std::array::from_fn(|c| self.project_real(atom, &xc[c]));
            let mut operators: [DMatrix<R>; 4] =
                std::array::from_fn(|_| DMatrix::<R>::zeros(p[0].nrows(), p[0].ncols()));
            operators[0] = species.hartree(&x[0]).1;
            if let Some(built) = self.exact::<R>(ctx, functional, atom)? {
                let f = built.pauli_first(ctx, &p, &x, held)?;
                for c in 0..4 {
                    operators[c] += &f[c];
                }
            }
            for c in 0..4 {
                self.add_fock(atom, &operators[c], &mut first[c]);
            }
        }
        let mut out = Fock::<R>::zeros(2 * m, 2 * m);
        mandacaru_models::noncollinear::assemble_into(&mut out, &first, m);
        Ok(out)
    }

    /// The operators `O_s = dE/dP_s` of atom `atom` at the occupied orbitals' projections: what a
    /// force contracts with the derivative of the projections. `orbitals` is, per orbital, its
    /// spin, weight (the degeneracy included) and amplitudes `x = Q^T c` on the atom's projectors.
    pub(crate) fn atom_operators<R: MolecularReal>(
        &self,
        ctx: &Context,
        functional: &str,
        atom: usize,
        spins: usize,
        orbitals: &[(usize, R, &nalgebra::DVector<R>)],
    ) -> Result<Vec<DMatrix<R>>> {
        let n = self.atoms[atom].species.reference.nrows();
        let mut p = vec![DMatrix::<R>::zeros(n, n); spins];
        for (spin, weight, x) in orbitals {
            if *weight != R::ZERO {
                p[*spin] += *x * x.transpose() * *weight;
            }
        }
        Ok(self.atom(ctx, functional, atom, &p)?.operators)
    }
}

/// The spheres' exact Hartree and exchange-correlation remainders as an energy term
/// (`models::term`): the Hartree slot and the xc slot, the operator on the augmentation slot
/// (the projector-space operators). A molecule without the spheres adds nothing.
pub(crate) struct SphereTerm<'f, R = f64> {
    /// The frozen exchange-correlation of the Hartree kernel, when the grid's is frozen.
    pub(crate) frozen: Option<&'f FrozenSpheres<R>>,
}

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for SphereTerm<'_, R> {
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[DMatrix<Complex<R>>],
        _fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<DMatrix<Complex<R>>>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let Some(spheres) = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
        else {
            return Ok(());
        };
        let (hartree, xc, focks) =
            spheres.evaluate_with(&integrals.context, system.name, d, self.frozen)?;
        energies.add(EnergySlot::Hartree, hartree);
        energies.add(EnergySlot::Xc, xc);
        for (s, fock) in focks.into_iter().enumerate() {
            matrices.add(s, MatrixSlot::Augmentation, fock);
        }
        Ok(())
    }
}

impl<R: MolecularReal> crate::MolecularIntegrals<R> {
    /// The Hartree and exchange-correlation remainders (Hartree) of the spheres at the
    /// orthonormal-frame spin densities `d` (one per-spin matrix of a restricted state, or both
    /// spins): what a Kohn-Sham energy of `functional` carries beyond the datasets' linearized
    /// one-center terms. `None` for corrections without the spheres.
    pub fn sphere_remainders(
        &self,
        functional: &str,
        d: &[DMatrix<Complex<f64>>],
    ) -> Result<Option<(f64, f64)>> {
        let Some(spheres) = self.corrections.as_ref().and_then(|c| c.spheres.as_ref()) else {
            return Ok(None);
        };
        if d.is_empty() || d.len() > 2 || d.iter().any(|d| d.shape() != (self.m(), self.m())) {
            return Err(invalid(
                "the sphere remainders need one or two spin densities",
            ));
        }
        let (hartree, xc, _) = spheres.evaluate(&self.context, functional, d)?;
        Ok(Some((hartree, xc)))
    }

    /// [`Self::sphere_remainders`] of a spinor state: the Hartree of the charge and the
    /// exchange-correlation of the four Pauli channels at the `2m x 2m` orthonormal-frame density
    /// `d` (alpha block first).
    pub fn sphere_remainders_spinor(
        &self,
        functional: &str,
        d: &DMatrix<Complex<f64>>,
    ) -> Result<Option<(f64, f64)>> {
        let Some(spheres) = self.corrections.as_ref().and_then(|c| c.spheres.as_ref()) else {
            return Ok(None);
        };
        if d.shape() != (2 * self.m(), 2 * self.m()) {
            return Err(invalid(
                "the spinor sphere remainders need a 2m x 2m density",
            ));
        }
        let (hartree, xc, _) = spheres.evaluate_spinor(&self.context, functional, d)?;
        Ok(Some((hartree, xc)))
    }

    /// Why the spheres of a run of `functional` keep part of the datasets' linearization, `None`
    /// when the Hartree and the exchange-correlation are both exact.
    pub fn sphere_linearization(&self, functional: &str) -> Result<Option<String>> {
        match self.corrections.as_ref().and_then(|c| c.spheres.as_ref()) {
            Some(spheres) => spheres.xc_linearization(functional),
            None => Ok(Some(
                "the corrections carry no spheres: the one-center Hartree and exchange-correlation \
                 stay linearized at the reference atom"
                    .to_string(),
            )),
        }
    }
}
