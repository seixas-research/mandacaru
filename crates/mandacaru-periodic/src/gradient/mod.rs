//! The plain-DFT force engine: the contraction algebra of the crystal force, generic over
//! [`Derivatives`], the one trait a geometry provider implements (the Rust setup, later; a toy
//! with analytic `C(X)`, `S(X)` today).
//!
//! # Derivation
//!
//! Mermin free energy, orthonormality carried by the Lowdin frame (`C = lowdin y`, `y` fixed):
//!
//! `dF/dtau_X = sum_{s,k} deg w_k Re tr[D dH_X|frozen - W dS_X] + explicit_X`,
//! `D = C f C^+`, `W = C f (eps - reference) C^+` with the UNSHIFTED eigenvalues.
//!
//! * *Matrix terms* (basis function `mu` on atom `A` moves rigidly): the overlap (P1), the
//!   kinetic operator (P2), the local potential (P3) and the short-range spheres (P4) each
//!   enter as `dM_X = P_X G + G^+ P_X` with `G` the derivative with respect to the center of the
//!   ROW function and `P_X = diag(own_X rows)`, so `tr[D dM_X] = 2 Re sum_{mu in X} (G D)_{mumu}`.
//! * *Projections* (P5): `C_{mu p} = <chi_mu|p_p>` depends on the pair only, so
//!   `dC_X = P_X G_C - G_C Q_X` (`Q_X = diag(own_X projector columns)`), entering `C q C^+` in `S`
//!   and `C (D_ion + sum_a m_a B_a) C^+` in `H`. The +U operator `O_s` is added to `D_ion` at
//!   exactly these two sites (the [`Hubbard`] hook); nothing else changes.
//! * *Explicit terms*: E1 structure factors of the hats, E2 `ion(G)` (potential term and dense
//!   `E_ion`), E3 dense `U`, `U_ion`, `linear`, E4 the ion constants, E5 the partial core
//!   against the xc potential.
//!
//! Two traps of the solver are the engine's to close ([`state::freeze`]): the potentials and the
//! +U operator are those of the OUTPUT density, and `W` takes eigenvalues with the reference
//! removed.
//!
//! # Hybrid functionals
//!
//! The exact exchange `E_x[D; R] = -(a/2) sum_k w_k tr(D_k K_k[D])` is quadratic in the density
//! matrix, so at fixed `D` its derivative is the explicit terms of [`super::hybrid_gradient`]
//! (the phase of the compensation shapes, the basis functions of the grid pair, bra and ket, and
//! the response `Z` of the compensation moments and of the one-center terms to the projections).
//! The provider returns them through [`Derivatives::exchange_gradient`]; [`contract`] adds them as
//! four terms of the [`Breakdown`], the response `Z` chained to the atoms with the same ownership
//! identity as the projection term (its weights are inside `Z`, so it never joins the engine's
//! own `z`). The Hamiltonian the bands are diagonalized with is `H_semilocal - a K[D_out]`: `K` is
//! Hamiltonian-like, so `W` takes the eigenvalues of THAT `H` and the matrix terms above are the
//! semilocal ones. A provider that does not implement the hook raises; it never returns a zero.
//!
//! # Spin polarization
//!
//! A collinear unrestricted crystal (`Layout::spins = 2`, degeneracy 1) is the same contraction
//! with one density matrix `D_s` and one energy-weighted `W_s` per spin channel, a common Fermi
//! level and the Mermin occupations of the whole mesh. What is spin-resolved: the local-potential
//! term (`D_s` against the potential `v_ee + v_xc,s` of ITS spin: [`Derivatives::cross`] takes the
//! spin), the projection terms (`H_C C^+ D_s - q C^+ W_s`, summed over spins). What is spin-summed:
//! the compensation moments `q` and the hats, the ions, the dense lattice sums (the electrostatic
//! energy sees the total charge). The partial core is split in halves between the spin densities
//! (`rho_s + core/2` in the functional), so `dE_xc/d core = (v_up + v_dn) / 2`: the provider keeps
//! that ONE spin-averaged array, not two, because nothing else reads the spin resolution of `v_xc`
//! in the explicit terms (a core differentiated against `v_up` alone is wrong by the half
//! difference of the two potentials, and no sum rule catches it). For a hybrid the exact exchange
//! acts within a spin, `K_s[D_s]`, and the spheres' spin-scaling remainder enters through the
//! one-center operators of each spin, which depend on both projected densities.
//!
//! # Conventions
//!
//! Atomic units; derivatives and the [`Breakdown`] are `dE/dtau` (the force is the negative);
//! every contraction is per spin channel times `Layout::degeneracy`. The collinear
//! scalar-relativistic case (restricted or collinear spin-polarized) and the spinor (spin-orbit)
//! case are supported for LDA, PBE, r2SCAN, their rVV10 forms and HSE06 at either precision (a
//! spinor hybrid only for the time-reversal-symmetric crystal
//! [`Crystal`](crate::Crystal) can build). Derivative data are requested one k-point at a time and dropped after use.
//!
//! # The spinor frame (the contract of a spinor provider)
//!
//! A spinor request is presented in the DOUBLED frame ([`spinor`]): `Layout::m` is `2M` (spin
//! major, the `alpha` block first), `row_owner` repeats the owners per spin, the bands carry `2M`
//! rows, and the scalar operators and projections are `I2 x (.)`, so the scalar terms contract
//! `D_alpha,alpha + D_beta,beta` and `W_alpha,alpha + W_beta,beta` with no change of the
//! algebra. The local potential is the Pauli sum `sum_a sigma_a x G^a` of the four channel
//! derivatives (one channel for a time-reversal crystal). The spin-orbit matrix is not of that
//! form: its projections stay in the scalar frame (`M x P_so`), reached through
//! [`Derivatives::spin_orbit_projection`], and [`SpinOrbit::add_k`] contracts them with the
//! full `2M x 2M` density of the frozen state, once per k-point, in [`pulay::contract`]
//! (`Breakdown::spin_orbit_rows` / `spin_orbit_columns`). A provider without spin-orbit data
//! raises `Unsupported`, never a zero term. [`gradient`] differentiates the spinor of every
//! supported functional, with the +U operator of the [`Hubbard`] hook included (a hybrid with +U
//! that this table leaves out raises with its cause). The exact-exchange response of
//! a spinor is in the scalar frame of one spin block ([`exchange`]).
pub mod core;
pub mod electrostatic;
pub mod exchange;
pub mod hellmann_feynman;
pub mod pulay;
pub mod scf;
pub mod spin_orbit;
pub mod spinor;
pub mod state;

use super::{hybrid_gradient, invalid, point_group::PointGroup};
use mandacaru_communications::Ranks;
use mandacaru_math::{product, Context, Error, Level, Real, Reservation, Result, C64};
use mandacaru_models as models;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::ops::Range;

pub use spin_orbit::SpinOrbit;
pub(crate) use state::freeze_on;
pub use state::{freeze, Bands, Frozen, OrthonormalHubbard, State};

/// A complex matrix at the scalar `R` the state-dependent part of the engine runs in (float64 by
/// default: every caller that names no scalar is the float64 engine).
pub type Matrix<R = f64> = DMatrix<Complex<R>>;

/// A float64 table value as `R`, rounded once: the way the geometry tables, built in float64,
/// enter a calculation in `R`.
pub fn complex_at<R: Real>(z: C64) -> Complex<R> {
    Complex::new(R::constant(z.re), R::constant(z.im))
}

/// [`complex_at`] for a matrix.
pub fn matrix_at<R: Real>(m: &Matrix) -> Matrix<R> {
    m.map(complex_at::<R>)
}

/// The sum of `values` from negative zero, as `Iterator::sum` of `f64` adds them: a float64 sum is the
/// same bits through it.
pub fn ordered_sum<R: Real>(values: impl Iterator<Item = R>) -> R {
    values.fold(-R::ZERO, |sum, x| sum + x)
}

/// What the caller asked for, as far as the engine can refuse it.
#[derive(Clone, Debug)]
pub struct Request {
    pub functional: String,
    pub spinor: bool,
}

/// Sizes, ownership and conventions of the crystal behind a [`Derivatives`].
#[derive(Clone, Debug)]
pub struct Layout {
    pub atoms: usize,
    /// Basis functions and projectors.
    pub m: usize,
    pub p: usize,
    pub spins: usize,
    /// 2 for a restricted run (one spin channel standing for both), 1 otherwise.
    pub degeneracy: f64,
    /// The k-point weights.
    pub weights: Vec<f64>,
    /// The atom each basis function (projector) belongs to.
    pub row_owner: Vec<usize>,
    pub projector_owner: Vec<usize>,
    /// The constant the solver adds to the eigenvalues it returns.
    pub reference: f64,
    pub request: Request,
}

/// The matrix terms whose derivative is a row-center cross matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    /// P1: the grid overlap (the sphere part enters through `C q C^+`).
    Overlap,
    /// P2: the alias-averaged kinetic operator.
    Kinetic,
    /// P3: the grid local potential of the output density.
    Local,
    /// P4: the short-range spheres.
    ShortRange,
    /// P6: a meta-GGA's `T = 1/2 <grad chi | v_tau | grad chi>`. Not in [`Term::ALL`]: the engine
    /// asks for it only when the functional needs `tau` ([`Term::of`]).
    KineticDensity,
}

impl Term {
    pub const ALL: [Term; 4] = [Term::Overlap, Term::Kinetic, Term::Local, Term::ShortRange];

    /// The matrix terms of `functional`: [`Term::ALL`], plus [`Term::KineticDensity`] for a
    /// meta-GGA.
    pub fn of(functional: &str) -> Result<Vec<Term>> {
        let mut terms = Term::ALL.to_vec();
        if models::functional(functional)?.requires_tau {
            terms.push(Term::KineticDensity);
        }
        Ok(terms)
    }
}

/// The derivative of the dense channel arrays with respect to one coordinate of one atom.
pub struct Dense<R: Real = f64> {
    /// `dU`, `channels x channels`.
    pub u: Matrix<R>,
    pub uion: Vec<Complex<R>>,
    pub linear: Vec<Complex<R>>,
}

/// A geometry provider: everything the force needs that is not the converged state.
///
/// Derivative methods return the derivative of the named quantity with respect to
/// `tau_atom^axis` (the energy derivative, never a force).
///
/// The engine produces the per-k-point derivative data of [`pulay::contract`] and
/// [`exchange::contract`] on the k-point lanes of the provider's [`Derivatives::context`], so a
/// provider and its fields are `Sync`, and a per-k-point method may run for different k-points
/// at once (on different threads).
pub trait Derivatives<R: Real = f64>: Sync {
    /// The potentials and moments of the output density (opaque to the engine).
    type Fields: Sync;

    fn layout(&self) -> &Layout;
    /// The calculation context whose `kpts` lanes the per-k-point work runs on; `None` (the
    /// default) runs it on the calling thread. Either way every result is the same.
    fn context(&self) -> Option<&Context> {
        None
    }
    /// Forms, on the calling thread, the tables every k-point reads and none of them depends on
    /// (the projection and short-range sphere quadrature, read for every k-point at once). The
    /// engine calls it before the k-point lanes start: a table first asked for inside a lane is
    /// formed on that lane's thread while the other lanes wait for it, and its kernels cannot
    /// use the context's workers. On a group of ranks the tables are formed by every rank
    /// together (each a block of the chunks of the quadrature, the others' blocks received), so
    /// every rank calls it at the same point, before any k-point reads a table (the freezing of
    /// the state does, ahead of the moments). The default has nothing to form.
    fn prepare(&self, _ranks: Ranks<'_>) -> Result<()> {
        Ok(())
    }
    /// The channel blocks `B_a` (`p x p`, position independent).
    fn blocks(&self) -> &[Matrix<R>];
    /// `q` with `S = S_grid + C q C^+`.
    fn augmentation(&self) -> &Matrix<R>;
    /// `D_ion`, the position-independent part of the projector operator of `H`.
    fn ion_operator(&self) -> &Matrix<R>;
    /// `C_k` (`m x p`).
    fn projection(&self, k: usize) -> Result<Matrix<R>>;
    /// `G_C^a(k)`: the derivative of `C_k` with respect to the center of the ROW function.
    fn projection_gradient(&self, k: usize) -> Result<[Matrix<R>; 3]>;
    /// The row-center derivative of one matrix term for `spin` at k-point `k`, per axis (`m x m`).
    fn cross(
        &self,
        spin: usize,
        k: usize,
        term: Term,
        fields: &Self::Fields,
    ) -> Result<[Matrix<R>; 3]>;
    /// P4's third center. The short-range matrix of the sphere about atom `A` moves with `A`
    /// itself; by translation invariance of the sphere rule that equals moving EVERY function
    /// the opposite way with the sphere fixed. A provider whose short-range term has such
    /// spheres returns, per sphere atom `A` (one entry per atom, in atom order), the row-center
    /// derivative `G_A` of THAT sphere's matrix over all rows; the engine charges
    /// `-2 Re sum_mu (G_A D)_{mumu}` to `A`, while the rows' own share stays in
    /// [`Term::ShortRange`] (the sum over the spheres). A term made of pair functions alone
    /// (the toy) has no third center and returns none.
    fn sphere_cross(
        &self,
        spin: usize,
        k: usize,
        fields: &Self::Fields,
    ) -> Result<Vec<[Matrix<R>; 3]>>;

    /// Potentials and channel potentials `m_a` built from the density of `state` (and its `q`).
    fn fields(&self, state: &State<R>, q: &[Complex<R>]) -> Result<Self::Fields>;
    fn moments<'a>(&self, fields: &'a Self::Fields) -> &'a [Complex<R>];
    /// Diagonalizes `H_k` for `spin` with these fields, plus the +U operator when there is one.
    /// The eigenvalues are returned as the solver returns them (shifted by the reference).
    fn bands(
        &self,
        spin: usize,
        k: usize,
        fields: &Self::Fields,
        hubbard: Option<&Matrix<R>>,
    ) -> Result<Bands<R>>;

    /// E1: `<K rho | d hat_a>` per channel (`rho` the output density).
    fn hat_overlap(
        &self,
        fields: &Self::Fields,
        atom: usize,
        axis: usize,
    ) -> Result<Vec<Complex<R>>>;
    /// E2: `<K rho | d ion>`.
    fn ion_overlap(&self, fields: &Self::Fields, atom: usize, axis: usize) -> Result<R>;
    /// E2: the derivative of the dense `E_ion`.
    fn ion_energy(&self, atom: usize, axis: usize) -> Result<R>;
    /// E3.
    fn dense(&self, atom: usize, axis: usize) -> Result<Dense<R>>;
    /// E4: the derivative of the ion constants.
    fn constant(&self, atom: usize, axis: usize) -> Result<R>;
    /// E5: `<v_xc | d rho_core>`.
    fn core_overlap(&self, fields: &Self::Fields, atom: usize, axis: usize) -> Result<R>;
    /// E6, a meta-GGA only: `<v_tau | d tau_core>`, the partial core's kinetic density moving
    /// with its atom. A provider that does not implement it raises; it never returns a zero.
    fn core_kinetic_overlap(
        &self,
        _fields: &Self::Fields,
        _atom: usize,
        _axis: usize,
    ) -> Result<R> {
        Err(Error::Unsupported(
            "this geometry provider has no meta-GGA core kinetic-density term".into(),
        ))
    }

    /// The spin-orbit operator `B` of a spinor crystal with the owners of the basis functions and of
    /// the union projectors ([`SpinOrbit`]). A provider without spin-orbit data raises
    /// `Unsupported` (never an empty operator).
    fn spin_orbit(&self) -> Result<&SpinOrbit<R>> {
        Err(no_spin_orbit())
    }
    /// `C^SO_k` (`m x p_so`): the projections of the Bloch sums on the spin-orbit union
    /// projectors, in the scalar frame (`m` basis functions, not `2m`).
    fn spin_orbit_projection(&self, _k: usize) -> Result<Matrix<R>> {
        Err(no_spin_orbit())
    }
    /// `G^SO_k`: the derivative of `C^SO_k` with respect to the center of the ROW function.
    fn spin_orbit_projection_gradient(&self, _k: usize) -> Result<[Matrix<R>; 3]> {
        Err(no_spin_orbit())
    }

    /// The space-group operations the k mesh was reduced with: the engine averages every
    /// term of the [`Breakdown`] over them. `None`: the mesh is whole (or reduced by time reversal
    /// alone), nothing to average.
    fn point_group(&self) -> Option<&PointGroup> {
        None
    }

    /// Replaces the channel moments `q` of the k-sum over the irreducible mesh by their average
    /// over the symmetry operations of the mesh (`qsym` of the SCF crystal), as the SCF does before
    /// it builds a potential from them. The default leaves them (a whole mesh). A provider whose
    /// symmetrization does not fit the moments it is handed raises: a length that disagrees is a
    /// different crystal, never a silent no-op.
    fn symmetrize_moments(&self, _q: &mut [Complex<R>]) -> Result<()> {
        Ok(())
    }

    /// The explicit terms of the exact-exchange derivative at the FIXED occupied states of
    /// `state` ([`hybrid_gradient::explicit`] with the basis functions moving): required, with
    /// [`Gradient::functions`](hybrid_gradient::Gradient::functions) present, for a hybrid
    /// request. A provider without the screened exchange raises `Unsupported` (never an empty
    /// term).
    fn exchange_gradient(&self, _state: &State<R>) -> Result<hybrid_gradient::Gradient<R>> {
        Err(Error::Unsupported(
            "this geometry provider carries no screened exact exchange".into(),
        ))
    }

    /// The +U hook of this geometry provider, `None` when the provider carries no active DFT+U.
    fn hubbard(&self) -> Option<&dyn Hubbard<R>> {
        None
    }

    /// [`Derivatives::fields`] and the re-diagonalized bands of the k-points this rank owns, for
    /// a crystal split across `ranks` (`state` holds the bands of those points, empty ones for
    /// the others). A provider that does not split its k-points raises on a group of ranks.
    fn fields_on(
        &self,
        ranks: Ranks<'_>,
        state: &State<R>,
        q: &[Complex<R>],
    ) -> Result<Self::Fields> {
        if !ranks.is_whole() {
            return Err(Error::Unsupported(
                "this geometry provider does not split its k-points across ranks".into(),
            ));
        }
        self.fields(state, q)
    }
}

fn no_spin_orbit() -> Error {
    Error::Unsupported("this geometry provider carries no spin-orbit projectors".into())
}

/// The +U hook: the operator `O_s = W V W^T` (`p x p`, one per spin channel, the complete
/// `V = V_Hub - V_dc`) of the density of `state`.
pub trait Hubbard<R: Real = f64> {
    fn operators(&self, state: &State<R>) -> Result<Vec<Matrix<R>>>;
    /// [`Hubbard::operators`] of a crystal whose k-points are split across `ranks`: `state` holds
    /// the bands of the points this rank owns. The hook of a crystal that has no rank-aware form
    /// raises on a group.
    fn operators_on(&self, ranks: Ranks<'_>, state: &State<R>) -> Result<Vec<Matrix<R>>> {
        if !ranks.is_whole() {
            return Err(Error::Unsupported(
                "the force of a DFT+U crystal does not split its k-points across ranks".into(),
            ));
        }
        self.operators(state)
    }
    /// Per-(spin, k) orthonormal-projector +U derivative terms, when `projector == Orthonormal`.
    /// `input` provides the frozen potentials `V(n_out)`; `bands_state` provides the re-diagonalized
    /// bands `D_k`.
    fn orthonormal(
        &self,
        _input: &State<R>,
        _bands_state: &State<R>,
    ) -> Result<Option<OrthonormalHubbard<R>>> {
        Ok(None)
    }
}

/// `dE/dtau` per atom, term by term, so a caller can report, gate or damage one term.
#[derive(Clone, Debug, PartialEq)]
pub struct Breakdown {
    pub overlap: Vec<[f64; 3]>,
    pub kinetic: Vec<[f64; 3]>,
    pub local: Vec<[f64; 3]>,
    pub short_range: Vec<[f64; 3]>,
    /// P5, the basis functions moving.
    pub projection_rows: Vec<[f64; 3]>,
    /// P5, the projectors moving.
    pub projection_columns: Vec<[f64; 3]>,
    pub hats: Vec<[f64; 3]>,
    pub ion: Vec<[f64; 3]>,
    pub dense: Vec<[f64; 3]>,
    pub constants: Vec<[f64; 3]>,
    pub core: Vec<[f64; 3]>,
    /// P6, a meta-GGA's `1/2 <grad chi | v_tau | grad chi>`, the basis functions moving.
    pub kinetic_density: Vec<[f64; 3]>,
    /// E6, a meta-GGA's partial-core kinetic density moving.
    pub core_kinetic: Vec<[f64; 3]>,
    /// The spin-orbit union-projector term, the basis functions moving (spinor requests only).
    pub spin_orbit_rows: Vec<[f64; 3]>,
    /// The same, the union projectors moving.
    pub spin_orbit_columns: Vec<[f64; 3]>,
    /// Hybrids only: the phase of the compensation shapes of the exact exchange.
    pub exchange_phase: Vec<[f64; 3]>,
    /// The basis functions of the exchange pair density moving, bra and ket slots together.
    pub exchange_functions: Vec<[f64; 3]>,
    /// The projection response of the exact exchange, the basis functions moving.
    pub exchange_rows: Vec<[f64; 3]>,
    /// The same, the projectors moving.
    pub exchange_columns: Vec<[f64; 3]>,
}

impl Breakdown {
    pub fn terms(&self) -> [(&'static str, &Vec<[f64; 3]>); 19] {
        [
            ("overlap", &self.overlap),
            ("kinetic", &self.kinetic),
            ("local", &self.local),
            ("short_range", &self.short_range),
            ("projection_rows", &self.projection_rows),
            ("projection_columns", &self.projection_columns),
            ("hats", &self.hats),
            ("ion", &self.ion),
            ("dense", &self.dense),
            ("constants", &self.constants),
            ("core", &self.core),
            ("kinetic_density", &self.kinetic_density),
            ("core_kinetic", &self.core_kinetic),
            ("spin_orbit_rows", &self.spin_orbit_rows),
            ("spin_orbit_columns", &self.spin_orbit_columns),
            ("exchange_phase", &self.exchange_phase),
            ("exchange_functions", &self.exchange_functions),
            ("exchange_rows", &self.exchange_rows),
            ("exchange_columns", &self.exchange_columns),
        ]
    }

    fn terms_mut(&mut self) -> [&mut Vec<[f64; 3]>; 19] {
        [
            &mut self.overlap,
            &mut self.kinetic,
            &mut self.local,
            &mut self.short_range,
            &mut self.projection_rows,
            &mut self.projection_columns,
            &mut self.hats,
            &mut self.ion,
            &mut self.dense,
            &mut self.constants,
            &mut self.core,
            &mut self.kinetic_density,
            &mut self.core_kinetic,
            &mut self.spin_orbit_rows,
            &mut self.spin_orbit_columns,
            &mut self.exchange_phase,
            &mut self.exchange_functions,
            &mut self.exchange_rows,
            &mut self.exchange_columns,
        ]
    }

    /// Replaces every term by its average over the operations of `group`: the k-sum of a
    /// symmetry-reduced mesh visited one point per star, the full mesh's is the group average.
    pub fn symmetrize(&mut self, group: &PointGroup) {
        for term in self.terms_mut() {
            if !term.is_empty() {
                group.vectors(term);
            }
        }
    }

    /// `dE/dtau` per atom.
    pub fn gradient(&self) -> Vec<[f64; 3]> {
        let mut total = vec![[0.0; 3]; self.overlap.len()];
        for (_, term) in self.terms() {
            for (sum, x) in total.iter_mut().zip(term) {
                for a in 0..3 {
                    sum[a] += x[a];
                }
            }
        }
        total
    }

    /// [`Self::gradient`] summed in the scalar `R`: each term (every value an exact number of
    /// `R` for a crystal of that scalar, reported as `f64`) is added in `R`, in the same order,
    /// so a float32 total carries no float64 accumulation. At `f64` it is [`Self::gradient`].
    pub fn gradient_in<R: Real>(&self) -> Vec<[R; 3]> {
        let mut total = vec![[R::ZERO; 3]; self.overlap.len()];
        for (_, term) in self.terms() {
            for (sum, x) in total.iter_mut().zip(term) {
                for a in 0..3 {
                    sum[a] += R::constant(x[a]);
                }
            }
        }
        total
    }

    /// The force `-dE/dtau` per atom.
    pub fn forces(&self) -> Vec<[f64; 3]> {
        self.gradient().iter().map(|g| g.map(|x| -x)).collect()
    }

    /// [`Self::forces`] summed in the scalar `R` ([`Self::gradient_in`]).
    pub fn forces_in<R: Real>(&self) -> Vec<[R; 3]> {
        self.gradient_in::<R>()
            .into_iter()
            .map(|g| g.map(|x| -x))
            .collect()
    }
}

/// Whether the functional of `request` carries screened exact exchange.
pub(crate) fn is_hybrid(request: &Request) -> Result<bool> {
    Ok(models::functional(&request.functional)?
        .screened_exchange
        .is_some())
}

pub(super) fn validate<R: Real, D: Derivatives<R>>(d: &D) -> Result<()> {
    let l = d.layout();
    let fine = l.degeneracy > 0.0
        && l.degeneracy.is_finite()
        && l.reference.is_finite()
        && l.weights.iter().all(|w| w.is_finite())
        && l.row_owner.len() == l.m
        && l.projector_owner.len() == l.p
        && l.row_owner
            .iter()
            .chain(&l.projector_owner)
            .all(|&x| x < l.atoms)
        && d.augmentation().shape() == (l.p, l.p)
        && d.ion_operator().shape() == (l.p, l.p)
        && d.blocks().iter().all(|b| b.shape() == (l.p, l.p));
    if !fine {
        return Err(invalid("crystal gradient: inconsistent layout"));
    }
    Ok(())
}

/// The force engine: the output-density state, the contraction, the explicit terms.
pub fn gradient<R: Real, D: Derivatives<R>>(
    d: &D,
    input: &State<R>,
    hubbard: Option<&dyn Hubbard<R>>,
) -> Result<Breakdown> {
    crate::scope::check_request(&d.layout().request, crate::scope::Derivative::Force)?;
    validate::<R, D>(d)?;
    let hubbard = hubbard.or_else(|| d.hubbard());
    contract(d, &freeze(d, input, hubbard)?)
}

/// The contraction algebra on a consistent frozen state (no re-diagonalization).
pub fn contract<R: Real, D: Derivatives<R>>(
    d: &D,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Breakdown> {
    contract_on(d, Ranks::whole(), frozen)
}

/// [`contract`] with the k-points split across `ranks`: each rank contracts the points it owns,
/// and the running sums of the matrix terms pass from rank to rank in rank order, so that every
/// addition happens in the order of the points, as on one process.
pub(crate) fn contract_on<R: Real, D: Derivatives<R>>(
    d: &D,
    ranks: Ranks<'_>,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Breakdown> {
    validate::<R, D>(d)?;
    frozen.state.check(d)?;
    // The term loop of the force (`derivative_terms`): the shared passes once, each term's pieces.
    let mut breakdown = crate::derivative_terms::forces(d, ranks, frozen)?;
    if let Some(group) = d.point_group() {
        breakdown.symmetrize(group);
    }
    Ok(breakdown)
}

/// The k-points `0..nk` in windows of the `kpts` lanes of `ctx`: `produce(k)` runs for the
/// points of a window at once (on the calling thread without a context), then `consume(k, data)`
/// for each of them in k order, on the calling thread. A force or stress term produces the
/// derivative data of one point (its expensive part) and consumes it in the order of the serial
/// loop, so the sums are the same, bit for bit, on every layout; at most one window of data is
/// held. `per_lane` is what one point's data holds: lanes that do not fit in the free budget are
/// refused, naming the largest `kpts` that does.
pub(crate) fn kpoint_windows<T: Send>(
    ctx: Option<&Context>,
    nk: usize,
    per_lane: usize,
    produce: impl Fn(usize) -> Result<T> + Sync,
    consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    kpoint_windows_range(ctx, 0..nk, per_lane, produce, consume)
}

/// [`kpoint_windows`] over the points `points` only.
pub(crate) fn kpoint_windows_range<T: Send>(
    ctx: Option<&Context>,
    points: Range<usize>,
    per_lane: usize,
    produce: impl Fn(usize) -> Result<T> + Sync,
    mut consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let mut lanes = ctx
        .map_or(1, |ctx| ctx.lanes(Level::Kpts, points.len()))
        .max(1);
    if let Some(ctx) = ctx {
        lanes = ctx.fit_lanes(Level::Kpts, lanes, per_lane)?;
    }
    let mut units = vec![(); lanes];
    for first in points.clone().step_by(lanes) {
        let count = lanes.min(points.end - first);
        let window = match ctx {
            Some(ctx) => ctx.map_tasks(Level::Kpts, &mut units[..count], count, |_, i| {
                produce(first + i)
            })?,
            None => (first..first + count)
                .map(&produce)
                .collect::<Result<Vec<_>>>()?,
        };
        for (i, data) in window.into_iter().enumerate() {
            consume(first + i, data)?;
        }
    }
    Ok(())
}

/// A running sum a fold over the k-points passes from rank to rank: its numbers, in a fixed
/// order and length.
pub(crate) trait Accumulator {
    /// How many numbers [`Accumulator::pack`] writes.
    fn numbers(&self) -> usize;
    fn pack(&self, into: &mut Vec<f64>);
    fn unpack(&mut self, from: &[f64]) -> Result<()>;
}

/// [`kpoint_windows`] over the points `points` this rank owns, with the running sum `sum` that
/// `consume` adds to. On one process this is [`kpoint_windows`]. On a group of ranks every rank
/// forms the derivative data of its own points at once, on its lanes, then the ranks take their
/// turn in rank order: a rank receives the sum of the points before its own, adds its points in
/// order, and passes the sum on, so every addition happens in the order of the serial loop and
/// every rank ends with the whole sum. The first rank streams its points in windows; the others
/// hold the data of all their points until their turn, each point's `held(&data)` bytes reserved
/// from their own context as it is kept (the figure of the data itself, not an estimate of it).
pub(crate) fn kpoint_fold<T: Send, A: Accumulator>(
    ranks: Ranks<'_>,
    ctx: Option<&Context>,
    points: Range<usize>,
    per_lane: usize,
    (produce, held): (impl Fn(usize) -> Result<T> + Sync, impl Fn(&T) -> usize),
    sum: &mut A,
    mut consume: impl FnMut(&mut A, usize, T) -> Result<()>,
) -> Result<()> {
    if ranks.is_whole() {
        return kpoint_windows_range(ctx, points, per_lane, produce, |k, data| {
            consume(sum, k, data)
        });
    }
    let first = ranks.rank() == 0;
    let mut ahead: Vec<T> = Vec::new();
    let mut kept: Vec<Reservation> = Vec::new();
    if !first {
        kpoint_windows_range(ctx, points.clone(), per_lane, &produce, |_, data| {
            if let Some(ctx) = ctx {
                kept.push(ctx.reserve(held(&data))?);
            }
            ahead.push(data);
            Ok(())
        })?;
    }
    // The running sum, packed for the hand-over, and the copy the work packs back into.
    let _payload = ranks.hold(2 * sum.numbers())?;
    let mut numbers = Vec::new();
    sum.pack(&mut numbers);
    ranks.fold(&mut numbers, &mut |numbers| {
        sum.unpack(numbers)?;
        if first {
            kpoint_windows_range(ctx, points.clone(), per_lane, &produce, |k, data| {
                consume(sum, k, data)
            })?;
        } else {
            for (k, data) in points.clone().zip(ahead.drain(..)) {
                consume(sum, k, data)?;
            }
        }
        let mut packed = Vec::with_capacity(numbers.len());
        sum.pack(&mut packed);
        if packed.len() != numbers.len() {
            return Err(invalid("a running sum changed length during a fold"));
        }
        numbers.copy_from_slice(&packed);
        Ok(())
    })?;
    sum.unpack(&numbers)
}

/// The bytes of `count` complex `rows x columns` matrices, for a [`kpoint_windows`] estimate.
pub(crate) fn matrix_bytes(count: usize, rows: usize, columns: usize) -> Result<usize> {
    product(&[count, rows, columns, 16])
}
