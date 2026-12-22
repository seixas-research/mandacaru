//! The analytic stress of a plain-DFT PAW-LCAO crystal: the strain `eps` as one more
//! perturbation of the force engine's chain rule.
//!
//! # Derivation
//!
//! Mermin free energy with the Lowdin carry `C = S(eps)^{-1/2} y` (`y` and the occupations
//! fixed), at the converged, output-density, re-diagonalized state of [`gradient::Frozen`]:
//!
//! `dF/d eps_ab = sum_{s,k} deg w_k Re tr[D dh_ab - W dS_ab] + explicit_ab`,
//! `D = C f C^+`, `W = C f (eps - reference) C^+` (unshifted eigenvalues).
//!
//! `dh_ab` is the strain derivative of the one-electron operator with the potentials `v_i`, the
//! channel potentials `m_a` and the moments `q` held at their output values; `explicit_ab`
//! differentiates the energy functional at fixed `D`, `rho_i`, `q`. The matrix terms are the
//! force engine's algebra with a strain tangent instead of an atom displacement (rows are NOT
//! owner-masked: every function, projector and node moves; the matrices themselves are never
//! formed: each term is contracted with `D` or `W` first, along the strain directions below);
//! the derivatives are of the DISCRETIZED functional at the stress pins (node counts, ion
//! width, filter cutoff, lattice operations of the alias averages, integer triples of every
//! cutoff list, sphere rules).
//!
//! Convention: `x -> (1 + eps) x` on the lattice, the atoms and the grid nodes; `G -> (1 - eps^T) G`,
//! `d f(G) / d eps_ab = -G_a d_b f`, `d chi / d eps_ab = sum_T e^{ik.T} (d_a phi)(y) y_b`; `eps`
//! has nine independent entries, of which the stress needs the symmetric part averaged over the
//! point group of the mesh: the terms are contracted along an orthonormal basis of the invariant
//! symmetric tensors ([`directions`]: one direction for a cubic crystal, two for a hexagonal,
//! trigonal or tetragonal one, up to six), and `g` is rebuilt from those numbers.
//! [`Stress::sigma`] is `(g_ab + g_ba) / (2 Omega)` with `g_ab = dF/d eps_ab`, Hartree/Bohr^3
//! (`units.py` owns the eV/A^3 factor); the antisymmetric part exists only for the nine-entry
//! contraction of the tests ([`Directions::all_entries`]).
//!
//! # Terms (a [`Breakdown`] entry each, `g_ab` per entry)
//!
//! * [`pulay`]: S-1 overlap (`-W dS`), S-2 kinetic, S-3 local potential, S-4 short-range spheres,
//!   S-5 projections (through the engine's `Z`), S-6 a meta-GGA's kinetic-density operator
//!   (`v_tau` fixed at its nodes, no Jacobian of its own: X-1 holds the `dv` of `E_xc`).
//! * [`electrostatic`]: E-1 Hartree Jacobian, E-2 kernel, E-3 hats, E-4 ions, E-5 dense sums,
//!   E-6 short-range ion compensation, E-7 ion constants.
//! * [`xc`]: X-1 Jacobian, X-3 GGA spectral gradient, X-4 partial core, X-5 a meta-GGA's
//!   partial-core kinetic density, X-6 the rVV10 kernel's wave numbers (X-2, the xc potential
//!   through `rho_i`, is inside S-3, and the bands' `tau` is inside S-6).
//! * [`spin_orbit`]: SO-1, the spin-orbit union-projector term of a spinor crystal.
//! * [`hybrid`]: H-1..H-6, the explicit derivative of the screened exact exchange at
//!   fixed `D` of a scalar collinear or a spinor hybrid, entered through [`stress_hybrid`] (the
//!   semilocal terms are those above, with `W` from the bands of the hybrid Hamiltonian; a
//!   spinor adds SO-1 and the `2m` rows of the pair pass, and no term of its own).
//!
//! # The spinor frame
//!
//! A spinor request is presented in the DOUBLED frame of the force engine
//! ([`gradient::spinor`](super::gradient::spinor)): `Layout::m = 2M`, `p = 2P`, the overlap, the
//! kinetic and short-range matrices, the projections, `B_a`, `q` and `D_ion` as `I2 x (.)`, the local
//! term as the Pauli sum of the four channel tangents, `W` the `2M x 2M` one built with
//! `blockdiag(L, L)`. The contraction algebra of [`pulay`] is unchanged: `tr[D (I2 x dS)]` is the
//! spin trace, `tr[D pauli_sum(dV)] = sum_a tr[component_a(D) dV^a]`. The spin-orbit matrix is
//! not of that form (its projections stay in the scalar frame) and is contracted separately
//! (SO-1). The xc terms are the scalar ones on the arrays of the local eigenframe
//! (`n_up/dn = (n +- |m|)/2`): the pointwise rotation holds the node values fixed, and the
//! spectral gradient strain acts after it. The strain acts on space only (`T (x) I2`).
//!
//! [`stress`] raises `Unsupported` for hybrids (they go through [`stress_hybrid`]) and
//! more than two spin channels (the rVV10 forms of PBE and r2SCAN are differentiated: X-6); a
//! missing term would give a silently wrong stress, so a provider that cannot supply a term
//! raises, it never returns zero.
pub mod crystal;
pub mod directions;
pub mod electrostatic;
pub mod hybrid;
pub mod pulay;
pub mod spin_orbit;
pub mod xc;

pub use directions::{Direction, Directions};

use super::{
    gradient::{Frozen, Layout, Matrix, SpinOrbit, Term},
    invalid,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{Error, Real, Result};
use mandacaru_models as models;
use num_complex::Complex;

/// `[a][b]`: the derivative with respect to the strain entry `eps_ab`.
pub type Tensor<T> = [[T; 3]; 3];

/// The dense channel arrays differentiated (E-5, E-6): `U` (`channels x channels`), `u_ion`,
/// `linear` (per channel), and `E_ion`.
pub struct Dense<R: Real = f64> {
    pub u: Tensor<Matrix<R>>,
    pub u_ion: Tensor<Vec<Complex<R>>>,
    pub linear: Tensor<Vec<Complex<R>>>,
    pub e_ion: Tensor<R>,
}

/// A geometry provider for the strain: everything the stress needs that is not the converged
/// state. Every derivative method returns the derivative of the named quantity with respect to
/// `eps_ab` (energies, never a stress) at the pins of the module documentation.
/// A provider and its fields are `Sync`: the matrix terms produce their per-k-point derivatives on
/// k-point lanes, different k-points at once.
pub trait Strain<R: Real = f64>: Sync {
    /// The potentials, moments and output-density data (opaque to the engine).
    type Fields: Sync;

    fn layout(&self) -> &Layout;
    /// The calculation context whose `kpts` lanes the per-k-point strain derivatives run on
    /// ([`pulay::contract`]); `None` (the default) runs them on the calling thread. Either way
    /// every result is the same.
    fn context(&self) -> Option<&mandacaru_math::Context> {
        None
    }
    /// Forms, on the calling thread, the tables every k-point reads and none of them depends on
    /// (the projection and short-range sphere quadrature); [`pulay::contract`] calls it before the
    /// k-point lanes start, so the tables are not formed on one lane's thread while the others
    /// wait for it. The default has nothing to form.
    fn prepare(&self, _ranks: Ranks<'_>) -> Result<()> {
        Ok(())
    }
    /// The strain directions the matrix terms are contracted along, and how the numbers become
    /// the tensors of the [`Breakdown`] ([`Directions`]): the invariant symmetric basis of the
    /// operations of a symmetry-reduced mesh, the six symmetric tensors without operations.
    fn directions(&self) -> &Directions;
    /// The bytes one k-point lane holds while it forms the matrix terms of `terms` terms (the
    /// provider's working arrays; [`pulay::contract`] adds `C` and the `dC` of every direction).
    fn lane_bytes(&self, terms: usize) -> Result<usize>;
    /// The channel blocks `B_a` (`p x p`, strain independent).
    fn blocks(&self) -> &[Matrix<R>];
    /// `q` with `S = S_grid + C q C^+`.
    fn augmentation(&self) -> &Matrix<R>;
    /// `D_ion`.
    fn ion_operator(&self) -> &Matrix<R>;
    /// The cell volume (Bohr^3).
    fn volume(&self) -> f64;
    /// `C_k` (`m x p`).
    fn projection(&self, k: usize) -> Result<Matrix<R>>;
    /// `sum_ab E_ab dC_ab` (`m x p`) for each direction `E`, the quadrature spheres rigid about
    /// their atoms.
    fn projection_strain(&self, k: usize, directions: &[Direction]) -> Result<Vec<Matrix<R>>>;
    /// `Re tr[M_t dM_t(E)]` of every term `t` of `terms` for every spin channel and direction
    /// `E`, at k-point `k` with the potentials of `fields` held fixed: `[spin][term][direction]`.
    /// `M_t` is the energy-weighted density `W` of [`Term::Overlap`] and the density `D` of the
    /// others (`matrices[spin]`). [`Term::Overlap`] and [`Term::Kinetic`] carry the `tr(E)` of
    /// their `dv`; [`Term::Local`] and [`Term::KineticDensity`] do not (the node values `rho_i`
    /// stay fixed: the `dv` Jacobian of the charge is [`electrostatic`]'s E-1),
    /// [`Term::ShortRange`] is the sum over the spheres. The matrices `dM` are never formed: the
    /// provider contracts with `M` first.
    fn matrix_strain(
        &self,
        k: usize,
        fields: &Self::Fields,
        matrices: &[SpinMatrices<R>],
        terms: &[Term],
        directions: &[Direction],
    ) -> Result<Vec<Vec<Vec<R>>>>;
    /// The channel potentials `m_a`.
    fn moments<'a>(&self, fields: &'a Self::Fields) -> &'a [Complex<R>];
    /// E-1..E-4 at the output density of `fields` and the moments `q`.
    fn hartree(&self, fields: &Self::Fields, q: &[Complex<R>])
        -> Result<electrostatic::Hartree<R>>;
    /// E-5 and E-6.
    fn dense(&self) -> Result<Dense<R>>;
    /// E-7.
    fn constants(&self) -> Result<Tensor<R>>;
    /// X-1, X-3, X-4, X-5.
    fn xc(&self, fields: &Self::Fields) -> Result<xc::Terms<R>>;

    /// The spin-orbit operator `B` of a spinor crystal ([`SpinOrbit`]). A provider without
    /// spin-orbit data raises `Unsupported` (never an empty operator).
    fn spin_orbit(&self) -> Result<&SpinOrbit<R>> {
        Err(no_spin_orbit())
    }
    /// `C^SO_k` (`m x p_so`): the projections of the Bloch sums on the spin-orbit union
    /// projectors, in the scalar frame.
    fn spin_orbit_projection(&self, _k: usize) -> Result<Matrix<R>> {
        Err(no_spin_orbit())
    }
    /// `sum_ab E_ab dC^SO_ab` (`m x p_so`) per direction, the quadrature spheres rigid about
    /// their atoms.
    fn spin_orbit_strain(&self, _k: usize, _directions: &[Direction]) -> Result<Vec<Matrix<R>>> {
        Err(no_spin_orbit())
    }
}

fn no_spin_orbit() -> Error {
    Error::Unsupported("this strain provider carries no spin-orbit projectors".into())
}

/// The density `D` and the energy-weighted density `W` of one spin channel at one k-point, as the
/// contraction of the matrix terms reads them.
pub struct SpinMatrices<R: Real = f64> {
    pub density: Matrix<R>,
    pub weighted: Matrix<R>,
}

/// `dF/d eps_ab` term by term, so a caller can report, gate or damage one term.
#[derive(Clone, Debug, PartialEq)]
pub struct Breakdown {
    pub overlap: Tensor<f64>,
    pub kinetic: Tensor<f64>,
    pub local: Tensor<f64>,
    pub short_range: Tensor<f64>,
    pub projection: Tensor<f64>,
    pub hartree: Tensor<f64>,
    pub kernel: Tensor<f64>,
    pub hats: Tensor<f64>,
    pub ions: Tensor<f64>,
    pub dense: Tensor<f64>,
    pub linear: Tensor<f64>,
    pub constants: Tensor<f64>,
    pub xc_jacobian: Tensor<f64>,
    pub xc_gradient: Tensor<f64>,
    pub xc_core: Tensor<f64>,
    /// S-6, zero for a functional without `tau`.
    pub kinetic_density: Tensor<f64>,
    /// X-5, zero for a functional without `tau`.
    pub xc_core_kinetic: Tensor<f64>,
    /// X-6, the rVV10 kernel's wave numbers, zero for a functional without rVV10.
    pub xc_nonlocal: Tensor<f64>,
    /// SO-1, zero for a scalar crystal.
    pub spin_orbit: Tensor<f64>,
    /// H-1..H-6, the explicit derivative of the screened exact exchange at fixed `D`: the
    /// sum of `exchange_parts`, zero for a semilocal crystal.
    pub exchange: Tensor<f64>,
    /// The terms of `exchange`, `None` for a semilocal crystal.
    pub exchange_parts: Option<hybrid::Terms>,
}

impl Breakdown {
    pub fn terms(&self) -> [(&'static str, &Tensor<f64>); 20] {
        [
            ("overlap", &self.overlap),
            ("kinetic", &self.kinetic),
            ("local", &self.local),
            ("short_range", &self.short_range),
            ("projection", &self.projection),
            ("hartree", &self.hartree),
            ("kernel", &self.kernel),
            ("hats", &self.hats),
            ("ions", &self.ions),
            ("dense", &self.dense),
            ("linear", &self.linear),
            ("constants", &self.constants),
            ("xc_jacobian", &self.xc_jacobian),
            ("xc_gradient", &self.xc_gradient),
            ("xc_core", &self.xc_core),
            ("spin_orbit", &self.spin_orbit),
            ("exchange", &self.exchange),
            ("kinetic_density", &self.kinetic_density),
            ("xc_core_kinetic", &self.xc_core_kinetic),
            ("xc_nonlocal", &self.xc_nonlocal),
        ]
    }

    /// `g_ab = dF/d eps_ab`, the sum of every term.
    pub fn gradient(&self) -> Tensor<f64> {
        self.gradient_in::<f64>()
    }

    /// [`Self::gradient`] summed in the scalar `R`: each term (every value an exact number of
    /// `R` for a crystal of that scalar, carried as `f64`) is added in `R`, in the same order, so
    /// a float32 total carries no float64 accumulation. At `f64` it is [`Self::gradient`].
    pub fn gradient_in<R: Real>(&self) -> Tensor<R> {
        let mut total = [[R::ZERO; 3]; 3];
        for (_, term) in self.terms() {
            for a in 0..3 {
                for b in 0..3 {
                    total[a][b] += R::constant(term[a][b]);
                }
            }
        }
        total
    }
}

/// The stress of a converged crystal.
#[derive(Clone, Debug)]
pub struct Stress<R = f64> {
    pub breakdown: Breakdown,
    /// `g_ab = dF/d eps_ab` (Hartree). For the invariant contraction it is the symmetric part
    /// averaged over the point group (the part `sigma` is made of); for
    /// [`Directions::all_entries`] it is the unsymmetrized `g_ab` (averaged over the group).
    pub gradient: Tensor<R>,
    /// The cell volume (Bohr^3).
    pub volume: f64,
    /// `sigma_ab = (g_ab + g_ba) / (2 Omega)` (Hartree/Bohr^3).
    pub sigma: Tensor<R>,
    /// `(g_ab - g_ba) / 2` (Hartree): the torque diagnostic, only for [`Directions::all_entries`]
    /// (it vanishes up to the grid floor for a non-magnetic state with complete (atom, l, m)
    /// shells). `None` otherwise: the symmetric contraction does not see it, and a zero would
    /// read as "no torque".
    pub antisymmetric: Option<Tensor<R>>,
}

impl<R: Real> Stress<R> {
    /// The stress of `breakdown`, summed and divided by the volume in the scalar `R` (the volume
    /// is geometry, rounded once into it).
    fn new(breakdown: Breakdown, volume: f64, all_entries: bool) -> Self {
        let gradient = breakdown.gradient_in::<R>();
        let (half, cell) = (R::constant(0.5), R::constant(volume));
        let sigma = std::array::from_fn(|a| {
            std::array::from_fn(|b| half * (gradient[a][b] + gradient[b][a]) / cell)
        });
        let antisymmetric = all_entries.then(|| {
            std::array::from_fn(|a| {
                std::array::from_fn(|b| half * (gradient[a][b] - gradient[b][a]))
            })
        });
        Self {
            breakdown,
            gradient,
            volume,
            sigma,
            antisymmetric,
        }
    }

    /// `-tr(sigma) / 3`.
    pub fn pressure(&self) -> R {
        -(self.sigma[0][0] + self.sigma[1][1] + self.sigma[2][2]) / R::constant(3.)
    }

    /// The stress as the `f64` numbers an outside report holds (a Python array, a JSON number):
    /// every entry is an exact number of `R`, widened here and nowhere inside the calculation.
    pub fn reported(&self) -> Stress<f64> {
        let wide = |t: &Tensor<R>| -> Tensor<f64> { t.map(|row| row.map(R::report)) };
        Stress {
            breakdown: self.breakdown.clone(),
            gradient: wide(&self.gradient),
            volume: self.volume,
            sigma: wide(&self.sigma),
            antisymmetric: self.antisymmetric.as_ref().map(wide),
        }
    }
}

/// Raises for everything this module does not differentiate yet. A hybrid functional is refused
/// here: its exchange terms enter through [`stress_hybrid`].
pub fn check_request(layout: &Layout) -> Result<()> {
    check(layout, false)
}

/// The request of [`stress_hybrid`]: a hybrid (scalar collinear or spinor), and the refusals of
/// [`check_request`] otherwise.
pub fn check_hybrid_request(layout: &Layout) -> Result<()> {
    check(layout, true)
}

fn check(layout: &Layout, hybrid: bool) -> Result<()> {
    let refuse = |what: &str| {
        Err(Error::Unsupported(format!(
            "the analytic crystal stress is not available for {what}"
        )))
    };
    let request = &layout.request;
    let definition = models::functional(&request.functional)?;
    if definition.screened_exchange.is_some() != hybrid {
        return refuse(if hybrid {
            "a functional without screened exact exchange through the hybrid entry"
        } else {
            "a hybrid functional through the semilocal entry (its exchange terms enter through stress_hybrid)"
        });
    }
    crate::scope::check_request(request, crate::scope::Derivative::Stress)?;
    if layout.spins != 1 && layout.spins != 2 {
        return refuse("a crystal with more than two spin channels");
    }
    Ok(())
}

fn validate<R: Real, S: Strain<R>>(s: &S, frozen: &Frozen<S::Fields, R>) -> Result<()> {
    let l = s.layout();
    let fine = l.degeneracy > 0.0
        && l.degeneracy.is_finite()
        && l.reference.is_finite()
        && l.weights.iter().all(|w| w.is_finite())
        && l.row_owner.len() == l.m
        && l.projector_owner.len() == l.p
        && s.volume() > 0.
        && s.augmentation().shape() == (l.p, l.p)
        && s.ion_operator().shape() == (l.p, l.p)
        && s.blocks().iter().all(|b| b.shape() == (l.p, l.p))
        && frozen.q.len() == s.blocks().len();
    if !fine {
        return Err(invalid("crystal stress: inconsistent layout"));
    }
    let bands = &frozen.state.bands;
    if bands.len() != l.spins || bands.iter().any(|b| b.len() != l.weights.len()) {
        return Err(invalid(
            "crystal stress: one set of bands per spin and k-point",
        ));
    }
    let consistent = bands.iter().flatten().all(|b| {
        let nb = b.coefficients.ncols();
        b.coefficients.nrows() == l.m
            && b.eigenvalues.len() == nb
            && b.occupations.len() == nb
            && b.eigenvalues.iter().all(|x| x.is_finite())
            && b.occupations.iter().all(|f| f.is_finite() && *f >= R::ZERO)
    });
    if !consistent {
        return Err(invalid("crystal stress: inconsistent bands"));
    }
    if let Some(o) = &frozen.hubbard {
        if o.len() != l.spins || o.iter().any(|m| m.shape() != (l.p, l.p)) {
            return Err(invalid("crystal stress: one p x p +U operator per spin"));
        }
    }
    Ok(())
}

/// The stress of a consistent frozen state (no re-diagonalization): refuses what is not
/// differentiated, contracts every term.
pub fn stress<R: Real, S: Strain<R>>(s: &S, frozen: &Frozen<S::Fields, R>) -> Result<Stress<R>> {
    stress_on(s, Ranks::whole(), frozen)
}

/// [`stress`] with the k-points split across `ranks`.
pub(crate) fn stress_on<R: Real, S: Strain<R>>(
    s: &S,
    ranks: Ranks<'_>,
    frozen: &Frozen<S::Fields, R>,
) -> Result<Stress<R>> {
    check_request(s.layout())?;
    validate::<R, S>(s, frozen)?;
    Ok(Stress::new(
        contract_on(s, ranks, frozen)?,
        s.volume(),
        s.directions().is_all_entries(),
    ))
}

/// The stress of a scalar collinear HYBRID crystal: every semilocal term of [`contract`]
/// (with `W` built from the bands of the hybrid Hamiltonian, which is the frozen state's job)
/// plus the explicit derivative of the screened exact exchange, [`hybrid::exchange_terms`].
pub fn stress_hybrid<R: Real, S: Strain<R>>(
    s: &S,
    frozen: &Frozen<S::Fields, R>,
    exchange: hybrid::Terms,
) -> Result<Stress<R>> {
    check_hybrid_request(s.layout())?;
    validate::<R, S>(s, frozen)?;
    let mut breakdown = contract(s, frozen)?;
    breakdown.exchange = exchange.total_in::<R>().map(|row| row.map(R::report));
    breakdown.exchange_parts = Some(exchange);
    Ok(Stress::new(
        breakdown,
        s.volume(),
        s.directions().is_all_entries(),
    ))
}

/// The term-by-term contraction on a consistent frozen state.
pub fn contract<R: Real, S: Strain<R>>(s: &S, frozen: &Frozen<S::Fields, R>) -> Result<Breakdown> {
    contract_on(s, Ranks::whole(), frozen)
}

/// [`contract`] with the k-points split across `ranks` ([`pulay::contract_on`]).
pub(crate) fn contract_on<R: Real, S: Strain<R>>(
    s: &S,
    ranks: Ranks<'_>,
    frozen: &Frozen<S::Fields, R>,
) -> Result<Breakdown> {
    validate::<R, S>(s, frozen)?;
    // The term loop of the strain derivative (`derivative_terms`).
    crate::derivative_terms::stress(s, ranks, frozen)
}
