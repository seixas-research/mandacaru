//! The two-component linear response of a spinor PAW-LCAO molecule:
//! Tamm-Dancoff and Casida excitations of a reference whose orbitals are complex spinors (a
//! spin-orbit dataset, or noncollinear moments). The kernel is the noncollinear semilocal one
//! ([`NoncollinearKernel`]: LDA, PBE, PBE+rVV10 and the semilocal part of HSE06) with, for a
//! screened hybrid, the exchange of the four spin blocks on the screened pair factors and the
//! spheres' polarization kernel (at a Kramers-unpolarized reference), or, for two-component
//! Hartree-Fock (`ghf` without a functional), the Coulomb and exchange of the SCF's own pair
//! factors. r2SCAN takes the kernel of its four-branch lift ([`SpinorMetaKernel`])
//! on the kinetic channels and product-rule gradients of the change.
//!
//! The response is over the complex amplitudes `k` (occupied x empty) of the Hermitian change
//! `dD(k) = sum_ia k_ia |a><i| + conj(k_ia) |i><a|`. With `G(k)_ia = <a| F1[dD(k)] |i>` (the
//! first-order Fock of that change: Hartree of the charge, the compensation pairs and the
//! kernel of the four Pauli channels), the operators of Casida's paired problem are real-linear
//! maps of `k` (the coupling `B` acts on `conj(k)`):
//!
//! ```text
//! (A + B) k = Delta k + G(k),      (A - B) k = Delta k - i G(i k),
//! ```
//!
//! and the Tamm-Dancoff `A` is their half sum. For real orbitals and a density-only kernel the
//! second is `Delta k` (an imaginary antisymmetric change has no density); with spinors it is not:
//! the magnetization is odd under time reversal. Each acts on `k` as a real vector `(Re k, Im k)`,
//! so the solvers are the real ones; every root then comes twice (`(P, Q)` and `(i Q, i P)`,
//! the same state), and the complex amplitudes are a basis over C of each group of equal roots.
//!
//! Atomic units: Hartree.
use super::{
    invalid, properties, response::view, Approximation, Channel, Excitations, Operator, Request,
    Spin, Transition,
};
use crate::atom_centered::{
    kernel::SpinorXcKernel, nonlocal_kernel::NonlocalResponse, spinor_meta::SpinorMetaXc,
};
use crate::real::MolecularReal;
use crate::{
    multipoles::gradient_integrals, multipoles::position_integrals, spinor_dft, MeanField,
    MolecularIntegrals,
};
use mandacaru_math::{fft::Poisson, linalg::eigen, linalg::real_eigen};
use mandacaru_math::{product, Buffer, Result};
use mandacaru_models::realtime::Kernel;
use mandacaru_models::{
    noncollinear, noncollinear_xc::SpinorMetaKernel, xc_kernel::NoncollinearKernel,
};
use nalgebra::{DMatrix, RealField};
use num_complex::Complex;

pub mod atomic_gradient;
pub(in crate::excitations) mod blocks;
pub mod gradient;

const BLOCK: usize = 2048;

type Matrix<R> = DMatrix<Complex<R>>;

/// What one spinor state reports, read from its amplitudes ([`spinor_excitations`]).
struct Described<R: MolecularReal> {
    oscillator: R,
    velocity_oscillator: R,
    transitions: Vec<Transition<R>>,
    nto_weights: Vec<R>,
    dipole: [Complex<R>; 3],
    velocity: [Complex<R>; 3],
    plus: DMatrix<Complex<R>>,
    minus: DMatrix<Complex<R>>,
}

/// The complex part of the excitations of a spinor reference ([`Excitations::spinor`]).
///
/// A state is `s = (X, Y)` with `c s = (c X, conj(c) Y)` (the partner `(i Q, i P)` of a real root
/// `(P, Q)` is `i s`); the states of each group of equal roots are orthonormal in
/// `h(s, s') = sum conj(X) X' - sum Y conj(Y')`, so every sum over a group is basis-free. The
/// phase of each state is a convention.
pub struct Spinors<R: MolecularReal = f64> {
    /// `mu_n = <0| r |n> = sum <i|r|a> X_ia + conj(<i|r|a> Y_ia)`, e Bohr.
    pub transition_dipoles: Vec<[Complex<R>; 3]>,
    /// `p_n = <0| grad |n> = sum <i|grad|a> X_ia - conj(<i|grad|a> Y_ia)` (Bohr^-1).
    pub transition_velocities: Vec<[Complex<R>; 3]>,
    /// `X + Y` and `X - Y` of each state (occupied x empty spinors; Tamm-Dancoff: `X`).
    pub plus: Vec<DMatrix<Complex<R>>>,
    pub minus: Vec<DMatrix<Complex<R>>>,
    /// The spinors (columns, ascending) over the nonorthogonal atomic basis, spin-up block first.
    pub atomic_orbitals: DMatrix<Complex<R>>,
}

impl<R: MolecularReal> Spinors<R> {
    fn state(&self, root: usize) -> Result<(&DMatrix<Complex<R>>, &DMatrix<Complex<R>>)> {
        match (self.plus.get(root), self.minus.get(root)) {
            (Some(plus), Some(minus)) => Ok((plus, minus)),
            _ => Err(invalid("excitation root out of range")),
        }
    }
    /// The transition density matrix of state `root` over the nonorthogonal atomic basis
    /// (`2m x 2m`, spin-up block first): `P = sum_ia X_ia |a><i| + conj(Y_ia) |i><a|` of the spinors
    /// `|p> = sum_mu A_mu,p |mu>`, so that `sum_mu,nu P_(mu s),(nu s') chi_mu chi_nu` is the
    /// spin-resolved transition density `<0| psi+_s' psi_s |n>` and its Pauli components
    /// ([`noncollinear::component`]) are the charge and the magnetization transition densities.
    /// One matrix gives both moments: `tr(P O)` is `<0|r|n>` for the position integrals `O` (the `Y`
    /// term enters with `+conj`) and `<0|grad|n>` for the gradient integrals (`-conj`, the operator
    /// being antihermitian).
    pub fn transition_density_matrix(&self, root: usize) -> Result<DMatrix<Complex<R>>> {
        let (plus, minus) = self.state(root)?;
        let (o, v) = plus.shape();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let (x, y) = ((plus + minus) * half, (plus - minus) * half);
        let (occupied, empty) = (
            self.atomic_orbitals.columns(0, o),
            self.atomic_orbitals.columns(o, v),
        );
        Ok(empty * x.transpose() * occupied.adjoint() + occupied * y.conjugate() * empty.adjoint())
    }
    /// The natural transition orbitals of state `root`: weights (descending, summing to one) and
    /// the hole and particle spinors over the nonorthogonal atomic basis (`2m x o` columns),
    /// from the singular values of `X + Y` (`X + Y = U S W^+`, hole `sum_i conj(U_ik) |i>`,
    /// particle `sum_a conj(W_ak) |a>`, so that `sum_ia (X + Y)_ia |a><i| = sum_k s_k |p_k><h_k|`).
    /// Each pair carries one phase, fixed so that the hole's largest atomic coefficient is real
    /// and positive.
    pub fn natural_transition_orbitals(
        &self,
        root: usize,
    ) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
        let (t, _) = self.state(root)?;
        let (o, v) = t.shape();
        let (values, u) = eigen(t * t.adjoint())?;
        let positive = |x: R| RealField::max(x, R::ZERO);
        let total: R = values.iter().map(|&x| positive(x)).sum();
        if !(total > R::ZERO) {
            return Err(invalid("an excitation amplitude vanishes"));
        }
        let (occupied, empty) = (
            self.atomic_orbitals.columns(0, o),
            self.atomic_orbitals.columns(o, v),
        );
        let rows = self.atomic_orbitals.nrows();
        let mut weights = Vec::with_capacity(o);
        let mut holes = DMatrix::zeros(rows, o);
        let mut particles = DMatrix::zeros(rows, o);
        for (column, k) in (0..o).rev().enumerate() {
            let sigma = positive(values[k]).sqrt();
            weights.push(positive(values[k]) / total);
            let uk = u.column(k).map(|z| z.conj());
            let mut hole = occupied * &uk;
            let mut particle = if sigma > R::constant(1e-12) {
                empty * (t.transpose() * &uk) / Complex::new(sigma, R::ZERO)
            } else {
                nalgebra::DVector::zeros(rows)
            };
            let pivot = (0..rows)
                .max_by(|&a, &b| modulus(hole[a]).total_order(modulus(hole[b])))
                .unwrap_or(0);
            if modulus(hole[pivot]) > R::ZERO {
                let phase = hole[pivot].conj() / Complex::new(modulus(hole[pivot]), R::ZERO);
                hole *= phase;
                particle *= phase;
            }
            holes.set_column(column, &hole);
            particles.set_column(column, &particle);
        }
        Ok((weights, holes, particles))
    }
}

/// `|z|` (`hypot(re, im)`, as `Complex::norm` takes it).
fn modulus<R: MolecularReal>(z: Complex<R>) -> R {
    z.re.hyp(z.im)
}

/// A threshold of the spinor response in the real type `R`: `wide` at float64, `narrow` at
/// float32 (a quantity that is round-off at float64 sits near `1e-7` of its scale at float32).
pub(super) fn per_type<R: MolecularReal>(wide: f64, narrow: f64) -> R {
    R::constant(if R::TOLERANCE_UNIT > R::ZERO {
        narrow
    } else {
        wide
    })
}

/// The paired operators of a spinor reference, on `(Re k, Im k)`.
pub struct Spinor<'a, R: MolecularReal = f64> {
    integrals: &'a MolecularIntegrals<R>,
    /// The finer engine of a meta-GGA's transition densities ([`Self::transition`]; `None`: the
    /// SCF's).
    fine: Option<std::sync::Arc<crate::atom_centered::Engine<R>>>,
    m: usize,
    o: usize,
    v: usize,
    energies: Vec<R>,
    orbitals: DMatrix<Complex<R>>,
    delta: Vec<R>,
    /// The kernel of the four Pauli channels (`None` for two-component Hartree-Fock and for a
    /// meta-GGA).
    kernel: Option<NoncollinearKernel<R>>,
    /// The same kernel on the points of an atom-centered engine (LDA and GGA), which the
    /// first-order Fock reads instead of the uniform grid's.
    engine_kernel: Option<crate::atom_centered::kernel::SpinorXcKernel<R>>,
    /// The meta-GGA's kernel on the engine's points (r2SCAN without the nonlocal correlation).
    engine_meta: Option<crate::atom_centered::spinor_meta::SpinorMetaXc<R>>,
    /// The response of the rVV10 nonlocal correlation of the charge density (its coarse rule).
    pub(crate) engine_nonlocal: Option<(
        f64,
        crate::atom_centered::nonlocal_kernel::NonlocalResponse<R>,
    )>,
    /// A meta-GGA's kernel of the twenty quantities, its orbital gradients, and its paramagnetic
    /// spin-current weights.
    meta: Option<SpinorMeta<R>>,
    /// The exact exchange of a Hartree-Fock or screened-hybrid reference.
    exchange: Option<Exchange<R>>,
    /// The isolated Poisson solver for the Hartree change (`None` for pure Hartree-Fock, which
    /// skips the grid).
    poisson: Option<std::cell::RefCell<Poisson<R>>>,
    /// The orthonormal atomic functions on the grid, `[function][point]`.
    samples: Buffer<R>,
    /// Whether the molecule carries a spin-orbit term.
    spin_orbit: bool,
    /// The spin-rotation zero modes ([`spin_rotations`]), empty with spin-orbit coupling.
    rotations: Vec<Vec<R>>,
    /// Whether `i` maps the zero modes onto themselves (one spin flips, as in a one-electron
    /// reference): then they are the zero modes of `A - B` and of `A` too.
    closed: bool,
    /// The value the zero modes are lifted to (Hartree): [`ROTATION_SHIFT`] at float64,
    /// [`ROTATION_SHIFT_FLOAT32`] times the largest orbital-energy difference at float32.
    shift: R,
    /// The reference the spheres' exact remainders are differentiated at (the functional's name
    /// and the `2m x 2m` density, orthonormal frame); `None` without the remainders.
    spheres: Option<(String, DMatrix<Complex<R>>)>,
    /// The spheres' point-function tapes at the reference, per atom, kept by the first application
    /// of the kernel and replayed by the others.
    sphere_tapes: std::cell::RefCell<Vec<Option<mandacaru_paw::onecenter_xc::PauliTapes<R>>>>,
}

/// The spinor spheres' operators of every atom: the four Pauli channels, in the atom's projector
/// layout.
pub(crate) type SphereChannels<R> = Vec<[DMatrix<R>; 4]>;

/// `sum_i c_i ops_i` of spinor sphere operators.
pub(crate) fn combine_channels<R: MolecularReal>(
    terms: &[(R, &SphereChannels<R>)],
) -> SphereChannels<R> {
    let (_, first) = terms[0];
    let mut out: SphereChannels<R> = first
        .iter()
        .map(|a| std::array::from_fn(|c| DMatrix::zeros(a[c].nrows(), a[c].ncols())))
        .collect();
    for (weight, ops) in terms {
        for (o, p) in out.iter_mut().zip(ops.iter()) {
            for c in 0..4 {
                o[c] += &p[c] * *weight;
            }
        }
    }
    out
}

/// A spinor meta-GGA's linear-response state: its 20x20 four-branch kernel (plus optional rVV10),
/// orbital gradients for the SCF-consistent contractions and the paramagnetic spin-current term,
/// and the ground-state Pauli fields (`4 n`) and kinetic potentials (`4 n`) for
/// [`noncollinear::current_tau_shift`] and [`noncollinear::current_tau_derivatives`].
struct SpinorMeta<R: MolecularReal = f64> {
    kernel: SpinorMetaKernel<R>,
    grad_samples: Buffer<R>,
    fields: Buffer<R>,
    v_tau: Buffer<R>,
}

/// The exact exchange of a spinor reference, on the pair factors of its SCF's exchange.
enum Exchange<R: MolecularReal = f64> {
    /// Two-component Hartree-Fock: the Coulomb and exchange terms of the SCF's own pair factors
    /// are the whole first-order Fock (there is no grid).
    HartreeFock(std::sync::Arc<crate::integrals::Eri<R>>),
    /// A screened hybrid: `-fraction` of the short-range exchange of the four spin blocks of the
    /// change on the screened factors, and, on PAW-LCAO, the spheres' polarization kernel of the
    /// short-range semilocal exchange the hybrid replaces.
    Screened {
        eri: std::sync::Arc<crate::integrals::Eri<R>>,
        fraction: R,
        spheres: Option<Box<ScreenedSpheres<R>>>,
    },
}

/// The spheres of a screened hybrid at a PAW-LCAO reference: the reference's Pauli components
/// (`m x m`, orthonormal frame) and the kernel of the polarization there.
struct ScreenedSpheres<R: MolecularReal> {
    ground: [DMatrix<R>; 4],
    kernel: SphereResponse<R>,
    terms: crate::paw::SpinTerms,
}

enum SphereResponse<R: MolecularReal> {
    /// A Kramers-unpolarized reference: the collinear kernel along each magnetization axis.
    Unpolarized(crate::paw::SphereKernels<R>),
    /// A magnetized reference: the kernel of the noncollinear functional of the four channels.
    Vector(crate::paw::VectorSphereKernels<R>),
}

/// `-a sum_st |s><t| (x) K[x_st]` (`2m x 2m`) on the pair factors `eri`, and with `coulomb` the
/// Coulomb term `J[x_uu + x_dd]` of the charge on both spin diagonals: the exchange of the four
/// spin blocks of a Hermitian change `x`, the spin-flip blocks included.
fn pair_terms<R: MolecularReal>(
    eri: &crate::integrals::Eri<R>,
    m: usize,
    x: &DMatrix<Complex<R>>,
    fraction: R,
    coulomb: bool,
) -> DMatrix<Complex<R>> {
    use crate::scf::jk;
    let mut out = DMatrix::zeros(2 * m, 2 * m);
    if coulomb {
        let charge = noncollinear::component(x, m, 0);
        let (j, _) = jk(eri, m, &charge);
        noncollinear::assemble_into(&mut out, &[j], m);
    }
    for s in 0..2 {
        for t in 0..2 {
            let block = x.view((s * m, t * m), (m, m)).into_owned();
            let (_, k) = jk(eri, m, &block);
            let mut view = out.view_mut((s * m, t * m), (m, m));
            view -= k * Complex::new(fraction, R::ZERO);
        }
    }
    out
}

/// Where [`Spinor`] puts its spin-rotation zero modes at float64 (Hartree): far above every
/// excitation, so the lowest roots and the Z-vector see only the complement.
const ROTATION_SHIFT: f64 = 1e3;

/// Where [`Spinor`] puts the zero modes at float32, in units of the largest orbital-energy
/// difference: above the excitations still, but near enough that the rounding of the shifted
/// operator's product (the shift times float32 epsilon) stays below the Davidson tolerance, which
/// is scaled by that difference (`excitations::solve`). At [`ROTATION_SHIFT`] a float32 H2+
/// Casida solve stalled at a residual of 6.3 (the paired product sees the shift squared).
const ROTATION_SHIFT_FLOAT32: f64 = 4.;

/// The real column `(Re k, Im k)` (row-major) of the amplitudes `k` (occupied x empty).
fn real_column<R: MolecularReal>(k: &DMatrix<Complex<R>>) -> Vec<R> {
    let (o, v) = (k.nrows(), k.ncols());
    let size = o * v;
    let mut out = vec![R::ZERO; 2 * size];
    for i in 0..o {
        for a in 0..v {
            out[i * v + a] = k[(i, a)].re;
            out[size + i * v + a] = k[(i, a)].im;
        }
    }
    out
}

/// The global spin rotations `i sigma_a` of the reference (`sigma_a` on the spin blocks of the
/// orthonormal frame) as orthonormal occupied-empty columns of the real embedding: the change of
/// the spinors that turns every spin together. A rotation that leaves the reference unchanged (each
/// rotation of a Kramers-unpolarized one, the one about a collinear axis) has no occupied-empty
/// part and is dropped. Without spin-orbit coupling these are zero modes of `A + B`, and `i` turns
/// them into those of `A - B` (the Goldstone modes of the spin axis, at `omega = 0`): they change
/// the reference, not its state, so [`Spinor`] solves on their complement and lifts them to
/// `Spinor::shift`.
fn spin_rotations<R: MolecularReal>(
    m: usize,
    o: usize,
    orbitals: &DMatrix<Complex<R>>,
) -> Vec<Vec<R>> {
    let v = 2 * m - o;
    let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
    let mut modes: Vec<Vec<R>> = vec![];
    for axis in 0..3 {
        let mut column = real_column(&(cv.adjoint() * spin_turn::<R>(m, axis) * co).transpose());
        let size = (column.iter().map(|&x| x * x).sum::<R>()).sqrt();
        project(&modes, &mut column);
        let norm = column.iter().map(|&x| x * x).sum::<R>().sqrt();
        if norm > per_type::<R>(1e-6, 1e-3) * RealField::max(size, R::ONE) {
            column.iter_mut().for_each(|x| *x /= norm);
            modes.push(column);
        }
    }
    modes
}

/// `i sigma_a` on the spin blocks of the orthonormal frame (`2m x 2m`), `axis` = x, y, z.
pub(super) fn spin_turn<R: MolecularReal>(m: usize, axis: usize) -> DMatrix<Complex<R>> {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let (one, i) = (Complex::new(R::ONE, R::ZERO), Complex::<R>::i());
    let (up, down, flip) = match axis {
        0 => (zero, zero, [i, i]),
        1 => (zero, zero, [one, -one]),
        _ => (i, -i, [zero; 2]),
    };
    let mut k = DMatrix::zeros(2 * m, 2 * m);
    for p in 0..m {
        k[(p, p)] = up;
        k[(m + p, m + p)] = down;
        k[(p, m + p)] = flip[0];
        k[(m + p, p)] = flip[1];
    }
    k
}

/// Removes the share of `x` along the orthonormal `modes`.
pub(super) fn project<R: MolecularReal>(modes: &[Vec<R>], x: &mut [R]) {
    for n in modes {
        let c: R = n.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        x.iter_mut().zip(n).for_each(|(y, &a)| *y -= c * a);
    }
}

/// The Hartree and exchange-correlation change of the Fock matrix (`2m x 2m`, orthonormal frame)
/// of an all-electron reference under the Hermitian change `x`, on the engine's points: the charge
/// channel's Hartree matrix, the second derivative of the noncollinear point function (semilocal
/// or meta-GGA; none freezes it) and the nonlocal correlation.
pub(super) fn engine_change<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    kernel: Option<&SpinorXcKernel<R>>,
    meta: Option<&SpinorMetaXc<R>>,
    nonlocal: Option<&NonlocalResponse<R>>,
    x: &DMatrix<Complex<R>>,
) -> Result<DMatrix<Complex<R>>> {
    let engine = integrals
        .atomic
        .as_deref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    engine_change_on(engine, integrals, kernel, meta, nonlocal, x)
}

/// [`engine_change`] integrated on `engine` (the one `kernel` and `meta` were formed on).
fn engine_change_on<R: MolecularReal>(
    engine: &crate::atom_centered::Engine<R>,
    integrals: &MolecularIntegrals<R>,
    kernel: Option<&SpinorXcKernel<R>>,
    meta: Option<&SpinorMetaXc<R>>,
    nonlocal: Option<&NonlocalResponse<R>>,
    x: &DMatrix<Complex<R>>,
) -> Result<DMatrix<Complex<R>>> {
    let (m, l) = (integrals.m(), &integrals.lowdin);
    let change: Vec<DMatrix<R>> = (0..4)
        .map(|a| {
            let c = noncollinear::component(x, m, a).map(|z| z.re);
            l * c * l.transpose()
        })
        .collect();
    let mut v = match (kernel, meta) {
        (Some(kernel), _) => kernel.apply(engine, &change)?,
        (None, Some(meta)) => meta.apply(engine, &change)?,
        (None, None) => vec![DMatrix::zeros(m, m); 4],
    };
    v[0] += engine.hartree_matrix(&change[0])?;
    if let Some(nonlocal) = nonlocal {
        v[0] += nonlocal.apply(&change[0]);
    }
    let matrices: Vec<DMatrix<Complex<R>>> = v
        .iter()
        .map(|f| (l.transpose() * f * l).map(|y| Complex::new(y, R::ZERO)))
        .collect();
    let mut fock = DMatrix::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(&mut fock, &matrices, m);
    Ok(fock)
}

/// The response of the rVV10 nonlocal correlation (`b`, or `None` for a functional without one)
/// of the reference's charge density `charge` (AO frame) on the coarse rule it is summed on.
pub(super) fn engine_nonlocal_response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    b: Option<f64>,
    charge: &DMatrix<R>,
) -> Result<
    Option<(
        f64,
        crate::atom_centered::nonlocal_kernel::NonlocalResponse<R>,
    )>,
> {
    let Some(b) = b else { return Ok(None) };
    let coarse = crate::atom_centered::kohn_sham::nonlocal_engine(integrals)?;
    Ok(Some((
        b,
        crate::atom_centered::nonlocal_kernel::NonlocalResponse::new(
            coarse,
            b,
            &[charge * R::constant(0.5)],
        ),
    )))
}

impl<'a, R: MolecularReal> Spinor<'a, R> {
    /// The operator of `reference`, a converged spinor Kohn-Sham state of `integrals`.
    pub fn new(integrals: &'a MolecularIntegrals<R>, reference: &MeanField<R>) -> Result<Self> {
        Self::on(integrals, reference, None)
    }

    /// The operator of the eigenvalue problem: a meta-GGA's transition densities are integrated on
    /// the finer rule of [`super::engine_kernel::transition_engine`]; any other functional's
    /// operator is [`Self::new`]'s.
    pub(super) fn transition(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
    ) -> Result<Self> {
        let fine = match reference.functional.as_deref() {
            Some(name) => super::engine_kernel::transition_engine(integrals, name)?,
            None => None,
        };
        Self::on(integrals, reference, fine)
    }

    fn on(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        fine: Option<std::sync::Arc<crate::atom_centered::Engine<R>>>,
    ) -> Result<Self> {
        super::response::check_common(integrals, reference)?;
        let definition = reference
            .functional
            .as_deref()
            .map(mandacaru_models::functional)
            .transpose()?;
        let m = integrals.m();
        let d = reference
            .densities
            .first()
            .filter(|d| reference.densities.len() == 1 && d.shape() == (2 * m, 2 * m))
            .ok_or_else(|| invalid("a spinor reference has one 2m x 2m density matrix"))?;
        let o = reference.particles[0] + reference.particles[1];
        if o == 0 || o >= 2 * m {
            return Err(invalid(
                "a spinor reference needs occupied and empty spinors",
            ));
        }
        // The excitations and the gradient each build this Fock matrix, and compare their spinors.
        if let Some(solvent) = &integrals.solvent {
            solvent.cold_start();
        }
        let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
        let reference_fock = match reference.functional.as_deref() {
            Some(name) => {
                spinor_dft::spinor_response(integrals, d, name, spin_orbit.as_ref())?.fock
            }
            None => integrals
                .hartree_fock_operators(
                    mandacaru_models::spin::SpinRep::Spinor,
                    std::slice::from_ref(d),
                )?
                .1
                .remove(0),
        };
        let (energies, orbitals) =
            super::response::partition_stationary_complex(&reference_fock, d, o, "spinor")?;
        let v = 2 * m - o;
        let delta: Vec<R> = (0..2)
            .flat_map(|_| {
                (0..o)
                    .flat_map(|i| (0..v).map(move |a| (i, a)))
                    .map(|(i, a)| energies[o + a] - energies[i])
                    .collect::<Vec<_>>()
            })
            .collect();
        let samples = super::response::mo_samples(integrals, &DMatrix::identity(m, m))?;
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        let mut channels: Vec<DMatrix<R>> = (0..4)
            .map(|a| noncollinear::component(d, m, a).map(|z| z.re))
            .collect();
        // A Kramers-unpolarized reference carries zero magnetization; scrub 1e-16 eigensolver
        // round-off so tail grid points stay on the exact unpolarized kernel branch.
        if channels[1..4]
            .iter()
            .all(|c| c.amax() < per_type::<R>(1e-11, 1e-5))
        {
            for c in &mut channels[1..4] {
                c.fill(R::ZERO);
            }
        }
        let mut kernel = None;
        let mut engine_kernel = None;
        let mut engine_meta = None;
        let mut engine_nonlocal = None;
        let mut meta = None;
        let mut exchange = None;
        if let (Some(definition), Some(name)) = (&definition, reference.functional.as_deref()) {
            if let Some(engine) = fine.as_deref().or(integrals.atomic.as_deref()) {
                // The atom-centered engine's own second derivative (its points, weights and
                // multipole map): no field is sampled on a uniform grid.
                let l = &integrals.lowdin;
                let ao: Vec<DMatrix<R>> = channels.iter().map(|c| l * c * l.transpose()).collect();
                if definition.requires_tau {
                    engine_meta = Some(engine.spinor_meta_kernel(&ao)?);
                } else {
                    if let Some(screening) = integrals.screening(name)? {
                        exchange = Some(Exchange::Screened {
                            eri: screening.eri.clone(),
                            fraction: R::constant(screening.fraction),
                            spheres: None,
                        });
                    }
                    engine_kernel = Some(engine.spinor_xc_kernel(name, &ao)?);
                }
                engine_nonlocal =
                    engine_nonlocal_response(integrals, definition.nonlocal_b, &ao[0])?;
            } else {
                let mut fields = ctx.allocate::<R>(product(&[4, n])?)?;
                for (a, matrix) in channels.iter().enumerate() {
                    density(
                        samples.as_slice(),
                        n,
                        m,
                        matrix,
                        &mut fields.as_mut_slice()[a * n..(a + 1) * n],
                    )?;
                }
                let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
                if let Some(paw) = paw {
                    // The PAW smooth core is held in float64 (`PawKohnSham::core`): rounded once.
                    for k in 0..n {
                        fields.as_mut_slice()[k] += R::constant(paw.core.as_slice()[k]);
                    }
                }
                let relativistic = paw.is_some_and(|p| p.relativistic_exchange)
                    && definition.semilocal.relativistic_exchange();
                if definition.requires_tau {
                    // The meta-GGA's kernel on the SCF's own fields: the kinetic channels and the
                    // product-rule gradients, the partial core in the charge, optional rVV10, and the
                    // paramagnetic spin-current weights for `Im(X_a)`.
                    let gradients = crate::dft::orbital_gradients(integrals)?;
                    let (tau, slopes) =
                        spinor_dft::meta_channels(integrals, &channels, &gradients, true)?;
                    let built = SpinorMetaKernel::new_relativistic(
                        ctx,
                        &integrals.grid,
                        fields.as_slice(),
                        tau.as_slice(),
                        slopes.as_slice(),
                        definition.nonlocal_b,
                        relativistic,
                    )?;
                    let evaluated = mandacaru_models::noncollinear_xc::evaluate_meta_on(
                        ctx,
                        &integrals.grid,
                        &mut mandacaru_models::grid_xc::Stencil(&integrals.grid),
                        (fields.as_slice(), tau.as_slice(), Some(slopes.as_slice())),
                        name,
                        (relativistic, false),
                    )?;
                    let grad_samples =
                        super::meta::gradient_samples(integrals, &DMatrix::identity(m, m))?;
                    meta = Some(SpinorMeta {
                        kernel: built,
                        grad_samples,
                        fields,
                        v_tau: evaluated.kinetic,
                    });
                } else {
                    let built = NoncollinearKernel::new(
                        ctx,
                        &integrals.grid,
                        fields.as_slice(),
                        name,
                        relativistic,
                    )?;
                    if let Some(screening) = integrals.screening(name)? {
                        let spheres = match screening.spin {
                            Some(terms) => {
                                let ground: [DMatrix<R>; 4] =
                                    std::array::from_fn(|a| channels[a].clone());
                                let kernel = if built.unpolarized() {
                                    let half = &channels[0] * R::constant(0.5);
                                    SphereResponse::Unpolarized(
                                        terms.polarization_kernel(ctx, &half, &half)?,
                                    )
                                } else {
                                    SphereResponse::Vector(
                                        terms.vector_polarization_kernel(ctx, &ground)?,
                                    )
                                };
                                Some(ScreenedSpheres {
                                    ground,
                                    kernel,
                                    terms,
                                })
                            }
                            None => None,
                        };
                        exchange = Some(Exchange::Screened {
                            eri: screening.eri.clone(),
                            fraction: R::constant(screening.fraction),
                            spheres: spheres.map(Box::new),
                        });
                    }
                    kernel = Some(built);
                }
            }
        } else {
            exchange = Some(Exchange::HartreeFock(R::whole_eri(integrals)?));
        }
        let rotations = if spin_orbit.is_some() {
            vec![]
        } else {
            spin_rotations(m, o, &orbitals)
        };
        // `i` maps the zero modes of `A + B` onto those of `A - B`. They are the same space where
        // the turns about two perpendicular axes are each other's `i` (one spin flips), not where
        // both spins flip or the magnetization is noncollinear.
        let turned = |x: &[R]| -> Vec<R> {
            let half = x.len() / 2;
            x[half..]
                .iter()
                .map(|&y| -y)
                .chain(x[..half].iter().copied())
                .collect()
        };
        let closed = rotations.iter().all(|n| {
            let mut rest = turned(n);
            project(&rotations, &mut rest);
            rest.iter().map(|&x| x * x).sum::<R>().sqrt() < per_type::<R>(1e-6, 1e-3)
        });
        let shift = if R::TOLERANCE_UNIT > R::ZERO {
            R::constant(ROTATION_SHIFT_FLOAT32)
                * delta
                    .iter()
                    .fold(R::ZERO, |a, d| RealField::max(a, d.mag()))
        } else {
            R::constant(ROTATION_SHIFT)
        };
        let poisson = if kernel.is_some() || meta.is_some() {
            Some(std::cell::RefCell::new(Poisson::isolated(
                ctx,
                &integrals.grid,
            )?))
        } else {
            None
        };
        Ok(Self {
            integrals,
            fine,
            m,
            o,
            v,
            energies,
            orbitals,
            delta,
            kernel,
            engine_kernel,
            engine_meta,
            engine_nonlocal,
            meta,
            exchange,
            poisson,
            samples,
            spin_orbit: spin_orbit.is_some(),
            rotations,
            closed,
            shift,
            spheres: reference
                .functional
                .clone()
                .filter(|_| {
                    integrals
                        .corrections
                        .as_ref()
                        .is_some_and(|c| c.spheres.is_some())
                })
                .map(|name| (name, d.clone())),
            sphere_tapes: std::cell::RefCell::new(Vec::new()),
        })
    }
    /// Whether the reference carries the spheres' exact remainders.
    pub(crate) fn has_spheres(&self) -> bool {
        self.spheres.is_some()
    }
    /// The spheres' operators at the spinor density `x` (`2m x 2m`, orthonormal frame): per atom,
    /// the four Pauli channels `dE/dP_c`. `None` without the remainders.
    pub(crate) fn sphere_operators_at(
        &self,
        x: &DMatrix<Complex<R>>,
    ) -> Result<Option<SphereChannels<R>>> {
        let Some((name, _)) = &self.spheres else {
            return Ok(None);
        };
        let spheres = self.sphere_set()?;
        let channels: [DMatrix<Complex<R>>; 4] =
            std::array::from_fn(|c| noncollinear::component(x, self.m, c));
        (0..spheres.len())
            .map(|atom| {
                let p: [DMatrix<R>; 4] =
                    std::array::from_fn(|c| spheres.project_real(atom, &channels[c]));
                Ok(spheres
                    .atom_pauli(&self.integrals.context, name, atom, &p)?
                    .2)
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
    /// The spheres' operators at the reference.
    pub(crate) fn sphere_value(&self) -> Result<Option<SphereChannels<R>>> {
        match &self.spheres {
            Some((_, d)) => self.sphere_operators_at(d),
            None => Ok(None),
        }
    }
    fn sphere_set(&self) -> Result<&crate::sphere_terms::MolecularSpheres> {
        self.integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
            .ok_or_else(|| invalid("the spinor reference lost its sphere remainders"))
    }
    /// The first change and the `t^2` coefficient (with `second`) of the spheres' operators at
    /// the reference along the Hermitian change `x`. `None` without the remainders.
    pub(crate) fn sphere_direction(
        &self,
        x: &DMatrix<Complex<R>>,
        second: bool,
    ) -> Result<Option<(SphereChannels<R>, SphereChannels<R>)>> {
        let Some((name, d)) = &self.spheres else {
            return Ok(None);
        };
        let spheres = self.sphere_set()?;
        let (dc, xc): ([DMatrix<Complex<R>>; 4], [DMatrix<Complex<R>>; 4]) = (
            std::array::from_fn(|c| noncollinear::component(d, self.m, c)),
            std::array::from_fn(|c| noncollinear::component(x, self.m, c)),
        );
        let (mut first, mut twice) = (vec![], vec![]);
        for atom in 0..spheres.len() {
            let p: [DMatrix<R>; 4] = std::array::from_fn(|c| spheres.project_real(atom, &dc[c]));
            let dp: [DMatrix<R>; 4] = std::array::from_fn(|c| spheres.project_real(atom, &xc[c]));
            let (f, t) = spheres.atom_pauli_change(
                &self.integrals.context,
                name,
                true,
                second,
                atom,
                &p,
                &dp,
            )?;
            first.push(f);
            twice.push(t);
        }
        Ok(Some((first, twice)))
    }
    /// The spheres' Fock change along `x` and with `second` the `t^2` coefficient of their
    /// operators ([`crate::sphere_terms::MolecularSpheres::spinor_changes`]).
    fn sphere_focks(
        &self,
        x: &DMatrix<Complex<R>>,
        second: bool,
    ) -> Result<Option<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)>> {
        let Some((name, d)) = &self.spheres else {
            return Ok(None);
        };
        let spheres = self.sphere_set()?;
        let ctx = &self.integrals.context;
        if second {
            return spheres
                .spinor_changes(ctx, name, true, true, d, x)
                .map(Some);
        }
        let first = spheres.spinor_first(ctx, name, d, x, &mut self.sphere_tapes.borrow_mut())?;
        Ok(Some((first, DMatrix::zeros(0, 0))))
    }
    /// `k` (occupied x empty) of a real column `(Re k, Im k)`, row-major.
    fn amplitudes(&self, column: &[R]) -> DMatrix<Complex<R>> {
        let size = self.o * self.v;
        DMatrix::from_fn(self.o, self.v, |i, a| {
            Complex::new(column[i * self.v + a], column[size + i * self.v + a])
        })
    }
    fn column(&self, k: &DMatrix<Complex<R>>) -> Vec<R> {
        real_column(k)
    }
    /// The amplitudes of `block` with their empty spinors turned by each Pauli matrix (three
    /// columns per column). A spin-flip root and the spin-conserving one of the same orbitals do
    /// not couple for a collinear magnetization, and the flip's orbital-energy difference can be
    /// far above the lowest ones while the kernel brings its root below them: a search started on
    /// the lowest differences alone never reaches it (H2+ with PBE returned its second state as
    /// the first below four requested states). The partners put the flips of those differences in
    /// the start.
    fn spin_partners(&self, block: &DMatrix<R>) -> DMatrix<R> {
        let (m, o, v) = (self.m, self.o, self.v);
        let cv = self.orbitals.columns(o, v);
        let (one, i) = (Complex::new(R::ONE, R::ZERO), Complex::<R>::i());
        let zero = Complex::new(R::ZERO, R::ZERO);
        let turns: Vec<DMatrix<Complex<R>>> = [
            [zero, one, one, zero],
            [zero, -i, i, zero],
            [one, zero, zero, -one],
        ]
        .into_iter()
        .map(|[uu, ud, du, dd]| {
            let mut pauli = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
            for p in 0..m {
                pauli[(p, p)] = uu;
                pauli[(p, m + p)] = ud;
                pauli[(m + p, p)] = du;
                pauli[(m + p, m + p)] = dd;
            }
            (cv.adjoint() * pauli * cv).transpose()
        })
        .collect();
        let mut out = DMatrix::zeros(block.nrows(), 3 * block.ncols());
        for c in 0..block.ncols() {
            let column: Vec<R> = block.column(c).iter().copied().collect();
            let k = self.amplitudes(&column);
            for (axis, turn) in turns.iter().enumerate() {
                let turned = self.column(&(&k * turn));
                out.set_column(3 * c + axis, &nalgebra::DVector::from_vec(turned));
            }
        }
        out
    }
    /// The occupied spinor count.
    pub fn occupied(&self) -> usize {
        self.o
    }
    /// The spinors of the reference's Fock matrix in the orthonormal frame (columns, ascending).
    pub fn orbitals(&self) -> &DMatrix<Complex<R>> {
        &self.orbitals
    }
    /// `dD(k) = sum_ia k_ia |a><i| + conj(k_ia) |i><a|` (`2m x 2m`, orthonormal frame).
    pub fn change(&self, k: &DMatrix<Complex<R>>) -> DMatrix<Complex<R>> {
        let (co, cv) = (
            self.orbitals.columns(0, self.o),
            self.orbitals.columns(self.o, self.v),
        );
        let half = cv * k.transpose() * co.adjoint();
        &half + half.adjoint()
    }
    /// `G(k)_ia = <a| F1[dD(k)] |i>`: the first-order Fock of the Hermitian change of `k`
    /// (occupied x empty).
    pub fn first_order(&self, k: &DMatrix<Complex<R>>) -> Result<DMatrix<Complex<R>>> {
        let (o, v) = (self.o, self.v);
        let (co, cv) = (self.orbitals.columns(0, o), self.orbitals.columns(o, v));
        let (fock, _) = self.first_order_fock(&self.change(k))?;
        Ok((cv.adjoint() * fock * co).transpose())
    }
    /// The four Pauli-channel densities (`4 x points`) of a Hermitian `2m x 2m` matrix.
    pub(super) fn channel_densities(&self, x: &DMatrix<Complex<R>>) -> Result<Buffer<R>> {
        let (integrals, m) = (self.integrals, self.m);
        let n = integrals.grid.index.points();
        let mut out = integrals.context.allocate::<R>(product(&[4, n])?)?;
        for a in 0..4 {
            let channel = noncollinear::component(x, m, a).map(|z| z.re);
            density(
                self.samples.as_slice(),
                n,
                m,
                &channel,
                &mut out.as_mut_slice()[a * n..(a + 1) * n],
            )?;
        }
        Ok(out)
    }
    /// `sum_a sigma_a x V[w_a]` (`2m x 2m`) of four Pauli-channel local potentials `w`.
    pub(super) fn local_fock(&self, w: &[R]) -> Result<DMatrix<Complex<R>>> {
        let (integrals, m) = (self.integrals, self.m);
        let n = integrals.grid.index.points();
        let dv = R::constant(integrals.grid.index.dv());
        let matrices: Vec<DMatrix<Complex<R>>> = (0..4)
            .map(|a| {
                elements(self.samples.as_slice(), n, m, &w[a * n..(a + 1) * n], dv)
                    .map(|x| x.map(|y| Complex::new(y, R::ZERO)))
            })
            .collect::<Result<_>>()?;
        let mut fock = DMatrix::zeros(2 * m, 2 * m);
        noncollinear::assemble_into(&mut fock, &matrices, m);
        Ok(fock)
    }
    /// Contracts four Pauli-channel meta-GGA potentials `(v, k, flux)` into channel matrices
    /// (`4 x m x m`, complex with zero imaginary part).
    fn meta_channel_matrices(
        &self,
        meta: &SpinorMeta<R>,
        v: &[R],
        k: &[R],
        f: &[R],
    ) -> Result<Vec<DMatrix<Complex<R>>>> {
        let (n, m, dv_cell) = (
            self.integrals.grid.index.points(),
            self.m,
            R::constant(self.integrals.grid.index.dv()),
        );
        (0..4)
            .map(|a| {
                let va = &v[a * n..(a + 1) * n];
                let ka = &k[a * n..(a + 1) * n];
                let fa = &f[3 * a * n..3 * (a + 1) * n];
                if va.iter().all(|&y| y == R::ZERO)
                    && ka.iter().all(|&y| y == R::ZERO)
                    && fa.iter().all(|&y| y == R::ZERO)
                {
                    Ok(DMatrix::zeros(m, m))
                } else {
                    super::meta::general_elements(
                        super::meta::MetaBasis {
                            samples: self.samples.as_slice(),
                            gradients: meta.grad_samples.as_slice(),
                            n,
                            m,
                        },
                        va,
                        ka,
                        fa,
                        dv_cell,
                    )
                    .map(|mat| mat.map(|y| Complex::new(y, R::ZERO)))
                }
            })
            .collect()
    }

    /// Kinetic and gradient changes `(dtau, dslopes)` of the real Pauli channels of `x`.
    fn meta_field_changes(
        &self,
        meta: &SpinorMeta<R>,
        x: &DMatrix<Complex<R>>,
    ) -> Result<(Buffer<R>, Buffer<R>)> {
        let (ctx, n, m) = (
            &self.integrals.context,
            self.integrals.grid.index.points(),
            self.m,
        );
        let mut dtau = ctx.allocate::<R>(product(&[4, n])?)?;
        let mut dslopes = ctx.allocate::<R>(product(&[12, n])?)?;
        let mut scratch_dn = ctx.allocate::<R>(n)?;
        for a in 0..4 {
            let channel = noncollinear::component(x, m, a).map(|z| z.re);
            if channel.amax() > R::ZERO {
                super::meta::general_changes(
                    super::meta::MetaBasis {
                        samples: self.samples.as_slice(),
                        gradients: meta.grad_samples.as_slice(),
                        n,
                        m,
                    },
                    &channel,
                    scratch_dn.as_mut_slice(),
                    &mut dslopes.as_mut_slice()[3 * a * n..3 * (a + 1) * n],
                    &mut dtau.as_mut_slice()[a * n..(a + 1) * n],
                )?;
            }
        }
        Ok((dtau, dslopes))
    }

    /// The Hartree and exchange-correlation change of an atom-centered reference on the engine's
    /// own points: the charge channel's Hartree matrix and the second derivative of the noncollinear
    /// point function, in the orthonormal frame (`None` without an engine kernel).
    #[allow(clippy::type_complexity)]
    fn engine_first_order(
        &self,
        x: &DMatrix<Complex<R>>,
    ) -> Result<Option<(DMatrix<Complex<R>>, spinor_dft::ChannelPotentials<R>)>> {
        if self.engine_kernel.is_none() && self.engine_meta.is_none() {
            return Ok(None);
        }
        let integrals = self.integrals;
        let engine = self
            .fine
            .as_deref()
            .or(integrals.atomic.as_deref())
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let fock = engine_change_on(
            engine,
            integrals,
            self.engine_kernel.as_ref(),
            self.engine_meta.as_ref(),
            self.engine_nonlocal.as_ref().map(|n| &n.1),
            x,
        )?;
        Ok(Some((
            fock,
            spinor_dft::ChannelPotentials {
                v: integrals.context.allocate::<R>(0)?,
                meta: None,
            },
        )))
    }

    /// The first-order Fock `F1[x]` (`2m x 2m`) of a Hermitian change `x` (Hartree of the
    /// charge, the compensation pairs and the kernel of the four Pauli channels), and the
    /// kernel's exchange-correlation potential change (`ChannelPotentials`).
    pub(crate) fn first_order_fock(
        &self,
        x: &DMatrix<Complex<R>>,
    ) -> Result<(DMatrix<Complex<R>>, spinor_dft::ChannelPotentials<R>)> {
        let (integrals, m) = (self.integrals, self.m);
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        if self.kernel.is_none()
            && self.meta.is_none()
            && self.engine_kernel.is_none()
            && self.engine_meta.is_none()
        {
            // Two-component Hartree-Fock: the Coulomb and exchange of the pair factors.
            return match &self.exchange {
                Some(Exchange::HartreeFock(eri)) => Ok((
                    pair_terms(eri, m, x, R::ONE, true),
                    spinor_dft::ChannelPotentials {
                        v: ctx.allocate::<R>(0)?,
                        meta: None,
                    },
                )),
                _ => Err(invalid(
                    "a spinor reference has neither a kernel nor exchange",
                )),
            };
        }
        let (mut fock, xc) = if let Some(done) = self.engine_first_order(x)? {
            done
        } else {
            let delta = self.channel_densities(x)?;
            let mut poisson = self
                .poisson
                .as_ref()
                .ok_or_else(|| invalid("missing spinor Poisson solver"))?
                .try_borrow_mut()
                .map_err(|_| invalid("spinor Poisson solver is already borrowed"))?;
            let mut source = ctx.allocate::<Complex<R>>(n)?;
            let mut hartree = ctx.allocate::<Complex<R>>(n)?;
            for k in 0..n {
                source.as_mut_slice()[k] = Complex::new(delta.as_slice()[k], R::ZERO);
            }
            poisson.solve_into(source.as_slice(), hartree.as_mut_slice())?;
            if let Some(meta) = self.meta.as_ref() {
                // The meta-GGA: the change's kinetic channels and product-rule gradients (no core),
                // the kernel's changes of the potentials, kinetic potentials and fluxes, contracted
                // per channel as the SCF contracts its own; the Hartree term in the charge channel;
                // and the paramagnetic spin-current term from `Im(X_a)`.
                let (dtau, dslopes) = self.meta_field_changes(meta, x)?;
                let (dv, dk, dflux) = meta.kernel.apply(
                    ctx,
                    &integrals.grid,
                    delta.as_slice(),
                    dtau.as_slice(),
                    dslopes.as_slice(),
                )?;
                let mut local = ctx.copy_slice(dv.as_slice())?;
                for k in 0..n {
                    local.as_mut_slice()[k] += hartree.as_slice()[k].re;
                }
                let mut matrices = self.meta_channel_matrices(
                    meta,
                    local.as_slice(),
                    dk.as_slice(),
                    dflux.as_slice(),
                )?;
                let imag_channels: Vec<DMatrix<R>> = (0..4)
                    .map(|a| noncollinear::component(x, m, a).map(|z| z.im))
                    .collect();
                if imag_channels.iter().any(|c| c.amax() > R::ZERO) {
                    let mut currents = ctx.allocate::<R>(product(&[4, 3, n])?)?;
                    for a in 0..4 {
                        super::meta::current(
                            self.samples.as_slice(),
                            meta.grad_samples.as_slice(),
                            n,
                            m,
                            &imag_channels[a],
                            &mut currents.as_mut_slice()[a * 3 * n..(a + 1) * 3 * n],
                        )?;
                    }
                    let j = currents.as_slice();
                    let fields = meta.fields.as_slice();
                    let vt = meta.v_tau.as_slice();
                    let mut all_fields = ctx.allocate::<R>(product(&[4, 3, n])?)?;
                    for pt in 0..n {
                        let n_pauli = [
                            RealField::max(fields[pt], R::ZERO),
                            fields[n + pt],
                            fields[2 * n + pt],
                            fields[3 * n + pt],
                        ];
                        let u: [[R; 3]; 4] = std::array::from_fn(|c| {
                            std::array::from_fn(|axis| j[(3 * c + axis) * n + pt])
                        });
                        let v_tau = [vt[pt], vt[n + pt], vt[2 * n + pt], vt[3 * n + pt]];
                        let (_, w) = noncollinear::current_tau_derivatives(n_pauli, u, v_tau);
                        for a in 0..4 {
                            for axis in 0..3 {
                                all_fields.as_mut_slice()[(3 * a + axis) * n + pt] =
                                    R::constant(0.5) * w[a][axis];
                            }
                        }
                    }
                    let dv_cell = R::constant(integrals.grid.index.dv());
                    for a in 0..4 {
                        let f_im = super::meta::current_fock(
                            self.samples.as_slice(),
                            meta.grad_samples.as_slice(),
                            n,
                            m,
                            &all_fields.as_slice()[3 * a * n..3 * (a + 1) * n],
                            dv_cell,
                        )?;
                        matrices[a] += f_im.map(|y| Complex::new(R::ZERO, y));
                    }
                }
                let mut fock = DMatrix::zeros(2 * m, 2 * m);
                noncollinear::assemble_into(&mut fock, &matrices, m);
                (
                    fock,
                    spinor_dft::ChannelPotentials {
                        v: dv,
                        meta: Some((dk, dflux)),
                    },
                )
            } else {
                let kernel = self
                    .kernel
                    .as_ref()
                    .ok_or_else(|| invalid("missing semilocal spinor kernel"))?;
                let mut xc = ctx.allocate::<R>(product(&[4, n])?)?;
                let mut scratch = kernel.scratch(ctx)?;
                kernel.apply(
                    ctx,
                    &integrals.grid,
                    delta.as_slice(),
                    xc.as_mut_slice(),
                    &mut scratch,
                )?;
                let mut potentials = ctx.copy_slice(xc.as_slice())?;
                for k in 0..n {
                    potentials.as_mut_slice()[k] += hartree.as_slice()[k].re;
                }
                (
                    self.local_fock(potentials.as_slice())?,
                    spinor_dft::ChannelPotentials { v: xc, meta: None },
                )
            }
        };
        // The compensation pairs see the charge: `w_k tr[B_k D_0]`, the factors lifted into `R`
        // once (`PawKohnSham::pairs` stores them as float64 tables).
        if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
            let charge = noncollinear::component(x, m, 0).map(|z| z.re);
            let mut pairs = DMatrix::<R>::zeros(m, m);
            for (w, b) in paw.pairs.iter() {
                let weight = R::constant(w) * b.dot(&charge);
                b.add_scaled(&mut pairs, weight);
            }
            let pairs = pairs.map(|z| Complex::new(z, R::ZERO));
            noncollinear::assemble_into(&mut fock, &[pairs], m);
        }
        if let Some(Exchange::Screened {
            eri,
            fraction,
            spheres,
        }) = &self.exchange
        {
            fock += pair_terms(eri, m, x, *fraction, false);
            if let Some(spheres) = spheres {
                fock -= self.sphere_change(spheres, x)? * Complex::new(*fraction, R::ZERO);
            }
        }
        if let Some(hub) = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.hubbard.as_ref())
        {
            fock += hub.spinor_linear(ctx, x)?;
        }
        if let Some((first, _)) = self.sphere_focks(x, false)? {
            fock += first;
        }
        Ok((fock, xc))
    }

    /// Half the second-order XC Fock (`F2[t, t] / 2`) and its `ChannelPotentials` along a
    /// Hermitian direction `t` (`2m x 2m`): for LDA/PBE/PBE+rVV10, `NoncollinearKernel::second_change`;
    /// for r2SCAN/r2SCAN+rVV10, `SpinorMetaKernel::second_change` with the paramagnetic
    /// spin-current curvature `tau2 = -Delta tau` and its density derivative `delta_v`.
    pub(super) fn second_order_fock(
        &self,
        t: &DMatrix<Complex<R>>,
    ) -> Result<(DMatrix<Complex<R>>, spinor_dft::ChannelPotentials<R>)> {
        let (integrals, m) = (self.integrals, self.m);
        let (ctx, grid, n) = (
            &integrals.context,
            &integrals.grid,
            integrals.grid.index.points(),
        );
        if let Some(meta) = self.meta.as_ref() {
            let delta = self.channel_densities(t)?;
            let (dtau, dslopes) = self.meta_field_changes(meta, t)?;
            let mut tau2 = ctx.allocate::<R>(product(&[4, n])?)?;
            let mut delta_v = ctx.allocate::<R>(product(&[4, n])?)?;
            let imag_channels: Vec<DMatrix<R>> = (0..4)
                .map(|a| noncollinear::component(t, m, a).map(|z| z.im))
                .collect();
            if imag_channels.iter().any(|c| c.amax() > R::ZERO) {
                let mut currents = ctx.allocate::<R>(product(&[4, 3, n])?)?;
                for a in 0..4 {
                    if imag_channels[a].amax() > R::ZERO {
                        super::meta::current(
                            self.samples.as_slice(),
                            meta.grad_samples.as_slice(),
                            n,
                            m,
                            &imag_channels[a],
                            &mut currents.as_mut_slice()[a * 3 * n..(a + 1) * 3 * n],
                        )?;
                    }
                }
                let j = currents.as_slice();
                let fields = meta.fields.as_slice();
                let vt = meta.v_tau.as_slice();
                for pt in 0..n {
                    let n_pauli = [
                        RealField::max(fields[pt], R::ZERO),
                        fields[n + pt],
                        fields[2 * n + pt],
                        fields[3 * n + pt],
                    ];
                    let u: [[R; 3]; 4] = std::array::from_fn(|c| {
                        std::array::from_fn(|axis| j[(3 * c + axis) * n + pt])
                    });
                    let v_tau = [vt[pt], vt[n + pt], vt[2 * n + pt], vt[3 * n + pt]];
                    let shift = noncollinear::current_tau_shift(n_pauli, u);
                    let (dv_curr, _) = noncollinear::current_tau_derivatives(n_pauli, u, v_tau);
                    for a in 0..4 {
                        tau2.as_mut_slice()[a * n + pt] = -shift[a];
                        delta_v.as_mut_slice()[a * n + pt] = dv_curr[a];
                    }
                }
            }
            let (mut sec_v, sec_k, sec_flux) = meta.kernel.second_change(
                ctx,
                grid,
                delta.as_slice(),
                dtau.as_slice(),
                dslopes.as_slice(),
                tau2.as_slice(),
            )?;
            for (v, &dv) in sec_v.as_mut_slice().iter_mut().zip(delta_v.as_slice()) {
                *v += dv;
            }
            let matrices = self.meta_channel_matrices(
                meta,
                sec_v.as_slice(),
                sec_k.as_slice(),
                sec_flux.as_slice(),
            )?;
            let mut fock = DMatrix::zeros(2 * m, 2 * m);
            noncollinear::assemble_into(&mut fock, &matrices, m);
            if let Some((_, second)) = self.sphere_focks(t, true)? {
                fock += second;
            }
            return Ok((
                fock,
                spinor_dft::ChannelPotentials {
                    v: sec_v,
                    meta: Some((sec_k, sec_flux)),
                },
            ));
        }
        let kernel = self
            .kernel
            .as_ref()
            .ok_or_else(|| invalid("missing semilocal spinor kernel"))?;
        let sec = kernel.second_change(ctx, grid, self.channel_densities(t)?.as_slice())?;
        let mut fock = self.local_fock(sec.as_slice())?;
        if let Some((_, second)) = self.sphere_focks(t, true)? {
            fock += second;
        }
        if let Some(second) = self.sphere_second(t)? {
            fock += second;
        }
        Ok((fock, spinor_dft::ChannelPotentials { v: sec, meta: None }))
    }

    /// The explicit nuclear gradient of a meta-GGA's paramagnetic spin-current energy
    /// `1/4 tr(t F_curr[t]) = -1/2 sum_a int v_{tau,a} Delta tau_a` through the basis gradients
    /// inside `j_a[t]` at fixed ground-state weights: `None` without a meta-GGA or when `Im(t_a)`
    /// vanishes.
    pub(super) fn current_force(&self, t: &DMatrix<Complex<R>>) -> Result<Option<Vec<R>>> {
        let Some(meta) = self.meta.as_ref() else {
            return Ok(None);
        };
        let (integrals, m) = (self.integrals, self.m);
        let (ctx, n) = (&integrals.context, integrals.grid.index.points());
        let imag_channels: Vec<DMatrix<R>> = (0..4)
            .map(|a| noncollinear::component(t, m, a).map(|z| z.im))
            .collect();
        if imag_channels.iter().all(|c| c.amax() == R::ZERO) {
            return Ok(None);
        }
        let mut currents = ctx.allocate::<R>(product(&[4, 3, n])?)?;
        for a in 0..4 {
            if imag_channels[a].amax() > R::ZERO {
                super::meta::current(
                    self.samples.as_slice(),
                    meta.grad_samples.as_slice(),
                    n,
                    m,
                    &imag_channels[a],
                    &mut currents.as_mut_slice()[a * 3 * n..(a + 1) * 3 * n],
                )?;
            }
        }
        let j = currents.as_slice();
        let fields = meta.fields.as_slice();
        let vt = meta.v_tau.as_slice();
        let mut u_fields = ctx.allocate::<R>(product(&[4, 3, n])?)?;
        for pt in 0..n {
            let n_pauli = [
                RealField::max(fields[pt], R::ZERO),
                fields[n + pt],
                fields[2 * n + pt],
                fields[3 * n + pt],
            ];
            let u: [[R; 3]; 4] =
                std::array::from_fn(|c| std::array::from_fn(|axis| j[(3 * c + axis) * n + pt]));
            let v_tau = [vt[pt], vt[n + pt], vt[2 * n + pt], vt[3 * n + pt]];
            let (_, w) = noncollinear::current_tau_derivatives(n_pauli, u, v_tau);
            for a in 0..4 {
                for axis in 0..3 {
                    u_fields.as_mut_slice()[(3 * a + axis) * n + pt] =
                        R::constant(-0.5) * w[a][axis];
                }
            }
        }
        let lowdin_orbitals: Vec<Vec<R>> = (0..m)
            .map(|p| integrals.lowdin.column(p).iter().copied().collect())
            .collect();
        let mut total = vec![R::ZERO; 3 * integrals.geometry.numbers().len()];
        for a in 0..4 {
            if imag_channels[a].amax() == R::ZERO {
                continue;
            }
            let actions = super::meta::current_actions(
                integrals,
                self.samples.as_slice(),
                meta.grad_samples.as_slice(),
                m,
                &imag_channels[a],
                &u_fields.as_slice()[3 * a * n..3 * (a + 1) * n],
            )?;
            let force = integrals.action_gradient(&lowdin_orbitals, actions.as_slice())?;
            for (tot, f) in total.iter_mut().zip(force) {
                *tot += f;
            }
        }
        Ok(Some(total))
    }
    /// The first-order change of the spheres' polarization operators of a screened hybrid
    /// (`sum_a sigma_a x dO^a`, before the hybrid's `-fraction`) along the Hermitian change `x`, at
    /// a Kramers-unpolarized reference: the energy depends on the magnetization through `|m|^2`
    /// there, so the charge and the three magnetization channels decouple and the three Pauli
    /// directions share one kernel (the collinear one along each axis).
    fn sphere_change(
        &self,
        spheres: &ScreenedSpheres<R>,
        x: &DMatrix<Complex<R>>,
    ) -> Result<DMatrix<Complex<R>>> {
        let m = self.m;
        let c: Vec<DMatrix<R>> = (0..4)
            .map(|a| noncollinear::component(x, m, a).map(|z| z.re))
            .collect();
        let kernels = match &spheres.kernel {
            SphereResponse::Unpolarized(kernels) => kernels,
            SphereResponse::Vector(kernels) => {
                let change: [DMatrix<R>; 4] = std::array::from_fn(|a| c[a].clone());
                let channels = kernels.apply(&self.integrals.context, &change)?;
                return Ok(self.spinor_operator(&channels));
            }
        };
        let half = |matrix: &DMatrix<R>| matrix * R::constant(0.5);
        let [up, down] =
            kernels.apply(&(half(&c[0]) + half(&c[3])), &(half(&c[0]) - half(&c[3])))?;
        let mut channels = vec![
            half(&(&up + &down)),
            DMatrix::zeros(m, m),
            DMatrix::zeros(m, m),
        ];
        channels.push(half(&(&up - &down)));
        for a in 1..3 {
            let [up, down] = kernels.apply(&half(&c[a]), &-half(&c[a]))?;
            channels[a] = half(&(&up - &down));
        }
        let channels: [DMatrix<R>; 4] = std::array::from_fn(|a| channels[a].clone());
        Ok(self.spinor_operator(&channels))
    }
    /// `sum_a sigma_a x V_a` of four real channel matrices.
    fn spinor_operator(&self, channels: &[DMatrix<R>; 4]) -> DMatrix<Complex<R>> {
        let m = self.m;
        let mut out = DMatrix::zeros(2 * m, 2 * m);
        let complex: Vec<DMatrix<Complex<R>>> = channels
            .iter()
            .map(|v| v.map(|y| Complex::new(y, R::ZERO)))
            .collect();
        noncollinear::assemble_into(&mut out, &complex, m);
        out
    }
    /// `-fraction` times half the second change of the spheres' polarization operators of a
    /// screened hybrid along the Hermitian `t` (`None` without spheres), the third derivative
    /// that the excited-state Z-vector needs.
    fn sphere_second(&self, t: &DMatrix<Complex<R>>) -> Result<Option<DMatrix<Complex<R>>>> {
        let Some(Exchange::Screened {
            fraction,
            spheres: Some(spheres),
            ..
        }) = &self.exchange
        else {
            return Ok(None);
        };
        let m = self.m;
        let change: [DMatrix<R>; 4] =
            std::array::from_fn(|a| noncollinear::component(t, m, a).map(|z| z.re));
        let channels = spheres.terms.vector_polarization_second_change(
            &self.integrals.context,
            &spheres.ground,
            &change,
        )?;
        Ok(Some(
            self.spinor_operator(&channels) * Complex::new(-*fraction, R::ZERO),
        ))
    }
    /// `Delta k + G(k)` (`plus`) or `Delta k - i G(i k)` on the columns of `block`.
    /// `A + B`, `A - B` or `A` (`plus`, `minus`, both) on the columns of `block`, on the
    /// complement of the spin-rotation zero modes `N`, which it lifts to its `shift`. `N`
    /// is the null space of `A + B` (the Z-vector's operator), and `i N` that of `A - B`; `A - B`
    /// and `A` are deflated only where `i N = N` (`closed`), their null space then.
    fn paired(&self, block: &DMatrix<R>, plus: bool, minus: bool) -> Result<DMatrix<R>> {
        if self.rotations.is_empty() || (minus && !self.closed) {
            return self.bare(block, plus, minus);
        }
        let mut inside = block.clone();
        for mut c in inside.column_iter_mut() {
            project(&self.rotations, c.as_mut_slice());
        }
        let mut out = self.bare(&inside, plus, minus)?;
        for (mut c, x) in out.column_iter_mut().zip(block.column_iter()) {
            project(&self.rotations, c.as_mut_slice());
            for n in &self.rotations {
                let share: R = n.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
                c.iter_mut()
                    .zip(n)
                    .for_each(|(y, &a)| *y += self.shift * share * a);
            }
        }
        Ok(out)
    }
    /// The operator of [`Self::paired`] without the deflation.
    fn bare(&self, block: &DMatrix<R>, plus: bool, minus: bool) -> Result<DMatrix<R>> {
        let mut out = DMatrix::zeros(block.nrows(), block.ncols());
        for c in 0..block.ncols() {
            let column: Vec<R> = block.column(c).iter().copied().collect();
            let k = self.amplitudes(&column);
            let mut total = k.zip_map(&self.amplitudes(&self.delta), |x, d| x * d.re);
            let weight = R::constant(if plus && minus { 0.5 } else { 1. });
            if plus {
                total += self.first_order(&k)? * Complex::new(weight, R::ZERO);
            }
            if minus {
                let i = Complex::<R>::i();
                total -= self.first_order(&(&k * i))? * (i * weight);
            }
            out.set_column(c, &nalgebra::DVector::from_vec(self.column(&total)));
        }
        Ok(out)
    }
}

impl<R: MolecularReal> Operator<R> for Spinor<'_, R> {
    fn dimension(&self) -> usize {
        2 * self.o * self.v
    }
    fn delta(&self) -> &[R] {
        &self.delta
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.paired(block, true, false)
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.paired(block, false, true)
    }
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.paired(block, true, true)
    }
    fn spin(&self) -> Spin {
        Spin::Spinor
    }
    /// The unit vectors of the `count` lowest orbital-energy differences and their spin partners
    /// ([`Spinor::spin_partners`]).
    fn starts(&self, count: usize) -> Option<DMatrix<R>> {
        let size = self.dimension();
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&a, &b| self.delta[a].total_order(self.delta[b]).then(a.cmp(&b)));
        let mut units = DMatrix::zeros(size, count.min(size));
        for (column, &row) in order.iter().take(count).enumerate() {
            units[(row, column)] = R::ONE;
        }
        let partners = self.spin_partners(&units);
        Some(orthonormal_starts(&units, &partners))
    }
}

/// `units` (orthonormal) followed by what `partners` adds to their span.
pub(super) fn orthonormal_starts<R: MolecularReal>(
    units: &DMatrix<R>,
    partners: &DMatrix<R>,
) -> DMatrix<R> {
    let small = per_type::<R>(1e-6, 1e-3);
    let mut basis: Vec<nalgebra::DVector<R>> =
        units.column_iter().map(|c| c.into_owned()).collect();
    for candidate in partners.column_iter() {
        let mut t = candidate.into_owned();
        let norm = t.norm();
        if !(norm > small) {
            continue;
        }
        t /= norm;
        for _ in 0..2 {
            for c in &basis {
                let overlap = c.dot(&t);
                t -= c * overlap;
            }
        }
        let remaining = t.norm();
        if remaining > small {
            basis.push(t / remaining);
        }
    }
    DMatrix::from_columns(&basis)
}

/// `n(r) = sum_pq x_pq phi_p(r) phi_q(r)` of a real symmetric matrix of the orthonormal functions.
fn density<R: MolecularReal>(
    samples: &[R],
    n: usize,
    m: usize,
    x: &DMatrix<R>,
    out: &mut [R],
) -> Result<()> {
    if x.shape() != (m, m) || out.len() != n {
        return Err(invalid("a spinor channel does not match the grid"));
    }
    for start in (0..n).step_by(BLOCK) {
        let count = BLOCK.min(n - start);
        let phi = view(samples, start, count, m, n);
        let px = phi * x;
        for i in 0..count {
            out[start + i] = (0..m).map(|q| px[(i, q)] * phi[(i, q)]).sum::<R>();
        }
    }
    Ok(())
}

/// `sum_r phi_p(r) w(r) phi_q(r) dv` of a local potential.
fn elements<R: MolecularReal>(
    samples: &[R],
    n: usize,
    m: usize,
    w: &[R],
    dv: R,
) -> Result<DMatrix<R>> {
    let mut out = DMatrix::zeros(m, m);
    for start in (0..n).step_by(BLOCK) {
        let count = BLOCK.min(n - start);
        let phi = view(samples, start, count, m, n);
        out += phi.transpose() * DMatrix::from_fn(count, m, |i, q| phi[(i, q)] * w[start + i]);
    }
    Ok(out * dv)
}

/// The largest real embedding [`dense_casida`] assembles (the matrices are `8 n^2` bytes each).
pub const DENSE_CASIDA: usize = 3000;

/// Casida on a magnetized spinor reference without spin-orbit coupling whose spin-rotation zero
/// modes `N` (of `A + B`) differ from `i N` (of `A - B`): both spins flip, or the magnetization is
/// noncollinear. Each `omega > 0` has `X - Y` in the complement of `N` (`(A + B)(X + Y) =
/// omega (X - Y)` and `A + B = Q K Q^T` with `Q` a basis of that complement), so with
/// `X - Y = Q t` the problem is `K L t = omega^2 t`, `L = Q^T (A - B) Q`, solved densely in its
/// symmetric form `K^(1/2) L K^(1/2)`; `X + Y = (A - B)(X - Y) / omega`, scaled so that
/// `(X + Y) . (X - Y) = 1`. The roots of `i N`, left at zero there (the partners of the turns), are
/// dropped. The matrices are those of the undeflated operator, whose residual is reported. The
/// excited-state gradient reads these roots as it reads Davidson's (its Z-vector deflates `N`
/// from `A + B` alone).
fn dense_casida<R: MolecularReal>(
    op: &Spinor<'_, R>,
    request: &Request,
    blocked: Option<&blocks::Blocked<'_, R, Spinor<'_, R>>>,
) -> Result<(super::Solved<R>, usize)> {
    use super::Operator;
    // `A + B` or `A - B` on columns in the turned spinors of `blocked` (the canonical ones
    // without it), and the spin turns in the same amplitudes.
    let bare = |x: &DMatrix<R>, plus: bool, minus: bool| -> Result<DMatrix<R>> {
        match blocked {
            Some(b) => b.apply(x, |y| op.bare(y, plus, minus)),
            None => op.bare(x, plus, minus),
        }
    };
    let rotations = turns_in(op, blocked);
    let n = op.dimension();
    if n > DENSE_CASIDA {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "Casida on this magnetized spinor reference (both spins flip) is solved densely, up to \
             {DENSE_CASIDA} real amplitudes; this basis has {n}: use approximation='tda'"
        )));
    }
    let _memory = op.integrals.context.reserve(product(&[n, n, 8, 8])?)?;
    let identity = DMatrix::<R>::identity(n, n);
    let symmetric = |m: DMatrix<R>| (&m + m.transpose()) * R::constant(0.5);
    let sum = symmetric(bare(&identity, true, false)?);
    let difference = symmetric(bare(&identity, false, true)?);
    let mut complement = identity.clone();
    for mode in &rotations {
        let v = nalgebra::DVector::from_column_slice(mode);
        complement -= &v * v.transpose();
    }
    let (weights, vectors) = real_eigen(complement)?;
    let kept: Vec<usize> = (0..n).filter(|&i| weights[i] > R::constant(0.5)).collect();
    let q = DMatrix::from_fn(n, kept.len(), |r, c| vectors[(r, kept[c])]);
    let (curvatures, frame) = real_eigen(q.transpose() * &sum * &q)?;
    if let Some(low) = curvatures.iter().copied().find(|c| *c <= R::ZERO) {
        return Err(invalid(format!(
            "the spinor Casida problem has no real root: A + B is not positive off the spin \
             turns (eigenvalue {low:.3e}); the reference is unstable in this symmetry; {}",
            super::remedy(Spin::Spinor)
        )));
    }
    let root = &frame
        * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            kept.len(),
            curvatures.iter().map(|c| c.sqrt()),
        ))
        * frame.transpose();
    let (squares, modes) = real_eigen(&root * (q.transpose() * &difference * &q) * &root)?;
    let largest = squares.iter().copied().fold(R::ZERO, RealField::max);
    if let Some(low) = squares
        .iter()
        .copied()
        .find(|w| *w < -zero_square::<R>() * largest)
    {
        return Err(invalid(format!(
            "the spinor Casida problem has no real root (omega^2 = {low:.3e} Ha^2); the reference \
             is unstable in this symmetry; {}",
            super::remedy(Spin::Spinor)
        )));
    }
    // A kernel with a few very stiff amplitudes (r2SCAN on a one-orbital minority channel reaches
    // `omega^2 = 6e8 Ha^2`) must not raise the threshold to the physical roots: it stays below a
    // tenth of the smallest orbital-energy difference, squared.
    let gap = op
        .delta()
        .iter()
        .fold(largest, |a, d| RealField::min(a, d.mag()));
    let cap = gap * gap * R::constant(1e-2);
    let zero = RealField::min(zero_square::<R>() * largest, cap);
    let physical: Vec<usize> = (0..squares.len()).filter(|&i| squares[i] > zero).collect();
    // The roots left at zero are the partners of the turns: at most one per turn.
    if squares.len() - physical.len() > op.rotations.len() {
        return Err(mandacaru_math::Error::Kernel(format!(
            "the dense spinor Casida solve left {} roots at zero against {} spin turns",
            squares.len() - physical.len(),
            op.rotations.len()
        )));
    }
    let mut values = vec![];
    let (mut plus, mut minus) = (vec![], vec![]);
    let mut residuals = vec![];
    for &i in &physical {
        let omega = squares[i].sqrt();
        let mut t = &q * (&root * modes.column(i));
        let mut u = &difference * &t / omega;
        let scale = u.dot(&t).sqrt();
        t /= scale;
        u /= scale;
        let residual = (&difference * (&sum * &u) - &u * squares[i]).norm() / squares[i];
        values.push(omega);
        plus.push(u);
        minus.push(t);
        residuals.push(residual);
    }
    let roots = request.num_states.min(values.len());
    let mut count = roots;
    while count < values.len()
        && values[count] - values[count - 1] < R::constant(super::DEGENERATE_ROOTS)
    {
        count += 1;
    }
    let take = (count + 1).min(values.len());
    Ok((
        super::Solved {
            values: values[..take].to_vec(),
            plus: DMatrix::from_columns(&plus[..take]),
            minus: DMatrix::from_columns(&minus[..take]),
            residuals: residuals[..take].to_vec(),
            iterations: 0,
            applications: 2 * blocked.map_or(n, blocks::Blocked::largest),
            products: 0,
            work: super::GridWork::default(),
        },
        count,
    ))
}

/// The spin turns of `op` in the amplitudes of the turned spinors of `blocked`.
fn turns_in<R: MolecularReal>(
    op: &Spinor<'_, R>,
    blocked: Option<&blocks::Blocked<'_, R, Spinor<'_, R>>>,
) -> Vec<Vec<R>> {
    match blocked {
        Some(b) => op
            .rotations
            .iter()
            .map(|mode| {
                let column = DMatrix::from_column_slice(mode.len(), 1, mode);
                b.adapted(&column).iter().copied().collect()
            })
            .collect(),
        None => op.rotations.clone(),
    }
}

/// The roots [`dense_casida`] keeps: `omega^2` above this fraction of the largest (the turns'
/// partners sit at round-off).
const ZERO_SQUARE: f64 = 1e-10;

/// [`ZERO_SQUARE`] in the real type `R` (the partners' round-off at float32 is near `1e-7` of the
/// largest square).
fn zero_square<R: MolecularReal>() -> R {
    per_type(ZERO_SQUARE, 1e-6)
}

/// [`dense_casida`] on a growing subspace, for a basis above [`DENSE_CASIDA`] amplitudes. The
/// subspace `V` (orthonormal) stays in the complement of the spin turns `N`, where the problem is
/// `K L t = omega^2 t` with `K` and `L` the restrictions of `A + B` and `A - B`: on `V` it is the
/// dense one's small problem (`K^(1/2) L K^(1/2)` of `V^T (A + B) V` and `V^T (A - B) V`), whose
/// roots at round-off (the turns' partners) are skipped. With `s = L t / omega` the residuals
/// are `K s - omega t` and `L t - omega s` (both out of `N`); their diagonally preconditioned
/// corrections grow `V`. At convergence `X - Y = t` and `X + Y = (A - B) t / omega` on the whole
/// operator, scaled so that `(X + Y) . (X - Y) = 1`, as the dense solve returns them; the
/// reported residual is the subspace one.
fn subspace_casida<R: MolecularReal>(
    op: &Spinor<'_, R>,
    request: &Request,
    blocked: Option<&blocks::Blocked<'_, R, Spinor<'_, R>>>,
) -> Result<(super::Solved<R>, usize)> {
    use super::Operator;
    use nalgebra::DVector;
    let n = op.dimension();
    let rotations = turns_in(op, blocked);
    let free = n.saturating_sub(op.rotations.len());
    let track = (request.num_states + 3).min(free);
    if track == 0 {
        return Err(invalid("the spinor Casida problem has no room for a root"));
    }
    let diagonal = op.delta();
    let largest_gap = diagonal
        .iter()
        .fold(R::ZERO, |a, d| RealField::max(a, d.mag()));
    let zero = zero_square::<R>() * largest_gap * largest_gap;
    let limit = (8 * track).max(64).min(free);
    let out_of_turns = |x: &mut DVector<R>| project(&rotations, x.as_mut_slice());
    // Orthonormal columns appended to `basis` (twice orthogonalized, out of `N`).
    let grow = |basis: &mut Vec<DVector<R>>, candidates: Vec<DVector<R>>| -> usize {
        let before = basis.len();
        for mut t in candidates {
            out_of_turns(&mut t);
            let norm = t.norm();
            if !(norm > R::ZERO) || !norm.is_finite_value() {
                continue;
            }
            t /= norm;
            for _ in 0..2 {
                for c in basis.iter() {
                    let overlap = c.dot(&t);
                    t -= c * overlap;
                }
                out_of_turns(&mut t);
            }
            let remaining = t.norm();
            if remaining > per_type::<R>(1e-8, 1e-4) {
                basis.push(t / remaining);
            }
        }
        basis.len() - before
    };
    let mut basis = Vec::new();
    let count = (2 * track).max(track + 4).min(n);
    let initial = match blocked {
        Some(b) => b
            .starts_of(count)
            .column_iter()
            .map(|c| c.into_owned())
            .collect(),
        None => op.starts(count).map_or_else(Vec::new, |v| {
            v.column_iter().map(|c| c.into_owned()).collect()
        }),
    };
    grow(&mut basis, initial);
    let apply = |columns: &[DVector<R>], plus: bool| -> Result<Vec<DVector<R>>> {
        let block = DMatrix::from_columns(columns);
        let out = match blocked {
            Some(b) => b.apply(&block, |y| op.bare(y, plus, !plus))?,
            None => op.bare(&block, plus, !plus)?,
        };
        Ok(out.column_iter().map(|c| c.into_owned()).collect())
    };
    let mut sums = apply(&basis, true)?;
    let mut differences = apply(&basis, false)?;
    let mut applications = 2 * basis.len();
    let symmetric = |m: DMatrix<R>| (&m + m.transpose()) * R::constant(0.5);
    let mut iterations = 0;
    loop {
        iterations += 1;
        let v = DMatrix::from_columns(&basis);
        let (sv, dv) = (
            DMatrix::from_columns(&sums),
            DMatrix::from_columns(&differences),
        );
        let (curvatures, frame) = real_eigen(symmetric(v.transpose() * &sv))?;
        if let Some(low) = curvatures.iter().copied().find(|c| *c <= R::ZERO) {
            return Err(invalid(format!(
                "the spinor Casida problem has no real root: A + B is not positive off the spin \
                 turns (eigenvalue {low:.3e}); the reference is unstable in this symmetry; {}",
                super::remedy(Spin::Spinor)
            )));
        }
        let root = &frame
            * DMatrix::from_diagonal(&DVector::from_iterator(
                curvatures.len(),
                curvatures.iter().map(|c| c.sqrt()),
            ))
            * frame.transpose();
        let projected = symmetric(v.transpose() * &dv);
        let (squares, modes) = real_eigen(symmetric(&root * &projected * &root))?;
        if let Some(low) = squares.iter().copied().find(|w| *w < -zero) {
            return Err(invalid(format!(
                "the spinor Casida problem has no real root (omega^2 = {low:.3e} Ha^2); the \
                 reference is unstable in this symmetry; {}",
                super::remedy(Spin::Spinor)
            )));
        }
        let physical: Vec<usize> = (0..squares.len())
            .filter(|&i| squares[i] > zero)
            .take(track)
            .collect();
        let mut values = vec![];
        let mut pairs = vec![];
        let mut residuals = vec![];
        let mut corrections = vec![];
        for &i in &physical {
            let omega = squares[i].sqrt();
            let mut ct = &root * modes.column(i);
            let mut cs = &projected * &ct / omega;
            let scale = ct.dot(&cs).sqrt();
            ct /= scale;
            cs /= scale;
            let mut r1 = &sv * &cs - &v * &ct * omega;
            let mut r2 = &dv * &ct - &v * &cs * omega;
            out_of_turns(&mut r1);
            out_of_turns(&mut r2);
            let norm = (r1.norm_squared() + r2.norm_squared()).sqrt();
            if norm > R::constant(request.tolerance) {
                let shifted = |r: &DVector<R>| {
                    DVector::from_fn(n, |k, _| {
                        let d = diagonal[k] - omega;
                        r[k] / if d.mag() < R::constant(1e-8) {
                            R::constant(1e-8).copy_sign(d)
                        } else {
                            d
                        }
                    })
                };
                corrections.push(shifted(&r1));
                corrections.push(shifted(&r2));
            }
            values.push(omega);
            pairs.push((ct, cs));
            residuals.push(norm);
        }
        let whole = basis.len() >= free;
        let done = corrections.is_empty() && physical.len() == track;
        if done || whole || iterations >= request.max_iterations {
            if !(done || whole) {
                let worst = residuals.iter().copied().fold(R::ZERO, RealField::max);
                return Err(mandacaru_math::Error::Kernel(format!(
                    "the spinor Casida solver did not converge in {iterations} iterations \
                     (largest residual {worst:.2e} above the tolerance {:.1e}); raise \
                     max_iterations or the tolerance",
                    request.tolerance
                )));
            }
            let (mut plus, mut minus) = (vec![], vec![]);
            for ((ct, _), &omega) in pairs.iter().zip(&values) {
                let mut t = &v * ct;
                let mut u = &dv * ct / omega;
                let scale = u.dot(&t).sqrt();
                t /= scale;
                u /= scale;
                plus.push(u);
                minus.push(t);
            }
            let roots = (request.num_states).min(values.len());
            let mut count = roots;
            while count < values.len()
                && values[count] - values[count - 1] < R::constant(super::DEGENERATE_ROOTS)
            {
                count += 1;
            }
            let take = (count + 1).min(values.len());
            return Ok((
                super::Solved {
                    values: values[..take].to_vec(),
                    plus: DMatrix::from_columns(&plus[..take]),
                    minus: DMatrix::from_columns(&minus[..take]),
                    residuals: residuals[..take].to_vec(),
                    iterations,
                    applications,
                    products: 0,
                    work: super::GridWork::default(),
                },
                count,
            ));
        }
        if basis.len() + corrections.len() > limit {
            // Collapse onto the current Ritz pairs.
            let kept: Vec<DVector<R>> = pairs
                .iter()
                .flat_map(|(ct, cs)| [&v * ct, &v * cs])
                .collect();
            basis.clear();
            grow(&mut basis, kept);
            sums = apply(&basis, true)?;
            differences = apply(&basis, false)?;
            applications += 2 * basis.len();
        }
        let start = basis.len();
        if grow(&mut basis, corrections) == 0 {
            return Err(mandacaru_math::Error::Kernel(
                "the spinor Casida solver stalled: its corrections are inside the subspace before \
                 the residuals reached the tolerance"
                    .into(),
            ));
        }
        let new = &basis[start..];
        sums.extend(apply(new, true)?);
        differences.extend(apply(new, false)?);
        applications += 2 * new.len();
    }
}

/// [`subspace_casida`] on the spinor reference `reference`, for a gate against [`dense_casida`]
/// below [`DENSE_CASIDA`] amplitudes: the roots (Hartree; each state twice, `k` and `i k`), the
/// subspace residuals and the iterations.
#[doc(hidden)]
pub fn subspace_casida_roots<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<(Vec<R>, Vec<R>, usize)> {
    let operator = Spinor::transition(integrals, reference)?;
    let mut doubled = request.clone();
    doubled.num_states = 2 * request.num_states;
    let (solved, _) = subspace_casida(&operator, &doubled, None)?;
    Ok((solved.values, solved.residuals, solved.iterations))
}

/// The lowest `request.num_states` excitations of the spinor reference `reference` (Tamm-Dancoff or
/// Casida; the adiabatic kernel of LDA, PBE, HSE06 or Hartree-Fock), completed to whole groups of
/// equal roots.
pub(super) fn spinor_excitations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Excitations<R>> {
    if request.coupling != Kernel::Adiabatic {
        return Err(invalid(
            "the spinor response follows the adiabatic kernel (kernel='adiabatic')",
        ));
    }
    if request.spin.is_some() {
        return Err(invalid(
            "a spinor reference mixes the spins: leave spin unset",
        ));
    }
    let operator = Spinor::transition(integrals, reference)?;
    // Where both spins flip (or the magnetization is noncollinear), `A + B` and `A - B` have
    // different zero modes; Davidson on the complement of `N` in both did not converge at a
    // displaced geometry (H3), so Casida is solved densely
    // on the complement of `N` alone ([`dense_casida`]).
    let dense = request.approximation == Approximation::Casida && !operator.closed;
    // The lifted spin-rotation zero modes are no states: each pair is one complex amplitude.
    let transitions = operator.o * operator.v
        - if operator.closed || dense {
            operator.rotations.len() / 2
        } else {
            0
        };
    if request.num_states > transitions {
        return Err(invalid(format!(
            "num_states={} exceeds the {transitions} occupied-to-empty spinor transitions of this \
             basis",
            request.num_states
        )));
    }
    // Each state is a pair of real roots, `k` and `i k`.
    let mut doubled = request.clone();
    doubled.num_states = 2 * request.num_states;
    // The operator applied by double-group irrep where the molecule allows it: the amplitudes of
    // the search are those of the turned spinors, turned back below.
    let parts: &[(bool, bool)] = match request.approximation {
        Approximation::TammDancoff => &[(true, true)],
        Approximation::Casida => &[(true, false), (false, true)],
    };
    let (blocked, not_blocked) = match request.irrep_blocks {
        super::Blocking::Auto => match blocks::Blocked::new(&operator, parts)? {
            Ok(blocked) => (Some(blocked), None),
            Err(reason) => (None, Some(reason)),
        },
        super::Blocking::Off => (None, Some("irrep blocking is off".into())),
    };
    let solve = |blocked: Option<&blocks::Blocked<'_, R, Spinor<'_, R>>>| {
        if dense && operator.dimension() > DENSE_CASIDA {
            subspace_casida(&operator, &doubled, blocked)
        } else if dense {
            dense_casida(&operator, &doubled, blocked)
        } else {
            match blocked {
                Some(blocked) => super::roots(blocked, &doubled),
                None => super::roots(&operator, &doubled),
            }
        }
    };
    // A search inside exactly separated blocks can find its preconditioned corrections already in
    // its subspace where the mixed one did not: the whole operator is solved then, with the reason.
    let ((mut solved, count), blocked, not_blocked) = match blocked {
        Some(b) => match solve(Some(&b)) {
            Ok(found) => (found, Some(b), not_blocked),
            Err(error) => (
                solve(None)?,
                None,
                Some(format!("the search by irrep failed ({error})")),
            ),
        },
        None => (solve(None)?, None, not_blocked),
    };
    if let Some(blocked) = &blocked {
        solved.plus = blocked.canonical(&solved.plus);
        solved.minus = blocked.canonical(&solved.minus);
    }
    let (m, o, v) = (operator.m, operator.o, operator.v);
    let (co, cv) = (
        operator.orbitals.columns(0, o),
        operator.orbitals.columns(o, v),
    );
    let spinor = |matrices: [DMatrix<R>; 3]| -> [DMatrix<Complex<R>>; 3] {
        matrices.map(|r| {
            let mut out = DMatrix::zeros(2 * m, 2 * m);
            noncollinear::assemble_into(&mut out, &[r.map(|x| Complex::new(x, R::ZERO))], m);
            co.adjoint() * out * cv
        })
    };
    let dipoles = spinor(position_integrals(integrals, [0.; 3])?);
    let gradients = spinor(gradient_integrals(integrals)?);
    // `sum_ia w_ia X_ia +- conj(sum_ia w_ia Y_ia)`.
    let zero = Complex::new(R::ZERO, R::ZERO);
    let moment = |w: &[DMatrix<Complex<R>>; 3],
                  x: &DMatrix<Complex<R>>,
                  y: &DMatrix<Complex<R>>,
                  sign: R|
     -> [Complex<R>; 3] {
        std::array::from_fn(|axis| {
            let (wx, wy) = (
                w[axis].zip_fold(x, zero, |acc, a, b| acc + a * b),
                w[axis].zip_fold(y, zero, |acc, a, b| acc + a * b),
            );
            wx + wy.conj() * sign
        })
    };
    let mut lowdin = DMatrix::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(
        &mut lowdin,
        &[integrals.lowdin.map(|x| Complex::new(x, R::ZERO))],
        m,
    );
    let mut spinors = Spinors {
        transition_dipoles: vec![],
        transition_velocities: vec![],
        plus: vec![],
        minus: vec![],
        atomic_orbitals: lowdin * &operator.orbitals,
    };
    let mut out = Excitations {
        approximation: request.approximation,
        spin: Spin::Spinor,
        coupling: request.coupling,
        functional: reference.functional.clone(),
        energies: vec![],
        oscillator_strengths: vec![],
        transition_dipoles: vec![],
        transition_velocities: vec![],
        velocity_oscillator_strengths: vec![],
        plus: vec![],
        minus: vec![],
        transitions: vec![],
        nto_weights: vec![],
        one_center_hartree: None,
        one_center_xc: None,
        channels: vec![Channel {
            occupied: o,
            virtual_orbitals: v,
            orbital_energies: operator.energies.clone(),
            atomic_orbitals: DMatrix::zeros(0, 0),
        }],
        spin_squared: None,
        reference_spin_squared: None,
        requested: request.num_states,
        added: 0,
        residuals: vec![],
        iterations: solved.iterations,
        applications: solved.applications,
        products: solved.products,
        work: solved.work,
        symmetry: super::ExcitationSymmetry::unavailable(
            "a spinor reference needs the double group, which is not available",
        ),
        spinor: None,
    };
    // The states of the group of equal roots being read, `h`-orthonormal.
    let mut group: Vec<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> = vec![];
    let half = Complex::new(R::constant(0.5), R::ZERO);
    // Everything a state reports, from its amplitudes `(x, y)` at the energy `omega`.
    let describe = |omega: R, x: &Matrix<R>, y: &Matrix<R>| -> Result<Described<R>> {
        let dipole = moment(&dipoles, x, y, R::ONE);
        let velocity = moment(&gradients, x, y, -R::ONE);
        let (plus, minus) = (x + y, x - y);
        let mut transitions: Vec<Transition<R>> = (0..o)
            .flat_map(|i| (0..v).map(move |a| (i, a)))
            .map(|(i, a)| Transition {
                channel: 0,
                occupied: i,
                virtual_orbital: o + a,
                weight: (plus[(i, a)].conj() * minus[(i, a)]).re,
            })
            .collect();
        properties::keep_dominant(&mut transitions);
        let (values, _) = eigen(&plus * plus.adjoint())?;
        let positive = |w: R| RealField::max(w, R::ZERO);
        let total: R = values.iter().map(|&w| positive(w)).sum();
        Ok(Described {
            oscillator: R::constant(2. / 3.)
                * omega
                * dipole.iter().map(|z| z.norm_sqr()).sum::<R>(),
            velocity_oscillator: R::constant(2. / 3.)
                * velocity.iter().map(|z| z.norm_sqr()).sum::<R>()
                / omega,
            transitions,
            nto_weights: values.iter().rev().map(|&w| positive(w) / total).collect(),
            dipole,
            velocity,
            plus,
            minus,
        })
    };
    for j in 0..count {
        let omega = solved.values[j];
        let column = |matrix: &DMatrix<R>| -> Vec<R> { matrix.column(j).iter().copied().collect() };
        let (p, q) = (
            operator.amplitudes(&column(&solved.plus)),
            operator.amplitudes(&column(&solved.minus)),
        );
        // A group of equal roots, chained as `roots` completes them: a root of another value is
        // already `h`-orthogonal to the group, so a wide group only costs projections.
        if j == 0 || omega - solved.values[j - 1] >= R::constant(super::DEGENERATE_ROOTS) {
            group.clear();
        }
        let (mut x, mut y) = ((&p + &q) * half, (&p - &q) * half);
        for (gx, gy) in &group {
            let c = gx.dotc(&x) - gy.dotc(&y).conj();
            x -= gx * c;
            y -= gy * c.conj();
        }
        let norm = x.norm_squared() - y.norm_squared();
        // `h(s, s) = P . Q = 1` for a root; a partner (or a combination of the group's states)
        // leaves nothing but the solver's residual: its leftover is the square of the admixture
        // of a neighboring level, `(residual / gap)^2` (1e-3 for the argon `3p -> 4s` states, 3e-2
        // eV apart, at the default tolerance, where `1e-6` read the partner as a second state),
        // while a state of another direction keeps the whole norm. Half separates the two.
        if norm < R::constant(0.5) {
            continue;
        }
        let scale = Complex::new(norm.sqrt().recip(), R::ZERO);
        let (x, y) = (x * scale, y * scale);
        let state = describe(omega, &x, &y)?;
        out.energies.push(omega);
        out.oscillator_strengths.push(state.oscillator);
        out.velocity_oscillator_strengths
            .push(state.velocity_oscillator);
        out.transitions.push(state.transitions);
        out.nto_weights.push(state.nto_weights);
        out.residuals.push(solved.residuals[j]);
        spinors.transition_dipoles.push(state.dipole);
        spinors.transition_velocities.push(state.velocity);
        group.push((x, y));
        spinors.plus.push(state.plus);
        spinors.minus.push(state.minus);
    }
    // The double-group irreps of the states: each group of equal roots is turned into the
    // eigenvectors of the generators (the same root space), and every quantity of a turned state
    // is read again from its amplitudes.
    let adapted = super::spinor_labels::adapt(
        integrals,
        &operator.orbitals,
        o,
        &out.energies,
        &spinors.plus,
        &spinors.minus,
    )?;
    for (first, vectors) in &adapted.rotations {
        let members: Vec<(Matrix<R>, Matrix<R>)> = (0..vectors.ncols())
            .map(|a| {
                let (p, q) = (&spinors.plus[first + a], &spinors.minus[first + a]);
                ((p + q) * half, (p - q) * half)
            })
            .collect();
        for j in 0..vectors.ncols() {
            let mut x = Matrix::<R>::zeros(o, v);
            let mut y = Matrix::<R>::zeros(o, v);
            for (a, (xa, ya)) in members.iter().enumerate() {
                x += xa * vectors[(a, j)];
                y += ya * vectors[(a, j)].conj();
            }
            let at = first + j;
            let state = describe(out.energies[at], &x, &y)?;
            out.oscillator_strengths[at] = state.oscillator;
            out.velocity_oscillator_strengths[at] = state.velocity_oscillator;
            out.transitions[at] = state.transitions;
            out.nto_weights[at] = state.nto_weights;
            spinors.transition_dipoles[at] = state.dipole;
            spinors.transition_velocities[at] = state.velocity;
            spinors.plus[at] = state.plus;
            spinors.minus[at] = state.minus;
        }
    }
    out.symmetry = adapted.symmetry;
    match &blocked {
        Some(blocked) => {
            out.symmetry.blocked = true;
            out.symmetry.leakage = Some(blocked.leakage.report());
        }
        None => out.symmetry.reason = out.symmetry.reason.take().or(not_blocked),
    }
    // Each state is two real roots (its amplitude and `i` times it). At float32 a state whose
    // symmetry keeps it out of the starting subspace is reached from rounding, and Davidson may
    // converge one of its two roots only: the root still is the whole state (its partner is the
    // same state times `i`, an exact root with the same residual), which the projection above
    // keeps once. A float32 tilted-moment PBE H2+ found 7 real roots, the lowest state's partner
    // missing, for 4 states. What is never a solve is more real roots than the states hold.
    let paired = if R::TOLERANCE_UNIT > R::ZERO {
        2 * out.energies.len() >= count
    } else {
        2 * out.energies.len() == count
    };
    if !paired {
        return Err(mandacaru_math::Error::Kernel(format!(
            "{count} real roots of the spinor response gave {} states, not {}: a root and its \
             partner were not both found; tighten the tolerance",
            out.energies.len(),
            count / 2
        )));
    }
    out.added = out.energies.len().saturating_sub(request.num_states);
    out.spinor = Some(spinors);
    Ok(out)
}
