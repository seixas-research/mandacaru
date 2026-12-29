//! The PAW-LCAO supercell of the Bloch methods, from the crystal setup.
//!
//! The `n1 x n2 x n3` supercell of a Gamma-centered mesh is built from the crystal's own
//! [`PeriodicSetup`] at that mesh, so every PAW fact (datasets, filtered shells, projectors,
//! Bloch-style compensation, Gaussian ions) has one owner. The supercell function of cell `R`
//! and primitive function `mu` is the image sum `chi_{R mu} = (1/N) sum_k e^{-ik.R} chi_{mu k}`
//! of the Bloch sums `chi_{mu k} = sum_L e^{ik.L} chi_mu(r - L)`: the primitive function moved by
//! `R` and summed over the supercell's images. Its one-body blocks fold the per-k matrices,
//!
//! `X_{R mu, R' nu} = (1/N) sum_k e^{ik.(R - R')} X_{mu nu}(k)`,
//!
//! for the overlap `S`, the fixed one-body operator `fixed(k) = T + V_sr + C D_ion C^H` and the
//! projections `C_{R mu, R' i}` onto the projector `i` of the atoms of cell `R'`, folded the same
//! way. On a Gamma-centered mesh the mesh is closed under `k -> -k`; the basis functions are
//! real, so `S(-k) = S(k)^*` and `fixed(-k) = fixed(k)^*` and the folded `S` and `fixed` are
//! real (their imaginary parts are measured and refused above [`REAL_TOLERANCE`]). The
//! projectors carry complex harmonics (`C(-k) = C(k)^* Pi^T`, `Pi` the signed permutation
//! `m -> -m`), so the folded projections stay complex, in the projector layout of the crystal's
//! moment blocks.
//!
//! The crystal's per-k blocks (the Bloch samples, the overlap, `fixed`, the projections, the
//! Lowdin matrix and the bare operator) are built at one point of each pair `{k, -k}` and at
//! each self-conjugate point, and the partner's are their conjugates
//! ([`mandacaru_periodic::pairing`]; in the crystal's complex-harmonic rows the conjugation
//! carries the signed permutation of `m -> -m`). A spin-orbit, a magnetic or a hybrid crystal
//! builds every point, [`PawSupercell::pairing`] says why. The explicit one-body force
//! ([`one_body_gradient`]) contracts the same points, each weighted by its pair (`2/N`, or `1/N`
//! for a self-conjugate point), and the two-body force reads every point of the mesh (its pair
//! engine takes the list of `N`). [`PawSupercell::unfold`] is the
//! inverse at a mesh point,
//! `X(k) = sum_{R'} e^{-ik.(R - R')} X_{R mu, R' nu}` for any `R` (the blocks depend on `R - R'`
//! only): the crystal's `S(k)` and `fixed(k)` are recovered from the supercell blocks to 1e-12.
//!
//! The Hamiltonian of the quantum methods is built on it
//! ([`MolecularIntegrals::paw_supercell`]):
//! - the one-body operator `h(k)` is the crystal's bare operator
//!   ([`mandacaru_periodic::solver::bare_hamiltonian`]: `fixed(k)`, the field of the Gaussian ions on
//!   the grid and the couplings of the compensation charges to the ions), folded like `S`;
//! - the two-body integrals are the PAW pair densities of the supercell's Lowdin functions with
//!   the periodic kernel `4 pi / G^2`, `G = 0` dropped
//!   ([`mandacaru_periodic::wannier::downfold::basis`]), factored by the pivoted Cholesky;
//! - the constants are the crystal's ion-ion energy per cell (`eion + ion_constant`) times the
//!   cells, and the Madelung term `1/2 N_e v_M` of the supercell (the exchange's `G = 0`, as on
//!   the all-electron supercell).
//!
//! The dataset coupling in `fixed(k)` is screened by the reference atom (Kohn-Sham); `h` takes
//! the molecular PAW Hartree-Fock one-center operator in its place
//! ([`mandacaru_periodic::wannier::downfold::basis::hartree_fock_onsite`], `C(k) Delta C(k)^H`: the
//! reference screening removed, the frozen core's exchange with the valence added), so a
//! frozen core without core states (or with a partially filled subshell) is refused by name, as in
//! the molecule.
//!
//! A spin-orbit dataset (`lda-fr`, `pbe-fr`) folds the crystal's spin-orbit term the same way
//! ([`PawSupercell::spin_orbit`]: `2 N m` spin-major, complex Hermitian, spin blocks `(s, t)` of
//! `K(k)^{st}` in the real rows); the Hamiltonian is then a spinor one: the core operator of
//! `ghf` adds it ([`crate::spinor_dft::spin_orbit_term`]), the Coulomb factors stay
//! the spin-traced real ones, and collinear Hartree-Fock refuses it by name. Its analytic force
//! ([`spinor_mean_field_gradient`]) and crystal stress ([`mean_field_stress`]) differentiate the
//! folded spin-orbit term as well.
//!
//! At `precision="float32"` the supercell's function stacks are stored in float32 (rounded once
//! from the float64 sums its one-body blocks are formed from).
use super::super::{integrals::Translations, invalid, MolecularIntegrals, SpatialGrid};
use super::{madelung_constant_in, Supercell};
use crate::real::MolecularReal;
use mandacaru_basis::{Basis, Orbital, Radial};
use mandacaru_math::archive::Scalar;
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::spline::Cubic;
use mandacaru_math::storage::MatrixSource;
use mandacaru_math::storage::RealSamples;
use mandacaru_math::{product, Context, Geometry, LengthUnit, Real, Result};
use mandacaru_models::spin::SpinRep;
use mandacaru_periodic::pairing::{Conjugation, Pairing};
use mandacaru_periodic::real::PeriodicReal;
use mandacaru_periodic::setup::PeriodicSetup;
use mandacaru_periodic::solver::Solvable;
use mandacaru_periodic::wannier::downfold::SupercellEngine;
use mandacaru_periodic::{solver::bare_hamiltonian, Crystal, KPoint};
use mandacaru_periodic::{
    wannier::downfold::basis::basis_samples, wannier::downfold::basis::hartree_fock_onsite,
    wannier::downfold::basis::BasisCoulomb, wannier::downfold::basis::CoulombForms,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;
use std::sync::Arc;

/// `U` with `chi^real = chi U`: per shell (the functions of one atom and one radial table), the
/// real harmonics `Y_l0`, `sqrt(2) (-1)^m Re Y_lm` (labeled `m > 0`) and `sqrt(2) (-1)^m Im Y_lm`
/// (labeled `-m`) from the complex Condon-Shortley `Y_{l,+-m}` (`Y_{l,-m} = (-1)^m Y_lm^*`).
pub(crate) fn real_harmonics<R: Real>(
    description: &mandacaru_periodic::description::Description,
    m: usize,
) -> Result<DMatrix<Complex<R>>> {
    let (atom, table, label) = (
        &description.function_atom,
        &description.function_table,
        &description.function_m,
    );
    if atom.len() != m || table.len() != m || label.len() != m {
        return Err(invalid(
            "the crystal's basis description does not list its functions",
        ));
    }
    let partner = |mu: usize, wanted: i32| {
        (0..m).find(|&nu| atom[nu] == atom[mu] && table[nu] == table[mu] && label[nu] == wanted)
    };
    let half = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    let mut out = DMatrix::<Complex<R>>::zeros(m, m);
    for mu in 0..m {
        let value = label[mu];
        if value == 0 {
            out[(mu, mu)] = Complex::new(R::ONE, R::ZERO);
            continue;
        }
        let a = value.abs();
        let sign = if a % 2 == 0 { R::ONE } else { -R::ONE };
        let (Some(plus), Some(minus)) = (partner(mu, a), partner(mu, -a)) else {
            return Err(invalid(
                "a shell of the crystal's basis lacks the m partner of a function",
            ));
        };
        if value > 0 {
            out[(plus, mu)] = Complex::new(sign * half, R::ZERO);
            out[(minus, mu)] = Complex::new(half, R::ZERO);
        } else {
            out[(minus, mu)] = Complex::new(R::ZERO, half);
            out[(plus, mu)] = Complex::new(R::ZERO, -sign * half);
        }
    }
    Ok(out)
}

/// The largest imaginary part a folded block may keep (relative to its largest entry).
pub const REAL_TOLERANCE: f64 = 1e-10;

/// The largest imaginary part a folded block may keep at float32 (relative to its largest
/// entry): the crystal's per-k blocks of a float32 setup carry float32 rounding, a few
/// hundred times the float32 epsilon at most (the H2 chain's folded one-body operator keeps
/// 3.6e-7), so the float64 tolerance cannot be met and a time-reversal violation is told from
/// the rounding by this one.
pub const REAL_TOLERANCE_FLOAT32: f64 = 1e-5;

/// [`REAL_TOLERANCE`] of the precision of `setup`.
fn real_tolerance(setup: &PeriodicSetup) -> f64 {
    match setup.precision {
        mandacaru_math::storage::Precision::Float32 => REAL_TOLERANCE_FLOAT32,
        mandacaru_math::storage::Precision::Float64 => REAL_TOLERANCE,
    }
}

/// Where a Hamiltonian comes from ([`MolecularIntegrals::kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HamiltonianKind {
    /// An all-electron molecule (numerical or Gaussian orbitals).
    AllElectronMolecule,
    /// A PAW-LCAO molecule (`molecular::paw`).
    PawMolecule,
    /// The all-electron supercell of a Gaussian recipe on the uniform grid
    /// (`molecular::periodic`).
    AllElectronSupercell,
    /// The PAW-LCAO supercell of the crystal setup (this module).
    PawSupercell,
}

/// The unit phase `exp(i angle)` of an angle (a float64 geometric number, rounded once into `R`).
fn unit_phase<R: Real>(angle: R) -> Complex<R> {
    Complex::new(
        nalgebra::ComplexField::cos(angle),
        nalgebra::ComplexField::sin(angle),
    )
}

/// `turns 2 pi k . (R - R')` in the scalar `R`: `k` (fractional), the two cells and `2 pi` each
/// rounded once, the sum and the products formed in `R`.
fn bloch_angle<R: Real>(turns: f64, k: [f64; 3], cell: [usize; 3], other: [usize; 3]) -> R {
    let dot = (0..3).fold(-R::ZERO, |sum, a| {
        sum + R::constant(k[a]) * (R::constant(cell[a] as f64) - R::constant(other[a] as f64))
    });
    R::constant(2. * turns) * R::constant(PI) * dot
}

/// The modulus of a complex number of the scalar `R`.
fn modulus<R: Real>(z: Complex<R>) -> R {
    nalgebra::ComplexField::hypot(z.re, z.im)
}

/// The scalar `R` is the precision of `setup`: a supercell is formed in the scalar of its setup.
fn require_scalar<R: Real>(setup: &PeriodicSetup) -> Result<()> {
    if setup.precision != R::PRECISION {
        return Err(invalid(
            "a PAW-LCAO supercell is formed in the precision of its crystal setup: build the \
             supercell in the scalar the setup was made at",
        ));
    }
    Ok(())
}

/// The one-body blocks of the PAW-LCAO supercell of a Gamma-centered mesh, in the scalar `R` of
/// its crystal setup.
pub struct PawSupercell<R: PeriodicReal = f64> {
    pub mesh: [usize; 3],
    /// The primitive cell of every supercell cell, the first index slowest.
    pub cells: Vec<[usize; 3]>,
    /// The mesh points, fractional, in the order of `cells` (`j_i / n_i`).
    pub kpoints: Vec<[f64; 3]>,
    /// Which mesh points the crystal's blocks were built at and which are the conjugates of a
    /// partner's ([`Pairing::reason`] says why a mesh that could be paired was built whole).
    pub pairing: Pairing,
    /// Basis functions and projectors of the primitive cell.
    pub m: usize,
    pub p: usize,
    /// `(N m) x (N m)`, the supercell function `R mu` at row `R m + mu`.
    pub overlap: DMatrix<R>,
    /// `fixed(k)` folded, `(N m) x (N m)`.
    pub fixed: DMatrix<R>,
    /// `(N m) x (N p)`, the projector `i` of the atoms of cell `R'` at column `R' p + i`.
    pub projections: DMatrix<Complex<R>>,
    /// The crystal's bare one-body operator `h(k)` folded, `(N m) x (N m)`. A spin-orbit setup
    /// keeps here the scalar part (`fixed(k)`, the ions and the one-center operator: the same on
    /// both spins); its spin-orbit term is [`Self::spin_orbit`].
    pub one_body: DMatrix<R>,
    /// The spin-orbit term of a spin-orbit setup (`None` otherwise): the crystal's
    /// `KPoint::spin_orbit` folded like `S`, `(2 N m) x (2 N m)`, complex Hermitian, spin-major
    /// (the spin block `(s, t)` at `(s N m, t N m)`), in the real rows of the supercell.
    pub spin_orbit: Option<DMatrix<Complex<R>>>,
    /// The crystal's per-k blocks the supercell folds, one per mesh point, in the real rows
    /// (`overlap`, `fixed`, `projections`: `U^H X U`, `U^H C`; `psi` and `spin_orbit` stay in the
    /// crystal's rows).
    pub points: Vec<KPoint<R>>,
    /// `U`, `m x m`: the real harmonics of every shell from the crystal's complex
    /// (Condon-Shortley) ones, `chi^real_mu = sum_nu chi_nu U_{nu mu}`.
    pub harmonics: DMatrix<Complex<R>>,
    /// The primitive crystal (its electrostatics, moment blocks and Bloch sums).
    pub crystal: Crystal<R>,
    /// The ion-ion energy of the supercell, `N (eion + ion_constant)` (Hartree).
    pub ions: R,
    /// Valence electrons of the supercell.
    pub electrons: usize,
}

impl PawSupercell<f64> {
    /// The supercell of `mesh` from the float64 crystal `setup` ([`PawSupercell::new_in`] at
    /// `f64`).
    pub fn new(ctx: &Context, setup: &PeriodicSetup, mesh: [usize; 3]) -> Result<Self> {
        Self::new_in(ctx, setup, mesh)
    }
}

impl<R: PeriodicReal> PawSupercell<R>
where
    Complex<R>: Scalar,
{
    /// The supercell of `mesh` from the crystal `setup` (its own k-points are not used: the
    /// blocks are formed at the Gamma-centered mesh), all in the scalar `R` of the setup. A
    /// spin-orbit setup also folds the crystal's spin-orbit term ([`Self::spin_orbit`]).
    /// Refused: a zero mesh size, a setup of the other precision.
    pub fn new_in(ctx: &Context, setup: &PeriodicSetup, mesh: [usize; 3]) -> Result<Self> {
        require_scalar::<R>(setup)?;
        let pairing = mesh_pairing(ctx, setup, mesh)?;
        let (cells, kpoints) = mesh_points(&mesh)?;
        let count = cells.len();
        let crystal = setup.build_in::<R>(ctx)?;
        // The crystal's basis carries complex harmonics; the supercell's functions are real.
        let description = setup.description.as_ref().ok_or_else(|| {
            invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
        })?;
        let computed = pairing.computed();
        let at: Vec<[f64; 3]> = computed.iter().map(|&index| kpoints[index]).collect();
        let weights = vec![1. / count as f64; at.len()];
        let built = setup.matrices_at::<R>(ctx, &at, &weights)?;
        let (m, p) = match built.first() {
            Some(point) => (point.overlap.nrows(), point.projections.ncols()),
            None => return Err(invalid("the mesh has no point")),
        };
        let harmonics = real_harmonics::<R>(description, m)?;
        // The bare operator of the crystal's rows, with the one-center Hartree-Fock operator in
        // place of the reference atom's screening (and the frozen cores' exchange with the
        // valence), formed at the computed points; every other point's is the conjugate of its
        // partner's. Then every block in the real rows.
        let onsite = hartree_fock_onsite(&crystal)?;
        let mut operators = Vec::with_capacity(built.len());
        for point in built {
            let h = bare_hamiltonian(&crystal, &point)?
                + &point.projections * &onsite * point.projections.adjoint();
            operators.push((point, h));
        }
        let conjugation = Conjugation::of(description)?;
        let cartesian = setup.cartesian_kpoints(&kpoints)?;
        let listed = pairing.expand(operators, |(source, h), index| {
            Ok((
                conjugation.point(
                    ctx,
                    source,
                    kpoints[index],
                    cartesian[index],
                    R::constant(1. / count as f64),
                )?,
                conjugation.operator(h)?,
            ))
        })?;
        let (mut points, crystal_rows): (Vec<KPoint<R>>, Vec<DMatrix<Complex<R>>>) =
            listed.into_iter().unzip();
        let mut bare = Vec::with_capacity(count);
        // A spin-orbit crystal: `bare_hamiltonian` is the scalar operator (the same on both spins);
        // its spin-orbit term, `2m x 2m` in the crystal's rows, is carried apart as four blocks in
        // the real rows.
        let mut spin_blocks: Vec<[DMatrix<Complex<R>>; 4]> = Vec::new();
        for (point, h) in points.iter_mut().zip(crystal_rows) {
            bare.push(harmonics.adjoint() * h * &harmonics);
            point.overlap = harmonics.adjoint() * &point.overlap * &harmonics;
            point.fixed = harmonics.adjoint() * &point.fixed * &harmonics;
            point.projections = harmonics.adjoint() * &point.projections;
            if setup.spinor {
                let soc = point
                    .spin_orbit
                    .as_ref()
                    .ok_or_else(|| invalid("a spin-orbit crystal point has no spin-orbit term"))?;
                if soc.shape() != (2 * m, 2 * m) {
                    return Err(invalid("the spin-orbit term of a crystal point is 2m x 2m"));
                }
                let rows = |s: usize, t: usize| {
                    harmonics.adjoint() * soc.view((s * m, t * m), (m, m)) * &harmonics
                };
                spin_blocks.push([rows(0, 0), rows(0, 1), rows(1, 0), rows(1, 1)]);
            }
        }
        // The dense blocks this holds outside the context's buffers (a spin-orbit crystal: the
        // four spin blocks of the term and the folded `2 N m` square).
        let width = std::mem::size_of::<R>();
        let _held = ctx.reserve(product(&[count, count, m, m + m + p, width])?)?;
        let _held_spin = if setup.spinor {
            Some(ctx.reserve(product(&[count, count, m, m, 4 * 2 * width * 3])?)?)
        } else {
            None
        };
        let fold = |blocks: Vec<&DMatrix<Complex<R>>>, columns: usize| -> DMatrix<Complex<R>> {
            let mut out = DMatrix::<Complex<R>>::zeros(count * m, count * columns);
            for (r, cell) in cells.iter().enumerate() {
                for (s, other) in cells.iter().enumerate() {
                    let mut block = DMatrix::<Complex<R>>::zeros(m, columns);
                    for (index, k) in kpoints.iter().enumerate() {
                        let phase = unit_phase::<R>(bloch_angle(1., *k, *cell, *other));
                        block += blocks[index] * phase;
                    }
                    block /= Complex::new(R::constant(count as f64), R::ZERO);
                    out.view_mut((r * m, s * columns), (m, columns))
                        .copy_from(&block);
                }
            }
            out
        };
        let real = |block: DMatrix<Complex<R>>, what: &str| -> Result<DMatrix<R>> {
            let imaginary = block.iter().fold(R::ZERO, |a, v| a.max(v.im.abs()));
            let largest = block.iter().fold(R::ZERO, |a, v| a.max(modulus(*v)));
            if imaginary.report() > real_tolerance(setup) * largest.report().max(1e-300) {
                return Err(invalid(format!(
                    "the folded supercell {what} keeps an imaginary part of {:e} (largest entry {:e}): its per-k blocks are not time-reversal symmetric",
                    imaginary.report(),
                    largest.report()
                )));
            }
            Ok(block.map(|v| v.re))
        };
        let overlap = real(
            fold(points.iter().map(|p| &p.overlap).collect(), m),
            "overlap",
        )?;
        let fixed = real(
            fold(points.iter().map(|p| &p.fixed).collect(), m),
            "one-body operator",
        )?;
        let projections = fold(points.iter().map(|p| &p.projections).collect(), p);
        let one_body = real(fold(bare.iter().collect(), m), "bare one-body operator")?;
        let spin_orbit = if setup.spinor {
            let size = count * m;
            let mut folded = DMatrix::<Complex<R>>::zeros(2 * size, 2 * size);
            for s in 0..2 {
                for t in 0..2 {
                    let block = fold(spin_blocks.iter().map(|b| &b[2 * s + t]).collect(), m);
                    folded
                        .view_mut((s * size, t * size), (size, size))
                        .copy_from(&block);
                }
            }
            let largest = folded.iter().fold(R::ZERO, |a, v| a.max(modulus(*v)));
            let skew = (&folded - folded.adjoint())
                .iter()
                .fold(R::ZERO, |a, v| a.max(modulus(*v)));
            if skew.report() > real_tolerance(setup) * largest.report().max(1e-300) {
                return Err(invalid(format!(
                    "the folded supercell spin-orbit term is not Hermitian (departure {:e}, largest entry {:e})",
                    skew.report(),
                    largest.report()
                )));
            }
            Some((&folded + folded.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))
        } else {
            None
        };
        let electrons = (crystal.electrons * R::constant(count as f64)).report();
        if (electrons - electrons.round()).abs() > 1e-8 {
            return Err(invalid(
                "the supercell's valence electron count is not integral",
            ));
        }
        let ions = R::constant(count as f64) * (crystal.eion + crystal.ion_constant);
        Ok(Self {
            mesh,
            cells,
            kpoints,
            pairing,
            m,
            p,
            overlap,
            fixed,
            projections,
            one_body,
            spin_orbit,
            points,
            harmonics,
            crystal,
            ions,
            electrons: electrons.round() as usize,
        })
    }
}

impl<R: PeriodicReal> PawSupercell<R> {
    /// The kind of Hamiltonian this supercell is the seam of.
    pub fn kind(&self) -> HamiltonianKind {
        HamiltonianKind::PawSupercell
    }

    /// The number of cells of the supercell.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// A supercell matrix `x` (`(N m) x (N m)`, real rows, a density) at every mesh point in the
    /// crystal's rows, `U [sum_{R,R'} e^{-ik.(R-R')} x_{R, R'}] U^H`: `tr(x X) = sum_k (1/N) Re
    /// tr[x(k) X(k)]` for every operator `X` this supercell folds.
    pub fn fold_density(&self, x: &DMatrix<R>) -> Result<Vec<DMatrix<Complex<R>>>> {
        fold_to_mesh(&self.cells, &self.kpoints, &self.harmonics, x)
    }

    /// `X(k) = sum_{R'} e^{-ik.(R - R')} X_{R mu, R' nu}` at the fractional point `k`, from the
    /// row block of cell 0 of a folded supercell matrix `block` (`(N m) x (N columns)`, real or
    /// complex): the per-k matrix it folds, exactly at a mesh point.
    pub fn unfold<T: Copy + Into<Complex<R>> + nalgebra::Scalar>(
        &self,
        block: &DMatrix<T>,
        k: [f64; 3],
    ) -> Result<DMatrix<Complex<R>>> {
        let count = self.n_cells();
        if block.nrows() != count * self.m || block.ncols() % count != 0 {
            return Err(invalid(
                "a supercell block has N m rows and N columns per cell",
            ));
        }
        let columns = block.ncols() / count;
        let origin = self.cells[0];
        let mut out = DMatrix::<Complex<R>>::zeros(self.m, columns);
        for (s, other) in self.cells.iter().enumerate() {
            let phase = unit_phase::<R>(bloch_angle(-1., k, origin, *other));
            for i in 0..self.m {
                for j in 0..columns {
                    out[(i, j)] += block[(i, s * columns + j)].into() * phase;
                }
            }
        }
        Ok(out)
    }
}

/// The cells of the supercell of `mesh` (the first index slowest) and the Gamma-centered mesh
/// points in the same order (`j_i / n_i`, fractional).
fn mesh_points(mesh: &[usize; 3]) -> Result<(Vec<[usize; 3]>, Vec<[f64; 3]>)> {
    let count = product(mesh)?;
    let mut cells = Vec::with_capacity(count);
    let mut kpoints = Vec::with_capacity(count);
    for i in 0..mesh[0] {
        for j in 0..mesh[1] {
            for k in 0..mesh[2] {
                cells.push([i, j, k]);
                kpoints.push([
                    i as f64 / mesh[0] as f64,
                    j as f64 / mesh[1] as f64,
                    k as f64 / mesh[2] as f64,
                ]);
            }
        }
    }
    Ok((cells, kpoints))
}

/// The supercell matrix `x` (`(N m) x (N m)`, real rows) folded to every mesh point in the
/// crystal's complex-harmonic rows, `D(k) = U [sum_{R,R'} e^{-ik.(R-R')} x_{R, R'}] U^H`: the
/// density whose `sum_k (1/N) Re tr[D(k) X(k)]` is `tr(x X)` for every supercell operator `X`
/// folded from the per-k `X(k)` ([`PawSupercell::new`]). A complex `x` (one spin block of a
/// spinor density) folds the same way.
fn fold_to_mesh<R: Real, T: Copy + Into<Complex<R>> + nalgebra::Scalar>(
    cells: &[[usize; 3]],
    kpoints: &[[f64; 3]],
    harmonics: &DMatrix<Complex<R>>,
    x: &DMatrix<T>,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let m = harmonics.nrows();
    let count = cells.len();
    if x.shape() != (count * m, count * m) {
        return Err(invalid("a supercell density has N m rows and columns"));
    }
    Ok(kpoints
        .iter()
        .map(|k| {
            let mut block = DMatrix::<Complex<R>>::zeros(m, m);
            for (r, cell) in cells.iter().enumerate() {
                for (s, other) in cells.iter().enumerate() {
                    let phase = unit_phase::<R>(bloch_angle(-1., *k, *cell, *other));
                    for i in 0..m {
                        for j in 0..m {
                            block[(i, j)] += phase * x[(r * m + i, s * m + j)].into();
                        }
                    }
                }
            }
            harmonics * block * harmonics.adjoint()
        })
        .collect())
}

/// A spinor supercell matrix `x` (`2Nm x 2Nm`, spin-major, raw rows) folded to every mesh point:
/// each spin block by [`fold_to_mesh`], assembled `2m x 2m` spin-major (the crystal's spinor
/// rows).
fn fold_spinor_to_mesh<R: Real>(
    cells: &[[usize; 3]],
    kpoints: &[[f64; 3]],
    harmonics: &DMatrix<Complex<R>>,
    x: &DMatrix<Complex<R>>,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let (m, side) = (harmonics.nrows(), cells.len() * harmonics.nrows());
    if x.shape() != (2 * side, 2 * side) {
        return Err(invalid(
            "a spinor supercell density has 2 N m rows and columns",
        ));
    }
    let mut out = vec![DMatrix::<Complex<R>>::zeros(2 * m, 2 * m); kpoints.len()];
    for s in 0..2 {
        for t in 0..2 {
            let block = x.view((s * side, t * side), (side, side)).into_owned();
            for (o, folded) in out
                .iter_mut()
                .zip(fold_to_mesh(cells, kpoints, harmonics, &block)?)
            {
                o.view_mut((s * m, t * m), (m, m)).copy_from(&folded);
            }
        }
    }
    Ok(out)
}

/// The explicit derivative (`dE/dtau`, Hartree/Bohr, per primitive atom, every image moving
/// with it) of the PAW-LCAO supercell's one-body energy `tr(P h) - tr(W S) + E_ions` at the
/// fixed raw-AO density `density` and energy-weighted density `weighted` of the supercell of
/// `mesh` on `setup` ([`mandacaru_periodic::response::supercell`]): the
/// crystal's force engines at the mesh points (one point of each pair),
/// term by term. The two-body terms are not in it.
pub fn one_body_gradient<R: Solvable>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    density: &DMatrix<R>,
    weighted: &DMatrix<R>,
) -> Result<mandacaru_periodic::gradient::Breakdown>
where
    Complex<R>: Scalar,
{
    require_collinear_force(setup)?;
    let mesh = mesh_crystal::<R>(ctx, setup, mesh)?;
    let onsite = hartree_fock_onsite(&mesh.crystal)?;
    let visited = mesh.visited();
    mandacaru_periodic::response::supercell::one_body_gradient(
        &mesh.crystal,
        &fold_to_mesh(&mesh.cells, &visited, &mesh.harmonics, density)?,
        &fold_to_mesh(&mesh.cells, &visited, &mesh.harmonics, weighted)?,
        &onsite,
        &mesh.pairing,
    )
}

/// [`one_body_gradient`] of a spin-orbit supercell at the fixed raw-AO spinor density `density`
/// and energy-weighted density `weighted` (`2Nm x 2Nm`, spin-major, complex Hermitian): the
/// spin-free terms of `D_uu + D_dd` and the folded spin-orbit term, through the crystal's spinor
/// engine at the mesh points (`mandacaru_periodic::response::supercell::one_body_gradient`).
pub fn spinor_one_body_gradient<R: Solvable>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    density: &DMatrix<Complex<R>>,
    weighted: &DMatrix<Complex<R>>,
) -> Result<mandacaru_periodic::gradient::Breakdown>
where
    Complex<R>: Scalar,
{
    if !setup.spinor {
        return Err(invalid(
            "the spinor one-body gradient needs a spin-orbit supercell",
        ));
    }
    let mesh = mesh_crystal::<R>(ctx, setup, mesh)?;
    let onsite = hartree_fock_onsite(&mesh.crystal)?;
    let visited = mesh.visited();
    mandacaru_periodic::response::supercell::one_body_gradient(
        &mesh.crystal,
        &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, density)?,
        &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, weighted)?,
        &onsite,
        &mesh.pairing,
    )
}

/// [`spinor_one_body_gradient`] for crystal strain (`dE / d eps_ab`, Hartree, all 9 entries).
pub fn spinor_one_body_stress<R: Solvable>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    density: &DMatrix<Complex<R>>,
    weighted: &DMatrix<Complex<R>>,
) -> Result<mandacaru_periodic::stress_terms::Breakdown>
where
    Complex<R>: Scalar,
{
    if !setup.spinor {
        return Err(invalid(
            "the spinor one-body stress needs a spin-orbit supercell",
        ));
    }
    let mesh = mesh_crystal::<R>(ctx, setup, mesh)?;
    let onsite = hartree_fock_onsite(&mesh.crystal)?;
    let visited = mesh.visited();
    mandacaru_periodic::response::supercell::one_body_stress(
        &mesh.crystal,
        &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, density)?,
        &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, weighted)?,
        &onsite,
        &mesh.pairing,
    )
}

/// The forms of a relaxed density in factored form (`x_k = sym(U_k V_k^T)`): the pair engine
/// densifies a block of them at a time, so no `r x r` matrix of the others is held. A local
/// wrapper because `CoulombForms` (`mandacaru-periodic`) cannot be implemented for `Vec`.
pub struct FactoredForms<'a, R: MolecularReal = f64>(
    pub &'a [crate::variational_gradient::Form<R>],
);

impl<R: MolecularReal> CoulombForms<R> for FactoredForms<'_, R> {
    fn count(&self) -> usize {
        self.0.len()
    }

    fn lambda(&self, k: usize) -> R {
        self.0[k].lambda
    }

    fn dense(&self, k: usize) -> DMatrix<R> {
        self.0[k].dense()
    }
}

/// The explicit derivative (`dE/dtau`, Hartree/Bohr, per primitive atom, every image moving
/// with it) of the PAW-LCAO supercell's two-body energy `1/2 sum_k lambda_k (rho_k|rho_k)` at
/// fixed raw-AO coefficients: the Coulomb forms `(lambda_k, x_k)` (`x_k` symmetric `r x r`) over
/// the orbitals of `frame` (`(N m) x r`, raw AOs, rows `R m + mu`), as in
/// [`crate::variational_gradient::FixedDensities`]; split into the functions' and
/// the compensation shapes' motion ([`mandacaru_periodic::wannier::downfold::basis::two_body_gradient`]).
pub fn two_body_gradient<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
) -> Result<mandacaru_periodic::wannier::downfold::basis::TwoBodyGradient<R>>
where
    Complex<R>: Scalar,
{
    let MeshCrystal {
        crystal,
        cells,
        harmonics,
        ..
    } = mesh_crystal::<R>(ctx, setup, mesh)?;
    check_frame(&crystal, cells.len(), frame)?;
    let engine = SupercellEngine::new(&crystal, mesh)?;
    mandacaru_periodic::wannier::downfold::basis::two_body_gradient(
        &crystal,
        mesh,
        &crystal.points,
        &harmonics,
        frame,
        forms,
        &engine,
    )
}

/// [`two_body_gradient`] on the grid tables and the setup of an energy engine that is alive
/// (`PawSupercellSource::engine` of the integrals of the same `setup` and `mesh`), which it reads
/// instead of building its own: the same numbers, without the supercell grid's compensation
/// shapes, the setup and its FFT plan a second time. An engine built for another crystal or
/// supercell is refused by name.
pub fn two_body_gradient_on<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<mandacaru_periodic::wannier::downfold::basis::TwoBodyGradient<R>>
where
    Complex<R>: Scalar,
{
    let MeshCrystal {
        crystal,
        cells,
        harmonics,
        ..
    } = mesh_crystal::<R>(ctx, setup, mesh)?;
    check_frame(&crystal, cells.len(), frame)?;
    mandacaru_periodic::wannier::downfold::basis::two_body_gradient(
        &crystal,
        mesh,
        &crystal.points,
        &harmonics,
        frame,
        forms,
        engine,
    )
}

/// [`two_body_gradient_on`] without the one-center remainder (`onsite_contracted`), for
/// `PairAction` derivatives of `Eri::Translated`.
pub(crate) fn two_body_gradient_without_onsite_on<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<mandacaru_periodic::wannier::downfold::basis::TwoBodyGradient<R>>
where
    Complex<R>: Scalar,
{
    let MeshCrystal {
        crystal,
        cells,
        harmonics,
        ..
    } = mesh_crystal::<R>(ctx, setup, mesh)?;
    check_frame(&crystal, cells.len(), frame)?;
    mandacaru_periodic::wannier::downfold::basis::two_body_gradient_without_onsite(
        &crystal,
        mesh,
        &crystal.points,
        &harmonics,
        frame,
        forms,
        engine,
    )
}

/// [`two_body_stress`] without the one-center remainder, for `PairAction` derivatives of
/// `Eri::Translated`.
pub(crate) fn two_body_stress_without_onsite_on<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<mandacaru_periodic::wannier::downfold::basis::TwoBodyStress<R>>
where
    Complex<R>: Scalar,
{
    let MeshCrystal {
        crystal,
        cells,
        harmonics,
        ..
    } = mesh_crystal::<R>(ctx, setup, mesh)?;
    check_frame(&crystal, cells.len(), frame)?;
    mandacaru_periodic::wannier::downfold::basis::two_body_stress_without_onsite(
        &crystal,
        mesh,
        &crystal.points,
        &harmonics,
        frame,
        forms,
        engine,
    )
}

/// The two-body energy of each form, `1/2 lambda_k (rho_k|rho_k)` (their sum is the energy
/// whose derivative [`two_body_gradient`] is; Hartree; same arguments).
pub fn two_body_energies<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
) -> Result<Vec<R>>
where
    Complex<R>: Scalar,
{
    let MeshCrystal {
        crystal,
        cells,
        harmonics,
        ..
    } = mesh_crystal::<R>(ctx, setup, mesh)?;
    check_frame(&crystal, cells.len(), frame)?;
    let engine = SupercellEngine::new(&crystal, mesh)?;
    mandacaru_periodic::wannier::downfold::basis::two_body_energies(
        &crystal,
        mesh,
        &crystal.points,
        &harmonics,
        frame,
        forms,
        &engine,
    )
}

/// Metric and charge gradients along Cartesian axes plus sample count.
pub type MetricGradient<R = f64> = mandacaru_periodic::wannier::downfold::basis::MetricGradient<R>;

/// `d<phi_p|S|phi_q>/dtau_axis` of the functions of `frame` for the motion of the primitive
/// atom `atom` (three `r x r` matrices, from the derivative functions' pair densities), the same
/// from their `G = 0` charge, and the gap of the sampled Bloch sums: the gate of the derivative
/// functions against the overlap's own derivative.
pub fn metric_gradient<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    frame: &DMatrix<R>,
    atom: usize,
) -> Result<MetricGradient<R>>
where
    Complex<R>: Scalar,
{
    let MeshCrystal {
        crystal,
        cells,
        harmonics,
        ..
    } = mesh_crystal::<R>(ctx, setup, mesh)?;
    check_frame(&crystal, cells.len(), frame)?;
    let engine = SupercellEngine::new(&crystal, mesh)?;
    mandacaru_periodic::wannier::downfold::basis::metric_gradient(
        &crystal,
        mesh,
        &crystal.points,
        &harmonics,
        frame,
        atom,
        &engine,
    )
}

/// The model- and geometry-dependent crystal data prepared once for repeated fixed-density
/// gradients on the same PAW-LCAO supercell (such as the RDM-orbit Jacobian of a device force).
pub struct PreparedSupercell<R: PeriodicReal = f64> {
    mesh_crystal: MeshCrystal<R>,
    onsite: DMatrix<Complex<R>>,
    mesh: [usize; 3],
    spinor: bool,
}

impl<R: MolecularReal + Solvable> PreparedSupercell<R>
where
    Complex<R>: Scalar,
{
    pub(crate) fn new(integrals: &MolecularIntegrals<R>) -> Result<Self> {
        let source = integrals.paw_supercell.as_ref().ok_or_else(|| {
            invalid("the supercell's fixed-density gradient needs the PAW-LCAO supercell source")
        })?;
        let (setup, mesh) = (source.setup.as_ref(), source.mesh);
        let mesh_crystal = mesh_crystal::<R>(&integrals.context, setup, mesh)?;
        let onsite = hartree_fock_onsite(&mesh_crystal.crystal)?;
        Ok(Self {
            mesh_crystal,
            onsite,
            mesh,
            spinor: setup.spinor,
        })
    }
}

/// The explicit derivative of the PAW-LCAO supercell Hamiltonian's energy of fixed raw-AO
/// densities (`d/dR [tr(P h) - tr(W S) + E2 + E_ions]`, the seam of
/// [`MolecularIntegrals::fixed_density_gradient`] for [`HamiltonianKind::PawSupercell`]):
/// [`one_body_gradient`] and [`two_body_gradient`] on the integrals' own setup and mesh. Both are
/// derivatives under a collective displacement (every image of a primitive atom moving with it:
/// the only motion the crystal's engines at the mesh have), so each image of a primitive atom
/// carries `1/N` of its atom's derivative (the image average; the derivative of the energy per
/// cell is the image's value). Hartree per Bohr, the supercell's atoms (cell-major) in rows of
/// three. A model's cluster-frame response (`cluster_frame`) is refused by name: the supercell's
/// exactly degenerate clusters are refused before (`require_unsplit`).
/// The explicit stress of a PAW-LCAO supercell per primitive cell (`dE_cell / d eps_ab` in
/// Hartree and symmetric `sigma_ab = (g_ab + g_ba) / (2 Omega_cell)` in Hartree / Bohr^3), reported
/// in float64 (a Python-float interface; the sums are formed in the scalar of the calculation).
#[derive(Clone, Debug)]
pub struct SupercellStress<R: MolecularReal = f64> {
    pub sigma: [[R; 3]; 3],
    pub gradient: [[R; 3]; 3],
    pub volume: R,
    pub scheme: &'static str,
    pub terms: Vec<(&'static str, [[R; 3]; 3])>,
}

impl<R: MolecularReal> SupercellStress<R> {
    /// ASE Voigt order `[xx, yy, zz, yz, xz, xy]` (Hartree / Bohr^3).
    pub fn voigt(&self) -> [R; 6] {
        [
            self.sigma[0][0],
            self.sigma[1][1],
            self.sigma[2][2],
            self.sigma[1][2],
            self.sigma[0][2],
            self.sigma[0][1],
        ]
    }
}

pub(crate) fn fixed_density_gradient<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
) -> Result<crate::forces::Gradient<R>>
where
    Complex<R>: Scalar,
{
    let prepared = PreparedSupercell::new(integrals)?;
    fixed_with(integrals, &prepared, densities, None)
}

pub(crate) fn fixed_density_gradient_prepared<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    prepared: &PreparedSupercell<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
) -> Result<crate::forces::Gradient<R>>
where
    Complex<R>: Scalar,
{
    fixed_with(integrals, prepared, densities, None)
}

/// [`fixed_density_gradient`] of a spin-orbit supercell's relaxed densities: `densities` holds
/// the charge channel (`one`, the real spin-traced part of `spin_orbit`; `weighted`; the
/// spin-free two-body forms) and `spin_orbit` the complex raw-AO density operator (`2Nm x 2Nm`,
/// spin-major) of the same state, whose one-body part runs through
/// [`spinor_one_body_gradient`] (the spin-free terms and the folded spin-orbit term; the overlap
/// term takes `W` half in each spin block, which the doubled `S` sums back).
pub fn spinor_fixed_density_gradient<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
    spin_orbit: &DMatrix<Complex<R>>,
) -> Result<crate::forces::Gradient<R>>
where
    Complex<R>: Scalar,
{
    let prepared = PreparedSupercell::new(integrals)?;
    fixed_with(integrals, &prepared, densities, Some(spin_orbit))
}

pub(crate) fn fixed_density_stress<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
) -> Result<SupercellStress<R>>
where
    Complex<R>: Scalar,
{
    let prepared = PreparedSupercell::new(integrals)?;
    fixed_stress_with(integrals, &prepared, densities, None)
}

pub(crate) fn fixed_density_stress_prepared<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    prepared: &PreparedSupercell<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
) -> Result<SupercellStress<R>>
where
    Complex<R>: Scalar,
{
    fixed_stress_with(integrals, prepared, densities, None)
}

/// [`fixed_density_stress`] of a spin-orbit supercell's relaxed densities.
pub fn spinor_fixed_density_stress<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
    spin_orbit: &DMatrix<Complex<R>>,
) -> Result<SupercellStress<R>>
where
    Complex<R>: Scalar,
{
    let prepared = PreparedSupercell::new(integrals)?;
    fixed_stress_with(integrals, &prepared, densities, Some(spin_orbit))
}

type Checked<'a, R> = (
    &'a super::super::integrals::PawSupercellSource<R>,
    Option<DMatrix<Complex<R>>>,
);

fn validate_fixed<'a, R: MolecularReal>(
    integrals: &'a MolecularIntegrals<R>,
    prepared: &PreparedSupercell<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
    spin_orbit: Option<&DMatrix<Complex<R>>>,
) -> Result<Checked<'a, R>> {
    let source = integrals.paw_supercell.as_ref().ok_or_else(|| {
        invalid("the supercell's fixed-density derivative needs the PAW-LCAO supercell source")
    })?;
    if prepared.mesh != source.mesh || prepared.spinor != source.setup.spinor {
        return Err(invalid(
            "a prepared fixed-density derivative belongs to another supercell: prepare it again for this one",
        ));
    }
    let m = integrals.m();
    let r = densities.frame.ncols();
    if densities.one.shape() != (m, m)
        || densities.weighted.shape() != (m, m)
        || densities.frame.nrows() != m
        || densities.two.iter().any(|form| form.orbitals() != r)
    {
        return Err(invalid("fixed densities must match the basis"));
    }
    let spinor_weighted = match spin_orbit {
        None => {
            require_collinear_force(source.setup.as_ref())?;
            None
        }
        Some(p) => {
            if !prepared.spinor {
                return Err(invalid(
                    "the spinor one-body derivative needs a spin-orbit supercell",
                ));
            }
            if p.shape() != (2 * m, 2 * m) {
                return Err(invalid("a spinor density has 2m rows and columns"));
            }
            let charge = (p.view((0, 0), (m, m)) + p.view((m, m), (m, m))).map(|z| z.re);
            let scale = densities.one.iter().fold(R::ONE, |a, v| a.max(v.abs()));
            let gap = (&charge + charge.transpose()) * R::constant(0.5) - &densities.one;
            let allowed = mandacaru_math::gemm::raised_tolerance::<R>(1e-8, 64);
            if gap.iter().any(|v| v.abs() > allowed * scale) {
                return Err(invalid(
                    "the spinor density and the charge channel of the fixed densities disagree",
                ));
            }
            let half = densities
                .weighted
                .map(|v| Complex::new(R::constant(0.5) * v, R::ZERO));
            let mut weighted = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
            weighted.view_mut((0, 0), (m, m)).copy_from(&half);
            weighted.view_mut((m, m), (m, m)).copy_from(&half);
            Some(weighted)
        }
    };
    Ok((source, spinor_weighted))
}

fn fixed_with<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    prepared: &PreparedSupercell<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
    spin_orbit: Option<&DMatrix<Complex<R>>>,
) -> Result<crate::forces::Gradient<R>>
where
    Complex<R>: Scalar,
{
    let (source, spinor_weighted) = validate_fixed(integrals, prepared, densities, spin_orbit)?;
    let mesh = &prepared.mesh_crystal;
    let visited = mesh.visited();
    let one = match (spin_orbit, &spinor_weighted) {
        (Some(p), Some(weighted)) => mandacaru_periodic::response::supercell::one_body_gradient(
            &mesh.crystal,
            &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, p)?,
            &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, weighted)?,
            &prepared.onsite,
            &mesh.pairing,
        )?,
        _ => mandacaru_periodic::response::supercell::one_body_gradient(
            &mesh.crystal,
            &fold_to_mesh(&mesh.cells, &visited, &mesh.harmonics, &densities.one)?,
            &fold_to_mesh(&mesh.cells, &visited, &mesh.harmonics, &densities.weighted)?,
            &prepared.onsite,
            &mesh.pairing,
        )?,
    };
    let two = if densities.two.is_empty() {
        None
    } else {
        check_frame(&mesh.crystal, mesh.cells.len(), &densities.frame)?;
        Some(
            mandacaru_periodic::wannier::downfold::basis::two_body_gradient(
                &mesh.crystal,
                prepared.mesh,
                &mesh.crystal.points,
                &mesh.harmonics,
                &densities.frame,
                &FactoredForms(&densities.two),
                &source.engine,
            )?,
        )
    };
    let frame = match &densities.cluster_frame {
        Some(crate::frame::ClusterFrame::Supercell(terms)) if !terms.is_empty() => Some(
            super::frame::gradient(integrals, &frame_crystal(prepared, source), terms)?,
        ),
        Some(crate::frame::ClusterFrame::Molecule(_)) => {
            return Err(invalid("a molecule's frame response on a supercell"))
        }
        _ => None,
    };
    images_of(integrals, &one, two.as_ref(), frame.as_deref())
}

fn frame_crystal<'a, R: MolecularReal>(
    prepared: &'a PreparedSupercell<R>,
    source: &'a super::super::integrals::PawSupercellSource<R>,
) -> super::frame::FrameCrystal<'a, R> {
    let mesh = &prepared.mesh_crystal;
    super::frame::FrameCrystal {
        crystal: &mesh.crystal,
        mesh: prepared.mesh,
        points: &mesh.crystal.points,
        harmonics: &mesh.harmonics,
        engine: &source.engine,
    }
}

fn fixed_stress_with<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    prepared: &PreparedSupercell<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
    spin_orbit: Option<&DMatrix<Complex<R>>>,
) -> Result<SupercellStress<R>>
where
    Complex<R>: Scalar,
{
    let (source, spinor_weighted) = validate_fixed(integrals, prepared, densities, spin_orbit)?;
    let mesh = &prepared.mesh_crystal;
    let visited = mesh.visited();
    let one = match (spin_orbit, &spinor_weighted) {
        (Some(p), Some(weighted)) => mandacaru_periodic::response::supercell::one_body_stress(
            &mesh.crystal,
            &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, p)?,
            &fold_spinor_to_mesh(&mesh.cells, &visited, &mesh.harmonics, weighted)?,
            &prepared.onsite,
            &mesh.pairing,
        )?,
        _ => mandacaru_periodic::response::supercell::one_body_stress(
            &mesh.crystal,
            &fold_to_mesh(&mesh.cells, &visited, &mesh.harmonics, &densities.one)?,
            &fold_to_mesh(&mesh.cells, &visited, &mesh.harmonics, &densities.weighted)?,
            &prepared.onsite,
            &mesh.pairing,
        )?,
    };
    let two = if densities.two.is_empty() {
        None
    } else {
        check_frame(&mesh.crystal, mesh.cells.len(), &densities.frame)?;
        Some(
            mandacaru_periodic::wannier::downfold::basis::two_body_stress(
                &mesh.crystal,
                prepared.mesh,
                &mesh.crystal.points,
                &mesh.harmonics,
                &densities.frame,
                &FactoredForms(&densities.two),
                &source.engine,
            )?,
        )
    };
    let frame = match &densities.cluster_frame {
        Some(crate::frame::ClusterFrame::Supercell(terms)) if !terms.is_empty() => Some(
            super::frame::strain(integrals, &frame_crystal(prepared, source), terms)?,
        ),
        Some(crate::frame::ClusterFrame::Molecule(_)) => {
            return Err(invalid("a molecule's frame response on a supercell"))
        }
        _ => None,
    };
    let cluster = match &densities.cluster_frame {
        Some(crate::frame::ClusterFrame::Supercell(terms)) => terms.as_slice(),
        _ => &[],
    };
    let pins = pin_stress(
        integrals,
        &PinDensities {
            one: &densities.one,
            weighted: &densities.weighted,
            frame: &densities.frame,
            two: &densities.two,
            spin_orbit,
            cluster,
        },
    )?;
    // The electrons of the state (a charged cell has other than the neutral count), `tr(P S)`.
    let electrons = densities
        .one
        .iter()
        .zip(integrals.overlap.as_slice())
        .fold(R::ZERO, |sum, (p, s)| sum + *p * *s)
        .report()
        .round() as usize;
    let extra = Extra { frame, pins };
    finish_supercell_stress(
        integrals,
        prepared.mesh,
        electrons,
        &one,
        two.as_ref(),
        extra,
    )
}

/// The terms of the stress that are not sums over the one-body and two-body derivatives.
struct Extra<R> {
    /// The cluster frame's operators (supercell total).
    frame: Option<[[R; 3]; 3]>,
    /// The pins that follow the grid (per cell).
    pins: Option<[[R; 3]; 3]>,
}

/// What the strain derivative of the grid-following pins reads: raw-basis densities of the state.
struct PinDensities<'a, R: MolecularReal> {
    one: &'a DMatrix<R>,
    weighted: &'a DMatrix<R>,
    frame: &'a DMatrix<R>,
    two: &'a [crate::variational_gradient::Form<R>],
    spin_orbit: Option<&'a DMatrix<Complex<R>>>,
    cluster: &'a [(usize, DMatrix<R>)],
}

/// The energy of the fixed densities `d`, `tr(P h) - tr(W S) + E2 + E_ions` (plus the cluster
/// frame's `tr(d W_l)`), on the supercell of `setup`: its derivative with respect to a parameter
/// of the basis is the energy's, since the state is stationary.
fn fixed_density_energy<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    setup: PeriodicSetup,
    mesh: [usize; 3],
    d: &PinDensities<'_, R>,
) -> Result<R>
where
    Complex<R>: Scalar,
{
    let moved = build::<R>(
        &integrals.context,
        Arc::new(setup),
        mesh,
        Some(integrals.cholesky_tolerance()),
    )?;
    let m = moved.m();
    let mut energy = moved.nuclear;
    for p in 0..m {
        for q in 0..m {
            let k = p * m + q;
            let h = moved.kinetic.as_slice()[k] + moved.potential.as_slice()[k];
            energy += d.one[(p, q)] * h - d.weighted[(p, q)] * moved.overlap.as_slice()[k];
        }
    }
    let source = moved
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("the pin derivative needs the PAW-LCAO supercell source"))?;
    if let Some(density) = d.spin_orbit {
        // `tr(P h^SO)` in the orthonormal frame the supercell stores the term in:
        // `P_orth = L^T S P S L` per spin block.
        let h = source
            .spin_orbit
            .as_ref()
            .ok_or_else(|| invalid("a spin-orbit supercell has no spin-orbit term"))?;
        let s = DMatrix::from_row_slice(m, m, moved.overlap.as_slice());
        let into = (&s * &moved.lowdin).map(|x| Complex::new(x, R::ZERO));
        for spin in 0..2 {
            for other in 0..2 {
                let block = density.view((spin * m, other * m), (m, m));
                let rotated = into.adjoint() * block * &into;
                for p in 0..m {
                    for q in 0..m {
                        energy += (rotated[(p, q)] * h[(other * m + q, spin * m + p)]).re;
                    }
                }
            }
        }
    }
    if !d.two.is_empty() {
        let prepared = PreparedSupercell::new(&moved)?;
        let mesh_crystal = &prepared.mesh_crystal;
        for value in mandacaru_periodic::wannier::downfold::basis::two_body_energies(
            &mesh_crystal.crystal,
            mesh,
            &mesh_crystal.crystal.points,
            &mesh_crystal.harmonics,
            d.frame,
            &FactoredForms(d.two),
            &source.engine,
        )? {
            energy += value;
        }
    }
    if !d.cluster.is_empty() {
        energy += super::frame::value(&moved, d.cluster)?;
    }
    Ok(energy)
}

/// `dE_cell/d eps_ab` through the pins that follow the grid spacing `h = max_i |a_i| / N_i`
/// (the basis filter at its Nyquist wave vector and the ion width): the central difference in
/// `ln h` of [`fixed_density_energy`], times `d ln h / d eps_ab = n_a n_b` of the cell vector that
/// sets `h` (their mean when several do, where the energy has a kink). `None` when every pin was
/// requested.
fn pin_stress<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    d: &PinDensities<'_, R>,
) -> Result<Option<[[R; 3]; 3]>>
where
    Complex<R>: Scalar,
{
    let source = integrals
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("the pin derivative needs the PAW-LCAO supercell source"))?;
    let (setup, mesh) = (source.setup.as_ref(), source.mesh);
    if !setup.follows_grid() {
        return Ok(None);
    }
    // About the cube root of the scalar's rounding.
    let step = if R::EPS.report() < 1e-10 { 1e-4 } else { 1e-2 };
    let at = |factor: f64| {
        fixed_density_energy(
            integrals,
            setup.at_spacing_factor(&integrals.context, factor)?,
            mesh,
            d,
        )
    };
    let difference = at(1. + step)? - at(1. - step)?;
    let width = (1. + step).ln() - (1. - step).ln();
    let cells = product(&mesh)? as f64;
    let slope = difference / R::constant(width * cells);
    // The cell vectors of the primitive cell that set the spacing.
    let columns: Vec<(f64, [f64; 3])> = (0..3)
        .map(|i| {
            let v: [f64; 3] = std::array::from_fn(|a| setup.lattice[(a, i)]);
            let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            (
                length / setup.pins.grid_shape[i] as f64,
                v.map(|x| x / length),
            )
        })
        .collect();
    let spacing = columns.iter().fold(0f64, |h, c| h.max(c.0));
    let setting: Vec<[f64; 3]> = columns
        .iter()
        .filter(|c| c.0 >= spacing * (1. - 1e-9))
        .map(|c| c.1)
        .collect();
    let share = 1. / setting.len() as f64;
    Ok(Some(std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            slope * R::constant(share * setting.iter().map(|n| n[a] * n[b]).sum::<f64>())
        })
    })))
}

fn finish_supercell_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    mesh: [usize; 3],
    electrons: usize,
    one: &mandacaru_periodic::stress_terms::Breakdown,
    two: Option<&mandacaru_periodic::wannier::downfold::basis::TwoBodyStress<R>>,
    extra: Extra<R>,
) -> Result<SupercellStress<R>> {
    let cells = product(&mesh)? as f64;
    let cell = integrals.geometry.cell();
    let flat: [f64; 9] = std::array::from_fn(|i| cell[i / 3][i % 3]);
    let supercell_volume = nalgebra::Matrix3::from_row_slice(&flat).determinant().abs();
    let cell_volume = supercell_volume / cells;
    let ewald = mandacaru_periodic::ewald::EwaldIn::<R>::new(
        &integrals.context,
        &[[0.; 3]],
        &[1.],
        flat,
        super::EWALD_ACCURACY,
        None,
    )?
    .evaluate(&integrals.context)?;
    let ne_cell = R::constant(electrons as f64) / R::constant(cells);
    // The Madelung term is a constant of the cell (the Ewald sum of one unit charge).
    let madelung: [[R; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| ne_cell * R::constant(supercell_volume) * ewald.stress[a * 3 + b])
    });
    let count = R::constant(cells);
    let scale = |t: &[[R; 3]; 3]| -> [[R; 3]; 3] {
        std::array::from_fn(|a| std::array::from_fn(|b| t[a][b] / count))
    };
    let mut terms = Vec::new();
    let mut gradient = madelung;
    for (name, values) in one.terms() {
        if values.iter().flatten().any(|v| *v != 0.) {
            let scaled = scale(&std::array::from_fn(|a| {
                std::array::from_fn(|b| R::constant(values[a][b]))
            }));
            for a in 0..3 {
                for b in 0..3 {
                    gradient[a][b] += scaled[a][b];
                }
            }
            terms.push((name, scaled));
        }
    }
    if let Some(two) = two {
        for (name, values) in [
            ("two_body/functions", &two.functions),
            ("two_body/jacobian", &two.jacobian),
            ("two_body/kernel", &two.kernel),
            ("two_body/shapes", &two.shapes),
        ] {
            let scaled = scale(values);
            for a in 0..3 {
                for b in 0..3 {
                    gradient[a][b] += scaled[a][b];
                }
            }
            terms.push((name, scaled));
        }
    }
    if let Some(frame) = extra.frame {
        let scaled = scale(&frame);
        for a in 0..3 {
            for b in 0..3 {
                gradient[a][b] += scaled[a][b];
            }
        }
        terms.push(("frame", scaled));
    }
    if let Some(pins) = extra.pins {
        for a in 0..3 {
            for b in 0..3 {
                gradient[a][b] += pins[a][b];
            }
        }
        terms.push(("grid_pins", pins));
    }
    terms.push(("madelung", madelung));
    let volume = R::constant(cell_volume);
    let sigma: [[R; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| R::constant(0.5) * (gradient[a][b] + gradient[b][a]) / volume)
    });
    Ok(SupercellStress {
        sigma,
        gradient,
        volume,
        scheme: "analytic",
        terms,
    })
}

/// The supercell gradient (one row of three per supercell atom, cell-major, each image carrying
/// `1/N` of its primitive atom's derivative) of a one-body breakdown and a two-body derivative,
/// term by term.
fn images_of<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    one: &mandacaru_periodic::gradient::Breakdown,
    two: Option<&mandacaru_periodic::wannier::downfold::basis::TwoBodyGradient<R>>,
    frame: Option<&[[R; 3]]>,
) -> Result<crate::forces::Gradient<R>> {
    let source = integrals
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("the supercell's gradient needs the PAW-LCAO supercell source"))?;
    let ctx = &integrals.context;
    let (setup, mesh) = (source.setup.as_ref(), source.mesh);
    let atoms = setup.centers.len();
    let cells = product(&mesh)?;
    if integrals.geometry.numbers().len() != cells * atoms {
        return Err(invalid(
            "the supercell's atoms are not the mesh's copies of the setup's",
        ));
    }
    let images = |per_atom: &[[R; 3]]| -> Result<mandacaru_math::Buffer<R>> {
        let mut out = ctx.allocate::<R>(product(&[cells, atoms, 3])?)?;
        for cell in 0..cells {
            for (a, g) in per_atom.iter().enumerate() {
                for x in 0..3 {
                    out.as_mut_slice()[(cell * atoms + a) * 3 + x] =
                        g[x] / R::constant(cells as f64);
                }
            }
        }
        Ok(out)
    };
    let mut total = one.gradient_in::<R>();
    let mut terms = Vec::new();
    for (name, values) in one.terms() {
        if values.iter().flatten().any(|v| *v != 0.) {
            let rounded: Vec<[R; 3]> = values.iter().map(|g| g.map(R::constant)).collect();
            terms.push((name, images(&rounded)?));
        }
    }
    if let Some(two) = two {
        for (t, g) in total.iter_mut().zip(two.total()) {
            for x in 0..3 {
                t[x] += g[x];
            }
        }
        terms.push(("two_body/functions", images(&two.functions)?));
        terms.push(("two_body/shapes", images(&two.shapes)?));
    }
    if let Some(frame) = frame {
        for (t, g) in total.iter_mut().zip(frame) {
            for x in 0..3 {
                t[x] += g[x];
            }
        }
        terms.push(("frame", images(frame)?));
    }
    Ok(crate::forces::Gradient {
        hellmann_feynman: None,
        pulay: None,
        total: images(&total)?,
        scheme: "analytic",
        stationarity: None,
        terms,
    })
}

/// The derivative of the energy per cell, per primitive atom (`3 A`, Hartree per Bohr), from a
/// gradient with one row of three per supercell atom (cell-major): the image average, the
/// derivative of the supercell's energy under a collective displacement divided by `N`.
pub fn per_cell<R: crate::real::MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    gradient: &[R],
) -> Result<mandacaru_math::Buffer<R>> {
    let source = integrals
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("the per-cell gradient needs the PAW-LCAO supercell source"))?;
    let atoms = source.setup.centers.len();
    let cells = product(&source.mesh)?;
    if gradient.len() != 3 * atoms * cells {
        return Err(invalid(
            "a supercell gradient has three rows per supercell atom",
        ));
    }
    let mut out = integrals.context.allocate::<R>(3 * atoms)?;
    for cell in 0..cells {
        for (slot, value) in out
            .as_mut_slice()
            .iter_mut()
            .zip(&gradient[3 * atoms * cell..3 * atoms * (cell + 1)])
        {
            *slot += *value / R::constant(cells as f64);
        }
    }
    Ok(out)
}

/// Refuses, by name, a reference whose Fermi level is degenerate on the supercell's mesh (a
/// metal on this mesh: the lowest empty level of a channel within
/// [`crate::frame::DEGENERACY_TOLERANCE`] of its highest occupied one), whose
/// orbital response has vanishing denominators.
pub fn require_gap<R: crate::real::MolecularReal>(state: &crate::MeanField<R>) -> Result<()> {
    // A spinor state has one channel of spinors and may keep the request's per-spin counts.
    let spinor = state.method == SpinRep::Spinor;
    for (s, levels) in state.energies.iter().enumerate() {
        let occupied = if spinor {
            state.particles.iter().sum()
        } else {
            state.particles.get(s).copied().unwrap_or(0)
        };
        if occupied == 0 || occupied >= levels.len() {
            continue;
        }
        let gap = levels[occupied] - levels[occupied - 1];
        // A state held above an empty level has its occupied orbitals first and a negative gap;
        // only a vanishing one leaves the response without a solution.
        let inverted =
            state.aufbau_inversion.is_some() && -gap >= crate::frame::degeneracy_tolerance::<R>();
        if gap < crate::frame::degeneracy_tolerance::<R>() && !inverted {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "the Fermi level of the PAW-LCAO supercell's reference is degenerate (gap {gap:e} \
                 Ha in channel {s}): a metal on this mesh has no orbital response, so its analytic \
                 force is not defined; use a mesh or a spin state that opens the gap"
            )));
        }
    }
    Ok(())
}

/// The analytic gradient of a Hartree-Fock determinant (RHF or UHF) of the PAW-LCAO supercell:
/// its fixed densities (`P`, `W = sum_i n_i eps_i c_i c_i^T`, the occupied raw-AO orbitals with
/// the Coulomb form of the density and the exchange forms of each spin) through
/// [`fixed_density_gradient`], folded to the derivative of the energy per cell per primitive
/// atom ([`per_cell`]). A determinant converged on its own surface is stationary, so the overlap
/// term is its whole orbital response.
fn collinear_mean_field_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &crate::MeanField<R>,
    what: &str,
) -> Result<crate::variational_gradient::FixedDensities<R>> {
    let doubly = match state.method {
        SpinRep::Restricted if state.functional.is_none() => true,
        SpinRep::Unrestricted if state.functional.is_none() => false,
        _ => {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "{what} takes an RHF or UHF determinant, not {}{}",
                state.method.name(),
                state
                    .functional
                    .as_ref()
                    .map_or(String::new(), |f| format!(" ({f})"))
            )))
        }
    };
    let m = integrals.m();
    let channels = if doubly { 1 } else { 2 };
    if state.coefficients.len() != channels || state.energies.len() != channels {
        return Err(invalid("SCF state dimensions do not match the supercell"));
    }
    let occupation = R::constant(if doubly { 2. } else { 1. });
    let mut columns: Vec<nalgebra::DVector<R>> = Vec::new();
    let mut spins = Vec::new();
    let mut weighted = DMatrix::<R>::zeros(m, m);
    for s in 0..channels {
        let c = &state.coefficients[s];
        if c.iter()
            .any(|v| v.im.abs() > mandacaru_math::gemm::raised_tolerance::<R>(1e-12, 16))
            || c.shape() != (m, m)
        {
            return Err(invalid(
                "the supercell's analytic derivative takes real orbitals of the supercell's basis",
            ));
        }
        let raw = &integrals.lowdin * c.map(|v| v.re);
        for i in 0..state.particles[s] {
            let column = raw.column(i).into_owned();
            weighted += &column * column.transpose() * (occupation * state.energies[s][i]);
            columns.push(column);
            spins.push(s);
        }
    }
    let r = columns.len();
    let frame = DMatrix::from_columns(&columns);
    let one = &frame * &frame.transpose() * occupation;
    // J: the density; K: each spin's pairs, `-(ij|ij)` (RHF: `-2 (ij|ij)` over the doubly
    // occupied orbitals, the exchange of both spins).
    use crate::variational_gradient::Form;
    let mut two = vec![Form::from_matrix(
        R::ONE,
        &(DMatrix::<R>::identity(r, r) * occupation),
    )];
    for i in 0..r {
        for j in 0..=i {
            if spins[i] != spins[j] {
                continue;
            }
            let unit = |k: usize, scale: R| {
                DMatrix::from_fn(r, 1, |p, _| if p == k { scale } else { R::ZERO })
            };
            let (u, v) = if i == j {
                (unit(i, R::ONE), unit(i, R::ONE))
            } else {
                (
                    unit(i, R::constant(std::f64::consts::SQRT_2)),
                    unit(j, R::ONE),
                )
            };
            two.push(Form {
                lambda: -occupation,
                u,
                v,
            });
        }
    }
    Ok(crate::variational_gradient::FixedDensities {
        one,
        weighted,
        frame,
        two,
        cluster_frame: None,
    })
}

/// The solved crystal of a Kohn-Sham or DFT+U supercell state, in the scalar of the calculation.
pub(crate) struct PeriodicReference<R: PeriodicReal = f64> {
    pub(crate) crystal: Arc<Crystal<R>>,
    pub(crate) result: Arc<mandacaru_periodic::PeriodicResult<R>>,
    pub(crate) mesh: [usize; 3],
    pub(crate) functional: String,
    pub(crate) lattice: nalgebra::Matrix3<f64>,
    pub(crate) centers: Vec<[f64; 3]>,
}

fn require_periodic_reference<'a, R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &'a crate::MeanField<R>,
    functional: &str,
    what: &str,
) -> Result<&'a PeriodicReference<R>> {
    let source = integrals
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("the PAW-LCAO supercell force needs a PAW-LCAO supercell"))?;
    if source.setup.hubbard.is_some() {
        mandacaru_models::hubbard_request::check_crystal_case(
            functional,
            integrals.has_spin_orbit(),
        )?;
    }
    let pref = state.periodic_reference.as_deref().ok_or_else(|| {
        invalid(format!(
            "{what} for a Kohn-Sham or DFT+U reference needs a state solved on this PAW-LCAO supercell"
        ))
    })?;
    let same_lattice = pref
        .lattice
        .iter()
        .zip(source.setup.lattice.iter())
        .all(|(a, b)| (a - b).abs() <= 1e-12);
    let same_centers = pref.centers.len() == source.setup.centers.len()
        && pref
            .centers
            .iter()
            .zip(&source.setup.centers)
            .all(|(a, b)| (0..3).all(|x| (a[x] - b[x]).abs() <= 1e-12));
    if pref.mesh != source.mesh || pref.functional != functional || !same_lattice || !same_centers {
        return Err(invalid(
            "the SCF state does not match this PAW-LCAO supercell; it was not computed with it",
        ));
    }
    Ok(pref)
}

pub(crate) fn mean_field_gradient<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    state: &crate::MeanField<R>,
) -> Result<crate::forces::Gradient<R>>
where
    Complex<R>: Scalar,
{
    state.require_determinant("the analytic force of a PAW-LCAO supercell")?;
    require_gap(state)?;
    if let Some(functional) = state.functional.as_deref() {
        let pref = require_periodic_reference(
            integrals,
            state,
            functional,
            "the analytic force of a PAW-LCAO supercell",
        )?;
        let breakdown = mandacaru_periodic::response::Response::new(&pref.crystal)?
            .breakdown(&pref.crystal, &pref.result)?;
        let ctx = &integrals.context;
        let gradient = breakdown.gradient_in::<R>();
        let atoms = gradient.len();
        let mut total = ctx.allocate::<R>(product(&[atoms, 3])?)?;
        for (a, g) in gradient.iter().enumerate() {
            for x in 0..3 {
                total.as_mut_slice()[a * 3 + x] = g[x];
            }
        }
        let mut terms = Vec::new();
        for (name, values) in breakdown.terms() {
            if values.iter().flatten().any(|v| *v != 0.) {
                let mut buf = ctx.allocate::<R>(product(&[atoms, 3])?)?;
                for (a, g) in values.iter().enumerate() {
                    for x in 0..3 {
                        buf.as_mut_slice()[a * 3 + x] = R::constant(g[x]);
                    }
                }
                terms.push((name, buf));
            }
        }
        return Ok(crate::forces::Gradient {
            hellmann_feynman: None,
            pulay: None,
            total,
            scheme: "analytic",
            stationarity: None,
            terms,
        });
    }
    integrals.require_no_supercell_hubbard()?;
    if integrals.has_spin_orbit() {
        return spinor_mean_field_gradient(integrals, state);
    }
    let densities = collinear_mean_field_densities(
        integrals,
        state,
        "the analytic force of a PAW-LCAO supercell",
    )?;
    per_cell_gradient(integrals, &fixed_density_gradient(integrals, &densities)?)
}

/// The analytic crystal stress of a Hartree-Fock, Kohn-Sham, or DFT+U determinant of the
/// PAW-LCAO supercell, per primitive cell.
pub fn mean_field_stress<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    state: &crate::MeanField<R>,
) -> Result<SupercellStress<R>>
where
    Complex<R>: Scalar,
{
    state.require_determinant("the analytic stress of a PAW-LCAO supercell")?;
    require_gap(state)?;
    if let Some(functional) = state.functional.as_deref() {
        let pref = require_periodic_reference(
            integrals,
            state,
            functional,
            "the analytic stress of a PAW-LCAO supercell",
        )?;
        let stress = mandacaru_periodic::response::Response::new(&pref.crystal)?
            .stress_in(&pref.crystal, &pref.result)?;
        // The term table is held in float64 numbers, each one exactly a number of `R`.
        let terms = stress
            .breakdown
            .terms()
            .into_iter()
            .filter(|(_, values)| values.iter().flatten().any(|v| *v != 0.))
            .map(|(name, values)| (name, values.map(|row| row.map(R::constant))))
            .collect();
        return Ok(SupercellStress {
            sigma: stress.sigma,
            gradient: stress.gradient,
            volume: R::constant(stress.volume),
            scheme: "analytic",
            terms,
        });
    }
    integrals.require_no_supercell_hubbard()?;
    if integrals.has_spin_orbit() {
        return spinor_mean_field_stress(integrals, state);
    }
    let densities = collinear_mean_field_densities(
        integrals,
        state,
        "the analytic stress of a PAW-LCAO supercell",
    )?;
    fixed_density_stress(integrals, &densities)
}

/// A supercell gradient of images ([`images_of`]) as the derivative of the energy per cell per
/// primitive atom ([`per_cell`]), term by term.
fn per_cell_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    images: &crate::forces::Gradient<R>,
) -> Result<crate::forces::Gradient<R>> {
    let mut terms = Vec::with_capacity(images.terms.len());
    for (name, values) in &images.terms {
        terms.push((*name, per_cell(integrals, values.as_slice())?));
    }
    Ok(crate::forces::Gradient {
        hellmann_feynman: None,
        pulay: None,
        total: per_cell(integrals, images.total.as_slice())?,
        scheme: "analytic",
        stationarity: None,
        terms,
    })
}

/// The analytic gradient of a generalized Hartree-Fock (spinor) determinant of a spin-orbit
/// PAW-LCAO supercell, per cell per primitive atom. With the occupied raw-AO spinors `c_i` (each
/// spin block of the orthonormal coefficients through the Lowdin factor), the one-body part takes
/// `P = sum_i c_i c_i^+` and `W = sum_i eps_i c_i c_i^+` (`2Nm x 2Nm`) through
/// [`spinor_one_body_gradient`] (the spin-free terms and the folded spin-orbit term), and the
/// two-body part the spin-free pair densities of the spinors as real forms over the frame
/// `[Re c_iu, Im c_iu, Re c_id, Im c_id]`: the Coulomb form of the charge (`x = I`) and the
/// exchange `-1/2 sum_ij (rho_ij|rho_ji)`, `rho_ij = sum_s phi_is^* phi_js = R_ij + i I_ij`, as one
/// form per `i` and two per `i < j` (`(R|R) + (I|I)`). The determinant is stationary, so the
/// overlap term is its whole orbital response.
struct SpinorMeanFieldParts<'a, R: MolecularReal> {
    source: &'a super::super::integrals::PawSupercellSource<R>,
    density: DMatrix<Complex<R>>,
    weighted: DMatrix<Complex<R>>,
    frame: DMatrix<R>,
    two: Vec<crate::variational_gradient::Form<R>>,
}

fn spinor_mean_field_parts<'a, R: MolecularReal>(
    integrals: &'a MolecularIntegrals<R>,
    state: &crate::MeanField<R>,
    what: &str,
) -> Result<SpinorMeanFieldParts<'a, R>> {
    use crate::variational_gradient::Form;
    if state.method != SpinRep::Spinor || state.functional.is_some() {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "{what} takes a generalized Hartree-Fock determinant ('ghf')"
        )));
    }
    let source = integrals
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("the supercell's derivative needs the PAW-LCAO supercell source"))?;
    let m = integrals.m();
    // A spinor state may keep its electron count per spin of the request; the spinors hold all.
    let o: usize = state.particles.iter().sum();
    let c = state
        .coefficients
        .first()
        .filter(|c| state.coefficients.len() == 1 && c.shape() == (2 * m, 2 * m))
        .ok_or_else(|| invalid("a spinor supercell state holds one 2m x 2m coefficient matrix"))?;
    let energies = state
        .energies
        .first()
        .filter(|e| e.len() == 2 * m && o > 0 && o <= 2 * m)
        .ok_or_else(|| invalid("SCF state dimensions do not match the supercell"))?;
    if let Some(d) = state.densities.first() {
        let occupied = c.columns(0, o);
        let gap = (occupied * occupied.adjoint() - d)
            .iter()
            .fold(R::ZERO, |a, z| a.max(modulus(*z)));
        if gap > mandacaru_math::gemm::raised_tolerance::<R>(1e-8, 64) {
            return Err(invalid(format!(
                "the first {o} spinors do not span the state's density (gap {:.2e})",
                gap.report()
            )));
        }
    }
    let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
    let mut raw = DMatrix::<Complex<R>>::zeros(2 * m, o);
    for i in 0..o {
        let column = c.column(i);
        for s in 0..2 {
            raw.view_mut((s * m, i), (m, 1))
                .copy_from(&(&lowdin * column.rows(s * m, m)));
        }
    }
    let density = &raw * raw.adjoint();
    let levels = nalgebra::DVector::from_iterator(
        o,
        energies[..o].iter().map(|&e| Complex::new(e, R::ZERO)),
    );
    let weighted = &raw * DMatrix::from_diagonal(&levels) * raw.adjoint();
    // The frame: column `4 i + k` is `Re c_iu`, `Im c_iu`, `Re c_id`, `Im c_id` for k = 0..4.
    let r = 4 * o;
    let frame = DMatrix::<R>::from_fn(m, r, |mu, col| {
        let (i, k) = (col / 4, col % 4);
        let z = raw[((k / 2) * m + mu, i)];
        if k % 2 == 0 {
            z.re
        } else {
            z.im
        }
    });
    let columns = |entries: &[(usize, R)]| {
        DMatrix::from_fn(r, entries.len(), |p, j| {
            if p == entries[j].0 {
                entries[j].1
            } else {
                R::ZERO
            }
        })
    };
    let at = |i: usize, k: usize| 4 * i + k;
    let root = R::constant(std::f64::consts::SQRT_2);
    let mut two = vec![Form::from_matrix(R::ONE, &DMatrix::<R>::identity(r, r))];
    for i in 0..o {
        let own: Vec<(usize, R)> = (0..4).map(|k| (at(i, k), R::ONE)).collect();
        two.push(Form {
            lambda: -R::ONE,
            u: columns(&own),
            v: columns(&own),
        });
        for j in 0..i {
            // R_ij = sum_s (a_i a_j + b_i b_j), I_ij = sum_s (a_i b_j - b_i a_j); each pair counts
            // twice in the sum over (i, j), so its forms carry sqrt 2.
            let real: Vec<(usize, R)> = (0..4).map(|k| (at(i, k), root)).collect();
            let partner: Vec<(usize, R)> = (0..4).map(|k| (at(j, k), R::ONE)).collect();
            two.push(Form {
                lambda: -R::ONE,
                u: columns(&real),
                v: columns(&partner),
            });
            let signed: Vec<(usize, R)> = (0..4)
                .map(|k| (at(i, k), if k % 2 == 0 { root } else { -root }))
                .collect();
            let swapped: Vec<(usize, R)> = (0..4).map(|k| (at(j, k ^ 1), R::ONE)).collect();
            two.push(Form {
                lambda: -R::ONE,
                u: columns(&signed),
                v: columns(&swapped),
            });
        }
    }
    Ok(SpinorMeanFieldParts {
        source,
        density,
        weighted,
        frame,
        two,
    })
}

fn spinor_mean_field_gradient<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    state: &crate::MeanField<R>,
) -> Result<crate::forces::Gradient<R>>
where
    Complex<R>: Scalar,
{
    let parts = spinor_mean_field_parts(
        integrals,
        state,
        "the analytic force of a spin-orbit PAW-LCAO supercell",
    )?;
    let ctx = &integrals.context;
    let (setup, mesh) = (parts.source.setup.as_ref(), parts.source.mesh);
    let one = spinor_one_body_gradient(ctx, setup, mesh, &parts.density, &parts.weighted)?;
    let pairs = two_body_gradient_on(
        ctx,
        setup,
        mesh,
        &parts.frame,
        &FactoredForms(&parts.two),
        &parts.source.engine,
    )?;
    per_cell_gradient(integrals, &images_of(integrals, &one, Some(&pairs), None)?)
}

fn spinor_mean_field_stress<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    state: &crate::MeanField<R>,
) -> Result<SupercellStress<R>>
where
    Complex<R>: Scalar,
{
    let parts = spinor_mean_field_parts(
        integrals,
        state,
        "the analytic stress of a spin-orbit PAW-LCAO supercell",
    )?;
    let ctx = &integrals.context;
    let (setup, mesh) = (parts.source.setup.as_ref(), parts.source.mesh);
    let one = spinor_one_body_stress(ctx, setup, mesh, &parts.density, &parts.weighted)?;
    let mc = mesh_crystal::<R>(ctx, setup, mesh)?;
    let pairs = mandacaru_periodic::wannier::downfold::basis::two_body_stress(
        &mc.crystal,
        mesh,
        &mc.crystal.points,
        &mc.harmonics,
        &parts.frame,
        &FactoredForms(&parts.two),
        &parts.source.engine,
    )?;
    let electrons = state.particles[0] + state.particles[1];
    let size = integrals.m();
    let charge = |x: &DMatrix<Complex<R>>| {
        DMatrix::from_fn(size, size, |p, q| x[(p, q)].re + x[(size + p, size + q)].re)
    };
    let (one_charge, weighted_charge) = (charge(&parts.density), charge(&parts.weighted));
    let pins = pin_stress(
        integrals,
        &PinDensities {
            one: &one_charge,
            weighted: &weighted_charge,
            frame: &parts.frame,
            two: &parts.two,
            spin_orbit: Some(&parts.density),
            cluster: &[],
        },
    )?;
    let extra = Extra { frame: None, pins };
    finish_supercell_stress(integrals, mesh, electrons, &one, Some(&pairs), extra)
}

/// Refuses the scalar one-body derivative of a spin-orbit supercell by name: it contracts the
/// spin-free operator alone and would silently omit the folded spin-orbit term, which
/// [`spinor_one_body_gradient`] carries. The two-body and metric derivatives are spin-free (the
/// pair densities of a spinor model are), so they take a spin-orbit setup.
fn require_collinear_force(setup: &PeriodicSetup) -> Result<()> {
    if setup.spinor {
        return Err(invalid(
            "the scalar one-body gradient omits the spin-orbit term of a spin-orbit supercell: \
             use spinor_one_body_gradient",
        ));
    }
    Ok(())
}

fn check_frame<R: PeriodicReal>(
    crystal: &Crystal<R>,
    cells: usize,
    frame: &DMatrix<R>,
) -> Result<()> {
    if frame.nrows() != cells * crystal.m || frame.ncols() == 0 {
        return Err(invalid(
            "a supercell frame has N m rows (the raw AOs) and at least one orbital",
        ));
    }
    Ok(())
}

/// The crystal of the supercell's Gamma-centered mesh (one Bloch point per mesh point, in the
/// mesh's order, no symmetry), the cells and fractional points of the mesh, the real harmonics
/// `U`, and the pairing that says which points are computed and which are conjugates.
struct MeshCrystal<R: PeriodicReal = f64> {
    crystal: Crystal<R>,
    cells: Vec<[usize; 3]>,
    kpoints: Vec<[f64; 3]>,
    harmonics: DMatrix<Complex<R>>,
    pairing: Pairing,
}

impl<R: PeriodicReal> MeshCrystal<R> {
    /// The fractional points the pairing computes, in its order: where the force contraction
    /// visits the mesh.
    fn visited(&self) -> Vec<[f64; 3]> {
        self.pairing
            .computed()
            .into_iter()
            .map(|index| self.kpoints[index])
            .collect()
    }
}

/// The [`MeshCrystal`] of the supercell of `mesh` on `setup`.
///
/// The crystal is built at the points the pairing computes ([`mesh_pairing`]) with the weights of
/// their pairs, then lists every mesh point, each partner the conjugate of its source, with the
/// weight `1 / N` of a mesh point. The crystal's own points are all `N` for the pair engine; the
/// one-body force visits the computed ones with the pair weights ([`MeshCrystal::visited`]).
fn mesh_crystal<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
) -> Result<MeshCrystal<R>>
where
    Complex<R>: Scalar,
{
    if mesh.contains(&0) {
        return Err(invalid("every mesh size must be a positive integer"));
    }
    require_scalar::<R>(setup)?;
    let pairing = mesh_pairing(ctx, setup, mesh)?;
    let (cells, kpoints) = mesh_points(&mesh)?;
    let count = cells.len();
    let at: Vec<[f64; 3]> = pairing
        .computed()
        .into_iter()
        .map(|index| kpoints[index])
        .collect();
    let mut crystal = setup
        .with_kpoints(ctx, &at, &pairing.weights())?
        .build_in::<R>(ctx)?;
    let conjugation = Conjugation::of(crystal.description.as_ref().ok_or_else(|| {
        invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
    })?)?;
    let cartesian = setup.cartesian_kpoints(&kpoints)?;
    let mut built = std::mem::take(&mut crystal.points);
    for point in &mut built {
        point.weight = R::constant(1. / count as f64);
    }
    crystal.list_points(pairing.expand(built, |source, index| {
        conjugation.point(
            ctx,
            source,
            kpoints[index],
            cartesian[index],
            R::constant(1. / count as f64),
        )
    })?)?;
    let placed = crystal.points.len() == count
        && crystal
            .points
            .iter()
            .zip(&kpoints)
            .all(|(point, k)| (0..3).all(|a| (point.fractional[a] - k[a]).abs() < 1e-12));
    if !placed {
        return Err(invalid(
            "the crystal of the supercell's mesh does not keep the mesh points in order",
        ));
    }
    let description = crystal.description.as_ref().ok_or_else(|| {
        invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
    })?;
    let harmonics = real_harmonics::<R>(description, crystal.m)?;
    Ok(MeshCrystal {
        crystal,
        cells,
        kpoints,
        harmonics,
        pairing,
    })
}

/// The points of the supercell's mesh the crystal's blocks are built at and the points that are
/// the conjugates of a partner's ([`Pairing::for_setup`]).
fn mesh_pairing(ctx: &Context, setup: &PeriodicSetup, mesh: [usize; 3]) -> Result<Pairing> {
    if mesh.contains(&0) {
        return Err(invalid("every mesh size must be a positive integer"));
    }
    let (_, kpoints) = mesh_points(&mesh)?;
    Pairing::for_setup(ctx, setup, mesh, &kpoints)
}

/// The pivoted Cholesky tolerance (Hartree, the largest unused pair integral) of a PAW-LCAO
/// supercell whose caller names none: the calculator's `two_body` default, 1e-8 eV, so the
/// engine and the calculator have one default. The pair matrix of the Lowdin functions has no
/// low-rank structure (Si DZP 2 x 1 x 1 has 1293 of its 1378 eigenvalues above 1e-10, and the
/// pivoted rank is within 5 % of that count), so the rank follows the tolerance; the factors are
/// stored per translation orbit, which keeps Si DZP 2 x 2 x 2 (`m = 208`, rank 8896) at a
/// reserved peak of 1.24 GB (`tests/paw_supercell_memory.rs`). A looser tolerance moves the RHF
/// energy per cell by 1.5e-7 Hartree at 1e-8 Hartree (Si 2 x 2 x 2 SZ,
/// `tests/paw_supercell_tolerance.rs`).
pub const SUPERCELL_CHOLESKY_TOLERANCE: f64 = 1e-8 / mandacaru_math::units::HARTREE_TO_EV;

impl MolecularIntegrals {
    /// The PAW-LCAO supercell Hamiltonian of the Gamma-centered `mesh` of the crystal `setup`:
    /// the bare one-body operator and the overlap folded from the
    /// crystal's per-k blocks, the PAW two-body integrals of the Lowdin functions with the
    /// periodic kernel factored by the pivoted Cholesky (`cholesky`: its tolerance, by default
    /// [`SUPERCELL_CHOLESKY_TOLERANCE`]), and the
    /// ion-ion and Madelung constants. The supercell's atoms are cell-major, the first mesh axis
    /// slowest ([`Supercell`]); its functions are the crystal's filtered shells summed over the
    /// supercell's images. A spin-orbit dataset also keeps its folded spin-orbit term (see the
    /// module).
    pub fn paw_supercell(
        ctx: &Context,
        setup: Arc<PeriodicSetup>,
        mesh: [usize; 3],
        cholesky: Option<f64>,
    ) -> Result<Self> {
        ctx.run(|| build(ctx, setup, mesh, cholesky))
    }
}

impl<R: MolecularReal + Solvable> MolecularIntegrals<R>
where
    Complex<R>: Scalar,
{
    /// [`MolecularIntegrals::paw_supercell`] in the scalar `R` of `setup`: the crystal, its
    /// blocks, the function stacks and the pair columns are formed in `R`.
    pub fn paw_supercell_as(
        ctx: &Context,
        setup: Arc<PeriodicSetup>,
        mesh: [usize; 3],
        cholesky: Option<f64>,
    ) -> Result<Self> {
        ctx.run(|| build(ctx, setup, mesh, cholesky))
    }
}

/// The columns of the supercell's pair matrix, shared with the force engine.
struct SharedColumns<R: PeriodicReal>(Arc<BasisCoulomb<R>>);

impl<R: PeriodicReal> mandacaru_paw::pair_leaves::PairColumns<R> for SharedColumns<R>
where
    Complex<R>: Scalar,
{
    fn m(&self) -> usize {
        self.0.m()
    }
    fn departures(&self) -> (f64, f64) {
        self.0.departures()
    }
    fn diagonal(&self) -> Result<Vec<R>> {
        self.0.diagonal()
    }
    fn column(&self, pivot: usize) -> Result<Vec<R>> {
        self.0.column(pivot)
    }
}

fn build<R: MolecularReal + Solvable>(
    ctx: &Context,
    setup: Arc<PeriodicSetup>,
    mesh: [usize; 3],
    cholesky: Option<f64>,
) -> Result<MolecularIntegrals<R>>
where
    Complex<R>: Scalar,
{
    let description = setup.description.as_ref().ok_or_else(|| {
        invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
    })?;
    let cells = PawSupercell::<R>::new_in(ctx, &setup, mesh)?;
    let size = cells.n_cells() * cells.m;
    let (values, vectors) = real_eigen(cells.overlap.clone())?;
    let overlap_min = values[0];
    if overlap_min <= R::OVERLAP_FLOOR {
        return Err(invalid(format!(
            "the supercell basis is linearly dependent (overlap eigenvalue {:e})",
            overlap_min.report()
        )));
    }
    let lowdin = &vectors
        * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            size,
            values
                .iter()
                .map(|s| R::ONE / nalgebra::ComplexField::sqrt(*s)),
        ))
        * vectors.transpose();
    let samples = |frame: &DMatrix<R>| -> Result<RealSamples> {
        let built = basis_samples(&cells.crystal, mesh, &cells.points, &cells.harmonics, frame)?;
        if built.imaginary > real_tolerance(&setup) {
            return Err(invalid(format!(
                "the supercell functions keep an imaginary part of {:e} of their largest value",
                built.imaginary
            )));
        }
        let mut out = RealSamples::zeros(ctx, setup.precision, built.values.len())?;
        out.fill_range(0, &built.values)?;
        Ok(out)
    };
    let raw = samples(&DMatrix::identity(size, size))?;
    let orthonormal = samples(&lowdin)?;
    let columns = BasisCoulomb::new(
        &cells.crystal,
        mesh,
        &cells.points,
        &cells.harmonics,
        &lowdin,
    )?;
    let metric_error = (0..size)
        .flat_map(|a| (0..size).map(move |b| (a, b)))
        .map(|(a, b)| {
            let unit = Complex::new(if a == b { R::ONE } else { R::ZERO }, R::ZERO);
            modulus(columns.metric[(a, b)] - unit).report()
        })
        .fold(0f64, f64::max);
    let crystal_grid = &cells.crystal.grid;
    let shape = crystal_grid.index.shape();
    let grid = SpatialGrid::new(
        std::array::from_fn(|a| shape[a] * mesh[a]),
        crystal_grid.origin,
        crystal_grid.step_values(),
        true,
    )?;
    let numbers = setup
        .atoms_species
        .iter()
        .map(|&s| {
            u8::try_from(setup.datasets[s].atomic_number).map_err(|_| invalid("atomic number"))
        })
        .collect::<Result<Vec<_>>>()?;
    let lattice: [[f64; 3]; 3] =
        std::array::from_fn(|a| std::array::from_fn(|x| setup.lattice[(x, a)]));
    let primitive = Geometry::new(
        numbers,
        setup.centers.clone(),
        lattice,
        [true; 3],
        LengthUnit::Bohr,
    )?;
    let (supercell, geometry) = Supercell::new(&primitive, mesh)?;
    let atoms = primitive.numbers().len();
    let mut tables: Vec<Option<Arc<Cubic>>> = vec![None; description.tables.len()];
    let mut orbitals = Vec::with_capacity(size);
    for cell in 0..cells.n_cells() {
        for mu in 0..cells.m {
            let t = description.function_table[mu];
            let table = &description.tables[t];
            let radial = match &tables[t] {
                Some(radial) => radial.clone(),
                None => {
                    let mut knots = ctx.allocate::<f64>(table.r.len())?;
                    knots.as_mut_slice().copy_from_slice(&table.r);
                    let mut values = ctx.allocate::<f64>(table.values.len())?;
                    values.as_mut_slice().copy_from_slice(&table.values);
                    let radial = Arc::new(Cubic::new_in::<R>(ctx, knots, values)?);
                    tables[t] = Some(radial.clone());
                    radial
                }
            };
            let atom = cell * atoms + description.function_atom[mu];
            orbitals.push(Orbital {
                atom,
                l: table.l,
                m: description.function_m[mu],
                center: geometry.positions()[atom],
                radial: Radial::Tabulated(radial),
            });
        }
    }
    let basis = Basis::from_orbitals(ctx, orbitals)?;
    let translations = Arc::new(orbital_translations(&supercell, &basis)?);
    // The Madelung constant is a lattice (Ewald) sum of the geometry.
    let madelung = (R::constant(0.5)
        * R::constant(cells.electrons as f64)
        * madelung_constant_in::<R>(ctx, geometry.cell())?)
    .report();
    let field = &cells.one_body - &cells.fixed;
    // The spin-orbit term in the orthonormal frame, `(I_2 x L)^T h^SO (I_2 x L)`.
    let spin_orbit = cells.spin_orbit.as_ref().map(|term| {
        let l = lowdin.map(|v| Complex::new(v, R::ZERO));
        let mut out = DMatrix::<Complex<R>>::zeros(2 * size, 2 * size);
        for s in 0..2 {
            for t in 0..2 {
                let block = term.view((s * size, t * size), (size, size));
                out.view_mut((s * size, t * size), (size, size))
                    .copy_from(&(l.transpose() * block * &l));
            }
        }
        Arc::new(out)
    });
    let coulomb = Arc::new(columns);
    let source = super::super::integrals::PawSupercellSource {
        spin_orbit,
        setup: setup.clone(),
        mesh,
        electrons: cells.electrons,
        fock: Default::default(),
        correction: Arc::new(coulomb.onsite()?),
        engine: coulomb.engine(),
        columns: Box::new(SharedColumns(Arc::clone(&coulomb))),
        coulomb,
        metric_error,
        translations,
    };
    MolecularIntegrals::from_paw_supercell(
        ctx,
        (geometry, grid, basis),
        (raw, orthonormal),
        (&cells.overlap, &cells.fixed, &field),
        (lowdin, overlap_min),
        (cells.ions, madelung),
        (
            Some(cholesky.unwrap_or(SUPERCELL_CHOLESKY_TOLERANCE)),
            Arc::new(supercell),
            source,
        ),
    )
}

/// The supercell's lattice translations as permutations of its functions: translation `t` (the
/// cell index of its lattice vector) carries the function of primitive orbital `o` in cell `c`
/// to that of `o` in cell `c + t`, modulo the mesh. The Lowdin frame is a function of the
/// overlap, which they leave invariant, so they carry its functions the same way.
fn orbital_translations(supercell: &Supercell, basis: &Basis) -> Result<Translations> {
    let cells = supercell.orbital_cells(basis)?;
    let (mesh, n_cells, width) = (supercell.mesh, supercell.n_cells(), cells.n_primitive);
    let of = |flat: usize| {
        [
            flat / (mesh[1] * mesh[2]),
            (flat / mesh[2]) % mesh[1],
            flat % mesh[2],
        ]
    };
    let mut index = vec![usize::MAX; n_cells * width];
    for (p, (&c, &o)) in cells.cell.iter().zip(&cells.orbital).enumerate() {
        index[c * width + o] = p;
    }
    if index.contains(&usize::MAX) {
        return Err(invalid(
            "the supercell functions are not one copy per cell of the primitive functions",
        ));
    }
    Translations::new(
        (0..n_cells)
            .map(|t| {
                let shift = of(t);
                cells
                    .cell
                    .iter()
                    .zip(&cells.orbital)
                    .map(|(&c, &o)| {
                        let at = of(c);
                        let moved = supercell
                            .cell_index(std::array::from_fn(|a| (at[a] + shift[a]) % mesh[a]));
                        index[moved * width + o]
                    })
                    .collect()
            })
            .collect(),
    )
}

/// The PAW-LCAO supercell Hamiltonian of `integrals` at the supercell `geometry`. The supercell
/// is the crystal's, so every image of a primitive atom moves together: a geometry that moves
/// one image apart from the others is refused by name.
pub(crate) fn continued<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    source: &super::super::integrals::PawSupercellSource<R>,
    geometry: Geometry,
) -> Result<MolecularIntegrals<R>>
where
    Complex<R>: Scalar,
{
    let supercell = integrals
        .supercell
        .as_ref()
        .ok_or_else(|| invalid("a PAW supercell Hamiltonian without its supercell"))?;
    let setup = &source.setup;
    let atoms = setup.centers.len();
    let positions = geometry.positions();
    if positions.len() != supercell.cells.len() || supercell.atoms.len() != positions.len() {
        return Err(invalid("the geometry is not this supercell's"));
    }
    for (index, cell) in supercell.cells.iter().enumerate() {
        let home = positions[supercell.atoms[index]];
        let shift = setup.lattice * nalgebra::Vector3::from(cell.map(|c| c as f64));
        let gap = (0..3)
            .map(|a| (positions[index][a] - home[a] - shift[a]).abs())
            .fold(0f64, f64::max);
        if gap > 1e-9 {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "a PAW-LCAO supercell moves every image of a primitive atom together (it is the \
                 crystal's {:?} mesh); atom {index} is displaced {gap:e} Bohr apart from its images",
                source.mesh
            )));
        }
    }
    let inverse = setup
        .lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice"))?;
    let fractional: Vec<[f64; 3]> = (0..atoms)
        .map(|a| (inverse * nalgebra::Vector3::from(positions[a])).into())
        .collect();
    let moved = setup.with_positions(&integrals.context, &fractional)?;
    build(
        &integrals.context,
        Arc::new(moved),
        source.mesh,
        Some(integrals.cholesky_tolerance()),
    )
}

pub(crate) fn kohn_sham_supercell<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    functional: &str,
    particles: [usize; 2],
    unrestricted: bool,
    options: &crate::ScfOptions,
    smearing: &str,
    width: f64,
) -> Result<crate::MeanField<R>>
where
    Complex<R>: Scalar,
{
    solve_supercell_ks(
        integrals,
        functional,
        particles,
        if unrestricted {
            SpinRep::Unrestricted
        } else {
            SpinRep::Restricted
        },
        options,
        smearing,
        width,
    )
}

pub(crate) fn spinor_kohn_sham_supercell<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    functional: &str,
    electrons: usize,
    options: &crate::ScfOptions,
    smearing: &str,
    width: f64,
) -> Result<crate::MeanField<R>>
where
    Complex<R>: Scalar,
{
    solve_supercell_ks(
        integrals,
        functional,
        [electrons, 0],
        SpinRep::Spinor,
        options,
        smearing,
        width,
    )
}

fn solve_supercell_ks<R: MolecularReal + Solvable>(
    integrals: &MolecularIntegrals<R>,
    functional: &str,
    particles: [usize; 2],
    method: SpinRep,
    options: &crate::ScfOptions,
    smearing: &str,
    width: f64,
) -> Result<crate::MeanField<R>>
where
    Complex<R>: Scalar,
{
    options.refuse_symmetrize("a PAW-LCAO supercell")?;
    mandacaru_models::functional(functional)?;
    let scheme = mandacaru_math::smearing::Smearing::parse(smearing)?;
    if !width.is_finite() || width <= 0. {
        return Err(invalid("the smearing width must be positive and finite"));
    }
    if options.max_iterations == 0 || !options.tolerance.is_finite() || options.tolerance <= 0. {
        return Err(invalid(
            "invalid Kohn-Sham occupation, iteration budget or tolerance",
        ));
    }
    let source = integrals
        .paw_supercell
        .as_ref()
        .ok_or_else(|| invalid("supercell Kohn-Sham needs a PAW-LCAO supercell"))?;
    let spinor = method == SpinRep::Spinor;
    if spinor && !integrals.has_spin_orbit() {
        return Err(mandacaru_math::Error::Unsupported(
            "spinor Kohn-Sham on a PAW-LCAO supercell requires a spin-orbit dataset".into(),
        ));
    }
    if !spinor && integrals.has_spin_orbit() {
        return Err(mandacaru_math::Error::Unsupported(
            "a PAW-LCAO supercell with spin-orbit datasets needs spinor Kohn-Sham (spinor_kohn_sham)"
                .into(),
        ));
    }
    if source.setup.hubbard.is_some() {
        mandacaru_models::hubbard_request::check_crystal_case(functional, spinor)?;
    }
    let total_electrons: usize = particles.iter().sum();
    if total_electrons != source.electrons {
        return Err(invalid(format!(
            "PAW-LCAO supercell Kohn-Sham requires {} valence electrons, got {total_electrons}",
            source.electrons
        )));
    }
    if method == SpinRep::Restricted && particles[0] != particles[1] {
        return Err(invalid("restricted Kohn-Sham requires equal spin counts"));
    }
    let size = integrals.m();
    let (cells, kpoints) = mesh_points(&source.mesh)?;
    let nk = cells.len();
    let weights = vec![1. / nk as f64; nk];
    let ctx = &integrals.context;
    let mut setup = source.setup.with_kpoints(ctx, &kpoints, &weights)?;
    setup.functional = functional.to_string();
    setup.spinor = spinor;
    setup.spins = if method == SpinRep::Unrestricted {
        2
    } else {
        1
    };
    let periodic_options = mandacaru_periodic::solver::Options {
        max_iterations: options.max_iterations,
        tolerance: options.tolerance,
        density_tolerance: (options.tolerance * 100.).clamp(1e-12, 1e-5),
        smearing: scheme,
        width,
        algorithm: if options.diis {
            mandacaru_periodic::solver::ScfAlgorithm::Diis
        } else {
            mandacaru_periodic::solver::ScfAlgorithm::Linear
        },
        ..Default::default()
    };
    require_scalar::<R>(&setup)?;
    let crystal = Arc::new(setup.build_in::<R>(ctx)?);
    let result = Arc::new(crystal.solve(&periodic_options)?);
    if method == SpinRep::Unrestricted {
        let [up, down] = result.electron_counts(&crystal)?;
        let expected = [
            particles[0] as f64 / nk as f64,
            particles[1] as f64 / nk as f64,
        ];
        if (up - expected[0]).abs() > 1e-4 || (down - expected[1]).abs() > 1e-4 {
            return Err(invalid(format!(
                "PAW-LCAO supercell unrestricted Kohn-Sham converged to ({up:.4}, {down:.4}) \
                 electrons per cell, not the requested ({:.4}, {:.4}); set initial magnetic \
                 moments on the setup or match the spin counts",
                expected[0], expected[1]
            )));
        }
    }
    let description = crystal.description.as_ref().ok_or_else(|| {
        invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
    })?;
    let harmonics = real_harmonics::<R>(description, crystal.m)?;
    let m_prim = crystal.m;
    let block_side = if spinor { 2 * m_prim } else { m_prim };
    let full_side = if spinor { 2 * size } else { size };
    let u_full = if spinor {
        let mut u = DMatrix::<Complex<R>>::zeros(2 * m_prim, 2 * m_prim);
        u.view_mut((0, 0), (m_prim, m_prim)).copy_from(&harmonics);
        u.view_mut((m_prim, m_prim), (m_prim, m_prim))
            .copy_from(&harmonics);
        u
    } else {
        harmonics
    };
    let lowdin_full = if spinor {
        let l = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
        let mut out = DMatrix::<Complex<R>>::zeros(2 * size, 2 * size);
        out.view_mut((0, 0), (size, size)).copy_from(&l);
        out.view_mut((size, size), (size, size)).copy_from(&l);
        out
    } else {
        integrals.lowdin.map(|v| Complex::new(v, R::ZERO))
    };
    let occ_counts: Vec<usize> = match method {
        SpinRep::Restricted => vec![particles[0]],
        SpinRep::Unrestricted => particles.to_vec(),
        SpinRep::Spinor => vec![total_electrons],
    };
    let channels = occ_counts.len();
    let mut coefficients = Vec::with_capacity(channels);
    let mut energies = Vec::with_capacity(channels);
    let mut densities = Vec::with_capacity(channels);
    let mut occupations = Vec::with_capacity(channels);
    let mut entropy = R::ZERO;
    for s in 0..channels {
        let mut fock_raw = DMatrix::<Complex<R>>::zeros(full_side, full_side);
        for k_idx in 0..nk {
            let c_k = result.coefficients[s * nk + k_idx].matrix(ctx)?;
            let e_k = &result.eigenvalues[s * nk + k_idx];
            let s_prim = &crystal.points[k_idx].overlap;
            let s_k = if spinor {
                let mut sk = DMatrix::<Complex<R>>::zeros(2 * m_prim, 2 * m_prim);
                sk.view_mut((0, 0), (m_prim, m_prim)).copy_from(s_prim);
                sk.view_mut((m_prim, m_prim), (m_prim, m_prim))
                    .copy_from(s_prim);
                sk
            } else {
                s_prim.clone()
            };
            let diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                block_side,
                e_k.iter().map(|&e| Complex::new(e, R::ZERO)),
            ));
            let f_k = &u_full.adjoint() * (&s_k * &*c_k * diag * c_k.adjoint() * &s_k) * &u_full;
            for (r, cell_r) in cells.iter().enumerate() {
                for (r_prime, cell_rp) in cells.iter().enumerate() {
                    let phase = unit_phase::<R>(bloch_angle(1., kpoints[k_idx], *cell_r, *cell_rp))
                        / R::constant(nk as f64);
                    if spinor {
                        for a in 0..2 {
                            for b in 0..2 {
                                let src = f_k.view((a * m_prim, b * m_prim), (m_prim, m_prim));
                                let mut dst = fock_raw.view_mut(
                                    (a * size + r * m_prim, b * size + r_prime * m_prim),
                                    (m_prim, m_prim),
                                );
                                dst += src * phase;
                            }
                        }
                    } else {
                        let mut dst =
                            fock_raw.view_mut((r * m_prim, r_prime * m_prim), (m_prim, m_prim));
                        dst += &f_k * phase;
                    }
                }
            }
        }
        let f_lowdin = lowdin_full.transpose() * fock_raw * &lowdin_full;
        let (e_vec, c_mat) = if spinor {
            let herm = (&f_lowdin + f_lowdin.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
            mandacaru_math::linalg::eigen(herm)?
        } else {
            let max_abs = f_lowdin
                .iter()
                .fold(R::ZERO, |a, z| a.max(modulus(*z)))
                .max(R::ONE);
            let max_im = f_lowdin.iter().fold(R::ZERO, |a, z| a.max(z.im.abs()));
            if max_im.report() > real_tolerance(&source.setup) * max_abs.report() {
                return Err(invalid(format!(
                    "the folded Kohn-Sham Fock matrix keeps an imaginary part of {:e}",
                    max_im.report()
                )));
            }
            let real = DMatrix::from_fn(size, size, |i, j| {
                R::constant(0.5) * (f_lowdin[(i, j)].re + f_lowdin[(j, i)].re)
            });
            let (e, v) = real_eigen(real)?;
            (e, v.map(|x| Complex::new(x, R::ZERO)))
        };
        let (occ, ent) = super::super::occupation::occupations_and_entropy(
            &e_vec,
            occ_counts[s],
            scheme,
            R::constant(width),
        )?;
        let deg = R::constant(if method == SpinRep::Restricted {
            2.
        } else {
            1.
        });
        entropy += deg * ent;
        let d_mat = super::super::occupation::density(&c_mat, &occ);
        coefficients.push(c_mat);
        energies.push(e_vec);
        densities.push(d_mat);
        occupations.push(occ);
    }
    let scale = R::constant(nk as f64);
    let history: Vec<crate::scf::Iteration<R>> = result
        .history
        .iter()
        .map(|it| crate::scf::Iteration {
            iteration: it.iteration,
            energy: scale * R::constant(it.free_energy) - integrals.nuclear,
            delta: it.delta.map(|d| scale * R::constant(d)),
            residual: R::constant(it.residual),
        })
        .collect();
    let workspace = ctx.reserve(
        product(&[2 * size, 2 * size, 16, 160])?
            .checked_add(product(&[options.max_iterations, 128, 4])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let candidate = crate::scf::Candidate {
        energy: scale * result.energy - integrals.nuclear,
        converged: result.converged,
        history,
        coefficients,
        densities,
        energies,
        unstable_pair: None,
        occupations: Some(occupations),
        aufbau_inversion: None,
        entropy,
    };
    let mut state = integrals.finish(
        method,
        particles,
        options,
        candidate,
        workspace,
        Some((functional, scale * result.terms[1], scale * result.terms[2])),
        None,
        None,
        None,
    )?;
    state.hubbard_energy = result.hubbard_energy.map(|e| scale * e);
    state.smearing_width = Some(R::constant(width));
    state.periodic_reference = Some(Arc::new(PeriodicReference {
        crystal,
        result,
        mesh: source.mesh,
        functional: functional.to_string(),
        lattice: source.setup.lattice,
        centers: source.setup.centers.clone(),
    }));
    Ok(state)
}
