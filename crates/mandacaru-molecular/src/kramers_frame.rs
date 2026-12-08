//! A deterministic frame for the Kramers pairs of a spinor (generalized Hartree-Fock) reference.
//!
//! Two spinors of exactly equal orbital energy (a time-reversal pair) span a space inside which
//! the eigensolver returns any unitary rotation of the pair, and which one changes with the
//! roundoff of the matrix. A truncated ansatz (a short operator sequence, an active space) is
//! not invariant under that rotation, so its energy would jump between nearly identical
//! geometries. The lab-frame spatial moments of [`super::frame`] cannot split a pair: they are
//! even under time reversal, so their matrix inside a Kramers doublet is proportional to the
//! identity. The spin is odd, and `A^+ (sigma . n) A` of the pair `A` (two columns over the
//! `2m` spin-blocked Lowdin functions) has two unequal eigenvalues `+-lambda` for a fixed generic
//! axis `n`, unless the pair has no spin along `n` at all (then it stays as the SCF returned it).
//!
//! The frame is: the eigenvector of `+lambda` first, with its phase fixed so that its overlap with
//! a fixed generic real vector of the Lowdin frame is real and positive, and its time reversal
//! second. Nothing in the result depends on the incoming rotation or phases of the pair,
//! and every step is a smooth function of the spinors.
use super::real::MolecularReal;
use super::MeanField;
use crate::frame::clusters;
use mandacaru_math::Result;
use nalgebra::{ComplexField, DMatrix};
use num_complex::Complex;

/// The spin axis (not normalized): along no symmetry axis of a molecule.
const SPIN_AXIS: [f64; 3] = [0.37, 0.52, 0.77];

/// Half the splitting of the pair's spin projection (a quantity of order one for a spin-1/2
/// doublet) below which the axis does not resolve the pair.
pub const PAIR_RESOLUTION: f64 = 1e-6;

/// The unit vector of [`SPIN_AXIS`].
pub fn spin_axis() -> [f64; 3] {
    spin_axis_in::<f64>()
}

/// The unit vector of [`SPIN_AXIS`] in the scalar `R`.
fn spin_axis_in<R: MolecularReal>() -> [R; 3] {
    let axis = SPIN_AXIS.map(R::constant);
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).root();
    [axis[0] / norm, axis[1] / norm, axis[2] / norm]
}

/// `scale * z`.
fn scaled<R: MolecularReal>(scale: R, z: Complex<R>) -> Complex<R> {
    Complex::new(scale * z.re, scale * z.im)
}

/// The projection `sigma . n` of two spinors (columns of `orbitals`, spin-blocked rows: up over
/// the first `m`, down over the second `m`): the Hermitian `2 x 2` matrix `A^+ (sigma . n) A`.
pub fn spin_projection<R: MolecularReal>(
    orbitals: &DMatrix<Complex<R>>,
    columns: [usize; 2],
) -> [[Complex<R>; 2]; 2] {
    let m = orbitals.nrows() / 2;
    let [nx, ny, nz] = spin_axis_in::<R>();
    let flip = Complex::new(nx, -ny);
    let mut out = [[Complex::<R>::default(); 2]; 2];
    for (i, &ci) in columns.iter().enumerate() {
        for (j, &cj) in columns.iter().enumerate() {
            let mut value = Complex::<R>::default();
            for a in 0..m {
                let (up_i, down_i) = (orbitals[(a, ci)], orbitals[(m + a, ci)]);
                let (up_j, down_j) = (orbitals[(a, cj)], orbitals[(m + a, cj)]);
                value += up_i.conj() * (scaled(nz, up_j) + flip * down_j)
                    + down_i.conj() * (flip.conj() * up_j - scaled(nz, down_j));
            }
            out[i][j] = value;
        }
    }
    out
}

/// The fixed real vector (over the `2m` Lowdin functions) whose overlap with a spinor fixes the
/// spinor's phase.
fn phase_functional<R: MolecularReal>(n: usize) -> Vec<R> {
    let golden = R::constant(0.618_033_988_749_894_9);
    (0..n)
        .map(|a| {
            R::ONE + R::constant(0.5) * ComplexField::sin((R::constant(a as f64) + R::ONE) * golden)
        })
        .collect()
}

/// Put the two spinors in `columns` (ascending positions) of `orbitals` into the deterministic
/// frame: the spin-up eigenvector (`+lambda` of `sigma . n`) in the first position, the
/// spin-down one in the second, each phased. Returns false and leaves the columns untouched
/// when the axis does not resolve the pair (`lambda` below [`PAIR_RESOLUTION`]).
pub fn fix_pair<R: MolecularReal>(orbitals: &mut DMatrix<Complex<R>>, columns: [usize; 2]) -> bool {
    let matrix = spin_projection(orbitals, columns);
    let (a, d, b) = (matrix[0][0].re, matrix[1][1].re, matrix[0][1]);
    let half = R::constant(0.5) * (a - d);
    let radius = (half * half + b.norm_sqr()).root();
    if radius < R::constant(PAIR_RESOLUTION).larger(R::FRAME_NOISE) {
        return false;
    }
    let upper = R::constant(0.5) * (a + d) + radius;
    // The eigenvector of `upper` in the basis of the two columns, from the better conditioned of
    // the two rows of `M - upper`.
    let first = [b, Complex::new(upper - a, R::ZERO)];
    let second = [Complex::new(upper - d, R::ZERO), b.conj()];
    let chosen = if first[0].norm_sqr() + first[1].norm_sqr()
        >= second[0].norm_sqr() + second[1].norm_sqr()
    {
        first
    } else {
        second
    };
    let norm = (chosen[0].norm_sqr() + chosen[1].norm_sqr()).root();
    let plus = [chosen[0] / norm, chosen[1] / norm];
    let rows = orbitals.nrows();
    let weights = phase_functional::<R>(rows);
    let old = [
        orbitals.column(columns[0]).into_owned(),
        orbitals.column(columns[1]).into_owned(),
    ];
    let mut first = &old[0] * plus[0] + &old[1] * plus[1];
    let overlap: Complex<R> = first.iter().zip(&weights).map(|(v, w)| v * *w).sum();
    let magnitude = overlap.re.hyp(overlap.im);
    if magnitude > R::constant(1e-8).larger(R::FRAME_NOISE) {
        first *= overlap.conj() / magnitude;
    }
    // The second spinor is the time reversal of the first, `Theta (up, down) = (-conj down, conj
    // up)`: it is the eigenvector of `-lambda` (the spin is odd), and with it the pair has the
    // quaternionic structure a time-reversal symmetric Hamiltonian gives it.
    let m = rows / 2;
    let mut second = first.clone();
    for a in 0..m {
        second[a] = -first[m + a].conj();
        second[m + a] = first[a].conj();
    }
    orbitals.set_column(columns[0], &first);
    orbitals.set_column(columns[1], &second);
    true
}

impl<R: MolecularReal> MeanField<R> {
    /// Put every Kramers pair of this spinor reference (exactly two spinors of one occupation
    /// domain whose orbital energies agree within the degeneracy tolerance) into the
    /// deterministic frame of [`fix_pair`], in the model orbitals. A cluster of more than two
    /// spinors (an atom, a cubic molecule), a pair the axis does not resolve and a state that is
    /// not a determinant are left as the SCF returned them: the force refuses a state that is
    /// not invariant inside such a group.
    pub(super) fn fix_kramers_frame(&mut self) -> Result<()> {
        let n = self.model_orbitals.ncols();
        let electrons = self.particles[0] + self.particles[1];
        if self.is_ensemble()
            || self.aufbau_inversion.is_some()
            || n % 2 != 0
            || self.energies.first().is_none_or(|e| e.len() != n)
            || electrons > n
        {
            return Ok(());
        }
        let m = n / 2;
        let domains = vec![(0..electrons).collect(), (electrons..n).collect()];
        // The model slot of reference spinor `s`: even spinors first, odd ones after.
        let slot = |s: usize| if s % 2 == 0 { s / 2 } else { m + s / 2 };
        for cluster in clusters(&self.energies[0], &domains)? {
            if let [first, second] = cluster[..] {
                let mut columns = [slot(first), slot(second)];
                columns.sort_unstable();
                fix_pair(&mut self.model_orbitals, columns);
            }
        }
        Ok(())
    }
}
