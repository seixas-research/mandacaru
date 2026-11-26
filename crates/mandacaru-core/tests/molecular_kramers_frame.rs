//! The deterministic frame of a Kramers pair of spinors: whatever unitary rotation and global phase
//! the eigensolver returned for the pair, the frame is the same, and the spin projection on the
//! frame axis is diagonal with the larger eigenvalue first.
use mandacaru_math::C64;
use mandacaru_molecular::{kramers_frame::fix_pair, kramers_frame::spin_projection};
use nalgebra::DMatrix;

/// A tiny deterministic generator (xorshift), uniform in (-0.5, 0.5).
struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
    fn complex(&mut self) -> C64 {
        C64::new(self.next(), self.next())
    }
}

/// `2m` spinors of which the first two are a time-reversal pair `(psi, Theta psi)` with
/// `Theta (up, down) = (-conj down, conj up)`; the other columns are filler.
fn spinors(m: usize, random: &mut Random) -> DMatrix<C64> {
    let n = 2 * m;
    let mut psi: Vec<C64> = (0..n).map(|_| random.complex()).collect();
    let norm = psi.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    psi.iter_mut().for_each(|v| *v /= norm);
    let mut orbitals = DMatrix::from_fn(n, n, |_, _| random.complex());
    for a in 0..n {
        orbitals[(a, 0)] = psi[a];
    }
    for a in 0..m {
        orbitals[(a, 1)] = -psi[m + a].conj();
        orbitals[(m + a, 1)] = psi[a].conj();
    }
    orbitals
}

/// A random unitary `2 x 2` (Gram-Schmidt of two random columns) times a global phase.
fn rotation(random: &mut Random) -> [[C64; 2]; 2] {
    let a = [random.complex(), random.complex()];
    let norm = (a[0].norm_sqr() + a[1].norm_sqr()).sqrt();
    let a = [a[0] / norm, a[1] / norm];
    let b = [-a[1].conj(), a[0].conj()];
    let phase = C64::from_polar(1., std::f64::consts::TAU * (random.next() + 0.5));
    let second = C64::from_polar(1., std::f64::consts::TAU * (random.next() + 0.5));
    [[a[0] * phase, b[0] * second], [a[1] * phase, b[1] * second]]
}

#[test]
fn the_frame_of_a_kramers_pair_ignores_its_rotation_and_phase() {
    let mut random = Random(0x2545f4914f6cdd1d);
    for m in [3usize, 5, 8] {
        let original = spinors(m, &mut random);
        let mut reference = original.clone();
        assert!(fix_pair(&mut reference, [0, 1]));
        for _ in 0..5 {
            let u = rotation(&mut random);
            let mut turned = original.clone();
            for a in 0..2 * m {
                let (x, y) = (original[(a, 0)], original[(a, 1)]);
                turned[(a, 0)] = x * u[0][0] + y * u[1][0];
                turned[(a, 1)] = x * u[0][1] + y * u[1][1];
            }
            assert!(fix_pair(&mut turned, [0, 1]));
            let miss = (&turned - &reference)
                .iter()
                .fold(0f64, |w, v| w.max(v.norm()));
            eprintln!("m = {m}: frame of the rotated pair differs by {miss:.2e}");
            assert!(miss < 1e-12, "m = {m}: {miss:e}");
        }
        // The frame is a rotation of the pair: orthonormal, spanning the same space.
        let span = (reference.columns(0, 2).adjoint() * original.columns(0, 2)).norm();
        assert!((span - 2f64.sqrt()).abs() < 1e-12, "{span}");
        // The spin projection is diagonal, the larger eigenvalue first.
        let matrix = spin_projection(&reference, [0, 1]);
        assert!(matrix[0][1].norm() < 1e-12, "{:e}", matrix[0][1].norm());
        assert!(matrix[0][0].re > matrix[1][1].re);
        assert!((matrix[0][0].re + matrix[1][1].re).abs() < 1e-12);
        // The second spinor is the time reversal of the first.
        for a in 0..m {
            assert!((reference[(a, 1)] + reference[(m + a, 0)].conj()).norm() < 1e-12);
            assert!((reference[(m + a, 1)] - reference[(a, 0)].conj()).norm() < 1e-12);
        }
    }
}
