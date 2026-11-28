//! Bloch sums of atom-centered shells (`periodic::setup::{images, shells}`), against the plain
//! image sum written in `setup_shells_support`, the phase conventions and the time-reversal law.
//! Needs `MANDACARU_PAW_PATH` (the shipped `lda-sr` Si dataset).
use crate::setup_shells_support;

use num_complex::Complex64;
use setup_shells_support::*;

/// The same kernel algorithm against an image sum that cuts at the same support.
const SUM: f64 = 1e-12;

#[test]
fn the_rebuilt_basis_is_atom_major_and_the_kernel_sees_its_support() {
    let ctx = context();
    let (cell, basis) = silicon(&ctx);
    // Atom major, one table per valence channel with `m = -l..l`.
    assert_eq!(owners(&basis, &cell.centers), [0, 0, 0, 0, 1, 1, 1, 1]);
    for table in &basis.tables {
        let l = table.l as i32;
        assert_eq!(table.ms, (-l..=l).collect::<Vec<_>>());
    }
    // The kernel's view of the support is the table's.
    for (shell, table) in basis.shells.shells().iter().zip(&basis.tables) {
        assert_eq!(shell.radial.support(), table.support);
    }
}

#[test]
fn bloch_sums_equal_the_independent_image_sum() {
    let ctx = context();
    let (cell, basis) = silicon(&ctx);
    let probe = probe();
    let got = bloch(&ctx, &basis, &cell, &probe.kpoints, &probe.points);
    let want = image_sum(&ctx, &basis, &cell.lattice, &probe.kpoints, &probe.points);
    let error = relative(&got, &want);
    eprintln!("kernel versus the image sum at the same support: {error:e}");
    assert!(error < SUM, "{error:e}");
}

#[test]
fn the_phase_conventions_are_pinned_by_non_vacuous_controls() {
    let ctx = context();
    let (cell, basis) = silicon(&ctx);
    let probe = probe();
    let n = probe.points.len();
    let functions = basis.shells.functions();
    let got = bloch(&ctx, &basis, &cell, &probe.kpoints, &probe.points);
    // The wrong sign of k.R is far from the sum.
    let flipped: Vec<[f64; 3]> = probe.kpoints.iter().map(|k| k.map(|x| -x)).collect();
    let wrong = bloch(&ctx, &basis, &cell, &flipped, &probe.points);
    assert!(relative(&wrong, &got) > 0.1, "{}", relative(&wrong, &got));
    // chi(r + A_j) = e^{i k.A_j} chi(r) at the three lattice vectors.
    for j in 0..3 {
        let a = cell.lattice.column(j).into_owned();
        let moved: Vec<[f64; 3]> = probe
            .points
            .iter()
            .map(|p| [p[0] + a[0], p[1] + a[1], p[2] + a[2]])
            .collect();
        let shifted = bloch(&ctx, &basis, &cell, &probe.kpoints, &moved);
        let mut law = got.clone();
        let mut unphased = 0f64;
        let scale = got.iter().map(|v| v.norm()).fold(0., f64::max);
        for (k, q) in probe.kpoints.iter().enumerate() {
            let angle = q[0] * a[0] + q[1] * a[1] + q[2] * a[2];
            let phase = Complex64::new(angle.cos(), angle.sin());
            for v in &mut law[k * functions * n..(k + 1) * functions * n] {
                *v *= phase;
            }
        }
        for (s, g) in shifted.iter().zip(&got) {
            unphased = unphased.max((s - g).norm() / scale);
        }
        let error = relative(&shifted, &law);
        eprintln!("translation law, vector {j}: {error:e} (without the phase {unphased:e})");
        assert!(error < SUM, "{error:e}");
        assert!(unphased > 1e-3, "the law must not hold without its phase");
    }
}

#[test]
fn minus_k_is_the_conjugate_with_m_flipped() {
    let ctx = context();
    let (cell, basis) = silicon(&ctx);
    let probe = probe();
    // k[1] = -k[0].
    assert!(probe.kpoints[0]
        .iter()
        .zip(&probe.kpoints[1])
        .all(|(a, b)| (a + b).abs() < 1e-15));
    let n = probe.points.len();
    let functions = basis.shells.functions();
    let got = bloch(&ctx, &basis, &cell, &probe.kpoints, &probe.points);
    let scale = got.iter().map(|v| v.norm()).fold(0., f64::max);
    let (mut worst, mut naive) = (0f64, 0f64);
    for shell in basis.shells.shells() {
        for (&m, &row) in shell.ms.iter().zip(&shell.rows) {
            let partner = shell.rows[shell.ms.iter().position(|x| *x == -m).unwrap()];
            let sign = if m % 2 == 0 { 1. } else { -1. };
            for j in 0..n {
                let plus = got[row * n + j];
                let minus = got[(functions + partner) * n + j];
                worst = worst.max((minus - sign * plus.conj()).norm() / scale);
                // Without the m flip or without the conjugate the pair is not related.
                naive = naive.max((got[(functions + row) * n + j] - plus.conj()).norm() / scale);
            }
        }
    }
    eprintln!("time reversal with the m flip: {worst:e} (naive {naive:e})");
    let _ = cell;
    assert!(worst < 1e-14 && naive > 1e-3);
}
