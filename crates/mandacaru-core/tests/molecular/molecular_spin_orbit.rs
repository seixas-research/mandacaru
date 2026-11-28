//! MG-F2b: the molecular PAW spin-orbit term (`models::spin_orbit` with real harmonics).
//!
//! The molecule's projectors carry the real harmonics of `math::angular::cartesian`; the L.S
//! operator of `models::spin_orbit::angular(l, real = true)` must be written in exactly that basis.
//! A wrong sign or `m` label would leave the L.S spectrum (and an isolated atom's splitting)
//! unchanged and still couple orbital and spin directions wrongly in a molecule, so the operator is
//! checked entry by entry against `L = -i r x grad` applied to those harmonics on an angular rule.
use mandacaru_math::{angular::cartesian, angular::cartesian_gradient, Context};
use mandacaru_models::spin_orbit::angular;
use mandacaru_paw::pair_tables::angular_rule;
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

#[test]
fn the_real_harmonic_ls_operator_is_l_dot_s_of_the_molecular_harmonics() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let rule = angular_rule(24, 48).unwrap();
    for l in 1..=3usize {
        let width = 2 * l + 1;
        let ms: Vec<i32> = (-(l as i32)..=l as i32).collect();
        // Orthonormal on the sphere.
        let overlap = DMatrix::<f64>::from_fn(width, width, |a, b| {
            rule.iter()
                .map(|(u, w)| w * cartesian(l, ms[a], *u) * cartesian(l, ms[b], *u))
                .sum()
        });
        assert!(
            (overlap - DMatrix::identity(width, width)).norm() < 1e-11,
            "l = {l}: overlap"
        );
        // (L_k)_ab = -i sum_w w S_a (u x grad S_b)_k.
        let generator = |k: usize| {
            DMatrix::<C64>::from_fn(width, width, |a, b| {
                let value: f64 = rule
                    .iter()
                    .map(|(u, w)| {
                        let g = cartesian_gradient(l, ms[b], *u);
                        let cross = [
                            u[1] * g[2] - u[2] * g[1],
                            u[2] * g[0] - u[0] * g[2],
                            u[0] * g[1] - u[1] * g[0],
                        ];
                        w * cartesian(l, ms[a], *u) * cross[k]
                    })
                    .sum();
                C64::new(0., -value)
            })
        };
        let (lx, ly, lz) = (generator(0), generator(1), generator(2));
        let pauli = [
            [
                [C64::new(0., 0.), C64::new(1., 0.)],
                [C64::new(1., 0.), C64::new(0., 0.)],
            ],
            [
                [C64::new(0., 0.), C64::new(0., -1.)],
                [C64::new(0., 1.), C64::new(0., 0.)],
            ],
            [
                [C64::new(1., 0.), C64::new(0., 0.)],
                [C64::new(0., 0.), C64::new(-1., 0.)],
            ],
        ];
        let size = 2 * width;
        let ls = DMatrix::<C64>::from_fn(size, size, |i, j| {
            let (s, a, t, b) = (i / width, i % width, j / width, j % width);
            0.5 * (lx[(a, b)] * pauli[0][s][t]
                + ly[(a, b)] * pauli[1][s][t]
                + lz[(a, b)] * pauli[2][s][t])
        });
        let packed = angular(&ctx, l, true).unwrap();
        let model = DMatrix::<C64>::from_row_slice(size, size, packed.as_slice());
        let gap = (&model - &ls).norm();
        eprintln!("l = {l}: |angular(real) - L.S of the molecular harmonics| = {gap:.2e}");
        assert!(gap < 1e-10, "l = {l}: {gap:e}");
    }
}
use crate::paw_molecular_support;

/// A gold atom with one s, p and d shell: on one atom h^SO cannot mix l, and with one radial
/// function per l its spectrum is exactly the j = l +- 1/2 pattern of L.S in each shell: s 0 (x2),
/// p a/2 (x4) and -a (x2), d b (x6) and -3b/2 (x4). This tests the harmonics, the channel layout,
/// `pair` and the orthonormal transform together, on the shipped `pbe-fr` dataset.
#[test]
fn a_gold_atom_has_the_j_split_spin_orbit_spectrum() {
    use mandacaru_molecular::{paw::Arrays, spinor_dft::spin_orbit_term};
    use paw_molecular_support::{analytic_shells, dataset, molecule_with};
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let root = std::path::PathBuf::from(
            std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
        );
        let file = root.join("pbe-fr").join("Au.parquet");
        let _check = dataset::read(&ctx, "pbe-fr", "Au");
        let species = vec![serde_json::json!({ "file": file.to_string_lossy() })];
        let integrals = molecule_with(
            &ctx,
            &[79],
            &[[0.07, -0.04, 0.05]],
            12.,
            0.5,
            (species, vec![0], Arrays::new()),
            "raw",
            &analytic_shells(&[0, 1, 2]),
            &[("spin_orbit", serde_json::json!(true))],
        );
        let h = spin_orbit_term(&integrals)
            .unwrap()
            .expect("gold carries a spin-orbit term");
        let hermiticity = (&h - h.adjoint()).norm();
        assert!(
            hermiticity < 1e-12,
            "h^SO is not Hermitian: {hermiticity:e}"
        );
        let mut eigen: Vec<f64> = nalgebra::SymmetricEigen::new(h.clone())
            .eigenvalues
            .iter()
            .copied()
            .collect();
        eigen.sort_by(f64::total_cmp);
        // Levels within 1e-3 (relative) are one j level: the cubic grid's overlap and Loewdin
        // transform make a d shell slightly anisotropic (a t2g/eg-like 1e-4 split of j = 5/2).
        let mut groups: Vec<(f64, usize)> = Vec::new();
        for v in eigen {
            match groups.last_mut() {
                Some((value, count)) if (v - *value).abs() < 1e-3 * value.abs().max(1e-6) => {
                    *value = (*value * *count as f64 + v) / (*count + 1) as f64;
                    *count += 1;
                }
                _ => groups.push((v, 1)),
            }
        }
        eprintln!("gold h^SO spectrum (value, multiplicity): {groups:?}");
        let data = dataset::read(&ctx, "pbe-fr", "Au");
        let coupled: Vec<usize> = data
            .spin_orbit
            .keys()
            .map(|&l| l as usize)
            .filter(|&l| (1..=2).contains(&l))
            .collect();
        eprintln!("gold: spin-orbit channels of the dataset within the basis (l): {coupled:?}");
        assert!(coupled.contains(&2), "the gold dataset couples its d shell");
        assert_eq!(groups.iter().map(|(_, c)| c).sum::<usize>(), 18);
        // Each coupled shell: j = l + 1/2 at c l / 2 (x 2l + 2) and j = l - 1/2 at -c (l + 1) / 2
        // (x 2l): ratio -(l + 1) / l. An uncoupled shell stays at zero.
        let mut zeros = 2; // the s shell
        for l in 1..=2usize {
            let (up, down) = (2 * l + 2, 2 * l);
            if !coupled.contains(&l) {
                zeros += up + down;
                continue;
            }
            let high = groups
                .iter()
                .find(|(v, c)| *c == up && *v > 0.)
                .map(|(v, _)| *v);
            let high = high
                .unwrap_or_else(|| panic!("l = {l}: no j = l + 1/2 level of multiplicity {up}"));
            let want = -(l as f64 + 1.) / l as f64 * high;
            let low = groups
                .iter()
                .find(|(v, c)| *c == down && (v - want).abs() < 1e-3 * want.abs());
            assert!(
                low.is_some(),
                "l = {l}: no j = l - 1/2 level at {want:e} (x{down})"
            );
            eprintln!(
                "gold: l = {l} coupling {:+.6e} Ha, ratio {:+.6}",
                2. * high / l as f64,
                low.unwrap().0 / high
            );
        }
        let zero_count: usize = groups
            .iter()
            .filter(|(v, _)| v.abs() < 1e-10)
            .map(|(_, c)| c)
            .sum();
        assert_eq!(zero_count, zeros, "the uncoupled levels");
    }
    assert_eq!(ctx.memory_used(), 0);
}
