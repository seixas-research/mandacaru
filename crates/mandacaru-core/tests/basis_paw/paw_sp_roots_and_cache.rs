//! Fast integration tests for Wave W2.5 (`PAW_PLAN.md` `RD6.6` & `PAW_SAGA.md` §14.4, §16):
//! 1. `s`/`p` partial-wave nodal vs. nodeless root diagnostic (`diagnose::sp_roots`).
//! 2. Optional content-keyed disk cache for reference-atom solves (`solve_reference_cached`) with
//!    exact bit-for-bit parity.
use crate::paw_diagnose_support::{context, dataset_path, read, smooth_of};
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::{
    diagnose::diagnose_record,
    diagnose::reference::AeLogs,
    diagnose::sp_roots::{diagnose_sp_roots, evaluate_channel, RootKind},
    generate::recipe::Recipe,
    generate::reference::{reference_atom_cache_key, solve_reference_cached},
};
use std::path::PathBuf;

struct TempCacheDir(PathBuf);

impl TempCacheDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mandacaru_paw_atom_cache_{label}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempCacheDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn sp_roots_diagnoses_shipped_bi_na_li_and_catches_spurious_node() {
    let ctx = context();
    for (set, element, l) in [
        ("pbe-sr", "Bi", 1),
        ("pbe-sr", "Na", 0),
        ("lda-sr", "Li", 0),
    ] {
        let ds = read(&ctx, &dataset_path(set, element));
        let smooth = smooth_of(&ctx, &ds);
        let roots = diagnose_sp_roots(&smooth).unwrap();
        let diag = roots
            .get(&l)
            .unwrap_or_else(|| panic!("{set} {element} missing l={l} sp_root"));
        eprintln!(
            "{set} {element} l={l}: kind={:?} smooth_nodes={} ae_nodes={} inner_peak_ratio={:.4} tail_slope_mismatch={:.3e} kinetic_proxy={:.4} stable={}",
            diag.kind,
            diag.smooth_nodes,
            diag.ae_nodes,
            diag.inner_peak_ratio,
            diag.tail_slope_mismatch,
            diag.inner_kinetic_proxy,
            diag.stable
        );
        assert_ne!(diag.kind, RootKind::SpuriousNode);
        assert!(diag.stable, "{set} {element} l={l} should be stable");
        assert!(diag.inner_kinetic_proxy.is_finite());
    }

    // Verify Diagnosis::run populates sp_roots via diagnose_record.
    let li = read(&ctx, &dataset_path("lda-sr", "Li"));
    let full = diagnose_record(&ctx, &li, None, &mut AeLogs::new()).unwrap();
    assert!(full.sp_roots.contains_key(&0));
    assert!(full.sp_roots.contains_key(&1));
    assert!(full.sp_roots[&0].stable);

    // Inject a spurious node inside r_cut on a synthetic copy of Li's p channel (ae_nodes == 0).
    let mut smooth_li = smooth_of(&ctx, &li);
    let r = smooth_li.r.as_slice().to_vec();
    let p_chan = smooth_li
        .channels
        .get_mut(&mandacaru_paw::diagnose::view::Key { l: 1, kappa: None })
        .unwrap();
    let mut flipped: Vec<f64> = p_chan.pseudo_waves[0].as_slice().to_vec();
    let mid = r
        .iter()
        .position(|&x| x >= 0.5 * p_chan.r_cut)
        .unwrap_or(10);
    for val in flipped.iter_mut().take(mid) {
        *val = -*val;
    }
    p_chan.pseudo_waves[0] = ctx.copy_slice(&flipped).unwrap();
    let bad = evaluate_channel(&r, p_chan).unwrap();
    assert_eq!(bad.kind, RootKind::SpuriousNode);
    assert!(!bad.stable);
}

#[test]
fn reference_atom_disk_cache_hits_with_bit_for_bit_parity() {
    let ctx = context();
    let dir = TempCacheDir::new("bit_parity");
    for (symbol, xc, rel) in [
        ("Li", "lda", Treatment::Scalar),
        ("C", "lda", Treatment::Dirac),
    ] {
        let recipe = Recipe::for_dataset(symbol, xc, rel).unwrap();
        let key = reference_atom_cache_key(&recipe);
        let expected_file = dir.0.join(format!("{key}.atom"));
        assert!(!expected_file.exists());

        let miss = solve_reference_cached(&ctx, &recipe, Some(&dir.0)).unwrap();
        assert!(expected_file.exists(), "cache file should be written");

        let hit = solve_reference_cached(&ctx, &recipe, Some(&dir.0)).unwrap();

        let assert_bits = |a: &[f64], b: &[f64], label: &str| {
            assert_eq!(a.len(), b.len(), "{label} len");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}] bit mismatch");
            }
        };
        assert_bits(miss.r.as_slice(), hit.r.as_slice(), "r");
        assert_bits(miss.density.as_slice(), hit.density.as_slice(), "density");
        assert_bits(miss.hartree.as_slice(), hit.hartree.as_slice(), "hartree");
        assert_bits(miss.xc.as_slice(), hit.xc.as_slice(), "xc");
        assert_bits(
            miss.effective.as_slice(),
            hit.effective.as_slice(),
            "effective",
        );
        assert_eq!(miss.orbitals.len(), hit.orbitals.len());
        for (k, (oa, ob)) in miss.orbitals.iter().zip(&hit.orbitals).enumerate() {
            assert_bits(oa.as_slice(), ob.as_slice(), &format!("orbital[{k}]"));
        }
        assert_bits(&miss.eigenvalues, &hit.eigenvalues, "eigenvalues");
        assert_eq!(miss.occupations.len(), hit.occupations.len());
        for (a, b) in miss.occupations.iter().zip(&hit.occupations) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
            assert_eq!(a.2.to_bits(), b.2.to_bits());
        }
        assert_eq!(miss.j_states.len(), hit.j_states.len());
        for (k, (ja, jb)) in miss.j_states.iter().zip(&hit.j_states).enumerate() {
            assert_eq!((ja.n, ja.l, ja.kappa), (jb.n, jb.l, jb.kappa));
            assert_eq!(ja.occupation.to_bits(), jb.occupation.to_bits());
            assert_eq!(ja.eigenvalue.to_bits(), jb.eigenvalue.to_bits());
            assert_bits(
                ja.orbital.as_slice(),
                jb.orbital.as_slice(),
                &format!("j_state[{k}]"),
            );
        }
        assert_eq!(miss.energy.to_bits(), hit.energy.to_bits());
        assert_eq!(miss.converged, hit.converged);
        assert_eq!(miss.iterations, hit.iterations);
        assert_eq!(miss.relativity, hit.relativity);
        assert_eq!(miss.functional, hit.functional);
    }
}
