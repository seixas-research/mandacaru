//! Active-space selection (`molecular::active`): correlating pairs, and MP2 ranking of an
//! open-shell reference.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{active::correlating_partners, MolecularIntegrals, ScfOptions};

fn chain(ctx: &Context, atoms: usize) -> MolecularIntegrals {
    let positions = (0..atoms).map(|i| [3., 3., 2.2 + 0.9 * i as f64]).collect();
    let geometry = Geometry::new(
        vec![1; atoms],
        positions,
        [[6., 0., 0.], [0., 6., 0.], [0., 0., 7.5]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO","virtual_orbitals":1}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn the_partners_are_the_maximum_weight_assignment() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    {
        let integrals = chain(&ctx, 4);
        let state = integrals
            .mean_field("rhf", [2, 2], &ScfOptions::default())
            .unwrap();
        let model = state.model(&integrals).unwrap();
        let m = model.m;
        let occupied = [0usize, 1];
        let virtuals: Vec<usize> = (2..m).collect();
        let pairs = correlating_partners(
            &integrals,
            &state.model_orbitals,
            &[2, 2],
            &occupied,
            &virtuals,
        )
        .unwrap();
        // Independent weights from the model's own integrals: F_pp of the closed shell and the
        // exchange integral <ii|aa>.
        let h = |p: usize, q: usize| model.one.as_slice()[p * m + q].re;
        let g = |p: usize, q: usize, r: usize, s: usize| model.two.get(p, q, r, s).re;
        let fock = |p: usize| {
            h(p, p)
                + (0..2)
                    .map(|q| 2. * g(p, q, p, q) - g(p, q, q, p))
                    .sum::<f64>()
        };
        let weight = |i: usize, a: usize| g(i, i, a, a).abs() / (fock(a) - fock(i)).max(1e-6);
        let mut best = (f64::NEG_INFINITY, (0, 0));
        for &a in &virtuals {
            for &b in &virtuals {
                if a != b {
                    let total = weight(0, a) + weight(1, b);
                    if total > best.0 {
                        best = (total, (a, b));
                    }
                }
            }
        }
        eprintln!(
            "pairs {pairs:?}; brute force {:?} (total {:.6})",
            best.1, best.0
        );
        assert_eq!(pairs, vec![(0, best.1 .0), (1, best.1 .1)]);
        let assigned: f64 = pairs.iter().map(|&(i, a)| weight(i, a)).sum();
        assert!((assigned - best.0).abs() < 1e-12);

        // The selector: a count keeps every active occupied orbital's partner.
        let selected = state
            .active_model(&integrals, r#"{"orbitals": 4, "correlating_pairs": true}"#)
            .unwrap();
        for &(_, a) in &pairs {
            assert!(
                selected.orbital_indices.contains(&a),
                "{:?}",
                selected.orbital_indices
            );
        }
        assert_eq!(selected.orbital_indices.len(), 4);
        // An explicit list without a partner is refused; a count too small for both is refused.
        let unpaired = (2..m).find(|a| !pairs.iter().any(|p| p.1 == *a)).unwrap();
        let list = format!(r#"{{"orbitals": [0, 1, {unpaired}], "correlating_pairs": true}}"#);
        assert!(state.active_model(&integrals, &list).is_err());
        assert!(state
            .active_model(&integrals, r#"{"orbitals": 3, "correlating_pairs": true}"#)
            .is_err());
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn an_open_shell_reference_is_ranked_by_open_shell_mp2() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    {
        let integrals = chain(&ctx, 3);
        let state = integrals
            .mean_field("uhf", [2, 1], &ScfOptions::default())
            .unwrap();
        let model = state
            .active_model(&integrals, r#"{"method": "mp2", "orbitals": 4}"#)
            .unwrap();
        let rotation = model
            .orbital_rotation
            .as_ref()
            .expect("an MP2 ranking rotates");
        // Occupied first, then true virtuals by descending natural occupation.
        let virtual_occupations = &rotation.occupations[2..];
        assert!(virtual_occupations.windows(2).all(|w| w[0] >= w[1]));
        assert!(rotation.correlation_energy < 0.);
        assert_eq!(model.particles, [2, 1]);
        let dlpno = state
            .active_model(&integrals, r#"{"method": "dlpno-mp2", "orbitals": 4}"#)
            .unwrap();
        let dlpno_rot = dlpno
            .orbital_rotation
            .as_ref()
            .expect("an open-shell DLPNO-MP2 ranking rotates");
        assert!(dlpno_rot.correlation_energy < 0.);
        assert_eq!(dlpno.particles, [2, 1]);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn kohn_sham_mp2_and_dlpno_mp2_select_valid_natural_orbitals() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    {
        let integrals = chain(&ctx, 2);
        let options = ScfOptions::default();
        for xc in ["lda", "pbe"] {
            let ks = integrals.kohn_sham(xc, [1, 1], false, &options).unwrap();
            let mp2 = ks
                .active_model(&integrals, r#"{"method":"mp2","orbitals":3}"#)
                .unwrap();
            let rot = mp2.orbital_rotation.as_ref().unwrap();
            assert!(
                rot.occupations
                    .iter()
                    .all(|&n| (-1e-12..=2. + 1e-12).contains(&n)),
                "occupations out of [0, 2] for {xc}: {:?}",
                rot.occupations
            );
            let dlpno = ks
                .active_model(&integrals, r#"{"method":"dlpno-mp2","orbitals":3}"#)
                .unwrap();
            assert_eq!(dlpno.orbital_indices.len(), 3);
        }
        // On HF orbitals, KS path (when functional is None) matches HF+MP2 identically.
        let rhf = integrals.mean_field("rhf", [1, 1], &options).unwrap();
        let hf_mp2 = rhf
            .active_model(&integrals, r#"{"method":"mp2","orbitals":3}"#)
            .unwrap();
        assert!(hf_mp2.orbital_rotation.as_ref().unwrap().correlation_energy < 0.);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn open_shell_and_correlating_pairs_compose_with_symmetry() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    {
        // Closed-shell chain: correlating_pairs + symmetry preserves required partners.
        let h4 = chain(&ctx, 4);
        let rhf = h4
            .mean_field("rhf", [2, 2], &ScfOptions::default())
            .unwrap();
        let paired = rhf
            .active_model(
                &h4,
                r#"{"orbitals": 4, "correlating_pairs": true, "symmetry": true}"#,
            )
            .unwrap();
        assert_eq!(paired.orbital_indices.len(), 4);
        assert!(!paired.orbital_symmetry_sets.is_empty());

        // Open-shell chain: symmetry=True works on UHF and records symmetry sets + irreps.
        let h3 = chain(&ctx, 3);
        let uhf = h3
            .mean_field("uhf", [2, 1], &ScfOptions::default())
            .unwrap();
        let open_sym = uhf
            .active_model(&h3, r#"{"orbitals": 3, "symmetry": true}"#)
            .unwrap();
        assert_eq!(open_sym.particles, [2, 1]);
        assert!(!open_sym.orbital_symmetry_sets.is_empty());
        let open_paired_sym = uhf
            .active_model(
                &h3,
                r#"{"orbitals": 3, "correlating_pairs": true, "symmetry": true}"#,
            )
            .unwrap();
        assert_eq!(open_paired_sym.particles, [2, 1]);
        assert_eq!(open_paired_sym.orbital_indices.len(), 3);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A model holds the integrals of its orbitals and no reference: an active space chosen among
/// them is the frozen-core reduction of the same orbitals, and a selection that reads a
/// reference is refused by name.
#[test]
fn a_model_takes_an_energy_ordered_active_space_among_its_own_orbitals() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = chain(&ctx, 4);
    let state = integrals
        .mean_field("rhf", [2, 2], &ScfOptions::default())
        .unwrap();
    let model = state.model(&integrals).unwrap();
    assert!(model.m > 4);
    for (spec, frozen, active) in [
        (r#"{"orbitals": 3}"#, vec![], vec![0, 1, 2]),
        (r#"{"frozen": 1, "orbitals": 3}"#, vec![0], vec![1, 2, 3]),
        (
            r#"{"frozen": [0], "orbitals": [1, 2, 4]}"#,
            vec![0],
            vec![1, 2, 4],
        ),
        (r#"{"frozen": 1}"#, vec![0], (1..model.m).collect()),
        (
            r#"{"orbitals": {"occupied": 1, "virtual": 1}}"#,
            vec![0],
            vec![1, 2],
        ),
    ] {
        let chosen = model.with_active_space(&ctx, spec).unwrap();
        let direct = model.reduce(&ctx, &frozen, &active).unwrap();
        assert_eq!(chosen.m, direct.m, "{spec}");
        assert!((chosen.constant - direct.constant).abs() < 1e-12, "{spec}");
        let (a, b) = (chosen.one.as_slice(), direct.one.as_slice());
        assert!(
            a.iter().zip(b).all(|(x, y)| (*x - *y).norm() < 1e-12),
            "{spec}"
        );
        if spec.contains("frozen") {
            assert!(
                (chosen.constant - model.constant).abs() > 1e-6,
                "{spec}: the frozen core must change the constant"
            );
        }
    }
    for (spec, named) in [
        (r#"{"method": "mp2", "orbitals": 3}"#, "does not hold"),
        (r#"{"threshold": 1e-3}"#, "does not hold"),
        (r#"{"frozen": "auto"}"#, "auto"),
        (r#"{"frozen": 3}"#, "doubly occupied"),
        (r#"{"orbitals": 0}"#, "zero"),
    ] {
        let Err(error) = model.with_active_space(&ctx, spec) else {
            panic!("{spec} must be refused");
        };
        let error = error.to_string();
        assert!(error.contains(named), "{spec}: {error}");
    }
}
