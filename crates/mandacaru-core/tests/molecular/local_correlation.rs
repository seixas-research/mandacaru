use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{correlation, local_correlation, MolecularIntegrals};

#[test]
fn full_domains_and_zero_pno_cutoff_recover_canonical_mp2_energy_and_density() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1; 4],
            vec![
                [3., 3., 1.95],
                [3., 3., 2.65],
                [3., 3., 3.35],
                [3., 3., 4.05],
            ],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.9; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            Some(1e-10),
            Default::default(),
        )
        .unwrap();
        let reference = integrals
            .mean_field("rhf", [2, 2], &Default::default())
            .unwrap();
        assert!(reference.converged);
        let options = local_correlation::Options {
            full_domains: true,
            pno_cutoff: 0.,
            ..Default::default()
        };
        let local = local_correlation::calculate(&integrals, &reference, &[], &options).unwrap();
        assert!(!reference.has_model());
        let model = reference.model(&integrals).unwrap();
        let two = model.dense_two(&ctx, "the canonical reference").unwrap();
        let canonical = correlation::natural_orbitals(
            &ctx,
            4,
            model.one.as_slice(),
            &two,
            2,
            model.exchange_madelung,
        )
        .unwrap();
        assert!(
            (local.mp2.correlation_energy - canonical.correlation_energy).abs() < 1e-7,
            "local {} canonical {}",
            local.mp2.correlation_energy,
            canonical.correlation_energy
        );
        assert!(local
            .mp2
            .virtual_occupations
            .as_slice()
            .iter()
            .zip(canonical.virtual_occupations.as_slice())
            .all(|(a, b)| (a - b).abs() < 1e-6));
        assert!(local
            .mp2
            .occupied_density
            .as_slice()
            .iter()
            .zip(canonical.occupied_density.as_slice())
            .all(|(a, b)| (a - b).abs() < 1e-6));
        assert_eq!(local.pno_counts, [2, 2, 2]);
        assert!(local.iterations > 0);
        let frozen = local_correlation::calculate(&integrals, &reference, &[0], &options).unwrap();
        let reduced = model.reduce(&ctx, &[0], &[1, 2, 3]).unwrap();
        let two = reduced
            .dense_two(&ctx, "the frozen-core reference")
            .unwrap();
        let canonical = correlation::natural_orbitals(
            &ctx,
            3,
            reduced.one.as_slice(),
            &two,
            1,
            reduced.exchange_madelung,
        )
        .unwrap();
        assert!((frozen.mp2.correlation_energy - canonical.correlation_energy).abs() < 1e-7);
        assert!((frozen.mp2.occupied_occupations.as_slice()[0] - 2.).abs() < 1e-12);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn open_shell_dlpno_mp2_matches_rhf_on_closed_shell_and_canonical_ump2_at_full_domains() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    {
        // 1. Closed-shell H4 run as UHF matches RHF DLPNO-MP2 (< 1e-10 Ha).
        let h4 = Geometry::new(
            vec![1; 4],
            vec![
                [3., 3., 1.95],
                [3., 3., 2.65],
                [3., 3., 3.35],
                [3., 3., 4.05],
            ],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid4 = SpatialGrid::from_geometry(&h4, [0.9; 3], false, false).unwrap();
        let int4 = MolecularIntegrals::new(
            &ctx,
            h4,
            grid4,
            r#"{"name":"HAO"}"#,
            "spectral",
            Some(1e-10),
            Default::default(),
        )
        .unwrap();
        let rhf = int4.mean_field("rhf", [2, 2], &Default::default()).unwrap();
        let uhf = int4.mean_field("uhf", [2, 2], &Default::default()).unwrap();
        let full_opts = local_correlation::Options {
            full_domains: true,
            pno_cutoff: 0.,
            amplitude_tolerance: 1e-12,
            ..Default::default()
        };
        let r_res = local_correlation::calculate(&int4, &rhf, &[], &full_opts).unwrap();
        let u_res = local_correlation::calculate(&int4, &uhf, &[], &full_opts).unwrap();
        assert!(
            (r_res.mp2.correlation_energy - u_res.mp2.correlation_energy).abs() < 1e-10,
            "rhf {} uhf {}",
            r_res.mp2.correlation_energy,
            u_res.mp2.correlation_energy
        );
        for (a, b) in r_res
            .mp2
            .virtual_occupations
            .as_slice()
            .iter()
            .zip(u_res.mp2.virtual_occupations.as_slice())
        {
            assert!((a - b).abs() < 1e-10, "occ mismatch: {a} vs {b}");
        }

        // 2. Open-shell H3 doublet [2, 1] at full domains + pno_cutoff=0 matches canonical UMP2 (< 1e-9 Ha).
        let h3 = Geometry::new(
            vec![1; 3],
            vec![[3., 3., 2.2], [3., 3., 3.0], [3., 3., 3.9]],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid3 = SpatialGrid::from_geometry(&h3, [0.9; 3], false, false).unwrap();
        let int3 = MolecularIntegrals::new(
            &ctx,
            h3,
            grid3,
            r#"{"name":"HAO"}"#,
            "spectral",
            Some(1e-10),
            Default::default(),
        )
        .unwrap();
        let uhf3 = int3.mean_field("uhf", [2, 1], &Default::default()).unwrap();
        assert!(uhf3.converged);
        let local3 = local_correlation::calculate(&int3, &uhf3, &[], &full_opts).unwrap();
        let canonical3 = mandacaru_molecular::correlation::open_shell_natural_orbitals(
            &int3,
            &uhf3.model_orbitals,
            2,
            1,
        )
        .unwrap();
        assert!(
            (local3.mp2.correlation_energy - canonical3.correlation_energy).abs() < 1e-9,
            "local3 {} canonical3 {}",
            local3.mp2.correlation_energy,
            canonical3.correlation_energy
        );
        for (a, b) in local3
            .mp2
            .virtual_occupations
            .as_slice()
            .iter()
            .zip(canonical3.virtual_occupations.as_slice())
        {
            assert!((a - b).abs() < 1e-9, "h3 vir occ mismatch: {a} vs {b}");
        }
        // Production active_model with method="dlpno-mp2" works on UHF too.
        let model = uhf3
            .active_model(&int3, r#"{"orbitals": 3, "method": "dlpno-mp2"}"#)
            .unwrap();
        assert_eq!(model.orbital_indices.len(), 3);
        // PNO convergence on open-shell H3: tighter pno_cutoff approaches canonical UMP2.
        let mut prev_err = f64::INFINITY;
        for cutoff in [1e-2, 1e-4, 0.0] {
            let opts = local_correlation::Options {
                full_domains: true,
                pno_cutoff: cutoff,
                amplitude_tolerance: 1e-12,
                ..Default::default()
            };
            let res = local_correlation::calculate(&int3, &uhf3, &[], &opts).unwrap();
            let err = (res.mp2.correlation_energy - canonical3.correlation_energy).abs();
            assert!(
                err <= prev_err + 1e-12,
                "non-monotone PNO convergence: {err} > {prev_err}"
            );
            prev_err = err;
        }
        assert!(prev_err < 1e-9);
    }
    assert_eq!(ctx.memory_used(), 0);
}
