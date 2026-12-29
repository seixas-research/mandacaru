//! The irrep blocks of the Fock matrix (`IrrepBlocks`, `DensityProjector::diagonalize`): the gates
//! on synthetic operations, the merge of the levels, and, on the aligned STO-3G water, that the
//! SCF solved block by block reaches the state of the same SCF solved whole.
use super::*;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use nalgebra::{Matrix3, Rotation3, Vector3};

const CENTER: f64 = 4.2;

/// The aligned water (the molecule in the xz plane, the twofold axis along z), all-electron STO-3G
/// at a grid of 0.20 Angstrom, where the plain state already keeps C2v.
fn aligned_water(ctx: &Context) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![
            [CENTER, CENTER, CENTER],
            [CENTER - 0.7569, CENTER, CENTER + 0.5859],
            [CENTER + 0.7569, CENTER, CENTER + 0.5859],
        ],
        [[8.4, 0., 0.], [0., 8.4, 0.], [0., 0., 8.4]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.20 / 0.529177210903; 3], false, false).unwrap();
    let spec = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[3],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#;
    MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None).unwrap()
}

/// The group `{E, sigma}` of one mirror, whose elements are `diag(1, 1, 1)` and `diag(1, 1, -1)`.
fn mirror_group() -> PointGroup {
    PointGroup::from_operations(
        Vector3::zeros(),
        vec![
            Matrix3::identity(),
            Matrix3::from_diagonal(&Vector3::new(1., 1., -1.)),
        ],
        "Cs".into(),
        false,
        1e-4,
        2.,
    )
    .unwrap()
}

fn diagonal(values: &[f64]) -> Matrix {
    Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
        values.len(),
        values.iter().map(|&v| C64::new(v, 0.)),
    ))
}

/// The reason `IrrepBlocks::of` gives for building none.
fn reason(group: &PointGroup, operators: &[Matrix], core: &Matrix) -> String {
    match IrrepBlocks::of(group, operators, core, 1.) {
        Err(reason) => reason,
        Ok(_) => panic!("the blocks were built"),
    }
}

#[test]
fn a_group_without_an_involution_has_no_irrep_blocks() {
    let turn =
        Rotation3::from_axis_angle(&Vector3::z_axis(), 2. * std::f64::consts::PI / 3.).into_inner();
    let c3 = PointGroup::from_operations(
        Vector3::zeros(),
        vec![Matrix3::identity(), turn, turn * turn],
        "C3".into(),
        false,
        1e-4,
        2.,
    )
    .unwrap();
    let text = reason(&c3, &[], &Matrix::identity(3, 3));
    println!("C3: {text}");
    assert!(
        text.contains("no Abelian subgroup of exponent two"),
        "{text}"
    );
}

#[test]
fn operations_that_are_not_a_representation_or_leave_the_core_are_refused_by_name() {
    let group = mirror_group();
    // The mirror acting as one half of the identity is no representation: the projector of the
    // symmetric irrep has the eigenvalue 3/4.
    let half = diagonal(&[0.5, 0.5]);
    let text = reason(&group, &[diagonal(&[1., 1.]), half], &diagonal(&[1., 2.]));
    println!("not a representation: {text}");
    assert!(text.contains("not 0 or 1"), "{text}");
    // A real mirror and a core operator that couples the two irreps.
    let mut core = diagonal(&[1., 2.]);
    core[(0, 1)] = C64::new(0.1, 0.);
    core[(1, 0)] = C64::new(0.1, 0.);
    let text = reason(&group, &[diagonal(&[1., 1.]), diagonal(&[1., -1.])], &core);
    println!("core between the irreps: {text}");
    assert!(text.contains("between the irreps"), "{text}");
}

#[test]
fn the_levels_of_the_blocks_are_merged_ascending_and_the_coupling_is_dropped() {
    let group = mirror_group();
    let operators = [diagonal(&[1., 1.]), diagonal(&[1., -1.])];
    let blocks = IrrepBlocks::of(&group, &operators, &diagonal(&[1., 2.]), 1.)
        .unwrap_or_else(|reason| panic!("{reason}"));
    assert_eq!(
        blocks.record(),
        FockBlocking::Blocked {
            order: 2,
            dimensions: vec![1, 1]
        }
    );
    // The antisymmetric function lies lower, so it is the first column.
    let f = diagonal(&[1., -2.]);
    assert!(blocks.between(&f) < 1e-15);
    let (levels, c) = blocks.diagonalize(&f).unwrap();
    println!("levels {levels:?}");
    assert_eq!(levels, vec![-2., 1.]);
    assert!((c[(1, 0)].norm() - 1.).abs() < 1e-14 && c[(0, 0)].norm() < 1e-14);
    assert!((c[(0, 1)].norm() - 1.).abs() < 1e-14 && c[(1, 1)].norm() < 1e-14);
}

/// The projector of the mirror group on two functions, blocked.
fn mirror_projector(ctx: &Context) -> Arc<DensityProjector> {
    let operators = vec![diagonal(&[1., 1.]), diagonal(&[1., -1.])];
    let group = mirror_group();
    let blocks = IrrepBlocks::of(&group, &operators, &diagonal(&[1., 2.]), 1.)
        .unwrap_or_else(|reason| panic!("{reason}"));
    Arc::new(DensityProjector {
        operators,
        group: ProjectionGroup {
            label: "Cs".into(),
            order: 2,
            continuous: false,
            blocking: blocks.record(),
        },
        blocks: Some(blocks),
        coupled: Mutex::new(None),
        _memory: ctx.reserve(0).unwrap(),
    })
}

#[test]
fn a_matrix_coupling_the_irreps_is_solved_whole_and_the_record_says_so() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let projector = mirror_projector(&ctx);
    // A matrix of the group: solved block by block, the record stays blocked.
    let (levels, _) =
        DensityProjector::diagonalize(Some(&projector), diagonal(&[1., -2.])).unwrap();
    assert_eq!(levels, vec![-2., 1.]);
    assert!(matches!(
        projector.record().blocking,
        FockBlocking::Blocked { .. }
    ));
    // A matrix that broke the group by 0.3 (an off-diagonal entry between the two irreps): the
    // whole matrix is diagonalized, its levels are the whole ones, not the blocks' without the
    // coupling, and the record of the run is whole with the size of the coupling.
    let mut f = diagonal(&[1., -2.]);
    f[(0, 1)] = C64::new(0.3, 0.);
    f[(1, 0)] = C64::new(0.3, 0.);
    let (levels, _) = DensityProjector::diagonalize(Some(&projector), f.clone()).unwrap();
    let (whole, _) = eigen(f).unwrap();
    assert_eq!(levels, whole);
    let FockBlocking::Whole { reason } = projector.record().blocking else {
        panic!("the record stayed blocked");
    };
    println!("{reason}");
    assert!(reason.contains("between the irreps"), "{reason}");
    // The part between the irreps is 0.3 of the largest entry, 2.
    assert!(reason.contains("1.500e-1"), "{reason}");
}

/// The largest `min_s |U c_j - s c_j|` over the orbitals `c_j` and the `operators`: zero when every
/// orbital is an eigenvector (sign `s`) of every operation, as an orbital of one irrep is.
fn adaptation(operators: &[Matrix], c: &Matrix) -> f64 {
    let mut worst = 0f64;
    for u in operators {
        for j in 0..c.ncols() {
            let v = c.column(j).into_owned();
            let image = u * &v;
            let defect = |sign: f64| {
                (&image - &v * C64::new(sign, 0.))
                    .iter()
                    .map(|x| x.norm())
                    .fold(0f64, f64::max)
            };
            worst = worst.max(defect(1.).min(defect(-1.)));
        }
    }
    worst
}

/// The same projector with the blocks taken away: the symmetrized SCF solved whole.
fn unblocked(projector: &DensityProjector, ctx: &Context) -> Arc<DensityProjector> {
    Arc::new(DensityProjector {
        operators: projector.operators.clone(),
        group: ProjectionGroup {
            blocking: FockBlocking::Whole {
                reason: "taken away by the test".into(),
            },
            ..projector.group.clone()
        },
        blocks: None,
        coupled: Mutex::new(None),
        _memory: ctx.reserve(0).unwrap(),
    })
}

#[test]
fn the_blocked_symmetrized_scf_reaches_the_state_of_the_whole_one() {
    // The same start and the same projector operations, once with the Fock matrix solved per
    // irrep and once whole: the energies agree to 1e-10 Ha, the densities and the levels with
    // them, and only the blocked orbitals are eigenvectors of every operation.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let integrals = aligned_water(&ctx);
        let m = integrals.m();
        let (restricted, unrestricted) = (SpinRep::Restricted, SpinRep::Unrestricted);
        for (method, particles, tolerance) in
            [(restricted, [5, 5], 1e-12), (unrestricted, [5, 4], 1e-10)]
        {
            let options = ScfOptions {
                tolerance,
                symmetrize: true,
                ..Default::default()
            };
            let blocked = integrals
                .density_projector(method, &options)
                .unwrap()
                .expect("the water has a point group");
            let FockBlocking::Blocked { order, dimensions } = &blocked.group.blocking else {
                panic!("not blocked: {:?}", blocked.group.blocking);
            };
            assert_eq!((*order, dimensions.iter().sum::<usize>()), (4, m));
            let cubes: usize = dimensions.iter().map(|d| d.pow(3)).sum();
            let whole_cubes = m.pow(3);
            println!(
                "{}: order {order} subgroup, block dimensions {dimensions:?} (signature bits), \
                 sum n^3 = {cubes} against n^3 = {whole_cubes}",
                method.name()
            );
            let whole = unblocked(&blocked, &ctx);
            let h = integrals.core_operator(method).unwrap();
            let (_, core) = eigen(h.clone()).unwrap();
            let start = vec![core; if method == restricted { 1 } else { 2 }];
            let run = |projector: &Arc<DensityProjector>| {
                integrals
                    .context
                    .run(|| {
                        iterate(
                            &FockSource::whole(&integrals).unwrap(),
                            method,
                            &h,
                            particles,
                            start.clone(),
                            &options,
                            Some(projector),
                            0,
                        )
                    })
                    .unwrap()
            };
            let (with, without) = (run(&blocked), run(&whole));
            assert!(with.converged && without.converged);
            let gap = (with.energy - without.energy).abs();
            let density = with
                .densities
                .iter()
                .zip(&without.densities)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).norm()))
                .fold(0f64, f64::max);
            let levels = with
                .energies
                .iter()
                .zip(&without.energies)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()))
                .fold(0f64, f64::max);
            let adapted = |c: &[Matrix]| {
                c.iter()
                    .map(|c| adaptation(&blocked.operators, c))
                    .fold(0f64, f64::max)
            };
            println!(
                "{}: E blocked {:.12} ({} iterations), whole {:.12} ({} iterations); |dE| \
                 {gap:.3e}, density {density:.3e}, levels {levels:.3e}; orbitals off an irrep: \
                 blocked {:.3e}, whole {:.3e}",
                method.name(),
                with.energy,
                with.history.len(),
                without.energy,
                without.history.len(),
                adapted(&with.coefficients),
                adapted(&without.coefficients)
            );
            // The Fock matrix of the converged density has no part between the irreps above the
            // gate of the solve (so no solve of the run was whole), and its size is the margin.
            let fock_of_density = fock(
                integrals.eri().unwrap().as_ref(),
                &h,
                &with.densities,
                method,
            )
            .unwrap();
            let coupling = fock_of_density
                .iter()
                .map(|f| {
                    let scale = f.iter().map(|v| v.norm()).fold(1f64, f64::max);
                    blocked.blocks.as_ref().unwrap().between(f) / scale
                })
                .fold(0f64, f64::max);
            println!(
                "{}: Fock part between the irreps {coupling:.3e} (relative), gate \
                 {FOCK_COUPLING_TOLERANCE:.0e}",
                method.name()
            );
            assert!(coupling < FOCK_COUPLING_TOLERANCE);
            assert_eq!(blocked.record().blocking, blocked.group.blocking);
            assert!(gap < 1e-10, "the blocked energy moved by {gap:.3e} Ha");
            assert!(density < 1e-8, "the density moved by {density:.3e}");
            assert!(levels < 1e-8, "the levels moved by {levels:.3e}");
            assert!(adapted(&with.coefficients) < 1e-10);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
