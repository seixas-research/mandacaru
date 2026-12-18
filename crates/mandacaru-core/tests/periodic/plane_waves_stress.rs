//! The stress of the plane-wave ground state (`mandacaru_periodic::plane_waves`) at a fixed set of
//! plane waves: cubic silicon's is isotropic and symmetric, a compressed cell pushes out and an
//! expanded one pulls in, a cell stretched along one axis has its largest stress along it, and
//! float32 gives the same tensor within its tolerance.

use crate::plane_waves_forces::{grid, run, silicon, SILICON};
use crate::setup_support::Spec;
use mandacaru_periodic::plane_waves::PlaneWaveResult;
use mandacaru_periodic::real::PeriodicReal;

const CUTOFF: f64 = 5.;
/// Gamma alone over-binds the cell by tens of GPa; this mesh puts the zero of the pressure near the
/// lattice constant.
const MESH: [usize; 3] = [2, 2, 2];

/// Silicon on the whole mesh `mesh` with the lattice scaled by `1 + strain[axis]` along each
/// Cartesian axis (the atoms stay at their fractional places), on one density grid for every
/// strain.
fn strained(strain: [f64; 3], mesh: [usize; 3]) -> Spec {
    let mut spec = silicon(CUTOFF, 0.25, mesh);
    spec.grid = [grid(CUTOFF, 1.1 * SILICON / 2f64.sqrt()); 3];
    for mut column in spec.lattice.column_iter_mut() {
        for axis in 0..3 {
            column[axis] *= 1. + strain[axis];
        }
    }
    spec
}

fn stress_of<R: PeriodicReal>(spec: &Spec) -> [[f64; 3]; 3]
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let result: PlaneWaveResult<R> = run(spec, CUTOFF, true);
    let s = result.stress.unwrap();
    std::array::from_fn(|a| std::array::from_fn(|b| s[a][b].report()))
}

fn pressure(s: &[[f64; 3]; 3]) -> f64 {
    -(s[0][0] + s[1][1] + s[2][2]) / 3.
}

#[test]
fn the_stress_of_cubic_silicon_is_isotropic_and_symmetric() {
    let s = stress_of::<f64>(&strained([0.; 3], [1, 1, 1]));
    println!("cubic Si stress (Ha/Bohr^3): {s:?}");
    let diagonal = (s[0][0] + s[1][1] + s[2][2]) / 3.;
    for a in 0..3 {
        assert!((s[a][a] - diagonal).abs() < 1e-7, "{s:?}");
        for b in 0..3 {
            if a != b {
                assert!(s[a][b].abs() < 1e-7, "{s:?}");
                assert_eq!(s[a][b], s[b][a]);
            }
        }
    }
}

#[test]
fn a_compressed_cell_pushes_out_and_an_expanded_one_pulls_in() {
    let compressed = pressure(&stress_of::<f64>(&strained([-0.04; 3], MESH)));
    let expanded = pressure(&stress_of::<f64>(&strained([0.04; 3], MESH)));
    println!("pressure at -4 %: {compressed:.3e}, at +4 %: {expanded:.3e} Ha/Bohr^3");
    // A compressed cell pushes out (positive pressure), an expanded one pulls in.
    assert!(
        compressed > 0. && expanded < 0.,
        "{compressed:e} {expanded:e}"
    );
}

#[test]
fn a_cell_stretched_along_x_has_its_largest_stress_along_x() {
    let s = stress_of::<f64>(&strained([0.03, 0., 0.], MESH));
    println!("stress under strain along x: {s:?}");
    assert!(s[0][0].abs() > s[1][1].abs() && s[0][0] > 0., "{s:?}");
    assert!(
        (s[1][1] - s[2][2]).abs() < 1e-7 + 1e-3 * s[1][1].abs(),
        "{s:?}"
    );
}

#[test]
fn float32_stress_agrees_with_float64() {
    let spec = strained([0.03, 0., 0.], [1, 1, 1]);
    let wide = stress_of::<f64>(&spec);
    let narrow = stress_of::<f32>(&spec);
    println!("float64 {wide:?} float32 {narrow:?}");
    for a in 0..3 {
        for b in 0..3 {
            assert!((wide[a][b] - narrow[a][b]).abs() < 2e-5 + 0.02 * wide[a][b].abs());
        }
    }
}

/// A float32 metal on a dense mesh: the stress re-diagonalizes from converged states, whose
/// residuals sit at the floor of the arithmetic; that is a stop, not a stagnation.
#[test]
fn a_float32_metal_on_a_dense_mesh_gets_its_stress() {
    use crate::plane_waves_forces::EV;
    use crate::setup_support;
    use mandacaru_math::{Context, Real};
    use mandacaru_periodic::{
        plane_waves::{self, Request},
        setup::parse::create_medium_setup,
        Options,
    };
    let cutoff = 14.;
    let mut spec = setup_support::fixture_spec("al_fcc_gamma");
    spec.mesh = [6, 6, 6];
    spec.reduce = true;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<f32>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: true,
    };
    let options = Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations: 120,
        width: 0.1 / EV,
        ..Options::default()
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    let s = result.stress.unwrap();
    let diagonal = (s[0][0] + s[1][1] + s[2][2]).report() / 3.;
    println!(
        "float32 Al stress diagonal {diagonal:e}, {} iterations",
        result.iterations
    );
    for a in 0..3 {
        assert!((s[a][a].report() - diagonal).abs() < 2e-4, "{s:?}");
    }
}
