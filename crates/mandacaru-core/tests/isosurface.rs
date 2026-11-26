//! MG-V1: the viewer's geometry kernels (`math::isosurface`): the triangles of a signed field on
//! a skewed grid, a sphere and an empty level, checked against what a surface must be (its
//! vertices on the level, its area), and the enclosing levels exactly.
use mandacaru_math::{isosurface::enclosing_level, isosurface::marching_tetrahedra};

/// The Cartesian coordinates of the nodes of an `n^3` grid whose axes are the columns of
/// `step` (a skewed grid when `step` is not diagonal), centered on the origin.
fn nodes(n: usize, step: [[f64; 3]; 3]) -> [Vec<f64>; 3] {
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    let centre = 0.5 * (n as f64 - 1.);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let (a, b, c) = (i as f64 - centre, j as f64 - centre, k as f64 - centre);
                for (axis, coordinates) in out.iter_mut().enumerate() {
                    coordinates.push(a * step[axis][0] + b * step[axis][1] + c * step[axis][2]);
                }
            }
        }
    }
    out
}

fn area(triangle: &[[f64; 3]; 3]) -> f64 {
    let u = [0, 1, 2].map(|a| triangle[1][a] - triangle[0][a]);
    let v = [0, 1, 2].map(|a| triangle[2][a] - triangle[0][a]);
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    0.5 * cross.iter().map(|c| c * c).sum::<f64>().sqrt()
}

#[test]
fn the_vertices_of_a_linear_field_on_a_skewed_grid_lie_exactly_on_its_level() {
    let n = 7;
    let step = [[0.5, 0.1, 0.0], [0.0, 0.4, 0.05], [0.1, 0.0, 0.45]];
    let [x, y, z] = nodes(n, step);
    let field = |p: [f64; 3]| 0.7 * p[0] - 1.1 * p[1] + 0.4 * p[2];
    let values: Vec<f64> = (0..n * n * n).map(|m| field([x[m], y[m], z[m]])).collect();
    let level = 0.13;
    let triangles = marching_tetrahedra([n; 3], &values, [&x, &y, &z], level).unwrap();
    assert!(!triangles.is_empty());
    let miss = triangles
        .iter()
        .flatten()
        .map(|p| (field(*p) - level).abs())
        .fold(0f64, f64::max);
    println!(
        "{} triangles, worst vertex miss {miss:.1e}",
        triangles.len()
    );
    assert!(miss <= 1e-12, "{miss:e}");
}

#[test]
fn a_sphere_is_a_closed_surface_of_the_right_radius_and_area() {
    let n = 41;
    let h = 0.1;
    let [x, y, z] = nodes(n, [[h, 0., 0.], [0., h, 0.], [0., 0., h]]);
    let values: Vec<f64> = (0..n * n * n)
        .map(|m| (x[m] * x[m] + y[m] * y[m] + z[m] * z[m]).sqrt())
        .collect();
    // No node sits exactly on the level (a node at distance 1.3 from the center would).
    let radius = 1.3037;
    let triangles = marching_tetrahedra([n; 3], &values, [&x, &y, &z], radius).unwrap();
    let worst = triangles
        .iter()
        .flatten()
        .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - radius).abs())
        .fold(0f64, f64::max);
    let total: f64 = triangles.iter().map(area).sum();
    let exact = 4. * std::f64::consts::PI * radius * radius;
    println!(
        "{} triangles, worst radius miss {worst:.1e}, area {total:.4} against {exact:.4}",
        triangles.len()
    );
    // Linear interpolation along the edges of a tetrahedron: the vertices sit within O(h^2) of
    // the sphere and the area within a few percent.
    assert!(worst < 0.01 * radius, "{worst}");
    assert!(
        (total - exact).abs() < 0.03 * exact,
        "{total} against {exact}"
    );
    // Every edge of a closed surface is shared by two triangles: the vertices pair up.
    let mut edges = std::collections::BTreeMap::<([i64; 3], [i64; 3]), usize>::new();
    let key = |p: &[f64; 3]| p.map(|c| (c * 1e9).round() as i64);
    for triangle in &triangles {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let (p, q) = (key(&triangle[a]), key(&triangle[b]));
            if p != q {
                *edges.entry((p.min(q), p.max(q))).or_default() += 1;
            }
        }
    }
    assert!(edges.values().all(|&count| count == 2), "an open edge");
}

#[test]
fn a_level_outside_the_field_has_no_triangles() {
    let n = 5;
    let [x, y, z] = nodes(n, [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    let values: Vec<f64> = (0..n * n * n).map(|m| x[m] * x[m] + y[m] + z[m]).collect();
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(marching_tetrahedra([n; 3], &values, [&x, &y, &z], top + 1.)
        .unwrap()
        .is_empty());
}

#[test]
fn the_enclosing_levels_are_those_of_the_ranked_weights() {
    // Ranked 4, 3, 2, 1 of a total of 10: the running shares are 0.4, 0.7, 0.9, 1.
    let weights = [2., 4., 1., 3.];
    for (fraction, level) in [(0.1, 4.), (0.35, 4.), (0.5, 3.), (0.75, 2.), (0.95, 1.)] {
        assert_eq!(
            enclosing_level(&weights, fraction).unwrap(),
            level,
            "{fraction}"
        );
    }
    for fraction in [0., 1., 1.5] {
        assert!(enclosing_level(&weights, fraction)
            .unwrap_err()
            .to_string()
            .contains("enclosed"));
    }
    assert!(enclosing_level(&[0., 0.], 0.5)
        .unwrap_err()
        .to_string()
        .contains("zero everywhere"));
}
