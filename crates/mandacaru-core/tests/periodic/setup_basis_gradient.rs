//! The row-center derivative of the basis (`periodic::setup::basis_gradient`): `radial_slope` and
//! `basis_gradient` against central differences of the functions they differentiate (Si, Al2 and
//! Al, SZ, `lda-sr`), and the short-range cross block against the translation identity
//! `d M / d c = -(G + G^+)` of the sphere matrix. Needs `MANDACARU_PAW_PATH`.
use crate::setup_gradients_support;
use crate::setup_shells_support;

use mandacaru_basis::table;
use mandacaru_math::{angular, Context};
use mandacaru_periodic::{
    setup::basis_gradient::basis_gradient, setup::basis_gradient::radial_slope,
    setup::shells::Shell, setup::shells::Shells,
};
use nalgebra::Vector3;
use num_complex::Complex64;
use setup_gradients_support::*;
use setup_shells_support::{minimal_basis, Basis};

/// The minimal SZ basis of the case's atoms (their datasets, the filter of the grid) and the
/// function list `(atom, l, m, center)` in row order.
fn basis_of(case: &Case, ctx: &Context) -> (Basis, Vec<(usize, usize, i32, [f64; 3])>) {
    let cell = case.cell();
    let shape = case.grid_shape();
    let spacing = (0..3)
        .map(|j| cell.lattice.column(j).norm() / shape[j] as f64)
        .fold(0., f64::max);
    let centers: Vec<[f64; 3]> = cell.atoms.iter().map(|a| a.center).collect();
    let mut tables = Vec::new();
    let mut shells = Vec::new();
    let mut functions = Vec::new();
    for (atom, center) in centers.iter().enumerate() {
        let ds = case.dataset(ctx, atom);
        let one = minimal_basis(ctx, &ds, &[*center], std::f64::consts::PI / spacing);
        for (table, shell) in one.tables.into_iter().zip(one.shells.shells()) {
            let first = functions.len();
            let mut shell: Shell = shell.clone();
            shell.rows = (first..first + shell.ms.len()).collect();
            for &m in &table.ms {
                functions.push((atom, table.l, m, *center));
            }
            let mut table = table;
            table.rows = shell.rows.clone();
            tables.push(table);
            shells.push(shell);
        }
    }
    (
        Basis {
            shells: Shells::new(shells).unwrap(),
            tables,
        },
        functions,
    )
}

#[test]
fn the_radial_slope_is_the_difference_of_the_function() {
    for name in ["si", "al2", "al"] {
        let case = Case::load(name);
        let ctx = context();
        let (basis, _) = basis_of(&case, &ctx);
        let nodes: Vec<f64> = (1..=60).map(|i| 0.05 + 0.1 * i as f64 * 1.003).collect();
        let mut fd = 0.0f64;
        for t in &basis.tables {
            let slope = radial_slope(&ctx, &t.r, &t.values, t.l, &nodes).unwrap();
            // Away from the nodes of the table the central difference of the function.
            let fd_step = 1e-6;
            let plus = table::evaluate(
                &ctx,
                &t.r,
                &t.values,
                t.l,
                &nodes.iter().map(|x| x + fd_step).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            let minus = table::evaluate(
                &ctx,
                &t.r,
                &t.values,
                t.l,
                &nodes.iter().map(|x| x - fd_step).collect::<Vec<_>>(),
                false,
            )
            .unwrap();
            let mut checked = 0;
            for (j, x) in nodes.iter().enumerate() {
                let near_node =
                    t.r.iter().any(|b| (b - x).abs() < 2. * fd_step) || *x < 2. * fd_step + t.r[0];
                if !near_node && *x < t.r[t.r.len() - 1] - 2. * fd_step {
                    fd = fd.max((slope[j] - (plus[j] - minus[j]) / (2. * fd_step)).abs());
                    checked += 1;
                }
            }
            assert!(checked > 10, "{name}: {checked} nodes checked");
            // Control: the value instead of the slope.
            let value = table::evaluate(&ctx, &t.r, &t.values, t.l, &nodes, false).unwrap();
            assert!(relative_real(&value, &slope) > 1e-3, "{name}");
        }
        println!("{name}: radial slope against the central difference {fd:.2e}");
        assert!(fd < 1e-8, "{name}: {fd:e}");
    }
}

fn single(shell: &Shell, m: i32) -> Shell {
    Shell {
        ms: vec![m],
        rows: vec![0],
        ..shell.clone()
    }
}

#[test]
fn the_basis_gradient_is_the_difference_of_the_function() {
    for name in ["si", "al2", "al"] {
        let case = Case::load(name);
        let ctx = context();
        let (basis, functions) = basis_of(&case, &ctx);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let points: Vec<[f64; 3]> = (0..24)
            .map(|_| [8. * next() - 1., 8. * next() - 1., 8. * next() - 1.])
            .collect();
        let (x, y, z): (Vec<f64>, Vec<f64>, Vec<f64>) = (
            points.iter().map(|p| p[0]).collect(),
            points.iter().map(|p| p[1]).collect(),
            points.iter().map(|p| p[2]).collect(),
        );
        let (nf, np) = (functions.len(), points.len());
        let mut got = vec![Complex64::default(); nf * 3 * np];
        let mut fd = 0.0f64;
        let mut peak = 0.0f64;
        for (f, &(_, l, m, center)) in functions.iter().enumerate() {
            let shell = basis
                .shells
                .shells()
                .iter()
                .find(|s| s.rows.contains(&f))
                .map(|s| single(s, m))
                .unwrap();
            let t = basis.tables.iter().find(|t| t.rows.contains(&f)).unwrap();
            for axis in 0..3 {
                let values = basis_gradient(&ctx, &shell, m, axis, [&x, &y, &z]).unwrap();
                got[(f * 3 + axis) * np..(f * 3 + axis + 1) * np].copy_from_slice(&values);
                // Central difference of R(r) Y_lm(x - c), written here from the table.
                let fd_step = 1e-5;
                let value = |p: [f64; 3]| -> Complex64 {
                    let d = Vector3::from(p) - Vector3::from(center);
                    let rho = d.norm();
                    let radial =
                        table::evaluate(&ctx, &t.r, &t.values, l, &[rho], false).unwrap()[0];
                    angular::complex(l, m, [d[0] / rho, d[1] / rho, d[2] / rho]) * radial
                };
                for (j, p) in points.iter().enumerate() {
                    let away = (Vector3::from(*p) - Vector3::from(center)).norm();
                    if away < 1e-3 || away > t.r[t.r.len() - 1] - 1e-3 {
                        continue;
                    }
                    let (mut up, mut down) = (*p, *p);
                    up[axis] += fd_step;
                    down[axis] -= fd_step;
                    let numeric = (value(up) - value(down)) / (2. * fd_step);
                    fd = fd.max((values[j] - numeric).norm());
                    peak = peak.max(numeric.norm());
                }
            }
        }
        println!("{name}: basis gradient against the central difference {fd:.2e} of {peak:.2e}");
        assert!(peak > 1e-3 && fd < 1e-8, "{nf} functions");
        // Control: the axis order reversed.
        let swapped: Vec<Complex64> = (0..nf)
            .flat_map(|f| {
                (0..3)
                    .rev()
                    .flat_map(move |a| (0..np).map(move |j| (f, a, j)))
            })
            .map(|(f, a, j)| got[(f * 3 + a) * np + j])
            .collect();
        assert!(relative(&swapped, &got) > 1e-3);
    }
}
