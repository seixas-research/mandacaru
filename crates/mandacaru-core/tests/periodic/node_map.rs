//! The affine node maps of the kept space-group operations against the table of images the setup
//! stored per operation before them. The reference here is that table, expanded by the loop the
//! setup used to run (`W N_i / N_j` and `round(N t)` from the operation, `rem_euclid` per node), so
//! every image, the row walk, the walk over all operations and the group average of a field
//! (`node_map::average`, the loop of `solver::sym_field`) are checked against it exactly, in
//! integers and bit for bit in floating point.
use crate::setup_symmetry_support;

use mandacaru_periodic::node_map::{average, walk, NodeMap};
use nalgebra::Matrix3;
use setup_symmetry_support::*;

/// The table of images of operation `(w, t)` on the grid, as the setup once stored it.
fn old_table(grid: [usize; 3], w: &Matrix3<i32>, t: [f64; 3]) -> Vec<usize> {
    let size = grid.map(|v| v as i64);
    let scale: [[i64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let numerator = i64::from(w[(i, j)]) * size[i];
            assert_eq!(numerator % size[j], 0, "the grid must carry the rotation");
            numerator / size[j]
        })
    });
    let shift: [i64; 3] = std::array::from_fn(|i| (t[i] * size[i] as f64).round() as i64);
    let mut out = Vec::with_capacity(grid.iter().product());
    for a in 0..size[0] {
        for b in 0..size[1] {
            for c in 0..size[2] {
                let n = [a, b, c];
                let image: [i64; 3] = std::array::from_fn(|i| {
                    let sum: i64 = (0..3).map(|j| scale[i][j] * n[j]).sum();
                    (sum + shift[i]).rem_euclid(size[i])
                });
                out.push(((image[0] * size[1] + image[1]) * size[2] + image[2]) as usize);
            }
        }
    }
    out
}

fn cells() -> [(&'static str, Cell); 3] {
    [
        ("Si 8^3", silicon(8)),
        ("Al 7^3", aluminum()),
        ("Mg hcp 6x6x10", magnesium(6)),
    ]
}

#[test]
fn the_affine_images_equal_the_old_table_for_every_node_and_operation() {
    for (name, cell) in cells() {
        let sym = cell.symmetry();
        let nodes: usize = cell.grid.iter().product();
        let tables: Vec<Vec<usize>> = (0..sym.len())
            .map(|k| old_table(cell.grid, sym.rotation(k), sym.translation(k)))
            .collect();
        let maps: Vec<NodeMap> = (0..sym.len()).map(|k| sym.node_map(k).unwrap()).collect();
        for (k, map) in maps.iter().enumerate() {
            for flat in 0..nodes {
                assert_eq!(map.image_flat(flat), tables[k][flat], "{name} op {k}");
            }
            let mut seen = 0;
            map.for_each(|flat, image| {
                assert_eq!(image, tables[k][flat], "{name} op {k} row walk");
                seen += 1;
            });
            assert_eq!(seen, nodes, "{name} op {k}");
            // The table a snapshot file lists is read back to the same map.
            let back = NodeMap::from_table(cell.grid, |flat| Ok(tables[k][flat])).unwrap();
            assert_eq!(back, *map, "{name} op {k}");
            assert!(map.is_permutation(&mut vec![false; nodes]), "{name} op {k}");
        }
        // All operations at once, as the symmetrization walks them.
        let mut visited = 0;
        walk(cell.grid, &maps, |flat, images| {
            for (o, &image) in images.iter().enumerate() {
                assert_eq!(image, tables[o][flat], "{name} op {o} walk");
            }
            visited += 1;
        });
        assert_eq!(visited, nodes, "{name}");
        println!(
            "{name}: {} operations on {nodes} nodes, {} images equal the table; {} bytes of maps for {} bytes of tables",
            maps.len(),
            maps.len() * nodes,
            maps.len() * std::mem::size_of::<NodeMap>(),
            maps.len() * nodes * std::mem::size_of::<usize>()
        );
    }
}

#[test]
fn the_group_average_of_a_field_is_bit_identical_to_the_table_average() {
    for (name, cell) in cells() {
        let sym = cell.symmetry();
        let nodes: usize = cell.grid.iter().product();
        let tables: Vec<Vec<usize>> = (0..sym.len())
            .map(|k| old_table(cell.grid, sym.rotation(k), sym.translation(k)))
            .collect();
        let maps: Vec<NodeMap> = (0..sym.len()).map(|k| sym.node_map(k).unwrap()).collect();
        // A field of mixed magnitudes and signs with signed zeros in it.
        let field: Vec<f64> = (0..nodes)
            .map(|k| match k % 11 {
                0 => 0.,
                1 => -0.,
                _ => {
                    let x = (k as f64 * 0.731).sin() * 10f64.powi((k % 7) as i32 - 3);
                    x + 1e-9 * (k as f64).cos()
                }
            })
            .collect();
        let count = tables.len() as f64;
        let want: Vec<f64> = (0..nodes)
            .map(|k| tables.iter().map(|p| field[p[k]]).sum::<f64>() / count)
            .collect();
        let mut got = vec![f64::NAN; nodes];
        average(cell.grid, &maps, &field, &mut got);
        let differing = want
            .iter()
            .zip(&got)
            .filter(|(w, g)| w.to_bits() != g.to_bits())
            .count();
        println!(
            "{name}: {nodes} nodes averaged over {} operations, {differing} differ in a bit",
            maps.len()
        );
        assert_eq!(differing, 0, "{name}");
    }
}

#[test]
fn a_table_that_is_not_an_affine_map_or_not_a_permutation_is_refused() {
    let grid = [4, 4, 4];
    let c2 = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
    let map = NodeMap::new(grid, c2, [0; 3]).unwrap();
    let table: Vec<usize> = (0..64).map(|flat| map.image_flat(flat)).collect();
    assert_eq!(
        NodeMap::from_table(grid, |flat| Ok(table[flat])).unwrap(),
        map
    );
    // Two entries swapped: still a permutation, no longer one operation's images.
    let mut swapped = table.clone();
    swapped.swap(1, 2);
    let error = NodeMap::from_table(grid, |flat| Ok(swapped[flat])).unwrap_err();
    assert!(error.to_string().contains("affine"), "{error}");
    // An entry outside the grid.
    let mut outside = table.clone();
    outside[5] = 64;
    assert!(NodeMap::from_table(grid, |flat| Ok(outside[flat])).is_err());
    // An affine map that is not onto: doubling the first coordinate on four nodes.
    let doubling = NodeMap::new(grid, [[2, 0, 0], [0, 1, 0], [0, 0, 1]], [0; 3]).unwrap();
    assert!(!doubling.is_permutation(&mut [false; 64]));
    // An empty axis has no node map.
    assert!(NodeMap::identity([4, 0, 4]).is_err());
}

#[test]
fn maps_that_move_every_node_alike_compare_equal() {
    // The entries are kept modulo the grid: -1 and 3, 4 and 0 name the same move on a 4-grid,
    // and a column on an axis of one node never matters.
    let grid = [4, 4, 1];
    let a = NodeMap::new(grid, [[-1, 0, 7], [0, -1, 5], [3, 2, -1]], [4, 8, 3]).unwrap();
    let b = NodeMap::new(grid, [[3, 0, 0], [0, 3, 0], [0, 0, 0]], [0, 0, 0]).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, NodeMap::identity(grid).unwrap());
    for flat in 0..16 {
        assert_eq!(a.image_flat(flat), b.image_flat(flat));
    }
}
