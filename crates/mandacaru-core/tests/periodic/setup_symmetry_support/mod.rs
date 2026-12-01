//! Shared by the `setup_symmetry*` tests: the cells (Si, Al, Mg hcp) and the group-closure check.
#![allow(dead_code)]

use mandacaru_math::units::BOHR_TO_ANGSTROM;
use mandacaru_periodic::space_group::{Magnetism, Tolerances};
use mandacaru_periodic::{setup::symmetry::Geometry, setup::symmetry::Symmetry};
use nalgebra::Matrix3;

pub const T2: f64 = 1e-12;

/// A cell with its atoms; `rows` are ASE-style lattice rows in Angstrom.
pub struct Cell {
    pub lattice: Matrix3<f64>,
    pub fractional: Vec<[f64; 3]>,
    pub species: Vec<u32>,
    /// Initial collinear moment of each atom (Bohr magneton, along z); all zero by default.
    pub moments: Vec<f64>,
    pub grid: [usize; 3],
    pub tolerances: Tolerances,
    pub max_l: usize,
}
impl Cell {
    pub fn new(
        rows: [[f64; 3]; 3],
        fractional: &[[f64; 3]],
        species: u32,
        grid: [usize; 3],
    ) -> Self {
        let rows = Matrix3::from_fn(|i, j| rows[i][j] / BOHR_TO_ANGSTROM);
        Self {
            lattice: rows.transpose(),
            fractional: fractional.to_vec(),
            species: vec![species; fractional.len()],
            moments: vec![0.; fractional.len()],
            grid,
            tolerances: Tolerances::DEFAULT,
            max_l: 4,
        }
    }
    pub fn geometry(&self) -> Geometry<'_> {
        Geometry {
            lattice: self.lattice,
            fractional: &self.fractional,
            species: &self.species,
            grid: self.grid,
            tolerances: self.tolerances,
            max_l: self.max_l,
        }
    }
    /// The collinear magnetism of the moments (none when they are all zero).
    pub fn magnetism(&self) -> Magnetism {
        let vectors: Vec<[f64; 3]> = self.moments.iter().map(|&m| [0., 0., m]).collect();
        Magnetism::of(false, &vectors, &self.tolerances).unwrap()
    }
    pub fn symmetry(&self) -> Symmetry {
        let ctx = mandacaru_math::Context::new(Some(1), 256 << 20).unwrap();
        Symmetry::new(&ctx, &self.geometry(), &self.magnetism()).unwrap()
    }
}
pub fn fcc(a: f64) -> [[f64; 3]; 3] {
    let h = a / 2.;
    [[0., h, h], [h, 0., h], [h, h, 0.]]
}
pub fn silicon(n: usize) -> Cell {
    Cell::new(fcc(5.43), &[[0.; 3], [0.25; 3]], 14, [n; 3])
}
pub fn aluminum() -> Cell {
    Cell::new(fcc(4.05), &[[0.; 3]], 13, [7; 3])
}
pub fn magnesium(n: usize) -> Cell {
    let (a, c) = (3.21, 5.21);
    let rows = [
        [a, 0., 0.],
        [-a / 2., a * 3f64.sqrt() / 2., 0.],
        [0., 0., c],
    ];
    Cell::new(
        rows,
        &[[1. / 3., 2. / 3., 0.25], [2. / 3., 1. / 3., 0.75]],
        12,
        [n, n, 10],
    )
}

/// The `[SYMMETRY]` fields the run log writes for `cell` (a scalar run with its collinear
/// moments), by the log's own path: the Cartesian positions and the row lattice of the geometry,
/// then `Structure::from_positions`, `detect` and the report. The report the setup's own
/// operations are compared with.
pub fn logged(cell: &Cell) -> std::collections::HashMap<String, String> {
    use mandacaru_periodic::space_group::report::{crystal_symmetry_fields, SymmetryReportFlags};
    use mandacaru_periodic::space_group::{detect, Structure};
    let ctx = mandacaru_math::Context::new(Some(1), 64 << 20).unwrap();
    let rows = cell.lattice.transpose();
    let rows = std::array::from_fn(|i| std::array::from_fn(|j| rows[(i, j)]));
    let positions: Vec<[f64; 3]> = cell
        .fractional
        .iter()
        .map(|f| {
            let p = cell.lattice * nalgebra::Vector3::from(*f);
            [p[0], p[1], p[2]]
        })
        .collect();
    let structure = Structure::from_positions(rows, &positions, &cell.species).unwrap();
    let detection = detect(&ctx, &structure, &cell.magnetism(), cell.tolerances).unwrap();
    crystal_symmetry_fields(
        &detection,
        &structure,
        SymmetryReportFlags {
            magnetic: cell.moments.iter().any(|&m| m != 0.),
            spinor: false,
            time_reversal: true,
            kmesh: None,
            flipped_operations: 0,
        },
    )
    .unwrap()
    .into_iter()
    .collect()
}

pub fn key(w: &Matrix3<i32>, t: [f64; 3]) -> ([i32; 9], [i64; 3]) {
    let t = t.map(|x| ((x * 1e6).round() as i64).rem_euclid(1_000_000));
    (std::array::from_fn(|i| w[(i / 3, i % 3)]), t)
}

/// Cartesian operation of kept operation `k`.
pub fn cartesian(cell: &Cell, sym: &Symmetry, k: usize) -> Matrix3<f64> {
    cell.lattice * sym.rotation(k).map(f64::from) * cell.lattice.try_inverse().unwrap()
}

/// The kept node permutations are a group: every product is a kept permutation.
pub fn closed_under_composition(sym: &Symmetry, nodes: usize) {
    let perms: Vec<Vec<usize>> = (0..sym.len())
        .map(|k| {
            let map = sym.node_map(k).unwrap();
            (0..nodes).map(|flat| map.image_flat(flat)).collect()
        })
        .collect();
    let set: std::collections::HashSet<_> = perms.iter().collect();
    for a in &perms {
        for b in &perms {
            let product: Vec<usize> = b.iter().map(|&i| a[i]).collect();
            assert!(
                set.contains(&product),
                "the kept permutations are not closed"
            );
        }
    }
}
