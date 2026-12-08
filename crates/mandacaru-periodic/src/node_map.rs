//! How a space-group operation moves the nodes of the real-space grid.
//!
//! An operation `(W, t)` that the grid carries sends the node `n` to `n' = M n + s` modulo the
//! grid, with the integer matrix `M_ij = W_ij N_i / N_j` and the integer shift `s = round(N t)`.
//! A [`NodeMap`] keeps exactly that (120 bytes, whatever the grid) and computes the images when a
//! field is symmetrized, so a crystal holds one small record per operation and never the
//! `n_operations x n_nodes` table of images. The images are exact integer arithmetic: they are the
//! entries the table held, node for node.
//!
//! The map is stored in a canonical form: every entry of row `i` is reduced modulo `N_i`, and the
//! entries of a column whose axis has one node are zero (that coordinate is always 0), so two maps
//! that move every node alike compare equal.
use crate::invalid;
use mandacaru_math::{product, Result};
use mandacaru_models::grid_xc::GridReal;

/// `n'_i = sum_j matrix[i][j] n_j + shift[i]` modulo `N_i`, on the grid of `grid` nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeMap {
    grid: [usize; 3],
    matrix: [[i64; 3]; 3],
    shift: [i64; 3],
}

impl NodeMap {
    /// The map `n' = matrix n + shift` on `grid`. Refused: an empty axis.
    pub fn new(grid: [usize; 3], matrix: [[i64; 3]; 3], shift: [i64; 3]) -> Result<Self> {
        if grid.contains(&0) || grid.iter().any(|&v| i64::try_from(v).is_err()) {
            return Err(invalid(
                "a node map needs a grid of at least one node a side",
            ));
        }
        let size = grid.map(|v| v as i64);
        let mut reduced = [[0i64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                if size[j] > 1 {
                    reduced[i][j] = matrix[i][j].rem_euclid(size[i]);
                }
            }
        }
        Ok(Self {
            grid,
            matrix: reduced,
            shift: std::array::from_fn(|i| shift[i].rem_euclid(size[i])),
        })
    }

    /// The map that moves nothing.
    pub fn identity(grid: [usize; 3]) -> Result<Self> {
        Self::new(grid, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0; 3])
    }

    /// The grid the map acts on.
    pub fn grid(&self) -> [usize; 3] {
        self.grid
    }

    /// The matrix `M` (entries in `0..N_i`) and the shift `s` (in `0..N_i`) of the canonical form.
    pub fn parts(&self) -> ([[i64; 3]; 3], [i64; 3]) {
        (self.matrix, self.shift)
    }

    fn size(&self) -> [i64; 3] {
        self.grid.map(|v| v as i64)
    }

    /// The node `n` goes to.
    pub fn image(&self, node: [usize; 3]) -> [usize; 3] {
        let size = self.size();
        std::array::from_fn(|i| {
            let sum: i64 = (0..3)
                .map(|j| self.matrix[i][j] * node[j] as i64)
                .sum::<i64>()
                + self.shift[i];
            sum.rem_euclid(size[i]) as usize
        })
    }

    /// The flat (C order) node that flat node `flat` goes to.
    pub fn image_flat(&self, flat: usize) -> usize {
        let [_, n1, n2] = self.grid;
        let node = [flat / (n1 * n2), flat / n2 % n1, flat % n2];
        let [a, b, c] = self.image(node);
        (a * n1 + b) * n2 + c
    }

    /// Calls `f(k, image)` for every flat node `k`, in order, with the flat node it goes to. Along
    /// the last axis the image advances by the map's third column, wrapped by one subtraction, so
    /// no division and no table is needed.
    pub fn for_each(&self, mut f: impl FnMut(usize, usize)) {
        let [n0, n1, n2] = self.grid;
        let size = self.size();
        let step = [self.matrix[0][2], self.matrix[1][2], self.matrix[2][2]];
        let mut k = 0;
        for a in 0..n0 as i64 {
            for b in 0..n1 as i64 {
                let mut at: [i64; 3] = std::array::from_fn(|i| {
                    (self.matrix[i][0] * a + self.matrix[i][1] * b + self.shift[i])
                        .rem_euclid(size[i])
                });
                for _ in 0..n2 {
                    f(k, ((at[0] * size[1] + at[1]) * size[2] + at[2]) as usize);
                    k += 1;
                    for i in 0..3 {
                        at[i] += step[i];
                        if at[i] >= size[i] {
                            at[i] -= size[i];
                        }
                    }
                }
            }
        }
    }

    /// Whether the map sends the nodes onto distinct nodes, with `seen` (one flag per node) as
    /// the scratch it fills.
    pub fn is_permutation(&self, seen: &mut [bool]) -> bool {
        seen.fill(false);
        let mut ok = seen.len() == self.grid.iter().product::<usize>();
        if !ok {
            return false;
        }
        self.for_each(|_, image| {
            ok &= !std::mem::replace(&mut seen[image], true);
        });
        ok
    }

    /// The affine map that a table of images is. `at(k)` is the flat node that flat node `k` goes
    /// to; the map is read from the images of node 0 and of the three unit nodes and then checked
    /// against EVERY entry of the table, so a table that is not exactly `n' = M n + s` is refused.
    pub fn from_table(grid: [usize; 3], at: impl Fn(usize) -> Result<usize>) -> Result<Self> {
        let nodes = product(&grid)?;
        let [_, n1, n2] = grid;
        let node = |flat: usize| -> Result<[i64; 3]> {
            let flat = at(flat)?;
            if flat >= nodes {
                return Err(invalid("a symmetry index is outside the grid"));
            }
            Ok([flat / (n1 * n2), flat / n2 % n1, flat % n2].map(|v| v as i64))
        };
        let shift = node(0)?;
        let strides = [n1 * n2, n2, 1];
        let mut matrix = [[0i64; 3]; 3];
        for j in 0..3 {
            if grid[j] > 1 {
                let moved = node(strides[j])?;
                for i in 0..3 {
                    matrix[i][j] = moved[i] - shift[i];
                }
            }
        }
        let map = Self::new(grid, matrix, shift)?;
        let mut failure = None;
        map.for_each(|k, image| {
            if failure.is_none() {
                match at(k) {
                    Ok(value) if value == image => {}
                    Ok(_) => {
                        failure = Some(invalid(
                            "a symmetry permutation is not an affine map of the grid nodes \
                             (n' = M n + s)",
                        ))
                    }
                    Err(error) => failure = Some(error),
                }
            }
        });
        match failure {
            Some(error) => Err(error),
            None => Ok(map),
        }
    }
}

/// The group average of a scalar field: `out[k] = (1/n) sum_o field[image_o(k)]`, the sum over the
/// operations in the order of `maps`, node by node (the symmetrization of every density and
/// potential the SCF carries). `field` and `out` hold one value per node of `grid`.
pub fn average<R: GridReal>(grid: [usize; 3], maps: &[NodeMap], field: &[R], out: &mut [R]) {
    let count = R::constant(maps.len() as f64);
    walk(grid, maps, |k, images| {
        out[k] = images.iter().map(|&p| field[p]).sum::<R>() / count;
    });
}

/// The group average of a field of `D` components (`field` and `out` hold `D` blocks of one value
/// per node of `grid`, component after component): `out(k) = (1/|G|) sum_o matrices[o]
/// field(image_o(k))`, the sum in the order of `maps`. `matrices[o]` is what turns the components
/// at the image node back into the frame of `k`: the transpose of the rotation for a polar vector
/// (a current), of `det R` times the rotation (and the sign of time reversal) for an axial one (a
/// magnetization), and for the tensor of an axial and a polar index (a spin current, `D = 9`) the
/// product of the two, `det R (R^T kron R^T)`.
pub fn average_blocks<R: GridReal, const D: usize>(
    grid: [usize; 3],
    maps: &[NodeMap],
    matrices: &[nalgebra::SMatrix<R, D, D>],
    field: &[R],
    out: &mut [R],
) {
    assert_eq!(maps.len(), matrices.len(), "one matrix per node map");
    assert_eq!(field.len() % D, 0, "whole blocks of the grid");
    let n = field.len() / D;
    let inv_n = R::ONE / R::constant(maps.len() as f64);
    walk(grid, maps, |k, images| {
        let mut sum = nalgebra::SVector::<R, D>::zeros();
        for (&p, matrix) in images.iter().zip(matrices) {
            sum += matrix * nalgebra::SVector::<R, D>::from_fn(|c, _| field[c * n + p]);
        }
        for c in 0..D {
            out[c * n + k] = sum[c] * inv_n;
        }
    });
}

/// Calls `f(k, images)` for every flat node `k`, in order, with `images[o]` the flat node that
/// `maps[o]` sends it to: the loop of a symmetrization (a sum over the operations, node by node, in
/// the order of `maps`). The images advance along each grid row as in [`NodeMap::for_each`]. Every
/// map must act on `grid`.
pub fn walk(grid: [usize; 3], maps: &[NodeMap], mut f: impl FnMut(usize, &[usize])) {
    assert!(
        maps.iter().all(|m| m.grid == grid),
        "every node map must act on the grid being walked"
    );
    if maps.is_empty() {
        return;
    }
    let [n0, n1, n2] = grid;
    let size = grid.map(|v| v as i64);
    let mut at = vec![[0i64; 3]; maps.len()];
    let mut images = vec![0usize; maps.len()];
    let mut k = 0;
    for a in 0..n0 as i64 {
        for b in 0..n1 as i64 {
            for (state, map) in at.iter_mut().zip(maps) {
                *state = std::array::from_fn(|i| {
                    (map.matrix[i][0] * a + map.matrix[i][1] * b + map.shift[i]).rem_euclid(size[i])
                });
            }
            for _ in 0..n2 {
                for (image, state) in images.iter_mut().zip(&at) {
                    *image = ((state[0] * size[1] + state[1]) * size[2] + state[2]) as usize;
                }
                f(k, &images);
                k += 1;
                for (state, map) in at.iter_mut().zip(maps) {
                    for i in 0..3 {
                        state[i] += map.matrix[i][2];
                        if state[i] >= size[i] {
                            state[i] -= size[i];
                        }
                    }
                }
            }
        }
    }
}
