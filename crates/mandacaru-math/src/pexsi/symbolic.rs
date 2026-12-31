//! Fill-reducing ordering (recursive inertial/BFS nested dissection + minimum-degree leaf
//! ordering), elimination tree (`etree`), symbolic Cholesky/LDL^T structure of `L`, and
//! supernode amalgamation for PEXSI.
//!
//! Computed **once** per geometry from the symmetric union sparsity graph `S(H + S)` and reused
//! across all SCF iterations and all complex poles.

use crate::sparse::Csc;
use crate::{invalid, Result};
use std::collections::VecDeque;

/// Symbolic factorization of a symmetric sparse matrix `A` after permutation `perm`:
/// `A_perm = P A P^T` where `A_perm[new_i, new_j] = A[perm[new_i], perm[new_j]]`.
#[derive(Clone, Debug)]
pub struct SymbolicFactor {
    pub n: usize,
    /// `perm[new] = old`: permutation mapping permuted index to original orbital index.
    pub perm: Vec<usize>,
    /// `inv_perm[old] = new`: inverse permutation.
    pub inv_perm: Vec<usize>,
    /// Elimination tree parent of each permuted column (`usize::MAX` for a root).
    pub parent: Vec<usize>,
    /// Lower-triangular CSC column pointers of `L` (strictly lower entries `row > col` only;
    /// the diagonal `D` is stored separately for `LDL^T`).
    pub l_col_ptr: Vec<usize>,
    /// Sorted strictly-lower row indices of `L` (`row > col` in permuted order).
    pub l_row_idx: Vec<usize>,
    /// Supernode starting columns (`sup_ptr.len() == n_supernodes + 1`, `sup_ptr[last] == n`).
    pub sup_ptr: Vec<usize>,
    /// Supernode index owning each permuted column.
    pub col_to_sup: Vec<usize>,
}

impl SymbolicFactor {
    /// Number of strictly-lower nonzeros in `L` (excluding diagonal).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.l_row_idx.len()
    }

    /// Number of amalgamated supernodes.
    #[inline]
    pub fn n_supernodes(&self) -> usize {
        self.sup_ptr.len().saturating_sub(1)
    }

    /// Builds the symbolic `LDL^T` structure from the symmetric sparsity pattern `pattern`,
    /// optionally using 3D coordinates `coords` (one per orbital, or empty for graph-only BFS
    /// nested dissection) to guide inertial bisection.
    pub fn analyze(pattern: &Csc<f64>, coords: Option<&[[f64; 3]]>) -> Result<Self> {
        let n = pattern.nrows;
        if n != pattern.ncols {
            return Err(invalid("symbolic analysis requires a square matrix"));
        }
        if let Some(c) = coords {
            if c.len() != n {
                return Err(invalid("symbolic analysis coordinate count mismatch"));
            }
        }
        // Build symmetric off-diagonal adjacency list on original vertices `0..n`.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for c in 0..n {
            for idx in pattern.col_ptr[c]..pattern.col_ptr[c + 1] {
                let r = pattern.row_idx[idx];
                if r != c {
                    adj[c].push(r);
                    adj[r].push(c);
                }
            }
        }
        for list in &mut adj {
            list.sort_unstable();
            list.dedup();
        }

        // Compute fill-reducing ordering `perm` (`perm[new] = old`).
        let perm = nested_dissection_order(&adj, coords);
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        // Build permuted upper-triangular adjacency (`u_rows[j]` = `{i < j : (i, j) in A_perm}`).
        let mut u_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for new_c in 0..n {
            let old_c = perm[new_c];
            for &old_r in &adj[old_c] {
                let new_r = inv_perm[old_r];
                if new_r < new_c {
                    u_rows[new_c].push(new_r);
                }
            }
            u_rows[new_c].sort_unstable();
        }

        // Elimination tree via Liu's path-compression algorithm (O(nnz * alpha(n))).
        let mut parent = vec![usize::MAX; n];
        let mut ancestor = vec![usize::MAX; n];
        for k in 0..n {
            for &i in &u_rows[k] {
                let mut cur = i;
                while cur != usize::MAX && cur < k {
                    let next = ancestor[cur];
                    ancestor[cur] = k;
                    if next == usize::MAX {
                        parent[cur] = k;
                    }
                    cur = next;
                }
            }
        }

        // Compute exact nonzero pattern of each row of L via elimination-tree reach (`ereach`),
        // then transpose into strictly-lower CSC columns of L.
        let mut l_cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut mark = vec![usize::MAX; n];
        let mut stack = Vec::new();
        for k in 0..n {
            mark[k] = k;
            stack.clear();
            for &i in &u_rows[k] {
                let mut cur = i;
                while cur != usize::MAX && mark[cur] != k {
                    mark[cur] = k;
                    stack.push(cur);
                    cur = parent[cur];
                }
            }
            for &col in &stack {
                // Entry (k, col) with k > col lies in column `col` of L.
                l_cols[col].push(k);
            }
        }

        let mut l_col_ptr = Vec::with_capacity(n + 1);
        let mut l_row_idx = Vec::new();
        l_col_ptr.push(0);
        for col in &mut l_cols {
            col.sort_unstable();
            l_row_idx.extend_from_slice(col);
            l_col_ptr.push(l_row_idx.len());
        }

        // Fundamental supernode detection: consecutive columns `j` and `j + 1` belong to the same
        // supernode when `parent[j] == j + 1` and `L[:, j + 1]` has the exact remaining pattern
        // of `L[:, j]` (i.e. `rows(j) == {j + 1} U rows(j + 1)`).
        let mut sup_ptr = Vec::new();
        let mut col_to_sup = vec![0usize; n];
        if n > 0 {
            sup_ptr.push(0);
            let mut cur_sup = 0usize;
            for j in 0..n {
                col_to_sup[j] = cur_sup;
                let merge_next = if j + 1 < n && parent[j] == j + 1 {
                    let r_j = &l_row_idx[l_col_ptr[j]..l_col_ptr[j + 1]];
                    let r_next = &l_row_idx[l_col_ptr[j + 1]..l_col_ptr[j + 1 + 1]];
                    r_j.len() == r_next.len() + 1
                        && r_j.first() == Some(&(j + 1))
                        && &r_j[1..] == r_next
                } else {
                    false
                };
                if !merge_next {
                    sup_ptr.push(j + 1);
                    cur_sup += 1;
                }
            }
        }

        Ok(Self {
            n,
            perm,
            inv_perm,
            parent,
            l_col_ptr,
            l_row_idx,
            sup_ptr,
            col_to_sup,
        })
    }
}

/// Recursive nested dissection with minimum-degree ordering on small leaf subgraphs.
fn nested_dissection_order(adj: &[Vec<usize>], coords: Option<&[[f64; 3]]>) -> Vec<usize> {
    let n = adj.len();
    if n == 0 {
        return Vec::new();
    }
    let nodes: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n);
    nd_recurse(adj, coords, &nodes, &mut out);
    out
}

/// Leaf threshold below which greedy Minimum Degree is used directly.
const ND_LEAF: usize = 48;

fn nd_recurse(
    adj: &[Vec<usize>],
    coords: Option<&[[f64; 3]]>,
    nodes: &[usize],
    out: &mut Vec<usize>,
) {
    if nodes.len() <= ND_LEAF {
        minimum_degree_subset(adj, nodes, out);
        return;
    }
    // Split `nodes` into `(part_a, part_b, separator)` using inertial bisection (when 3D
    // coordinates have non-degenerate spread) or graph BFS level-set bisection otherwise.
    let (part_a, part_b, sep) = bisect_graph(adj, coords, nodes);
    if part_a.is_empty() || part_b.is_empty() {
        minimum_degree_subset(adj, nodes, out);
        return;
    }
    nd_recurse(adj, coords, &part_a, out);
    nd_recurse(adj, coords, &part_b, out);
    // Separator is ordered last so `part_a` and `part_b` decouple cleanly in the elimination tree.
    minimum_degree_subset(adj, &sep, out);
}

fn bisect_graph(
    adj: &[Vec<usize>],
    coords: Option<&[[f64; 3]]>,
    nodes: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n_total = adj.len();
    let mut in_sub = vec![false; n_total];
    for &u in nodes {
        in_sub[u] = true;
    }
    let mut side = vec![0u8; n_total]; // 1 = A, 2 = B

    // Choose split via largest-variance coordinate axis if coordinates are available and spread.
    let mut used_geom = false;
    if let Some(c) = coords {
        let mut mins = [f64::INFINITY; 3];
        let mut maxs = [f64::NEG_INFINITY; 3];
        for &u in nodes {
            for k in 0..3 {
                mins[k] = mins[k].min(c[u][k]);
                maxs[k] = maxs[k].max(c[u][k]);
            }
        }
        let spans = [maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2]];
        let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
            0
        } else if spans[1] >= spans[2] {
            1
        } else {
            2
        };
        if spans[axis] > 1e-6 {
            let mut sorted: Vec<usize> = nodes.to_vec();
            sorted.sort_by(|&u, &v| c[u][axis].total_cmp(&c[v][axis]).then_with(|| u.cmp(&v)));
            let mid = sorted.len() / 2;
            for &u in &sorted[..mid] {
                side[u] = 1;
            }
            for &u in &sorted[mid..] {
                side[u] = 2;
            }
            used_geom = true;
        }
    }

    if !used_geom {
        // Pseudo-peripheral BFS bisection on the induced subgraph.
        let start = pseudo_peripheral(adj, &in_sub, nodes);
        let mut visited = vec![false; n_total];
        let mut order = Vec::with_capacity(nodes.len());
        let mut q = VecDeque::new();
        q.push_back(start);
        visited[start] = true;
        while let Some(u) = q.pop_front() {
            order.push(u);
            for &v in &adj[u] {
                if in_sub[v] && !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        for &u in nodes {
            if !visited[u] {
                order.push(u);
            }
        }
        let mid = order.len() / 2;
        for &u in &order[..mid] {
            side[u] = 1;
        }
        for &u in &order[mid..] {
            side[u] = 2;
        }
    }

    // Vertex separator: vertices on side A that have a neighbor on side B (smaller of the two
    // one-sided boundary covers).
    let mut sep_a = Vec::new();
    let mut sep_b = Vec::new();
    for &u in nodes {
        if side[u] == 1 && adj[u].iter().any(|&v| in_sub[v] && side[v] == 2) {
            sep_a.push(u);
        } else if side[u] == 2 && adj[u].iter().any(|&v| in_sub[v] && side[v] == 1) {
            sep_b.push(u);
        }
    }
    let sep = if sep_a.len() <= sep_b.len() {
        sep_a
    } else {
        sep_b
    };
    let mut is_sep = vec![false; n_total];
    for &u in &sep {
        is_sep[u] = true;
    }
    let mut part_a = Vec::new();
    let mut part_b = Vec::new();
    for &u in nodes {
        if is_sep[u] {
            continue;
        }
        if side[u] == 1 {
            part_a.push(u);
        } else {
            part_b.push(u);
        }
    }
    (part_a, part_b, sep)
}

fn pseudo_peripheral(adj: &[Vec<usize>], in_sub: &[bool], nodes: &[usize]) -> usize {
    let mut cur = nodes[0];
    let n_total = adj.len();
    for _ in 0..3 {
        let mut dist = vec![usize::MAX; n_total];
        let mut q = VecDeque::new();
        dist[cur] = 0;
        q.push_back(cur);
        let mut farthest = cur;
        let mut max_d = 0;
        while let Some(u) = q.pop_front() {
            if dist[u] > max_d {
                max_d = dist[u];
                farthest = u;
            }
            for &v in &adj[u] {
                if in_sub[v] && dist[v] == usize::MAX {
                    dist[v] = dist[u] + 1;
                    q.push_back(v);
                }
            }
        }
        if farthest == cur {
            break;
        }
        cur = farthest;
    }
    cur
}

/// Greedy Minimum Degree ordering on a small vertex subset `nodes`.
fn minimum_degree_subset(adj: &[Vec<usize>], nodes: &[usize], out: &mut Vec<usize>) {
    let m = nodes.len();
    if m <= 1 {
        out.extend_from_slice(nodes);
        return;
    }
    let mut local_id = vec![usize::MAX; adj.len()];
    for (i, &u) in nodes.iter().enumerate() {
        local_id[u] = i;
    }
    let mut local_adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (i, &u) in nodes.iter().enumerate() {
        for &v in &adj[u] {
            let j = local_id[v];
            if j != usize::MAX && j != i {
                local_adj[i].push(j);
            }
        }
        local_adj[i].sort_unstable();
        local_adj[i].dedup();
    }
    let mut eliminated = vec![false; m];
    for _ in 0..m {
        // Pick active vertex with minimum current degree (tie-break deterministically by index).
        let mut best = usize::MAX;
        let mut best_deg = usize::MAX;
        for i in 0..m {
            if !eliminated[i] && local_adj[i].len() < best_deg {
                best_deg = local_adj[i].len();
                best = i;
            }
        }
        eliminated[best] = true;
        out.push(nodes[best]);
        let nbrs = std::mem::take(&mut local_adj[best]);
        // Form clique among uneliminated neighbors of `best`.
        for (a_idx, &u) in nbrs.iter().enumerate() {
            if eliminated[u] {
                continue;
            }
            local_adj[u].retain(|&x| x != best && !eliminated[x]);
            for &v in &nbrs[a_idx + 1..] {
                if !eliminated[v] {
                    if let Err(pos) = local_adj[u].binary_search(&v) {
                        local_adj[u].insert(pos, v);
                    }
                    if let Err(pos) = local_adj[v].binary_search(&u) {
                        local_adj[v].insert(pos, u);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_dissection_produces_valid_permutation_and_low_fill_on_2d_grid() {
        // 12x12 5-point 2D Laplacian (144 nodes).
        let side = 12usize;
        let n = side * side;
        let mut triplets = Vec::new();
        let mut coords = Vec::with_capacity(n);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                coords.push([x as f64, y as f64, 0.0]);
                triplets.push((u, u, 4.0));
                if x + 1 < side {
                    let v = u + 1;
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
                if y + 1 < side {
                    let v = u + side;
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
            }
        }
        let mat = Csc::from_triplets(n, n, triplets).unwrap();
        let sym = SymbolicFactor::analyze(&mat, Some(&coords)).unwrap();
        let mut seen = vec![false; n];
        for &p in &sym.perm {
            assert!(!seen[p]);
            seen[p] = true;
        }
        // Natural lexicographic ordering has nnz(L) ~ n * side = 1728; ND should beat it clearly!
        assert!(
            sym.nnz_l() < 1400,
            "ND fill too large on 12x12 grid: nnz_l = {}",
            sym.nnz_l()
        );
    }
}
