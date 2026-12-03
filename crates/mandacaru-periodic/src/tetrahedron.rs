//! The linear tetrahedron method for the density of states on a uniform k mesh.
//!
//! Each parallelepiped of the Gamma-centered `n1 x n2 x n3` mesh is split into six tetrahedra
//! that share its shortest main diagonal in Cartesian reciprocal space (Bloechl, Jepsen and
//! Andersen, 1994). Inside a tetrahedron every band is the linear interpolation of its four
//! corner energies, and the density of states of a linear band is closed-form: piecewise
//! quadratic in `E` with kinks at the corner energies (Lehmann and Taut, 1972). No broadening
//! enters: the method converges as the mesh refines, with an error of second order in the
//! mesh step for a smooth band.
//!
//! A projected density of states interpolates each band's projection linearly as well; its
//! value at `E` is the tetrahedron's density times the projection averaged over the cross-section
//! of the tetrahedron at energy `E` (a triangle or a quadrilateral). The average of a linear
//! function over a planar polygon is its value at the polygon's centroid, and the ratio of
//! two coplanar areas survives the affine map onto a reference tetrahedron, so the average is
//! computed there. Projections that sum to one per band give a projected density that sums to
//! the total exactly.
//!
//! Units are those of the energies. Values are states per energy per cell per band channel; the
//! caller multiplies by the spin degeneracy.
use super::invalid;
use mandacaru_math::{finite, product, Result};
use nalgebra::{Matrix3, Vector3};

/// Total DOS, integrated DOS, and optional projected DOS on the energy axis.
pub type SpinSummedDos = (Vec<f64>, Vec<f64>, Option<Vec<f64>>);

/// A Gamma-centered k mesh split into tetrahedra.
#[derive(Clone, Debug)]
pub struct TetrahedronMesh {
    pub shape: [usize; 3],
    /// Mesh indices (first axis slowest) of the corners of every tetrahedron.
    pub tetrahedra: Vec<[usize; 4]>,
}

impl TetrahedronMesh {
    /// [`TetrahedronMesh::new`] from the cell's lattice vectors as rows (row-major): the
    /// reciprocal vectors without `2 pi` are the columns of their inverse.
    pub fn from_cell_rows(shape: [usize; 3], rows: &[f64; 9]) -> Result<Self> {
        let lattice = Matrix3::from_row_slice(rows)
            .try_inverse()
            .ok_or_else(|| invalid("the cell is singular"))?;
        Self::new(shape, &lattice)
    }
    /// `reciprocal`: the reciprocal lattice vectors as columns (any common scale).
    pub fn new(shape: [usize; 3], reciprocal: &Matrix3<f64>) -> Result<Self> {
        if shape.contains(&0) {
            return Err(invalid("every mesh size must be positive"));
        }
        finite(reciprocal.as_slice(), "reciprocal lattice")?;
        if reciprocal.determinant().abs() <= 1e-14 {
            return Err(invalid("the reciprocal lattice is singular"));
        }
        let cells = product(&shape)?;
        let step = reciprocal
            * Matrix3::from_diagonal(&Vector3::new(
                1. / shape[0] as f64,
                1. / shape[1] as f64,
                1. / shape[2] as f64,
            ));
        // The four main diagonals of a subcell, by their starting corner.
        let starts = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
        let length = |s: &[i64; 3]| {
            let d = Vector3::new(
                (1 - 2 * s[0]) as f64,
                (1 - 2 * s[1]) as f64,
                (1 - 2 * s[2]) as f64,
            );
            (step * d).norm()
        };
        let start = *starts
            .iter()
            .min_by(|a, b| length(a).total_cmp(&length(b)))
            .unwrap_or(&starts[0]);
        let direction = start.map(|s| 1 - 2 * s);
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let index = |c: [i64; 3]| -> usize {
            let w: [usize; 3] = std::array::from_fn(|a| c[a].rem_euclid(shape[a] as i64) as usize);
            (w[0] * shape[1] + w[1]) * shape[2] + w[2]
        };
        let mut tetrahedra = Vec::with_capacity(cells * 6);
        for i in 0..shape[0] as i64 {
            for j in 0..shape[1] as i64 {
                for k in 0..shape[2] as i64 {
                    let origin = [i + start[0], j + start[1], k + start[2]];
                    for order in &permutations {
                        let mut corner = origin;
                        let mut tetrahedron = [index(corner); 4];
                        for (slot, &axis) in order.iter().enumerate() {
                            corner[axis] += direction[axis];
                            tetrahedron[slot + 1] = index(corner);
                        }
                        tetrahedra.push(tetrahedron);
                    }
                }
            }
        }
        Ok(Self { shape, tetrahedra })
    }
    pub fn points(&self) -> usize {
        self.shape.iter().product()
    }
    /// The mesh index of every fractional k-point; together they must be the whole mesh,
    /// each point once (any order, any reciprocal-lattice image).
    pub fn indices(&self, kpoints: &[[f64; 3]]) -> Result<Vec<usize>> {
        let n = self.points();
        if kpoints.len() != n {
            return Err(invalid(format!(
                "the tetrahedron method needs the full {}x{}x{} Gamma-centered mesh: got {} k-points for {} mesh points",
                self.shape[0], self.shape[1], self.shape[2], kpoints.len(), n
            )));
        }
        let mut seen = vec![false; n];
        let mut out = Vec::with_capacity(n);
        for k in kpoints {
            finite(k, "k-point")?;
            let mut c = [0usize; 3];
            for a in 0..3 {
                let x = k[a] * self.shape[a] as f64;
                if (x - x.round()).abs() > 1e-6 {
                    return Err(invalid(
                        "a k-point is not on the Gamma-centered mesh: the tetrahedron method needs a Gamma-centered mesh",
                    ));
                }
                c[a] = (x.round() as i64).rem_euclid(self.shape[a] as i64) as usize;
            }
            let i = (c[0] * self.shape[1] + c[1]) * self.shape[2] + c[2];
            if seen[i] {
                return Err(invalid("a mesh point appears twice"));
            }
            seen[i] = true;
            out.push(i);
        }
        Ok(out)
    }
    /// Density of states and integrated density (states per cell, per channel) on `axis`.
    /// `eigenvalues` is `(points, bands)` in mesh order.
    pub fn dos(
        &self,
        eigenvalues: &[f64],
        bands: usize,
        axis: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check(eigenvalues, bands, axis)?;
        let weight = 1. / self.tetrahedra.len() as f64;
        let mut density = vec![0.; axis.len()];
        let mut integrated = vec![0.; axis.len()];
        for tetrahedron in &self.tetrahedra {
            for band in 0..bands {
                let mut e = tetrahedron.map(|i| eigenvalues[i * bands + band]);
                e.sort_by(f64::total_cmp);
                for (x, (d, n)) in axis
                    .iter()
                    .zip(density.iter_mut().zip(integrated.iter_mut()))
                {
                    *d += weight * corner_density(&e, *x);
                    *n += weight * corner_count(&e, *x);
                }
            }
        }
        Ok((density, integrated))
    }
    /// Projected density of states on `axis`, `(axis, channels)`; `projections` is
    /// `(points, bands, channels)` in mesh order.
    pub fn projected_dos(
        &self,
        eigenvalues: &[f64],
        bands: usize,
        projections: &[f64],
        channels: usize,
        axis: &[f64],
    ) -> Result<Vec<f64>> {
        self.check(eigenvalues, bands, axis)?;
        if projections.len() != product(&[self.points(), bands, channels])? {
            return Err(invalid("projections must be (points, bands, channels)"));
        }
        finite(projections, "projections")?;
        let weight = 1. / self.tetrahedra.len() as f64;
        let mut out = vec![0.; product(&[axis.len(), channels])?];
        let mut values = vec![[0.; 4]; channels];
        for tetrahedron in &self.tetrahedra {
            for band in 0..bands {
                let mut order = [0usize, 1, 2, 3];
                let raw = tetrahedron.map(|i| eigenvalues[i * bands + band]);
                order.sort_by(|&a, &b| raw[a].total_cmp(&raw[b]));
                let e = order.map(|c| raw[c]);
                for (c, value) in values.iter_mut().enumerate() {
                    *value = order.map(|corner| {
                        projections[(tetrahedron[corner] * bands + band) * channels + c]
                    });
                }
                for (x_index, &x) in axis.iter().enumerate() {
                    let d = corner_density(&e, x);
                    if d == 0. {
                        continue;
                    }
                    let barycenter = section_barycenter(&e, x);
                    for (c, value) in values.iter().enumerate() {
                        let average: f64 = (0..4).map(|v| barycenter[v] * value[v]).sum();
                        out[x_index * channels + c] += weight * d * average;
                    }
                }
            }
        }
        Ok(out)
    }
    /// The density of states summed over spin channels, each channel times `degeneracy` (2 for
    /// an unpolarized calculation). `eigenvalues` is `(spins, kpoints, bands)` at `kpoints` in any
    /// order (they must be the whole mesh); `projections`, with its channel count, is
    /// `(spins, kpoints, bands, channels)`. Returns the density, the integrated density and, with
    /// projections, the projected density `(axis, channels)`.
    pub fn spin_summed(
        &self,
        kpoints: &[[f64; 3]],
        eigenvalues: &[f64],
        spins: usize,
        bands: usize,
        projections: Option<(&[f64], usize)>,
        degeneracy: f64,
        axis: &[f64],
    ) -> Result<SpinSummedDos> {
        if !degeneracy.is_finite() || degeneracy <= 0. {
            return Err(invalid("degeneracy must be positive and finite"));
        }
        let order = self.indices(kpoints)?;
        let nk = order.len();
        if spins == 0 || eigenvalues.len() != product(&[spins, nk, bands])? {
            return Err(invalid("eigenvalues must be (spins, kpoints, bands)"));
        }
        if let Some((weights, channels)) = projections {
            if weights.len() != product(&[spins, nk, bands, channels])? {
                return Err(invalid(
                    "projections must be (spins, kpoints, bands, channels)",
                ));
            }
        }
        let mut dos = vec![0.; axis.len()];
        let mut integrated = vec![0.; axis.len()];
        let mut projected: Option<Vec<f64>> = None;
        for s in 0..spins {
            let mut sorted = vec![0.; nk * bands];
            for (k, &target) in order.iter().enumerate() {
                sorted[target * bands..(target + 1) * bands]
                    .copy_from_slice(&eigenvalues[(s * nk + k) * bands..(s * nk + k + 1) * bands]);
            }
            let (d, n) = self.dos(&sorted, bands, axis)?;
            for i in 0..axis.len() {
                dos[i] += degeneracy * d[i];
                integrated[i] += degeneracy * n[i];
            }
            if let Some((weights, channels)) = projections {
                let span = bands * channels;
                let mut sorted_weights = vec![0.; nk * span];
                for (k, &target) in order.iter().enumerate() {
                    sorted_weights[target * span..(target + 1) * span]
                        .copy_from_slice(&weights[(s * nk + k) * span..(s * nk + k + 1) * span]);
                }
                let p = self.projected_dos(&sorted, bands, &sorted_weights, channels, axis)?;
                let total = projected.get_or_insert_with(|| vec![0.; p.len()]);
                for (t, v) in total.iter_mut().zip(&p) {
                    *t += degeneracy * v;
                }
            }
        }
        Ok((dos, integrated, projected))
    }
    fn check(&self, eigenvalues: &[f64], bands: usize, axis: &[f64]) -> Result<()> {
        if bands == 0 || eigenvalues.len() != product(&[self.points(), bands])? {
            return Err(invalid(
                "eigenvalues must be (points, bands) on the whole mesh",
            ));
        }
        finite(eigenvalues, "eigenvalues")?;
        finite(axis, "energy axis")
    }

    /// Integrated states per cell per spin channel at `energy` for `(points, bands)` in mesh order.
    pub fn integrated_states(&self, eigenvalues: &[f64], bands: usize, energy: f64) -> Result<f64> {
        self.check(eigenvalues, bands, &[energy])?;
        let weight = 1. / self.tetrahedra.len() as f64;
        let mut total = 0.;
        for tetrahedron in &self.tetrahedra {
            for band in 0..bands {
                let mut e = tetrahedron.map(|i| eigenvalues[i * bands + band]);
                e.sort_by(f64::total_cmp);
                total += weight * corner_count(&e, energy);
            }
        }
        Ok(total)
    }

    /// Occupation weights on the full mesh (`(points, bands)`, each in `[0, 1]` before Bloechl
    /// curvature correction, normalized so `sum_k,b w[k, b] = points * integrated_states(fermi)`).
    /// Multiplying by `degeneracy` gives the per-state occupation at each full-mesh k-point.
    pub fn occupation_weights(
        &self,
        eigenvalues: &[f64],
        bands: usize,
        fermi: f64,
        blochl: bool,
    ) -> Result<Vec<f64>> {
        self.check(eigenvalues, bands, &[fermi])?;
        let n_pts = self.points();
        // Each point belongs to 24 tetrahedron corners (4 corners * 6 tetrahedra per cell).
        // `corner_weights_*` sums to `corner_count` in [0, 1] per tetrahedron, so dividing by 6
        // makes the sum over all `(point, band)` equal `n_pts * integrated_states(fermi)`.
        let inv_six = 1.0 / 6.0;
        let mut weights = vec![0.; n_pts * bands];
        for tetrahedron in &self.tetrahedra {
            for band in 0..bands {
                let mut order = [0usize, 1, 2, 3];
                let raw = tetrahedron.map(|i| eigenvalues[i * bands + band]);
                order.sort_by(|&a, &b| raw[a].total_cmp(&raw[b]));
                let e = order.map(|c| raw[c]);
                let w = if blochl {
                    corner_weights_blochl(&e, fermi)
                } else {
                    corner_weights_linear(&e, fermi)
                };
                for (slot, &corner) in order.iter().enumerate() {
                    weights[tetrahedron[corner] * bands + band] += inv_six * w[slot];
                }
            }
        }
        Ok(weights)
    }

    /// Solve for the Fermi level `mu` where the tetrahedron-integrated electron count equals
    /// `electrons` across `spins` channels (`eigenvalues` is `(spins, points, bands)` in mesh order).
    pub fn fermi_level(
        &self,
        eigenvalues: &[f64],
        spins: usize,
        bands: usize,
        electrons: f64,
        degeneracy: f64,
    ) -> Result<f64> {
        let n_pts = self.points();
        if spins == 0 || eigenvalues.len() != product(&[spins, n_pts, bands])? {
            return Err(invalid("eigenvalues must be (spins, points, bands)"));
        }
        if !electrons.is_finite() || electrons < 0. || !degeneracy.is_finite() || degeneracy <= 0. {
            return Err(invalid("invalid electron count or spin degeneracy"));
        }
        let capacity = (spins * bands) as f64 * degeneracy;
        if electrons > capacity + 1e-10 {
            return Err(invalid("electron count exceeds band capacity"));
        }
        let mut lo = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min) - 1.0;
        let mut hi = eigenvalues
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            + 1.0;
        let count_at = |e: f64| -> Result<f64> {
            let mut sum = 0.0;
            for s in 0..spins {
                let slice = &eigenvalues[s * n_pts * bands..(s + 1) * n_pts * bands];
                sum += degeneracy * self.integrated_states(slice, bands, e)?;
            }
            Ok(sum)
        };
        while count_at(lo)? > electrons {
            lo -= 1.0;
        }
        while count_at(hi)? < electrons {
            hi += 1.0;
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if count_at(mid)? < electrons {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }
}

/// Linear tetrahedron corner occupation weights for sorted corner energies `e1 <= e2 <= e3 <= e4`
/// (Bloechl, Jepsen and Andersen 1994, Eq. A2). Sums to `corner_count(e, ef)`.
pub fn corner_weights_linear(e: &[f64; 4], ef: f64) -> [f64; 4] {
    let [e1, e2, e3, e4] = *e;
    if ef <= e1 {
        return [0.; 4];
    }
    if ef >= e4 {
        return [0.25; 4];
    }
    if ef < e2 {
        let c = (ef - e1).powi(3) / ((e2 - e1) * (e3 - e1) * (e4 - e1));
        let d12 = (ef - e1) / (e2 - e1);
        let d13 = (ef - e1) / (e3 - e1);
        let d14 = (ef - e1) / (e4 - e1);
        return [
            0.25 * c * (4. - d12 - d13 - d14),
            0.25 * c * d12,
            0.25 * c * d13,
            0.25 * c * d14,
        ];
    }
    if ef < e3 {
        let c1 = 0.25 * (ef - e1).powi(2) / ((e4 - e1) * (e3 - e1));
        let c2 = 0.25 * (ef - e1) * (ef - e2) * (e3 - ef) / ((e4 - e1) * (e3 - e2) * (e3 - e1));
        let c3 = 0.25 * (ef - e2).powi(2) * (e4 - ef) / ((e4 - e2) * (e3 - e2) * (e4 - e1));
        let t31 = (e3 - ef) / (e3 - e1);
        let t41 = (e4 - ef) / (e4 - e1);
        let t32 = (e3 - ef) / (e3 - e2);
        let t42 = (e4 - ef) / (e4 - e2);
        let w1 = c1 + (c1 + c2) * t31 + (c1 + c2 + c3) * t41;
        let w2 = c1 + c2 + c3 + (c2 + c3) * t32 + c3 * t42;
        let w3 = (c1 + c2) * (1. - t31) + (c2 + c3) * (1. - t32);
        let w4 = (c1 + c2 + c3) * (1. - t41) + c3 * (1. - t42);
        return [w1, w2, w3, w4];
    }
    let c = (e4 - ef).powi(3) / ((e4 - e1) * (e4 - e2) * (e4 - e3));
    let d14 = (e4 - ef) / (e4 - e1);
    let d24 = (e4 - ef) / (e4 - e2);
    let d34 = (e4 - ef) / (e4 - e3);
    [
        0.25 - 0.25 * c * d14,
        0.25 - 0.25 * c * d24,
        0.25 - 0.25 * c * d34,
        0.25 - 0.25 * c * (4. - d14 - d24 - d34),
    ]
}

/// Bloechl-corrected tetrahedron corner occupation weights (Bloechl, Jepsen and Andersen 1994,
/// Eq. 12): adds `(1/40) D_tet(ef) sum_j (e_j - e_i)` to the linear corner weights, preserving
/// `sum_i w_i = corner_count(e, ef)` while canceling the second-order band-energy error.
pub fn corner_weights_blochl(e: &[f64; 4], ef: f64) -> [f64; 4] {
    let mut w = corner_weights_linear(e, ef);
    let d = corner_density(e, ef);
    if d != 0. {
        let sum_e: f64 = e.iter().sum();
        for i in 0..4 {
            w[i] += 0.025 * d * (sum_e - 4. * e[i]);
        }
    }
    w
}

/// Density of one linear band in a tetrahedron of unit volume fraction, sorted corners `e`.
fn corner_density(e: &[f64; 4], x: f64) -> f64 {
    let [e1, e2, e3, e4] = *e;
    if x <= e1 || x >= e4 {
        0.
    } else if x < e2 {
        3. * (x - e1).powi(2) / ((e2 - e1) * (e3 - e1) * (e4 - e1))
    } else if x < e3 {
        (3. * (e2 - e1) + 6. * (x - e2)
            - 3. * (e3 - e1 + e4 - e2) * (x - e2).powi(2) / ((e3 - e2) * (e4 - e2)))
            / ((e3 - e1) * (e4 - e1))
    } else {
        3. * (e4 - x).powi(2) / ((e4 - e1) * (e4 - e2) * (e4 - e3))
    }
}

/// Fraction of a tetrahedron below `x`.
fn corner_count(e: &[f64; 4], x: f64) -> f64 {
    let [e1, e2, e3, e4] = *e;
    if x <= e1 {
        0.
    } else if x >= e4 {
        1.
    } else if x < e2 {
        (x - e1).powi(3) / ((e2 - e1) * (e3 - e1) * (e4 - e1))
    } else if x < e3 {
        let d = x - e2;
        ((e2 - e1).powi(2) + 3. * (e2 - e1) * d + 3. * d * d
            - (e3 - e1 + e4 - e2) * d.powi(3) / ((e3 - e2) * (e4 - e2)))
            / ((e3 - e1) * (e4 - e1))
    } else {
        1. - (e4 - x).powi(3) / ((e4 - e1) * (e4 - e2) * (e4 - e3))
    }
}

/// Barycentric coordinates (on the sorted corners) of the centroid of the cross-section of the
/// tetrahedron at energy `x`, with `e1 < x < e4`.
fn section_barycenter(e: &[f64; 4], x: f64) -> [f64; 4] {
    // A point on edge (a, b) at the crossing, in barycentric coordinates.
    let cut = |a: usize, b: usize| -> [f64; 4] {
        let t = (x - e[a]) / (e[b] - e[a]);
        let mut p = [0.; 4];
        p[a] = 1. - t;
        p[b] += t;
        p
    };
    let centroid = |points: &[[f64; 4]]| -> [f64; 4] {
        let n = points.len() as f64;
        std::array::from_fn(|v| points.iter().map(|p| p[v]).sum::<f64>() / n)
    };
    if x < e[1] {
        centroid(&[cut(0, 1), cut(0, 2), cut(0, 3)])
    } else if x >= e[2] {
        centroid(&[cut(0, 3), cut(1, 3), cut(2, 3)])
    } else {
        // Quadrilateral 02-03-13-12, split along 02-13; areas in the reference tetrahedron.
        let (p, q, r, s) = (cut(0, 2), cut(0, 3), cut(1, 3), cut(1, 2));
        let embed = |b: [f64; 4]| Vector3::new(b[1], b[2], b[3]);
        let area = |a: [f64; 4], b: [f64; 4], c: [f64; 4]| {
            (embed(b) - embed(a)).cross(&(embed(c) - embed(a))).norm()
        };
        let (first, second) = (area(p, q, r), area(p, r, s));
        let total = first + second;
        if total <= 0. {
            return centroid(&[p, q, r, s]);
        }
        let c1 = centroid(&[p, q, r]);
        let c2 = centroid(&[p, r, s]);
        std::array::from_fn(|v| (first * c1[v] + second * c2[v]) / total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn corner_weights_reproduce_integrated_count_and_band_energy_across_all_intervals() {
        let e = [-1.2, -0.3, 0.4, 1.5];
        for ef in [-1.5, -0.8, 0.05, 0.9, 1.8] {
            let w_lin = corner_weights_linear(&e, ef);
            let w_bl = corner_weights_blochl(&e, ef);
            let n_ex = corner_count(&e, ef);
            assert!((w_lin.iter().sum::<f64>() - n_ex).abs() < 1e-14);
            assert!((w_bl.iter().sum::<f64>() - n_ex).abs() < 1e-14);
            // Numerical quadrature of int_{-inf}^{ef} x * corner_density(e, x) dx
            let n_q = 4000;
            let lo = e[0].min(ef);
            let hi = ef.min(e[3]);
            let integral = if hi > lo {
                let dx = (hi - lo) / n_q as f64;
                (0..=n_q)
                    .map(|k| {
                        let x = lo + k as f64 * dx;
                        let wt = if k == 0 || k == n_q { 0.5 } else { 1.0 };
                        wt * x * corner_density(&e, x)
                    })
                    .sum::<f64>()
                    * dx
            } else {
                0.0
            };
            let band_e: f64 = w_lin.iter().zip(&e).map(|(w, v)| w * v).sum();
            assert!(
                (band_e - integral).abs() < 1e-8,
                "ef={ef}: band_e={band_e}, integral={integral}"
            );
        }
    }

    #[test]
    fn blochl_correction_improves_band_energy_over_linear_tetrahedra() {
        let shape = [6, 6, 6];
        let mesh = TetrahedronMesh::new(shape, &(Matrix3::identity() * (2. * PI))).unwrap();
        let n = mesh.points();
        let eps: Vec<f64> = (0..n)
            .map(|idx| {
                let i = idx / (shape[1] * shape[2]);
                let j = (idx / shape[2]) % shape[1];
                let k = idx % shape[2];
                let kx = 2. * PI * i as f64 / shape[0] as f64;
                let ky = 2. * PI * j as f64 / shape[1] as f64;
                let kz = 2. * PI * k as f64 / shape[2] as f64;
                -(kx.cos() + ky.cos() + kz.cos())
            })
            .collect();
        let ef = -0.5;
        let w_lin = mesh.occupation_weights(&eps, 1, ef, false).unwrap();
        let w_bl = mesh.occupation_weights(&eps, 1, ef, true).unwrap();
        let e_lin: f64 = w_lin.iter().zip(&eps).map(|(w, e)| w * e).sum::<f64>() / n as f64;
        let e_bl: f64 = w_bl.iter().zip(&eps).map(|(w, e)| w * e).sum::<f64>() / n as f64;

        // Reference on a dense 24^3 mesh
        let fine = TetrahedronMesh::new([24, 24, 24], &(Matrix3::identity() * (2. * PI))).unwrap();
        let nf = fine.points();
        let eps_f: Vec<f64> = (0..nf)
            .map(|idx| {
                let i = idx / (24 * 24);
                let j = (idx / 24) % 24;
                let k = idx % 24;
                let kx = 2. * PI * i as f64 / 24.0;
                let ky = 2. * PI * j as f64 / 24.0;
                let kz = 2. * PI * k as f64 / 24.0;
                -(kx.cos() + ky.cos() + kz.cos())
            })
            .collect();
        let w_f = fine.occupation_weights(&eps_f, 1, ef, true).unwrap();
        let e_ref: f64 = w_f.iter().zip(&eps_f).map(|(w, e)| w * e).sum::<f64>() / nf as f64;
        assert!(
            (e_bl - e_ref).abs() < (e_lin - e_ref).abs(),
            "Bloechl error {} should be smaller than linear error {}",
            (e_bl - e_ref).abs(),
            (e_lin - e_ref).abs()
        );
    }
}
