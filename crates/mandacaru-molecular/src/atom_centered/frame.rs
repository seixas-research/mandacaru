//! The frame in which the point group of a molecule acts on the integration grid.
//!
//! The angular rules of the grid are invariant under the cubic group in the lab axes, so an
//! operation of a molecule that is not a signed permutation of the axes (a water molecule turned
//! about an arbitrary axis, a threefold axis off the cube diagonal) maps the grid onto another
//! point set and is dropped from the wedge. Turning every angular rule by one rotation `Q` makes
//! the rules invariant under `Q O_h Q^T`: when the operations of the molecule are signed
//! permutations in the frame of `Q`'s columns, the whole group is kept. Only the quadrature
//! points move (the basis, the density and every result stay in the lab axes), and the energy of
//! a molecule in any orientation is that of its aligned orientation.
use nalgebra::{Matrix3, Vector3};

const TOLERANCE: f64 = 1e-6;

/// A unit vector or `None` when `v` is too short.
fn unit(v: Vector3<f64>) -> Option<Vector3<f64>> {
    let n = v.norm();
    (n > 1e-8).then(|| v / n)
}

/// The axis of `s`: the eigenvector of the eigenvalue `+1` of a proper rotation, of `-1` of an
/// improper one (a mirror's normal, a rotoreflection's axis); `None` for the identity and the
/// inversion.
fn axis_of(s: &Matrix3<f64>) -> Option<Vector3<f64>> {
    let proper = s.determinant() > 0.;
    let lambda = if proper { 1. } else { -1. };
    let shifted = s - Matrix3::identity() * lambda;
    if shifted.norm() < 1e-8 {
        return None;
    }
    let svd = shifted.svd(false, true);
    let v_t = svd.v_t?;
    // The singular vector of the smallest singular value (they come in decreasing order).
    let axis: Vector3<f64> = v_t.row(2).transpose().into_owned();
    // A one-dimensional null space only (two small singular values means a degenerate case).
    if svd.singular_values[1] < 1e-8 {
        return None;
    }
    unit(axis)
}

fn parallel(a: &Vector3<f64>, b: &Vector3<f64>) -> bool {
    a.dot(b).abs() > 1. - 1e-8
}

/// The number of operations that are signed permutations of the axes of the frame `q`.
fn score(operations: &[Matrix3<f64>], q: &Matrix3<f64>) -> usize {
    operations
        .iter()
        .filter(|s| {
            let m = q.transpose() * *s * q;
            (0..3).all(|i| {
                let ones = (0..3)
                    .filter(|&j| (m[(i, j)].abs() - 1.).abs() < TOLERANCE)
                    .count();
                let zeros = (0..3).filter(|&j| m[(i, j)].abs() < TOLERANCE).count();
                ones == 1 && zeros == 2
            })
        })
        .count()
}

/// A rotation `Q` (frame axes as columns) in which the most operations of `operations` are
/// signed permutations of the axes, or `None` when the lab axes already do as well. The frame is
/// searched among the right-handed orthonormal triples of the operations' axes, their cross
/// products and the sums and differences of pairs, and the cyclic frames of a threefold axis.
pub fn symmetric_frame(operations: &[Matrix3<f64>]) -> Option<Matrix3<f64>> {
    let mut axes: Vec<Vector3<f64>> = vec![];
    let push = |v: Option<Vector3<f64>>, axes: &mut Vec<Vector3<f64>>| {
        if let Some(v) = v {
            if !axes.iter().any(|a| parallel(a, &v)) {
                axes.push(v);
            }
        }
    };
    for s in operations {
        push(axis_of(s), &mut axes);
    }
    if axes.is_empty() {
        return None;
    }
    let base = axes.clone();
    for (i, a) in base.iter().enumerate() {
        for b in &base[i + 1..] {
            push(unit(a.cross(b)), &mut axes);
            push(unit(a + b), &mut axes);
            push(unit(a - b), &mut axes);
        }
    }
    let identity = Matrix3::<f64>::identity();
    let reference = score(operations, &identity);
    let mut best = (reference, identity);
    let mut consider = |x: Vector3<f64>, y: Vector3<f64>| {
        let z = x.cross(&y);
        let q = Matrix3::from_columns(&[x, y, z]);
        let value = score(operations, &q);
        if value > best.0 {
            best = (value, q);
        }
    };
    for (i, x) in axes.iter().enumerate() {
        for y in &axes[i + 1..] {
            if x.dot(y).abs() < 1e-8 {
                consider(*x, *y);
                consider(*y, *x);
            }
        }
    }
    // The cyclic frames of a threefold rotation `s`: `e1` makes equal angles with the axis and
    // `s` carries `e1 -> e2 -> e3`.
    for s in operations {
        if s.determinant() < 0. || (s.trace() - 0.).abs() > 1e-6 {
            continue;
        }
        let Some(n) = axis_of(s) else { continue };
        let mut perpendicular: Vec<Vector3<f64>> = axes
            .iter()
            .filter(|a| a.dot(&n).abs() < 1e-8)
            .copied()
            .collect();
        for lab in [Vector3::x(), Vector3::y(), Vector3::z()] {
            if let Some(u) = unit(n.cross(&lab)) {
                perpendicular.push(u);
            }
        }
        for u in perpendicular {
            for sign in [1., -1.] {
                let e1 = n / 3f64.sqrt() + u * sign * (2. / 3f64).sqrt();
                let (e2, e3) = (s * e1, s * (s * e1));
                let q = Matrix3::from_columns(&[e1, e2, e3]);
                if (q.transpose() * q - Matrix3::identity()).norm() > 1e-8 {
                    continue;
                }
                let value = score(operations, &q);
                if value > best.0 {
                    best = (value, q);
                }
            }
        }
    }
    if best.0 > reference {
        // A proper frame (right-handed): a left-handed one is the same signed permutations.
        let mut q = best.1;
        if q.determinant() < 0. {
            q.set_column(2, &(-q.column(2)));
        }
        Some(q)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation(axis: Vector3<f64>, angle: f64) -> Matrix3<f64> {
        nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axis), angle)
            .into_inner()
    }

    #[test]
    fn a_turned_c2v_group_is_brought_back_to_the_axes() {
        let turn = rotation(Vector3::new(1., 2., 3.), 0.7);
        let c2z = Matrix3::from_diagonal(&Vector3::new(-1., -1., 1.));
        let mirror_x = Matrix3::from_diagonal(&Vector3::new(-1., 1., 1.));
        let mirror_y = Matrix3::from_diagonal(&Vector3::new(1., -1., 1.));
        let group: Vec<Matrix3<f64>> = [Matrix3::identity(), c2z, mirror_x, mirror_y]
            .iter()
            .map(|s| turn * s * turn.transpose())
            .collect();
        assert_eq!(score(&group, &Matrix3::identity()), 1);
        let q = symmetric_frame(&group).unwrap();
        assert_eq!(score(&group, &q), 4);
    }

    #[test]
    fn a_threefold_group_gets_the_cyclic_frame() {
        let c3 = rotation(Vector3::new(0., 0., 1.), 2. * std::f64::consts::PI / 3.);
        let mirror = Matrix3::from_diagonal(&Vector3::new(1., -1., 1.));
        let mut group = vec![Matrix3::identity(), c3, c3 * c3];
        for s in [mirror, c3 * mirror, c3 * c3 * mirror] {
            group.push(s);
        }
        let q = symmetric_frame(&group).unwrap();
        assert_eq!(score(&group, &q), 6);
    }

    #[test]
    fn a_group_already_on_the_axes_needs_no_frame() {
        let c2z = Matrix3::from_diagonal(&Vector3::new(-1., -1., 1.));
        assert!(symmetric_frame(&[Matrix3::identity(), c2z]).is_none());
    }
}
