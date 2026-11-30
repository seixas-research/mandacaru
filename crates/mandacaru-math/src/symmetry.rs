//! Orthogonal symmetry operations of finite labeled point arrangements.
use crate::{Error, Result};
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;
pub type Operation = Matrix3<f64>;
fn frame(a: Vector3<f64>, b: Vector3<f64>, handed: f64) -> Matrix3<f64> {
    let u = a.normalize();
    let v = (b - u * u.dot(&b)).normalize();
    Matrix3::from_columns(&[u, v, u.cross(&v) * handed])
}
fn maps(matrix: &Matrix3<f64>, points: &[Vector3<f64>], labels: &[u8], tolerance: f64) -> bool {
    let mut used = vec![false; points.len()];
    for (i, p) in points.iter().enumerate() {
        let image = matrix * p;
        let target = points
            .iter()
            .enumerate()
            .filter(|(j, _)| !used[*j] && labels[*j] == labels[i])
            .min_by(|(_, a), (_, b)| {
                (image - *a)
                    .norm_squared()
                    .total_cmp(&(image - *b).norm_squared())
            });
        if let Some((j, q)) = target {
            if (image - q).norm() > tolerance {
                return false;
            }
            used[j] = true;
        } else {
            return false;
        }
    }
    true
}
fn push(operations: &mut Vec<Operation>, matrix: Operation) {
    if !operations.iter().any(|r| (r - matrix).amax() < 1e-3) {
        operations.push(matrix);
    }
}
fn finite(points: &[Vector3<f64>], labels: &[u8], tolerance: f64) -> Result<Vec<Operation>> {
    let (a, outer) = points
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.norm_squared().total_cmp(&b.norm_squared()))
        .ok_or_else(|| Error::Invalid("symmetry requires at least one point".into()))?;
    // The second frame vector is the point farthest from the axis through `outer`, the best
    // conditioned of all candidates. It must clear the very bound that makes `operations` call a
    // geometry linear (`|outer x p| >= tolerance |outer|`), so a geometry is either linear or has
    // a second independent vector, with no band between the two criteria. For exact input the
    // set of operations does not depend on this choice, because every operation is enumerated
    // from the images of the two vectors. On noisy input, judged at the `maps` tolerance, the
    // largest `|outer x p|` is the better-conditioned frame; it can differ from the first vector
    // the old 0.1-sine filter passed (the far end against a centroid atom on a tie, or a chain
    // bent by under 5.7 degrees with a short off-axis atom).
    let b = points
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            outer
                .cross(a)
                .norm_squared()
                .total_cmp(&outer.cross(b).norm_squared())
        })
        .filter(|(_, p)| outer.cross(p).norm() >= tolerance * outer.norm())
        .map(|(i, _)| i)
        .ok_or_else(|| {
            Error::Invalid("nonlinear symmetry requires two independent point vectors".into())
        })?;
    let basis = frame(points[a], points[b], 1.);
    let mut operations = vec![];
    for i in 0..points.len() {
        for j in 0..points.len() {
            if labels[i] != labels[a]
                || labels[j] != labels[b]
                || (points[i].norm() - points[a].norm()).abs() > tolerance
                || (points[j].norm() - points[b].norm()).abs() > tolerance
                || (points[i].dot(&points[j]) - points[a].dot(&points[b])).abs()
                    > tolerance * (points[a].norm() + points[b].norm())
                || points[i].cross(&points[j]).norm() < 1e-10
            {
                continue;
            }
            for handed in [1., -1.] {
                let matrix = frame(points[i], points[j], handed) * basis.transpose();
                if maps(&matrix, points, labels, tolerance) {
                    push(&mut operations, matrix);
                }
            }
        }
    }
    Ok(operations)
}
/// Whether every point lies within `tolerance` of the axis through the farthest one (the
/// geometry has the continuous axial group). [`operations`] and the point-group label of a
/// molecule decide linearity with this one predicate, so a bend smaller than the tolerance is
/// linear for both and a larger one always gets a finite group.
pub fn is_linear(points: &[Vector3<f64>], tolerance: f64) -> bool {
    let Some(outer) = points
        .iter()
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
    else {
        return false;
    };
    points
        .iter()
        .all(|p| outer.cross(p).norm() < tolerance * outer.norm())
}
/// The fold of the rotations sampled for a linear arrangement whose basis holds angular momenta up
/// to `max_l`: the odd number `2 max_l + 1`.
///
/// A rotation by `theta` turns the real pair `(cos m phi, sin m phi)` by `m theta`, and the pair is
/// mixed (the two members are seen as one degenerate set) only when `sin(m theta)` is nonzero. An
/// even fold `n` has `m theta` a multiple of `pi` at `|m| = n/2`: the eight rotations used before
/// never mixed the `|m| = 4` pair of a `g` shell. An odd `n > 2 max_l` has no `m <= max_l` with
/// `2 m k / n` an integer, so every `|m| <= max_l` pair is mixed by some rotation.
pub fn axial_fold(max_l: usize) -> usize {
    2 * max_l + 1
}

/// The symmetry operations of the labeled points (about their weighted center, returned first).
///
/// A linear arrangement has the continuous axial group, which no finite list holds: it is sampled by
/// the `axial_fold(max_l)` rotations about the axis, with and without a mirror through the axis
/// (and each composed with the inversion when the arrangement has one), `2 n` operations
/// (`4 n` with the inversion). `max_l` is the largest angular momentum of the functions the
/// operations are applied to; a nonlinear arrangement has a finite group and ignores it.
pub fn operations(
    points: &[[f64; 3]],
    labels: &[u8],
    tolerance: f64,
    max_l: usize,
) -> Result<(Vector3<f64>, Vec<Operation>)> {
    if points.is_empty()
        || points.len() != labels.len()
        || !tolerance.is_finite()
        || tolerance <= 0.
        || points.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error::Invalid(
            "symmetry needs finite labeled points and a positive tolerance".into(),
        ));
    }
    let total = labels.iter().map(|&z| z as f64).sum::<f64>();
    if total <= 0. {
        return Err(Error::Invalid(
            "symmetry labels must have a positive total weight".into(),
        ));
    }
    let center = points
        .iter()
        .zip(labels)
        .fold(Vector3::zeros(), |sum, (p, &z)| {
            sum + Vector3::from(*p) * (z as f64 / total)
        });
    let points: Vec<_> = points.iter().map(|p| Vector3::from(*p) - center).collect();
    let outer = points
        .iter()
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .ok_or_else(|| {
            Error::Invalid("symmetry needs finite labeled points and a positive tolerance".into())
        })?;
    let mut result = if outer.norm() < tolerance {
        let phi = 0.5 * (1. + 5_f64.sqrt());
        let mut vertices = vec![];
        for a in [-1., 1.] {
            for b in [-1., 1.] {
                vertices.extend([
                    Vector3::new(0., a, b * phi),
                    Vector3::new(a, b * phi, 0.),
                    Vector3::new(b * phi, 0., a),
                ]);
            }
        }
        finite(&vertices, &[1; 12], 1e-7)?
    } else if is_linear(&points, tolerance) {
        let axis = outer.normalize();
        let coordinate = (0..3)
            .min_by(|&a, &b| axis[a].abs().total_cmp(&axis[b].abs()))
            .unwrap_or(0);
        let mut trial = Vector3::zeros();
        trial[coordinate] = 1.;
        let normal = axis.cross(&trial).normalize();
        let mirror = Matrix3::identity() - 2. * normal * normal.transpose();
        let inversion = maps(&(-Matrix3::identity()), &points, labels, tolerance);
        let cross = Matrix3::new(
            0., -axis[2], axis[1], axis[2], 0., -axis[0], -axis[1], axis[0], 0.,
        );
        let mut result = vec![];
        let fold = axial_fold(max_l);
        for k in 0..fold {
            let angle = 2. * PI * k as f64 / fold as f64;
            let rotation =
                Matrix3::identity() + cross * angle.sin() + cross * cross * (1. - angle.cos());
            for operation in [rotation, rotation * mirror] {
                push(&mut result, operation);
                if inversion {
                    push(&mut result, -operation);
                }
            }
        }
        result
    } else {
        finite(&points, labels, tolerance)?
    };
    result.sort_by(|a, b| {
        (a - Matrix3::identity())
            .norm_squared()
            .total_cmp(&(b - Matrix3::identity()).norm_squared())
    });
    if result.is_empty() {
        return Err(Error::Kernel(
            "point-group construction found no identity".into(),
        ));
    }
    Ok((center, result))
}
