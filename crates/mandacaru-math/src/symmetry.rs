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

/// The index of the operation each product `a b` of `operations` equals, matching within `margin`
/// on the entries (the nearest, the first on a tie), or the first pair `(a, b)` whose product
/// matches none of them: the operations are then not a group at that margin. The one closure test
/// of the symmetry code: the operations are closed with it here, and the label and the point group
/// of `mandacaru-molecular` read it at the margin of their tolerance, so none of them disagrees
/// with another on whether a set of operations is a group.
pub fn product_table(
    operations: &[Operation],
    margin: f64,
) -> std::result::Result<Vec<Vec<usize>>, (usize, usize)> {
    let n = operations.len();
    let mut table = vec![vec![0usize; n]; n];
    for a in 0..n {
        for b in 0..n {
            let product = operations[a] * operations[b];
            let (c, distance) = (0..n).map(|c| (c, (product - operations[c]).amax())).fold(
                (0, f64::INFINITY),
                |best, here| {
                    if here.1 < best.1 {
                        here
                    } else {
                        best
                    }
                },
            );
            if distance > margin {
                return Err((a, b));
            }
            table[a][b] = c;
        }
    }
    Ok(table)
}

/// The largest product defect (entry difference to the operation the product equals) at which a
/// set of operations is already a group for every reader: left untouched, so an exactly symmetric
/// molecule keeps its operations bit for bit (the exact needles close to 1e-11).
const CLOSED: f64 = 1e-9;

/// The product defect [`closed`] iterates down to: rounding of the products themselves.
const EXACT: f64 = 1e-13;

/// The averaging steps of [`closed`] at most; each squares the defect.
const CLOSE_STEPS: usize = 30;

/// The group table of `operations` when they are one up to their tilts: every product is nearer to
/// its operation than half the distance between the two nearest operations, and every row and
/// column of the table holds each operation once; `None` otherwise.
fn group_table(operations: &[Operation]) -> Option<Vec<Vec<usize>>> {
    let n = operations.len();
    let gap = (0..n)
        .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
        .map(|(a, b)| (operations[a] - operations[b]).amax())
        .fold(f64::INFINITY, f64::min);
    let table = product_table(operations, 0.5 * gap).ok()?;
    let each_once = |mut line: Vec<usize>| {
        line.sort_unstable();
        line.windows(2).all(|pair| pair[0] != pair[1])
    };
    let latin = (0..n)
        .all(|i| each_once(table[i].clone()) && each_once((0..n).map(|a| table[a][i]).collect()));
    latin.then_some(table)
}

/// The largest entry difference between a product of two of `operations` and the operation `table`
/// says it equals.
fn product_defect(operations: &[Operation], table: &[Vec<usize>]) -> f64 {
    let n = operations.len();
    (0..n)
        .flat_map(|a| (0..n).map(move |b| (a, b)))
        .map(|(a, b)| (operations[a] * operations[b] - operations[table[a][b]]).amax())
        .fold(0., f64::max)
}

/// The operations of a geometry whose products close only to the tilt of each (`c noise / d` for
/// the frames of a needle: the second frame vector fixes the turn about the long axis only to
/// `noise / d`, and every operation whose image pair is not the frame pair carries its own) closed
/// to a group that closes to rounding, within the tilt of the operations found and with their
/// table; the same operations when they already close to [`CLOSED`], or when they are not a group
/// table (no group is made of them, and the label and the point group say so by name).
///
/// For an exact representation `rho` of the group, `rho_a = rho_ab rho_b^T` for every `b`, so the
/// operation is the mean of those products. One step of that mean over the table of the found
/// operations turns a representation that is off by a small cocycle into the exact one conjugated
/// by one small rotation (to first order in the tilt), and the next steps square the defect.
///
/// The average moves every operation by the tilt, and the tilt of an atom's image is the tilt times
/// its distance from the center, so a geometry noisy up to its tolerance can be moved off the atoms
/// the operations were found to map. `maps_atoms` says whether an operation still maps every atom
/// onto an atom of its element at the tolerance the search ran at; when one of the closed operations
/// does not, the closed set is discarded and the operations are returned as found with `false`: the
/// geometry has operations that each map the atoms but are no group, and the label and the point
/// group read that as unresolved. The same holds when the average does not close in `CLOSE_STEPS`
/// steps. The check sits after the early return of an exactly closed set, so exact input is not
/// touched by it. The second element is `true` otherwise (a closed set, or operations that are not
/// a group table at all, which the label and the point group name on their own).
fn closed(
    operations: Vec<Operation>,
    maps_atoms: impl Fn(&Operation) -> bool,
) -> (Vec<Operation>, bool) {
    let n = operations.len();
    let Some(table) = group_table(&operations) else {
        return (operations, true);
    };
    if product_defect(&operations, &table) <= CLOSED {
        return (operations, true);
    }
    let mut current = operations.clone();
    for _ in 0..CLOSE_STEPS {
        current = (0..n)
            .map(|a| {
                let mean = (0..n)
                    .map(|b| current[table[a][b]] * current[b].transpose())
                    .sum::<Matrix3<f64>>()
                    / n as f64;
                let svd = mean.svd(true, true);
                match (svd.u, svd.v_t) {
                    (Some(u), Some(v_t)) => u * v_t,
                    _ => mean,
                }
            })
            .collect();
        if product_defect(&current, &table) <= EXACT {
            return if current.iter().all(&maps_atoms) {
                (current, true)
            } else {
                (operations, false)
            };
        }
    }
    // The average did not close in `CLOSE_STEPS`: no group was reached, so the operations stay as
    // found and are unresolved, like a closed set that no longer maps the atoms.
    (operations, false)
}

fn push(operations: &mut Vec<Operation>, matrix: Operation) {
    if !operations.iter().any(|r| (r - matrix).amax() < 1e-3) {
        operations.push(matrix);
    }
}
/// The operations of the finite geometry `points` and whether they are resolved (see [`closed`]):
/// `false` when closing them to a group would take an atom off its image.
fn finite(
    points: &[Vector3<f64>],
    labels: &[u8],
    tolerance: f64,
) -> Result<(Vec<Operation>, bool)> {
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
    // Each operation is the rotation of a pair of atoms, so on input that is symmetric only to the
    // tolerance the products close only to the tilt of the operations: close them to a group, as
    // long as the closed operations still map every atom onto an atom within the tolerance.
    Ok(closed(operations, |matrix| {
        maps(matrix, points, labels, tolerance)
    }))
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

/// The operations of a labeled point arrangement, the atoms they act about, and whether they
/// are resolved.
#[derive(Debug, Clone)]
pub struct Operations {
    /// The charge-weighted center the operations act about.
    pub center: Vector3<f64>,
    /// The operations, the identity first.
    pub operations: Vec<Operation>,
    /// `false` when the operations of a finite arrangement are tilted off a group by the noise of
    /// its coordinates and closing them to one would move an atom's image off every atom of its
    /// element by more than the tolerance, or the closing does not converge: `operations` are then
    /// the ones found, each mapping the
    /// atoms within the tolerance, and they are not a group. Always `true` for an atom, a linear
    /// arrangement, and operations that already close.
    pub resolved: bool,
}

/// The symmetry operations of the labeled points (about their weighted center).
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
) -> Result<Operations> {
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
    let mut resolved = true;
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
        finite(&vertices, &[1; 12], 1e-7)?.0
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
        let (found, closes) = finite(&points, labels, tolerance)?;
        resolved = closes;
        found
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
    Ok(Operations {
        center,
        operations: result,
        resolved,
    })
}
