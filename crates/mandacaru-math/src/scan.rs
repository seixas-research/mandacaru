//! The geometry arithmetic of the scans a task farm runs: the points of a range, one bond
//! stretched along its own axis, a cell scaled isotropically, the `6 N` displacements of a set
//! of atoms. Lengths stay in the unit of the
//! geometry given (nothing here converts), and every refusal names the scan option that fixes it.
use crate::{invalid, Result};

/// The most points one scan may have: a farm of more tasks than this is a mistyped range.
pub const MAX_POINTS: i64 = 10_000;

/// Two atoms closer than this (in the geometry's unit) have no bond axis to stretch along.
const COINCIDENT: f64 = 1e-8;

/// `count` evenly spaced values from `start` to `stop`, both included: the first is exactly
/// `start` and the last exactly `stop`, whatever the rounding of the steps between.
pub fn range_points(start: f64, stop: f64, count: i64) -> Result<Vec<f64>> {
    if !start.is_finite() || !stop.is_finite() {
        return Err(invalid(format!(
            "a scan range needs finite start and stop, got {start} and {stop}"
        )));
    }
    if !(2..=MAX_POINTS).contains(&count) {
        return Err(invalid(format!(
            "a scan range needs between 2 and {MAX_POINTS} points, got count {count}; list a \
             single value with values instead"
        )));
    }
    let last = (count - 1) as f64;
    Ok((0..count)
        .map(|i| {
            if i == count - 1 {
                stop
            } else {
                start + (stop - start) * (i as f64 / last)
            }
        })
        .collect())
}

fn check_values(values: &[f64], what: &str) -> Result<()> {
    if values.is_empty() {
        return Err(invalid(format!("the scan has no {what}")));
    }
    if let Some(bad) = values.iter().find(|v| !v.is_finite() || **v <= 0.0) {
        return Err(invalid(format!(
            "every scan {what} must be finite and positive, got {bad}"
        )));
    }
    Ok(())
}

fn check_positions(positions: &[[f64; 3]]) -> Result<()> {
    if positions.is_empty() || positions.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid(
            "a scan needs the finite positions of at least one atom",
        ));
    }
    Ok(())
}

fn index(value: i64, atoms: usize, what: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&i| i < atoms)
        .ok_or_else(|| {
            invalid(format!(
                "{what} {value} is not an atom of the geometry (0 to {})",
                atoms.saturating_sub(1)
            ))
        })
}

/// The positions of every point of a bond scan: the distance between atoms `atoms[0]` and
/// `atoms[1]` takes each value of `distances`.
///
/// The atoms of `moving` (which must hold `atoms[1]`, and never `atoms[0]`) are translated
/// together along the bond axis, so the fragment they form keeps its shape; every other atom
/// stays where it was. The axis is the line from the first atom to the second as stored (no
/// periodic image).
pub fn bond_scan(
    positions: &[[f64; 3]],
    atoms: [i64; 2],
    moving: &[i64],
    distances: &[f64],
) -> Result<Vec<Vec<[f64; 3]>>> {
    check_positions(positions)?;
    check_values(distances, "distance")?;
    let count = positions.len();
    let from = index(atoms[0], count, "atoms[0]")?;
    let to = index(atoms[1], count, "atoms[1]")?;
    if from == to {
        return Err(invalid(format!(
            "atoms names the same atom twice ({from}): a bond needs two"
        )));
    }
    let mut group = Vec::with_capacity(moving.len());
    for &atom in moving {
        let atom = index(atom, count, "move")?;
        if group.contains(&atom) {
            return Err(invalid(format!("move lists atom {atom} twice")));
        }
        group.push(atom);
    }
    if group.contains(&from) {
        return Err(invalid(format!(
            "move holds atom {from}, the fixed end of the bond"
        )));
    }
    if !group.contains(&to) {
        return Err(invalid(format!(
            "move must hold atom {to}, the moving end of the bond"
        )));
    }
    let axis: [f64; 3] = std::array::from_fn(|k| positions[to][k] - positions[from][k]);
    let length = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    if length < COINCIDENT {
        return Err(invalid(format!(
            "atoms {from} and {to} coincide: the bond has no direction to stretch along"
        )));
    }
    Ok(distances
        .iter()
        .map(|&distance| {
            let stretch = distance - length;
            let shift: [f64; 3] = std::array::from_fn(|k| axis[k] / length * stretch);
            let mut moved = positions.to_vec();
            for &atom in &group {
                for k in 0..3 {
                    moved[atom][k] += shift[k];
                }
            }
            moved
        })
        .collect())
}

/// The cell and positions of every point of an equation-of-state scan: both multiplied by the
/// scale, so the fractional coordinates stay and the volume is the scale cubed times the
/// original.
pub fn cell_scan(
    cell: &[[f64; 3]; 3],
    positions: &[[f64; 3]],
    scales: &[f64],
) -> Result<Vec<([[f64; 3]; 3], Vec<[f64; 3]>)>> {
    check_positions(positions)?;
    if cell.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("the cell of a scan must be finite"));
    }
    check_values(scales, "scale")?;
    Ok(scales
        .iter()
        .map(|&scale| {
            (
                cell.map(|row| row.map(|v| v * scale)),
                positions.iter().map(|p| p.map(|v| v * scale)).collect(),
            )
        })
        .collect())
}

/// One member of a displacement set: atom `atom` moved by `sign` (1 or -1) steps along the
/// Cartesian `axis` (0 to 2), every other atom where it was.
#[derive(Debug, Clone, PartialEq)]
pub struct Displacement {
    pub atom: usize,
    pub axis: usize,
    pub sign: i8,
    pub positions: Vec<[f64; 3]>,
}

/// The `6 N` central-difference displacements of a geometry of `N` atoms: each atom moved by
/// plus and by minus `step` along x, y and z, in the order atom, axis, sign (plus first), the
/// order of the engine's own finite-difference forces. The step is in the unit of the positions.
pub fn displacement_scan(positions: &[[f64; 3]], step: f64) -> Result<Vec<Displacement>> {
    check_positions(positions)?;
    if !step.is_finite() || step <= 0.0 {
        return Err(invalid(format!(
            "the displacement step must be finite and positive, got {step}"
        )));
    }
    if positions.len() as i64 * 6 > MAX_POINTS {
        return Err(invalid(format!(
            "{} atoms make {} displacements, above the {MAX_POINTS} a scan may have",
            positions.len(),
            positions.len() * 6
        )));
    }
    let mut set = Vec::with_capacity(6 * positions.len());
    for atom in 0..positions.len() {
        for axis in 0..3 {
            for sign in [1i8, -1] {
                let moved = crate::derived::displaced(
                    positions.to_vec(),
                    atom,
                    axis,
                    f64::from(sign),
                    step,
                )?;
                set.push(Displacement {
                    atom,
                    axis,
                    sign,
                    positions: moved,
                });
            }
        }
    }
    Ok(set)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length(a: [f64; 3], b: [f64; 3]) -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    }

    fn water() -> Vec<[f64; 3]> {
        vec![
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ]
    }

    fn message(result: Result<impl std::fmt::Debug>) -> String {
        result.expect_err("must be refused").to_string()
    }

    #[test]
    fn a_range_includes_both_ends_exactly() {
        let points = range_points(0.6, 1.0, 5).unwrap();
        assert_eq!(points.len(), 5);
        assert_eq!(points[0], 0.6);
        assert_eq!(points[4], 1.0);
        for pair in points.windows(2) {
            assert!((pair[1] - pair[0] - 0.1).abs() < 1e-14);
        }
        // Descending, and an end that the step would miss by rounding.
        let down = range_points(1.0, 0.1, 10).unwrap();
        assert_eq!((down[0], down[9]), (1.0, 0.1));
        assert!(down.windows(2).all(|w| w[1] < w[0]));
    }

    #[test]
    fn a_range_is_refused_by_name() {
        assert!(message(range_points(0.0, 1.0, 1)).contains("between 2 and"));
        assert!(message(range_points(0.0, 1.0, MAX_POINTS + 1)).contains("count"));
        assert!(message(range_points(f64::NAN, 1.0, 3)).contains("finite start and stop"));
        assert!(message(range_points(0.0, f64::INFINITY, 3)).contains("finite start and stop"));
    }

    #[test]
    fn each_point_of_a_bond_scan_has_the_requested_length_and_the_rest_stays() {
        let atoms = water();
        let distances = [0.8, 0.9572, 1.2, 3.0];
        let points = bond_scan(&atoms, [0, 1], &[1], &distances).unwrap();
        assert_eq!(points.len(), 4);
        for (moved, &d) in points.iter().zip(&distances) {
            assert!((length(moved[0], moved[1]) - d).abs() < 1e-12);
            assert_eq!(moved[0], atoms[0]);
            assert_eq!(moved[2], atoms[2]);
            // The moving end slides along the original axis.
            let axis: [f64; 3] = std::array::from_fn(|k| atoms[1][k] - atoms[0][k]);
            let step: [f64; 3] = std::array::from_fn(|k| moved[1][k] - atoms[0][k]);
            let cross = [
                axis[1] * step[2] - axis[2] * step[1],
                axis[2] * step[0] - axis[0] * step[2],
                axis[0] * step[1] - axis[1] * step[0],
            ];
            assert!(cross.iter().all(|c| c.abs() < 1e-12));
        }
    }

    #[test]
    fn a_moving_group_translates_rigidly() {
        let atoms = water();
        let points = bond_scan(&atoms, [0, 1], &[1, 2], &[1.5]).unwrap();
        let moved = &points[0];
        assert!((length(moved[0], moved[1]) - 1.5).abs() < 1e-12);
        assert!((length(moved[1], moved[2]) - length(atoms[1], atoms[2])).abs() < 1e-12);
        assert_eq!(moved[0], atoms[0]);
        // The same shift reaches both atoms of the fragment.
        let shift =
            |atom: usize| -> [f64; 3] { std::array::from_fn(|k| moved[atom][k] - atoms[atom][k]) };
        for k in 0..3 {
            assert!((shift(1)[k] - shift(2)[k]).abs() < 1e-14);
        }
    }

    #[test]
    fn the_distance_of_the_stored_geometry_is_a_fixed_point() {
        let atoms = water();
        let own = length(atoms[0], atoms[1]);
        let points = bond_scan(&atoms, [0, 1], &[1], &[own]).unwrap();
        for k in 0..3 {
            assert!((points[0][1][k] - atoms[1][k]).abs() < 1e-14);
        }
    }

    #[test]
    fn a_bond_scan_that_cannot_run_is_refused_by_name() {
        let atoms = water();
        assert!(message(bond_scan(&atoms, [0, 0], &[0], &[1.0])).contains("same atom twice"));
        assert!(message(bond_scan(&atoms, [0, 3], &[3], &[1.0])).contains("not an atom"));
        assert!(message(bond_scan(&atoms, [-1, 1], &[1], &[1.0])).contains("not an atom"));
        assert!(message(bond_scan(&atoms, [0, 1], &[2], &[1.0])).contains("must hold atom 1"));
        assert!(message(bond_scan(&atoms, [0, 1], &[0, 1], &[1.0])).contains("fixed end"));
        assert!(message(bond_scan(&atoms, [0, 1], &[1, 1], &[1.0])).contains("twice"));
        assert!(message(bond_scan(&atoms, [0, 1], &[1], &[])).contains("no distance"));
        assert!(message(bond_scan(&atoms, [0, 1], &[1], &[0.0])).contains("positive"));
        assert!(message(bond_scan(&atoms, [0, 1], &[1], &[f64::NAN])).contains("finite"));
        assert!(message(bond_scan(&atoms, [0, 1], &[1], &[-1.0])).contains("positive"));
        let same = vec![[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
        assert!(message(bond_scan(&same, [0, 1], &[1], &[1.0])).contains("coincide"));
        assert!(message(bond_scan(&[], [0, 1], &[1], &[1.0])).contains("positions"));
    }

    fn volume(cell: &[[f64; 3]; 3]) -> f64 {
        let [a, b, c] = cell;
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    }

    #[test]
    fn a_scaled_cell_has_the_cubed_volume_and_the_same_fractional_coordinates() {
        let cell = [[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]];
        let atoms = vec![[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]];
        let scales = [0.96, 1.0, 1.04];
        let points = cell_scan(&cell, &atoms, &scales).unwrap();
        for ((scaled, moved), &s) in points.iter().zip(&scales) {
            assert!((volume(scaled) / volume(&cell) - s * s * s).abs() < 1e-12);
            // Fractional coordinates stay: the second atom is the same fraction of the cell.
            for k in 0..3 {
                assert!((moved[1][k] - atoms[1][k] * s).abs() < 1e-14);
                assert!((scaled[0][k] - cell[0][k] * s).abs() < 1e-14);
            }
        }
        assert_eq!(points[1].0, cell);
        assert_eq!(points[1].1, atoms);
    }

    #[test]
    fn a_cell_scan_that_cannot_run_is_refused_by_name() {
        let cell = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let atoms = vec![[0.0; 3]];
        assert!(message(cell_scan(&cell, &atoms, &[])).contains("no scale"));
        assert!(message(cell_scan(&cell, &atoms, &[0.0])).contains("positive"));
        assert!(message(cell_scan(&cell, &atoms, &[f64::INFINITY])).contains("finite"));
        let broken = [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(message(cell_scan(&broken, &atoms, &[1.0])).contains("cell"));
    }

    #[test]
    fn a_displacement_set_has_six_members_per_atom_in_the_engine_order() {
        let atoms = water();
        let set = displacement_scan(&atoms, 0.01).unwrap();
        assert_eq!(set.len(), 18);
        for (n, member) in set.iter().enumerate() {
            // Atom, then axis, then plus before minus.
            assert_eq!((member.atom, member.axis), (n / 6, n % 6 / 2));
            assert_eq!(member.sign, if n % 2 == 0 { 1 } else { -1 });
            // Only that coordinate moved, by exactly one step.
            for (a, (moved, original)) in member.positions.iter().zip(&atoms).enumerate() {
                for k in 0..3 {
                    if (a, k) == (member.atom, member.axis) {
                        assert_eq!(moved[k], original[k] + f64::from(member.sign) * 0.01);
                    } else {
                        assert_eq!(moved[k], original[k]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_displacement_set_that_cannot_run_is_refused_by_name() {
        let atoms = water();
        assert!(message(displacement_scan(&atoms, 0.0)).contains("step"));
        assert!(message(displacement_scan(&atoms, -0.01)).contains("positive"));
        assert!(message(displacement_scan(&atoms, f64::NAN)).contains("finite"));
        assert!(message(displacement_scan(&[], 0.01)).contains("positions"));
        let many = vec![[0.0; 3]; 1667];
        assert!(message(displacement_scan(&many, 0.01)).contains("1667 atoms"));
        assert_eq!(displacement_scan(&many[..1666], 0.01).unwrap().len(), 9996);
    }
}
