//! The molecular integration grid: for every atom a radial rule times an angular rule, weighted
//! by the atom's cell function. The points are geometry (float64); the weights are rounded once
//! into the scalar of the calculation.
use super::{angular::Sphere, partition, radial::Radial};
use crate::invalid;
use mandacaru_math::{Context, Real, Reservation, Result};

/// The size of an atom's rule: radial nodes, angular degree, and the highest multipole of the
/// Hartree potential.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub radial: usize,
    pub degree: usize,
    pub lmax: usize,
    /// The scale of the radial map (Bohr).
    pub scale: f64,
}

impl Level {
    /// Preset `k` (0 coarse, 1 default, 2 fine) for an atom of atomic number `z`: the radial count
    /// grows with the period.
    pub fn preset(k: u8, z: u8) -> Result<Self> {
        let period = match z {
            1..=2 => 1,
            3..=10 => 2,
            11..=18 => 3,
            19..=36 => 4,
            37..=54 => 5,
            55..=86 => 6,
            87..=118 => 7,
            _ => return Err(invalid("atomic number out of range")),
        };
        let (base, per, degree, lmax) = match k {
            0 => (30, 8, 23, 8),
            1 => (45, 12, 29, 10),
            2 => (70, 18, 47, 12),
            _ => return Err(invalid("the integration level is 0, 1 or 2")),
        };
        Ok(Self {
            radial: base + per * period,
            degree,
            lmax,
            scale: 1.0,
        })
    }
}

/// One atom's slice of the grid.
pub struct AtomGrid {
    pub center: [f64; 3],
    pub z: u8,
    pub radial: Radial,
    pub level: Level,
    /// The index of the atom's first point; the point of radial node `k` and direction `a` is
    /// `first + k * angular + a`.
    pub first: usize,
    pub angular: usize,
}

pub struct Grid<R: Real> {
    pub atoms: Vec<AtomGrid>,
    pub sphere: Sphere,
    pub points: Vec<[f64; 3]>,
    /// The quadrature weight of each point: radial, angular and cell function.
    pub weight: Vec<R>,
    /// The cell function of the owning atom at each point.
    pub cell: Vec<R>,
    pub centers: Vec<[f64; 3]>,
    _memory: Reservation,
}

impl<R: Real> Grid<R> {
    /// The grid of atoms `numbers` at `centers`, all with the same angular degree (the largest
    /// of the levels).
    pub fn new(
        ctx: &Context,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
    ) -> Result<Self> {
        if numbers.len() != centers.len() || numbers.len() != levels.len() || numbers.is_empty() {
            return Err(invalid("a grid needs one level per atom"));
        }
        let degree = levels.iter().map(|l| l.degree).max().unwrap_or(0);
        let sphere = Sphere::new(degree)?;
        let angular = sphere.weight.len();
        let distances = partition::pair_distances(centers);
        let mut atoms = vec![];
        let mut first = 0;
        for (a, level) in levels.iter().enumerate() {
            let radial = Radial::new(level.radial, level.scale)?;
            let count = radial.len() * angular;
            atoms.push(AtomGrid {
                center: centers[a],
                z: numbers[a],
                radial,
                level: *level,
                first,
                angular,
            });
            first += count;
        }
        let _memory = ctx.reserve(first * (3 * 8 + 2 * std::mem::size_of::<R>()))?;
        let mut points = Vec::with_capacity(first);
        let mut weight = Vec::with_capacity(first);
        let mut cell = Vec::with_capacity(first);
        let mut shares = vec![0.; numbers.len()];
        for (a, atom) in atoms.iter().enumerate() {
            for k in 0..atom.radial.len() {
                for (direction, w) in sphere.direction.iter().zip(&sphere.weight) {
                    let r = atom.radial.r[k];
                    let point = [
                        centers[a][0] + r * direction[0],
                        centers[a][1] + r * direction[1],
                        centers[a][2] + r * direction[2],
                    ];
                    partition::weights(centers, &distances, point, &mut shares);
                    points.push(point);
                    cell.push(R::constant(shares[a]));
                    weight.push(R::constant(atom.radial.weight[k] * w * shares[a]));
                }
            }
        }
        Ok(Self {
            atoms,
            sphere,
            points,
            weight,
            cell,
            centers: centers.to_vec(),
            _memory,
        })
    }
    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}
