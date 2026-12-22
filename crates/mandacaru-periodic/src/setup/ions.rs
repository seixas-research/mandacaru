//! The Gaussian ions of a crystal: the point-ion constant that complements the
//! reciprocal energy, the on-site long-range term the reciprocal sum includes
//! and the dataset convention excludes, and the short-range ion potentials the
//! compensation charges feel (`linear`).
use super::shapes::{visit_lattice, Sites, SHAPE_POINTS};
use crate::real::PeriodicReal;
use mandacaru_math::{
    angular, radial::integrate_in, spline::Cubic, storage::Precision, Context, Real, Result,
};
use mandacaru_paw::{
    local_split::lattice_angular_rule, local_split::linspace, local_split::long_range_potential_in,
    local_split::radial_rule, local_split::short_range_radius, local_split::tail_radius,
    multipole::shape_function, record::PawDataset,
};
use nalgebra::Vector3;
use num_complex::{Complex, Complex64};
use std::f64::consts::PI;
use std::sync::Arc;

/// Gaussian widths of the short-range sphere, the tail scan and its tolerance.
const RADIUS_SIGMAS: f64 = 6.5;
const TAIL_TOLERANCE: f64 = 1e-5;
const TAIL_SCAN_MAX: f64 = 8.;
const TAIL_SCAN_POINTS: usize = 7701;
/// Ion pairs are summed out to this many widths.
pub const ION_PAIR_REACH: f64 = 12.;
/// Radial, polar and azimuthal points of the compensation spheres.
pub const SPHERE_RADIAL: usize = 48;
pub const SPHERE_POLAR: usize = 24;
pub const SPHERE_AZIMUTHAL: usize = 48;

/// Point-ion energy minus the Gaussian ions' reciprocal energy:
/// `-sum Z^2 / (2 sqrt(pi) sigma) + 1/2 sum' Z_A Z_B erfc(d / 2 sigma) / d`
/// over pairs and lattice images closer than `12 sigma`.
pub fn ion_constants(sites: &Sites) -> Result<f64> {
    ion_constants_in::<f64>(sites)
}

/// [`ion_constants`] in the scalar `R`: the charges and the width are rounded once, each image
/// distance (a geometric quantity) is rounded once, and the complementary error function, the
/// products and the sums are `R`'s. A float32 sum closes a running sum per batch of images (the
/// terms are positive: a sequential float32 sum loses `sqrt(n)` epsilons); the float64 sum is
/// one sequential accumulator, as it was.
pub fn ion_constants_in<R: PeriodicReal>(sites: &Sites) -> Result<R> {
    sites.check()?;
    let sigma = R::constant(sites.sigma);
    let two_sigma = R::constant(2.) * sigma;
    let half = R::constant(0.5);
    let grouped = R::PRECISION == Precision::Float32;
    let squares = sites
        .atoms
        .iter()
        .map(|a| R::constant(a.charge) * R::constant(a.charge))
        .fold(R::ZERO, |sum, z| sum + z);
    let mut energy = -squares / (R::constant(2. * PI.sqrt()) * sigma);
    let reach = ION_PAIR_REACH * sites.sigma;
    for a in sites.atoms {
        for b in sites.atoms {
            let d0 = Vector3::from(b.center) - Vector3::from(a.center);
            let charges = R::constant(a.charge) * R::constant(b.charge);
            visit_lattice(
                &sites.lattice,
                reach + d0.norm(),
                false,
                4096,
                &mut |images| {
                    let mut batch = R::ZERO;
                    for image in images {
                        let d = (d0 + Vector3::from(*image)).norm();
                        if d >= 1e-10 && d <= reach {
                            let d = R::constant(d);
                            let term = half * charges * (d / two_sigma).erfc() / d;
                            if grouped {
                                batch += term;
                            } else {
                                energy += term;
                            }
                        }
                    }
                    if grouped {
                        energy += batch;
                    }
                    Ok(())
                },
            )?;
        }
    }
    Ok(energy)
}

/// Per channel, `int g_{A,00} v^lr_A` for the monopoles (`sqrt(4 pi)` of the
/// radial integral) and zero for every other channel.
pub fn onsite_ion_compensation(sites: &Sites) -> Result<Vec<f64>> {
    onsite_ion_compensation_in::<f64>(sites)
}

/// [`onsite_ion_compensation`] in the scalar `R`: the radial nodes are rounded once, the shape,
/// the ion potential, the integrand and its integral are `R`'s.
pub fn onsite_ion_compensation_in<R: PeriodicReal>(sites: &Sites) -> Result<Vec<R>> {
    sites.check()?;
    sites
        .channels
        .iter()
        .map(|&(atom, l, _)| {
            if l != 0 {
                return Ok(R::ZERO);
            }
            let a = &sites.atoms[atom];
            let r: Vec<R> = linspace(0., a.compensation_radius, SHAPE_POINTS)
                .into_iter()
                .map(R::constant)
                .collect();
            let shape = shape_function(&r, R::constant(a.compensation_radius), 0)?;
            let potential = long_range_potential_in::<R>(a.charge, sites.sigma, &r);
            let integrand: Vec<R> = (0..r.len())
                .map(|i| shape[i] * potential[i] * r[i] * r[i])
                .collect();
            Ok(R::constant((4. * PI).sqrt()) * integrate_in::<R>(&r, &integrand)?)
        })
        .collect()
}

/// A species' ionic local potential: the dataset's cubic spline inside its
/// table, flat below it, `-Z / r` beyond it.
#[derive(Clone)]
pub struct LocalPotential {
    spline: Arc<Cubic>,
    pub charge: f64,
    /// Radius of the dataset's own local cutoff (`r_cut_local`).
    pub cutoff: f64,
    /// The radii where `v_local + Z / r` has second-derivative corners besides the cutoff: the
    /// compensation radius, where the Hartree potential of the compensation shape meets the
    /// Coulomb tail, the projector radius of every channel and the radius of the partial core,
    /// where the pseudized densities join the all-electron ones.
    pub corners: Vec<f64>,
    /// The radius past which the table is `-Z / r` to [`TAIL_TOLERANCE`]: where the enforced
    /// ionic tail joins the potential.
    pub tail: f64,
}
impl LocalPotential {
    pub fn new(
        ctx: &Context,
        r: &[f64],
        v_local: &[f64],
        charge: f64,
        cutoff: f64,
        corners: Vec<f64>,
    ) -> Result<Self> {
        Self::new_in::<f64>(ctx, r, v_local, charge, cutoff, corners)
    }
    /// [`Self::new`] whose spline curvature is formed in the scalar `R` of the calculation
    /// ([`Cubic::new_in`]): the table enters `R` rounded once and the tridiagonal solve runs in it.
    /// The tail radius is read off the stored table, a geometry of the species.
    pub fn new_in<R: Real>(
        ctx: &Context,
        r: &[f64],
        v_local: &[f64],
        charge: f64,
        cutoff: f64,
        corners: Vec<f64>,
    ) -> Result<Self> {
        let mut potential = Self {
            spline: Arc::new(Cubic::new_in::<R>(
                ctx,
                ctx.copy_slice(r)?,
                ctx.copy_slice(v_local)?,
            )?),
            charge,
            cutoff,
            corners,
            tail: 0.,
        };
        let scan = linspace(0.3, TAIL_SCAN_MAX, TAIL_SCAN_POINTS);
        let sampled: Vec<f64> = scan.iter().map(|r| potential.value(*r)).collect();
        potential.tail = tail_radius(&scan, &sampled, charge, TAIL_TOLERANCE)?;
        Ok(potential)
    }
    /// A species' potential from its record: its local cutoff and, as corners, the compensation
    /// radius, the projector radius of every channel and the radius where the partial core joins
    /// the all-electron one (the exchange-correlation potential of the smooth density has a corner
    /// there).
    /// A zero local potential for ghost atoms (`Z = 0`, no ionic potential).
    pub fn zero(ctx: &Context) -> Result<Self> {
        let r = [0.0, 1.0, 2.0, 3.0];
        let v_local = [0.0, 0.0, 0.0, 0.0];
        Ok(Self {
            spline: Arc::new(Cubic::new(
                ctx,
                ctx.copy_slice(&r)?,
                ctx.copy_slice(&v_local)?,
            )?),
            charge: 0.0,
            cutoff: 0.0,
            corners: Vec::new(),
            tail: 0.0,
        })
    }
    pub fn from_dataset(ctx: &Context, dataset: &PawDataset) -> Result<Self> {
        Self::from_dataset_in::<f64>(ctx, dataset)
    }
    /// [`Self::from_dataset`] with the curvature formed in the scalar `R`.
    pub fn from_dataset_in<R: Real>(ctx: &Context, dataset: &PawDataset) -> Result<Self> {
        Self::new_in::<R>(
            ctx,
            dataset.r.as_slice(),
            dataset.v_local.as_slice(),
            dataset.valence_charge,
            dataset.r_cut_local,
            std::iter::once(dataset.compensation_radius)
                .chain(dataset.channels.values().map(|channel| channel.r_cut))
                .chain(dataset.nlcc.r_nlcc.filter(|_| dataset.nlcc.applied))
                .collect(),
        )
    }
    pub fn clone_with(&self, ctx: &Context) -> Result<Self> {
        Ok(Self {
            spline: Arc::new(self.spline.clone_with(ctx)?),
            charge: self.charge,
            cutoff: self.cutoff,
            corners: self.corners.clone(),
            tail: self.tail,
        })
    }
    pub fn value(&self, radius: f64) -> f64 {
        let knots = self.spline.knots.as_slice();
        if radius <= knots[knots.len() - 1] {
            self.spline.value_slope_regular(radius, 0).0
        } else {
            -self.charge / radius.max(1e-12)
        }
    }
    /// [`Self::value`] in the scalar `R`: the spline's stored tables are read as `R` (each entry
    /// rounded once), the evaluation and the `-Z / r` tail are `R`'s.
    pub fn value_in<R: Real>(&self, radius: R) -> R {
        let knots = self.spline.knots.as_slice();
        if radius <= R::constant(knots[knots.len() - 1]) {
            self.spline.value_slope_regular_in::<R>(radius, 0).0
        } else {
            let floor = R::constant(1e-12);
            -R::constant(self.charge) / if radius > floor { radius } else { floor }
        }
    }
    /// `d value / d radius`: the spline's slope inside the table, $C^1$ regular $a + b r^2$
    /// continuation below its first knot, and `Z / r^2` beyond it.
    pub fn slope(&self, radius: f64) -> f64 {
        let knots = self.spline.knots.as_slice();
        if radius > knots[knots.len() - 1] {
            self.charge / radius.max(1e-12).powi(2)
        } else {
            self.spline.value_slope_regular(radius, 0).1
        }
    }
    /// Radius of the sphere that holds all of `v^sr`: 6.5 widths, never less
    /// than the local cutoff or the measured tail.
    pub fn reach(&self, sigma: f64) -> Result<f64> {
        Ok(short_range_radius(
            sigma,
            RADIUS_SIGMAS,
            self.cutoff,
            self.tail,
        ))
    }
    /// The radii where the radial integrand of `v^sr` has a corner whatever the width: the local
    /// cutoff, the corners of the table and the start of its tail. A radial rule puts a panel
    /// edge on each, so no node slides across one as the width moves the sphere's outer panel
    /// (the energy would carry a ripple in the width).
    pub fn panel_edges(&self) -> Vec<f64> {
        let mut edges = vec![self.cutoff, self.tail];
        edges.extend_from_slice(&self.corners);
        edges
    }
}

/// Per channel, `int g_{A,LM} sum' v^sr_B` over every other atom and image: the
/// short-range half of the ions' potential on the compensation charges. One
/// potential per atom, in the atoms' order.
pub fn short_range_ion_compensation(
    ctx: &Context,
    sites: &Sites,
    potentials: &[LocalPotential],
) -> Result<Vec<Complex64>> {
    short_range_ion_compensation_in::<f64>(ctx, sites, potentials)
}

/// [`short_range_ion_compensation`] in the scalar `R`. The quadrature nodes and weights and the
/// distances from the sphere's points to the neighboring ions are tables and a geometry of the
/// cell, formed once and rounded once; the local potential (its spline read as `R`), the
/// long-range part, the shape, the harmonics, the products and the sums are `R`'s. A float32
/// sum closes a running sum per radial node (the angular points of one node), the float64 sum is
/// one sequential accumulator over the points, as it was.
pub fn short_range_ion_compensation_in<R: PeriodicReal>(
    ctx: &Context,
    sites: &Sites,
    potentials: &[LocalPotential],
) -> Result<Vec<Complex<R>>> {
    sites.check()?;
    if potentials.len() != sites.atoms.len() {
        return Err(super::super::invalid("one local potential per atom"));
    }
    let sigma = sites.sigma;
    let grouped = R::PRECISION == Precision::Float32;
    let reaches = potentials
        .iter()
        .map(|p| p.reach(sigma))
        .collect::<Result<Vec<_>>>()?;
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut out = vec![zero; sites.channels.len()];
    let (directions, angular_weights) =
        lattice_angular_rule(ctx, &sites.lattice, SPHERE_POLAR, SPHERE_AZIMUTHAL)?;
    let directions: Vec<[f64; 3]> = (0..angular_weights.len())
        .map(|j| [directions[0][j], directions[1][j], directions[2][j]])
        .collect();
    let rounded: Vec<[R; 3]> = directions.iter().map(|d| d.map(R::constant)).collect();
    for owner in 0..sites.atoms.len() {
        let rows: Vec<usize> = (0..out.len())
            .filter(|&c| sites.channels[c].0 == owner)
            .collect();
        if rows.is_empty() {
            continue;
        }
        let radius = sites.atoms[owner].compensation_radius;
        let (r, radial_weights) = radial_rule(radius, 0., SPHERE_RADIAL)?;
        let points = r.len() * directions.len();
        let _scratch = ctx.reserve(mandacaru_math::product(&[points, 8, 4])?)?;
        let center = Vector3::from(sites.atoms[owner].center);
        let at = |p: usize| {
            center + Vector3::from(directions[p % directions.len()]) * r[p / directions.len()]
        };
        let mut potential = vec![R::ZERO; points];
        let mut distance = vec![R::ZERO; points];
        for (other, species) in potentials.iter().enumerate() {
            let reach = reaches[other] + radius;
            let d0 = center - Vector3::from(sites.atoms[other].center);
            visit_lattice(
                &sites.lattice,
                reach + d0.norm(),
                false,
                4096,
                &mut |images| {
                    for image in images {
                        let shift = Vector3::from(*image);
                        if other == owner && shift.norm() < 1e-10 {
                            continue;
                        }
                        if (d0 - shift).norm() > reach {
                            continue;
                        }
                        let origin = Vector3::from(sites.atoms[other].center) + shift;
                        for (p, d) in distance.iter_mut().enumerate() {
                            *d = R::constant((at(p) - origin).norm());
                        }
                        let long = long_range_potential_in::<R>(species.charge, sigma, &distance);
                        for ((total, &d), l) in potential.iter_mut().zip(&distance).zip(long) {
                            *total += species.value_in::<R>(d) - l;
                        }
                    }
                    Ok(())
                },
            )?;
        }
        let nodes: Vec<R> = r.iter().map(|x| R::constant(*x)).collect();
        for row in rows {
            let (_, l, m) = sites.channels[row];
            let shape = shape_function(&nodes, R::constant(radius), l)?;
            let mut total = zero;
            let mut node = zero;
            for (p, &v) in potential.iter().enumerate() {
                let (i, j) = (p / directions.len(), p % directions.len());
                let weight =
                    R::constant(radial_weights[i]) * R::constant(angular_weights[j]) * shape[i];
                let term = angular::complex(l, m, rounded[j]) * (weight * v);
                if grouped {
                    node += term;
                    if j + 1 == directions.len() {
                        total += node;
                        node = zero;
                    }
                } else {
                    total += term;
                }
            }
            out[row] = total;
        }
    }
    Ok(out)
}

/// `linear[ch] = short_range[ch] - onsite[ch]`, the ion term the engine adds.
pub fn linear(
    ctx: &Context,
    sites: &Sites,
    potentials: &[LocalPotential],
) -> Result<Vec<Complex64>> {
    linear_in::<f64>(ctx, sites, potentials)
}

/// [`linear`] in the scalar `R`.
pub fn linear_in<R: PeriodicReal>(
    ctx: &Context,
    sites: &Sites,
    potentials: &[LocalPotential],
) -> Result<Vec<Complex<R>>> {
    let short = short_range_ion_compensation_in::<R>(ctx, sites, potentials)?;
    let onsite = onsite_ion_compensation_in::<R>(sites)?;
    Ok(short.iter().zip(onsite).map(|(s, o)| s - o).collect())
}
