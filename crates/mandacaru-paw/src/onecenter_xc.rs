//! The exact one-center semilocal exchange-correlation of a PAW sphere.
//!
//! A dataset stores the sphere's exchange-correlation linearized at the reference atom: a
//! potential block `V` per channel (`Channel::xc`) and a constant. The energy of the sphere is
//! `E_xc[n1(D) + n_c] - E_xc[n_c] - E_xc[n1~(D) + n~_c]`, with `n1(D)` and `n1~(D)` the
//! all-electron and smooth valence densities of the density matrix `D` of the projectors (the
//! partial waves `phi_a` and `phi~_a` times the real harmonics) and the frozen cores. This
//! module evaluates that energy and its derivative `V[D] = dE/dD` on the radial nodes of the
//! dataset inside the sphere times an angular quadrature, for any `D` (every `l`, `m`, every
//! pair of radial partial waves, any spin split).
//!
//! The functional is evaluated at the point on `n_sigma = phi^T D_sigma phi` and its gradient
//! `grad n_sigma = 2 sum_ab D_ab phi_b grad phi_a`, the partial waves' own radial derivative
//! and the harmonics' tangential gradient. The energy is a function of `D` on a fixed grid and
//! the potential is its exact derivative, so a finite difference of the energy in `D` returns
//! the potential to round-off.
use crate::{atom_terms::view, data::Species, invalid, pair_tables::layout};
use mandacaru_math::{angular, radial::gradient, Accumulator, Context, Real, Result};
use mandacaru_models::{
    functional,
    xc::{point_batch_as, Scalar},
    Semilocal,
};
use nalgebra::{DMatrix, Matrix3};

mod hessian;
mod pauli;
mod series;
pub use hessian::Hessian;
pub use pauli::{PauliEvaluation, PauliSeries, PauliTapes};
pub use series::OperatorSeries;

/// The Lebedev degree of the sphere quadrature of the exact exchange-correlation of every route
/// (17, 110 directions: 3e-9 Ha in the energy and 2e-7 Ha in the potential against degree 47 for
/// Cu, Ni and C, at 0.43 times the cost of degree 23, whose errors are 2e-10 and 1e-8).
pub const SPHERE_DEGREE: usize = 17;

/// The directions (`x`, `y`, `z` lists) and weights of an angular rule.
pub type AngularRule = ([Vec<f64>; 3], Vec<f64>);

/// The angular rule of the exact sphere xc of a crystal with the lattice `cell` (columns): `None`
/// when the Lebedev rule of [`SPHERE_DEGREE`] in the Cartesian frame, which the octahedral group
/// leaves invariant, is invariant under every point operation of the lattice (every operation a
/// signed permutation: cubic, tetragonal and orthorhombic cells along the axes), so those
/// crystals keep their rule exactly. Otherwise (a hexagonal or rhombohedral lattice, a cell turned
/// off the axes) the rule of the same degree invariant under the lattice's point group
/// ([`crate::local_split::invariant_angular_rule`]): the Cartesian Lebedev rule is not invariant
/// under a hexagonal `C3` about `c`, and a Bloch Hamiltonian then differed between the wave
/// vectors a `C3` relates (M of hcp Co: 7.7e-8 Ha at one grid, 3.8e-5 Ha at a finer one).
pub fn lattice_sphere_rule(ctx: &Context, cell: &Matrix3<f64>) -> Result<Option<AngularRule>> {
    let operations = mandacaru_math::reciprocal::lattice_rotations(ctx, cell)?;
    let signed_permutation = |g: &Matrix3<f64>| {
        (0..3).all(|i| {
            (0..3).all(|j| g[(i, j)].abs() < 1e-6 || (g[(i, j)].abs() - 1.).abs() < 1e-6)
                && (0..3).map(|j| g[(i, j)].abs()).sum::<f64>().round() == 1.
        })
    };
    if operations.iter().all(signed_permutation) {
        return Ok(None);
    }
    // Gauss-Legendre in `cos theta` times equal azimuths, exact to `SPHERE_DEGREE`; the azimuths
    // a multiple of 6 so that a hexagonal axis leaves the rule as it is.
    let polar = SPHERE_DEGREE.div_ceil(2) + usize::from(SPHERE_DEGREE % 2 == 0);
    let azimuthal = (SPHERE_DEGREE + 1).div_ceil(6) * 6;
    crate::local_split::invariant_angular_rule(polar, azimuthal, &operations).map(Some)
}

/// The radial nodes the sphere rule aims at: a dataset grid with more than this many nodes inside
/// the sphere is taken at every `inside / RADIAL_NODES`-th node, at most [`MAX_RADIAL_STRIDE`].
const RADIAL_NODES: usize = 160;
/// The largest radial stride (see [`RADIAL_NODES`]).
const MAX_RADIAL_STRIDE: usize = 4;

/// Why the exact sphere exchange-correlation does not cover `functional_name`, `None` when it
/// does: a meta-GGA, a hybrid and a functional with nonlocal correlation keep the dataset's
/// linearized term. The one place the routes (crystal, plane waves, molecule) ask.
pub fn linearization_reason(functional_name: &str) -> Result<Option<&'static str>> {
    let definition = functional(functional_name)?;
    Ok(if definition.requires_tau {
        Some("a meta-GGA")
    } else if definition.screened_exchange.is_some() {
        Some("a hybrid functional")
    } else if definition.nonlocal_b.is_some() {
        Some("a functional with nonlocal correlation")
    } else {
        None
    })
}

/// The functional whose exact sphere remainder a hybrid's sphere takes, `None` for a functional
/// that is not a PBE-based hybrid (`"hse06"` and `"pbe0"`: `"pbe"`). The grid functional of such a
/// hybrid is PBE with its exchange replaced by the hole model, less the exact-exchange share of the
/// short-range hole: the PBE part is the same function as the semilocal one, so its remainder
/// `E(D) - E(D0) - Tr[V(D0)(D - D0)]` is the semilocal one; the short-range and replacement parts
/// stay linear in the charge of the sphere (their spin dependence is the
/// [`crate::screened_polarization::Polarization`] remainder), so that a hybrid and its PBE parent
/// differ by the exchange terms only and not by the sphere's second-order PBE energy.
pub fn hybrid_pbe_base(functional_name: &str) -> Result<Option<&'static str>> {
    let definition = functional(functional_name)?;
    Ok(match (definition.screened_exchange, definition.semilocal) {
        (Some(_), Semilocal::Hse06 | Semilocal::Pbe0) if definition.nonlocal_b.is_none() => {
            Some("pbe")
        }
        _ => None,
    })
}

/// One side of the sphere (all-electron or smooth): the radial partial waves of every projector
/// and the spherical core density, with their radial derivatives, on the nodes inside the sphere.
struct Side<S> {
    radial: Vec<Vec<S>>,
    slope: Vec<Vec<S>>,
    core: Vec<S>,
    core_slope: Vec<S>,
}

/// The unitary `U` of angular momentum `l` that takes the complex harmonics (Condon-Shortley,
/// `m = -l..=l`) to the real ones the projector layout uses: `Y^real_m = sum_m' U[m, m'] Y_m'`.
/// A density `f^dagger D_c f` over complex harmonics is `f_real^dagger (U D_c U^dagger) f_real`
/// over the real ones.
pub fn real_from_complex(l: usize) -> Result<DMatrix<num_complex::Complex64>> {
    let (directions, weights) = crate::lebedev::octahedral_rule(47, &Matrix3::identity())
        .ok_or_else(|| invalid("no angular rule of degree 47"))?;
    let side = 2 * l + 1;
    let mut u = DMatrix::<num_complex::Complex64>::zeros(side, side);
    for (row, m) in (-(l as i32)..=l as i32).enumerate() {
        for (column, mm) in (-(l as i32)..=l as i32).enumerate() {
            let mut sum = num_complex::Complex64::default();
            for (j, w) in weights.iter().enumerate() {
                let point = [directions[0][j], directions[1][j], directions[2][j]];
                sum += angular::cartesian(l, m, point) * angular::complex(l, mm, point).conj() * *w;
            }
            u[(row, column)] = sum;
        }
    }
    Ok(u)
}

fn pick(v: &[f64], nodes: &[usize]) -> Vec<f64> {
    nodes.iter().map(|&k| v[k]).collect()
}

impl<S: Real + Scalar> Side<S> {
    /// The waves and the core at the `nodes` of `r`, with their derivatives taken on the whole
    /// grid.
    fn new(r: &[f64], nodes: &[usize], waves: &[&[f64]], core: &[f64]) -> Result<Self> {
        // The tables are read in float64 and rounded once to the scalar of the run.
        let narrow =
            |v: &[f64]| -> Vec<S> { v.iter().map(|x| <S as Real>::constant(*x)).collect() };
        let mut radial = Vec::new();
        let mut slope = Vec::new();
        for wave in waves {
            radial.push(narrow(&pick(wave, nodes)));
            slope.push(narrow(&pick(&gradient(r, wave)?, nodes)));
        }
        Ok(Self {
            radial,
            slope,
            core: narrow(&pick(core, nodes)),
            core_slope: narrow(&pick(&gradient(r, core)?, nodes)),
        })
    }
}

/// The sphere of one species, ready to evaluate its exchange-correlation at any density matrix.
pub struct SphereXc<S = f64> {
    kind: Semilocal,
    /// The functional's registry name (the noncollinear reduction is built from it).
    name: String,
    relativistic: bool,
    /// The radial nodes `r[..inside]`.
    r: Vec<S>,
    /// `r^2` times the trapezoid weight of each node.
    shell: Vec<S>,
    /// `l` of each projector, in the layout of [`crate::pair_tables::layout`] (channel, `m`,
    /// radial index).
    l: Vec<usize>,
    /// `Y_a(direction)` and its tangential gradient on the unit sphere, per direction.
    harmonic: Vec<Vec<S>>,
    tangent: Vec<Vec<[S; 3]>>,
    directions: Vec<[S; 3]>,
    weights: Vec<S>,
    sides: [Side<S>; 2],
}

/// The energy of a sphere and the potential `dE/dD` per spin.
pub struct Evaluation<S = f64> {
    /// `E[n1 + n_c] - E[n1~ + n~_c]` (the frozen core's own energy is a constant and is not in it).
    pub energy: S,
    /// One real symmetric matrix per spin channel of the density matrices given (`p x p`, in the
    /// projector layout); for one matrix, the derivative in the spin-summed `D`.
    pub potentials: Vec<DMatrix<S>>,
}

/// The radial pieces a sphere side is summed in: a fixed count, so that the sum does not depend on
/// the number of workers.
const NODE_PIECES: usize = 16;

impl<S: Real + Scalar> SphereXc<S> {
    /// The sphere of `species` for `functional` (`"lda"` or a GGA) on a Lebedev rule of the given
    /// degree (17, 23, 29 or 47, the smallest of them that reaches it).
    pub fn new(species: &Species, functional_name: &str, degree: usize) -> Result<Self> {
        Self::with_radial_stride(species, functional_name, degree, None)
    }

    /// [`Self::new`] with the radial stride given (`Some(1)`: every node of the dataset's grid),
    /// `None` for the rule the crystal runs.
    pub fn with_radial_stride(
        species: &Species,
        functional_name: &str,
        degree: usize,
        stride: Option<usize>,
    ) -> Result<Self> {
        Self::with_rule(species, functional_name, degree, stride, None)
    }

    /// [`Self::with_radial_stride`] on the angular `rule` given (directions and weights summing to
    /// `4 pi`: [`lattice_sphere_rule`] for a crystal), the Lebedev rule of `degree` in the
    /// Cartesian frame when `None`.
    pub fn with_rule(
        species: &Species,
        functional_name: &str,
        degree: usize,
        stride: Option<usize>,
        rule: Option<&AngularRule>,
    ) -> Result<Self> {
        let kind = functional(functional_name)?.semilocal;
        if kind.meta() {
            return Err(invalid(
                "the exact sphere exchange-correlation of a meta-GGA is not built yet",
            ));
        }
        let (directions, weights) = match rule {
            Some(rule) => rule.clone(),
            None => crate::lebedev::octahedral_rule(degree, &Matrix3::identity())
                .ok_or_else(|| invalid("no angular rule reaches that degree"))?,
        };
        let directions: Vec<[f64; 3]> = (0..weights.len())
            .map(|j| [directions[0][j], directions[1][j], directions[2][j]])
            .collect();
        let narrow3 = |u: [f64; 3]| {
            [
                <S as Real>::constant(u[0]),
                <S as Real>::constant(u[1]),
                <S as Real>::constant(u[2]),
            ]
        };
        let species_view = view(species);
        let projectors = layout(&species_view);
        let r_all = species.ionic.knots.as_slice();
        let inside = species.xc_reference.inside;
        // The radial nodes: every `stride`-th node of the dataset's uniform grid (and its last
        // one), under the trapezoid rule. What the crystal takes from this evaluator is the
        // remainder `E(D) - E(D0) - Tr[V(D0)(D - D0)]`, with `V(D0)` of the same rule: second
        // order in `D - D0`, so the coarser rule changes it by its second-order error only
        // (against every node: 2e-9 Ha in the energy and 7e-8 in the potential for Cu, 2e-8 and
        // 8e-8 for Fe, 3e-10 and 2e-8 for Au at stride 4).
        let stride = stride
            .unwrap_or_else(|| (inside / RADIAL_NODES).clamp(1, MAX_RADIAL_STRIDE))
            .max(1);
        let mut nodes: Vec<usize> = (0..inside).step_by(stride).collect();
        if nodes.last() != Some(&(inside - 1)) {
            nodes.push(inside - 1);
        }
        let r: Vec<f64> = nodes.iter().map(|&k| r_all[k]).collect();
        let mut shell = vec![0.; nodes.len()];
        for (k, pair) in r.windows(2).enumerate() {
            let half = 0.5 * (pair[1] - pair[0]);
            shell[k] += half;
            shell[k + 1] += half;
        }
        for (w, x) in shell.iter_mut().zip(&r) {
            *w *= x * x;
        }
        let harmonic = directions
            .iter()
            .map(|u| {
                projectors
                    .iter()
                    .map(|p| <S as Real>::constant(angular::cartesian(p.l, p.m, *u)))
                    .collect()
            })
            .collect();
        let tangent = directions
            .iter()
            .map(|u| {
                projectors
                    .iter()
                    .map(|p| narrow3(angular::cartesian_gradient(p.l, p.m, *u)))
                    .collect()
            })
            .collect();
        let zeros = vec![0.; r_all.len()];
        let all_core = species.core_density.as_deref().unwrap_or(&zeros);
        let smooth_core = species.xc_core.values.as_slice();
        let channels = &species.channels;
        let waves = |ae: bool| -> Vec<&[f64]> {
            projectors
                .iter()
                .map(|p| {
                    let channel = &channels[p.channel];
                    let set = if ae { &channel.ae } else { &channel.ps };
                    set[p.radial].as_slice()
                })
                .collect()
        };
        let ae = Side::new(r_all, &nodes, &waves(true), all_core)?;
        let ps = Side::new(r_all, &nodes, &waves(false), smooth_core)?;
        Ok(Self {
            kind,
            name: functional_name.to_string(),
            relativistic: species.relativistic_exchange,
            r: r.iter().map(|x| <S as Real>::constant(*x)).collect(),
            shell: shell.iter().map(|x| <S as Real>::constant(*x)).collect(),
            l: projectors.iter().map(|p| p.l).collect(),
            harmonic,
            tangent,
            directions: directions.iter().map(|u| narrow3(*u)).collect(),
            weights: weights.iter().map(|w| <S as Real>::constant(*w)).collect(),
            sides: [ae, ps],
        })
    }

    /// The number of projectors of the species.
    pub fn projectors(&self) -> usize {
        self.l.len()
    }

    /// `E[D]` and `dE/dD`: `d` is one real symmetric matrix per spin channel (`p x p`, in the
    /// projector layout); a single matrix is the spin-summed density of an unpolarized sphere.
    pub fn evaluate(&self, ctx: &Context, d: &[DMatrix<S>]) -> Result<Evaluation<S>> {
        let p = self.projectors();
        if d.is_empty() || d.len() > 2 || d.iter().any(|m| m.shape() != (p, p)) {
            return Err(invalid(
                "a sphere density matrix is p x p, one per spin channel",
            ));
        }
        let half = <S as Real>::constant(0.5);
        let split: Vec<DMatrix<S>> = if d.len() == 1 {
            vec![d[0].map(|x| half * x); 2]
        } else {
            d.to_vec()
        };
        let mut energy = S::ZERO;
        let mut potentials = vec![DMatrix::<S>::zeros(p, p); 2];
        for (side, sign) in self.sides.iter().zip([S::ONE, -S::ONE]) {
            let (e, v) = self.side(ctx, side, &split, d.len() == 1)?;
            energy += sign * e;
            for s in 0..2 {
                potentials[s] += v[s].map(|x| sign * x);
            }
        }
        let potentials = if d.len() == 1 {
            vec![(&potentials[0] + &potentials[1]).map(|x| half * x)]
        } else {
            potentials
        };
        Ok(Evaluation { energy, potentials })
    }

    /// One side of the sphere: the radial nodes cut into [`NODE_PIECES`] contiguous pieces, the
    /// partial energies and potentials of which are added in piece order, so that the result is
    /// the same at any number of workers.
    fn side(
        &self,
        ctx: &Context,
        side: &Side<S>,
        d: &[DMatrix<S>],
        equal: bool,
    ) -> Result<(S, Vec<DMatrix<S>>)> {
        let p = self.projectors();
        let nodes = self.r.len();
        let width = nodes.div_ceil(NODE_PIECES).max(1);
        let pieces = ctx.run(|| {
            mandacaru_kernels::runtime::region(|scope| {
                for start in (0..nodes).step_by(width) {
                    let range = start..(start + width).min(nodes);
                    scope.spawn(move || self.nodes(ctx, side, d, equal, range));
                }
            })
        });
        // Compensated at float32, the bits of `+=` at float64.
        let mut energy = Accumulator::new(S::ZERO);
        let mut potentials = vec![DMatrix::<S>::zeros(p, p); 2];
        for piece in pieces {
            let (e, v) = piece?;
            energy.add(e);
            for (total, part) in potentials.iter_mut().zip(&v) {
                *total += part;
            }
        }
        Ok((energy.total(), potentials))
    }

    fn nodes(
        &self,
        ctx: &Context,
        side: &Side<S>,
        d: &[DMatrix<S>],
        equal: bool,
        range: std::ops::Range<usize>,
    ) -> Result<(S, Vec<DMatrix<S>>)> {
        let p = self.projectors();
        let n = self.directions.len();
        let gga = self.kind.gradient();
        let (zero, half, two) = (
            S::ZERO,
            <S as Real>::constant(0.5),
            <S as Real>::constant(2.),
        );
        // The energy over the sphere's nodes and directions: compensated at float32, the bits of
        // `+=` at float64.
        let mut energy = Accumulator::new(zero);
        let mut potentials = vec![DMatrix::<S>::zeros(p, p); 2];
        let mut phi = DMatrix::<S>::zeros(n, p);
        let mut grad = [
            DMatrix::<S>::zeros(n, p),
            DMatrix::<S>::zeros(n, p),
            DMatrix::<S>::zeros(n, p),
        ];
        for k in range {
            let radius = self.r[k];
            if self.shell[k] == zero {
                continue;
            }
            for j in 0..n {
                let u = self.directions[j];
                for a in 0..p {
                    let y = self.harmonic[j][a];
                    let value = side.radial[a][k];
                    phi[(j, a)] = value * y;
                    let (radial_slope, over_r) = (side.slope[a][k] * y, value / radius);
                    for c in 0..3 {
                        grad[c][(j, a)] = radial_slope * u[c] + over_r * self.tangent[j][a][c];
                    }
                }
            }
            // Densities and gradients of each spin at the directions of this node. Equal
            // channels (an unpolarized sphere split in two halves) are formed once.
            let mut density = [vec![zero; n], vec![zero; n]];
            let mut slope = [vec![[zero; 3]; n], vec![[zero; 3]; n]];
            let formed = if equal { 1 } else { 2 };
            for s in 0..formed {
                let m = &phi * &d[s];
                for j in 0..n {
                    let mut value = zero;
                    let mut vector = [zero; 3];
                    for a in 0..p {
                        let weight = m[(j, a)];
                        value += weight * phi[(j, a)];
                        for c in 0..3 {
                            vector[c] += two * weight * grad[c][(j, a)];
                        }
                    }
                    density[s][j] = value + half * side.core[k];
                    for c in 0..3 {
                        slope[s][j][c] =
                            vector[c] + half * side.core_slope[k] * self.directions[j][c];
                    }
                }
            }
            if equal {
                density[1] = density[0].clone();
                slope[1] = slope[0].clone();
            }
            let mut values = Vec::with_capacity(7 * n);
            let mut clamped = [vec![false; n], vec![false; n]];
            for j in 0..n {
                let (mut up, mut down) = (density[0][j], density[1][j]);
                for (s, v) in [(0, &mut up), (1, &mut down)] {
                    if *v < zero {
                        *v = zero;
                        clamped[s][j] = true;
                    }
                }
                let dot = |a: [S; 3], b: [S; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                let (gu, gd) = (slope[0][j], slope[1][j]);
                let (suu, sud, sdd) = if gga {
                    (dot(gu, gu), dot(gu, gd), dot(gd, gd))
                } else {
                    (zero, zero, zero)
                };
                values.extend_from_slice(&[up, down, suu, sud, sdd, zero, zero]);
            }
            let out = point_batch_as(ctx, self.kind, &values, self.relativistic)?;
            let out = out.as_slice();
            let mut weight_n = [vec![zero; n], vec![zero; n]];
            let mut field = [DMatrix::<S>::zeros(n, p), DMatrix::<S>::zeros(n, p)];
            for j in 0..n {
                let w = self.weights[j] * self.shell[k];
                let row = &out[8 * j..8 * j + 8];
                energy.add(w * row[0]);
                for s in 0..2 {
                    if clamped[s][j] {
                        continue;
                    }
                    weight_n[s][j] = w * row[1 + s];
                    if gga {
                        // d e / d grad n_s = 2 e_ss grad n_s + e_ud grad n_other.
                        let own = [3, 5][s];
                        let other = slope[1 - s][j];
                        let mut vector = [zero; 3];
                        for c in 0..3 {
                            vector[c] = two * row[own] * slope[s][j][c] + row[4] * other[c];
                        }
                        for a in 0..p {
                            let mut value = zero;
                            for c in 0..3 {
                                value += vector[c] * grad[c][(j, a)];
                            }
                            field[s][(j, a)] = w * value;
                        }
                    }
                }
            }
            for s in 0..formed {
                let mut scaled = phi.clone();
                for j in 0..n {
                    for a in 0..p {
                        scaled[(j, a)] *= weight_n[s][j];
                    }
                }
                let mut v = phi.transpose() * scaled;
                if gga {
                    let cross = phi.transpose() * &field[s];
                    v += &cross + cross.transpose();
                }
                potentials[s] += v;
            }
        }
        if equal {
            potentials[1] = potentials[0].clone();
        }
        Ok((energy.total(), potentials))
    }
}
