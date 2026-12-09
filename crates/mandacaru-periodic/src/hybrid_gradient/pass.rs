//! The one pass over (spin, target k, source q, occupied state) that accumulates every explicit
//! term. Per state the weighted pair rows `W` (`rows x N`, exactly the rows `target_matrix`
//! builds) and `V = D W` give `E = scale sum_i W_i . conj(V_i)`, and a tangent `W'` of the rows
//! gives `dE = scale 2 Re sum_i W'_i . conj(V_i)`, with `scale = -(a/2) mult w_k`.
//!
//! The compensation tangents are carried by `Phi[i,a] = sum_at omega T_a conj(V_i)`: with the
//! shape slopes `dT` it gives the phase term, with `T` the response `Z` of the projections.
//!
//! A spinor crystal has `rows = 2m`, row `i = sigma m + mu`, `D_spin = D` (occupation 1,
//! `mult = 1`) and the same algebra. What the second component changes: a bra row `(sigma, mu)`
//! belongs to the owner of the function `mu` (`owner[i % m]`); the state moved by atom `X` is one
//! function per component; the projections `C(k)` act identically on both components, so the
//! response `Z` stays `p x m` and sums the two components (`dC` is spin diagonal).
use super::{Component, Matrix, Motion};
use crate::real::PeriodicReal;
use crate::{
    screened_augmentation::Augmentation, screened_exchange::kernel_weights,
    screened_exchange::occupied_states, screened_exchange::periodic_part,
    screened_exchange::read_samples, screened_exchange::weighted_pairs,
    screened_exchange::ExxDivTreatment, screened_exchange::OccupiedStates,
    screened_exchange::PairInputs, screened_exchange::Part, screened_exchange::Screening, star,
    star::Reduction, Crystal, KPoint,
};
use mandacaru_math::{
    archive::Scalar, fft::Fft3, storage::MatrixSource, Buffer, Level, Real, Result,
};
use num_complex::Complex;

pub(super) struct Pass<R: Real = f64> {
    pub energy: R,
    /// One entry per spin component of the rows (one, or two for a spinor): the terms that the
    /// rows of that component contribute. Their sum is the term.
    pub components: Vec<Component<R>>,
}

/// What is fixed while one target point is swept against the sources.
struct Target<'a, R: Real> {
    point: &'a KPoint<R>,
    /// `D_spin(k)`.
    d: Matrix<R>,
    scale: R,
    /// `z` index of this point.
    at: usize,
    u: Buffer<Complex<R>>,
    /// Periodic parts of the center derivatives of its basis.
    du: Option<[Buffer<Complex<R>>; 3]>,
}

/// One addition to the [`Pass`], recorded by a state and replayed in the order of the serial
/// sweep: an entry can receive several additions from one state (the channels of an atom, the
/// rows it owns, the target and the source part of `Z` when `q = k`), so a state's share is the
/// list of its additions, not their sum.
enum Add<R: Real> {
    Energy(R),
    Phase {
        component: usize,
        atom: usize,
        axis: usize,
        value: R,
    },
    Bra {
        component: usize,
        atom: usize,
        axis: usize,
        value: R,
    },
    Ket {
        component: usize,
        atom: usize,
        axis: usize,
        value: R,
    },
    /// `compensation[at] += matrix` (`p x m`), every entry once.
    Compensation {
        component: usize,
        at: usize,
        matrix: Matrix<R>,
    },
}

fn apply<R: Real>(out: &mut Pass<R>, adds: Vec<Add<R>>)
where
    Complex<R>: Scalar,
{
    for add in adds {
        match add {
            Add::Energy(value) => out.energy += value,
            Add::Phase {
                component,
                atom,
                axis,
                value,
            } => out.components[component].phase[atom][axis] += value,
            Add::Bra {
                component,
                atom,
                axis,
                value,
            } => out.components[component].bra[atom][axis] += value,
            Add::Ket {
                component,
                atom,
                axis,
                value,
            } => out.components[component].ket[atom][axis] += value,
            Add::Compensation {
                component,
                at,
                matrix,
            } => out.components[component].compensation[at] += matrix,
        }
    }
}

/// What a state lane keeps from one state to the next: its transform and pair row, made on the
/// lane's own thread the first time (so the transform takes the lane's share of the workers).
struct StateLane<R: Real> {
    fft: Option<Fft3<R>>,
    pair: Option<Buffer<Complex<R>>>,
}

impl<R: Real> Default for StateLane<R> {
    fn default() -> Self {
        Self {
            fft: None,
            pair: None,
        }
    }
}

/// Spin components of a state's wave function: 2 for a spinor, 1 otherwise.
fn components<R: Real>(c: &Crystal<R>) -> usize {
    if c.spinor {
        2
    } else {
        1
    }
}

fn slopes<R: PeriodicReal>(
    c: &Crystal<R>,
    motion: &dyn Motion<R>,
    k: usize,
) -> Result<[Buffer<Complex<R>>; 3]>
where
    Complex<R>: Scalar,
{
    let derivative = motion.center_derivative(c, k)?;
    let n = c.grid.index.points();
    let mut out = [
        c.context.allocate::<Complex<R>>(c.m * n)?,
        c.context.allocate::<Complex<R>>(c.m * n)?,
        c.context.allocate::<Complex<R>>(c.m * n)?,
    ];
    for (to, from) in out.iter_mut().zip(&derivative) {
        if from.as_slice().len() != c.m * n {
            return Err(crate::invalid(
                "a center derivative must hold m x N samples",
            ));
        }
        periodic_part(c, c.points[k].k, from.as_slice(), to.as_mut_slice());
    }
    Ok(out)
}

/// `Phi[i, a] = sum_at kernel[at] shapes[a, at] conj(v[i, at])`, `m x channels`.
fn response_of<R: Real>(
    v: &[Complex<R>],
    kernel: &[R],
    shapes: &[Complex<R>],
    m: usize,
    channels: usize,
) -> Matrix<R> {
    let n = kernel.len();
    Matrix::from_fn(m, channels, |i, a| {
        let (v, s) = (&v[i * n..(i + 1) * n], &shapes[a * n..(a + 1) * n]);
        complex_sum((0..n).map(|at| (s[at] * v[at].conj()).scale(kernel[at])))
    })
}

/// The sum of `values` from zero, as `Iterator::sum` of complex numbers adds them.
fn complex_sum<R: Real>(values: impl Iterator<Item = Complex<R>>) -> Complex<R> {
    values.fold(Complex::new(R::ZERO, R::ZERO), |sum, x| sum + x)
}

/// `sum_{i, at} w[i, at] conj(v[i, at])` per row `i`.
fn rows_dot<'a, R: Real>(
    w: &'a [Complex<R>],
    v: &'a [Complex<R>],
    n: usize,
) -> impl Iterator<Item = Complex<R>> + 'a {
    w.chunks(n)
        .zip(v.chunks(n))
        .map(|(a, b)| complex_sum(a.iter().zip(b).map(|(x, y)| x * y.conj())))
}

/// What the pass shares with every state of every target.
struct Sweep<'a, R: Real> {
    c: &'a Crystal<R>,
    aug: &'a Augmentation<'a, R>,
    motion: Option<&'a dyn Motion<R>>,
    channel_owner: Vec<usize>,
    /// The rotation of the states of a mesh reduced by space-group operations, `None` on a whole or
    /// time-reversal-halved mesh. The sources are then the images of the listed points: what a
    /// source moves with is differentiated at the listed point and carried through its rotation
    /// (the atoms keep the listed point's labels: the engine averages the terms over the group,
    /// which maps the image's atom onto them).
    reduction: Option<Reduction>,
}

pub(super) fn run<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    matrices: &[M],
    screening: Screening,
    exxdiv: ExxDivTreatment,
    aug: &Augmentation<'_, R>,
    motion: Option<&dyn Motion<R>>,
) -> Result<Pass<R>>
where
    Complex<R>: Scalar,
{
    let (nk, n) = (c.points.len(), c.grid.index.points());
    let atoms = aug.sites().atoms.len();
    // The matrices this pass keeps outside the `Context`'s buffers: `Z` per (spin, k), the scaled
    // density matrix of the target and the per-state response blocks (`rows x channels`, `p x
    // channels`, a few of each).
    let rows = components(c) * c.m;
    let channels = aug.sites().channels.len();
    let _held = c.context.reserve(mandacaru_math::product(&[
        16,
        components(c) * c.spins * nk * c.p * c.m
            + rows * rows
            + 6 * (rows + c.p) * channels
            + 4 * c.p,
    ])?)?;
    // A restricted scalar crystal carries half of the density per spin and counts it twice; a
    // spinor (one channel, occupation 1 per state) and an unrestricted crystal do neither.
    let (spin_scale, mult) = if c.spins == 1 && !c.spinor {
        (0.5, 2.0)
    } else {
        (1.0, 1.0)
    };
    let sweep = Sweep {
        c,
        aug,
        motion,
        channel_owner: aug.sites().channels.iter().map(|ch| ch.0).collect(),
        reduction: star::reduced(c).then(|| Reduction::new(c)).transpose()?,
    };
    let mut out = Pass {
        energy: R::ZERO,
        components: (0..components(c))
            .map(|_| Component {
                phase: vec![[R::ZERO; 3]; atoms],
                bra: vec![[R::ZERO; 3]; atoms],
                ket: vec![[R::ZERO; 3]; atoms],
                compensation: vec![Matrix::<R>::zeros(c.p, c.m); c.spins * nk],
            })
            .collect(),
    };
    // The target points run on the `kpts` lanes, the states of a source on the target's `bands`
    // lanes; each state records its additions, replayed in the order of the serial sweep (spin,
    // target, source, state). A window of `kpts` targets is held at a time.
    let ctx = &c.context;
    let k_lanes = ctx.lanes(Level::Kpts, nk);
    let b_lanes = ctx.lanes(Level::Bands, usize::MAX);
    let lane_bytes = mandacaru_math::product(&[5 * rows + 1, n, 16])?
        .checked_add(mandacaru_math::product(&[
            *c.grid.index.shape().iter().max().unwrap_or(&1),
            4096,
        ])?)
        .ok_or(mandacaru_math::Error::Overflow)?;
    ctx.check_lanes(Level::Bands, b_lanes, lane_bytes)?;
    let k_lanes = ctx.fit_lanes(
        Level::Kpts,
        k_lanes,
        mandacaru_math::product(&[4 * c.m + c.m * c.m, n, 16])?
            .checked_add(mandacaru_math::product(&[b_lanes, lane_bytes])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut targets: Vec<Vec<StateLane<R>>> = (0..k_lanes)
        .map(|_| (0..b_lanes).map(|_| StateLane::default()).collect())
        .collect();
    // A spinor has one channel (`spins = 1`) whose matrices are `2m x 2m`.
    for s in 0..c.spins {
        let occupied = occupied_states(c, matrices, s, spin_scale, Some((aug, Part::Both)))?;
        for first in (0..nk).step_by(k_lanes.max(1)) {
            let count = k_lanes.max(1).min(nk - first);
            let window = ctx.map_tasks(Level::Kpts, &mut targets[..count], count, |lanes, i| {
                let k = first + i;
                let point = &c.points[k];
                let d = matrices[s * nk + k].matrix(&c.context)?;
                let mut u = c.context.allocate::<Complex<R>>(c.m * n)?;
                periodic_part(
                    c,
                    point.k,
                    read_samples(c, &point.psi)?.as_slice(),
                    u.as_mut_slice(),
                );
                let target = Target {
                    point,
                    d: &*d * Complex::new(R::constant(spin_scale), R::ZERO),
                    scale: R::constant(-0.5 * screening.fraction)
                        * R::constant(mult)
                        * point.weight,
                    at: s * nk + k,
                    u,
                    du: motion.map(|mo| slopes(c, mo, k)).transpose()?,
                };
                let mut adds = Vec::new();
                for source in &occupied {
                    if !source.wavefunctions.is_empty() {
                        sweep.source(
                            lanes,
                            &target,
                            (s * nk + source.point, source),
                            (screening, exxdiv),
                            &mut adds,
                        )?;
                    }
                }
                Ok(adds)
            })?;
            for adds in window {
                apply(&mut out, adds);
            }
        }
    }
    Ok(out)
}

impl<R: PeriodicReal> Sweep<'_, R>
where
    Complex<R>: Scalar,
{
    fn source(
        &self,
        lanes: &mut [StateLane<R>],
        t: &Target<R>,
        (z_source, source): (usize, &OccupiedStates<R>),
        (screening, exxdiv): (Screening, ExxDivTreatment),
        adds: &mut Vec<Add<R>>,
    ) -> Result<()> {
        let c = self.c;
        let k_diff = std::array::from_fn(|a| source.k[a] - t.point.k[a]);
        let kernel = kernel_weights(c, k_diff, source.weight, screening.omega, exxdiv)?;
        let shapes = self.aug.pair_shapes(c, k_diff)?;
        let dshapes = [
            self.aug.pair_shape_slopes(c, k_diff, 0)?,
            self.aug.pair_shape_slopes(c, k_diff, 1)?,
            self.aug.pair_shape_slopes(c, k_diff, 2)?,
        ];
        // The functions of a time-reversal partner are the conjugates of the listed point's, and
        // so are their center derivatives.
        let mut du_source = self
            .motion
            .map(|mo| slopes(c, mo, source.point))
            .transpose()?;
        if source.partner {
            for slope in du_source.iter_mut().flatten() {
                slope.as_mut_slice().iter_mut().for_each(|v| *v = v.conj());
            }
        }
        let states = source.wavefunctions.len();
        let window = lanes.len().max(1);
        for first in (0..states).step_by(window) {
            let count = window.min(states - first);
            let shares =
                c.context
                    .map_tasks(Level::Bands, &mut lanes[..count], count, |lane, offset| {
                        self.state(
                            lane,
                            t,
                            (z_source, source, first + offset),
                            (kernel.as_slice(), shapes.as_slice(), &dshapes),
                            du_source.as_ref(),
                        )
                    })?;
            for share in shares {
                adds.extend(share);
            }
        }
        Ok(())
    }

    /// The additions of one occupied state against the target.
    fn state(
        &self,
        lane: &mut StateLane<R>,
        t: &Target<R>,
        (z_source, source, state): (usize, &OccupiedStates<R>, usize),
        (kernel, shapes, dshapes): (&[R], &[Complex<R>], &[Buffer<Complex<R>>; 3]),
        du_source: Option<&[Buffer<Complex<R>>; 3]>,
    ) -> Result<Vec<Add<R>>> {
        let c = self.c;
        if lane.fft.is_none() {
            lane.fft = Some(Fft3::new(&c.context, c.grid.index.shape())?);
        }
        if lane.pair.is_none() {
            lane.pair = Some(c.context.allocate::<Complex<R>>(c.grid.index.points())?);
        }
        let (Some(fft), Some(pair)) = (lane.fft.as_mut(), lane.pair.as_mut()) else {
            unreachable!()
        };
        let mut adds = Vec::new();
        let psi = &source.wavefunctions[state];
        let moments = self.aug.moments(c, t.point, &source.projected[state]);
        let n = c.grid.index.points();
        let rows = components(c) * c.m;
        debug_assert_eq!(moments.nrows(), rows);
        let mut w = c.context.allocate::<Complex<R>>(rows * n)?;
        let input = PairInputs {
            u_k: t.u.as_slice(),
            psi,
            moments: Some(&moments),
            shapes: Some(shapes),
            kernel,
            part: Part::Both,
        };
        weighted_pairs(c, fft, pair, &input, w.as_mut_slice())?;
        // V = D W
        let mut v = c.context.allocate::<Complex<R>>(rows * n)?;
        for i in 0..rows {
            for j in 0..rows {
                let dij = t.d[(i, j)];
                for at in 0..n {
                    v.as_mut_slice()[i * n + at] += dij * w.as_slice()[j * n + at];
                }
            }
        }
        adds.push(Add::Energy(
            t.scale
                * crate::gradient::ordered_sum(
                    rows_dot(w.as_slice(), v.as_slice(), n).map(|x| x.re),
                ),
        ));
        let args = State {
            t,
            z_source,
            source,
            state,
            kernel,
            shapes,
            dshapes,
            v: v.as_slice(),
            psi,
        };
        self.compensation(&args, &moments, &mut adds)?;
        if let Some(du_source) = du_source {
            self.functions(fft, pair, &args, du_source, &mut adds)?;
        }
        Ok(adds)
    }

    /// The phase of the shapes and the response `Z` of the projections. The rows of `moments` and
    /// of `V` run over `(component, mu)`; `Z` sums the components.
    fn compensation(
        &self,
        a: &State<R>,
        moments: &Matrix<R>,
        adds: &mut Vec<Add<R>>,
    ) -> Result<()> {
        let (c, t) = (self.c, a.t);
        let (m, p, channels) = (c.m, c.p, self.channel_owner.len());
        let rows = moments.nrows();
        let phi = response_of(a.v, a.kernel, a.shapes, rows, channels);
        for axis in 0..3 {
            let phi_axis = response_of(a.v, a.kernel, a.dshapes[axis].as_slice(), rows, channels);
            for (channel, &atom) in self.channel_owner.iter().enumerate() {
                for component in 0..rows / m {
                    let sum: Complex<R> = (component * m..(component + 1) * m)
                        .map(|i| moments[(i, channel)] * phi_axis[(i, channel)])
                        .sum();
                    adds.push(Add::Phase {
                        component,
                        atom,
                        axis,
                        value: R::constant(2.0) * t.scale * sum.re,
                    });
                }
            }
        }
        let scale = Complex::new(t.scale, R::ZERO);
        let projected = &a.source.projected[a.state];
        let coefficients = &a.source.coefficients[a.state];
        // The responses of an image's projections, per component (the source part of an image is
        // formed from all of them at once, below).
        let mut gammas: Vec<Vec<Complex<R>>> = Vec::new();
        for component in 0..rows / m {
            // The component's rows of `Phi` (`m x channels`) and its projections `a_{n, sigma}`.
            let phi = phi.rows(component * m, m).into_owned();
            // b_a = B_a a_n, as `Augmentation::moments` forms it.
            let mut b = Matrix::<R>::zeros(p, channels);
            for channel in 0..channels {
                let block = &c.blocks.as_slice()[channel * p * p..(channel + 1) * p * p];
                for j in 0..p {
                    b[(j, channel)] = (0..p)
                        .map(|i| block[j * p + i] * projected[component * p + i])
                        .sum();
                }
            }
            adds.push(Add::Compensation {
                component,
                at: t.at,
                matrix: (&b * phi.transpose()) * scale,
            });
            // Gamma[p'] = sum_{a, p} (Phi^T C)[a, p] B_a[p, p']
            let weighted = phi.transpose() * &t.point.projections;
            let mut gamma = vec![Complex::<R>::default(); p];
            for channel in 0..channels {
                let block = &c.blocks.as_slice()[channel * p * p..(channel + 1) * p * p];
                for (pp, g) in gamma.iter_mut().enumerate() {
                    *g += (0..p)
                        .map(|j| weighted[(channel, j)] * block[j * p + pp])
                        .sum::<Complex<R>>();
                }
            }
            // The source part of both components lands in the same `p x m` matrix: every entry
            // once per state, as one addition of the whole matrix. The projections of an image of
            // a reduced mesh's listed point are `a' = M a` (`Pi conj(M a)` when time reversed): the
            // response `gamma` to `a'` is pulled back to the listed point's `a` first, then the
            // listed point's coefficients give `Z` as for a plain source. A partner's projections are
            // `a'_t = sign sum_nu C(q)[nu, s] c'_nu` (`(t, s, sign)` the reversal of the
            // projectors, `c'` its coefficients over the conjugated functions): linear in `C(q)`,
            // not in its conjugate.
            if a.source.rotation.is_some() {
                gammas.push(gamma);
                continue;
            }
            let mut source = Matrix::<R>::zeros(p, m);
            if a.source.partner {
                let map = self.aug.reversal().ok_or_else(|| {
                    crate::invalid(
                        "a time-reversal partner needs the time reversal of the projectors",
                    )
                })?;
                for nu in 0..m {
                    let coefficient = coefficients[component * m + nu];
                    for &(target, from, sign) in map {
                        source[(from, nu)] =
                            gamma[target] * coefficient * (R::constant(sign) * t.scale);
                    }
                }
            } else {
                for nu in 0..m {
                    let coefficient = coefficients[component * m + nu];
                    for (pp, g) in gamma.iter().enumerate() {
                        source[(pp, nu)] = (coefficient * g).conj() * scale;
                    }
                }
            }
            adds.push(Add::Compensation {
                component,
                at: a.z_source,
                matrix: source,
            });
        }
        // An image of a listed point of a reduced mesh has the projections `a' = (U x M) a` (and
        // `Pi conj(...)` when time reversed): the response to them is pulled back to the listed
        // point's `a`, and the listed point's coefficients give `Z` as for a plain source.
        if let (Some(image), Some(reduction)) =
            (a.source.rotation.as_ref(), self.reduction.as_ref())
        {
            let flat: Vec<Complex<R>> = gammas.into_iter().flatten().collect();
            let back = reduction.pull_back(
                c,
                self.aug.reversal(),
                c.points[a.source.point].k,
                image,
                &flat,
            )?;
            for component in 0..rows / m {
                let mut source = Matrix::<R>::zeros(p, m);
                for nu in 0..m {
                    let coefficient = coefficients[component * m + nu];
                    for pp in 0..p {
                        source[(pp, nu)] = (coefficient * back[component * p + pp]).conj() * scale;
                    }
                }
                adds.push(Add::Compensation {
                    component,
                    at: a.z_source,
                    matrix: source,
                });
            }
        }
        Ok(())
    }

    /// The basis functions of the grid pair moving with their atoms: the bra functions (rows of
    /// the target basis, `owner[i % m]` for the row `(component, mu)`) and the ket (the state's
    /// own functions, one moved function per component), each explicitly.
    fn functions(
        &self,
        fft: &mut Fft3<R>,
        pair: &mut Buffer<Complex<R>>,
        a: &State<R>,
        du_source: &[Buffer<Complex<R>>; 3],
        adds: &mut Vec<Add<R>>,
    ) -> Result<()> {
        let (c, t) = (self.c, a.t);
        let (m, n) = (c.m, c.grid.index.points());
        let owner = self.motion.map(|mo| mo.owner()).unwrap_or(&[]);
        let du =
            t.du.as_ref()
                .ok_or_else(|| crate::invalid("missing orbital derivative buffers"))?;
        let coefficients = &a.source.coefficients[a.state];
        let components = components(c);
        let atoms = self.aug.sites().atoms.len();
        let mut rows = c.context.allocate::<Complex<R>>(components * m * n)?;
        for axis in 0..3 {
            let bra = PairInputs {
                u_k: du[axis].as_slice(),
                psi: a.psi,
                moments: None,
                shapes: None,
                kernel: a.kernel,
                part: Part::Pseudo,
            };
            weighted_pairs(c, fft, pair, &bra, rows.as_mut_slice())?;
            let dots: Vec<Complex<R>> = rows_dot(rows.as_slice(), a.v, n).collect();
            for (i, dot) in dots.iter().enumerate() {
                adds.push(Add::Bra {
                    component: i / m,
                    atom: owner[i % m],
                    axis,
                    value: R::constant(2.0) * t.scale * dot.re,
                });
            }
            for atom in 0..atoms {
                if !owner.contains(&atom) {
                    continue;
                }
                let mut moved = Vec::with_capacity(components);
                for component in 0..components {
                    let mut buffer = c.context.allocate::<Complex<R>>(n)?;
                    for mu in (0..m).filter(|&mu| owner[mu] == atom) {
                        let coefficient = coefficients[component * m + mu];
                        let row = &du_source[axis].as_slice()[mu * n..(mu + 1) * n];
                        for (x, y) in buffer.as_mut_slice().iter_mut().zip(row) {
                            *x += coefficient * y;
                        }
                    }
                    moved.push(buffer);
                }
                // An image's functions are those of its listed point, moved with it: rotate the
                // components together (the SU(2) factor mixes them).
                if let (Some(image), Some(reduction)) =
                    (a.source.rotation.as_ref(), self.reduction.as_ref())
                {
                    let input: Vec<&[Complex<R>]> = moved.iter().map(|b| b.as_slice()).collect();
                    moved = reduction.grid_states(c, c.points[a.source.point].k, image, &input)?;
                }
                let ket = PairInputs {
                    u_k: t.u.as_slice(),
                    psi: &moved,
                    moments: None,
                    shapes: None,
                    kernel: a.kernel,
                    part: Part::Pseudo,
                };
                weighted_pairs(c, fft, pair, &ket, rows.as_mut_slice())?;
                // Rows of component `s` carry the moved component `s` alone.
                for (i, dot) in rows_dot(rows.as_slice(), a.v, n).enumerate() {
                    adds.push(Add::Ket {
                        component: i / m,
                        atom,
                        axis,
                        value: R::constant(2.0) * t.scale * dot.re,
                    });
                }
            }
        }
        Ok(())
    }
}

/// One occupied state against one target point.
struct State<'a, R: Real> {
    t: &'a Target<'a, R>,
    z_source: usize,
    source: &'a OccupiedStates<R>,
    state: usize,
    kernel: &'a [R],
    shapes: &'a [Complex<R>],
    dshapes: &'a [Buffer<Complex<R>>; 3],
    v: &'a [Complex<R>],
    psi: &'a [Buffer<Complex<R>>],
}
