//! Gauge-invariant subspace projection and projected densities of states (Berry phases and
//! Wilson loops are `periodic::berry`).
use super::{invalid, real::PeriodicReal, Crystal, PeriodicResult};
use mandacaru_math::{
    archive::Scalar,
    linalg::eigen,
    product, raised_tolerance, running_sum,
    storage::{MatrixSource, Precision},
    Buffer, Real, Result, C64,
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
pub struct Projection {
    pub weights: Buffer<f64>,
    pub hamiltonians: Buffer<C64>,
}
/// The Gaussian-broadened density of states of the converged bands on `axis` (Hartree), one
/// column, or with `projected` one per band (the weight of the band's orthogonalized orbitals,
/// streamed one `k`-point at a time: the result need not carry a dense (spin,k,basis,band)
/// probability tensor). A float32 crystal is read in float32: narrowed once, exactly. Values come
/// back as the `f64` of the interface.
pub fn density_of_states(
    c: &Crystal,
    result: &PeriodicResult,
    axis: &[f64],
    width: f64,
    projected: bool,
) -> Result<Buffer<f64>> {
    density_of_states_with_eigenvalues(c, result, &result.eigenvalues, axis, width, projected)
}

/// [`density_of_states`] with caller-supplied eigenvalues (e.g. $G_0W_0$ quasiparticle energies).
pub fn density_of_states_with_eigenvalues(
    c: &Crystal,
    result: &PeriodicResult,
    eigenvalues: &[Vec<f64>],
    axis: &[f64],
    width: f64,
    projected: bool,
) -> Result<Buffer<f64>> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        let eig32: Vec<Vec<f32>> = eigenvalues
            .iter()
            .map(|row| row.iter().map(|&x| f32::constant(x)).collect())
            .collect();
        let axis: Vec<f32> = axis.iter().map(|x| f32::constant(*x)).collect();
        let out = density_in(
            &narrow,
            &state,
            &eig32,
            &axis,
            f32::constant(width),
            projected,
        )?;
        let mut wide = c.context.allocate::<f64>(out.as_slice().len())?;
        for (to, from) in wide.as_mut_slice().iter_mut().zip(out.as_slice()) {
            *to = from.report();
        }
        return Ok(wide);
    }
    density_in(c, result, eigenvalues, axis, width, projected)
}

/// [`density_of_states`] in the scalar `R` of the crystal.
fn density_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    eigenvalues: &[Vec<R>],
    axis: &[R],
    width: R,
    projected: bool,
) -> Result<Buffer<R>>
where
    Complex<R>: Scalar,
{
    if projected {
        return projected_dos(c, result, eigenvalues, axis, width);
    }
    let weights = (0..c.spins)
        .flat_map(|_| c.points.iter().map(|p| p.weight))
        .collect::<Vec<_>>();
    super::spectrum::broaden(
        &c.context,
        axis,
        eigenvalues,
        &weights,
        width,
        R::constant(c.degeneracy()),
        None,
    )
}

fn projected_dos<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    eigenvalues: &[Vec<R>],
    axis: &[R],
    width: R,
) -> Result<Buffer<R>>
where
    Complex<R>: Scalar,
{
    let ctx = &c.context;
    let m = c.bands();
    let mut out = ctx.allocate::<R>(product(&[axis.len(), m])?)?;
    let _work = ctx.reserve(product(&[m, m, 16, 8])?)?;
    for spin in 0..c.spins {
        for (k, point) in c.points.iter().enumerate() {
            let coefficients = result.coefficients[spin * c.points.len() + k].matrix(ctx)?;
            let transform = &point.lowdin * &point.overlap;
            let vectors = if c.spinor {
                let mut vectors = DMatrix::<Complex<R>>::zeros(m, m);
                for s in 0..2 {
                    let block = &transform * coefficients.rows(s * c.m, c.m);
                    vectors.view_mut((s * c.m, 0), (c.m, m)).copy_from(&block);
                }
                vectors
            } else {
                transform * &*coefficients
            };
            let weights: Vec<_> = (0..m)
                .flat_map(|i| {
                    let v = &vectors;
                    (0..m).map(move |j| v[(i, j)].norm_sqr())
                })
                .collect();
            let values = super::spectrum::broaden(
                ctx,
                axis,
                std::slice::from_ref(&eigenvalues[spin * c.points.len() + k]),
                &[point.weight],
                width,
                R::constant(c.degeneracy()),
                Some((&weights, m)),
            )?;
            for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
                *to += *from;
            }
        }
    }
    Ok(out)
}
/// The weight of every band on the span of the trial functions `trials` (row-major `bands x
/// targets`) and the Hamiltonian in that span, per spin and k-point. A float32 crystal is read in
/// float32: narrowed once, exactly. Values come back as the `f64` of the interface.
pub fn projectability(
    c: &Crystal,
    result: &PeriodicResult,
    trials: &[C64],
    targets: usize,
) -> Result<Projection> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        return projection_in(&narrow, &state, trials, targets);
    }
    projection_in(c, result, trials, targets)
}

/// [`projectability`] in the scalar `R` of the crystal; the trial functions are rounded once.
fn projection_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    trials: &[C64],
    targets: usize,
) -> Result<Projection>
where
    Complex<R>: Scalar,
{
    let m = c.bands();
    if targets == 0
        || targets > m
        || trials.len() != product(&[m, targets])?
        || trials
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(invalid("invalid periodic trial-space dimensions or values"));
    }
    let ctx = &c.context;
    let _memory = ctx.reserve(product(&[m, m, 16, 16])?)?;
    let rounded: Vec<Complex<R>> = trials
        .iter()
        .map(|v| Complex::new(R::constant(v.re), R::constant(v.im)))
        .collect();
    let t = DMatrix::from_row_slice(m, targets, &rounded);
    let nk = c.points.len();
    let mut weights = ctx.allocate::<f64>(product(&[c.spins, nk, m])?)?;
    let mut hamiltonians = ctx.allocate::<C64>(product(&[c.spins, nk, targets, targets])?)?;
    // The smallest eigenvalue of the trial Gram matrix below which the trials are dependent:
    // `1e-10` at float64, raised to what the arithmetic resolves at another precision.
    let dependent = raised_tolerance::<R>(1e-10, 64);
    for (k, point) in c.points.iter().enumerate() {
        let overlap = if c.spinor {
            DMatrix::from_fn(m, m, |i, j| {
                if i / c.m == j / c.m {
                    point.overlap[(i % c.m, j % c.m)]
                } else {
                    Complex::new(R::ZERO, R::ZERO)
                }
            })
        } else {
            point.overlap.clone()
        };
        let gram = t.adjoint() * &overlap * &t;
        let (s, u) = eigen(gram)?;
        if s[0] <= dependent {
            return Err(invalid(
                "periodic trial functions are linearly dependent in the overlap metric",
            ));
        }
        let normalized = &t
            * &u
            * DMatrix::from_diagonal(&DVector::from_iterator(
                targets,
                s.iter().map(|s| Complex::new(R::ONE / s.root(), R::ZERO)),
            ))
            * u.adjoint();
        for spin in 0..c.spins {
            let a =
                result.coefficients[spin * nk + k].matrix(ctx)?.adjoint() * &overlap * &normalized;
            for b in 0..m {
                weights.as_mut_slice()[(spin * nk + k) * m + b] =
                    running_sum((0..targets).map(|j| a[(b, j)].norm_sqr())).report();
            }
            let h = a.adjoint()
                * DMatrix::from_diagonal(&DVector::from_iterator(
                    m,
                    result.eigenvalues[spin * nk + k]
                        .iter()
                        .map(|e| Complex::new(*e, R::ZERO)),
                ))
                * &a;
            for i in 0..targets {
                for j in 0..targets {
                    hamiltonians.as_mut_slice()[((spin * nk + k) * targets + i) * targets + j] =
                        C64::new(h[(i, j)].re.report(), h[(i, j)].im.report());
                }
            }
        }
    }
    Ok(Projection {
        weights,
        hamiltonians,
    })
}

/// The bands of a converged crystal at fractional k-points off its mesh: `eigenvalues`
/// `(spins, n_k, bands)` in Hartree with the crystal's reference added, and `projections`
/// `(spins, n_k, bands, bands)`, the `|y_ab|^2` of the eigenvectors in the orthogonalized basis.
#[derive(Clone)]
pub struct OffMeshBands {
    pub eigenvalues: Vec<f64>,
    pub projections: Vec<f64>,
}

/// Whether the crystal's own k-points, formed with its setup in one call, are the matrices a
/// fresh [`PeriodicSetup::matrices_at`] of `fractional_k` would form: the list is the crystal's
/// list to the last bit, in its order and count (a point's matrices depend on the number of
/// points of the call that formed it), and the crystal holds all of its points, as a semilocal
/// scalar crystal does. The weight a point carries is not read by its diagonalization.
///
/// Only the crystals whose own points are known to equal a fresh formation to the bit are
/// admitted: a scalar crystal, unpolarized or collinear spin-polarized, with a local or gradient
/// functional, in double precision and without Hubbard operators (the tests of
/// `periodic_kept_bands` cover silicon in LDA, spin-polarized LDA and PBE). Any other (a meta
/// functional, a Hubbard shell, single precision) forms the list as before, and its repeated
/// lists are still read from the kept bands.
fn holds_the_points_of<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    fractional_k: &[[f64; 3]],
) -> Result<bool> {
    Ok(!c.spinor
        && c.share.is_whole()
        && c.precision == Precision::Float64
        && c.core_tau.is_none()
        && result.hubbard.is_none()
        && c.screened_exchange()?.is_none()
        && fractional_k.len() == c.points.len()
        && c.points.iter().zip(fractional_k).all(|(point, k)| {
            point
                .fractional
                .iter()
                .zip(k)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        }))
}

/// Diagonalizes the converged potential of `result` at `fractional_k` (with the hybrid exchange
/// at each point for a hybrid crystal). Each `(spin, k)` is one task in spin-major order, a serial
/// computation whatever lane runs it, so the numbers do not depend on the layout. A semilocal
/// crystal runs the tasks through [`mandacaru_math::Context::map_independent`] (the layout's k-point lanes,
/// or the calling thread's workers), at most one lane per task (one point under `kpts = 4` still
/// runs); a hybrid crystal runs them in order on the calling thread, since its exchange opens its
/// own band lanes and the fast tests cannot gate the nesting.
///
/// The bands of a list are kept in `result` for the next call that asks for the same list (bit
/// for bit) with the same crystal and setup, within the context's budget (see the private `kept_bands` module); a list that is the crystal's own
/// is diagonalized from its points, which the SCF formed in that same call, so no matrix is formed.
/// What comes back is what forming the list afresh gives, to the bit.
pub fn bands_at(
    c: &Crystal,
    setup: &super::setup::PeriodicSetup,
    result: &PeriodicResult,
    fractional_k: &[[f64; 3]],
) -> Result<OffMeshBands> {
    let ctx = &c.context;
    let n_k = fractional_k.len();
    if n_k == 0 {
        return Err(invalid("fractional_k cannot be empty"));
    }
    // The bands this result has solved at exactly this list are read, not formed again.
    let owner = super::kept_bands::Owner::of(c, setup);
    let read = {
        let _clock = ctx.stage("bands kept read");
        result.kept_bands.read(owner, fractional_k)
    };
    if let Some(bands) = read {
        return Ok(bands);
    }
    let bands = if c.precision == Precision::Float32 {
        // A float32 crystal is read in float32: narrowed once, exactly (it holds float32 values).
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(ctx)?;
        bands_formed(&narrow, setup, &state, fractional_k)?
    } else {
        bands_formed(c, setup, result, fractional_k)?
    };
    let _clock = ctx.stage("bands kept store");
    result.kept_bands.keep(ctx, owner, fractional_k, &bands)?;
    Ok(bands)
}

/// The bands of `result` at `fractional_k` in the scalar of the crystal: its own points when it
/// holds exactly the list, the list formed by the setup otherwise.
fn bands_formed<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &super::setup::PeriodicSetup,
    result: &PeriodicResult<R>,
    fractional_k: &[[f64; 3]],
) -> Result<OffMeshBands>
where
    Complex<R>: Scalar,
{
    let ctx = &c.context;
    if holds_the_points_of(c, result, fractional_k)? {
        return bands_of_points_in(c, result, &c.points);
    }
    let weights = vec![1.0 / fractional_k.len() as f64; fractional_k.len()];
    let points = {
        let _clock = ctx.stage("bands matrices");
        setup
            .matrices_at(ctx, fractional_k, &weights)?
            .into_iter()
            .map(|point| point.in_scalar::<R>())
            .collect::<Vec<_>>()
    };
    bands_of_points_in(c, result, &points)
}

/// [`bands_at`] at k-points whose matrices are already assembled (`points`, in that order). A
/// float32 crystal is read in float32: crystal, result and points are narrowed once, exactly.
pub fn bands_of_points(
    c: &Crystal,
    result: &PeriodicResult,
    points: Vec<super::KPoint>,
) -> Result<OffMeshBands> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        let points: Vec<_> = points
            .into_iter()
            .map(|point| point.in_scalar::<f32>())
            .collect();
        return bands_of_points_in(&narrow, &state, &points);
    }
    bands_of_points_in(c, result, &points)
}

/// [`bands_of_points`] in the scalar `R` of the crystal.
fn bands_of_points_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    points: &[super::KPoint<R>],
) -> Result<OffMeshBands>
where
    Complex<R>: Scalar,
{
    let ctx = &c.context;
    let n_k = points.len();
    if n_k == 0 {
        return Err(invalid("bands need a nonempty k-point list"));
    }
    let m = c.bands();
    let _memory = ctx.reserve(product(&[
        n_k,
        c.spins,
        m,
        m.checked_add(c.p).ok_or(mandacaru_math::Error::Overflow)?,
        16,
        16,
    ])?)?;
    let n = c.grid.index.points();
    let is_hybrid = c.screened_exchange()?.is_some();
    let tasks = product(&[c.spins, n_k])?;
    let solve = |task: usize| -> Result<(Vec<f64>, Vec<f64>)> {
        let (s, point) = (task / n_k, &points[task % n_k]);
        let exchange = if is_hybrid {
            Some(c.hybrid_exchange_at_k(
                &result.matrices,
                point,
                s,
                result.options.exxdiv_treatment,
            )?)
        } else {
            None
        };
        let potential = result.potential.as_slice();
        let (hubbard, sphere) = result.projector_operator_parts(s);
        let (e, _, y) = super::solver::diagonalize_with_exchange_sphere(
            c,
            point,
            if c.spinor {
                potential
            } else {
                &potential[s * n..(s + 1) * n]
            },
            result.moment_potential.as_slice(),
            super::optics::momentum::kinetic_potential(c, result, s)?,
            hubbard,
            sphere,
            exchange.as_ref(),
        )?;
        let eigenvalues: Vec<f64> = e.iter().map(|e| (*e + c.reference).report()).collect();
        let projections: Vec<f64> = (0..m)
            .flat_map(|a| (0..m).map(move |b| (a, b)))
            .map(|(a, b)| y[(a, b)].norm_sqr().report())
            .collect();
        Ok((eigenvalues, projections))
    };
    let solving = ctx.stage("bands diagonalization");
    let solved = if is_hybrid {
        (0..tasks).map(solve).collect::<Result<Vec<_>>>()?
    } else {
        ctx.map_independent(tasks, solve)?
    };
    drop(solving);
    let mut out = OffMeshBands {
        eigenvalues: Vec::with_capacity(tasks * m),
        projections: Vec::with_capacity(tasks * m * m),
    };
    for (eigenvalues, projections) in solved {
        out.eigenvalues.extend(eigenvalues);
        out.projections.extend(projections);
    }
    Ok(OffMeshBands {
        eigenvalues: out.eigenvalues,
        projections: out.projections,
    })
}

fn resolve_centers_and_valences<R: PeriodicReal>(
    c: &Crystal<R>,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    let centers: Vec<[f64; 3]> = match (positions, &c.description) {
        (Some(pos), _) => pos.to_vec(),
        (None, Some(desc)) => desc.centers.clone(),
        (None, None) => {
            return Err(invalid(
                "periodic partial charges need atomic positions or a setup description",
            ))
        }
    };
    let n_atoms = centers.len();
    if numbers.len() != n_atoms {
        return Err(invalid("atomic numbers count must match atomic positions"));
    }
    let valences: Vec<f64> = match valence_charges {
        Some(q) => {
            if q.len() != n_atoms {
                return Err(invalid("valence charges count must match atomic positions"));
            }
            q.to_vec()
        }
        None => numbers.iter().map(|&z| f64::from(z)).collect(),
    };
    Ok((centers, valences))
}

fn hirshfeld_proatomic<R: PeriodicReal>(
    c: &Crystal<R>,
    numbers: &[u8],
    valences: &[f64],
) -> Vec<mandacaru_math::partial_charges::ProatomicRadial> {
    let mut radials = Vec::with_capacity(numbers.len());
    for (atom, (&z, &qv)) in numbers.iter().zip(valences).enumerate() {
        let mut shells = Vec::new();
        if let Some(desc) = &c.description {
            let mut seen_tables = Vec::new();
            for (&fa, &ft) in desc.function_atom.iter().zip(&desc.function_table) {
                if fa == atom && !seen_tables.contains(&ft) {
                    seen_tables.push(ft);
                    let t = &desc.tables[ft];
                    shells.push((t.l, t.r.as_slice(), t.values.as_slice()));
                }
            }
        }
        radials.push(mandacaru_models::configuration::proatomic_radial_from_shells(z, qv, &shells));
    }
    radials
}

/// Partition periodic crystal smooth electron density plus PAW on-site augmentation charges into
/// atomic partial charges (`"bader"`, `"hirshfeld"`, or `"voronoi"`). A float32 crystal is read
/// in float32: narrowed once, exactly. The charges come back as the `f64` of the interface.
pub fn partial_charges(
    c: &Crystal,
    result: &PeriodicResult,
    method: &str,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
    interpolate: bool,
) -> Result<mandacaru_math::partial_charges::PartialCharges> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        return charges_in(
            &narrow,
            &state,
            method,
            numbers,
            positions,
            valence_charges,
            interpolate,
        );
    }
    charges_in(
        c,
        result,
        method,
        numbers,
        positions,
        valence_charges,
        interpolate,
    )
}

/// [`partial_charges`] in the scalar `R` of the crystal.
fn charges_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    method: &str,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
    interpolate: bool,
) -> Result<mandacaru_math::partial_charges::PartialCharges>
where
    Complex<R>: Scalar,
{
    use std::f64::consts::PI;
    let (centers, valences) = resolve_centers_and_valences(c, numbers, positions, valence_charges)?;
    let n_atoms = centers.len();
    if method.eq_ignore_ascii_case("mulliken") {
        let desc = c.description.as_ref().ok_or_else(|| {
            invalid("periodic Mulliken analysis requires crystal basis description")
        })?;
        let nk = c.points.len();
        let mut pop_spin = vec![vec![0.0f64; n_atoms]; c.spins.max(1)];
        let mut mag_spinor = vec![0.0f64; n_atoms];
        for s in 0..c.spins {
            for (k, point) in c.points.iter().enumerate() {
                let coeff = result.coefficients[s * nk + k].matrix(&c.context)?;
                let occ = &result.occupations[s * nk + k];
                let ovl = &point.overlap;
                let w = point.weight.report();
                let nb = occ.len();
                if c.spinor {
                    let m = c.m;
                    let sc_up = ovl * coeff.rows(0, m);
                    let sc_dn = ovl * coeff.rows(m, m);
                    for mu in 0..m {
                        let atom = desc.function_atom[mu];
                        if atom >= n_atoms {
                            continue;
                        }
                        let mut p_up = 0.0;
                        let mut p_dn = 0.0;
                        for b in 0..nb {
                            let f_b = occ[b].report();
                            if f_b <= 0.0 {
                                continue;
                            }
                            let c_u = coeff[(mu, b)];
                            let sc_u = sc_up[(mu, b)];
                            let c_d = coeff[(m + mu, b)];
                            let sc_d = sc_dn[(mu, b)];
                            p_up += f_b * (c_u.re * sc_u.re + c_u.im * sc_u.im).report();
                            p_dn += f_b * (c_d.re * sc_d.re + c_d.im * sc_d.im).report();
                        }
                        pop_spin[0][atom] += w * (p_up + p_dn);
                        mag_spinor[atom] += w * (p_up - p_dn);
                    }
                } else {
                    let m = c.m;
                    let sc = ovl * &*coeff;
                    for mu in 0..m {
                        let atom = desc.function_atom[mu];
                        if atom >= n_atoms {
                            continue;
                        }
                        let mut p_mu = 0.0;
                        for b in 0..nb {
                            let f_b = occ[b].report();
                            if f_b <= 0.0 {
                                continue;
                            }
                            let c_mb = coeff[(mu, b)];
                            let sc_mb = sc[(mu, b)];
                            p_mu += f_b * (c_mb.re * sc_mb.re + c_mb.im * sc_mb.im).report();
                        }
                        pop_spin[s][atom] += w * p_mu;
                    }
                }
            }
        }
        let populations: Vec<f64> = (0..n_atoms)
            .map(|a| (0..c.spins).map(|s| pop_spin[s][a]).sum())
            .collect();
        let charges: Vec<f64> = valences
            .iter()
            .zip(&populations)
            .map(|(&z, &p)| z - p)
            .collect();
        let total_electrons: f64 = populations.iter().sum();
        let net_charge: f64 = charges.iter().sum();
        let magnetic_moments = if c.spinor {
            Some(mag_spinor)
        } else if c.spins == 2 {
            Some(
                (0..n_atoms)
                    .map(|a| pop_spin[0][a] - pop_spin[1][a])
                    .collect(),
            )
        } else {
            None
        };
        return Ok(mandacaru_math::partial_charges::PartialCharges {
            method: "mulliken".into(),
            charges,
            populations,
            total_electrons,
            net_charge,
            grid_electrons: total_electrons,
            augmentation: vec![0.0; n_atoms],
            interpolated: false,
            magnetic_moments,
        });
    }
    let n = c.grid.index.points();
    let rho_slice = result.density.as_slice();
    let total_rho: Vec<R> = if c.spinor || c.spins == 1 {
        rho_slice[..n].to_vec()
    } else {
        (0..n).map(|k| rho_slice[k] + rho_slice[n + k]).collect()
    };
    let mut augmentation = vec![R::ZERO; n_atoms];
    if let Some(desc) = &c.description {
        let sqrt_4pi = R::constant((4. * PI).sqrt());
        for (idx, &(atom, l, m)) in desc.channels.iter().enumerate() {
            if l == 0 && m == 0 && atom < n_atoms && idx < result.moments.as_slice().len() {
                augmentation[atom] += sqrt_4pi * result.moments.as_slice()[idx].re;
            }
        }
    }
    let augmentation: Vec<f64> = augmentation.iter().map(|x| x.report()).collect();
    let proatomic = if method.eq_ignore_ascii_case("hirshfeld") {
        Some(hirshfeld_proatomic(c, numbers, &valences))
    } else {
        None
    };
    let mut out = mandacaru_math::partial_charges::compute_partial_charges(
        &c.context,
        method,
        &c.grid,
        &total_rho,
        mandacaru_math::partial_charges::AtomicChargeInputs {
            positions: &centers,
            valence_charges: &valences,
            augmentation: &augmentation,
            proatomic: proatomic.as_deref(),
        },
        interpolate,
    )?;
    if c.spins == 2 || c.spinor {
        if let Ok(mag) = moments_in(c, result, numbers, positions, valence_charges) {
            out.magnetic_moments = Some(mag);
        }
    }
    Ok(out)
}

/// Compute Hirshfeld effective-to-free atomic volume ratios $V_i^{\text{AIM}} / V_i^{\text{free}}$
/// from the converged periodic crystal smooth electron density.
pub fn hirshfeld_volume_ratios(
    c: &Crystal,
    result: &PeriodicResult,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
) -> Result<Vec<f64>> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        return ratios_in(&narrow, &state, numbers, positions, valence_charges);
    }
    ratios_in(c, result, numbers, positions, valence_charges)
}

/// [`hirshfeld_volume_ratios`] in the scalar `R` of the crystal.
fn ratios_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let (centers, valences) = resolve_centers_and_valences(c, numbers, positions, valence_charges)?;
    let n = c.grid.index.points();
    let rho_slice = result.density.as_slice();
    let total_rho: Vec<R> = if c.spinor || c.spins == 1 {
        rho_slice[..n].to_vec()
    } else {
        (0..n).map(|k| rho_slice[k] + rho_slice[n + k]).collect()
    };
    let proatomic = hirshfeld_proatomic(c, numbers, &valences);
    mandacaru_math::partial_charges::compute_hirshfeld_volume_ratios(
        &c.grid, &total_rho, &centers, &proatomic,
    )
}

/// Compute `MBD-NL` [`mandacaru_models::mbd::AimParameters`] from the converged periodic electron
/// density via VV polarizability partitioning and jellium cutoff (`Hermann2020`).
pub fn mbd_nl_aim_parameters(
    c: &Crystal,
    result: &PeriodicResult,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
    n_freq: usize,
) -> Result<mandacaru_models::mbd::AimParameters> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        return mbd_nl_aim_in(&narrow, &state, numbers, positions, valence_charges, n_freq);
    }
    mbd_nl_aim_in(c, result, numbers, positions, valence_charges, n_freq)
}

fn mbd_nl_aim_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
    n_freq: usize,
) -> Result<mandacaru_models::mbd::AimParameters> {
    let (centers, valences) = resolve_centers_and_valences(c, numbers, positions, valence_charges)?;
    let n = c.grid.index.points();
    let rho_slice = result.density.as_slice();
    let total_rho: Vec<f64> = if c.spinor || c.spins == 1 {
        rho_slice[..n].iter().map(|v| v.report()).collect()
    } else {
        (0..n)
            .map(|k| (rho_slice[k] + rho_slice[n + k]).report())
            .collect()
    };
    let complex_rho: Vec<Complex<R>> = total_rho
        .iter()
        .map(|&v| Complex::new(R::constant(v), R::ZERO))
        .collect();
    let grad = crate::fields::bloch_gradients(&c.context, &c.grid, [0.0; 3], &complex_rho, 1)?;
    let slopes: Vec<f64> = grad.as_slice().iter().map(|z| z.re.report()).collect();
    let proatomic = hirshfeld_proatomic(c, numbers, &valences);
    mandacaru_models::mbd_nl::compute_mbd_nl_aim_parameters(
        &c.grid,
        &total_rho,
        Some(&slopes),
        None,
        numbers,
        &centers,
        &proatomic,
        n_freq,
    )
}

fn periodic_spin_augmentation<R: PeriodicReal>(
    c: &Crystal<R>,
    matrices: &[DMatrix<Complex<R>>],
    n_atoms: usize,
) -> Vec<f64> {
    use std::f64::consts::PI;
    let mut aug = vec![R::ZERO; n_atoms];
    let Some(desc) = &c.description else {
        return vec![0.0; n_atoms];
    };
    let p = c.p;
    if p == 0 || c.channels == 0 {
        return vec![0.0; n_atoms];
    }
    let mut projected = DMatrix::<Complex<R>>::zeros(p, p);
    for (point, d) in c.points.iter().zip(matrices) {
        let pd = &point.projections * d * point.projections.adjoint();
        projected += pd * Complex::new(point.weight, R::ZERO);
    }
    let mut raw = vec![Complex::new(R::ZERO, R::ZERO); c.channels];
    for (a, slot) in raw.iter_mut().enumerate() {
        *slot = (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| projected[(i, j)] * c.blocks.as_slice()[(a * p + j) * p + i])
            .sum();
    }
    let sqrt_4pi = R::constant((4. * PI).sqrt());
    for (idx, &(atom, l, m)) in desc.channels.iter().enumerate() {
        if l == 0 && m == 0 && atom < n_atoms && idx < c.channels {
            let val: Complex<R> = if c.qsym.as_slice().len() == c.channels * c.channels {
                (0..c.channels)
                    .map(|b| c.qsym.as_slice()[idx * c.channels + b] * raw[b])
                    .sum()
            } else {
                raw[idx]
            };
            aug[atom] += sqrt_4pi * val.re;
        }
    }
    aug.iter().map(|x| x.report()).collect()
}

/// Per-atom magnetic moments (in Bohr magnetons) of a periodic crystal from Hirshfeld partitioning
/// of the spin density plus PAW on-site spin augmentation.
pub fn magnetic_moments(
    c: &Crystal,
    result: &PeriodicResult,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
) -> Result<Vec<f64>> {
    if c.precision == Precision::Float32 {
        let narrow = c.converted::<f32>()?;
        let state = result.converted::<f32>(&c.context)?;
        return moments_in(&narrow, &state, numbers, positions, valence_charges);
    }
    moments_in(c, result, numbers, positions, valence_charges)
}

/// [`magnetic_moments`] in the scalar `R` of the crystal.
fn moments_in<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    numbers: &[u8],
    positions: Option<&[[f64; 3]]>,
    valence_charges: Option<&[f64]>,
) -> Result<Vec<f64>>
where
    Complex<R>: Scalar,
{
    let (centers, valences) = resolve_centers_and_valences(c, numbers, positions, valence_charges)?;
    let n_atoms = centers.len();
    if (!c.spinor && c.spins == 1) || c.time_reversal {
        return Ok(vec![0.0; n_atoms]);
    }
    let n = c.grid.index.points();
    let nk = c.points.len();
    let rho_slice = result.density.as_slice();
    let proatomic = hirshfeld_proatomic(c, numbers, &valences);
    if !c.spinor {
        if rho_slice.len() < 2 * n || result.matrices.len() < 2 * nk {
            return Ok(vec![0.0; n_atoms]);
        }
        let spin_rho: Vec<R> = (0..n).map(|k| rho_slice[k] - rho_slice[n + k]).collect();
        let mut diff_mats = Vec::with_capacity(nk);
        for k in 0..nk {
            let up = result.matrices[k].matrix(&c.context)?;
            let dn = result.matrices[nk + k].matrix(&c.context)?;
            diff_mats.push(&*up - &*dn);
        }
        let aug = periodic_spin_augmentation(c, &diff_mats, n_atoms);
        return mandacaru_math::partial_charges::compute_magnetic_moments(
            &c.grid,
            &[&spin_rho],
            &centers,
            &[aug],
            &proatomic,
        );
    }
    if rho_slice.len() < 4 * n || result.matrices.len() < nk {
        return Ok(vec![0.0; n_atoms]);
    }
    let mut full_mats = Vec::with_capacity(nk);
    for k in 0..nk {
        full_mats.push(result.matrices[k].matrix(&c.context)?);
    }
    let mut augs = Vec::with_capacity(3);
    for comp in 1..=3 {
        let comp_mats: Vec<_> = full_mats
            .iter()
            .map(|d| mandacaru_models::noncollinear::component(d, c.m, comp))
            .collect();
        augs.push(periodic_spin_augmentation(c, &comp_mats, n_atoms));
    }
    let spin_slices = [
        &rho_slice[n..2 * n],
        &rho_slice[2 * n..3 * n],
        &rho_slice[3 * n..4 * n],
    ];
    mandacaru_math::partial_charges::compute_magnetic_moments(
        &c.grid,
        &spin_slices,
        &centers,
        &augs,
        &proatomic,
    )
}
