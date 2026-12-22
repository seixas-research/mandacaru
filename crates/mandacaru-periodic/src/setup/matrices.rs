//! Assembly of per-kpoint matrices (overlap S, kinetic T, fixed Hamiltonian, projections C, Lowdin transform).
//!
//! Evaluates the Bloch sums on the cell grid, projects them on the augmentation spheres,
//! and forms the matrices required by [`crate::Crystal`]:
//!
//! ```text
//! S(k)     = (psi_k^H @ psi_k) * dV + C(k) @ q_overlap @ C(k)^H
//! fixed(k) = T(k) + V_sr(k) + C(k) @ D_ion @ C(k)^H
//! ```
//!
//! The wave function samples `psi` are written once at the requested precision ([`Precision`]).

use super::{
    basis_gradient::{short_range_cross_among, ShortRange},
    ions::LocalPotential,
    provider::Operators,
    pulay::{gram_of, kinetic_grid_samples, kinetic_self, Mesh},
    shells::{ArchiveRows, ComplexSamplesRows, DenseRows, Sampling, Shells},
    spheres::{self, Projector},
    spin_orbit,
};
use crate::{
    input::KPoint,
    ranks::{refuse_on_group, Features, Share},
    real::PeriodicReal,
};
use mandacaru_math::{
    linalg::eigen,
    product,
    storage::{ComplexSamples, ComplexTiles, Precision, TILE},
    Context, Result, SpatialGrid,
};
use nalgebra::{DMatrix, DVector, Matrix3};
use num_complex::{Complex, Complex64};
use std::collections::BTreeMap;

/// Parameters for assembling the k-point matrices.
pub struct MatrixAssembly<'a, S: mandacaru_math::Real = f64> {
    pub grid: &'a SpatialGrid,
    pub shells: &'a Shells,
    pub projectors: &'a [Projector],
    pub potentials: &'a [LocalPotential],
    pub centers: &'a [[f64; 3]],
    pub lattice: &'a Matrix3<f64>,
    pub kpoints_cart: &'a [[f64; 3]],
    pub kpoints_frac: &'a [[f64; 3]],
    pub weights: &'a [f64],
    /// The PAW operators in the scalar `S` the blocks are formed in (the setup's precision).
    pub operators: &'a Operators<S>,
    pub spin_orbit_couplings:
        Option<&'a BTreeMap<(usize, usize), mandacaru_models::spin_orbit::Coupling>>,
    /// The spin-orbit dataset projectors; distinct from scalar raw projectors.
    pub spin_orbit_projectors: Option<&'a [Projector]>,
    pub sigma: f64,
    pub precision: Precision,
    /// The projectors on the dataset's dual radial functions ([`crate::projector_carry`]) for a
    /// float32 crystal in a raw projector basis: the dual projections are formed here the way the
    /// raw ones are, and rounded once with them.
    pub dual_projectors: Option<&'a [Projector]>,
}

/// Grid overlap of row-major orbital samples, without a conjugated grid copy.
pub fn grid_overlap<R: PeriodicReal>(
    samples: &[Complex<R>],
    functions: usize,
    points: usize,
    dv: R,
) -> Result<DMatrix<Complex<R>>> {
    if functions == 0
        || points == 0
        || samples.len() != product(&[functions, points])?
        || !dv.is_finite_value()
        || dv <= R::ZERO
    {
        return Err(mandacaru_math::Error::Invalid(
            "invalid orbital grid or volume element".into(),
        ));
    }
    mandacaru_math::gemm::complex_gram(samples, points, functions, dv)
}

/// Grid overlap over [`ComplexSamples`], in the scalar `R` of the crystal: the stored rows when
/// the stack is held in `R` (float32 through the product that may run on the device), tile by
/// tile from an archive otherwise.
fn grid_overlap_samples<R: PeriodicReal>(
    ctx: &Context,
    samples: &ComplexSamples,
    functions: usize,
    points: usize,
    dv: f64,
) -> Result<DMatrix<Complex<R>>>
where
    ComplexSamples: ComplexTiles<R>,
{
    if functions == 0
        || points == 0
        || samples.len() != product(&[functions, points])?
        || !dv.is_finite()
        || dv <= 0.
    {
        return Err(mandacaru_math::Error::Invalid(
            "invalid orbital grid or volume element".into(),
        ));
    }
    let dv = R::constant(dv);
    if let Some(values) = R::resident(samples) {
        return gram_of(ctx, values, points, functions, dv);
    }
    let block = points.min(TILE);
    let mut scratch = ctx.allocate::<Complex<R>>(
        <ComplexSamples as ComplexTiles<R>>::scratch_len(samples, functions, block),
    )?;
    let mut out = DMatrix::<Complex<R>>::zeros(functions, functions);
    for start in (0..points).step_by(block) {
        let count = block.min(points - start);
        let tile = samples.tile(functions, points, start, count, scratch.as_mut_slice())?;
        for i in 0..functions {
            let row_i = tile.row(i);
            for j in i..functions {
                let row_j = tile.row(j);
                let mut sum = Complex::new(R::ZERO, R::ZERO);
                for (&a, &b) in row_i.iter().zip(row_j) {
                    sum += a.conj() * b;
                }
                out[(i, j)] += sum * dv;
            }
        }
    }
    for i in 0..functions {
        for j in (i + 1)..functions {
            out[(j, i)] = out[(i, j)].conj();
        }
    }
    Ok(out)
}

/// Compute `C Q C^H` and `C D C^H`. The accessors permit both real and
/// complex, row- or column-major operators without duplicating their storage.
pub fn projector_products<R: PeriodicReal>(
    ctx: &Context,
    m: usize,
    p: usize,
    c: impl Fn(usize, usize) -> Complex<R>,
    q: impl Fn(usize, usize) -> Complex<R>,
    d: impl Fn(usize, usize) -> Complex<R>,
) -> Result<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    product(&[m, m])?;
    // PAW operators are normally block diagonal. Find each row's occupied
    // interval once so every orbital avoids scanning the zero-filled tails.
    // Interior exact zeros are still skipped; no tolerance is introduced.
    let mut ranges = ctx.allocate::<usize>(product(&[2, p])?)?;
    let tiled = m >= 16 && p >= m.saturating_mul(2);
    let mut hermitian = true;
    for k in 0..p {
        let (mut first, mut end) = (p, 0);
        for j in 0..p {
            let (qkj, dkj) = (q(k, j), d(k, j));
            if !qkj.re.is_finite_value()
                || !qkj.im.is_finite_value()
                || !dkj.re.is_finite_value()
                || !dkj.im.is_finite_value()
            {
                return Err(mandacaru_math::Error::Invalid(
                    "PAW projector operators must be finite".into(),
                ));
            }
            if !tiled && j <= k && (qkj != q(j, k).conj() || dkj != d(j, k).conj()) {
                hermitian = false;
            }
            if qkj != Complex::new(R::ZERO, R::ZERO) || dkj != Complex::new(R::ZERO, R::ZERO) {
                first = first.min(j);
                end = j + 1;
            }
        }
        ranges.as_mut_slice()[2 * k] = first;
        ranges.as_mut_slice()[2 * k + 1] = end;
    }
    if tiled {
        for i in 0..m {
            for k in 0..p {
                let value = c(i, k);
                if !value.re.is_finite_value() || !value.im.is_finite_value() {
                    return Err(mandacaru_math::Error::Invalid(
                        "PAW projections must be finite".into(),
                    ));
                }
            }
        }
        let mut scratch = TiledScratch::<R>::new(ctx, m, p)?;
        let overlap = tiled_projector_product(m, p, &c, &q, ranges.as_slice(), &mut scratch)?;
        let ionic = tiled_projector_product(m, p, &c, &d, ranges.as_slice(), &mut scratch)?;
        return Ok((overlap, ionic));
    }
    let mut overlap = DMatrix::zeros(m, m);
    let mut ionic = DMatrix::zeros(m, m);
    let mut work = ctx.allocate::<Complex<R>>(product(&[2, p])?)?;
    let (qrow, drow) = work.as_mut_slice().split_at_mut(p);
    for i in 0..m {
        qrow.fill(Complex::new(R::ZERO, R::ZERO));
        drow.fill(Complex::new(R::ZERO, R::ZERO));
        for k in 0..p {
            let value = c(i, k);
            if !value.re.is_finite_value() || !value.im.is_finite_value() {
                return Err(mandacaru_math::Error::Invalid(
                    "PAW projections must be finite".into(),
                ));
            }
            for j in ranges.as_slice()[2 * k]..ranges.as_slice()[2 * k + 1] {
                let (qkj, dkj) = (q(k, j), d(k, j));
                if qkj != Complex::new(R::ZERO, R::ZERO) {
                    qrow[j] += value * qkj;
                }
                if dkj != Complex::new(R::ZERO, R::ZERO) {
                    drow[j] += value * dkj;
                }
            }
        }
        for j in (if hermitian { i } else { 0 })..m {
            let mut sq = Complex::new(R::ZERO, R::ZERO);
            let mut sd = Complex::new(R::ZERO, R::ZERO);
            for k in 0..p {
                let right = c(j, k).conj();
                sq += qrow[k] * right;
                sd += drow[k] * right;
            }
            overlap[(i, j)] = sq;
            ionic[(i, j)] = sd;
            if hermitian && i != j {
                overlap[(j, i)] = sq.conj();
                ionic[(j, i)] = sd.conj();
            }
        }
    }
    Ok((overlap, ionic))
}

struct TiledScratch<R> {
    tile: usize,
    transformed: mandacaru_math::Buffer<R>,
    right: mandacaru_math::Buffer<R>,
    result: mandacaru_math::Buffer<R>,
}
impl<R: PeriodicReal> TiledScratch<R> {
    fn new(ctx: &Context, m: usize, p: usize) -> Result<Self> {
        let tile = (m / 2).clamp(1, 32);
        Ok(Self {
            tile,
            transformed: ctx.allocate::<R>(product(&[2, m, p])?)?,
            right: ctx.allocate::<R>(product(&[2, p, tile])?)?,
            result: ctx.allocate::<R>(product(&[2, m, tile])?)?,
        })
    }
}

/// Tiled real GEMMs for a complex product. Only one transformed projection
/// and a bounded block of conjugate projections are held at a time.
fn tiled_projector_product<R: PeriodicReal>(
    m: usize,
    p: usize,
    c: &impl Fn(usize, usize) -> Complex<R>,
    op: &impl Fn(usize, usize) -> Complex<R>,
    ranges: &[usize],
    scratch: &mut TiledScratch<R>,
) -> Result<DMatrix<Complex<R>>> {
    use mandacaru_math::{gemm::multiply, gemm::MatrixMut, gemm::MatrixRef};
    let tile = scratch.tile;
    let mp = product(&[m, p])?;
    let pt = product(&[p, tile])?;
    let mt = product(&[m, tile])?;
    scratch.transformed.as_mut_slice().fill(R::ZERO);
    let (ar, ai) = scratch.transformed.as_mut_slice().split_at_mut(mp);
    for i in 0..m {
        for k in 0..p {
            let value = c(i, k);
            for j in ranges[2 * k]..ranges[2 * k + 1] {
                let coefficient = op(k, j);
                if coefficient != Complex::new(R::ZERO, R::ZERO) {
                    let z = value * coefficient;
                    ar[i + j * m] += z.re;
                    ai[i + j * m] += z.im;
                }
            }
        }
    }
    let (br, bi) = scratch.right.as_mut_slice().split_at_mut(pt);
    let (rr, ri) = scratch.result.as_mut_slice().split_at_mut(mt);
    let mut result = DMatrix::zeros(m, m);
    for first in (0..m).step_by(tile) {
        let count = tile.min(m - first);
        for j in 0..count {
            for k in 0..p {
                let z = c(first + j, k);
                br[k + j * p] = z.re;
                bi[k + j * p] = z.im;
            }
        }
        let a = |values| MatrixRef {
            values,
            rows: m,
            columns: p,
            leading: m,
        };
        let b = |values| MatrixRef {
            values,
            rows: p,
            columns: count,
            leading: p,
        };
        multiply(
            a(ar),
            b(br),
            MatrixMut {
                values: rr,
                rows: m,
                columns: count,
                leading: m,
            },
            R::ONE,
            R::ZERO,
        )?;
        multiply(
            a(ai),
            b(bi),
            MatrixMut {
                values: rr,
                rows: m,
                columns: count,
                leading: m,
            },
            R::ONE,
            R::ONE,
        )?;
        multiply(
            a(ai),
            b(br),
            MatrixMut {
                values: ri,
                rows: m,
                columns: count,
                leading: m,
            },
            R::ONE,
            R::ZERO,
        )?;
        multiply(
            a(ar),
            b(bi),
            MatrixMut {
                values: ri,
                rows: m,
                columns: count,
                leading: m,
            },
            -R::ONE,
            R::ONE,
        )?;
        for j in 0..count {
            for i in 0..m {
                result[(i, first + j)] = Complex::new(rr[i + j * m], ri[i + j * m]);
            }
        }
    }
    Ok(result)
}

/// Apply PAW corrections and Hermitianize the two energy matrices in place.
pub fn assemble_paw_matrices(
    ctx: &Context,
    m: usize,
    p: usize,
    grid_overlap: &[Complex64],
    kinetic: &[Complex64],
    local: &[Complex64],
    c: impl Fn(usize, usize) -> Complex64,
    q: impl Fn(usize, usize) -> Complex64,
    d: impl Fn(usize, usize) -> Complex64,
) -> Result<(DMatrix<Complex64>, DMatrix<Complex64>)> {
    let size = product(&[m, m])?;
    if m == 0 || grid_overlap.len() != size || kinetic.len() != size || local.len() != size {
        return Err(mandacaru_math::Error::Invalid(
            "PAW matrix dimensions disagree".into(),
        ));
    }
    if grid_overlap
        .iter()
        .chain(kinetic)
        .chain(local)
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(mandacaru_math::Error::Invalid(
            "PAW input matrices must be finite".into(),
        ));
    }
    let (augmentation, ionic) = projector_products(ctx, m, p, c, q, d)?;
    let mut overlap = DMatrix::from_row_slice(m, m, grid_overlap) + augmentation;
    let mut fixed =
        DMatrix::from_row_slice(m, m, kinetic) + DMatrix::from_row_slice(m, m, local) + ionic;
    for matrix in [&mut overlap, &mut fixed] {
        for i in 0..m {
            for j in i..m {
                let value = (matrix[(i, j)] + matrix[(j, i)].conj()) * 0.5;
                matrix[(i, j)] = value;
                matrix[(j, i)] = value.conj();
            }
        }
    }
    Ok((overlap, fixed))
}

/// Compute all k-point matrices and package them as [`KPoint`]s for [`crate::Crystal`].
pub fn kpoint_matrices<R: PeriodicReal>(
    ctx: &Context,
    assembly: &MatrixAssembly<'_, R>,
) -> Result<Vec<KPoint<R>>>
where
    ComplexSamples: ComplexTiles<R>,
{
    kpoint_matrices_for::<R>(ctx, assembly, &Share::whole(assembly.kpoints_cart.len()))
}

/// [`kpoint_matrices`] of the points `share` owns: the other points are placeholders that keep
/// their label and weight (`KPoint::elsewhere`). A point's matrices are the ones the whole list
/// gives, bit for bit: every quadrature that depends on how many points are formed at once is
/// chunked by the count of the whole list.
pub(crate) fn kpoint_matrices_for<R: PeriodicReal>(
    ctx: &Context,
    assembly: &MatrixAssembly<'_, R>,
    share: &Share,
) -> Result<Vec<KPoint<R>>>
where
    ComplexSamples: ComplexTiles<R>,
{
    if assembly.precision != R::PRECISION {
        return Err(mandacaru_math::Error::Invalid(
            "the k-point matrices are formed in the scalar of the setup's precision".into(),
        ));
    }
    let nk = assembly.kpoints_cart.len();
    // The whole list may be empty (the formation of no point is no error); a share of a group
    // owns at least one point.
    if share.total != nk || (share.points.is_empty() && !share.is_whole()) {
        return Err(mandacaru_math::Error::Invalid(format!(
            "a share of {} k-points over {} cannot form the matrices of a list of {nk}",
            share.points.len(),
            share.total
        )));
    }
    if !share.is_whole() {
        refuse_on_group(Features {
            spinor: assembly.spin_orbit_couplings.is_some(),
            ..Default::default()
        })?;
    }
    let owned = share.points.clone();
    let held = &assembly.kpoints_cart[owned.clone()];
    let m = assembly.shells.functions();
    let p = assembly.projectors.len();
    let mesh = Mesh::new(ctx, assembly.grid)?;
    let n_points = mesh.len();
    let d_v = mesh.dv;

    let points_slice = [mesh.points()[0], mesh.points()[1], mesh.points()[2]];

    let spin_orbit_stage = ctx.stage("spin-orbit matrices");
    let so_buffer = if let Some(couplings) = assembly.spin_orbit_couplings {
        if !couplings.is_empty() {
            Some(spin_orbit::matrices::<R>(
                ctx,
                assembly.shells,
                assembly.lattice,
                assembly.kpoints_cart,
                assembly.spin_orbit_projectors.ok_or_else(|| {
                    mandacaru_math::Error::Invalid(
                        "spin-orbit couplings need their own projectors".into(),
                    )
                })?,
                couplings,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    drop(spin_orbit_stage);

    // Evaluate augmentation projections C once across all k-points: (nk, m, p)
    let projections_stage = ctx.stage("projector projections");
    let all_c_buf = spheres::projections::<R>(
        ctx,
        assembly.shells,
        assembly.lattice,
        held,
        assembly.projectors,
    )?;
    let dual_c_buf = assembly
        .dual_projectors
        .map(|dual| spheres::projections::<R>(ctx, assembly.shells, assembly.lattice, held, dual))
        .transpose()?;
    drop(projections_stage);

    // Evaluate short-range local potential matrix V_sr once across the held k-points.
    let short_range_stage = ctx.stage("short-range matrices");
    let mut all_v_sr = ctx.allocate::<Complex<R>>(product(&[owned.len(), m, m])?)?;
    all_v_sr.as_mut_slice().fill(Complex::new(R::ZERO, R::ZERO));
    for (a_idx, pot) in assembly.potentials.iter().enumerate() {
        let sr = ShortRange {
            center: assembly.centers[a_idx],
            potential: pot,
            sigma: assembly.sigma,
        };
        let cross = short_range_cross_among::<R>(
            ctx,
            assembly.lattice,
            (held, nk),
            &sr,
            assembly.shells,
            None,
            assembly.shells,
        )?;
        for (dst, src) in all_v_sr.as_mut_slice().iter_mut().zip(cross.as_slice()) {
            *dst += *src;
        }
    }

    drop(short_range_stage);

    let all_c = all_c_buf.as_slice();
    let all_v_sr_slice = all_v_sr.as_slice();
    let so_slice = so_buffer.as_ref().map(|b| b.as_slice());

    let build_kpoint = |k_idx: usize| -> Result<KPoint<R>> {
        let k = assembly.kpoints_cart[k_idx];
        let frac = assembly.kpoints_frac[k_idx];
        let weight = R::constant(assembly.weights[k_idx]);

        // 1. Evaluate Bloch sums psi on the grid, streaming directly into the target precision
        // (or archive) so `Float32` never materializes a full `(m, n_points)` `Complex64` buffer.
        let sampling = Sampling {
            lattice: assembly.lattice,
            region: mesh.region(),
            kpoints: &[k],
        };
        let elem_bytes = std::mem::size_of::<Complex<R>>();
        let sample_bytes = product(&[m, n_points, elem_bytes])?;
        let offload = ctx.offloads(sample_bytes);
        let c_stride = m * p;
        let held_idx = k_idx - owned.start;
        let c_slice = &all_c[held_idx * c_stride..(held_idx + 1) * c_stride];
        let c_mat = DMatrix::from_row_slice(m, p, c_slice);

        let (mut s_mat, mut t_mat, psi_samples) = if R::PRECISION == Precision::Float64 && !offload
        {
            let mut psi_buf = ctx.allocate::<Complex<R>>(product(&[m, n_points])?)?;
            assembly.shells.values::<R>(
                ctx,
                &sampling,
                points_slice,
                &mut DenseRows::new(psi_buf.as_mut_slice(), m, n_points),
            )?;
            let psi_slice = psi_buf.as_slice();
            let s_mat = grid_overlap(psi_slice, m, n_points, R::constant(d_v))?;
            let t_mat = kinetic_self::<R>(ctx, assembly.grid, &mesh, k, psi_slice, m)?;
            (s_mat, t_mat, R::stored(psi_buf))
        } else {
            let psi_samples = if offload {
                let writer = ComplexSamples::archive_writer(ctx, assembly.precision, m, n_points)?;
                assembly.shells.values::<R>(
                    ctx,
                    &sampling,
                    points_slice,
                    &mut ArchiveRows::new(&writer, m, n_points),
                )?;
                writer.finish()?
            } else {
                let mut buf =
                    ComplexSamples::zeros(ctx, assembly.precision, product(&[m, n_points])?)?;
                assembly.shells.values::<R>(
                    ctx,
                    &sampling,
                    points_slice,
                    &mut ComplexSamplesRows::new(&mut buf, m, n_points),
                )?;
                buf
            };
            let s_mat = grid_overlap_samples::<R>(ctx, &psi_samples, m, n_points, d_v)?;
            let t_mat = kinetic_grid_samples::<R>(ctx, assembly.grid, k, &psi_samples, m)?;
            (s_mat, t_mat, psi_samples)
        };

        // Add PAW augmentation overlap correction: C @ q_overlap @ C^H
        let (augmentation, h_ion) = projector_products::<R>(
            ctx,
            m,
            p,
            |i, j| c_mat[(i, j)],
            |i, j| assembly.operators.augmentation[(i, j)],
            |i, j| assembly.operators.ion_operator[(i, j)],
        )?;
        s_mat += augmentation;

        // Symmetrize / Hermitianize S = 0.5 * (S + S^H)
        s_mat = (&s_mat + s_mat.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);

        // Lowdin orthonormalization matrix S^{-1/2}
        let (eigenvalues, eigenvectors) = eigen(s_mat.clone())?;
        if eigenvalues.iter().any(|&e| e <= R::constant(1e-10)) {
            return Err(mandacaru_math::Error::Invalid(
                "periodic overlap is singular or indefinite".into(),
            ));
        }
        let inv_sqrt_diag = DMatrix::from_diagonal(&DVector::from_iterator(
            m,
            eigenvalues
                .iter()
                .map(|&e| Complex::new(R::ONE / e.sqrt(), R::ZERO)),
        ));
        let lowdin = &eigenvectors * inv_sqrt_diag * eigenvectors.adjoint();

        // 4. Kinetic matrix T
        t_mat = (&t_mat + t_mat.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);

        // 5. Short-range local potential matrix V_sr summed over atoms
        let v_stride = m * m;
        let v_slice = &all_v_sr_slice[held_idx * v_stride..(held_idx + 1) * v_stride];
        let v_sr = DMatrix::from_row_slice(m, m, v_slice);

        // 6. Nonlocal ionic term C @ D_ion @ C^H
        // Total fixed Hamiltonian: fixed = T + V_sr + C @ D_ion @ C^H
        let mut fixed = t_mat + v_sr + h_ion;
        fixed = (&fixed + fixed.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);

        // 7. Spin-orbit matrix if present
        let spin_orbit = if let Some(all_so) = so_slice {
            let stride = 4 * m * m;
            let s = &all_so[k_idx * stride..(k_idx + 1) * stride];
            Some(DMatrix::from_row_slice(2 * m, 2 * m, s))
        } else {
            None
        };

        Ok(KPoint {
            k,
            fractional: frac,
            weight,
            psi: psi_samples,
            overlap: s_mat,
            fixed,
            dual_projections: dual_c_buf.as_ref().map(|dual| {
                DMatrix::from_row_slice(
                    m,
                    p,
                    &dual.as_slice()[held_idx * c_stride..(held_idx + 1) * c_stride],
                )
            }),
            projections: c_mat,
            lowdin,
            spin_orbit,
        })
    };

    let _stage = ctx.stage("per-k matrices");
    let held_count = owned.len();
    // One point in all is formed on the calling thread's whole width; two or more on the lanes,
    // for the share as for the whole list.
    let built = if nk == 1 {
        vec![build_kpoint(0)?]
    } else {
        let level = if ctx.layout().kpts > 1 || ctx.auto_layout() {
            mandacaru_math::Level::Kpts
        } else {
            mandacaru_math::Level::Threads
        };
        let lane_count = if level == mandacaru_math::Level::Kpts {
            let elem_bytes = std::mem::size_of::<Complex<R>>();
            let per_lane = product(&[m.saturating_mul(2).max(1), n_points, elem_bytes])?;
            ctx.fit_lanes(level, ctx.lanes(level, held_count), per_lane)?
        } else {
            ctx.lanes(level, held_count)
        };
        ctx.map_tasks(level, &mut vec![(); lane_count], held_count, |_, i| {
            build_kpoint(owned.start + i)
        })?
    };
    if share.is_whole() {
        return Ok(built);
    }
    // The points of the other ranks keep their labels and carry no matrices, so that every index
    // of the crystal (a weight, a Fermi sum, a result's `spin * nk + k`) means what it does on
    // one process.
    let elsewhere = |k_idx: usize| {
        KPoint::elsewhere(
            ctx,
            assembly.precision,
            (
                assembly.kpoints_cart[k_idx],
                assembly.kpoints_frac[k_idx],
                assembly.weights[k_idx],
            ),
        )
    };
    let mut points = Vec::with_capacity(nk);
    for k_idx in 0..owned.start {
        points.push(elsewhere(k_idx)?);
    }
    points.extend(built);
    for k_idx in owned.end..nk {
        points.push(elsewhere(k_idx)?);
    }
    Ok(points)
}
