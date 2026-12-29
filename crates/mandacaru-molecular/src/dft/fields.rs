use super::*;

/// Orbital gradients `[axis][orbital][point]`, stored in the calculation's
/// precision. Each row is differentiated in the scalar of the calculation from the stored
/// orbital and stored.
pub(crate) fn orbital_gradients<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<RealSamples> {
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let ctx = &integrals.context;
    // The atom-centered engine differentiates its own orbitals: nothing is sampled.
    if integrals.atomic.is_some() {
        return RealSamples::zeros(ctx, integrals.precision(), 0);
    }
    let mut gradients = RealSamples::zeros(ctx, integrals.precision(), product(&[3, m, n])?)?;
    let mut phi = ctx.allocate::<R>(n)?;
    let mut row = ctx.allocate::<R>(n)?;
    for a in 0..m {
        integrals
            .orthonormal_samples
            .read_range(a * n, phi.as_mut_slice())?;
        for axis in 0..3 {
            xc::derivative(&integrals.grid, phi.as_slice(), axis, row.as_mut_slice())?;
            gradients.fill_row(axis * m + a, n, row.as_slice())?;
        }
    }
    Ok(gradients)
}
/// The real parts of `d`, column-major, one `m x m` block each.
pub(super) fn column_major<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    d: &[DMatrix<Complex<R>>],
    m: usize,
) -> Result<Buffer<R>> {
    let mut out = ctx.allocate::<R>(product(&[m, m, d.len()])?)?;
    for (c, matrix) in d.iter().enumerate() {
        for b in 0..m {
            for a in 0..m {
                out.as_mut_slice()[c * m * m + a + b * m] = matrix[(a, b)].re;
            }
        }
    }
    Ok(out)
}
/// `out(i, b) = sum_a left(i, a) matrix(a, b)` for the `width` points of a tile: `left` holds
/// `m` sample rows of stride `w`, `matrix` is column-major and `out` has the leading stride `tile`.
pub(super) fn tile_product<R: MolecularReal>(
    left: &[R],
    w: usize,
    width: usize,
    m: usize,
    matrix: &[R],
    tile: usize,
    out: &mut [R],
) -> Result<()> {
    gemm::multiply(
        MatrixRef {
            values: left,
            rows: width,
            columns: m,
            leading: w,
        },
        MatrixRef {
            values: matrix,
            rows: m,
            columns: m,
            leading: m,
        },
        MatrixMut {
            values: out,
            rows: width,
            columns: m,
            leading: tile,
        },
        R::ONE,
        R::ZERO,
    )
}
pub(crate) fn grid_kinetic<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[DMatrix<Complex<R>>],
    gradients: &RealSamples,
) -> Result<Buffer<R>> {
    let spins = [&d[0], &d[if d.len() == 1 { 0 } else { 1 }]].map(|m| m.clone());
    let mut tau = kinetic_channels(integrals, &spins, gradients)?;
    for value in tau.as_mut_slice() {
        if !(*value > R::ZERO) {
            *value = R::ZERO;
        }
    }
    Ok(tau)
}
/// `tau_c = 1/2 sum_ab Re M_c[a, b] grad phi_a . grad phi_b` of each matrix of `d`, one block of the
/// grid each, unclamped (a spinor's magnetization channels take either sign).
pub(crate) fn kinetic_channels<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[DMatrix<Complex<R>>],
    gradients: &RealSamples,
) -> Result<Buffer<R>> {
    let m = integrals.m();
    let n = integrals.grid.index.points();
    if gradients.len() != product(&[3, m, n])? {
        return Err(invalid("orbital gradients have inconsistent dimensions"));
    }
    let ctx = &integrals.context;
    let mut tau = ctx.allocate::<R>(product(&[d.len(), n])?)?;
    let mut blocks = SampleBlocks::<R>::new_in(ctx, gradients, 3 * m, n)?;
    let tile = 256.min(blocks.block());
    let mut contracted = ctx.allocate::<R>(product(&[tile, m])?)?;
    let matrices = column_major(ctx, d, m)?;
    for start in (0..n).step_by(blocks.block()) {
        let count = blocks.load(start)?;
        let (gradients, w) = (blocks.values(), blocks.stride());
        for c in 0..d.len() {
            let matrix = &matrices.as_slice()[c * m * m..(c + 1) * m * m];
            for offset in (0..count).step_by(tile) {
                let width = tile.min(count - offset);
                let out =
                    &mut tau.as_mut_slice()[c * n + start + offset..c * n + start + offset + width];
                out.fill(R::ZERO);
                for axis in 0..3 {
                    let slope = &gradients[axis * m * w + offset..];
                    // `(G D)(i, b)` for the tile, then `1/2 sum_b G(i, b) (G D)(i, b)`.
                    tile_product(slope, w, width, m, matrix, tile, contracted.as_mut_slice())?;
                    for (i, out) in out.iter_mut().enumerate() {
                        *out += R::constant(0.5)
                            * (0..m)
                                .map(|b| slope[b * w + i] * contracted.as_slice()[b * tile + i])
                                .sum::<R>();
                    }
                }
            }
        }
    }
    Ok(tau)
}
/// Valence density gradient `2 sum_ab D_ab phi_a grad phi_b` of both spin
/// channels (`[spin][axis][point]`) from the orbitals' own gradients: the
/// product rule that makes `|grad rho|^2 / 8 rho` of one orbital equal the
/// `tau` of `grid_kinetic`. The grid derivative of the sampled density does not
/// obey the product rule where the density is not resolved, and the mismatch
/// drives the iso-orbital indicator of a meta-GGA negative.
pub(crate) fn grid_density_gradients<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[DMatrix<Complex<R>>],
    gradients: &RealSamples,
) -> Result<Buffer<R>> {
    let m = integrals.m();
    let n = integrals.grid.index.points();
    if gradients.len() != product(&[3, m, n])? {
        return Err(invalid("orbital gradients have inconsistent dimensions"));
    }
    let ctx = &integrals.context;
    let mut field = ctx.allocate::<R>(product(&[6, n])?)?;
    let mut orbitals = SampleBlocks::<R>::new_in(ctx, &integrals.orthonormal_samples, m, n)?;
    let mut slopes = SampleBlocks::<R>::new_in(ctx, gradients, 3 * m, n)?;
    let tile = 256.min(orbitals.block());
    let mut contracted = ctx.allocate::<R>(product(&[tile, m])?)?;
    let matrices = column_major(ctx, d, m)?;
    for start in (0..n).step_by(orbitals.block()) {
        let count = orbitals.load(start)?;
        slopes.load(start)?;
        let (phi, gradients, w) = (orbitals.values(), slopes.values(), orbitals.stride());
        for offset in (0..count).step_by(tile) {
            let width = tile.min(count - offset);
            for spin in 0..2 {
                let c = if d.len() == 1 { 0 } else { spin };
                let matrix = &matrices.as_slice()[c * m * m..(c + 1) * m * m];
                // `(phi D)(i, b)` for the tile, then `2 sum_b (phi D)(i, b) grad phi_b(i)`.
                tile_product(
                    &phi[offset..],
                    w,
                    width,
                    m,
                    matrix,
                    tile,
                    contracted.as_mut_slice(),
                )?;
                for axis in 0..3 {
                    let slope = &gradients[axis * m * w + offset..];
                    let at = (spin * 3 + axis) * n + start + offset;
                    for (i, out) in field.as_mut_slice()[at..at + width].iter_mut().enumerate() {
                        *out = R::constant(2.)
                            * (0..m)
                                .map(|b| slope[b * w + i] * contracted.as_slice()[b * tile + i])
                                .sum::<R>();
                    }
                }
            }
        }
    }
    Ok(field)
}
/// Half the smooth partial core per spin added to the spin densities `rho` and, for a meta-GGA,
/// to the kinetic densities `tau` (`[spin][point]`): what the functional reads besides the
/// valence. Shared by the builder and [`kinetic_fields`], so the diagnostic reads the builder's
/// `n_s` in `tau~`.
pub(crate) fn add_partial_core<R: MolecularReal>(
    paw: &crate::integrals::PawKohnSham,
    rho: &mut [R],
    mut tau: Option<&mut [R]>,
    n: usize,
) {
    for s in 0..2 {
        for k in 0..n {
            rho[s * n + k] += R::constant(0.5 * paw.core.as_slice()[k]);
            if let Some(tau) = tau.as_mut() {
                tau[s * n + k] += R::constant(0.5 * paw.core_tau.as_slice()[k]);
            }
        }
    }
}
/// `tau_s - |j_s|^2 / (2 n_s)` in place of `tau` (`[spin][point]`, clamped at zero after) where
/// `n_s` (`density`, the partial core included) is positive; `current` is `[spin][axis][point]`.
pub(crate) fn subtract_current<R: MolecularReal>(
    density: &[R],
    current: &[R],
    tau: &mut [R],
    n: usize,
) {
    for s in 0..2 {
        for k in 0..n {
            let rho = density[s * n + k];
            if rho > R::ZERO {
                let j2: R = (0..3)
                    .map(|axis| {
                        let j = current[(s * 3 + axis) * n + k];
                        j * j
                    })
                    .sum();
                let value = &mut tau[s * n + k];
                let moved = *value - R::constant(0.5) * j2 / rho;
                *value = if moved > R::ZERO { moved } else { R::ZERO };
            }
        }
    }
}
/// The kinetic `tau` and current of the valence orbitals in the uniform vector potential `field`
/// (the velocity gauge, `H = (p + A)^2 / 2`), in place of the paramagnetic ones
/// (`[spin][point]` and `[spin][axis][point]`): `tau_s + A . j_s + n_v,s A^2 / 2` and
/// `j_s + n_v,s A`, `n_v,s` the valence density `valence`. The frozen core carries no current, as
/// after a length kick; so with a partial core `tau~` keeps the core's share
/// `(1 - n_v / n) (A . j + n_v A^2 / 2)`, which the paramagnetic fields would miss.
pub(crate) fn add_vector_potential<R: MolecularReal>(
    valence: &[R],
    field: [f64; 3],
    tau: &mut [R],
    current: &mut [R],
    n: usize,
) {
    let square = R::constant(field.iter().map(|a| a * a).sum::<f64>());
    let field = field.map(R::constant);
    for s in 0..2 {
        for k in 0..n {
            let rho = valence[s * n + k];
            let mut dot = R::ZERO;
            for (axis, a) in field.iter().enumerate() {
                let j = &mut current[(s * 3 + axis) * n + k];
                dot += *a * *j;
                *j += rho * *a;
            }
            tau[s * n + k] += dot + R::constant(0.5) * rho * square;
        }
    }
}
/// The grid fields behind a meta-GGA's gauge-invariant kinetic density at the orthonormal-frame
/// densities `d` (one per-spin matrix of a restricted state, or both spins), formed as the
/// real-time builder forms them (`evaluate_with` at complex densities),
/// each `[spin][point]`. The diagnostic of the current: after a length kick only the valence carries
/// the current, so `tau~` shifts by the partial core's share.
pub struct KineticFields {
    /// The valence density `n_v,s`.
    pub valence: Buffer<f64>,
    /// `n_s`, with half the smooth partial core.
    pub density: Buffer<f64>,
    /// The plain `tau_s` with half the core's, clamped at zero as the SCF's.
    pub plain: Buffer<f64>,
    /// `tau~_s = tau_s - |j_s|^2 / (2 n_s)`, clamped after.
    pub gauge_invariant: Buffer<f64>,
    /// The paramagnetic current `j_s`, `[spin][axis][point]` (the core carries none).
    pub current: Buffer<f64>,
}
/// [`KineticFields`] of `d`, in the uniform vector potential `field` (Bohr^-1, the velocity
/// gauge; `None` for none): then `plain` and `current` are the kinetic ones
/// ([`add_vector_potential`]), as the builder forms them.
pub fn kinetic_fields(
    integrals: &MolecularIntegrals,
    d: &[Matrix],
    field: Option<[f64; 3]>,
) -> Result<KineticFields> {
    let m = integrals.m();
    if d.is_empty() || d.len() > 2 || d.iter().any(|x| x.shape() != (m, m)) {
        return Err(invalid(
            "kinetic_fields needs one or two m x m density matrices",
        ));
    }
    // A restricted state's per-spin matrix holds for both spins.
    let d: Vec<Matrix> = if d.len() == 1 {
        vec![d[0].clone(), d[0].clone()]
    } else {
        d.to_vec()
    };
    let d = d.as_slice();
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let gradients = orbital_gradients(integrals)?;
    let valence = grid_densities(integrals, d)?;
    let mut density = ctx.copy_slice(valence.as_slice())?;
    let mut plain = grid_kinetic(integrals, d, &gradients)?;
    if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
        add_partial_core(paw, density.as_mut_slice(), Some(plain.as_mut_slice()), n);
    }
    let mut current = grid_currents(integrals, d, &gradients)?;
    if let Some(field) = field {
        add_vector_potential(
            valence.as_slice(),
            field,
            plain.as_mut_slice(),
            current.as_mut_slice(),
            n,
        );
    }
    let mut gauge_invariant = ctx.copy_slice(plain.as_slice())?;
    subtract_current(
        density.as_slice(),
        current.as_slice(),
        gauge_invariant.as_mut_slice(),
        n,
    );
    Ok(KineticFields {
        valence,
        density,
        plain,
        gauge_invariant,
        current,
    })
}
/// The paramagnetic current `j_s = sum_ab Im(D_ba) phi_a grad phi_b` of both spin channels
/// (`[spin][axis][point]`), from the orbitals' own gradients: half the product-rule gradient of
/// [`grid_density_gradients`] of the real matrices `Im(D)^T`, so the two share one contraction.
pub(crate) fn grid_currents<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[DMatrix<Complex<R>>],
    gradients: &RealSamples,
) -> Result<Buffer<R>> {
    let flipped: Vec<DMatrix<Complex<R>>> = d
        .iter()
        .map(|matrix| matrix.transpose().map(|z| Complex::new(z.im, R::ZERO)))
        .collect();
    let mut current = grid_density_gradients(integrals, &flipped, gradients)?;
    for value in current.as_mut_slice() {
        *value *= R::constant(0.5);
    }
    Ok(current)
}
