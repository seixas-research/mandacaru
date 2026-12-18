use super::*;
use crate::real::PeriodicReal;
use mandacaru_math::storage::Precision;
use num_complex::{Complex, Complex32 as C32};

pub(crate) enum GridFft {
    Float64(Fft3),
    Float32(Fft3<f32>),
}

pub(crate) enum GridFftRef<'a> {
    Float64(&'a mut Fft3),
    Float32(&'a mut Fft3<f32>),
}

impl GridFftRef<'_> {
    pub(crate) fn reborrow(&mut self) -> GridFftRef<'_> {
        match self {
            Self::Float64(f) => GridFftRef::Float64(f),
            Self::Float32(f) => GridFftRef::Float32(f),
        }
    }
}

impl GridFft {
    pub(crate) fn for_crystal(c: &Crystal) -> Result<Self> {
        match c.precision {
            Precision::Float64 => Ok(Self::Float64(Fft3::new(&c.context, c.grid.index.shape())?)),
            Precision::Float32 => Ok(Self::Float32(Fft3::<f32>::new(
                &c.context,
                c.grid.index.shape(),
            )?)),
        }
    }

    pub(crate) fn as_ref(&mut self) -> GridFftRef<'_> {
        match self {
            Self::Float64(f) => GridFftRef::Float64(f),
            Self::Float32(f) => GridFftRef::Float32(f),
        }
    }
}

pub(crate) fn sym_field<R: PeriodicReal>(c: &Crystal<R>, field: &[R], out: &mut [R]) {
    if c.permutations.is_empty() {
        out.copy_from_slice(field);
        return;
    }
    crate::node_map::average(c.grid.index.shape(), &c.permutations, field, out);
}

/// The operations of the crystal that exchange the two spin channels (a collinear magnet's spin
/// flips, one flag per kept operation), `None` when none does. Both lists come from the same kept
/// operations (the setup, or a snapshot the loader checked against its permutations); flags that
/// do not fit them would average the channels wrongly, so a crystal built by hand with such flags
/// is an error, not a panic.
pub(crate) fn spin_flips<R: PeriodicReal>(c: &Crystal<R>) -> Result<Option<&[bool]>> {
    let Some(flags) = c.spin_flip.as_deref() else {
        return Ok(None);
    };
    if flags.len() != c.permutations.len() {
        return Err(invalid(format!(
            "the crystal lists {} spin-flip flags for {} symmetry operations: they are one list",
            flags.len(),
            c.permutations.len()
        )));
    }
    Ok(flags.iter().any(|&f| f).then_some(flags))
}

/// The group average of a set of spin-resolved fields (`fields` and `out` hold `spins` blocks of
/// one value per node, channel after channel): the one rule that symmetrizes the density, the
/// kinetic-energy density and the potentials of a collinear run.
///
/// An operation that keeps every moment maps channel `s` onto channel `s` at the image node. An
/// operation that exchanges the channels (a spin flip, [`spin_flips`]) maps `n_up(r)` onto
/// `n_down(g r)` and the other way round, so channel `s` of the average sums channel `1 - s` at
/// the image nodes of those operations. Without a flip every channel is [`sym_field`]'s average
/// (the same additions in the same order).
pub(crate) fn sym_spin_fields<R: PeriodicReal>(
    c: &Crystal<R>,
    fields: &[R],
    out: &mut [R],
) -> Result<()> {
    let n = c.grid.index.points();
    debug_assert!(fields.len() == out.len() && fields.len() % n == 0);
    let Some(flips) = spin_flips(c)? else {
        for (field, out) in fields.chunks(n).zip(out.chunks_mut(n)) {
            sym_field(c, field, out);
        }
        return Ok(());
    };
    // A crystal with flips has two collinear channels, and every caller hands both.
    if fields.len() != 2 * n || out.len() != 2 * n {
        return Err(invalid(
            "a crystal that exchanges the spin channels symmetrizes exactly two fields",
        ));
    }
    let count = R::constant(c.permutations.len() as f64);
    crate::node_map::walk(c.grid.index.shape(), &c.permutations, |k, images| {
        for s in 0..2 {
            out[s * n + k] = images
                .iter()
                .zip(flips)
                .map(|(&p, &flip)| fields[(s ^ usize::from(flip)) * n + p])
                .sum::<R>()
                / count;
        }
    });
    Ok(())
}

/// The sum over the whole k-mesh of a polar vector, from its sum over the stars' representatives
/// (each at its star's weight): `(1 / |G|) sum_g R_g v`, because the contribution of `g k` is
/// `R_g` times that of `k`. The identity without kept operations (a whole mesh); the part along
/// a vector every `R_g` fixes is unchanged, so a reduction by the little group of a field `e`
/// keeps `e . v` as it is and brings the rest to the group's invariant part. A reduced crystal
/// whose point group is missing or does not list its kept operations is an error, as for
/// `sym_polar_fields`: the stars' sum alone is not the whole mesh's.
pub(crate) fn sym_vector<R: PeriodicReal>(c: &Crystal<R>, vector: [R; 3]) -> Result<[R; 3]> {
    Ok(match star_average(c)? {
        Some(average) => (average * nalgebra::Vector3::from(vector)).into(),
        None => vector,
    })
}

/// The matrix `(1 / |G|) sum_g R_g` that [`sym_vector`] applies, `None` for a whole mesh (no kept
/// operation). A caller that sums vectors where it cannot fail takes it once, up front.
pub(crate) fn star_average<R: PeriodicReal>(
    c: &Crystal<R>,
) -> Result<Option<nalgebra::Matrix3<R>>> {
    if c.permutations.is_empty() {
        return Ok(None);
    }
    let group = c
        .description
        .as_ref()
        .and_then(|d| d.point_group.as_ref())
        .filter(|g| g.len() == c.permutations.len())
        .ok_or_else(|| {
            invalid(
                "completing a vector summed over the k stars needs the point group of the kept \
                 operations",
            )
        })?;
    let sum = group
        .rotations()
        .iter()
        .fold(nalgebra::Matrix3::zeros(), |t, r| t + r);
    // The matrix is geometry (float64), rounded once to the scalar of the sums it completes.
    Ok(Some((sum / group.len() as f64).map(R::constant)))
}

/// Returns `sigma_TR * det(R) R` for every kept magnetic operation when `c.permutations` is
/// nonempty (each entry maps axial vectors `m`, `v_spin`, `tau_vec`, `d_k` from the crystal
/// frame to its star image). When `anti_unitary` is absent from a legacy snapshot, `sigma_TR = +1`
/// is used (sufficient for sign-even quadratic contractions `m * T * m^T`).
pub(crate) fn magnetic_axial_rotations<R: PeriodicReal>(
    c: &Crystal<R>,
) -> Result<Vec<nalgebra::Matrix3<f64>>> {
    let description = c.description.as_ref().ok_or_else(|| {
        invalid("symmetrizing magnetic spinor fields requires the setup description")
    })?;
    let group = description.point_group.as_ref().ok_or_else(|| {
        invalid("symmetrizing magnetic spinor fields requires the point group rotations")
    })?;
    let flags = description
        .operations
        .as_ref()
        .and_then(|o| o.anti_unitary.as_ref());
    if group.len() != c.permutations.len() || flags.is_some_and(|f| f.len() != c.permutations.len())
    {
        return Err(invalid(
            "magnetic spinor symmetry operations do not match the crystal's permutations",
        ));
    }
    Ok(group
        .rotations()
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let anti = flags.is_some_and(|f| f[i]);
            r * (r.determinant() * if anti { -1. } else { 1. })
        })
        .collect())
}

/// Infers per-operation `anti_unitary` flags from a converged 3-component axial vector field
/// `[mx, my, mz]` (`3 * n`) when a legacy snapshot lacks `anti_unitary` in its `setup` block.
fn infer_anti_unitary<R: PeriodicReal>(
    c: &Crystal<R>,
    axial_field: &[R],
    proper_t: &[nalgebra::Matrix3<R>],
) -> Vec<bool> {
    let n = c.grid.index.points();
    let mut dots = vec![0.0f64; proper_t.len()];
    crate::node_map::walk(c.grid.index.shape(), &c.permutations, |k, images| {
        let mk = nalgebra::Vector3::from_fn(|a, _| axial_field[a * n + k].report());
        for (o, (&p, mat)) in images.iter().zip(proper_t).enumerate() {
            let mp = nalgebra::Vector3::from_fn(|a, _| axial_field[a * n + p].report());
            let rot = mat.map(|x| x.report()) * mp;
            dots[o] += mk.dot(&rot);
        }
    });
    dots.into_iter().map(|d| d < 0.0).collect()
}

/// Symmetrizes a 4-component spinor Pauli field `[n_or_v0, mx_or_vx, my_or_vy, mz_or_vz]` (`4 * n`)
/// under the magnetic little group: channel 0 as a scalar, channels 1..4 as an axial vector
/// transformed by `sigma_TR * det(R) R` (`sigma_TR = -1` for anti-unitary `T * g`, `+1` for unitary `g`).
pub(crate) fn sym_pauli_fields<R: PeriodicReal>(
    c: &Crystal<R>,
    fields: &[R],
    out: &mut [R],
) -> Result<()> {
    let n = c.grid.index.points();
    if fields.len() != 4 * n || out.len() != 4 * n {
        return Err(invalid("spinor Pauli fields must match 4 * grid points"));
    }
    if c.permutations.is_empty() {
        out.copy_from_slice(fields);
        return Ok(());
    }
    sym_field(c, &fields[..n], &mut out[..n]);
    let has_flags = c
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .and_then(|o| o.anti_unitary.as_ref())
        .is_some();
    // The operations are those of the group, found on the geometry in float64: they join the
    // scalar here.
    let mut axial_t: Vec<nalgebra::Matrix3<R>> = magnetic_axial_rotations(c)?
        .into_iter()
        .map(|m| m.transpose().map(R::constant))
        .collect();
    if !has_flags {
        let inferred = infer_anti_unitary(c, &fields[n..], &axial_t);
        for (mat, anti) in axial_t.iter_mut().zip(inferred) {
            if anti {
                *mat = -*mat;
            }
        }
    }
    crate::node_map::average_blocks(
        c.grid.index.shape(),
        &c.permutations,
        &axial_t,
        &fields[n..],
        &mut out[n..],
    );
    Ok(())
}
pub(crate) fn reciprocal(c: &Crystal, fft: &mut GridFft, input: &[f64]) -> Result<Buffer<C64>> {
    match fft {
        GridFft::Float64(fft) => reciprocal_in(c, fft, input),
        GridFft::Float32(fft) => {
            let out32 = reciprocal_c32(c, fft, input)?;
            let mut out = c.context.allocate::<C64>(out32.as_slice().len())?;
            for (dst, &src) in out.as_mut_slice().iter_mut().zip(out32.as_slice()) {
                *dst = C64::new(f64::from(src.re), f64::from(src.im));
            }
            Ok(out)
        }
    }
}

/// The reciprocal-space samples of a real field of the grid, with the crystal's phase and the
/// volume element.
pub(crate) fn reciprocal_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    input: &[R],
) -> Result<Buffer<Complex<R>>> {
    let mut out = c.context.allocate::<Complex<R>>(input.len())?;
    for (a, &b) in out.as_mut_slice().iter_mut().zip(input) {
        *a = Complex::new(b, R::ZERO);
    }
    fft.transform(out.as_mut_slice(), false)?;
    let dv = R::constant(c.grid.index.dv());
    for (k, v) in out.as_mut_slice().iter_mut().enumerate() {
        *v *= c.phase.as_slice()[k].scale(dv);
    }
    Ok(out)
}

fn reciprocal_c32(c: &Crystal, fft: &mut Fft3<f32>, input: &[f64]) -> Result<Buffer<C32>> {
    let mut out = c.context.allocate::<C32>(input.len())?;
    for (a, &b) in out.as_mut_slice().iter_mut().zip(input) {
        *a = C32::new(b as f32, 0.);
    }
    fft.transform(out.as_mut_slice(), false)?;
    let dv = c.grid.index.dv();
    for (k, v) in out.as_mut_slice().iter_mut().enumerate() {
        let p = c.phase.as_slice()[k];
        let factor = C32::new((p.re * dv) as f32, (p.im * dv) as f32);
        *v *= factor;
    }
    Ok(out)
}

/// The real field of the grid of reciprocal-space samples (the inverse of [`reciprocal_in`]).
fn inverse_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    input: &[Complex<R>],
) -> Result<Buffer<R>> {
    let mut out = c.context.allocate::<Complex<R>>(input.len())?;
    let dv = R::constant(c.grid.index.dv());
    for (k, value) in input.iter().enumerate() {
        out.as_mut_slice()[k] = value * c.phase.as_slice()[k].conj() / dv;
    }
    fft.transform(out.as_mut_slice(), true)?;
    let mut real = c.context.allocate::<R>(input.len())?;
    for (r, v) in real.as_mut_slice().iter_mut().zip(out.as_slice()) {
        *r = v.re;
    }
    Ok(real)
}

fn inverse_c32(c: &Crystal, fft: &mut Fft3<f32>, input: &[C32]) -> Result<Buffer<f64>> {
    let mut out = c.context.allocate::<C32>(input.len())?;
    let inv_dv = 1.0 / c.grid.index.dv();
    for (k, &value) in input.iter().enumerate() {
        let p = c.phase.as_slice()[k].conj();
        let factor = C32::new((p.re * inv_dv) as f32, (p.im * inv_dv) as f32);
        out.as_mut_slice()[k] = value * factor;
    }
    fft.transform(out.as_mut_slice(), true)?;
    let mut real = c.context.allocate::<f64>(input.len())?;
    for (r, v) in real.as_mut_slice().iter_mut().zip(out.as_slice()) {
        *r = f64::from(v.re);
    }
    Ok(real)
}

/// The crystal's spectral derivative as a [`GradientOperator`] in the scalar `R` (one complex
/// work field of the grid).
pub(crate) struct SpectralIn<'a, R: PeriodicReal> {
    c: &'a Crystal<R>,
    fft: &'a mut Fft3<R>,
    work: Buffer<Complex<R>>,
}

impl<'a, R: PeriodicReal> SpectralIn<'a, R> {
    pub(crate) fn new(c: &'a Crystal<R>, fft: &'a mut Fft3<R>) -> Result<Self> {
        let work = c.context.allocate::<Complex<R>>(c.grid.index.points())?;
        Ok(Self { c, fft, work })
    }
}

impl<R: PeriodicReal> GradientOperator<R> for SpectralIn<'_, R> {
    fn derivative(&mut self, field: &[R], axis: usize, out: &mut [R]) -> Result<()> {
        let n = self.c.grid.index.points();
        if field.len() != n || out.len() != n {
            return Err(invalid("derivative buffer lengths must match grid"));
        }
        let work = self.work.as_mut_slice();
        for (k, value) in field.iter().enumerate() {
            work[k] = Complex::new(*value, R::ZERO);
        }
        self.fft.transform(work, false)?;
        for (k, w) in work.iter_mut().enumerate() {
            *w *= Complex::new(R::ZERO, self.c.xc_wave.as_slice()[axis * n + k]);
        }
        self.fft.transform(work, true)?;
        for k in 0..n {
            out[k] = work[k].re;
        }
        Ok(())
    }
}

/// The crystal's spectral derivative of a crystal whose grid fields are float64 buffers: in
/// float64 the generic [`SpectralIn`], in the float32 twin (float32 transforms on float64
/// fields) its own work field.
pub(crate) enum Spectral<'a> {
    Float64(SpectralIn<'a, f64>),
    Float32 {
        c: &'a Crystal,
        fft: &'a mut Fft3<f32>,
        work: Buffer<C32>,
    },
}

impl<'a> Spectral<'a> {
    pub(crate) fn new(c: &'a Crystal, fft: GridFftRef<'a>) -> Result<Self> {
        Ok(match fft {
            GridFftRef::Float64(fft) => Self::Float64(SpectralIn::new(c, fft)?),
            GridFftRef::Float32(fft) => Self::Float32 {
                c,
                fft,
                work: c.context.allocate::<C32>(c.grid.index.points())?,
            },
        })
    }
}

impl GradientOperator for Spectral<'_> {
    fn derivative(&mut self, field: &[f64], axis: usize, out: &mut [f64]) -> Result<()> {
        match self {
            Self::Float64(operator) => operator.derivative(field, axis, out),
            Self::Float32 { c, fft, work } => {
                let n = c.grid.index.points();
                if field.len() != n || out.len() != n {
                    return Err(invalid("derivative buffer lengths must match grid"));
                }
                let work = work.as_mut_slice();
                for (k, value) in field.iter().enumerate() {
                    work[k] = C32::new(*value as f32, 0.);
                }
                fft.transform(work, false)?;
                for (k, w) in work.iter_mut().enumerate() {
                    *w *= C32::new(0., c.xc_wave.as_slice()[axis * n + k] as f32);
                }
                fft.transform(work, true)?;
                for k in 0..n {
                    out[k] = f64::from(work[k].re);
                }
                Ok(())
            }
        }
    }
}

pub(crate) struct Electro<R = f64> {
    pub(crate) potential: Buffer<R>,
    pub(crate) moments: Buffer<Complex<R>>,
}

/// The energy of the charge `rho` and the moments `q` in the crystal's electrostatic model: the
/// ionic and constant terms, the Hartree and ion-density cross terms in reciprocal space, and the
/// on-site terms of the moment tables.
pub(crate) fn electrostatic_energy_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    q: &[Complex<R>],
) -> Result<R> {
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = R::constant(n as f64) * R::constant(c.grid.index.dv());
    let half = R::constant(0.5);
    // The energy is a sum over the grid of terms of both signs with partial sums far above the
    // result: at float32 the accumulator keeps the rounding of every addition (float64: the same
    // bits as adding in order).
    let mut energy = mandacaru_math::Accumulator::new(c.eion + c.ion_constant);
    let rho = reciprocal_in(c, fft, rho)?;
    let mut hats = c.context.allocate::<Complex<R>>(n)?;
    let mut staged = c.context.allocate::<Complex<R>>(n)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
    }
    for k in 0..n {
        energy.add(
            c.kernel.as_slice()[k]
                * (half * rho.as_slice()[k].norm_sqr()
                    + (rho.as_slice()[k].conj() * (hats.as_slice()[k] + c.ion.as_slice()[k])).re)
                / volume,
        );
    }
    for a in 0..h {
        let uq = (0..h)
            .map(|b| c.u.as_slice()[a * h + b] * q[b])
            .sum::<Complex<R>>();
        energy.add(
            (q[a].conj().scale(half) * uq
                + q[a].conj() * c.uion.as_slice()[a]
                + q[a] * c.linear.as_slice()[a])
                .re,
        );
    }
    Ok(energy.total())
}

pub(crate) fn electrostatic_energy(
    c: &Crystal,
    fft: &mut GridFft,
    rho: &[f64],
    q: &[C64],
) -> Result<f64> {
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = n as f64 * c.grid.index.dv();
    let mut energy = c.eion + c.ion_constant;
    match fft {
        GridFft::Float64(fft) => return electrostatic_energy_in(c, fft, rho, q),
        GridFft::Float32(fft) => {
            let rho = reciprocal_c32(c, fft, rho)?;
            let mut hats = c.context.allocate::<C32>(n)?;
            let mut staged = c.context.allocate::<C32>(n)?;
            for (a, &charge) in q.iter().enumerate().take(h) {
                let charge32 = C32::new(charge.re as f32, charge.im as f32);
                let table = c.hats.slice_c32(a * n, staged.as_mut_slice())?;
                for k in 0..n {
                    hats.as_mut_slice()[k] += charge32 * table[k];
                }
            }
            for k in 0..n {
                let r = C64::new(
                    f64::from(rho.as_slice()[k].re),
                    f64::from(rho.as_slice()[k].im),
                );
                let h_val = C64::new(
                    f64::from(hats.as_slice()[k].re),
                    f64::from(hats.as_slice()[k].im),
                );
                energy += c.kernel.as_slice()[k]
                    * (0.5 * r.norm_sqr() + (r.conj() * (h_val + c.ion.as_slice()[k])).re)
                    / volume;
            }
        }
    }
    for a in 0..h {
        let uq = (0..h)
            .map(|b| c.u.as_slice()[a * h + b] * q[b])
            .sum::<C64>();
        energy += (0.5 * q[a].conj() * uq
            + q[a].conj() * c.uion.as_slice()[a]
            + q[a] * c.linear.as_slice()[a])
            .re;
    }
    Ok(energy)
}

/// The electrostatic potential on the grid of the charge `rho` and the moments `q`, and the
/// moment potentials the tables turn it into.
pub(crate) fn electrostatic_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    q: &[Complex<R>],
) -> Result<Electro<R>> {
    let rho_real = rho;
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = R::constant(n as f64) * R::constant(c.grid.index.dv());
    let mut moments = c.context.allocate::<Complex<R>>(h)?;
    let rho = reciprocal_in(c, fft, rho)?;
    let mut hats = c.context.allocate::<Complex<R>>(n)?;
    // One channel at a time: a stack on disk is read into this one reusable row.
    let mut staged = c.context.allocate::<Complex<R>>(n)?;
    let mut potential = c.context.allocate::<Complex<R>>(n)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
        moments.as_mut_slice()[a] = (0..n)
            .map(|k| rho.as_slice()[k].conj().scale(c.kernel.as_slice()[k]) * table[k])
            .sum::<Complex<R>>()
            / volume;
    }
    for k in 0..n {
        potential.as_mut_slice()[k] =
            (rho.as_slice()[k] + hats.as_slice()[k] + c.ion.as_slice()[k])
                .scale(c.kernel.as_slice()[k]);
    }
    let mut potential = inverse_in(c, fft, potential.as_slice())?;
    let mut phi_pol_hat: Option<Vec<C64>> = None;
    if let Some(model) = &c.solvent {
        let dv = c.grid.index.dv();
        let mut fft64 = Fft3::new(&c.context, c.grid.index.shape())?;
        let mut rho_tot_work = vec![C64::default(); n];
        let excess_e = f64::from_bits(
            c.solvation_excess_electrons
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        for k in 0..n {
            let sum_k = rho.as_slice()[k] + hats.as_slice()[k] + c.ion.as_slice()[k];
            let sum_c = if k == 0 {
                C64::new(excess_e, 0.0)
            } else {
                C64::new(sum_k.re.report(), sum_k.im.report())
            };
            let ph = c.phase.as_slice()[k];
            rho_tot_work[k] = sum_c * C64::new(ph.re.report(), ph.im.report()).conj() / dv;
        }
        fft64.transform(&mut rho_tot_work, true)?;
        let rho_tot_real: Vec<f64> = rho_tot_work.iter().map(|z| z.re).collect();
        let rho_elec_f64: Vec<f64> = rho_real.iter().map(|v| (*v).report()).collect();
        let phi_vac_f64: Vec<f64> = potential.as_slice().iter().map(|v| (*v).report()).collect();
        let solv = solve_warm(
            c,
            &mut fft64,
            model,
            &rho_elec_f64,
            &rho_tot_real,
            &phi_vac_f64,
        )?;
        let mut pol_work = vec![C64::default(); n];
        for k in 0..n {
            potential.as_mut_slice()[k] += R::constant(solv.v_solv[k]);
            pol_work[k] = C64::new(solv.phi_solv[k] - phi_vac_f64[k], 0.0);
        }
        fft64.transform(&mut pol_work, false)?;
        for k in 0..n {
            let ph = c.phase.as_slice()[k];
            pol_work[k] *= C64::new(ph.re.report(), ph.im.report()) * dv;
        }
        phi_pol_hat = Some(pol_work);
    }
    if let Some(ef) = crate::electric_field::crystal_electric_field_state(c, rho_real, q)? {
        let dv = c.grid.index.dv();
        let mut fft64 = Fft3::<f64>::new(&c.context, c.grid.index.shape())?;
        let mut ef_work = vec![C64::default(); n];
        for k in 0..n {
            potential.as_mut_slice()[k] += R::constant(ef.v_grid[k]);
            ef_work[k] = C64::new(ef.v_grid[k], 0.0);
        }
        fft64.transform(&mut ef_work, false)?;
        for k in 0..n {
            let ph = c.phase.as_slice()[k];
            ef_work[k] *= C64::new(ph.re.report(), ph.im.report()) * dv;
        }
        match &mut phi_pol_hat {
            Some(pol) => {
                for k in 0..n {
                    pol[k] += ef_work[k];
                }
            }
            None => phi_pol_hat = Some(ef_work),
        }
    }
    for a in 0..h {
        if let Some(pol_hat) = &phi_pol_hat {
            let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
            let pol_moment: C64 = (0..n)
                .map(|k| {
                    let t = table[k];
                    C64::new(t.re.report(), t.im.report()).conj() * pol_hat[k]
                })
                .sum::<C64>()
                / (n as f64 * c.grid.index.dv());
            moments.as_mut_slice()[a] +=
                Complex::<R>::new(R::constant(pol_moment.re), R::constant(pol_moment.im));
        }
        moments.as_mut_slice()[a] += (0..h)
            .map(|b| q[b].conj() * c.u.as_slice()[b * h + a])
            .sum::<Complex<R>>()
            + c.uion.as_slice()[a].conj()
            + c.linear.as_slice()[a];
    }
    Ok(Electro { potential, moments })
}

pub(super) fn electrostatic(
    c: &Crystal,
    fft: &mut GridFft,
    rho: &[f64],
    q: &[C64],
) -> Result<Electro> {
    let rho_real = rho;
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = n as f64 * c.grid.index.dv();
    let mut moments = c.context.allocate::<C64>(h)?;
    let mut potential = match fft {
        GridFft::Float64(fft) => return electrostatic_in(c, fft, rho, q),
        GridFft::Float32(fft) => {
            let rho = reciprocal_c32(c, fft, rho)?;
            let mut hats = c.context.allocate::<C32>(n)?;
            let mut staged = c.context.allocate::<C32>(n)?;
            let mut potential = c.context.allocate::<C32>(n)?;
            for (a, &charge) in q.iter().enumerate().take(h) {
                let charge32 = C32::new(charge.re as f32, charge.im as f32);
                let table = c.hats.slice_c32(a * n, staged.as_mut_slice())?;
                for k in 0..n {
                    hats.as_mut_slice()[k] += charge32 * table[k];
                }
                moments.as_mut_slice()[a] = (0..n)
                    .map(|k| {
                        let r = C64::new(
                            f64::from(rho.as_slice()[k].re),
                            f64::from(rho.as_slice()[k].im),
                        );
                        let t = C64::new(f64::from(table[k].re), f64::from(table[k].im));
                        c.kernel.as_slice()[k] * r.conj() * t
                    })
                    .sum::<C64>()
                    / volume;
            }
            for k in 0..n {
                let ion = c.ion.as_slice()[k];
                let charge =
                    rho.as_slice()[k] + hats.as_slice()[k] + C32::new(ion.re as f32, ion.im as f32);
                potential.as_mut_slice()[k] = charge * (c.kernel.as_slice()[k] as f32);
            }
            inverse_c32(c, fft, potential.as_slice())?
        }
    };
    if let Some(model) = &c.solvent {
        let dv = c.grid.index.dv();
        let mut fft64 = Fft3::new(&c.context, c.grid.index.shape())?;
        let solv_pot = solve_crystal_solvation_from_real(
            c,
            &mut fft64,
            model,
            rho_real,
            q,
            potential.as_slice(),
        )?;
        let mut pol_work = vec![C64::default(); n];
        for k in 0..n {
            let phi_vac_k = potential.as_slice()[k];
            potential.as_mut_slice()[k] += solv_pot.v_solv[k];
            pol_work[k] = C64::new(solv_pot.phi_solv[k] - phi_vac_k, 0.0);
        }
        fft64.transform(&mut pol_work, false)?;
        for k in 0..n {
            pol_work[k] *= c.phase.as_slice()[k] * dv;
        }
        let mut staged = c.context.allocate::<C64>(n)?;
        for a in 0..h {
            let table = f64::rows(&c.hats, a * n, staged.as_mut_slice())?;
            let pol_moment: C64 =
                (0..n).map(|k| table[k].conj() * pol_work[k]).sum::<C64>() / volume;
            moments.as_mut_slice()[a] += pol_moment;
        }
    }
    for a in 0..h {
        moments.as_mut_slice()[a] += (0..h)
            .map(|b| q[b].conj() * c.u.as_slice()[b * h + a])
            .sum::<C64>()
            + c.uion.as_slice()[a].conj()
            + c.linear.as_slice()[a];
    }
    Ok(Electro { potential, moments })
}

fn solve_crystal_solvation_from_real<R: PeriodicReal>(
    c: &Crystal<R>,
    fft64: &mut Fft3,
    model: &crate::solvation::SolventModel,
    rho_elec_f64: &[f64],
    q: &[Complex<R>],
    phi_vac_f64: &[f64],
) -> Result<crate::solvation::SolvationPotentials> {
    let n = c.grid.index.points();
    let h = c.channels;
    let dv = c.grid.index.dv();
    let mut work: Vec<C64> = rho_elec_f64.iter().map(|&r| C64::new(r, 0.0)).collect();
    fft64.transform(&mut work, false)?;
    for k in 0..n {
        let ph = c.phase.as_slice()[k];
        let ion = c.ion.as_slice()[k];
        work[k] = work[k] * C64::new(ph.re.report(), ph.im.report()) * dv
            + C64::new(ion.re.report(), ion.im.report());
    }
    let mut staged = c.context.allocate::<Complex<R>>(n)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
        let q_c = C64::new(charge.re.report(), charge.im.report());
        for k in 0..n {
            let t = table[k];
            work[k] += q_c * C64::new(t.re.report(), t.im.report());
        }
    }
    let excess_e = f64::from_bits(
        c.solvation_excess_electrons
            .load(std::sync::atomic::Ordering::Relaxed),
    );
    work[0] = C64::new(excess_e, 0.0);
    for k in 0..n {
        let ph = c.phase.as_slice()[k];
        work[k] = work[k] * C64::new(ph.re.report(), ph.im.report()).conj() / dv;
    }
    fft64.transform(&mut work, true)?;
    let rho_tot_real: Vec<f64> = work.iter().map(|z| z.re).collect();
    solve_warm(c, fft64, model, rho_elec_f64, &rho_tot_real, phi_vac_f64)
}

/// The solvent's generalized Poisson solve, started from the crystal's last solved potential.
fn solve_warm<R: PeriodicReal>(
    c: &Crystal<R>,
    fft64: &mut Fft3,
    model: &crate::solvation::SolventModel,
    rho_elec: &[f64],
    rho_tot: &[f64],
    phi_vac: &[f64],
) -> Result<crate::solvation::SolvationPotentials> {
    let mut guess = c
        .solvation_guess
        .lock()
        .map_err(|_| crate::invalid("the solvent's starting potential is poisoned"))?;
    let start: Option<&[f64]> = None;
    let _ = guess.len();
    let solv = crate::solvation::solve_solvation(
        &c.grid, fft64, model, rho_elec, rho_tot, phi_vac, start,
    )?;
    guess.clear();
    guess.extend_from_slice(&solv.phi_solv);
    Ok(solv)
}

pub(crate) fn crystal_solvation_state<R: PeriodicReal>(
    c: &Crystal<R>,
    rho_total: &[R],
    q: &[Complex<R>],
) -> Result<Option<crate::solvation::SolvationState>> {
    let Some(model) = &c.solvent else {
        return Ok(None);
    };
    let n = c.grid.index.points();
    let h = c.channels;
    let dv = c.grid.index.dv();
    let mut fft64 = Fft3::new(&c.context, c.grid.index.shape())?;
    let rho_elec_f64: Vec<f64> = rho_total.iter().map(|v| (*v).report()).collect();
    let mut rho_tot_hat: Vec<C64> = rho_elec_f64.iter().map(|&r| C64::new(r, 0.0)).collect();
    fft64.transform(&mut rho_tot_hat, false)?;
    for k in 0..n {
        let ph = c.phase.as_slice()[k];
        let ion = c.ion.as_slice()[k];
        rho_tot_hat[k] = rho_tot_hat[k] * C64::new(ph.re.report(), ph.im.report()) * dv
            + C64::new(ion.re.report(), ion.im.report());
    }
    let mut staged = c.context.allocate::<Complex<R>>(n)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
        let q_c = C64::new(charge.re.report(), charge.im.report());
        for k in 0..n {
            let t = table[k];
            rho_tot_hat[k] += q_c * C64::new(t.re.report(), t.im.report());
        }
    }
    let excess_e = f64::from_bits(
        c.solvation_excess_electrons
            .load(std::sync::atomic::Ordering::Relaxed),
    );
    rho_tot_hat[0] = C64::new(excess_e, 0.0);
    let mut rho_tot_work = rho_tot_hat.clone();
    let mut phi_vac_work = rho_tot_hat;
    for k in 0..n {
        let ph = c.phase.as_slice()[k];
        let ph_conj = C64::new(ph.re.report(), ph.im.report()).conj() / dv;
        rho_tot_work[k] *= ph_conj;
        phi_vac_work[k] *= c.kernel.as_slice()[k].report() * ph_conj;
    }
    fft64.transform(&mut rho_tot_work, true)?;
    fft64.transform(&mut phi_vac_work, true)?;
    let rho_tot_real: Vec<f64> = rho_tot_work.iter().map(|z| z.re).collect();
    let phi_vac_real: Vec<f64> = phi_vac_work.iter().map(|z| z.re).collect();
    let solv = solve_warm(
        c,
        &mut fft64,
        model,
        &rho_elec_f64,
        &rho_tot_real,
        &phi_vac_real,
    )?;
    Ok(Some(solv.state))
}
pub(crate) fn exchange_correlation(
    c: &Crystal,
    fft: &mut GridFft,
    rho: &[f64],
    tau: Option<&[f64]>,
) -> Result<crate::fields::Terms> {
    if c.spinor {
        return crate::spinor::exchange_correlation_with(c, fft.as_ref(), rho, tau);
    }
    crate::fields::evaluate_with(c, fft.as_ref(), rho, tau, c.spins)
}
/// [`exchange_correlation`] in the scalar `R` of the crystal.
pub(crate) fn exchange_correlation_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    tau: Option<&[R]>,
) -> Result<crate::fields::Terms<R>> {
    if c.spinor {
        return crate::spinor::exchange_correlation_in(c, fft, rho, tau);
    }
    crate::fields::evaluate_in(c, fft, rho, tau, c.spins)
}
pub(crate) struct LocalPotential<R = f64> {
    pub(crate) local: Buffer<R>,
    pub(crate) moments: Buffer<Complex<R>>,
    pub(crate) kinetic: Option<Buffer<R>>,
}
pub(crate) fn local_potential(
    c: &Crystal,
    fft: &mut GridFft,
    rho: &[f64],
    q: &[C64],
    tau: Option<&[f64]>,
) -> Result<LocalPotential> {
    let terms = exchange_correlation(c, fft, rho, tau)?;
    local_potential_with(c, fft, rho, q, terms.potential, terms.kinetic_potential)
}
/// The local potential of the density `rho` and the moments `q` in the scalar `R` of the crystal:
/// the electrostatics added to the exchange-correlation potentials `xc` (and a meta-GGA's kinetic
/// ones) given, and every channel symmetrized. The real-time Hartree kernel passes the ground
/// state's potentials, masking the exchange-correlation term.
pub(crate) fn local_potential_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    q: &[Complex<R>],
    xc: Buffer<R>,
    kinetic: Option<Buffer<R>>,
) -> Result<LocalPotential<R>> {
    let n = c.grid.index.points();
    let mut total = c.context.allocate::<R>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = if c.spinor {
            rho[k]
        } else {
            (0..c.spins).map(|s| rho[s * n + k]).sum()
        };
    }
    let electro = electrostatic_in(c, fft, total.as_slice(), q)?;
    let (mut xc, mut kinetic) = (xc, kinetic);
    if c.spinor && !c.time_reversal {
        let mut work = c.context.allocate::<R>(4 * n)?;
        work.as_mut_slice().copy_from_slice(xc.as_slice());
        for k in 0..n {
            work.as_mut_slice()[k] += electro.potential.as_slice()[k];
        }
        sym_pauli_fields(c, work.as_slice(), xc.as_mut_slice())?;
        if let Some(v) = &mut kinetic {
            work.as_mut_slice().copy_from_slice(v.as_slice());
            sym_pauli_fields(c, work.as_slice(), v.as_mut_slice())?;
        }
    } else {
        // Every channel's potential is complete before any is averaged: a spin flip averages
        // the two channels with each other.
        let channels = c.field_channels();
        let mut work = c.context.allocate::<R>(channels * n)?;
        for s in 0..channels {
            for k in 0..n {
                work.as_mut_slice()[s * n + k] = xc.as_slice()[s * n + k]
                    + if !c.spinor || s == 0 {
                        electro.potential.as_slice()[k]
                    } else {
                        R::ZERO
                    };
            }
        }
        sym_spin_fields(c, work.as_slice(), xc.as_mut_slice())?;
        if let Some(v) = &mut kinetic {
            work.as_mut_slice().copy_from_slice(v.as_slice());
            sym_spin_fields(c, work.as_slice(), v.as_mut_slice())?;
        }
    }
    Ok(LocalPotential {
        local: xc,
        moments: electro.moments,
        kinetic,
    })
}
/// [`local_potential`] with the exchange-correlation potentials `xc` (and a meta-GGA's kinetic
/// ones) given: the electrostatics of `rho` and `q` added and the fields symmetrized.
pub(crate) fn local_potential_with(
    c: &Crystal,
    fft: &mut GridFft,
    rho: &[f64],
    q: &[C64],
    xc: Buffer<f64>,
    kinetic: Option<Buffer<f64>>,
) -> Result<LocalPotential> {
    if let GridFft::Float64(fft) = fft {
        return local_potential_in(c, fft, rho, q, xc, kinetic);
    }
    let n = c.grid.index.points();
    let mut total = c.context.allocate::<f64>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = if c.spinor {
            rho[k]
        } else {
            (0..c.spins).map(|s| rho[s * n + k]).sum()
        };
    }
    let electro = electrostatic(c, fft, total.as_slice(), q)?;
    let (mut xc, mut kinetic) = (xc, kinetic);
    if c.spinor && !c.time_reversal {
        let mut work = c.context.allocate::<f64>(4 * n)?;
        work.as_mut_slice().copy_from_slice(xc.as_slice());
        for k in 0..n {
            work.as_mut_slice()[k] += electro.potential.as_slice()[k];
        }
        sym_pauli_fields(c, work.as_slice(), xc.as_mut_slice())?;
        if let Some(v) = &mut kinetic {
            work.as_mut_slice().copy_from_slice(v.as_slice());
            sym_pauli_fields(c, work.as_slice(), v.as_mut_slice())?;
        }
    } else {
        // Every channel's potential is complete before any is averaged: a spin flip averages
        // the two channels with each other.
        let channels = c.field_channels();
        let mut work = c.context.allocate::<f64>(channels * n)?;
        for s in 0..channels {
            for k in 0..n {
                work.as_mut_slice()[s * n + k] = xc.as_slice()[s * n + k]
                    + if !c.spinor || s == 0 {
                        electro.potential.as_slice()[k]
                    } else {
                        0.
                    };
            }
        }
        sym_spin_fields(c, work.as_slice(), xc.as_mut_slice())?;
        if let Some(v) = &mut kinetic {
            work.as_mut_slice().copy_from_slice(v.as_slice());
            sym_spin_fields(c, work.as_slice(), v.as_mut_slice())?;
        }
    }
    Ok(LocalPotential {
        local: xc,
        moments: electro.moments,
        kinetic,
    })
}
