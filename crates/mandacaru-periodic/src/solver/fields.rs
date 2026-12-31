use super::*;
use crate::real::PeriodicReal;
use num_complex::Complex;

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

/// The potential of the open-space interaction of a cluster in its box
/// ([`super::open::OpenCoulomb`]) of the charge `charge`, in reciprocal samples of the grid (the
/// charge of a real field: only its real part is solved), as reciprocal samples.
fn open_potential_g<R: PeriodicReal>(
    c: &Crystal<R>,
    open: &super::open::OpenCoulomb<R>,
    fft: &mut Fft3<R>,
    charge: &[Complex<R>],
) -> Result<Buffer<Complex<R>>> {
    let real = inverse_in(c, fft, charge)?;
    let potential = open.potential(real.as_slice())?;
    reciprocal_in(c, fft, potential.as_slice())
}

/// `charge` (reciprocal samples of a real field) as the weights `conj(K charge) / volume` that
/// contract the electrostatic derivative tables into forces: through the crystal's kernel, or, for
/// a cluster in its box, through its open-space potential.
pub(crate) fn weigh_by_coulomb<R: PeriodicReal>(
    c: &Crystal<R>,
    charge: &mut [Complex<R>],
) -> Result<()> {
    let n = c.grid.index.points();
    if charge.len() != n {
        return Err(invalid("the charge must be given on the crystal's grid"));
    }
    let volume = R::constant(n as f64 * c.grid.index.dv());
    match &c.open {
        None => {
            for (w, kernel) in charge.iter_mut().zip(c.kernel.as_slice()) {
                *w = w.conj() * (*kernel / volume);
            }
        }
        Some(open) => {
            let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
            let potential = open_potential_g(c, open, &mut fft, charge)?;
            for (w, v) in charge.iter_mut().zip(potential.as_slice()) {
                *w = v.conj().scale(R::constant(1.) / volume);
            }
        }
    }
    Ok(())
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
    if let Some(open) = &c.open {
        // A cluster in its box: `Re conj(V) (rho / 2 + hats + ion)` with `V` the open-space
        // potential of the density, for the kernel's `K (|rho|^2 / 2 + Re conj(rho) (hats + ion))`.
        let potential = open_potential_g(c, open, fft, rho.as_slice())?;
        for k in 0..n {
            energy.add(
                (potential.as_slice()[k].conj()
                    * (rho.as_slice()[k].scale(half) + hats.as_slice()[k] + c.ion.as_slice()[k]))
                    .re
                    / volume,
            );
        }
    } else {
        for k in 0..n {
            energy.add(
                c.kernel.as_slice()[k]
                    * (half * rho.as_slice()[k].norm_sqr()
                        + (rho.as_slice()[k].conj() * (hats.as_slice()[k] + c.ion.as_slice()[k]))
                            .re)
                    / volume,
            );
        }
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
    // A cluster in its box: the open-space potential of the density alone, which the moments
    // contract with the shapes in place of the kernel's product.
    let density_potential = c
        .open
        .as_ref()
        .map(|open| open_potential_g(c, open, fft, rho.as_slice()))
        .transpose()?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
        moments.as_mut_slice()[a] = match &density_potential {
            Some(v) => (0..n)
                .map(|k| v.as_slice()[k].conj() * table[k])
                .sum::<Complex<R>>(),
            None => (0..n)
                .map(|k| rho.as_slice()[k].conj().scale(c.kernel.as_slice()[k]) * table[k])
                .sum::<Complex<R>>(),
        } / volume;
    }
    let mut potential = if let Some(open) = &c.open {
        for k in 0..n {
            potential.as_mut_slice()[k] =
                rho.as_slice()[k] + hats.as_slice()[k] + c.ion.as_slice()[k];
        }
        let charge = inverse_in(c, fft, potential.as_slice())?;
        open.potential(charge.as_slice())?
    } else {
        for k in 0..n {
            potential.as_mut_slice()[k] =
                (rho.as_slice()[k] + hats.as_slice()[k] + c.ion.as_slice()[k])
                    .scale(c.kernel.as_slice()[k]);
        }
        inverse_in(c, fft, potential.as_slice())?
    };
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
            let sum_c = if k == 0 && excess_e.abs() > 0.0 {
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
        let fp = solvation_fingerprint(&rho_elec_f64, q, excess_e);
        let solv = solve_warm(
            c,
            &mut fft64,
            model,
            &rho_elec_f64,
            &rho_tot_real,
            &phi_vac_f64,
            Some(fp),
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

/// Fast deterministic fingerprint of `(rho_elec, q, excess_e)` to reuse a cached GPE solve
/// within the same SCF iteration (eliminating redundant GPE solves during energy/reporting).
fn solvation_fingerprint<R: PeriodicReal>(
    rho_elec: &[f64],
    q: &[Complex<R>],
    excess_e: f64,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bits: u64| {
        *h ^= bits;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, excess_e.to_bits());
    mix(&mut h, rho_elec.len() as u64);
    for &v in rho_elec {
        mix(&mut h, v.to_bits());
    }
    for &qi in q {
        mix(&mut h, qi.re.report().to_bits());
        mix(&mut h, qi.im.report().to_bits());
    }
    h
}

/// The solvent's generalized Poisson solve, started from the crystal's last solved potential.
fn solve_warm<R: PeriodicReal>(
    c: &Crystal<R>,
    fft64: &mut Fft3,
    model: &crate::solvation::SolventModel,
    rho_elec: &[f64],
    rho_tot: &[f64],
    phi_vac: &[f64],
    fingerprint: Option<u64>,
) -> Result<crate::solvation::SolvationPotentials> {
    let mut guess = c
        .solvation_guess
        .lock()
        .map_err(|_| crate::invalid("the solvent's starting potential is poisoned"))?;
    let start: Option<&[f64]> = (!guess.is_empty()).then_some(guess.as_slice());
    let solv = crate::solvation::solve_solvation(
        &c.grid, fft64, model, rho_elec, rho_tot, phi_vac, start,
    )?;
    guess.clear();
    guess.extend_from_slice(&solv.phi_solv);
    drop(guess);
    if let Some(fp) = fingerprint {
        if let Ok(mut cache) = c.solvation_cache.lock() {
            *cache = Some((fp, solv.state.clone()));
        }
    }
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
    let rho_elec_f64: Vec<f64> = rho_total.iter().map(|v| (*v).report()).collect();
    let excess_e = f64::from_bits(
        c.solvation_excess_electrons
            .load(std::sync::atomic::Ordering::Relaxed),
    );
    let fp = solvation_fingerprint(&rho_elec_f64, q, excess_e);
    if let Ok(cache) = c.solvation_cache.lock() {
        if let Some((cached_fp, state)) = cache.as_ref() {
            if *cached_fp == fp {
                return Ok(Some(state.clone()));
            }
        }
    }
    let n = c.grid.index.points();
    let h = c.channels;
    let dv = c.grid.index.dv();
    let mut fft64 = Fft3::new(&c.context, c.grid.index.shape())?;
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
    if excess_e.abs() > 0.0 {
        rho_tot_hat[0] = C64::new(excess_e, 0.0);
    }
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
    let phi_vac_real: Vec<f64> = match &c.open {
        // A cluster in its box: the potential of the total charge in open space.
        Some(open) => {
            let charge: Vec<R> = rho_tot_real.iter().map(|&v| R::constant(v)).collect();
            open.potential(&charge)?
                .as_slice()
                .iter()
                .map(|v| v.report())
                .collect()
        }
        None => phi_vac_work.iter().map(|z| z.re).collect(),
    };
    let solv = solve_warm(
        c,
        &mut fft64,
        model,
        &rho_elec_f64,
        &rho_tot_real,
        &phi_vac_real,
        Some(fp),
    )?;
    Ok(Some(solv.state))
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
