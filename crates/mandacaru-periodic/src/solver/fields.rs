use super::*;

pub(crate) fn sym_field(c: &Crystal, field: &[f64], out: &mut [f64]) {
    if c.permutations.is_empty() {
        out.copy_from_slice(field);
        return;
    }
    for k in 0..field.len() {
        out[k] =
            c.permutations.iter().map(|p| field[p[k]]).sum::<f64>() / c.permutations.len() as f64;
    }
}

/// Returns `sigma_TR * det(R) R` for every kept magnetic operation when `c.permutations` is
/// nonempty (each entry maps axial vectors `m`, `v_spin`, `tau_vec`, `d_k` from the crystal
/// frame to its star image).
pub(crate) fn magnetic_axial_rotations(c: &Crystal) -> Result<Vec<nalgebra::Matrix3<f64>>> {
    let description = c.description.as_ref().ok_or_else(|| {
        invalid("symmetrizing magnetic spinor fields requires the setup description")
    })?;
    let group = description.point_group.as_ref().ok_or_else(|| {
        invalid("symmetrizing magnetic spinor fields requires the point group rotations")
    })?;
    let flags = description
        .operations
        .as_ref()
        .and_then(|o| o.anti_unitary.as_ref())
        .ok_or_else(|| {
            invalid("symmetrizing magnetic spinor fields requires anti_unitary operation flags")
        })?;
    if group.len() != c.permutations.len() || flags.len() != c.permutations.len() {
        return Err(invalid(
            "magnetic spinor symmetry operations do not match the crystal's permutations",
        ));
    }
    Ok(group
        .rotations()
        .iter()
        .zip(flags)
        .map(|(r, &anti)| r * (r.determinant() * if anti { -1. } else { 1. }))
        .collect())
}

/// Symmetrizes a 4-component spinor Pauli field `[n_or_v0, mx_or_vx, my_or_vy, mz_or_vz]` (`4 * n`)
/// under the magnetic little group: channel 0 as a scalar, channels 1..4 as an axial vector
/// transformed by `sigma_TR * det(R) R` (`sigma_TR = -1` for anti-unitary `T * g`, `+1` for unitary `g`).
pub(crate) fn sym_pauli_fields(c: &Crystal, fields: &[f64], out: &mut [f64]) -> Result<()> {
    let n = c.grid.index.points();
    if fields.len() != 4 * n || out.len() != 4 * n {
        return Err(invalid("spinor Pauli fields must match 4 * grid points"));
    }
    if c.permutations.is_empty() {
        out.copy_from_slice(fields);
        return Ok(());
    }
    sym_field(c, &fields[..n], &mut out[..n]);
    let axial_t: Vec<nalgebra::Matrix3<f64>> = magnetic_axial_rotations(c)?
        .into_iter()
        .map(|m| m.transpose())
        .collect();
    let inv_n = 1. / c.permutations.len() as f64;
    for k in 0..n {
        let mut sum = nalgebra::Vector3::<f64>::zeros();
        for (perm, m_t) in c.permutations.iter().zip(&axial_t) {
            let p = perm[k];
            sum +=
                m_t * nalgebra::Vector3::new(fields[n + p], fields[2 * n + p], fields[3 * n + p]);
        }
        let avg = sum * inv_n;
        out[n + k] = avg[0];
        out[2 * n + k] = avg[1];
        out[3 * n + k] = avg[2];
    }
    Ok(())
}
pub(crate) fn reciprocal(c: &Crystal, fft: &mut Fft3, input: &[f64]) -> Result<Buffer<C64>> {
    let mut out = c.context.allocate::<C64>(input.len())?;
    for (a, &b) in out.as_mut_slice().iter_mut().zip(input) {
        *a = C64::new(b, 0.);
    }
    fft.transform(out.as_mut_slice(), false)?;
    for (k, v) in out.as_mut_slice().iter_mut().enumerate() {
        *v *= c.phase.as_slice()[k] * c.grid.index.dv();
    }
    Ok(out)
}
pub(super) fn inverse(c: &Crystal, fft: &mut Fft3, input: &[C64]) -> Result<Buffer<f64>> {
    let mut out = c.context.allocate::<C64>(input.len())?;
    for (k, value) in input.iter().enumerate() {
        out.as_mut_slice()[k] = value * c.phase.as_slice()[k].conj() / c.grid.index.dv();
    }
    fft.transform(out.as_mut_slice(), true)?;
    let mut real = c.context.allocate::<f64>(input.len())?;
    for (r, v) in real.as_mut_slice().iter_mut().zip(out.as_slice()) {
        *r = v.re;
    }
    Ok(real)
}
pub(crate) fn derivative_into(
    c: &Crystal,
    fft: &mut Fft3,
    input: &[f64],
    axis: usize,
    work: &mut [C64],
    out: &mut [f64],
) -> Result<()> {
    let n = c.grid.index.points();
    if input.len() != n || work.len() != n || out.len() != n {
        return Err(invalid("derivative buffer lengths must match grid"));
    }
    for (k, value) in input.iter().enumerate() {
        work[k] = C64::new(*value, 0.);
    }
    fft.transform(work, false)?;
    for k in 0..n {
        work[k] *= C64::new(0., c.xc_wave.as_slice()[axis * n + k]);
    }
    fft.transform(work, true)?;
    for k in 0..n {
        out[k] = work[k].re;
    }
    Ok(())
}

/// The crystal's spectral derivative as a [`GradientOperator`] (one complex work field).
pub(crate) struct Spectral<'a> {
    c: &'a Crystal,
    fft: &'a mut Fft3,
    work: Buffer<C64>,
}

impl<'a> Spectral<'a> {
    pub(crate) fn new(c: &'a Crystal, fft: &'a mut Fft3) -> Result<Self> {
        let work = c.context.allocate::<C64>(c.grid.index.points())?;
        Ok(Self { c, fft, work })
    }
}

impl GradientOperator for Spectral<'_> {
    fn derivative(&mut self, field: &[f64], axis: usize, out: &mut [f64]) -> Result<()> {
        derivative_into(self.c, self.fft, field, axis, self.work.as_mut_slice(), out)
    }
}

pub(super) struct Electro {
    pub(super) potential: Buffer<f64>,
    pub(super) moments: Buffer<C64>,
}
pub(crate) fn electrostatic_energy(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    q: &[C64],
) -> Result<f64> {
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = n as f64 * c.grid.index.dv();
    let rho = reciprocal(c, fft, rho)?;
    let mut hats = c.context.allocate::<C64>(n)?;
    let mut staged = c.context.allocate::<C64>(n)?;
    let mut energy = c.eion + c.ion_constant;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = c.hats.slice(a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
    }
    for k in 0..n {
        energy += c.kernel.as_slice()[k]
            * (0.5 * rho.as_slice()[k].norm_sqr()
                + (rho.as_slice()[k].conj() * (hats.as_slice()[k] + c.ion.as_slice()[k])).re)
            / volume;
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
pub(super) fn electrostatic(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    q: &[C64],
) -> Result<Electro> {
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = n as f64 * c.grid.index.dv();
    let rho = reciprocal(c, fft, rho)?;
    let mut hats = c.context.allocate::<C64>(n)?;
    // One channel at a time: a stack on disk is read into this one reusable row.
    let mut staged = c.context.allocate::<C64>(n)?;
    let mut potential = c.context.allocate::<C64>(n)?;
    let mut moments = c.context.allocate::<C64>(h)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = c.hats.slice(a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
        moments.as_mut_slice()[a] = (0..n)
            .map(|k| c.kernel.as_slice()[k] * rho.as_slice()[k].conj() * table[k])
            .sum::<C64>()
            / volume;
    }
    for k in 0..n {
        potential.as_mut_slice()[k] =
            c.kernel.as_slice()[k] * (rho.as_slice()[k] + hats.as_slice()[k] + c.ion.as_slice()[k]);
    }
    for a in 0..h {
        moments.as_mut_slice()[a] += (0..h)
            .map(|b| q[b].conj() * c.u.as_slice()[b * h + a])
            .sum::<C64>()
            + c.uion.as_slice()[a].conj()
            + c.linear.as_slice()[a];
    }
    Ok(Electro {
        potential: inverse(c, fft, potential.as_slice())?,
        moments,
    })
}
pub(crate) fn exchange_correlation(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    tau: Option<&[f64]>,
) -> Result<crate::fields::Terms> {
    if c.spinor {
        return crate::spinor::exchange_correlation(c, fft, rho, tau);
    }
    crate::fields::evaluate(c, fft, rho, tau, c.spins)
}
pub(crate) struct LocalPotential {
    pub(crate) local: Buffer<f64>,
    pub(crate) moments: Buffer<C64>,
    pub(crate) kinetic: Option<Buffer<f64>>,
}
pub(crate) fn local_potential(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    q: &[C64],
    tau: Option<&[f64]>,
) -> Result<LocalPotential> {
    let terms = exchange_correlation(c, fft, rho, tau)?;
    local_potential_with(c, fft, rho, q, terms.potential, terms.kinetic_potential)
}
/// [`local_potential`] with the exchange-correlation potentials `xc` (and a meta-GGA's kinetic
/// ones) given: the electrostatics of `rho` and `q` added and the fields symmetrized. The
/// real-time Hartree kernel passes the ground state's, masking the exchange-correlation term.
pub(crate) fn local_potential_with(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    q: &[C64],
    xc: Buffer<f64>,
    kinetic: Option<Buffer<f64>>,
) -> Result<LocalPotential> {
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
        let mut work = c.context.allocate::<f64>(n)?;
        for s in 0..c.field_channels() {
            for k in 0..n {
                work.as_mut_slice()[k] = xc.as_slice()[s * n + k]
                    + if !c.spinor || s == 0 {
                        electro.potential.as_slice()[k]
                    } else {
                        0.
                    };
            }
            sym_field(
                c,
                work.as_slice(),
                &mut xc.as_mut_slice()[s * n..(s + 1) * n],
            );
            if let Some(v) = &mut kinetic {
                work.as_mut_slice()
                    .copy_from_slice(&v.as_slice()[s * n..(s + 1) * n]);
                sym_field(
                    c,
                    work.as_slice(),
                    &mut v.as_mut_slice()[s * n..(s + 1) * n],
                );
            }
        }
    }
    Ok(LocalPotential {
        local: xc,
        moments: electro.moments,
        kinetic,
    })
}
