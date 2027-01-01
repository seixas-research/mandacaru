//! The analytic stress of a converged plane-wave state, at a FIXED set of plane waves.
//!
//! `g_ab = dF / d eps_ab` of the Mermin free energy for the strain `x -> (1 + eps) x` with the
//! coefficients `c` of the plane waves held fixed (`q = k + G -> (1 - eps^T) q`, so every phase
//! `q . R_a` and the grid products `q . r` are invariant), at the output density and the
//! re-diagonalized bands of [`Frozen`]; `sigma_ab = (g_ab + g_ba) / (2 Omega)`. The terms:
//!
//! * kinetic: `d (|q|^2 / 2) / d eps_ab = -q_a q_b`;
//! * projectors: `P ~ Omega^(-1/2) beta(|q|) Y_lm(q^) exp(-i q . R_a)`, so
//!   `dP / d eps_ab = -P delta_ab / 2 + Omega^(-1/2) [beta' (-q_a q_b / |q|) Y - beta q_a
//!   (d_b Y)] (-i)^l exp(-i q . R_a)`, contracted as `2 Re sum f conj(dP^H c) [(D_ion + sum w B -
//!   eps dS) P^H c]`;
//! * the short-range ionic potential at fixed node values: `dv sum_G Re conj(F(G)) dV(G)` with
//!   `dV / d eps_ab = -(1 / Omega) t'(|G|) G_a G_b / |G| sum_a exp(-i G . R_a)` (its `1/Omega` and
//!   the `dv` Jacobian cancel);
//! * the node values of the density, `rho_i = |sum c exp(i q . r_i)|^2 / Omega`, scale as `1 /
//!   Omega`: `-delta_ab dv sum_i rho_i (v_ee + v_xc + v_sr)_i`;
//! * the electrostatics, the dense sums, the ion constants and the exchange-correlation at fixed
//!   node values: the orbital crystal's own strain terms (`stress_terms::Strain` of
//!   [`StrainSetup`], built without an orbital basis).
//!
//! The number of plane waves of a cutoff changes with the cell, so this stress and the slope of
//! the energy at a fixed cutoff differ by the incompleteness of the basis (the Pulay stress of the
//! basis change); it vanishes as the cutoff grows.

use super::{
    forces::{
        components, point_group, spin_blocks, symmetrize_tensor, Converged, Frozen, Geometry,
    },
    projectors::{column_tables, spin_orbit_tables},
    scf::total_density,
};
use crate::{
    invalid,
    real::PeriodicReal,
    setup::spheres::Projector,
    setup::strain_provider::{StrainFields, StrainSetup, XcFields},
    stress_terms::{electrostatic, Strain},
};
use mandacaru_math::{
    angular::complex_gradient,
    fft::{frequency, Fft3},
    Result,
};
use mandacaru_paw::{multipole::harmonic, reciprocal_tables::RadialTable};
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64};
use std::{collections::HashMap, f64::consts::PI};

/// The kinetic cutoff (Hartree) from which the stress of the fixed set of plane waves is within
/// 0.1 GPa of the converged-basis stress for diamond silicon: the estimate
/// `(2 / 3) (E_cut / Omega) dF / dE_cut` of the basis-change stress, measured from the free energy
/// at 6 to 16 Ha (Gamma, LDA, `lda-sr`): 3.3, 0.47 and 0.22 GPa at 7, 9 and 11 Ha, 0.04 GPa at
/// 12 Ha and 0.008 GPa at 13 Ha. Harder datasets need more; a run below it is told so.
pub const STRESS_CUTOFF: f64 = 12.;

type Tensor<R> = [[R; 3]; 3];

fn zero<R: PeriodicReal>() -> Tensor<R> {
    [[R::ZERO; 3]; 3]
}

/// `-sum f |c|^2 q_a q_b`.
fn kinetic_term<R: PeriodicReal>(c: &Converged<'_, R>, f: &Frozen<R>) -> Result<Tensor<R>> {
    let mut out = zero::<R>();
    let nk = c.medium.points.len();
    for (t, vector) in f.vectors.iter().enumerate() {
        let k = t % nk;
        let momenta = c.basis.sphere(k).cartesian::<R>(&c.medium.context)?;
        // The rows of a spinor are its two components one after the other, each on the k-point's
        // plane waves.
        let waves = momenta.as_slice().len() / 3;
        for (band, column) in vector.column_iter().enumerate() {
            let weight = c.medium.points[k].weight * f.occupations[t][band];
            for (g, z) in column.iter().enumerate() {
                let g = g % waves;
                let q = &momenta.as_slice()[3 * g..3 * g + 3];
                let w = weight * z.norm_sqr();
                for a in 0..3 {
                    for b in 0..3 {
                        out[a][b] -= w * q[a] * q[b];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The strain derivative of the projections of one k-point, nine `n_G x p` matrices (row `a * 3
/// + b`), each entry rounded once to `R`.
fn projection_strain<R: PeriodicReal>(
    c: &Converged<'_, R>,
    projectors: &[Projector],
    columns: &[&RadialTable],
    k: usize,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let setup = c.setup;
    let ctx = &c.medium.context;
    let scale = 1. / setup.lattice.determinant().abs().sqrt();
    let waves = c.basis.sphere(k).cartesian::<f64>(ctx)?;
    let waves: Vec<[f64; 3]> = waves
        .as_slice()
        .chunks_exact(3)
        .map(|w| [w[0], w[1], w[2]])
        .collect();
    let lengths: Vec<f64> = waves
        .iter()
        .map(|w| (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt())
        .collect();
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut out = vec![DMatrix::from_element(waves.len(), projectors.len(), zero); 9];
    type Angular = (Vec<Complex64>, Vec<[Complex64; 3]>);
    let mut harmonics: HashMap<(usize, i32), Angular> = HashMap::new();
    for (column, projector) in projectors.iter().enumerate() {
        let (l, m) = (projector.l, projector.m);
        let (ylm, gradient) = harmonics.entry((l, m)).or_insert_with(|| {
            let ylm = waves
                .iter()
                .zip(&lengths)
                .map(|(w, &length)| {
                    let direction = if length > 1e-12 {
                        [w[0] / length, w[1] / length, w[2] / length]
                    } else {
                        [0., 0., 1.]
                    };
                    harmonic(l, m, direction, false)
                })
                .collect();
            let gradient = waves.iter().map(|&w| complex_gradient(l, m, w)).collect();
            (ylm, gradient)
        });
        let phase_l = Complex64::new(0., -1.).powi(l as i32);
        let center = projector.center;
        for (g, (w, &length)) in waves.iter().zip(&lengths).enumerate() {
            let (s, ds) = columns[column].table.value_slope(length)?;
            let angle = -(w[0] * center[0] + w[1] * center[1] + w[2] * center[2]);
            let base = Complex64::from_polar(scale, angle) * phase_l;
            let radial = if length > 1e-12 { ds / length } else { 0. };
            for a in 0..3 {
                for b in 0..3 {
                    let mut value = ylm[g] * (-radial * w[a] * w[b]) + gradient[g][b] * (-s * w[a]);
                    if a == b {
                        value += ylm[g] * (-0.5 * s);
                    }
                    let value = base * value;
                    out[3 * a + b][(g, column)] =
                        Complex::new(R::constant(value.re), R::constant(value.im));
                }
            }
        }
    }
    Ok(out)
}

/// The projector term of the strain, reusing precomputed per-k scalar `proj_strain[k]` across
/// spin channels and exact exchange.
fn projector_term<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    proj_strain: &[Vec<DMatrix<Complex<R>>>],
) -> Result<Tensor<R>> {
    let ctx = &c.medium.context;
    let spinor = c.medium.spinor;
    let so_columns = if spinor && c.spin_orbit.is_some() {
        spin_orbit_tables(c.setup, c.tables)?
    } else {
        Vec::new()
    };
    let mut out = zero::<R>();
    let nk = c.medium.points.len();
    for (t, vector) in f.vectors.iter().enumerate() {
        let k = t % nk;
        let parts = components(vector, spinor);
        let (waves, bands) = (parts[0].nrows(), vector.ncols());
        let p = c.setup.projectors.len();
        let _held = ctx.reserve(
            9usize
                .saturating_mul(waves)
                .saturating_mul(so_columns.len())
                .saturating_mul(std::mem::size_of::<Complex<R>>()),
        )?;
        let amplitudes: Vec<DMatrix<Complex<R>>> = parts
            .iter()
            .map(|part| c.projections.matrix(k).adjoint() * part)
            .collect();
        let mut y: Vec<DMatrix<Complex<R>>> = amplitudes
            .iter()
            .map(|a| {
                let coupled = &f.couples[t / nk] * a;
                let overlapped = &f.augmentation * a;
                DMatrix::from_fn(p, bands, |j, band| {
                    coupled[(j, band)] - overlapped[(j, band)].scale(f.eigenvalues[t][band])
                })
            })
            .collect();
        if let Some(blocks) = &f.hubbard_blocks {
            for (to, extra) in y.iter_mut().zip(spin_blocks(blocks, &amplitudes)) {
                *to += extra;
            }
        }
        let strain = &proj_strain[k];
        // The spin-orbit projectors, their strain and `W` applied to their amplitudes.
        let so = match c.spin_orbit.filter(|_| spinor) {
            Some(term) => {
                let sa: Vec<DMatrix<Complex<R>>> = parts
                    .iter()
                    .map(|part| term.projections.matrix(k).adjoint() * part)
                    .collect();
                let strain = projection_strain(c, &c.setup.spin_orbit_projectors, &so_columns, k)?;
                Some((spin_blocks(&term.blocks, &sa), strain))
            }
            None => None,
        };
        for a in 0..3 {
            for b in 0..3 {
                for (s, part) in parts.iter().enumerate() {
                    let da = strain[3 * a + b].adjoint() * part;
                    for band in 0..bands {
                        let weight = c.medium.points[k].weight * f.occupations[t][band];
                        let mut sum = R::ZERO;
                        for j in 0..p {
                            sum += (da[(j, band)].conj() * y[s][(j, band)]).re;
                        }
                        out[a][b] += R::constant(2.) * weight * sum;
                    }
                    if let Some((ys, so_strain)) = &so {
                        let da = so_strain[3 * a + b].adjoint() * part;
                        for band in 0..bands {
                            let weight = c.medium.points[k].weight * f.occupations[t][band];
                            let mut sum = R::ZERO;
                            for j in 0..da.nrows() {
                                sum += (da[(j, band)].conj() * ys[s][(j, band)]).re;
                            }
                            out[a][b] += R::constant(2.) * weight * sum;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The strain derivative of the exact exchange of a screened hybrid at the fixed coefficients,
/// reusing the precomputed per-k `proj_strain[k]`.
fn exchange_term<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    proj_strain: &[Vec<DMatrix<Complex<R>>>],
    fft: &mut Fft3<R>,
) -> Result<Tensor<R>> {
    let nk = c.medium.points.len();
    let mut strain = Vec::with_capacity(f.vectors.len());
    for (t, vector) in f.vectors.iter().enumerate() {
        let moved = &proj_strain[t % nk];
        let components = if c.medium.spinor { 2 } else { 1 };
        strain.push(
            moved
                .iter()
                .map(|d| super::exchange::project_stacked(d, vector, components))
                .collect(),
        );
    }
    super::exchange::stress(
        c.medium,
        c.basis,
        c.projections,
        fft,
        &f.vectors,
        &f.occupations,
        super::exchange::Divergence::of(c.options.exxdiv_treatment, c.setup.pins.truncation),
        &strain,
    )
}

/// The short-range local potential: its `t'` term at fixed node values (reusing `f.density_g`
/// directly without re-FFTing `total_rho`), and the node variation of the density against
/// `v_ee + v_xc + v_sr`.
fn local_term<R: PeriodicReal>(c: &Converged<'_, R>, f: &Frozen<R>) -> Result<Tensor<R>> {
    let setup = c.setup;
    let shape = setup.grid.index.shape();
    let total = setup.grid.index.points();
    let volume = setup.lattice.determinant().abs();
    let inverse = setup
        .lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice matrix"))?;
    let reciprocal = 2. * PI * inverse.transpose();
    let spins = c.medium.spins;
    let total_rho = total_density(c.density, spins, total);
    let dv = R::constant(c.medium.grid.index.dv());
    let phase = c.medium.phase.as_slice();
    let mut out = zero::<R>();
    let mut at = 0;
    for ix in 0..shape[0] {
        for iy in 0..shape[1] {
            for iz in 0..shape[2] {
                let g = reciprocal
                    * nalgebra::Vector3::new(
                        frequency(ix, shape[0]),
                        frequency(iy, shape[1]),
                        frequency(iz, shape[2]),
                    );
                let length = g.norm();
                let density_dv = f.density_g[at].conj() * phase[at];
                at += 1;
                if length < 1e-12 {
                    continue;
                }
                for (atom, &species) in setup.atoms_species.iter().enumerate() {
                    if setup.is_ghost(atom) {
                        continue;
                    }
                    let center = setup.centers[atom];
                    let angle = -(g[0] * center[0] + g[1] * center[1] + g[2] * center[2]);
                    let (_, slope) = c.tables[species].local.value_slope(length)?;
                    let value = Complex64::from_polar(slope / (volume * length), angle);
                    for a in 0..3 {
                        for b in 0..3 {
                            let d = value * (-g[a] * g[b]);
                            let d = Complex::new(R::constant(d.re), R::constant(d.im));
                            out[a][b] += (density_dv * d).re;
                        }
                    }
                }
            }
        }
    }
    // The node values scale as 1 / Omega: -delta_ab dv sum_i rho_i (local + v_sr)_i.
    // Grid sums of tens of thousands of terms: compensated at float32 (the same bits as adding in
    // order at float64).
    let mut sum = mandacaru_math::Accumulator::new(R::ZERO);
    for (rho, v) in c.density.iter().zip(&f.local) {
        sum.add(*rho * *v);
    }
    for (rho, sr) in total_rho.iter().zip(c.v_sr) {
        sum.add(*rho * *sr);
    }
    // A meta-GGA's kinetic-energy density scales as 1 / Omega too.
    if let (Some(tau), Some((blocks, _))) = (c.tau, &f.kinetic) {
        for (s, block) in blocks.iter().enumerate() {
            for (t, v) in tau[s * total..(s + 1) * total].iter().zip(block) {
                sum.add(*t * *v);
            }
        }
    }
    let node = dv * sum.total();
    for (a, row) in out.iter_mut().enumerate() {
        row[a] -= node;
    }
    Ok(out)
}

/// A meta-GGA's `v_tau` against the strain of the gradients: `tau = 1/2 sum f |grad psi|^2` with
/// `grad -> (1 - eps) grad` gives `-int v_tau sum f Re(d_a psi^* d_b psi)`, formed band by band
/// from the three boxes of `i q_c c` (the nodes' `N` and the normalization of the density).
fn kinetic_density_term<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    fft: &mut Fft3<R>,
) -> Result<Tensor<R>> {
    let mut out = zero::<R>();
    let Some((blocks, _)) = &f.kinetic else {
        return Ok(out);
    };
    let ctx = &c.medium.context;
    let nk = c.medium.points.len();
    let volume = R::constant(c.setup.lattice.determinant().abs());
    if c.medium.spinor {
        return spinor_kinetic_density_term(c, f, fft, blocks, volume);
    }
    for (t, vector) in f.vectors.iter().enumerate() {
        let (k, s) = (t % nk, t / nk);
        let sphere = c.basis.sphere(k);
        let momenta = c
            .basis
            .momenta(k)
            .ok_or_else(|| invalid("the basis holds no k + G"))?;
        let (n, bands) = vector.shape();
        let box_len = sphere.box_len();
        let scale = R::constant(box_len as f64);
        let factor = scale * scale / volume;
        let dv = R::constant(c.medium.grid.index.dv());
        let mut boxes = ctx.allocate::<Complex<R>>(3 * box_len)?;
        let mut source = vec![Complex::new(R::ZERO, R::ZERO); n];
        for band in 0..bands {
            let weight = c.medium.points[k].weight * f.occupations[t][band];
            if weight == R::ZERO {
                continue;
            }
            let column = &vector.as_slice()[band * n..(band + 1) * n];
            for axis in 0..3 {
                for ((to, from), q) in source.iter_mut().zip(column).zip(momenta.chunks_exact(3)) {
                    *to = Complex::new(-q[axis] * from.im, q[axis] * from.re);
                }
                let one = &mut boxes.as_mut_slice()[axis * box_len..(axis + 1) * box_len];
                sphere.scatter(1, &source, one)?;
                fft.transform(one, true)?;
            }
            let all = boxes.as_slice();
            for a in 0..3 {
                for b in a..3 {
                    let mut sum = mandacaru_math::Accumulator::new(R::ZERO);
                    for (j, &v) in blocks[s].iter().enumerate() {
                        let (ua, ub) = (all[a * box_len + j], all[b * box_len + j]);
                        sum.add(v * (ua.re * ub.re + ua.im * ub.im));
                    }
                    let value = weight * factor * dv * sum.total();
                    out[a][b] -= value;
                    if a != b {
                        out[b][a] -= value;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// [`kinetic_density_term`] of a spinor: `tau_c = 1/2 sum_a (d_a psi)^+ sigma_c (d_a psi)` with the
/// Pauli channels `c` of `v_tau` (`blocks`), so the strain gives `-int sum_c v_c Re(u^+ sigma_c w)`
/// of the gradients `u = d_a psi`, `w = d_b psi`.
fn spinor_kinetic_density_term<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    fft: &mut Fft3<R>,
    blocks: &[Vec<R>],
    volume: R,
) -> Result<Tensor<R>> {
    let mut out = zero::<R>();
    let ctx = &c.medium.context;
    let dv = R::constant(c.medium.grid.index.dv());
    for (k, vector) in f.vectors.iter().enumerate() {
        let sphere = c.basis.sphere(k);
        let momenta = c
            .basis
            .momenta(k)
            .ok_or_else(|| invalid("the basis holds no k + G"))?;
        let n = sphere.len();
        let box_len = sphere.box_len();
        let scale = R::constant(box_len as f64);
        let factor = scale * scale / volume;
        // The gradients of the two components along the three axes, one box each.
        let mut boxes = ctx.allocate::<Complex<R>>(6 * box_len)?;
        let mut source = vec![Complex::new(R::ZERO, R::ZERO); n];
        for band in 0..vector.ncols() {
            let weight = c.medium.points[k].weight * f.occupations[k][band];
            if weight == R::ZERO {
                continue;
            }
            for spin in 0..2 {
                let column =
                    &vector.as_slice()[band * 2 * n + spin * n..band * 2 * n + (spin + 1) * n];
                for axis in 0..3 {
                    for ((to, from), q) in
                        source.iter_mut().zip(column).zip(momenta.chunks_exact(3))
                    {
                        *to = Complex::new(-q[axis] * from.im, q[axis] * from.re);
                    }
                    let at = (spin * 3 + axis) * box_len;
                    let one = &mut boxes.as_mut_slice()[at..at + box_len];
                    sphere.scatter(1, &source, one)?;
                    fft.transform(one, true)?;
                }
            }
            let all = boxes.as_slice();
            let part = |spin: usize, axis: usize, j: usize| all[(spin * 3 + axis) * box_len + j];
            for a in 0..3 {
                for b in a..3 {
                    let mut sum = mandacaru_math::Accumulator::new(R::ZERO);
                    for j in 0..box_len {
                        let (ua, ub) = (part(0, a, j), part(1, a, j));
                        let (wa, wb) = (part(0, b, j), part(1, b, j));
                        let (cross, back) = (ua.conj() * wb, ub.conj() * wa);
                        let channels = [
                            (ua.conj() * wa).re + (ub.conj() * wb).re,
                            cross.re + back.re,
                            cross.im - back.im,
                            (ua.conj() * wa).re - (ub.conj() * wb).re,
                        ];
                        for (block, value) in blocks.iter().zip(channels) {
                            sum.add(block[j] * value);
                        }
                    }
                    let value = weight * factor * dv * sum.total();
                    out[a][b] -= value;
                    if a != b {
                        out[b][a] -= value;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `g_ab = dF / d eps_ab` of the converged state at the fixed plane-wave set, symmetrized to the
/// stress `sigma_ab = (g_ab + g_ba) / (2 Omega)` (Hartree per Bohr^3), reusing a shared
/// [`Geometry`] when both forces and stress are evaluated.
pub(super) fn stress<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    geometry: &Geometry,
    fft: &mut Fft3<R>,
) -> Result<Tensor<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let (setup, medium) = (c.setup, c.medium);
    let ctx = &medium.context;
    let n = medium.grid.index.points();
    let nk = medium.points.len();
    let mut g = kinetic_term(c, f)?;
    let mut add = |term: &Tensor<R>| {
        for a in 0..3 {
            for b in 0..3 {
                g[a][b] += term[a][b];
            }
        }
    };
    // Precompute scalar projector strain matrices once per k-point (shared across spins and
    // exact exchange).
    let columns = column_tables(setup, c.tables)?;
    let proj_strain: Vec<Vec<DMatrix<Complex<R>>>> = (0..nk)
        .map(|k| projection_strain(c, &setup.projectors, &columns, k))
        .collect::<Result<_>>()?;
    add(&projector_term(c, f, &proj_strain)?);
    add(&local_term(c, f)?);
    add(&kinetic_density_term(c, f, fft)?);
    if mandacaru_models::functional(&medium.functional)?
        .screened_exchange
        .is_some()
    {
        add(&exchange_term(c, f, &proj_strain, fft)?);
    }
    drop(proj_strain);

    // The electrostatics, the dense sums, the constants and the exchange-correlation: the orbital
    // crystal's strain terms.
    let cores = geometry.cores();
    let net_charge =
        geometry.atoms().iter().map(|a| a.charge).sum::<f64>() - medium.electrons.report();
    let provider = StrainSetup::new(
        ctx,
        geometry.inputs(setup, &cores),
        geometry.layout(setup, medium),
        setup.operators_in::<R>()?,
    )?
    .with_net_charge(net_charge);
    let volume = R::constant(n as f64 * medium.grid.index.dv());
    let weights: Vec<Complex<R>> = f
        .density_g
        .iter()
        .zip(medium.kernel.as_slice())
        .map(|(w, kernel)| w.conj() * (*kernel / volume))
        .collect();
    let fields = StrainFields {
        local: f.local.chunks(n).map(<[R]>::to_vec).collect(),
        moments: f.moment_potentials.clone(),
        weights,
        density: f.density_g.clone(),
        xc: XcFields {
            energy: f.xc_energy,
            potential: f.xc.clone(),
            gradients: f.gradients.clone(),
            flux: f.flux.clone(),
            nonlocal: f.nonlocal,
        },
        kinetic: f.kinetic.clone(),
    };
    let hartree = provider.hartree(&fields, c.moments)?;
    add(&hartree.jacobian);
    add(&hartree.kernel);
    add(&hartree.hats);
    add(&hartree.ions);
    let dense = electrostatic::dense_terms(&provider.dense()?, c.moments)?;
    add(&dense.dense);
    add(&dense.linear);
    add(&provider.constants()?);
    let xc = provider.xc(&fields)?;
    add(&xc.jacobian);
    add(&xc.gradient);
    add(&xc.core);
    add(&xc.core_kinetic);
    add(&xc.nonlocal);

    let omega = R::constant(setup.lattice.determinant().abs());
    let half = R::constant(0.5);
    let mut sigma: Tensor<R> =
        std::array::from_fn(|a| std::array::from_fn(|b| half * (g[a][b] + g[b][a]) / omega));
    if let Some(group) = point_group(medium)? {
        symmetrize_tensor(group, &mut sigma);
    }
    Ok(sigma)
}
