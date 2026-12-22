//! Finite-momentum-transfer ($\mathbf{q} \ne \mathbf{0}$) TD-DFT dielectric function
//! $\varepsilon_{\mathbf{G}\mathbf{G}'}(\mathbf{q}, \omega)$ and Electron Energy-Loss
//! Spectroscopy (EELS) loss function $-\operatorname{Im}[\varepsilon^{-1}_{00}(\mathbf{q}, \omega)]$.
//!
//! Reuses the PAW-augmented transition-density engine (`screening::transitions`) and the
//! reciprocal-space adiabatic XC kernel (`dielectric::adiabatic_kernel`), supporting:
//! - `Kernel::Independent` (IPA), `Kernel::Hartree` (RPA), `Kernel::Adiabatic` (ALDA / PBE / r2SCAN,
//!   including collinear `spins=2`), and `Kernel::LongRange { alpha }`;
//! - Local-field effects ($\mathbf{G} \ne \mathbf{G}'$ Dyson inversion);
//! - Both insulators and metals (smearing occupations);
//! - Crystal little-group $\mathbf{k}$-mesh reduction along $\mathbf{q}$.

use super::dielectric::{adiabatic_kernel, AdiabaticKernel, Kernel};
use crate::bloch_mesh::{MeshIndex, Sampler};
use crate::real::{read_samples, PeriodicReal};
use crate::response::setup::Setup;
use crate::screening::bloch::Bloch;
use crate::screening::interaction::{self, CoulombTruncation};
use crate::screening::medium::within;
use crate::screening::transitions::{components_of, Augmentation, Engine, Remainders, Scratch};
use crate::{invalid, Error};
use mandacaru_math::{archive::Scalar, product, storage::Precision, Real, Result, C64};
use nalgebra::{DMatrix, Vector3};
use num_complex::Complex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Batch size for parallel transition-density evaluation.
const BATCH: usize = 128;

/// Request for a finite-$\mathbf{q}$ TD-DFT dielectric and EELS calculation.
#[derive(Clone, Debug)]
pub struct EelsRequest {
    /// Momentum transfer $\mathbf{q}$ in reciprocal lattice (fractional) coordinates.
    /// Must be nonzero and commensurate with the SCF $\mathbf{k}$-mesh.
    pub q_fractional: [f64; 3],
    /// Real frequencies $\omega$ (Hartree) at which to evaluate the spectrum.
    pub energies: Vec<f64>,
    /// Lorentzian broadening $\eta > 0$ (Hartree).
    pub damping: f64,
    /// Kinetic energy cutoff (Hartree) for local-field vectors $|\mathbf{q}+\mathbf{G}|^2 / 2 \le \text{cutoff}$.
    pub cutoff: f64,
    /// TD-DFT kernel (`Independent`, `Hartree`, `Adiabatic`, `LongRange`).
    pub kernel: Kernel,
    /// Long-range exchange-correlation parameter $\alpha$ used when `kernel == Kernel::LongRange`.
    pub long_range_alpha: f64,
    /// Coulomb truncation geometry (`CoulombTruncation::None` for 3D bulk).
    pub truncation: CoulombTruncation,
    /// Include crystal local-field effects ($\mathbf{G} \ne \mathbf{G}'$ matrix inversion).
    pub local_fields: bool,
    /// Exploit the crystal little group of $\mathbf{q}$ to reduce the $\mathbf{k}$-sum.
    pub use_symmetry: bool,
}

impl EelsRequest {
    /// Constructs a default RPA (`Hartree`) finite-$\mathbf{q}$ EELS request with local fields
    /// and little-group symmetry enabled.
    pub fn new(q_fractional: [f64; 3], energies: Vec<f64>, damping: f64, cutoff: f64) -> Self {
        Self {
            q_fractional,
            energies,
            damping,
            cutoff,
            kernel: Kernel::Hartree,
            long_range_alpha: 0.2,
            truncation: CoulombTruncation::None,
            local_fields: true,
            use_symmetry: true,
        }
    }
}

/// Output of a finite-$\mathbf{q}$ TD-DFT dielectric and EELS calculation.
#[derive(Clone, Debug)]
pub struct EelsSpectrum {
    /// Momentum transfer $\mathbf{q}$ in fractional reciprocal coordinates.
    pub q_fractional: [f64; 3],
    /// Momentum transfer $\mathbf{q}$ in Cartesian coordinates ($\text{Bohr}^{-1}$).
    pub q_cartesian: [f64; 3],
    /// Magnitude $|\mathbf{q}|$ ($\text{Bohr}^{-1}$).
    pub q_norm: f64,
    /// Frequency grid $\omega$ (Hartree).
    pub energies: Vec<f64>,
    /// Macroscopic dielectric function $\varepsilon_M(\mathbf{q}, \omega) = 1 / \varepsilon^{-1}_{00}(\mathbf{q}, \omega)$.
    pub epsilon_macro: Vec<C64>,
    /// EELS loss function $-\operatorname{Im}[\varepsilon^{-1}_{00}(\mathbf{q}, \omega)]$.
    pub loss_function: Vec<f64>,
    /// Dielectric head without local-field inversion $\varepsilon_{00}(\mathbf{q}, \omega)$.
    pub epsilon_no_lf: Vec<C64>,
    /// Energy (Hartree) of the maximum EELS loss peak on the frequency grid.
    pub plasmon_peak_energy: f64,
    /// Peak value of $-\operatorname{Im}[\varepsilon^{-1}_{00}(\mathbf{q}, \omega)]$ on the frequency grid.
    pub plasmon_peak_loss: f64,
    /// Number of $\mathbf{G}$-vectors in the response basis.
    pub g_vectors: usize,
    /// Number of irreducible $\mathbf{k}$-points evaluated under the little group of $\mathbf{q}$.
    pub ibz_k_points: usize,
    /// The scalar the run was computed in: float32 for a float32 crystal (the values above are
    /// this type's, carried to `f64`, the one place they leave it), else float64.
    pub precision: Precision,
}

struct LittleOp {
    g_perm: Vec<usize>,
    tau_frac: [f64; 3],
}

struct KOrbit {
    rep: usize,
    members: Vec<(usize, Option<usize>)>,
}

/// Computes the finite-$\mathbf{q}$ TD-DFT macroscopic dielectric function and EELS loss spectrum,
/// in the scalar of the crystal's precision: a float32 crystal runs the transition densities, the
/// response and the Dyson solves in float32, and only the spectrum (the report) is `f64`.
pub fn eels_spectrum<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &EelsRequest,
) -> Result<EelsSpectrum>
where
    Complex<R>: Scalar,
{
    validate_request(mesh, request)?;
    {
        let read = sampler;
        eels_in(read, mesh, request)
    }
}

fn eels_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &EelsRequest,
) -> Result<EelsSpectrum>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let steps: [i32; 3] =
        std::array::from_fn(|a| (request.q_fractional[a] * mesh.size[a] as f64).round() as i32);
    if steps == [0, 0, 0] {
        return Err(invalid(
            "finite-q EELS requires a nonzero momentum transfer q_fractional; use optics::dielectric for q -> 0",
        ));
    }
    for a in 0..3 {
        let diff = request.q_fractional[a] * mesh.size[a] as f64 - steps[a] as f64;
        if diff.abs() > 1e-6 {
            return Err(invalid(format!(
                "q_fractional={:?} is not commensurate with the SCF k-mesh {:?}",
                request.q_fractional, mesh.size
            )));
        }
    }

    let q_cart = interaction::vector(&sampler.reciprocal_in(), mesh, steps);
    let q_norm = (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt();
    let g = within(&sampler.lattice_in(), q_cart, R::constant(request.cutoff));
    if g.is_empty() {
        return Err(invalid(
            "no reciprocal lattice vectors fit inside the EELS response cutoff",
        ));
    }
    let origin_idx = g
        .iter()
        .position(|gv| *gv == [0, 0, 0])
        .ok_or_else(|| invalid("EELS response basis does not contain G = (0, 0, 0)"))?;

    let reciprocal_r = sampler.reciprocal_in();
    let vectors: Vec<[R; 3]> = g
        .iter()
        .map(|gv| {
            let gc = reciprocal_r
                * Vector3::new(
                    R::constant(gv[0] as f64),
                    R::constant(gv[1] as f64),
                    R::constant(gv[2] as f64),
                );
            [q_cart[0] + gc[0], q_cart[1] + gc[1], q_cart[2] + gc[2]]
        })
        .collect();
    let nv = g.len();
    let nk = mesh.points();
    let total_bands = crystal.bands();
    let all_bands: Vec<usize> = (0..total_bands).collect();
    let frames = sampler.frames(mesh, &vec![all_bands; sampler.channels()], |_, _| Ok(()))?;

    let setup = Setup::new(crystal)?;
    let remainders = Remainders::new(ctx, &setup)?;
    let volume = crystal.grid.index.dv() * crystal.grid.index.points() as f64;
    let points = crystal.grid.index.points();
    let states: Vec<Vec<Bloch<'_, R>>> = frames
        .iter()
        .map(|channel| {
            channel
                .iter()
                .map(|frame| Bloch {
                    fractional: frame.fractional,
                    energies: frame.energies.as_slice(),
                    target: vec![R::ZERO; frame.energies.as_slice().len()],
                    samples: &frame.samples,
                    projections: Some(&frame.projections),
                    points,
                    components: frame.components,
                })
                .collect()
        })
        .collect();

    let (orbits, little_ops) =
        build_q_little_group(sampler, mesh, &steps, &g, request.use_symmetry);
    let ibz_k_points = orbits.len();

    let engine = Engine::<R>::new(ctx, &crystal.grid, q_cart, &g)?;
    let augmentation = Augmentation::new(crystal, &setup, &remainders, &engine.vectors)?;
    let workers = if ctx.pool().is_some() {
        ctx.width().max(1)
    } else {
        1
    };
    let mut scratch = (0..workers)
        .map(|_| engine.scratch(ctx))
        .collect::<Result<Vec<_>>>()?;
    let mut batch = ctx.allocate::<Complex<R>>(product(&[BATCH, nv])?)?;

    let n_spin = states.len();
    let n_freq = request.energies.len();
    let mut chi0_global = vec![vec![DMatrix::<Complex<R>>::zeros(nv, nv); n_freq]; n_spin];

    let fermi = sampler.state.fermi;
    let width = R::constant(sampler.state.options.width.max(1e-6));
    let smearing = sampler.state.options.smearing;
    let degeneracy = R::constant(sampler.degeneracy());
    let inv_norm = R::constant(1.0 / (nk as f64 * volume));
    let eta = R::constant(request.damping);
    let frequencies: Vec<R> = request.energies.iter().map(|w| R::constant(*w)).collect();

    for orbit in &orbits {
        let k = orbit.rep;
        let kq = mesh.shift(k, steps);
        let mut chi0_rep = vec![vec![DMatrix::<Complex<R>>::zeros(nv, nv); n_freq]; n_spin];

        for (s, channel) in states.iter().enumerate() {
            let left = &channel[k];
            let right = &channel[kq];
            left.check()?;
            right.check()?;
            let components = left.components;
            let lb = left.bands();
            let rb = right.bands();
            let l = read_samples::<R>(ctx, left.samples, 0, components * lb * points)?;
            let r = read_samples::<R>(ctx, right.samples, 0, components * rb * points)?;

            let f_left: Vec<R> = left
                .energies
                .iter()
                .map(|&e| smearing.occupation((e - fermi) / width))
                .collect();
            let f_right: Vec<R> = right
                .energies
                .iter()
                .map(|&e| smearing.occupation((e - fermi) / width))
                .collect();

            let mut todo: Vec<(usize, usize, R, R)> = Vec::new();
            for a in 0..lb {
                for b in 0..rb {
                    let df = f_left[a] - f_right[b];
                    if df.mag() > R::constant(1e-10) {
                        let de = right.energies[b] - left.energies[a];
                        todo.push((a, b, degeneracy * df * inv_norm, de));
                    }
                }
            }

            for chunk in todo.chunks(BATCH) {
                let share = chunk.len().div_ceil(workers);
                let out = &mut batch.as_mut_slice()[..chunk.len() * nv];
                let compute = |(pieces, own): (&[(usize, usize, R, R)], &mut Scratch<R>),
                               rows: &mut [Complex<R>]|
                 -> Result<()> {
                    for (&(a, b, _, _), row) in pieces.iter().zip(rows.chunks_mut(nv)) {
                        engine.smooth_components(
                            own,
                            &components_of(&l, lb, points, components, a),
                            &components_of(&r, rb, points, components, b),
                            row,
                        )?;
                        for c in 0..components {
                            augmentation.add(
                                &left.component_projection(a, c),
                                &right.component_projection(b, c),
                                row,
                            );
                        }
                    }
                    Ok(())
                };
                match ctx.pool().filter(|_| workers > 1) {
                    Some(pool) => pool.install(|| {
                        chunk
                            .par_chunks(share)
                            .zip(scratch.par_iter_mut())
                            .zip(out.par_chunks_mut(share * nv))
                            .try_for_each(|((pieces, own), rows)| compute((pieces, own), rows))
                    })?,
                    None => compute((chunk, &mut scratch[0]), out)?,
                }

                for (&(_, _, prefactor, de), row) in chunk.iter().zip(out.chunks(nv)) {
                    for (fi, &omega) in frequencies.iter().enumerate() {
                        let denom = Complex::new(omega - de, eta);
                        let w = Complex::new(prefactor, R::ZERO) / denom;
                        let target = &mut chi0_rep[s][fi];
                        for j in 0..nv {
                            let w_conj_j = w * row[j].conj();
                            for i in 0..nv {
                                target[(i, j)] += w_conj_j * row[i];
                            }
                        }
                    }
                }
            }
        }

        // Accumulate orbit representative and its little-group images into chi0_global.
        for &(_u, op_opt) in &orbit.members {
            match op_opt {
                None => {
                    for s in 0..n_spin {
                        for fi in 0..n_freq {
                            chi0_global[s][fi] += &chi0_rep[s][fi];
                        }
                    }
                }
                Some(op_idx) => {
                    let op = &little_ops[op_idx];
                    let phase_vec: Vec<Complex<R>> = g
                        .iter()
                        .map(|gv| {
                            let dot = gv[0] as f64 * op.tau_frac[0]
                                + gv[1] as f64 * op.tau_frac[1]
                                + gv[2] as f64 * op.tau_frac[2];
                            let angle = -TAU * dot;
                            Complex::new(R::constant(angle.cos()), R::constant(angle.sin()))
                        })
                        .collect();
                    for s in 0..n_spin {
                        for fi in 0..n_freq {
                            let src = &chi0_rep[s][fi];
                            let dst = &mut chi0_global[s][fi];
                            for j in 0..nv {
                                let pj = op.g_perm[j];
                                let ph_j = phase_vec[j].conj();
                                for i in 0..nv {
                                    let pi = op.g_perm[i];
                                    dst[(i, j)] += phase_vec[i] * ph_j * src[(pi, pj)];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Solve the TD-DFT Dyson equation at each frequency to obtain eps_M, loss, and eps_00.
    let v_bare: Vec<R> = vectors
        .iter()
        .map(|&v| interaction::coulomb_kernel(v, request.truncation))
        .collect();
    let v0 = v_bare[origin_idx];

    let fxc_opt = match request.kernel {
        Kernel::Adiabatic => Some(adiabatic_kernel(crystal, sampler.state, &g, &vectors)?),
        _ => None,
    };

    let one = Complex::new(R::ONE, R::ZERO);
    let mut epsilon_macro = Vec::with_capacity(n_freq);
    let mut loss_function = Vec::with_capacity(n_freq);
    let mut epsilon_no_lf = Vec::with_capacity(n_freq);

    for fi in 0..n_freq {
        let mut chi0_sum = DMatrix::<Complex<R>>::zeros(nv, nv);
        for s in 0..n_spin {
            chi0_sum += &chi0_global[s][fi];
        }
        let eps00_nlf = one - Complex::new(v0, R::ZERO) * chi0_sum[(origin_idx, origin_idx)];
        epsilon_no_lf.push(report(eps00_nlf));

        let inv_eps00 = match request.kernel {
            Kernel::Independent => one / eps00_nlf,
            Kernel::Hartree | Kernel::LongRange => {
                let k_diag: Vec<R> = match request.kernel {
                    Kernel::LongRange => vectors
                        .iter()
                        .zip(&v_bare)
                        .map(|(vec, &vb)| {
                            let q2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                            if q2 > R::constant(1e-14) {
                                vb - R::constant(request.long_range_alpha) / q2
                            } else {
                                R::ZERO
                            }
                        })
                        .collect(),
                    _ => v_bare.clone(),
                };
                if !request.local_fields {
                    let chi00 = chi0_sum[(origin_idx, origin_idx)];
                    let chi00_full =
                        chi00 / (one - Complex::new(k_diag[origin_idx], R::ZERO) * chi00);
                    one + Complex::new(v0, R::ZERO) * chi00_full
                } else {
                    let mut lhs = DMatrix::<Complex<R>>::identity(nv, nv);
                    for i in 0..nv {
                        for j in 0..nv {
                            lhs[(i, j)] -= chi0_sum[(i, j)] * Complex::new(k_diag[j], R::ZERO);
                        }
                    }
                    let chi_full = lhs
                        .lu()
                        .solve(&chi0_sum)
                        .ok_or_else(|| invalid("singular TD-DFT Dyson matrix in EELS"))?;
                    one + Complex::new(v0, R::ZERO) * chi_full[(origin_idx, origin_idx)]
                }
            }
            Kernel::Adiabatic => {
                let fxc = fxc_opt
                    .as_ref()
                    .ok_or_else(|| invalid("missing adiabatic kernel"))?;
                match fxc {
                    AdiabaticKernel::Charge(fmat) => {
                        if !request.local_fields {
                            let chi00 = chi0_sum[(origin_idx, origin_idx)];
                            let k00 = Complex::new(v0, R::ZERO) + fmat[(origin_idx, origin_idx)];
                            let chi00_full = chi00 / (one - k00 * chi00);
                            one + Complex::new(v0, R::ZERO) * chi00_full
                        } else {
                            let mut kmat = fmat.clone();
                            for i in 0..nv {
                                kmat[(i, i)] += Complex::new(v_bare[i], R::ZERO);
                            }
                            let lhs = DMatrix::<Complex<R>>::identity(nv, nv) - &chi0_sum * kmat;
                            let chi_full = lhs
                                .lu()
                                .solve(&chi0_sum)
                                .ok_or_else(|| invalid("singular ALDA Dyson matrix in EELS"))?;
                            one + Complex::new(v0, R::ZERO) * chi_full[(origin_idx, origin_idx)]
                        }
                    }
                    AdiabaticKernel::Spin(fss) => {
                        if n_spin != 2 {
                            return Err(invalid("spin-resolved adiabatic kernel requires spins=2"));
                        }
                        let zero = Complex::new(R::ZERO, R::ZERO);
                        if !request.local_fields {
                            let mut lhs = nalgebra::Matrix2::<Complex<R>>::identity();
                            let mut rhs = nalgebra::Vector2::<Complex<R>>::zeros();
                            for s1 in 0..2 {
                                rhs[s1] = chi0_global[s1][fi][(origin_idx, origin_idx)];
                                for s2 in 0..2 {
                                    let k00 = Complex::new(v0, R::ZERO)
                                        + fss[s1][s2][(origin_idx, origin_idx)];
                                    lhs[(s1, s2)] -= rhs[s1] * k00;
                                }
                            }
                            let rhs_mat = nalgebra::Matrix2::from_columns(&[
                                nalgebra::Vector2::new(rhs[0], zero),
                                nalgebra::Vector2::new(zero, rhs[1]),
                            ]);
                            let chi_mat = lhs.lu().solve(&rhs_mat).ok_or_else(|| {
                                invalid("singular spin-polarized ALDA Dyson matrix")
                            })?;
                            let chi_tot = chi_mat[(0, 0)]
                                + chi_mat[(0, 1)]
                                + chi_mat[(1, 0)]
                                + chi_mat[(1, 1)];
                            one + Complex::new(v0, R::ZERO) * chi_tot
                        } else {
                            let dim = 2 * nv;
                            let mut chi0_block = DMatrix::<Complex<R>>::zeros(dim, dim);
                            let mut lhs = DMatrix::<Complex<R>>::identity(dim, dim);
                            for s1 in 0..2 {
                                let r0 = s1 * nv;
                                chi0_block
                                    .view_mut((r0, r0), (nv, nv))
                                    .copy_from(&chi0_global[s1][fi]);
                                for s2 in 0..2 {
                                    let c0 = s2 * nv;
                                    let mut kmat = fss[s1][s2].clone();
                                    for i in 0..nv {
                                        kmat[(i, i)] += Complex::new(v_bare[i], R::ZERO);
                                    }
                                    let prod = &chi0_global[s1][fi] * kmat;
                                    let mut view = lhs.view_mut((r0, c0), (nv, nv));
                                    view -= &prod;
                                }
                            }
                            let chi_full = lhs.lu().solve(&chi0_block).ok_or_else(|| {
                                invalid("singular spin-polarized ALDA Dyson matrix")
                            })?;
                            let chi_tot00 = chi_full[(origin_idx, origin_idx)]
                                + chi_full[(origin_idx, nv + origin_idx)]
                                + chi_full[(nv + origin_idx, origin_idx)]
                                + chi_full[(nv + origin_idx, nv + origin_idx)];
                            one + Complex::new(v0, R::ZERO) * chi_tot00
                        }
                    }
                }
            }
            Kernel::Bse => {
                return Err(Error::Unsupported(
                    "Kernel::Bse is not supported in finite-q EELS; use optics::bse at q -> 0"
                        .into(),
                ));
            }
        };

        let eps_m = one / inv_eps00;
        let loss = -inv_eps00.im;
        epsilon_macro.push(report(eps_m));
        loss_function.push(loss.report());
    }

    let (mut peak_e, mut peak_loss) = (0.0, f64::NEG_INFINITY);
    for (&e, &l) in request.energies.iter().zip(&loss_function) {
        if l > peak_loss {
            peak_loss = l;
            peak_e = e;
        }
    }

    Ok(EelsSpectrum {
        q_fractional: request.q_fractional,
        q_cartesian: q_cart.map(Real::report),
        q_norm: q_norm.report(),
        energies: request.energies.clone(),
        epsilon_macro,
        loss_function,
        epsilon_no_lf,
        plasmon_peak_energy: peak_e,
        plasmon_peak_loss: peak_loss,
        g_vectors: nv,
        ibz_k_points,
        precision: R::PRECISION,
    })
}

/// A value of the run carried to the `f64` report.
fn report<R: Real>(z: Complex<R>) -> C64 {
    C64::new(z.re.report(), z.im.report())
}

fn validate_request(mesh: &MeshIndex, request: &EelsRequest) -> Result<()> {
    if request.energies.is_empty() || !request.energies.iter().all(|w| w.is_finite()) {
        return Err(invalid(
            "EELS energies must be a non-empty list of finite values",
        ));
    }
    if !request.damping.is_finite() || request.damping <= 0.0 {
        return Err(invalid("EELS damping must be finite and positive"));
    }
    if !request.cutoff.is_finite() || request.cutoff <= 0.0 {
        return Err(invalid("EELS cutoff must be finite and positive"));
    }
    if mesh.origin.iter().any(|&x| x != 0.0) {
        return Err(invalid("finite-q EELS requires a Gamma-anchored k-mesh"));
    }
    if matches!(request.kernel, Kernel::Bse) {
        return Err(Error::Unsupported(
            "Kernel::Bse is not supported in finite-q EELS; use optics::bse at q -> 0".into(),
        ));
    }
    Ok(())
}

fn build_q_little_group<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    steps: &[i32; 3],
    g: &[[i64; 3]],
    use_symmetry: bool,
) -> (Vec<KOrbit>, Vec<LittleOp>) {
    let nk = mesh.points();
    let default = || {
        let orbits = (0..nk)
            .map(|k| KOrbit {
                rep: k,
                members: vec![(k, None)],
            })
            .collect();
        (orbits, Vec::new())
    };
    if !use_symmetry || (sampler.crystal.spinor && !sampler.crystal.time_reversal) {
        return default();
    }
    let lattice = nalgebra::Matrix3::from_columns(&[
        Vector3::from(sampler.lattice.column(0).into_owned()),
        Vector3::from(sampler.lattice.column(1).into_owned()),
        Vector3::from(sampler.lattice.column(2).into_owned()),
    ]);
    let Some(inverse) = lattice.try_inverse() else {
        return default();
    };
    let fractional: Vec<[f64; 3]> = sampler
        .setup
        .centers
        .iter()
        .map(|c| {
            let v = inverse * Vector3::from(*c);
            [v[0], v[1], v[2]]
        })
        .collect();
    let species_u32: Vec<u32> = sampler
        .setup
        .atoms_species
        .iter()
        .map(|&s| s as u32)
        .collect();
    let structure = crate::space_group::Structure::from_columns(lattice, &fractional, &species_u32);
    let Ok(detection) = crate::space_group::detect::detect(
        &sampler.crystal.context,
        &structure,
        &crate::space_group::Magnetism::None,
        crate::space_group::Tolerances::default(),
    ) else {
        return default();
    };

    let q_vec = Vector3::new(
        steps[0] as f64 / mesh.size[0] as f64,
        steps[1] as f64 / mesh.size[1] as f64,
        steps[2] as f64 / mesh.size[2] as f64,
    );
    let g_lookup: HashMap<[i64; 3], usize> = g.iter().enumerate().map(|(i, &gv)| (gv, i)).collect();
    let ops = &detection.operations;
    let mut little_ops = Vec::new();
    let mut little_rot_t = Vec::new();

    for (idx, w) in ops.rotations.iter().enumerate() {
        let w_t = w.transpose();
        let w_t_f = w_t.map(|x| x as f64);
        let diff = w_t_f * q_vec - q_vec;
        let g0 = diff.map(|x| x.round());
        if (diff - g0).abs().max() > 1e-7 {
            continue;
        }
        let g0_i = [g0[0] as i64, g0[1] as i64, g0[2] as i64];
        // Map each target G_i back to source G_src = W^{-T} (G_i - G_0), equivalently
        // forward map G_src -> G_rot = W^T G_src + G_0 so dst[(i, j)] reads src[(pi, pj)].
        let mut perm = vec![0usize; g.len()];
        let mut valid = true;
        let Some(inv_wt) = w_t_f.try_inverse() else {
            continue;
        };
        for (i, gv) in g.iter().enumerate() {
            let shifted = Vector3::new(
                (gv[0] - g0_i[0]) as f64,
                (gv[1] - g0_i[1]) as f64,
                (gv[2] - g0_i[2]) as f64,
            );
            let src_f = inv_wt * shifted;
            let src_i = [
                src_f[0].round() as i64,
                src_f[1].round() as i64,
                src_f[2].round() as i64,
            ];
            if (src_f[0] - src_i[0] as f64).abs() > 1e-6
                || (src_f[1] - src_i[1] as f64).abs() > 1e-6
                || (src_f[2] - src_i[2] as f64).abs() > 1e-6
            {
                valid = false;
                break;
            }
            if let Some(&src_idx) = g_lookup.get(&src_i) {
                perm[i] = src_idx;
            } else {
                valid = false;
                break;
            }
        }
        if valid {
            little_ops.push(LittleOp {
                g_perm: perm,
                tau_frac: ops.translations[idx],
            });
            little_rot_t.push(w_t_f);
        }
    }

    if little_ops.is_empty() {
        return default();
    }

    let mut visited = vec![false; nk];
    let mut orbits = Vec::new();
    for k in 0..nk {
        if visited[k] {
            continue;
        }
        visited[k] = true;
        let mut members = vec![(k, None)];
        let kr = Vector3::from(mesh.fractional(mesh.indices(k)));
        for (op_idx, w_t_f) in little_rot_t.iter().enumerate() {
            let mapped = w_t_f * kr;
            for u in 0..nk {
                if visited[u] {
                    continue;
                }
                let ku = Vector3::from(mesh.fractional(mesh.indices(u)));
                let diff = mapped - ku;
                let rounded = diff.map(|x| x.round());
                if (diff - rounded).abs().max() < 1e-7 {
                    visited[u] = true;
                    members.push((u, Some(op_idx)));
                    break;
                }
            }
        }
        orbits.push(KOrbit { rep: k, members });
    }

    (orbits, little_ops)
}
