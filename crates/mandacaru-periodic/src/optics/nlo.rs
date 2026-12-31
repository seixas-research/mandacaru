//! Second-order nonlinear optical (NLO) properties of periodic crystals:
//! Second-Harmonic Generation (SHG) $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$ and its static
//! limit in the length-gauge sum-over-states (Sipe–Ghahramani / Aversa–Sipe) formalism.
//!
//! Uses `band_momenta_with` and `velocity_operators` so PAW one-center $\Delta p$, spin-orbit
//! $i[h^{\text{SO}}, \mathbf{r}]$, DFT+U $i[V_U, \mathbf{r}]$, meta-GGA $i[V_\tau, \mathbf{r}]$,
//! and HSE06 exact-exchange $i[V_x, \mathbf{r}]$ commutators are included consistently across
//! spin-unpolarized, collinear spin-polarized, and spinor SOC crystals.
//!
//! Crystal point-group symmetry is used to:
//! 1. Detect centrosymmetric crystals (inversion $-I \in G$) and return $\chi^{(2)} \equiv 0$
//!    immediately without evaluating band sums.
//! 2. Enumerate independent symmetry-allowed SHG components via the rank-3 Reynolds projector.
//! 3. Symmetrize the computed tensor over the point group and intrinsic permutation $b \leftrightarrow c$.

use super::{
    super::{
        bloch_mesh::{MeshIndex, Sampler},
        invalid,
        real::PeriodicReal,
        setup::pulay::Mesh,
        Crystal, PeriodicResult,
    },
    momentum::{band_momenta_with, one_center_momentum, velocity_operators},
    zone::Zone,
};
use mandacaru_math::{archive::Scalar, storage::Precision, Error, Real, Result, C64};
use nalgebra::Matrix3;
use num_complex::Complex;
use serde_json::json;
use std::f64::consts::PI;

/// 1 a.u. of $\chi^{(2)}$ (with $4\pi/\Omega$ SI prefactor) in pm/V: $e a_0 / E_h \times 10^{12}$.
pub const AU_TO_PM_PER_V: f64 = 1.944_690_512;

const AXES: [char; 3] = ['x', 'y', 'z'];
const DEGENERACY_TOL: f64 = 1e-6;
/// The rounding units a degeneracy gap is held above at a scalar whose rounding exceeds
/// [`DEGENERACY_TOL`] (none at float64).
const DEGENERACY_UNITS: u32 = 64;

/// Request parameters for periodic SHG $\chi^{(2)}(-2\omega; \omega, \omega)$.
#[derive(Clone, Debug)]
pub struct NloRequest {
    /// Real frequencies $\omega$ (Hartree).
    pub frequencies: Vec<f64>,
    /// Broadening $\eta > 0$ (Hartree) for finite-frequency evaluation $\omega + i\eta$.
    pub damping: f64,
    /// Optional `(valence, conduction)` band window per spin channel (`None`: all bands).
    pub window: Option<(usize, usize)>,
    /// Optional scissor shift $\Delta_s$ (Hartree) added to valence-conduction transition energies.
    pub scissor: f64,
    /// Use crystal point-group symmetry reduction and tensor symmetrization.
    pub reduce: bool,
    /// Optional override for implicit-solvent optical response (`gs_only`, `equilibrium`, `nonequilibrium`).
    pub solvent_optical_mode: Option<crate::solvation::SolventOpticalMode>,
}

impl NloRequest {
    pub fn new(frequencies: Vec<f64>, damping: f64) -> Self {
        Self {
            frequencies,
            damping,
            window: None,
            scissor: 0.0,
            reduce: true,
            solvent_optical_mode: None,
        }
    }
}

/// Symmetry-allowed independent SHG component `(a, b, c)` with `b <= c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndependentComponent {
    pub a: usize,
    pub b: usize,
    pub c: usize,
}

impl IndependentComponent {
    pub fn label(self) -> String {
        format!("{}{}{}", AXES[self.a], AXES[self.b], AXES[self.c])
    }
}

/// Second-harmonic generation spectrum $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$.
#[derive(Clone, Debug)]
pub struct ShgSpectrum {
    pub frequencies: Vec<f64>,
    pub damping: f64,
    pub scissor: f64,
    pub centrosymmetric: bool,
    pub point_group_order: usize,
    pub independent_components: Vec<IndependentComponent>,
    /// $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$ in atomic units, `[freq][a][b][c]`.
    pub tensor: Vec<[[[C64; 3]; 3]; 3]>,
    /// $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$ in pm/V, `[freq][a][b][c]`.
    pub tensor_pm_per_v: Vec<[[[C64; 3]; 3]; 3]>,
    /// Static limit $\chi^{(2)}_{abc}(0; 0, 0)$ in atomic units.
    pub static_tensor: [[[f64; 3]; 3]; 3],
    /// Static limit $\chi^{(2)}_{abc}(0; 0, 0)$ in pm/V.
    pub static_tensor_pm_per_v: [[[f64; 3]; 3]; 3],
    pub mesh: [usize; 3],
    pub kpoints: usize,
    pub operations: usize,
    pub whole_because: Option<&'static str>,
    pub window: Vec<(usize, usize)>,
    pub residual: f64,
    /// The scalar the run was computed in: float32 for a float32 crystal (the values above are
    /// this type's, carried to `f64`, the one place they leave it), else float64.
    pub precision: Precision,
}

impl ShgSpectrum {
    /// Export the SHG spectrum for all independent components as CSV (frequency in Ha, real/imag/mag in pm/V).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("omega_ha,component,re_pm_per_v,im_pm_per_v,abs_pm_per_v\n");
        for (fi, &omega) in self.frequencies.iter().enumerate() {
            for comp in &self.independent_components {
                let val = self.tensor_pm_per_v[fi][comp.a][comp.b][comp.c];
                out.push_str(&format!(
                    "{omega:.8},{},{:.8e},{:.8e},{:.8e}\n",
                    comp.label(),
                    val.re,
                    val.im,
                    val.norm()
                ));
            }
        }
        out
    }

    /// Export summary and spectra as JSON.
    pub fn to_json(&self) -> Result<String> {
        let spectra: Vec<serde_json::Value> = self
            .frequencies
            .iter()
            .enumerate()
            .map(|(fi, &omega_ha)| {
                let components: Vec<serde_json::Value> = self
                    .independent_components
                    .iter()
                    .map(|comp| {
                        let v = self.tensor_pm_per_v[fi][comp.a][comp.b][comp.c];
                        json!({
                            "label": comp.label(),
                            "re_pm_per_v": v.re,
                            "im_pm_per_v": v.im,
                            "abs_pm_per_v": v.norm(),
                        })
                    })
                    .collect();
                json!({
                    "omega_ha": omega_ha,
                    "components": components,
                })
            })
            .collect();
        let payload = json!({
            "centrosymmetric": self.centrosymmetric,
            "point_group_order": self.point_group_order,
            "damping_ha": self.damping,
            "scissor_ha": self.scissor,
            "static_pm_per_v": self.static_tensor_pm_per_v,
            "spectra": spectra,
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| invalid(format!("failed to serialize SHG JSON: {e}")))
    }
}

/// Extract Cartesian point-group rotations of the crystal (detecting from geometry if none were
/// stored in the SCF setup).
fn point_group_rotations<R: PeriodicReal>(sampler: &Sampler<'_, R>) -> Vec<Matrix3<f64>> {
    let lattice = sampler.setup.lattice;
    let Some(inverse) = lattice.try_inverse() else {
        return vec![Matrix3::identity()];
    };
    if let Some(ops) = sampler
        .crystal
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
    {
        if !ops.rotations.is_empty() {
            return ops
                .rotations
                .iter()
                .map(|w| lattice * Matrix3::from_row_slice(&w.map(f64::from)) * inverse)
                .collect();
        }
    }
    if let Some(sym) = sampler.setup.symmetry.as_ref() {
        let rots = &sym.detection().operations.rotations;
        if !rots.is_empty() {
            return rots
                .iter()
                .map(|w| lattice * w.map(f64::from) * inverse)
                .collect();
        }
    }
    let fractional: Vec<[f64; 3]> = sampler
        .setup
        .centers
        .iter()
        .map(|c| {
            let v = inverse * nalgebra::Vector3::from(*c);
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
    if let Ok(detection) = crate::space_group::detect::detect(
        &sampler.crystal.context,
        &structure,
        &crate::space_group::Magnetism::None,
        crate::space_group::Tolerances::default(),
    ) {
        let rots = &detection.operations.rotations;
        if !rots.is_empty() {
            return rots
                .iter()
                .map(|w| lattice * w.map(f64::from) * inverse)
                .collect();
        }
    }
    vec![Matrix3::identity()]
}

/// True if the point group contains spatial inversion `-I`.
pub fn has_inversion(rotations: &[Matrix3<f64>]) -> bool {
    let neg_id = -Matrix3::<f64>::identity();
    rotations.iter().any(|r| (r - neg_id).abs().max() < 1e-6)
}

/// Symmetrize a rank-3 SHG tensor over the point group and intrinsic permutation `b <-> c`. The
/// rotations are geometry (float64) and are rounded once to the scalar of the tensor.
pub fn symmetrize_rank3<R: Real>(
    rotations: &[Matrix3<f64>],
    raw: &[[[Complex<R>; 3]; 3]; 3],
) -> [[[Complex<R>; 3]; 3]; 3] {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let half = R::constant(0.5);
    let mut perm = [[[zero; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                perm[a][b][c] = (raw[a][b][c] + raw[a][c][b]) * half;
            }
        }
    }
    let inv_n = R::constant(1.0 / rotations.len() as f64);
    let mut out = [[[zero; 3]; 3]; 3];
    for r in rotations {
        let r = r.map(R::constant);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let mut sum = zero;
                    for i in 0..3 {
                        for j in 0..3 {
                            for k in 0..3 {
                                let w = r[(a, i)] * r[(b, j)] * r[(c, k)];
                                sum += perm[i][j][k] * w;
                            }
                        }
                    }
                    out[a][b][c] += sum * inv_n;
                }
            }
        }
    }
    out
}

/// Identify independent symmetry-allowed SHG components `(a, b, c)` (`b <= c`).
pub fn independent_shg_components(rotations: &[Matrix3<f64>]) -> Vec<IndependentComponent> {
    if has_inversion(rotations) {
        return Vec::new();
    }
    // Build the Reynolds-projected basis vectors over the 18 symmetric-pair slots `(a, b <= c)`.
    let mut slots = Vec::with_capacity(18);
    for a in 0..3 {
        for b in 0..3 {
            for c in b..3 {
                slots.push((a, b, c));
            }
        }
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut chosen = Vec::new();
    for &(a, b, c) in &slots {
        let mut seed = [[[C64::default(); 3]; 3]; 3];
        seed[a][b][c] = C64::new(1.0, 0.0);
        seed[a][c][b] = C64::new(1.0, 0.0);
        let proj: [[[C64; 3]; 3]; 3] = symmetrize_rank3(rotations, &seed);
        let vec18: Vec<f64> = slots.iter().map(|&(i, j, k)| proj[i][j][k].re).collect();
        let mut orth = vec18;
        for b_vec in &basis {
            let dot: f64 = orth.iter().zip(b_vec).map(|(x, y)| x * y).sum();
            for (x, y) in orth.iter_mut().zip(b_vec) {
                *x -= dot * y;
            }
        }
        let norm = orth.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-6 {
            for x in &mut orth {
                *x /= norm;
            }
            basis.push(orth);
            chosen.push(IndependentComponent { a, b, c });
        }
    }
    chosen
}

struct ChannelWindow {
    valence: usize,
    conduction: usize,
    indices: Vec<usize>,
}

fn channel_windows<R: PeriodicReal>(
    crystal: &Crystal<R>,
    state: &PeriodicResult<R>,
    requested: Option<(usize, usize)>,
) -> Result<Vec<ChannelWindow>> {
    let degeneracy = crystal.degeneracy();
    let nk = crystal.points.len();
    let total_bands = crystal.bands();
    let mut windows = Vec::with_capacity(crystal.spins);
    for s in 0..crystal.spins {
        let mut occupied_count: Option<usize> = None;
        for k in 0..nk {
            let occs = &state.occupations[s * nk + k];
            let mut here = 0usize;
            for f in occs.iter().map(|f| f.report()) {
                if (f - degeneracy).abs() < 1e-6 {
                    here += 1;
                } else if f.abs() > 1e-6 {
                    return Err(Error::Unsupported(
                        "SHG for metals or fractional occupations is not supported".into(),
                    ));
                }
            }
            if occupied_count.is_some_and(|c| c != here) {
                return Err(Error::Unsupported(
                    "SHG requires an insulator with constant occupied band count across the mesh"
                        .into(),
                ));
            }
            occupied_count = Some(here);
        }
        let occ = occupied_count.unwrap_or(0);
        let unocc = total_bands.saturating_sub(occ);
        let (valence, conduction) = match requested {
            Some((v, c)) => (v.min(occ), c.min(unocc)),
            None => (occ, unocc),
        };
        if valence == 0 || conduction == 0 {
            return Err(invalid(
                "SHG needs at least one occupied and one unoccupied band in the window",
            ));
        }
        let indices: Vec<usize> = ((occ - valence)..(occ + conduction)).collect();
        windows.push(ChannelWindow {
            valence,
            conduction,
            indices,
        });
    }
    Ok(windows)
}

/// Compute the SHG susceptibility $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$ of `sampler` on `mesh`,
/// in the scalar of the crystal's precision: a float32 crystal runs the momentum matrices and the
/// sum over states in float32, and only the tensor (the report) is `f64`.
pub fn shg<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &NloRequest,
) -> Result<ShgSpectrum>
where
    Complex<R>: Scalar,
{
    if !(request.damping.is_finite() && request.damping > 0.0) {
        return Err(invalid("SHG damping eta must be finite and positive"));
    }
    if request.frequencies.iter().any(|w| !w.is_finite()) {
        return Err(invalid("SHG frequencies must be finite"));
    }
    if !request.scissor.is_finite() {
        return Err(invalid("SHG scissor shift must be finite"));
    }
    {
        let read = sampler;
        shg_in(read, mesh, request)
    }
}

fn shg_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &NloRequest,
) -> Result<ShgSpectrum>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let rotations = point_group_rotations(sampler);
    let centrosymmetric = has_inversion(&rotations);
    let independent_components = independent_shg_components(&rotations);
    let n_freq = request.frequencies.len();
    let window = channel_windows(crystal, sampler.state, request.window)?;
    let zero_complex = [[[C64::default(); 3]; 3]; 3];
    let zero_real = [[[0.0f64; 3]; 3]; 3];

    if centrosymmetric {
        return Ok(ShgSpectrum {
            frequencies: request.frequencies.clone(),
            damping: request.damping,
            scissor: request.scissor,
            centrosymmetric: true,
            point_group_order: rotations.len(),
            independent_components,
            tensor: vec![zero_complex; n_freq],
            tensor_pm_per_v: vec![zero_complex; n_freq],
            static_tensor: zero_real,
            static_tensor_pm_per_v: zero_real,
            mesh: mesh.size,
            kpoints: 0,
            operations: rotations.len(),
            whole_because: None,
            window: window.iter().map(|w| (w.valence, w.conduction)).collect(),
            residual: 0.0,
            precision: R::PRECISION,
        });
    }

    let ctx = &crystal.context;
    let zone = Zone::of(
        sampler,
        mesh,
        super::dielectric::Kernel::Independent,
        request.reduce,
    )?;
    let bands: Vec<Vec<usize>> = window.iter().map(|w| w.indices.clone()).collect();
    // The frames of the points the zone visits (the whole mesh, or its stars' representatives):
    // `zone.points[i]` and `zone.stars[i]` are those of `frames[s][i]`.
    let mut frames: Vec<Vec<crate::wannier::sampling::Frame<R>>> =
        (0..sampler.channels()).map(|_| Vec::new()).collect();
    sampler.visit_listed(&zone.points, &bands, |s, frame| {
        frames[s].push(frame);
        Ok(())
    })?;
    let one_center = one_center_momentum(ctx, sampler.setup)?;
    let grid_mesh = Mesh::new(ctx, &sampler.setup.grid)?;
    let volume = crystal.grid.index.dv() * crystal.grid.index.points() as f64;
    let degeneracy = crystal.degeneracy();
    let mut residual = 0.0f64;

    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut raw_dynamic = vec![[[[zero; 3]; 3]; 3]; n_freq];
    let mut raw_static = [[[zero; 3]; 3]; 3];

    let mut point_idx = 0usize;
    for (s, win) in window.iter().enumerate() {
        let vel_ops = velocity_operators(crystal, sampler.state, s)?;
        let nv = win.valence;
        let nb = win.indices.len();
        for (k_i, frame) in frames[s].iter().enumerate() {
            let k_frac = zone.points[k_i];
            let k_cart: [f64; 3] = (sampler.reciprocal * nalgebra::Vector3::from(k_frac)).into();
            let weight = zone.stars[k_i] / zone.whole as f64;
            // The prefactor of the sum over states: a float64 geometry scalar, rounded once.
            let prefactor = R::constant(weight * degeneracy * 4.0 * PI / volume);
            let momenta = band_momenta_with(
                ctx,
                sampler.setup,
                &grid_mesh,
                frame,
                k_cart,
                &one_center,
                vel_ops,
            )?;
            residual = residual.max(momenta.residual.report());
            let energies = frame.energies.as_slice();
            let p_mats = &momenta.matrices;
            accumulate_k_point(
                energies,
                p_mats,
                nv,
                nb,
                prefactor,
                request,
                &mut raw_dynamic,
                &mut raw_static,
            );
            point_idx += 1;
        }
    }
    let _ = point_idx;

    let identity = [Matrix3::identity()];
    let sym_rotations = if request.reduce {
        rotations.as_slice()
    } else {
        &identity
    };
    let mut tensor: Vec<[[[Complex<R>; 3]; 3]; 3]> = raw_dynamic
        .iter()
        .map(|t| symmetrize_rank3(sym_rotations, t))
        .collect();
    let static_sym = symmetrize_rank3(sym_rotations, &raw_static);
    let mut static_tensor = static_sym.map(|a| a.map(|b| b.map(|v| v.re)));
    if request.solvent_optical_mode.is_some() && sampler.crystal.solvent.is_none() {
        return Err(invalid(
            "solvent_optical_mode requires an active solvent=... calculation",
        ));
    }
    if let Some(model) = &sampler.crystal.solvent {
        let mode = request.solvent_optical_mode.unwrap_or(model.optical_mode);
        if mode != crate::solvation::SolventOpticalMode::GsOnly {
            // Three electric-field vertices in chi^(2)(-2w; w, w) each carry f_cav(eps_inf).
            let f_cav3 = R::constant(model.onsager_cavity_factor(mode).powi(3));
            for t in &mut tensor {
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            t[a][b][c] *= f_cav3;
                        }
                    }
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        static_tensor[a][b][c] *= f_cav3;
                    }
                }
            }
        }
    }
    let to_pm = R::constant(AU_TO_PM_PER_V);
    let tensor_pm_per_v: Vec<[[[C64; 3]; 3]; 3]> = tensor
        .iter()
        .map(|t| t.map(|a| a.map(|b| b.map(|v| reported(v * to_pm)))))
        .collect();
    let static_tensor_pm_per_v = static_tensor.map(|a| a.map(|b| b.map(|v| (v * to_pm).report())));
    // The tensors of the run leave the scalar here, as the report.
    let tensor: Vec<[[[C64; 3]; 3]; 3]> = tensor
        .iter()
        .map(|t| t.map(|a| a.map(|b| b.map(reported))))
        .collect();
    let static_tensor = static_tensor.map(|a| a.map(|b| b.map(|v| v.report())));

    Ok(ShgSpectrum {
        frequencies: request.frequencies.clone(),
        damping: request.damping,
        scissor: request.scissor,
        centrosymmetric: false,
        point_group_order: rotations.len(),
        independent_components,
        tensor,
        tensor_pm_per_v,
        static_tensor,
        static_tensor_pm_per_v,
        mesh: mesh.size,
        kpoints: zone.points.len(),
        operations: zone.operations.max(1),
        whole_because: zone.whole_because,
        window: window.iter().map(|w| (w.valence, w.conduction)).collect(),
        residual,
        precision: R::PRECISION,
    })
}

/// A value of the run carried to the `f64` report.
fn reported<R: Real>(z: Complex<R>) -> C64 {
    C64::new(z.re.report(), z.im.report())
}

/// Accumulate Sipe–Ghahramani interband and intraband SHG contributions at one k-point.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_k_point<R: Real>(
    energies: &[R],
    p_mats: &[nalgebra::DMatrix<Complex<R>>; 3],
    nv: usize,
    nb: usize,
    prefactor: R,
    request: &NloRequest,
    out_dynamic: &mut [[[[Complex<R>; 3]; 3]; 3]],
    out_static: &mut [[[Complex<R>; 3]; 3]; 3],
) where
    Complex<R>: Scalar,
{
    let zero = R::ZERO;
    let tolerance: R = mandacaru_math::raised_tolerance(DEGENERACY_TOL, DEGENERACY_UNITS);
    let scissor = R::constant(request.scissor);
    let damping = R::constant(request.damping);
    let frequencies: Vec<R> = request
        .frequencies
        .iter()
        .map(|w| R::constant(*w))
        .collect();
    let two = R::constant(2.0);
    let half = R::constant(0.5);
    let e = |i: usize| -> R {
        let base = energies[i];
        if i >= nv {
            base + scissor
        } else {
            base
        }
    };
    let p = |axis: usize, i: usize, j: usize| -> Complex<R> {
        let raw = p_mats[axis][(i, j)];
        if request.scissor != 0.0 && ((i < nv && j >= nv) || (i >= nv && j < nv)) {
            let d0 = energies[i] - energies[j];
            let ds = e(i) - e(j);
            if d0.mag() > tolerance {
                return raw * (ds / d0);
            }
        }
        raw
    };
    let r = |axis: usize, i: usize, j: usize| -> Complex<R> {
        let w = e(i) - e(j);
        if w.mag() <= tolerance {
            Complex::new(zero, zero)
        } else {
            p(axis, i, j) / Complex::new(zero, w)
        }
    };

    for v in 0..nv {
        for c in nv..nb {
            let w_cv = e(c) - e(v);
            if w_cv <= tolerance {
                continue;
            }
            // Three-band interband transitions (n != v, c): virtual-electron (n >= nv) & virtual-hole (n < nv).
            for n in 0..nb {
                if n == v || n == c {
                    continue;
                }
                let w_nv = e(n) - e(v);
                let w_cn = e(c) - e(n);
                if w_nv.mag() <= tolerance || w_cn.mag() <= tolerance {
                    continue;
                }
                for a in 0..3 {
                    let r_vc_a = r(a, v, c);
                    for b in 0..3 {
                        for cc in 0..3 {
                            let tri = r_vc_a
                                * half
                                * (r(b, c, n) * r(cc, n, v) + r(cc, c, n) * r(b, n, v));
                            if tri.norm_sqr() == zero {
                                continue;
                            }
                            let weight_static = if n >= nv {
                                R::ONE / (w_cv * w_nv)
                            } else {
                                -R::ONE / (w_cv * w_cn)
                            };
                            out_static[a][b][cc] +=
                                (tri + tri.conj()) * (prefactor * weight_static);
                            for (fi, &omega) in frequencies.iter().enumerate() {
                                let z = Complex::new(omega, damping);
                                let z2 = z * two;
                                let (d_res, d_anti) = if n >= nv {
                                    (
                                        (Complex::new(w_cv, zero) - z2)
                                            * (Complex::new(w_nv, zero) - z),
                                        (Complex::new(w_cv, zero) + z2)
                                            * (Complex::new(w_nv, zero) + z),
                                    )
                                } else {
                                    (
                                        -(Complex::new(w_cv, zero) - z2)
                                            * (Complex::new(w_cn, zero) - z),
                                        -(Complex::new(w_cv, zero) + z2)
                                            * (Complex::new(w_cn, zero) + z),
                                    )
                                };
                                out_dynamic[fi][a][b][cc] +=
                                    (tri / d_res + tri.conj() / d_anti) * prefactor;
                            }
                        }
                    }
                }
            }

            // Two-band intraband / modulation contribution proportional to Delta_{cv} = P_cc - P_vv.
            let inv_w2 = R::ONE / (w_cv * w_cv);
            for a in 0..3 {
                let r_vc_a = r(a, v, c);
                for b in 0..3 {
                    let r_cv_b = r(b, c, v);
                    for cc in 0..3 {
                        let delta_c = p(cc, c, c) - p(cc, v, v);
                        let delta_b = p(b, c, c) - p(b, v, v);
                        let two_band = Complex::new(zero, half)
                            * (r_vc_a * r_cv_b * delta_c + r_vc_a * r(cc, c, v) * delta_b);
                        if two_band.norm_sqr() == zero {
                            continue;
                        }
                        out_static[a][b][cc] +=
                            (two_band + two_band.conj()) * (prefactor * inv_w2 / w_cv);
                        for (fi, &omega) in frequencies.iter().enumerate() {
                            let z = Complex::new(omega, damping);
                            let z2 = z * two;
                            let d_res = Complex::new(w_cv, zero) - z2;
                            let d_anti = Complex::new(w_cv, zero) + z2;
                            let term = (two_band / d_res + two_band.conj() / d_anti)
                                * (prefactor * inv_w2);
                            out_dynamic[fi][a][b][cc] += term;
                        }
                    }
                }
            }
        }
    }
}
