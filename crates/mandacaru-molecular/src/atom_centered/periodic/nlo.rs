//! Second-order nonlinear optical (NLO) properties of periodic all-electron `NAO-AE` crystals:
//! Second-Harmonic Generation (SHG) $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$ and its static
//! limit in the length-gauge Sipe–Ghahramani sum-over-states formalism.
//!
//! Directly reuses the symmetry analysis, Reynolds rank-3 tensor projector, and Sipe–Ghahramani
//! k-point accumulator from `mandacaru_periodic::optics::nlo`, driven by `Solid::momentum_matrices`
//! on the converged `NAO-AE` Bloch states (or an optional denser NSCF $\mathbf{k}$-mesh).

use super::{driver::Held, gw::with_full_mesh, lattice, solid::Solid};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{Result, C64};
use mandacaru_periodic::{
    optics::nlo::{
        accumulate_k_point, has_inversion, independent_shg_components, symmetrize_rank3,
        NloRequest, ShgSpectrum, AU_TO_PM_PER_V,
    },
    space_group::{self, detect},
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Detect Cartesian point-group rotation matrices of a periodic `NAO-AE` crystal.
fn point_group_rotations<R: MolecularReal>(solid: &Solid<R>) -> Vec<Matrix3<f64>> {
    // Lattice columns = transpose of row-stored `solid.grid.cell.a`.
    let lattice = Matrix3::from_fn(|r, c| solid.grid.cell.a[c][r]);
    let Some(inverse) = lattice.try_inverse() else {
        return vec![Matrix3::identity()];
    };
    let fractional: Vec<[f64; 3]> = solid
        .grid
        .rules
        .iter()
        .map(|rule| {
            let v = inverse * Vector3::from(rule.center);
            [v[0], v[1], v[2]]
        })
        .collect();
    let species: Vec<u32> = solid.numbers.iter().map(|&z| u32::from(z)).collect();
    let structure = space_group::Structure::from_columns(lattice, &fractional, &species);
    if let Ok(detection) = detect::detect(
        &solid.ctx,
        &structure,
        &space_group::Magnetism::None,
        space_group::Tolerances::default(),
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

/// Compute periodic `NAO-AE` Second-Harmonic Generation $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$
/// and its static limit on a converged [`Held`] crystal state.
///
/// If `dense_mesh` is `Some([n1, n2, n3])`, performs one non-self-consistent pass onto that denser
/// uniform mesh (semilocal/meta-GGA collinear states) before accumulating SHG.
pub fn shg<R: MolecularReal>(
    held: &Held<R>,
    request: &NloRequest,
    dense_mesh: Option<[usize; 3]>,
) -> Result<ShgSpectrum> {
    if request.frequencies.is_empty() {
        return Err(invalid("SHG requires at least one frequency"));
    }
    if !(request.damping.is_finite() && request.damping > 0.0) {
        return Err(invalid("SHG damping must be positive and finite"));
    }
    if !request.scissor.is_finite() {
        return Err(invalid("SHG scissor shift must be finite"));
    }

    with_full_mesh(held, |_basis, data| {
        let rotations = if request.reduce {
            point_group_rotations(&data.solid)
        } else {
            vec![Matrix3::identity()]
        };
        let centrosymmetric = has_inversion(&rotations);
        let independent_components = independent_shg_components(&rotations);
        let n_freq = request.frequencies.len();
        let mesh = dense_mesh.unwrap_or(data.mesh);

        // Build channel windows.
        let mut windows: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(data.channels);
        for ch in 0..data.channels {
            let occ = data.occ_count[ch];
            let unocc = data.n_bands.saturating_sub(occ);
            let (v_win, c_win) = match request.window {
                Some((v, c)) => (v.min(occ), c.min(unocc)),
                None => (occ, unocc),
            };
            if v_win == 0 || c_win == 0 {
                return Err(invalid(
                    "SHG needs at least one occupied and one unoccupied band in the window",
                ));
            }
            let indices: Vec<usize> = ((occ - v_win)..(occ + c_win)).collect();
            windows.push((v_win, c_win, indices));
        }

        // Short-circuit centrosymmetric crystals immediately (exact zero by parity).
        if centrosymmetric {
            let zero = C64::new(0.0, 0.0);
            return Ok(ShgSpectrum {
                frequencies: request.frequencies.clone(),
                damping: request.damping,
                scissor: request.scissor,
                centrosymmetric: true,
                point_group_order: rotations.len(),
                independent_components,
                tensor: vec![[[[zero; 3]; 3]; 3]; n_freq],
                tensor_pm_per_v: vec![[[[zero; 3]; 3]; 3]; n_freq],
                static_tensor: [[[0.0; 3]; 3]; 3],
                static_tensor_pm_per_v: [[[0.0; 3]; 3]; 3],
                mesh,
                kpoints: mesh[0] * mesh[1] * mesh[2],
                operations: rotations.len().max(1),
                whole_because: None,
                window: windows.iter().map(|w| (w.0, w.1)).collect(),
                residual: 0.0,
                precision: <R as mandacaru_math::Real>::PRECISION,
            });
        }

        // Optional denser NSCF mesh expansion for collinear semilocal/meta-GGA states.
        let dense_states = if let Some(d_mesh) = dense_mesh {
            if d_mesh != data.mesh {
                match held {
                    Held::Collinear {
                        basis,
                        solid,
                        state,
                    } if state.exchange_fraction == 0.0 => {
                        let kpts = lattice::mesh_unreduced(d_mesh, [false; 3])?;
                        let positions: Vec<[f64; 3]> =
                            solid.grid.rules.iter().map(|r| r.center).collect();
                        let levels: Vec<_> = solid.grid.rules.iter().map(|r| r.level).collect();
                        let d_solid = Solid::<R>::with_kpoints(
                            &solid.ctx,
                            basis,
                            &solid.grid.cell,
                            (&solid.numbers, &solid.charges),
                            &positions,
                            &levels,
                            kpts,
                        )?;
                        let bloch = d_solid.bloch_states(state)?;
                        Some((d_solid, bloch))
                    }
                    _ => {
                        return Err(invalid(
                        "dense NSCF k-mesh for NAO-AE SHG requires a semilocal/meta-GGA collinear state",
                    ));
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let nk = match &dense_states {
            Some((s, _)) => s.kpoints.len(),
            None => data.nk(),
        };
        let volume = data.solid.grid.cell.volume;
        let prefactor_scalar = (4.0 * PI / volume) * (data.degeneracy / nk as f64);

        // Parallel accumulation across k-points (in f64 for high numerical precision).
        let partials: Vec<(Vec<[[[C64; 3]; 3]; 3]>, [[[C64; 3]; 3]; 3])> = (0..nk)
            .into_par_iter()
            .map(|k| {
                let zero = C64::new(0.0, 0.0);
                let mut dyn_k = vec![[[[zero; 3]; 3]; 3]; n_freq];
                let mut stat_k = [[[zero; 3]; 3]; 3];
                for (ch, (v_win, c_win, indices)) in windows.iter().enumerate() {
                    let nb_win = v_win + c_win;
                    let (energies_full, p_full): (Vec<f64>, [DMatrix<C64>; 3]) = match &dense_states
                    {
                        Some((d_solid, bloch)) => {
                            let (ref evals, ref c) = bloch[ch][k];
                            let p_ao = d_solid.momentum_matrices(k);
                            let pm = std::array::from_fn(|a| {
                                let m = c.adjoint() * &p_ao[a] * c;
                                m.map(|z| C64::new(z.re.report(), z.im.report()))
                            });
                            (evals.clone(), pm)
                        }
                        None => {
                            let pm = data.band_momenta(ch, k);
                            let pm64 = std::array::from_fn(|a| {
                                pm[a].map(|z| C64::new(z.re.report(), z.im.report()))
                            });
                            (data.eigenvalues[ch][k].clone(), pm64)
                        }
                    };
                    let energies_win: Vec<f64> =
                        indices.iter().map(|&b| energies_full[b]).collect();
                    let p_win: [DMatrix<C64>; 3] = std::array::from_fn(|a| {
                        DMatrix::from_fn(nb_win, nb_win, |i, j| p_full[a][(indices[i], indices[j])])
                    });
                    accumulate_k_point::<f64>(
                        &energies_win,
                        &p_win,
                        *v_win,
                        nb_win,
                        prefactor_scalar,
                        request,
                        &mut dyn_k,
                        &mut stat_k,
                    );
                }
                (dyn_k, stat_k)
            })
            .collect();

        let zero = C64::new(0.0, 0.0);
        let mut raw_dynamic = vec![[[[zero; 3]; 3]; 3]; n_freq];
        let mut raw_static = [[[zero; 3]; 3]; 3];
        for (dk, sk) in partials {
            for fi in 0..n_freq {
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            raw_dynamic[fi][a][b][c] += dk[fi][a][b][c];
                        }
                    }
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        raw_static[a][b][c] += sk[a][b][c];
                    }
                }
            }
        }

        // Symmetrize dynamic and static tensors over the crystal point group and b <-> c.
        let mut tensor = Vec::with_capacity(n_freq);
        let mut residual = 0.0f64;
        for raw in &raw_dynamic {
            let sym = symmetrize_rank3(&rotations, raw);
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        num = num.max((raw[a][b][c] - sym[a][b][c]).norm());
                        den = den.max(sym[a][b][c].norm());
                    }
                }
            }
            if den > 1e-12 {
                residual = residual.max(num / den);
            }
            tensor.push(sym);
        }

        let sym_static = symmetrize_rank3(&rotations, &raw_static);
        let static_tensor = sym_static.map(|a| a.map(|b| b.map(|v| v.re)));
        let tensor_pm_per_v: Vec<[[[C64; 3]; 3]; 3]> = tensor
            .iter()
            .map(|t| t.map(|a| a.map(|b| b.map(|v| v * AU_TO_PM_PER_V))))
            .collect();
        let static_tensor_pm_per_v =
            static_tensor.map(|a| a.map(|b| b.map(|v| v * AU_TO_PM_PER_V)));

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
            mesh,
            kpoints: nk,
            operations: rotations.len().max(1),
            whole_because: None,
            window: windows.iter().map(|w| (w.0, w.1)).collect(),
            residual,
            precision: <R as mandacaru_math::Real>::PRECISION,
        })
    })
}
