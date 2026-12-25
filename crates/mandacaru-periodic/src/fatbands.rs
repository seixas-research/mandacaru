//! Fatbands (orbital-, species-, atom-, and spin-projected band structures) along arbitrary
//! fractional $\mathbf{k}$-paths, reusing Mandacaru's Löwdin-orthogonalized PAW-LCAO
//! projections ($\mathbf{S}^{1/2}\mathbf{C}$) for strict consistency with PDOS.
//!
//! Supports spin-unpolarized (`spins=1`), collinear spin-polarized (`spins=2`), and
//! two-component spinor / spin-orbit coupled (`spinor=true`) calculations, including
//! spin-texture expectations $(\langle \sigma_x \rangle, \langle \sigma_y \rangle, \langle \sigma_z \rangle)$.

use crate::real::PeriodicReal;
use crate::setup::PeriodicSetup;
use crate::{invalid, Crystal, PeriodicResult};
use mandacaru_math::{archive::Scalar, product, Result, C64};
use num_complex::Complex;
use rayon::prelude::*;

/// Metadata describing one projected real-orbital channel in [`FatbandsData`].
#[derive(Clone, Debug)]
pub struct OrbitalDescriptor {
    /// Atom index in `setup.centers`.
    pub atom: usize,
    /// Chemical species symbol (e.g., `"Si"`, `"Au"`).
    pub species: String,
    /// Angular momentum quantum number `l` (`0=s, 1=p, 2=d, 3=f, ...`).
    pub l: usize,
    /// Real spherical harmonic label (e.g., `"s"`, `"px"`, `"py"`, `"pz"`, `"dxy"`, `"dz2"`).
    pub label: String,
}

/// Complete fatband dataset along `kpoints_frac`.
#[derive(Clone, Debug)]
pub struct FatbandsData {
    /// Number of spin channels (`1` for unpolarized or spinor, `2` for collinear spin-polarized).
    pub spins: usize,
    /// Whether the calculation is two-component spinor (SOC).
    pub spinor: bool,
    /// Number of $\mathbf{k}$-points along the path.
    pub n_k: usize,
    /// Number of bands per spin channel and $\mathbf{k}$-point.
    pub n_bands: usize,
    /// Orbital descriptors (`len = n_orbitals`), ordered by shell and real harmonic.
    pub orbitals: Vec<OrbitalDescriptor>,
    /// Eigenvalues (Hartree), shape `(spins, n_k, n_bands)` flattened row-major.
    pub eigenvalues: Vec<f64>,
    /// Projected orbital weights $w_{s,k,n,o} \ge 0$, shape `(spins, n_k, n_bands, n_orbitals)`
    /// flattened row-major. Sums over `o` to `1.0` for every `(s, k, n)`.
    pub weights: Vec<f64>,
    /// Spin-texture expectation values $(\langle \sigma_x \rangle, \langle \sigma_y \rangle, \langle \sigma_z \rangle)$
    /// in $[-1, 1]$ for `spinor = true` (`len = n_k * n_bands * 3`), empty otherwise.
    pub spin_texture: Vec<f64>,
}

/// Computes fatbands (eigenvalues, real-orbital Löwdin weights, and optional SOC spin textures)
/// at the given `fractional_k` points.
pub fn fatbands_at<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &PeriodicSetup,
    result: &PeriodicResult<R>,
    fractional_k: &[[f64; 3]],
) -> Result<FatbandsData>
where
    Complex<R>: Scalar,
{
    if fractional_k.is_empty() {
        return Err(invalid("fatbands require a non-empty k-point list"));
    }
    let weights = vec![1.0 / fractional_k.len() as f64; fractional_k.len()];
    let points = setup.matrices_at::<R>(&c.context, fractional_k, &weights)?;
    fatbands_in(c, setup, result, &points)
}

fn real_harmonic_label(l: usize, m: i32) -> String {
    match (l, m) {
        (0, 0) => "s".into(),
        (1, 0) => "pz".into(),
        (1, 1) => "px".into(),
        (1, -1) => "py".into(),
        (2, 0) => "dz2".into(),
        (2, 1) => "dxz".into(),
        (2, -1) => "dyz".into(),
        (2, 2) => "dx2-y2".into(),
        (2, -2) => "dxy".into(),
        (3, 0) => "fz3".into(),
        (3, 1) => "fxz2".into(),
        (3, -1) => "fyz2".into(),
        (3, 2) => "fzx2-zy2".into(),
        (3, -2) => "fxyz".into(),
        (3, 3) => "fx3-3xy2".into(),
        (3, -3) => "f3x2y-y3".into(),
        _ => format!("l{l}m{m:+}"),
    }
}

/// Maps each shell in `setup.shells` to its atom index and constructs the unitary
/// complex-to-real spherical-harmonic transformation groups.
struct RealOrbitalMap {
    descriptors: Vec<OrbitalDescriptor>,
    /// Each entry corresponds to one `OrbitalDescriptor` and holds `(row_in_basis, coeff)` pairs
    /// such that `sum_i coeff_i * v_{row_i}` gives the real-orbital amplitude.
    combinations: Vec<Vec<(usize, C64)>>,
}

fn build_real_orbital_map(setup: &PeriodicSetup) -> Result<RealOrbitalMap> {
    let mut descriptors = Vec::new();
    let mut combinations = Vec::new();

    for shell in setup.shells.shells() {
        let mut best_atom = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (a_idx, &c) in setup.centers.iter().enumerate() {
            let dx = shell.center[0] - c[0];
            let dy = shell.center[1] - c[1];
            let dz = shell.center[2] - c[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_atom = a_idx;
            }
        }
        let species = setup
            .atoms_species
            .get(best_atom)
            .and_then(|&sp| setup.datasets.get(sp))
            .map(|ds| ds.symbol.clone())
            .unwrap_or_else(|| "X".into());

        // Pair (m, -m) inside the shell for real spherical harmonics.
        let mut m_to_row = std::collections::BTreeMap::new();
        for (&m, &row) in shell.ms.iter().zip(&shell.rows) {
            m_to_row.insert(m, row);
        }

        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for (&m, &row_pos) in &m_to_row {
            if m == 0 {
                descriptors.push(OrbitalDescriptor {
                    atom: best_atom,
                    species: species.clone(),
                    l: shell.l,
                    label: real_harmonic_label(shell.l, 0),
                });
                combinations.push(vec![(row_pos, C64::new(1.0, 0.0))]);
            } else if m > 0 {
                if let Some(&row_neg) = m_to_row.get(&-m) {
                    let sign = if m % 2 == 1 { -1.0 } else { 1.0 };
                    // Cosine-like real harmonic (+m)
                    descriptors.push(OrbitalDescriptor {
                        atom: best_atom,
                        species: species.clone(),
                        l: shell.l,
                        label: real_harmonic_label(shell.l, m),
                    });
                    combinations.push(vec![
                        (row_pos, C64::new(sign * inv_sqrt2, 0.0)),
                        (row_neg, C64::new(inv_sqrt2, 0.0)),
                    ]);
                    // Sine-like real harmonic (-m)
                    descriptors.push(OrbitalDescriptor {
                        atom: best_atom,
                        species: species.clone(),
                        l: shell.l,
                        label: real_harmonic_label(shell.l, -m),
                    });
                    combinations.push(vec![
                        (row_pos, C64::new(0.0, inv_sqrt2)),
                        (row_neg, C64::new(0.0, -sign * inv_sqrt2)),
                    ]);
                } else {
                    descriptors.push(OrbitalDescriptor {
                        atom: best_atom,
                        species: species.clone(),
                        l: shell.l,
                        label: real_harmonic_label(shell.l, m),
                    });
                    combinations.push(vec![(row_pos, C64::new(1.0, 0.0))]);
                }
            } else if !m_to_row.contains_key(&-m) {
                descriptors.push(OrbitalDescriptor {
                    atom: best_atom,
                    species: species.clone(),
                    l: shell.l,
                    label: real_harmonic_label(shell.l, m),
                });
                combinations.push(vec![(row_pos, C64::new(1.0, 0.0))]);
            }
        }
    }

    Ok(RealOrbitalMap {
        descriptors,
        combinations,
    })
}

fn fatbands_in<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &PeriodicSetup,
    result: &PeriodicResult<R>,
    points: &[super::KPoint<R>],
) -> Result<FatbandsData>
where
    Complex<R>: Scalar,
{
    let ctx = &c.context;
    let n_k = points.len();
    let m = c.bands();
    let n = c.grid.index.points();
    let is_hybrid = c.screened_exchange()?.is_some();
    let orb_map = build_real_orbital_map(setup)?;
    let n_orb = orb_map.descriptors.len();

    let tasks = product(&[c.spins, n_k])?;
    let solve = |task: usize| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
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
        let (e, _, y) = super::solver::diagonalize_with_exchange(
            c,
            point,
            if c.spinor {
                potential
            } else {
                &potential[s * n..(s + 1) * n]
            },
            result.moment_potential.as_slice(),
            super::optics::momentum::kinetic_potential(c, result, s)?,
            result.projector_operator(s),
            exchange.as_ref(),
        )?;
        let eigenvalues: Vec<f64> = e.iter().map(|v| (*v + c.reference).report()).collect();

        let mut band_weights = vec![0.0f64; m * n_orb];
        let mut spin_tex = if c.spinor {
            vec![0.0f64; m * 3]
        } else {
            Vec::new()
        };

        let spatial_m = c.m;
        for band in 0..m {
            for (o_idx, combo) in orb_map.combinations.iter().enumerate() {
                let w = if c.spinor {
                    let mut amp_up = C64::new(0.0, 0.0);
                    let mut amp_dn = C64::new(0.0, 0.0);
                    for &(row, coeff) in combo {
                        let v_up = y[(row, band)];
                        let v_dn = y[(spatial_m + row, band)];
                        amp_up += coeff * C64::new(v_up.re.report(), v_up.im.report());
                        amp_dn += coeff * C64::new(v_dn.re.report(), v_dn.im.report());
                    }
                    amp_up.norm_sqr() + amp_dn.norm_sqr()
                } else {
                    let mut amp = C64::new(0.0, 0.0);
                    for &(row, coeff) in combo {
                        let v = y[(row, band)];
                        amp += coeff * C64::new(v.re.report(), v.im.report());
                    }
                    amp.norm_sqr()
                };
                band_weights[band * n_orb + o_idx] = w;
            }

            if c.spinor {
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for row in 0..spatial_m {
                    let vu = y[(row, band)];
                    let vd = y[(spatial_m + row, band)];
                    let cu = C64::new(vu.re.report(), vu.im.report());
                    let cd = C64::new(vd.re.report(), vd.im.report());
                    let cross = cu.conj() * cd;
                    sx += 2.0 * cross.re;
                    sy += 2.0 * cross.im;
                    sz += cu.norm_sqr() - cd.norm_sqr();
                }
                spin_tex[band * 3] = sx;
                spin_tex[band * 3 + 1] = sy;
                spin_tex[band * 3 + 2] = sz;
            }
        }

        Ok((eigenvalues, band_weights, spin_tex))
    };

    let solved = if is_hybrid {
        (0..tasks).map(solve).collect::<Result<Vec<_>>>()?
    } else {
        match ctx.pool() {
            Some(pool) => pool.install(|| {
                (0..tasks)
                    .into_par_iter()
                    .map(solve)
                    .collect::<Result<Vec<_>>>()
            })?,
            None => (0..tasks).map(solve).collect::<Result<Vec<_>>>()?,
        }
    };

    let mut eigenvalues = Vec::with_capacity(tasks * m);
    let mut weights = Vec::with_capacity(tasks * m * n_orb);
    let mut spin_texture = if c.spinor {
        Vec::with_capacity(tasks * m * 3)
    } else {
        Vec::new()
    };

    for (ev, bw, st) in solved {
        eigenvalues.extend(ev);
        weights.extend(bw);
        if c.spinor {
            spin_texture.extend(st);
        }
    }

    Ok(FatbandsData {
        spins: c.spins,
        spinor: c.spinor,
        n_k,
        n_bands: m,
        orbitals: orb_map.descriptors,
        eigenvalues,
        weights,
        spin_texture,
    })
}

/// Sum fatband weights over the selected orbital mask (`weights` has trailing dimension `n_orb`).
pub fn project_fatbands(weights: &[f64], n_orb: usize, mask: &[bool]) -> Result<Vec<f64>> {
    if n_orb == 0 || mask.len() != n_orb {
        return Err(invalid(format!(
            "fatband mask length {} does not match orbital count {n_orb}",
            mask.len()
        )));
    }
    if weights.len() % n_orb != 0 {
        return Err(invalid(format!(
            "fatband weights length {} is not divisible by orbital count {n_orb}",
            weights.len()
        )));
    }
    let selected: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| keep.then_some(i))
        .collect();
    let rows = weights.len() / n_orb;
    let mut out = vec![0.0f64; rows];
    if selected.is_empty() {
        return Ok(out);
    }
    for (row, dst) in out.iter_mut().enumerate() {
        let base = row * n_orb;
        let mut s = 0.0f64;
        for &o in &selected {
            s += weights[base + o];
        }
        *dst = s;
    }
    Ok(out)
}
