//! Diagnostic criterion for nodal vs. nodeless `s` (`l = 0`) and `p` (`l = 1`) partial-wave
//! roots (`PAW_SAGA.md` §14.4, `RD6.6`).
//!
//! For an `s` or `p` channel, the norm-constrained residual-kinetic minimization can admit
//! competing nodal and nodeless branches inside `r_cut` (for example `Li 2s`, `Na 3s`, `Bi 6p`).
//! A spurious node in an empty channel breaks the local chemistry, and an occupied `s`/`p`
//! partial wave with an unphysical inner core-spike or degenerate tail slope can distort
//! molecular bond curves. This module evaluates the radial node count, tail-slope match at
//! `r_cut`, inner-lobe peak ratio, and `H1` smoothness of each `s`/`p` channel's primary
//! partial wave.
use super::view::{Channel, Key, Smooth};
use crate::invalid;
use mandacaru_math::Result;
use std::collections::BTreeMap;

/// Classification of the primary `s` or `p` partial-wave root inside `r_cut`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootKind {
    /// Zero radial nodes inside `(0, r_cut]`.
    Nodeless,
    /// One or more radial nodes inside `(0, r_cut]`, not exceeding the all-electron node count.
    Nodal,
    /// More radial nodes inside `(0, r_cut]` than the all-electron reference wave.
    SpuriousNode,
}

impl RootKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nodeless => "nodeless",
            Self::Nodal => "nodal",
            Self::SpuriousNode => "spurious_node",
        }
    }
}

/// Diagnostic summary of an `s` or `p` channel's primary partial-wave root.
#[derive(Debug, Clone, PartialEq)]
pub struct SpRootDiagnostic {
    pub l: usize,
    pub wave_index: usize,
    pub r_cut: f64,
    pub occupied: bool,
    pub smooth_nodes: usize,
    pub ae_nodes: usize,
    pub kind: RootKind,
    /// Ratio of the inner lobe peak (inside the outermost node) to the overall peak inside `r_cut`
    /// (`0.0` when nodeless).
    pub inner_peak_ratio: f64,
    /// Smooth radial derivative `dR~/dr` at `r_cut`.
    pub tail_slope: f64,
    /// Absolute mismatch `|dR~/dr - dR_ae/dr|` at `r_cut`.
    pub tail_slope_mismatch: f64,
    /// Normalized inner-sphere `H1` smoothness `int_0^{r_c} (du~/dr)^2 dr / int_0^{r_c} u~^2 dr`
    /// (Hartree-scale kinetic proxy on the radial grid).
    pub inner_kinetic_proxy: f64,
    /// Whether the root satisfies the bond-curve stability criterion.
    pub stable: bool,
}

/// Maximum allowed inner-lobe-to-peak amplitude ratio for a nodal `s`/`p` partial wave.
pub const INNER_PEAK_RATIO_LIMIT: f64 = 2.5;
/// Relative tolerance on tail-slope matching at `r_cut`.
pub const TAIL_SLOPE_TOLERANCE: f64 = 5e-2;

fn radial_nodes_and_last_index(values: &[f64]) -> (usize, Option<usize>) {
    let top = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if top == 0.0 {
        return (0, None);
    }
    let threshold = 1e-6 * top;
    let mut nodes = 0usize;
    let mut last_idx = None;
    let mut prev: Option<(usize, f64)> = None;
    for (i, &v) in values.iter().enumerate() {
        if v.abs() <= threshold {
            continue;
        }
        if let Some((_pi, pv)) = prev {
            if pv.signum() != v.signum() {
                nodes += 1;
                last_idx = Some(i);
            }
        }
        prev = Some((i, v));
    }
    (nodes, last_idx)
}

fn boundary_slope(r: &[f64], values: &[f64], k: usize) -> f64 {
    if k >= 2 {
        let h = r[k] - r[k - 1];
        (3.0 * values[k] - 4.0 * values[k - 1] + values[k - 2]) / (2.0 * h)
    } else if k >= 1 {
        (values[k] - values[k - 1]) / (r[k] - r[k - 1])
    } else {
        0.0
    }
}

fn inner_kinetic_proxy(r: &[f64], radial: &[f64], inside: usize) -> f64 {
    if inside < 3 {
        return 0.0;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 1..inside {
        let dr = r[i] - r[i - 1];
        let u0 = r[i - 1] * radial[i - 1];
        let u1 = r[i] * radial[i];
        let du = (u1 - u0) / dr;
        num += du * du * dr;
        den += 0.5 * (u0 * u0 + u1 * u1) * dr;
    }
    if den > 0.0 {
        0.5 * num / den
    } else {
        0.0
    }
}

fn primary_wave_index(channel: &Channel) -> usize {
    channel
        .energies
        .iter()
        .zip(&channel.occupations)
        .position(|(&e, &occ)| occ > 0.0 && e < 0.0)
        .unwrap_or(0)
}

/// Evaluate the nodal vs. nodeless `s`/`p` partial-wave root diagnostic for one channel.
pub fn evaluate_channel(r: &[f64], channel: &Channel) -> Result<SpRootDiagnostic> {
    if r.len() < 4 {
        return Err(invalid("sp_roots: radial grid too short"));
    }
    let wave_index = primary_wave_index(channel);
    let (Some(pseudo), Some(ae)) = (
        channel.pseudo_waves.get(wave_index),
        channel.ae_waves.get(wave_index),
    ) else {
        return Err(invalid(format!(
            "sp_roots: channel l={} is missing partial wave {wave_index}",
            channel.l
        )));
    };
    let ps = pseudo.as_slice();
    let ae = ae.as_slice();
    if ps.len() != r.len() || ae.len() != r.len() {
        return Err(invalid("sp_roots: partial wave length mismatch"));
    }
    let inside = r
        .iter()
        .take_while(|&&x| x <= channel.r_cut + 1e-12)
        .count()
        .max(2)
        .min(r.len());
    let ps_in = &ps[..inside];
    let ae_in = &ae[..inside];
    let (smooth_nodes, last_node_idx) = radial_nodes_and_last_index(ps_in);
    let (ae_nodes, _) = radial_nodes_and_last_index(ae_in);
    let kind = if smooth_nodes > ae_nodes {
        RootKind::SpuriousNode
    } else if smooth_nodes > 0 {
        RootKind::Nodal
    } else {
        RootKind::Nodeless
    };
    let peak = ps_in.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let inner_peak_ratio = match last_node_idx {
        Some(idx) if peak > 0.0 => ps_in[..idx].iter().fold(0.0_f64, |m, v| m.max(v.abs())) / peak,
        _ => 0.0,
    };
    let k = inside - 1;
    let tail_slope = boundary_slope(r, ps, k);
    let ae_tail_slope = boundary_slope(r, ae, k);
    let tail_slope_mismatch = (tail_slope - ae_tail_slope).abs();
    let tail_nondegenerate = peak > 0.0 && ps[k].abs() > 1e-6 * peak;
    let occupied = channel
        .occupations
        .get(wave_index)
        .copied()
        .is_some_and(|o| o > 0.0);
    let kinetic_proxy = inner_kinetic_proxy(r, ps, inside);
    let slope_ok = tail_slope_mismatch <= TAIL_SLOPE_TOLERANCE * ae_tail_slope.abs().max(1.0);
    let ratio_ok = kind != RootKind::Nodal || inner_peak_ratio <= INNER_PEAK_RATIO_LIMIT;
    let stable = kind != RootKind::SpuriousNode
        && tail_nondegenerate
        && slope_ok
        && ratio_ok
        && kinetic_proxy.is_finite();
    Ok(SpRootDiagnostic {
        l: channel.l,
        wave_index,
        r_cut: channel.r_cut,
        occupied,
        smooth_nodes,
        ae_nodes,
        kind,
        inner_peak_ratio,
        tail_slope,
        tail_slope_mismatch,
        inner_kinetic_proxy: kinetic_proxy,
        stable,
    })
}

/// Evaluate [`evaluate_channel`] for every scalar `s` (`l = 0`) and `p` (`l = 1`) channel in
/// `smooth`.
pub fn diagnose_sp_roots(smooth: &Smooth) -> Result<BTreeMap<usize, SpRootDiagnostic>> {
    let r = smooth.r.as_slice();
    let mut out = BTreeMap::new();
    for l in 0..=1 {
        if let Some(channel) = smooth.channel(l) {
            let key = Key { l, kappa: None };
            let _ = key;
            out.insert(l, evaluate_channel(r, channel)?);
        }
    }
    Ok(out)
}
