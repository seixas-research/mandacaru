//! The band window of a frequency-domain optical sum, and the degenerate multiplets it must not
//! cut.
//!
//! A window `(valence, conduction)` keeps the `valence` bands below the gap and the `conduction`
//! bands above it. Kohn-Sham levels within [`SEPARATION`] of each other are one multiplet
//! ([`degenerate_sets`](crate::bloch_mesh::degenerate_sets), the one rule of the degenerate sets
//! of the default window, of the screening stars and of the isolated band groups of the Berry and
//! Wannier routes), and a diagonalization mixes the
//! states of a multiplet by whatever gauge rounding picked. A window whose edge falls inside a
//! multiplet at some k-point therefore keeps an arbitrary vector of it: the sum depends on the
//! rounding of the run (a cubic crystal's static tensor came out anisotropic by 1.9e-5 and moved by
//! 2.4e-7 between two equally valid self-consistent routes), and no symmetry holds it. Such a
//! window is refused, by name, with the nearest windows that hold whole multiplets at every point.
//!
//! [`Multiplets`] watches the levels of every point a pass visits: which counts of valence bands
//! and of conduction bands put an edge inside a multiplet at some point and channel. The check of
//! a given window ([`Multiplets::check`]) and the extension of the automatic window to whole
//! multiplets ([`Multiplets::extend`]) read the same record, so there is one rule. The tolerance
//! is [`SEPARATION`], a fixed 1e-6 Hartree (2.7e-5 eV), not tied to the accuracy of the
//! self-consistent field: the one number those routes already decide degeneracy at.
use super::super::{
    bloch_mesh::{separation, SEPARATION},
    invalid,
};
use mandacaru_math::{units::Quantity, Real, Result};
use std::collections::BTreeMap;

/// An edge of a window that falls inside a multiplet: the lower of the two neighboring bands
/// (indices from 0), the channel, the k-point and the splitting between the two (Hartree).
#[derive(Clone, Debug)]
struct Cut {
    channel: usize,
    lower: usize,
    k: [f64; 3],
    splitting: f64,
}

/// The edges that cut a multiplet, by the count of bands that puts the edge there, over the
/// k-points and channels observed.
#[derive(Clone, Debug)]
pub struct Multiplets {
    /// The valence bands of each channel.
    occupied: Vec<usize>,
    /// The bands of every channel.
    bands: usize,
    /// `valence[s]`: the counts of valence bands whose lowest band is degenerate with the one
    /// below it (the first point where that was seen).
    valence: Vec<BTreeMap<usize, Cut>>,
    /// `conduction[s]`: the counts of conduction bands whose highest band is degenerate with the
    /// one above it.
    conduction: Vec<BTreeMap<usize, Cut>>,
}

impl Multiplets {
    /// A record for channels with `occupied[s]` valence bands among `bands`.
    pub fn new(occupied: Vec<usize>, bands: usize) -> Self {
        let channels = occupied.len();
        Self {
            occupied,
            bands,
            valence: vec![BTreeMap::new(); channels],
            conduction: vec![BTreeMap::new(); channels],
        }
    }

    /// Records the edges that the `levels` (every eigenvalue, ascending, Hartree) of `channel` at
    /// the fractional k-point `k` put inside a multiplet. Only the bands the crystal keeps are
    /// windows' bands: the levels past them (the rest of the basis) are not, so a window that
    /// ends at the last kept band holds every band and cuts nothing. The levels are in the scalar
    /// of the calculation and are compared at [`separation`] of it; the splitting is recorded as
    /// the number a message prints.
    pub fn observe<R: Real>(&mut self, channel: usize, k: [f64; 3], levels: &[R]) {
        let hi = self.occupied[channel];
        let levels = &levels[..levels.len().min(self.bands)];
        let gap = separation::<R>();
        for v in 1..hi.min(levels.len()) {
            let splitting = (levels[hi - v] - levels[hi - v - 1]).mag();
            if splitting <= gap {
                self.valence[channel].entry(v).or_insert(Cut {
                    channel,
                    lower: hi - v - 1,
                    k,
                    splitting: splitting.report(),
                });
            }
        }
        for c in 1..levels.len().saturating_sub(hi) {
            let splitting = (levels[hi + c] - levels[hi + c - 1]).mag();
            if splitting <= gap {
                self.conduction[channel].entry(c).or_insert(Cut {
                    channel,
                    lower: hi + c - 1,
                    k,
                    splitting: splitting.report(),
                });
            }
        }
    }

    fn valence_cut(&self, v: usize) -> Option<&Cut> {
        self.valence.iter().find_map(|cuts| cuts.get(&v))
    }

    fn conduction_cut(&self, c: usize) -> Option<&Cut> {
        self.conduction.iter().find_map(|cuts| cuts.get(&c))
    }

    /// The most valence and conduction bands every channel has: a window holds at most these.
    fn limit(&self) -> (usize, usize) {
        (
            self.occupied.iter().copied().min().unwrap_or(1),
            self.occupied
                .iter()
                .map(|hi| self.bands - hi)
                .min()
                .unwrap_or(1),
        )
    }

    /// Whether an edge of `window` falls inside a multiplet at an observed point.
    pub fn cuts(&self, window: (usize, usize)) -> bool {
        self.valence_cut(window.0).is_some() || self.conduction_cut(window.1).is_some()
    }

    /// The smallest window that holds `window` and whole multiplets at every observed point,
    /// within the most bands every channel has: each edge moves outward until it leaves a
    /// multiplet (the edge of a channel's own last band cuts nothing).
    pub fn extend(&self, window: (usize, usize)) -> (usize, usize) {
        let limit = self.limit();
        let (mut v, mut c) = window;
        while v < limit.0 && self.valence_cut(v).is_some() {
            v += 1;
        }
        while c < limit.1 && self.conduction_cut(c).is_some() {
            c += 1;
        }
        (v, c)
    }

    /// Refuses `window` when an edge of it falls inside a multiplet at an observed point, naming
    /// the edge bands, the k-point, the splitting and the nearest windows that hold whole
    /// multiplets at every observed point.
    pub fn check(&self, window: (usize, usize)) -> Result<()> {
        let cut_valence = self.valence_cut(window.0);
        let cut_conduction = self.conduction_cut(window.1);
        if cut_valence.is_none() && cut_conduction.is_none() {
            return Ok(());
        }
        let mut edges = Vec::new();
        if let Some(cut) = cut_valence {
            edges.push(self.describe("valence", cut, false));
        }
        if let Some(cut) = cut_conduction {
            edges.push(self.describe("conduction", cut, true));
        }
        let limit = self.limit();
        let valences = nearest(window.0, limit.0, |n| self.valence_cut(n).is_some());
        let conductions = nearest(window.1, limit.1, |n| self.conduction_cut(n).is_some());
        let suggestions: Vec<String> = valences
            .iter()
            .flat_map(|v| conductions.iter().map(move |c| format!("bands=({v}, {c})")))
            .collect();
        Err(invalid(format!(
            "bands=({}, {}) cuts a degenerate multiplet, so the bands it keeps would depend on the \
             rounding of the diagonalization and break the crystal's symmetry: {}. Levels within \
             {:.1e} eV are one multiplet (band indices count from 0). The nearest windows that keep \
             whole multiplets at every k-point of the run: {}",
            window.0,
            window.1,
            edges.join("; "),
            ev(SEPARATION),
            if suggestions.is_empty() {
                "none".to_string()
            } else {
                suggestions.join(", ")
            },
        )))
    }

    fn describe(&self, side: &str, cut: &Cut, above: bool) -> String {
        let (inside, outside) = if above {
            (cut.lower, cut.lower + 1)
        } else {
            (cut.lower + 1, cut.lower)
        };
        let channel = if self.occupied.len() > 1 {
            format!(" of channel {}", cut.channel)
        } else {
            String::new()
        };
        format!(
            "the {side} edge, band {inside}{channel}, is {:.1e} eV from band {outside}, which the \
             window leaves out, at k = [{:.4}, {:.4}, {:.4}]",
            ev(cut.splitting),
            cut.k[0],
            cut.k[1],
            cut.k[2],
        )
    }
}

/// The counts nearest to `count` (at most `top`) that `is_cut` does not refuse: `count` itself
/// when it is whole, else the nearest below and the nearest above.
fn nearest(count: usize, top: usize, is_cut: impl Fn(usize) -> bool) -> Vec<usize> {
    if !is_cut(count) {
        return vec![count];
    }
    let below = (1..count).rev().find(|n| !is_cut(*n));
    let above = (count + 1..=top).find(|n| !is_cut(*n));
    below.into_iter().chain(above).collect()
}

/// `energy` (Hartree) in eV.
fn ev(energy: f64) -> f64 {
    energy * Quantity::Energy.factor(false)
}
