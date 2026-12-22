//! G-solid: the atom-to-solid energy transfer of a dataset, from the file alone.
//!
//! A dataset that passes every isolated-atom gate can still lose energy when its atom is put into a
//! compressed solid (measured for 3d metals, 2026-12-20: Ni with 4 to 6 GPa too much pressure, the
//! energy of the solid against the atom 0.26 eV too high, at about 22 GPa per eV). This gate asks
//! the radial question: how much energy does the frozen-core PAW atom lose, against the
//! all-electron atom, when it goes from its reference configuration in vacuum to the valence
//! configuration of the solid inside a compression wall?
//!
//! The wall is `w(r) = lambda (r - R)^2` for `r > R` and zero inside: it starts at the largest
//! augmentation radius of the file (`R`, [`wall_start`]), because the one-center terms of a PAW
//! sphere carry no external potential. The PAW energy is not formed; it is the integral along one
//! straight path in the occupations and the wall strength together (Boole's rule, five solves),
//!
//! `dE/dt = sum_i eps_i df_i/dt + lambda <w>`,
//!
//! the first term Janak's theorem at the wall of that point and the second the Hellmann-Feynman
//! derivative in the strength ([`super::transfer::Converged::wall_derivative`]). The all-electron
//! energies are two solves of the radial atom with the same wall as its confinement (the band
//! energy carries it).
use super::{
    report::Row,
    transfer::{all_electron_walled, Configuration, RadialAtom, Shell},
};
use crate::{invalid, record::PawDataset};
use mandacaru_math::{Context, Result};

/// The stride of the radial nodes the gate reads: every fourth node. The finite-difference error
/// of the radial equation falls as the square of the stride and stays within a few meV of the
/// all-electron value at this one, far below the 0.05 eV the gate resolves.
pub const GATE_STRIDE: usize = 4;
/// The wall strength `lambda` (Hartree per Bohr squared).
pub const STRENGTH: f64 = 0.1;

/// The radius (Bohr) where the wall starts: the largest augmentation radius of the file, the
/// projector cutoffs, the local potential radius and the compensation radius.
pub fn wall_start(ds: &PawDataset) -> f64 {
    ds.channels
        .values()
        .map(|c| c.r_cut)
        .fold(ds.r_cut_local.max(ds.compensation_radius), f64::max)
}

/// The wall: zero up to `start`, then `strength (r - start)^2` (Hartree).
pub fn wall(strength: f64, start: f64) -> impl Fn(f64) -> f64 + Copy {
    move |r| {
        if r > start {
            strength * (r - start) * (r - start)
        } else {
            0.
        }
    }
}

/// The valence occupations (spin-summed) of the solid the element is laid on, the subshells that
/// move between the atom and the solid. `None` for an element without a table.
pub fn solid_configuration(symbol: &str) -> Option<Configuration> {
    let make = |label: &str, shells: &[(u32, u32, f64)]| Configuration {
        label: label.to_string(),
        shells: shells
            .iter()
            .map(|&(n, l, electrons)| Shell { n, l, electrons })
            .collect(),
    };
    Some(match symbol {
        "C" => make("2s1 2p3", &[(2, 0, 1.), (2, 1, 3.)]),
        "Si" => make("3s1 3p3", &[(3, 0, 1.), (3, 1, 3.)]),
        "Al" => make("3s1 3p2", &[(3, 0, 1.), (3, 1, 2.)]),
        "Ni" => make("3d9 4s1", &[(3, 2, 9.), (4, 0, 1.)]),
        "Cu" => make("3d10 4s1", &[(3, 2, 10.), (4, 0, 1.)]),
        "Fe" => make("3d7 4s1", &[(3, 2, 7.), (4, 0, 1.)]),
        _ => return None,
    })
}

/// The energies of the transfer, Hartree.
#[derive(Clone, Debug)]
pub struct SolidTransfer {
    pub label: String,
    /// Where the wall starts (Bohr).
    pub start: f64,
    /// All-electron: the walled solid atom minus the free reference atom.
    pub all_electron: f64,
    /// PAW: the same by the path integral.
    pub paw: f64,
    /// PAW minus all-electron.
    pub error: f64,
    /// The share of the PAW energy from the wall (`lambda <w>` integrated), for diagnosis.
    pub wall_part: f64,
}

/// The transfer of `ds` from its reference atom in vacuum to `solid` inside the wall of
/// `strength` that starts at `start` (Bohr).
pub fn transfer_to(
    ctx: &Context,
    ds: &PawDataset,
    solid: &Configuration,
    strength: f64,
    start: f64,
    stride: usize,
) -> Result<SolidTransfer> {
    const WEIGHTS: [f64; 5] = [7. / 90., 32. / 90., 12. / 90., 32. / 90., 7. / 90.];
    let atom = RadialAtom::new(ctx, ds, true, stride)?.with_wall(ds, wall(1., start))?;
    let reference = Configuration {
        label: "reference".to_string(),
        shells: atom.reference_shells(),
    };
    let a = atom.completed(&reference);
    let b = atom.completed(solid);
    let held = |c: &Configuration, n: u32, l: u32| {
        c.shells
            .iter()
            .find(|s| s.n == n && s.l == l)
            .map_or(0., |s| s.electrons)
    };
    let mut keys: Vec<(u32, u32)> = a
        .shells
        .iter()
        .chain(&b.shells)
        .map(|s| (s.n, s.l))
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let (mut paw, mut wall_part) = (0., 0.);
    for (point, weight) in WEIGHTS.iter().enumerate() {
        let t = point as f64 / 4.;
        let shells: Vec<Shell> = keys
            .iter()
            .map(|&(n, l)| Shell {
                n,
                l,
                electrons: (1. - t) * held(&a, n, l) + t * held(&b, n, l),
            })
            .collect();
        let converged = atom.solve_at(ctx, &shells, t * strength)?;
        for level in &converged.levels {
            paw +=
                weight * level.energy * (held(&b, level.n, level.l) - held(&a, level.n, level.l));
        }
        paw += weight * strength * converged.wall_derivative;
        wall_part += weight * strength * converged.wall_derivative;
    }
    let free = all_electron_walled(ctx, ds, &a, None)?;
    let compressed = all_electron_walled(ctx, ds, &b, Some(&wall(strength, start)))?;
    if !free.converged || !compressed.converged {
        return Err(invalid(format!(
            "the all-electron atom of {} did not converge for the solid transfer",
            ds.symbol
        )));
    }
    let all_electron = compressed.energy - free.energy;
    Ok(SolidTransfer {
        label: format!("{} -> {} in the wall", a.label, b.label),
        start,
        all_electron,
        paw,
        error: paw - all_electron,
        wall_part,
    })
}

/// The Hartree-to-eV factor.
const HARTREE_EV: f64 = 27.211_386_245_988;

/// The G-solid row of `ds`: `|error|` in eV, reported (no threshold yet) or not applicable.
pub fn rows(ctx: &Context, ds: &PawDataset) -> Result<Vec<Row>> {
    let Some(solid) = solid_configuration(&ds.symbol) else {
        return Ok(vec![Row::not_applicable(
            "T0",
            "G-solid",
            format!("no solid configuration is tabulated for {}", ds.symbol),
        )]);
    };
    let t = transfer_to(ctx, ds, &solid, STRENGTH, wall_start(ds), GATE_STRIDE)?;
    Ok(vec![Row::measured(
        "T0",
        format!("G-solid {}", t.label),
        (t.error * HARTREE_EV).abs(),
        format!("eV; wall from {:.3} Bohr, strength {STRENGTH}", t.start),
    )])
}
