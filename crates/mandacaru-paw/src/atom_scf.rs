//! The isolated atom of a dataset through the engine's own periodic spinor SCF (gate G13 and the
//! spin-orbit calibration of the generator).
//!
//! One atom sits in the middle of a cubic periodic box, Gamma only, in the DZP basis the engine
//! builds for the dataset and under the dataset's own functional, with a Fermi-Dirac occupation.
//! This is the crystal setup, build and solve of `periodic::setup` and `periodic::solver`, not a
//! second implementation: the eigenvalues are those the engine gives a Bi atom in a crystal run.
//! A spherical atom puts its levels in `j` multiplets (`2j + 1` states, split by the cubic box by
//! a few meV): [`clusters`] groups them.
//!
//! The Fermi level of an open shell sits inside a multiplet and puts the same fraction of an
//! electron on each of its states, so the density stays spherical; a narrow smearing of a
//! half-filled `d` or `f` shell oscillates between the near-degenerate multiplets and does not
//! converge. The solver therefore tries a ladder of widths, the narrowest first, and reports the
//! one that converged.
//!
//! The SCF itself is `periodic::atom_scf::levels`: `paw` sits below `periodic`, so the generator
//! and the gates take it as an [`AtomSolver`] from their caller.
use super::record::PawDataset;
use mandacaru_math::{Context, Result};

/// The text an unconverged isolated atom's error begins with ([`not_converged`]).
pub const NOT_CONVERGED: &str = "the isolated atom did not converge";

/// Whether `error` is the one the [`AtomSolver`] raises when no width and mixing of the ladder converges
/// the SCF (a half-filled open shell may not): the atom cannot be measured, which is not a
/// failure to run.
pub fn not_converged(error: &mandacaru_math::Error) -> bool {
    error.to_string().contains(NOT_CONVERGED)
}

/// The engine's isolated-atom SCF of a dataset: `periodic::atom_scf::levels`, handed in by the
/// caller of the generator and of the gates.
pub type AtomSolver = fn(&Context, &PawDataset, &Controls) -> Result<Levels>;

/// Box and numerical controls of the atom (the values the calibration of the library was made at).
#[derive(Clone, Copy, Debug)]
pub struct Controls {
    /// Edge of the cubic cell (Angstrom).
    pub box_edge: f64,
    /// Grid spacing (Angstrom).
    pub spacing: f64,
    /// Fermi-Dirac widths (eV) tried in turn until the SCF converges.
    pub widths: &'static [f64],
    /// Linear mixing of the density, tried in turn at each width (a half-filled shell may need
    /// the smaller step).
    pub mixings: &'static [f64],
    pub max_iterations: usize,
    /// Only this width (eV) is tried, not the ladder: the rounds of one calibration measure an
    /// open shell at the occupations of its first round.
    pub only_width: Option<f64>,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            box_edge: 10.,
            spacing: 0.2,
            widths: &[0.02, 0.1, 0.4],
            mixings: &[0.25, 0.08],
            max_iterations: 150,
            only_width: None,
        }
    }
}

/// One spinor level of the atom at Gamma.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    /// Hartree, in the engine's zero (the mean electrostatic potential of the box), not the
    /// vacuum or the all-electron one.
    pub energy: f64,
    /// Fermi-Dirac occupation, 0 to 1 per spinor state.
    pub occupation: f64,
    /// The share of the level on the atom's `s`, `p`, `d` and `f` orbitals (the Loewdin weights
    /// of `periodic::fatbands`, summing to one over the orbitals of the basis; `g` and above are
    /// not counted). It names the shell a multiplet belongs to: the engine's levels carry no
    /// quantum numbers, and groups of the right degeneracies are not enough to pick a shell (the
    /// `5p3/2` quartet below the `4f5/2` sextet of holmium has those of a `d` pair).
    pub character: [f64; 4],
}

impl Level {
    /// A level that is not known to belong to any shell: every [`Cluster::of_shell`] accepts it.
    /// For a hand-built spectrum.
    pub fn unlabeled(energy: f64, occupation: f64) -> Level {
        Level {
            energy,
            occupation,
            character: [1.; 4],
        }
    }
}

/// The share on the orbitals of an `l` a group must have to belong to the shells of that `l`.
pub const SHELL_CHARACTER: f64 = 0.5;

/// The spinor levels of the atom at Gamma.
#[derive(Clone, Debug)]
pub struct Levels {
    /// Every level, ascending in energy.
    pub levels: Vec<Level>,
    /// Fermi-Dirac width (eV) of the converged SCF.
    pub width: f64,
    /// Iterations of the converged SCF.
    pub iterations: usize,
    /// The total energy of the cell (Hartree). Two box edges of the same atom differ by the
    /// energy per volume a dataset's constants put into a crystal ([`super::validate`] G15).
    pub energy: f64,
}

/// A group of degenerate levels of the spherical atom (a `j` multiplet).
#[derive(Clone, Copy, Debug)]
pub struct Cluster {
    /// The lowest level of the group (Hartree).
    pub energy: f64,
    pub count: usize,
    /// Mean occupation per state.
    pub occupation: f64,
    /// Mean [`Level::character`] of its states.
    pub character: [f64; 4],
}

impl Cluster {
    /// The group is a level of a shell of angular momentum `l`: at least [`SHELL_CHARACTER`] of
    /// it sits on the atom's orbitals of that `l`.
    pub fn of_shell(&self, l: usize) -> bool {
        self.character.get(l).is_some_and(|&w| w >= SHELL_CHARACTER)
    }
}

/// Degenerate groups of ascending `levels`: a level within `tolerance` (Hartree) of the first of
/// its group belongs to it. The cubic box splits a `j` multiplet by a few meV.
pub fn clusters(levels: &[Level], tolerance: f64) -> Vec<Cluster> {
    let mut out: Vec<Cluster> = Vec::new();
    for level in levels {
        match out.last_mut() {
            Some(c) if (level.energy - c.energy).abs() < tolerance => {
                let n = c.count as f64;
                c.occupation = (c.occupation * n + level.occupation) / (n + 1.);
                for (mean, w) in c.character.iter_mut().zip(level.character) {
                    *mean = (*mean * n + w) / (n + 1.);
                }
                c.count += 1;
            }
            _ => out.push(Cluster {
                energy: level.energy,
                count: 1,
                occupation: level.occupation,
                character: level.character,
            }),
        }
    }
    out
}
