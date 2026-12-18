//! The isolated atom of a dataset through the engine's own periodic SCF: one atom in the middle
//! of a cubic box, Gamma only, in the DZP basis the engine builds for the dataset and under its
//! own functional, with a Fermi-Dirac occupation (gate G13 and the spin-orbit calibration of the
//! generator, which take [`levels`] as their `paw::atom_scf::AtomSolver`). The controls, the
//! levels and their grouping live in `paw::atom_scf`.
use super::{invalid, spectrum::Smearing, Options};
use mandacaru_math::{Context, Result};
use mandacaru_paw::{
    atom_scf::Controls, atom_scf::Level, atom_scf::Levels, atom_scf::NOT_CONVERGED,
    record::PawDataset,
};
use serde_json::json;
use std::sync::Arc;

const HARTREE_EV: f64 = 27.211_386_245_988;
const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// A copy of `ds` the setup can own.
fn shared(ctx: &Context, ds: &PawDataset) -> Result<Arc<PawDataset>> {
    let parts = ds.parts(ctx)?;
    let mut tables = Vec::with_capacity(parts.tables.len());
    for (name, values) in &parts.tables {
        let mut buffer = ctx.allocate::<f64>(values.len())?;
        buffer.as_mut_slice().copy_from_slice(values);
        tables.push((name.clone(), buffer));
    }
    Ok(Arc::new(PawDataset::from_parts(ctx, &parts.text, tables)?))
}

/// The levels of the isolated atom of `ds`, by the narrowest width of `how.widths` whose SCF
/// converges. A scalar dataset runs as a collinear calculation, a Dirac one as a spinor.
pub fn levels(ctx: &Context, ds: &PawDataset, how: &Controls) -> Result<Levels> {
    let edge = how.box_edge * ANGSTROM;
    let count = (how.box_edge / how.spacing).round_ties_even().max(1.) as u64;
    let request = json!({
        "lattice": [edge, 0., 0., 0., edge, 0., 0., 0., edge],
        "grid_shape": [count, count, count],
        "atoms": [{"species": 0, "symbol": ds.symbol, "fractional": [0.5, 0.5, 0.5], "moment": 0.}],
        "mesh": {"size": [1, 1, 1], "gamma": true},
        "functional": ds.xc,
        "precision": "float64",
        "basis_size": "DZP",
        "spinor": !ds.spin_orbit.is_empty(),
        "spin": false,
        "symmetry": false,
        "charge": 0.,
        "projector_basis": "raw",
    });
    let input = super::setup::parse_input_json(&request)?;
    let setup = super::setup::create_setup(ctx, input, vec![shared(ctx, ds)?])?;
    let crystal = setup.build(ctx)?;
    let only = [how.only_width.unwrap_or(0.)];
    let ladder: &[f64] = if how.only_width.is_some() {
        &only
    } else {
        how.widths
    };
    for &width in ladder {
        for &mixing in how.mixings {
            let options = Options {
                max_iterations: how.max_iterations,
                smearing: Smearing::FermiDirac,
                width: width / HARTREE_EV,
                mixing,
                ..Options::default()
            };
            let result = crystal.solve(&options)?;
            if !result.converged {
                continue;
            }
            let energies = result
                .eigenvalues
                .first()
                .ok_or_else(|| invalid("the isolated atom has no k-point"))?;
            let occupations = result
                .occupations
                .first()
                .filter(|o| o.len() == energies.len())
                .ok_or_else(|| {
                    invalid("the isolated atom's occupations do not match its levels")
                })?;
            // The shell each level belongs to: its weight on the orbitals of each `l`.
            let bands = super::fatbands::fatbands_at(&crystal, &setup, &result, &[[0.; 3]])?;
            let orbitals = bands.orbitals.len();
            if bands.n_bands != energies.len() || bands.weights.len() != energies.len() * orbitals {
                return Err(invalid(
                    "the isolated atom's orbital weights do not match its levels",
                ));
            }
            let mut levels: Vec<Level> = Vec::with_capacity(energies.len());
            for (band, (&energy, &occupation)) in energies.iter().zip(occupations).enumerate() {
                let mut character = [0.; 4];
                for (orbital, w) in bands.orbitals.iter().zip(&bands.weights[band * orbitals..]) {
                    if let Some(share) = character.get_mut(orbital.l) {
                        *share += w;
                    }
                }
                levels.push(Level {
                    energy,
                    occupation,
                    character,
                });
            }
            levels.sort_by(|a, b| a.energy.total_cmp(&b.energy));
            return Ok(Levels {
                levels,
                width,
                iterations: result.history.len(),
                energy: result.energy,
            });
        }
    }
    Err(invalid(format!(
        "{NOT_CONVERGED} ({}) at Fermi-Dirac widths {:?} eV and mixings {:?} in {} iterations",
        ds.symbol, how.widths, how.mixings, how.max_iterations
    )))
}
