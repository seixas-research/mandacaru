//! The converged state of a plane-wave calculation as a file: the coefficients of every k-point
//! and spin channel, the density, the compensation moments and the DFT+U occupations, which a later
//! run starts its self-consistency from ([`super::solve_from`]); a converged state converges again
//! in the second iteration, to the energy it was saved at.
//!
//! The file is the crystal checkpoint's container (`mandacaru_math::checkpoint`): a checksum, a
//! version, and an identity the reader checks before it reads a number: the system (the grid, every
//! k-point, the electrons, the starting state), the method (functional, precision and the cutoff),
//! the PAW datasets and the physical options. A float32 run's file holds four-byte numbers. The
//! reader compares the size of every section with what the crystal gives it before it reserves
//! anything, and reserves each section from the context before it allocates it.

use super::{
    basis::Basis,
    gather::{self, Layout},
    scf::PlaneWaveResult,
    Request, Start,
};
use crate::{
    input::Crystal,
    invalid,
    real::PeriodicReal,
    setup::PeriodicSetup,
    solver::checkpoint::{complex, datasets_digest, flat, physical_options, system_digest},
    Options,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{
    checkpoint::{write_as, Reader},
    product,
    sha256::sha256,
    Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::path::Path;

/// The kind of file.
const KIND: &str = "planewave-state";

fn identity<R: PeriodicReal>(
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
) -> [(String, String); 4] {
    [
        ("system".to_string(), system_digest(medium)),
        (
            "method".to_string(),
            format!(
                "planewave {} at {} with a cutoff of {:016x}",
                medium.functional,
                medium.precision.name(),
                request.cutoff.to_bits()
            ),
        ),
        (
            "options".to_string(),
            sha256(physical_options(options).as_bytes()),
        ),
        ("datasets".to_string(), datasets_digest(medium)),
    ]
}

/// The grid fields of a saved density (a spin channel each, or the Pauli channels of a spinor) and
/// the components of a state (two for a spinor, its up and down parts stacked).
fn layout<R: PeriodicReal>(medium: &Crystal<R>) -> (usize, usize) {
    if medium.spinor {
        (medium.field_channels(), 2)
    } else {
        (medium.spins, 1)
    }
}

/// Writes the converged `ground` state of `medium` to `path` (atomically).
pub fn save_state<R: PeriodicReal>(
    path: &Path,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
    ground: &PlaneWaveResult<R>,
) -> Result<()> {
    write_state(path, medium, request, options, ground, &ground.states)
}

/// [`save_state`] of a ground state solved on the ranks of a group ([`super::solve_on`]): every
/// rank completes the blocks of its own points with the others' (a collective, held only while
/// the file is written), rank 0 writes the file, and every rank returns its outcome. The file is
/// the one a single process writes, to the byte.
pub fn save_state_on<R: PeriodicReal>(
    ranks: Ranks<'_>,
    path: &Path,
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
    ground: &PlaneWaveResult<R>,
) -> Result<()> {
    if ranks.is_whole() {
        return save_state(path, medium, request, options, ground);
    }
    let ctx = &medium.context;
    let counts = Basis::<R>::new(ctx, setup, request.cutoff)?.counts();
    let components = layout(medium).1;
    let mut states = ground.states.clone();
    let bands = ground.eigenvalues.first().map_or(0, Vec::len);
    let brought = gather::fill_foreign(
        ranks,
        ctx,
        &Layout {
            spins: medium.spins,
            nk: medium.points.len(),
            rows: &counts.iter().map(|&c| components * c).collect::<Vec<_>>(),
            bands,
        },
        &mut states,
    )?;
    let written = if ranks.rank() == 0 {
        write_state(path, medium, request, options, ground, &states)
    } else {
        Ok(())
    };
    drop(brought);
    ranks.together(written)
}

fn write_state<R: PeriodicReal>(
    path: &Path,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
    ground: &PlaneWaveResult<R>,
    states: &[DMatrix<Complex<R>>],
) -> Result<()> {
    if states.is_empty() {
        return Err(mandacaru_math::Error::Unsupported(
            "the converged state holds no states to save".into(),
        ));
    }
    let named = identity(medium, request, options);
    let named: Vec<(&str, &str)> = named
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let ctx = &medium.context;
    let nsets = states.len();
    let bands = states[0].ncols();
    let occupations = &ground.hubbard_occupations;
    let shape = [
        ground.spins as u64,
        medium.points.len() as u64,
        bands as u64,
        ground.density.len() as u64,
        ground.moments.len() as u64,
        occupations.len() as u64,
    ];
    write_as(
        path,
        KIND,
        &named,
        medium.precision,
        4 + nsets + occupations.len() + ground.sphere_state.len(),
        |file| {
            file.put_indices("shape", &shape)?;
            file.put_as(
                "density",
                &ground
                    .density
                    .iter()
                    .map(|v| v.report())
                    .collect::<Vec<f64>>(),
            )?;
            file.put_as("moments", &flat(ground.moments.iter()))?;
            file.put_as(
                "occupations",
                &ground
                    .occupations
                    .iter()
                    .flatten()
                    .map(|v| v.report())
                    .collect::<Vec<f64>>(),
            )?;
            for (t, block) in states.iter().enumerate() {
                let _held = ctx.reserve(product(&[block.len(), 16])?)?;
                file.put_as(&format!("c{t}"), &flat(block.iter()))?;
            }
            for (i, row) in occupations.iter().enumerate() {
                file.put_as(&format!("h{i}"), &flat(row.iter()))?;
            }
            for (i, block) in ground.sphere_state.iter().enumerate() {
                file.put_as(&format!("s{i}"), &flat(block.iter()))?;
            }
            Ok(())
        },
    )
}

/// The state saved in `path` for this crystal, cutoff and physical options. A file written for
/// another crystal, dataset, functional, precision or cutoff, a damaged or edited file, and a file
/// of another format version are refused by name; so is a section whose size is not the one this
/// crystal gives it.
pub fn load_state<R: PeriodicReal>(
    path: &Path,
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
) -> Result<Start<R>> {
    let named = identity(medium, request, options);
    let named: Vec<(&str, &str)> = named
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let ctx = &medium.context;
    let shown = path.display();
    let mut reader = Reader::open(ctx, path, KIND, &named)?;
    let (spins, nk, n) = (
        medium.spins,
        medium.points.len(),
        medium.grid.index.points(),
    );
    let (channels, components) = layout(medium);
    let counts = Basis::<R>::new(ctx, setup, request.cutoff)?.counts();
    let shape = reader.get_indices("shape")?;
    if shape.len() != 6
        || shape[0] != spins as u64
        || shape[1] != nk as u64
        || shape[3] != (channels * n) as u64
        || shape[4] != medium.initial_q.as_slice().len() as u64
    {
        return Err(invalid(format!(
            "{shown} holds a state of another size than this crystal's"
        )));
    }
    let bands = usize::try_from(shape[2]).map_err(|_| invalid("a damaged state file"))?;
    let smallest = counts.iter().copied().min().unwrap_or(0);
    if bands == 0 || bands > components * smallest {
        return Err(invalid(format!(
            "{shown} holds {bands} bands, more than the {} plane waves of the smallest k-point",
            components * smallest
        )));
    }
    let hubbard = usize::try_from(shape[5]).map_err(|_| invalid("a damaged state file"))?;
    let size = |name: &str, want: usize| -> Result<()> {
        match reader.len(name) {
            Some(have) if have == want => Ok(()),
            _ => Err(invalid(format!(
                "{shown} holds the section {name} with another size than this crystal's"
            ))),
        }
    };
    size("density", channels * n)?;
    size("moments", 2 * medium.initial_q.as_slice().len())?;
    for t in 0..spins * nk {
        size(&format!("c{t}"), 2 * components * counts[t % nk] * bands)?;
    }
    for i in 0..hubbard {
        if reader.len(&format!("h{i}")).is_none() {
            return Err(invalid(format!(
                "{shown} holds fewer DFT+U occupations than its shape says"
            )));
        }
    }
    let density: Vec<R> = reader
        .get("density")?
        .iter()
        .map(|&v| R::constant(v))
        .collect();
    let moments: Vec<Complex<R>> = complex(&reader.get("moments")?);
    let mut states = Vec::with_capacity(spins * nk);
    for t in 0..spins * nk {
        let values = reader.get(&format!("c{t}"))?;
        let _built = ctx.reserve(product(&[values.len(), std::mem::size_of::<R>()])?)?;
        states.push(DMatrix::from_vec(
            components * counts[t % nk],
            bands,
            complex(&values),
        ));
    }
    // The band occupations: absent from a file written before they were saved.
    let occupations = match reader.len("occupations") {
        None => Vec::new(),
        Some(have) if have == spins * nk * bands => reader
            .get("occupations")?
            .chunks_exact(bands)
            .map(|row| row.iter().map(|&v| R::constant(v)).collect())
            .collect(),
        Some(_) => {
            return Err(invalid(format!(
                "{shown} holds the section occupations with another size than this crystal's"
            )))
        }
    };
    let mut hubbard_occupations = Vec::with_capacity(hubbard);
    for i in 0..hubbard {
        let values = reader.get(&format!("h{i}"))?;
        hubbard_occupations.push(complex(&values));
    }
    // The spheres' exact one-center state: absent from a file written before it was saved, where
    // the run starts it from the reference atom's.
    let mut sphere_state = Vec::new();
    while reader.len(&format!("s{}", sphere_state.len())).is_some() {
        let values = reader.get(&format!("s{}", sphere_state.len()))?;
        sphere_state.push(complex(&values));
    }
    Ok(Start {
        states,
        occupations,
        density,
        moments,
        hubbard_occupations,
        sphere_state,
    })
}
