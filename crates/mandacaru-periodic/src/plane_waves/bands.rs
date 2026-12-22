//! The bands of the converged plane-wave ground state at other k-points: one non-self-consistent
//! diagonalization of the Hamiltonian of the converged density and compensation moments (and DFT+U
//! occupations) on the k-points of a second setup of the same cell, the points of a band path.
//!
//! The setup of the path carries the same cell, ions, grid and widths as the setup of the solve
//! and the path's k-points (whole, without symmetry), so the local potential, the coupling and the
//! projector tables are the ones of the solve and only the plane-wave spheres differ.
//!
//! **A screened hybrid.** The exact exchange of a state of the path sums over the occupied states of
//! the whole mesh of the SCF, moved to every point of its stars (`super::exchange`), so the path takes
//! the converged states, occupations and sphere terms of the solve as they are: the density, the
//! local potential, the moments and the sphere operator `-fraction O_s` stay those of the SCF. The
//! exchange of the path's own states is the compressed operator of the exchange module, built from
//! the vectors in hand and rebuilt until the levels stop moving (the fixed point is the eigenproblem
//! of the exact operator).
//!
//! **A spinor crystal** diagonalizes the two-component operator ([`super::spinor`]) at the path's
//! points with the Pauli channels of the converged density, the spin-orbit term and the sphere terms
//! of the converged states, and a meta-GGA adds its `v_tau` from the converged kinetic-energy
//! density, so the path of the SCF's own points returns the SCF's levels.

use super::{
    basis::Basis,
    exchange::{self, Divergence, Occupied, Targets},
    gather::{self, Layout},
    guess::start_block,
    projectors::{species_tables, Projections},
    scf::{
        coupling, diagonalize_spins, short_range_grid, spin_couplings, Couplings, Group,
        PlaneWaveResult,
    },
    spinor::{self, Frame, SpinOrbit},
    Request,
};
use crate::{
    input::Crystal,
    invalid,
    real::PeriodicReal,
    screened_exchange::Screening,
    setup::PeriodicSetup,
    solver::{
        fields::{exchange_correlation_in, local_potential_in},
        Options,
    },
};
use mandacaru_communications::Ranks;
use mandacaru_math::{block_eigen::Options as EigenOptions, fft::Fft3, Result};
use mandacaru_paw::shell;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::collections::BTreeMap;

/// The levels of the path stop moving, for a hybrid, under this many Hartree between two rebuilds of
/// the exchange (the eigensolver's own tolerance is `1e-6` on the residual, so the levels are good
/// to far less).
const EXCHANGE_LEVELS: f64 = 1e-7;
/// The most rebuilds of the exchange of the path's states.
const EXCHANGE_ROUNDS: usize = 30;

/// The levels and projections of the bands of a path.
pub struct PathBands<R> {
    /// The levels (Hartree, the medium's reference added), one row per k-point and spin channel,
    /// spin-major.
    pub levels: Vec<Vec<R>>,
    /// The `(atom, l)` channels of the projections, sorted.
    pub shells: Vec<(usize, usize)>,
    /// Per row of `levels`, `bands x shells` row-major: the charge of each state, in electrons per
    /// state, inside the augmentation sphere of each `(atom, l)` channel, from the all-electron
    /// partial waves: `sum_m sum_ij <psi|p_i> <phi_i|phi_j>_sphere <p_j|psi>` for a state normalized
    /// in the overlap metric. Each is non-negative and the channels of an atom sum to the state's
    /// charge in that atom's sphere, at most one.
    pub weights: Vec<Vec<R>>,
}

/// The converged ground state a band path starts from: the cell's setup and crystal, the result of
/// the solve and the options it ran with (a screened hybrid reads the states, the occupations and
/// the divergence treatment).
pub struct Ground<'a, R: PeriodicReal> {
    pub setup: &'a PeriodicSetup,
    pub medium: &'a Crystal<R>,
    pub result: &'a PlaneWaveResult<R>,
    pub options: &'a Options,
}

/// The plane waves and projections of the solve's own k-points: what the exchange of its states
/// is formed from along a path.
struct SolveBasis<R: PeriodicReal> {
    basis: Basis<R>,
    projections: Projections<R>,
}

/// The bands of the k-points of `setup`, spin-major (one row per k-point and spin channel), at the
/// converged `ground` state of the same cell. `request` carries the cutoff and the number of
/// bands of the solve.
pub fn bands<R: PeriodicReal>(
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    ground: &Ground<'_, R>,
    request: &Request,
) -> Result<PathBands<R>> {
    bands_on(Ranks::whole(), setup, medium, ground, request)
}

/// [`bands`] of a ground state solved on the ranks of a group ([`super::solve_on`]): a hybrid's
/// exchange reads the occupied states of every point, so every rank completes the blocks of its
/// own with the others' (a collective, held only while the path runs), and then forms the whole
/// path from the same numbers, so each rank holds the levels and weights of one process to the
/// bit. A semilocal path reads no state and runs as it is.
pub fn bands_on<R: PeriodicReal>(
    ranks: Ranks<'_>,
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    ground: &Ground<'_, R>,
    request: &Request,
) -> Result<PathBands<R>> {
    let solved = ground.result;
    let definition = mandacaru_models::functional(&medium.functional)?;
    let meta = definition.requires_tau;
    let hybrid = definition.screened_exchange.is_some();
    let spinor = medium.spinor;
    let ctx = &medium.context;
    let n = medium.grid.index.points();
    let nk = medium.points.len();
    let spins = medium.spins;
    // The fields of the density: a spin channel each, or the Pauli channels of a spinor.
    let channels = if spinor {
        medium.field_channels()
    } else {
        spins
    };
    if solved.density.len() != channels * n || solved.spins != spins {
        return Err(invalid(
            "the converged state does not belong to the cell of the band path",
        ));
    }
    if meta && solved.kinetic_density.as_ref().map(Vec::len) != Some(channels * n) {
        return Err(invalid(
            "the converged state of a meta-GGA crystal holds no kinetic-energy density",
        ));
    }
    let mut basis = Basis::<R>::new(ctx, setup, request.cutoff)?;
    if meta {
        basis = basis.with_momenta(ctx)?;
    }
    let counts = basis.counts();
    let components = if spinor { 2 } else { 1 };
    let wanted = solved.eigenvalues.first().map_or(0, Vec::len);
    let bands = request.bands.unwrap_or(wanted);
    let smallest = counts.iter().copied().min().unwrap_or(0);
    if bands == 0 || bands > components * smallest {
        return Err(invalid(format!(
            "{bands} bands cannot be solved in the {} plane waves of the smallest k-point of the path",
            components * smallest
        )));
    }
    let tables = species_tables(ctx, setup, &basis)?;
    let projections = Projections::new(ctx, setup, &basis, &tables)?;
    // A float32 run in a raw projector basis applies its sphere terms through the dual projections.
    let dual_projections = if !spinor
        && medium
            .sphere_hartree()?
            .is_some_and(|spheres| spheres.is_dual() && !solved.sphere_state.is_empty())
    {
        Some(Projections::dual(ctx, setup, &basis)?)
    } else {
        None
    };
    let spin_orbit = if spinor {
        SpinOrbit::new(ctx, setup, &basis, &tables)?
    } else {
        None
    };
    let operators = setup.operators()?.rounded::<R>();
    let mut fft = Fft3::<R>::new(ctx, medium.grid.index.shape())?;
    let v_sr = short_range_grid(ctx, setup, &tables, &mut fft)?;

    let terms = exchange_correlation_in(
        medium,
        &mut fft,
        &solved.density,
        solved.kinetic_density.as_deref(),
    )?;
    let v_tau: Option<Vec<R>> = terms
        .kinetic_potential
        .as_ref()
        .map(|v| v.as_slice().to_vec());
    let local = local_potential_in(
        medium,
        &mut fft,
        &solved.density,
        &solved.moments,
        terms.potential,
        None,
    )?;
    // A spinor keeps all its Pauli channels in one potential; a collinear crystal one per spin.
    let potentials: Vec<Vec<R>> = if spinor {
        let mut all = local.local.as_slice().to_vec();
        for (to, &v) in all[..n].iter_mut().zip(&v_sr) {
            *to += v;
        }
        vec![all]
    } else {
        (0..spins)
            .map(|s| {
                local.local.as_slice()[s * n..(s + 1) * n]
                    .iter()
                    .zip(&v_sr)
                    .map(|(&a, &b)| a + b)
                    .collect()
            })
            .collect()
    };
    let kinetic: Option<Vec<Vec<R>>> = v_tau
        .as_ref()
        .map(|v| (0..spins).map(|s| v[s * n..(s + 1) * n].to_vec()).collect());
    let couple = coupling(medium, &operators.ion_operator, local.moments.as_slice());
    let hubbard = medium.hubbard.as_ref().filter(|h| h.is_active());
    // The DFT+U operator of a spinor is its four spin blocks; a collinear crystal has one operator
    // per spin channel.
    let mut spin_blocks = match (spinor, hubbard) {
        (true, Some(spec)) => Some(spinor::hubbard_blocks(
            spec,
            medium,
            &solved.hubbard_occupations,
        )?),
        _ => None,
    };
    let mut coupled = if spinor {
        Couplings::plain(vec![couple])
    } else {
        spin_couplings(
            hubbard,
            medium,
            &couple,
            &solved.hubbard_occupations,
            &solved.sphere_state,
        )?
    };
    // The exact exchange of a hybrid: the sphere operator of the solve's states is added to the
    // coupling once; the grid part is the compressed operator of the path's own states.
    let held = if hybrid {
        let basis = Basis::<R>::new(ctx, ground.setup, request.cutoff)?;
        let tables = species_tables(ctx, ground.setup, &basis)?;
        let projections = Projections::new(ctx, ground.setup, &basis, &tables)?;
        Some(SolveBasis { basis, projections })
    } else {
        None
    };
    // The solve's states of every point: a group's ranks hold their own block each.
    let mut sources: Vec<DMatrix<Complex<R>>> = Vec::new();
    let _brought = match (&held, ranks.is_whole()) {
        (Some(h), false) => {
            sources = solved.states.clone();
            gather::fill_foreign(
                ranks,
                ctx,
                &Layout {
                    // A spinor's states are one two-component block per point.
                    spins: if spinor { 1 } else { spins },
                    // The points of the solve, which the path's own mesh need not share.
                    nk: ground.medium.points.len(),
                    rows: &h
                        .basis
                        .counts()
                        .iter()
                        .map(|&c| components * c)
                        .collect::<Vec<_>>(),
                    bands: wanted,
                },
                &mut sources,
            )?
        }
        _ => None,
    };
    let occupied = held.as_ref().map(|h| Occupied {
        medium: ground.medium,
        basis: &h.basis,
        projections: &h.projections,
        vectors: if sources.is_empty() {
            &solved.states
        } else {
            &sources
        },
        occupations: &solved.occupations,
    });
    if let Some(occupied) = &occupied {
        let Screening { fraction, .. } = Screening::of(ground.medium)?;
        let (one_center, _) = exchange::one_center_terms(occupied, fraction)?;
        if spinor {
            // The spheres of the exchange act on the projections like the DFT+U operator.
            spin_blocks = Some(spinor::add_blocks(
                spin_blocks.take(),
                spinor::split_blocks(&one_center[0]),
            ));
        } else {
            for (couple, one_center) in coupled.couples.iter_mut().zip(&one_center) {
                *couple += one_center;
            }
        }
    }

    let mut vectors: Vec<DMatrix<Complex<R>>> = (0..spins * nk)
        .map(|t| {
            if spinor {
                spinor::start_block::<R>(counts[t % nk], bands, t as u64)
            } else {
                start_block::<R>(counts[t % nk], bands, t as u64)
            }
        })
        .collect();
    let mut options = EigenOptions::with_tolerance(R::constant(1e-6));
    options.max_iterations = 200;
    // Without exchange the loop below runs once; with it, the compressed operator is rebuilt from
    // the latest vectors until the levels stop moving.
    let divergence = Divergence::of(
        ground.options.exxdiv_treatment,
        ground.setup.pins.truncation,
    );
    let mut compressed: Option<Vec<DMatrix<Complex<R>>>> = None;
    let mut previous: Option<Vec<Vec<R>>> = None;
    let mut rounds = 0;
    let levels = loop {
        let levels = if spinor {
            spinor::diagonalize_frozen(
                ctx,
                &Frame {
                    basis: &basis,
                    projections: &projections,
                    spin_orbit: spin_orbit.as_ref(),
                    couple: &coupled.couples[0],
                    augmentation: &operators.augmentation,
                    hubbard: spin_blocks.as_ref(),
                    potential: &potentials[0],
                    channels,
                    exchange: compressed.as_deref(),
                    kinetic: v_tau.as_deref(),
                },
                &mut fft,
                &mut vectors,
                &options,
                "the bands of the path",
            )?
        } else {
            diagonalize_spins(
                &potentials,
                kinetic.as_deref(),
                compressed.as_deref(),
                ctx,
                &basis,
                &projections,
                &coupled.couples,
                coupled.sphere(dual_projections.as_ref()),
                &operators.augmentation,
                &mut fft,
                &mut vectors,
                &Group::whole(nk, bands),
                &options,
                false,
                "the bands of the path",
            )?
            .0
        };
        let Some(occupied) = &occupied else {
            break levels;
        };
        let moved = previous.as_ref().map_or(f64::INFINITY, |old| {
            levels
                .iter()
                .flatten()
                .zip(old.iter().flatten())
                .map(|(a, b)| (*a - *b).report().abs())
                .fold(0., f64::max)
        });
        if moved < EXCHANGE_LEVELS {
            break levels;
        }
        rounds += 1;
        if rounds > EXCHANGE_ROUNDS {
            return Err(invalid(format!(
                "the exchange of the path's states did not settle in {EXCHANGE_ROUNDS} rounds (levels still moving by {moved:.2e} Ha)"
            )));
        }
        let targets = Targets {
            medium,
            basis: &basis,
            projections: &projections,
            vectors: &vectors,
        };
        compressed = Some(exchange::build_at(
            occupied, &targets, &mut fft, divergence,
        )?);
        previous = Some(levels);
    };
    let reference = medium.reference;
    let mut shells: Vec<(usize, usize)> = setup.projectors.iter().map(|q| (q.atom, q.l)).collect();
    shells.sort_unstable();
    shells.dedup();
    // One group per (atom, l, m): the rows of the projector matrix and the radial overlap of the
    // all-electron partial waves in the sphere, so a state's charge in the channel is
    // `sum_ij conj(c_i) G_ij c_j` with `c_i = <p_i|psi>`.
    let mut groups: BTreeMap<(usize, usize, i32), Vec<(usize, usize)>> = BTreeMap::new();
    for (row, q) in setup.projectors.iter().enumerate() {
        groups
            .entry((q.atom, q.l, q.m))
            .or_default()
            .push((row, q.index));
    }
    let mut gram: BTreeMap<(usize, usize), DMatrix<f64>> = BTreeMap::new();
    for &(atom, l) in &shells {
        let dataset = setup
            .atoms_species
            .get(atom)
            .and_then(|&species| setup.datasets.get(species))
            .ok_or_else(|| invalid("a projector names an atom without a dataset"))?;
        let channel = dataset
            .channels
            .get(&(l as u32))
            .ok_or_else(|| invalid("a projector names a channel its dataset does not have"))?;
        gram.insert(
            (atom, l),
            shell::dataset_sphere_overlap(channel, dataset.r.as_slice())?,
        );
    }
    let weights = vectors
        .iter()
        .enumerate()
        .map(|(t, block)| {
            let rows = projections.matrix(t % nk).ncols();
            let overlap = exchange::project_stacked(projections.matrix(t % nk), block, components);
            let mut row = vec![R::ZERO; bands * shells.len()];
            for (&(atom, l, _), members) in &groups {
                let (Some(g), Some(channel)) = (
                    gram.get(&(atom, l)),
                    shells.iter().position(|&s| s == (atom, l)),
                ) else {
                    continue;
                };
                for band in 0..bands {
                    let mut charge = R::ZERO;
                    // A spinor state's charge in the sphere sums its two components.
                    for component in 0..components {
                        let shift = component * rows;
                        for &(a, i) in members {
                            for &(b, j) in members {
                                if i < g.nrows() && j < g.ncols() {
                                    charge += (overlap[(shift + a, band)].conj()
                                        * overlap[(shift + b, band)])
                                        .re
                                        * R::constant(g[(i, j)]);
                                }
                            }
                        }
                    }
                    row[band * shells.len() + channel] += charge;
                }
            }
            row
        })
        .collect();
    Ok(PathBands {
        levels: levels
            .into_iter()
            .map(|row| row.into_iter().map(|e| e + reference).collect())
            .collect(),
        shells,
        weights,
    })
}
