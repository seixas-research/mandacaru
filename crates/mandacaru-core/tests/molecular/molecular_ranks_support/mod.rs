//! Shared by the `molecular_ranks_*` tests: one small molecule whose Cholesky vectors are split
//! across simulated ranks, and the numbers of a run named so that two runs are compared by their
//! bits.
#![allow(dead_code)]

use mandacaru_communications::InProcess;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MeanField, MolecularIntegrals, ScfOptions};

const BOHR: f64 = 0.529177210903;

/// A zigzag chain of `atoms` hydrogen atoms (0.9 Angstrom apart along z, 0.3 off the axis in
/// turn) carrying the Gaussian basis with `virtual_orbitals` empty shells on every atom, on a
/// 0.5 Angstrom grid whose padded Poisson box stays on one lane: a small molecule (`5 * atoms`
/// orbitals with two shells) whose factorization takes a fraction of a second.
pub fn chain(ctx: &Context, atoms: usize, virtual_orbitals: usize) -> MolecularIntegrals {
    chain_on(ctx, atoms, virtual_orbitals, 0.5)
}

/// [`chain`] on a grid of `spacing` Angstrom.
pub fn chain_on(
    ctx: &Context,
    atoms: usize,
    virtual_orbitals: usize,
    spacing: f64,
) -> MolecularIntegrals {
    let positions: Vec<[f64; 3]> = (0..atoms)
        .map(|i| [3.5 + 0.3 * (i % 2) as f64, 3.5, 2.2 + 0.9 * i as f64])
        .collect();
    let length = 4.4 + 0.9 * (atoms - 1) as f64;
    let geometry = Geometry::new(
        vec![1; atoms],
        positions,
        [[7., 0., 0.], [0., 7., 0.], [0., 0., length]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing / BOHR; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        crate::basis_specs::gto_hydrogen(virtual_orbitals),
        "spectral",
        None,
    )
    .unwrap()
}

/// A group of `ranks` simulated ranks: one rank per simulated node, so that every rank has the
/// same 1 GiB budget whatever the size of the group, and one worker thread each.
pub fn group(ranks: usize) -> InProcess {
    InProcess::new(ranks, 1 << 30)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
}

pub fn scf() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    }
}

/// An FNV-1a digest of the bits of the numbers, printed so that two builds of the library can be
/// compared by their output lines.
pub fn digest<'a>(values: impl IntoIterator<Item = &'a f64>) -> u64 {
    values
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, value| {
            value.to_bits().to_le_bytes().iter().fold(hash, |h, byte| {
                (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        })
}

/// Every number of a converged state: the energies, the history, the levels, the densities and
/// the orbitals.
pub fn numbers(state: &MeanField) -> Vec<f64> {
    assert!(state.converged);
    let mut out = vec![
        state.electronic_energy,
        state.reference_energy,
        state.hartree_energy,
        state.xc_energy,
    ];
    for i in &state.iterations {
        out.extend([
            i.iteration as f64,
            i.energy,
            i.delta.unwrap_or(0.),
            i.residual,
        ]);
    }
    for levels in &state.energies {
        out.extend(levels);
    }
    for d in &state.densities {
        out.extend(d.iter().flat_map(|v| [v.re, v.im]));
    }
    for c in &state.coefficients {
        out.extend(c.iter().flat_map(|v| [v.re, v.im]));
    }
    out
}

/// The bits of the numbers, for an exact comparison.
pub fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}
