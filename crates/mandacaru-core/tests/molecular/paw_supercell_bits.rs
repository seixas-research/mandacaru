//! The bits of the PAW-LCAO supercell's pair engine (`mandacaru_periodic::wannier::downfold::basis`)
//! at float64: the streamed and the stored Cholesky columns, the frame's overlap, the two-body
//! energies, force and strain derivative, and the overlap's motion, hashed as bit patterns on a
//! hydrogen chain. A change of the engine that must not move a float64 result shows the same line
//! before and after. Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support::{cells_of, hydrogen_chain_cell};
use mandacaru_math::{Context, C64};
use mandacaru_molecular::{periodic::paw::PawSupercell, MolecularIntegrals};
use mandacaru_paw::pair_leaves::PairColumns;
use mandacaru_periodic::wannier::downfold::{
    basis::{self, BasisCoulomb, StoredColumns},
    SupercellEngine,
};
use nalgebra::DMatrix;
use std::sync::Arc;

fn fold(hash: u64, bits: u64) -> u64 {
    hash.rotate_left(7) ^ bits
}

fn reals(hash: u64, values: &[f64]) -> u64 {
    values.iter().fold(hash, |h, v| fold(h, v.to_bits()))
}

fn complexes(hash: u64, values: impl IntoIterator<Item = C64>) -> u64 {
    values
        .into_iter()
        .fold(hash, |h, z| fold(fold(h, z.re.to_bits()), z.im.to_bits()))
}

#[test]
fn float64_supercell_pair_engine_bits_of_the_hydrogen_chain() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = Arc::new(cells_of(
        &ctx,
        "lda-sr",
        false,
        &hydrogen_chain_cell(),
        1,
        [0.; 3],
    ));
    let mesh = [2, 1, 1];
    let integrals = MolecularIntegrals::paw_supercell(&ctx, setup.clone(), mesh, None).unwrap();
    let cells = PawSupercell::new(&ctx, &setup, mesh).unwrap();
    let (crystal, points, harmonics, frame) = (
        &cells.crystal,
        &cells.points[..],
        &cells.harmonics,
        &integrals.lowdin,
    );
    let streamed = BasisCoulomb::new(crystal, mesh, points, harmonics, frame).unwrap();
    let stored = StoredColumns::new(crystal, mesh, points, harmonics, frame).unwrap();
    let m = streamed.m();
    let pairs = m * (m + 1) / 2;
    let mut hash = 0u64;
    hash = reals(hash, &streamed.diagonal().unwrap());
    hash = reals(hash, &stored.diagonal().unwrap());
    for pivot in 0..pairs {
        hash = reals(hash, &streamed.column(pivot).unwrap());
        hash = reals(hash, &stored.column(pivot).unwrap());
    }
    hash = complexes(hash, streamed.metric.iter().copied());
    hash = complexes(hash, stored.metric.iter().copied());
    println!("bits supercell columns and metric: {hash:016x}");
    let size = cells.n_cells() * cells.m;
    let identity = DMatrix::<f64>::identity(size, size);
    let forms = vec![
        (
            1.,
            DMatrix::from_fn(size, size, |i, j| 1. / (1. + (i as f64 - j as f64).abs())),
        ),
        (
            0.5,
            DMatrix::from_fn(size, size, |i, j| 1. / (1. + (i * j) as f64)),
        ),
    ];
    let engine = SupercellEngine::new(crystal, mesh).unwrap();
    let energies =
        basis::two_body_energies(crystal, mesh, points, harmonics, &identity, &forms, &engine)
            .unwrap();
    let force =
        basis::two_body_gradient(crystal, mesh, points, harmonics, &identity, &forms, &engine)
            .unwrap();
    let stress =
        basis::two_body_stress(crystal, mesh, points, harmonics, &identity, &forms, &engine)
            .unwrap();
    let mut hash = reals(0, &energies);
    for v in force.functions.iter().chain(&force.shapes) {
        hash = reals(hash, v);
    }
    hash = reals(hash, &[force.imaginary, force.samples, stress.imaginary]);
    for t in [
        &stress.functions,
        &stress.jacobian,
        &stress.kernel,
        &stress.shapes,
    ] {
        for row in t {
            hash = reals(hash, row);
        }
    }
    println!("bits supercell energies, force and strain: {hash:016x}");
    let (metric, charge, gap) =
        basis::metric_gradient(crystal, mesh, points, harmonics, &identity, 0, &engine).unwrap();
    let mut hash = reals(0, &[gap]);
    for m in metric.iter().chain(&charge) {
        hash = complexes(hash, m.iter().copied());
    }
    let onsite = basis::hartree_fock_onsite(crystal).unwrap();
    hash = complexes(hash, onsite.iter().copied());
    let reference = basis::reference_hartree(crystal).unwrap();
    hash = complexes(hash, reference.iter().copied());
    println!("bits supercell overlap motion and one-center blocks: {hash:016x}");
}
