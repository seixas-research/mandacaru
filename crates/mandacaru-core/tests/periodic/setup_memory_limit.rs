//! The sums of the periodic setup over the reciprocal lattice (the Coulomb coupling of the
//! compensation charges, its derivative with respect to the atomic positions and to the strain)
//! give the same bits under any memory limit. The limit sizes the block of wave vectors the
//! sums hold at a time; where a partial sum ends is a property of the problem, so a small limit
//! only cuts each fixed unit into smaller pieces and carries the running sum across them.
//!
//! The cell is one conventional fcc Al cell with the s, p and d channels of every atom (36
//! channels, 25 600 wave vectors inside the cutoff): under the roomy limit every sum spans
//! several units, and under the small one every unit spans several blocks. The sums over the
//! alias star of a grid frequency (the derivatives of the hats and the ions contracted with a
//! field on the grid) are tested on a cubic grid of the same cell. Needs `MANDACARU_PAW_PATH`.
use crate::setup_support::*;

use mandacaru_math::{Context, SpatialGrid};
use mandacaru_periodic::{
    setup::electrostatics::couplings, setup::electrostatics::max_wavenumber,
    setup::gradients::dense_gradients, setup::gradients::hat_overlaps,
    setup::gradients::ion_overlaps, setup::shapes::Atom, setup::shapes::Shapes,
    setup::shapes::Sites, setup::shapes::Transient, setup::shapes::COMPENSATION_CUTOFF,
    setup::strain_sums::couplings_strain,
};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex64;

const ROOMY: usize = 512 << 20;
const SMALL: usize = 16 << 20;

struct Cell {
    atoms: Vec<Atom>,
    channels: Vec<(usize, usize, i32)>,
    lattice: Matrix3<f64>,
}
impl Cell {
    fn aluminum() -> Self {
        let shipped = Shipped::read("lda-sr", "Al");
        let a = 4.05 / mandacaru_math::units::BOHR_TO_ANGSTROM;
        let atoms: Vec<Atom> = [[0., 0., 0.], [0.5, 0.5, 0.], [0.5, 0., 0.5], [0., 0.5, 0.5]]
            .iter()
            .map(|site| Atom {
                center: [site[0] * a, site[1] * a, site[2] * a],
                charge: shipped.charge,
                compensation_radius: shipped.compensation_radius,
            })
            .collect();
        let channels = (0..atoms.len())
            .flat_map(|atom| {
                (0..3usize).flat_map(move |l| (-(l as i32)..=l as i32).map(move |m| (atom, l, m)))
            })
            .collect();
        Self {
            atoms,
            channels,
            lattice: Matrix3::from_diagonal(&Vector3::new(a, a, a)),
        }
    }
    fn sites(&self) -> Sites<'_> {
        Sites {
            atoms: &self.atoms,
            channels: &self.channels,
            lattice: self.lattice,
            sigma: 0.67,
        }
    }
}

/// Every number the three sums produce, as named lists of bits.
fn sums(cell: &Cell, limit: usize) -> Vec<(String, Vec<u64>)> {
    let ctx = Context::new(Some(1), limit).unwrap();
    let sites = cell.sites();
    let shapes = Shapes::new(&ctx, &sites, 20.).unwrap();
    let bits = |values: &[Complex64]| -> Vec<u64> {
        values
            .iter()
            .flat_map(|v| [v.re.to_bits(), v.im.to_bits()])
            .collect()
    };
    let mut out = Vec::new();
    let c = couplings(&ctx, &shapes, &sites, COMPENSATION_CUTOFF).unwrap();
    out.push(("couplings U".into(), bits(c.u.as_slice())));
    out.push(("couplings U_ion".into(), bits(c.u_ion.as_slice())));
    out.push(("couplings E_ion".into(), vec![c.e_ion.to_bits()]));
    let g = dense_gradients(&ctx, &shapes, &sites, COMPENSATION_CUTOFF).unwrap();
    for atom in 0..cell.atoms.len() {
        for axis in 0..3 {
            let item = g.get(atom, axis);
            out.push((format!("gradient U {atom} {axis}"), bits(&item.u)));
            out.push((format!("gradient U_ion {atom} {axis}"), bits(&item.u_ion)));
            out.push((
                format!("gradient E_ion {atom} {axis}"),
                vec![item.e_ion.to_bits()],
            ));
        }
    }
    let s = couplings_strain(&ctx, &shapes, &sites, COMPENSATION_CUTOFF).unwrap();
    for p in 0..3 {
        for q in 0..3 {
            out.push((format!("strain U {p} {q}"), bits(s.u(p, q))));
            out.push((format!("strain U_ion {p} {q}"), bits(s.u_ion(p, q))));
            out.push((
                format!("strain E_ion {p} {q}"),
                vec![s.e_ion[p][q].to_bits()],
            ));
        }
    }
    drop((c, g, s, shapes));
    assert_eq!(ctx.memory_used(), 0, "the sums leak their budget");
    out
}

#[test]
fn the_reciprocal_sums_of_the_setup_are_bitwise_the_same_under_any_memory_limit() {
    let cell = Cell::aluminum();
    let roomy = sums(&cell, ROOMY);
    let small = sums(&cell, SMALL);
    // A digest of every bit (FNV-1a), printed so that two builds can be compared by their lines.
    let digest = roomy.iter().flat_map(|(_, values)| values.iter()).fold(
        0xcbf2_9ce4_8422_2325u64,
        |hash, value| {
            value.to_le_bytes().iter().fold(hash, |h, byte| {
                (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        },
    );
    println!(
        "{} lists of bits under {} MiB, digest {digest:016x}",
        roomy.len(),
        ROOMY >> 20
    );
    let differences = differing(&roomy, &small);
    assert!(
        differences.is_empty(),
        "the memory limit changed the sums:\n{}",
        differences.join("\n")
    );
}

/// The lists of bits that differ between the roomy and the small run, by name.
fn differing(roomy: &[(String, Vec<u64>)], small: &[(String, Vec<u64>)]) -> Vec<String> {
    roomy
        .iter()
        .zip(small)
        .filter_map(|((name, a), (_, b))| {
            let apart = a.iter().zip(b).filter(|(x, y)| x != y).count();
            (apart > 0).then(|| {
                format!(
                    "{name}: {apart} of {} numbers differ under {} MiB",
                    a.len(),
                    SMALL >> 20
                )
            })
        })
        .collect()
}

/// The derivatives of the hats and of the ions contracted with a field on a cubic grid of the
/// cell, the alias star of every frequency on the Nyquist faces averaged: the entries of the
/// star are added in ranges the problem fixes, and under the small limit the held pieces of a
/// range are smaller than it. Returns the bits and what the run held: the entries of the alias
/// table and the vectors a piece holds.
fn alias_sums(cell: &Cell, limit: usize) -> (Vec<(String, Vec<u64>)>, usize, usize) {
    let ctx = Context::new(Some(1), limit).unwrap();
    let sites = cell.sites();
    let a = cell.lattice[(0, 0)];
    let step = [a / 16., 0., 0., 0., a / 16., 0., 0., 0., a / 16.];
    let grid = SpatialGrid::new([16; 3], [0.; 3], step, true).unwrap();
    let weights: Vec<Complex64> = (0..grid.index.points())
        .map(|j| Complex64::new((0.37 * j as f64).sin(), (0.11 * j as f64).cos()))
        .collect();
    let shapes = Shapes::new(&ctx, &sites, max_wavenumber(&ctx, &grid).unwrap()).unwrap();
    let bits = |values: Vec<[Complex64; 3]>| -> Vec<u64> {
        values
            .iter()
            .flatten()
            .flat_map(|v| [v.re.to_bits(), v.im.to_bits()])
            .collect()
    };
    let hats = hat_overlaps(&ctx, &grid, &shapes, &sites, &weights).unwrap();
    let ions = ion_overlaps(&ctx, &grid, &sites, &weights).unwrap();
    let entries = mandacaru_math::reciprocal::alias_table(&ctx, &grid)
        .unwrap()
        .len();
    let chunk = Transient::of(&ctx).chunk((2 * cell.channels.len() + 1) * 16 + 64);
    drop(shapes);
    assert_eq!(ctx.memory_used(), 0, "the sums leak their budget");
    (
        vec![
            ("hat overlaps".into(), bits(hats)),
            ("ion overlaps".into(), bits(ions)),
        ],
        entries,
        chunk,
    )
}

#[test]
fn the_alias_sums_of_the_derivatives_are_bitwise_the_same_under_any_memory_limit() {
    let cell = Cell::aluminum();
    let (roomy, entries, roomy_chunk) = alias_sums(&cell, ROOMY);
    let (small, _, chunk) = alias_sums(&cell, SMALL);
    println!(
        "{entries} alias entries: {roomy_chunk} vectors a piece under {} MiB, {chunk} under {} MiB",
        ROOMY >> 20,
        SMALL >> 20
    );
    assert!(
        entries > 2 * chunk,
        "the small run cuts the alias entries into pieces"
    );
    let differences = differing(&roomy, &small);
    assert!(
        differences.is_empty(),
        "the memory limit changed the sums:\n{}",
        differences.join("\n")
    );
}
