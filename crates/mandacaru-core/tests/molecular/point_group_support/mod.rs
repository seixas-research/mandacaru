//! What the point-group tests of the molecular harness share (`orbital_irreps`,
//! `point_group_pruning`, `pruned_pool_checkpoint`, `scf_symmetrize`): the hydrogen clusters of the
//! synthetic PAW-LCAO set, the ADAPT problem options, the bent triatomic's three problems, the
//! aligned all-electron water, and the grid operations that realize its point group.
use crate::paw_forces_support::synthetic::{integrals_with, solve, Method};

use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::{
    irreps::OrbitalIrreps,
    symmetry::{orbitals, OrbitalSymmetry},
    MeanField, MolecularIntegrals,
};
use mandacaru_quantum::{
    model::{Measurement, ProblemOptions},
    ModelProblem, QuantumProblem,
};
use nalgebra::DMatrix;

pub const SPIN_PAIR: [usize; 2] = [1, 1];

/// The multiplets and the irreps of the orbitals of `state` in the frame it holds.
pub fn irreps_of(base: &MolecularIntegrals, state: &MeanField) -> (OrbitalSymmetry, OrbitalIrreps) {
    let m = state.model_orbitals.ncols();
    let identity = DMatrix::<C64>::identity(m, m);
    let sym = orbitals(base, state, &identity).unwrap();
    let irreps = OrbitalIrreps::of_molecule(base, state, &identity, &sym)
        .unwrap()
        .expect("a molecule has irreps");
    (sym, irreps)
}

/// The sizes of the multiplets, ascending.
pub fn sizes(sym: &OrbitalSymmetry) -> Vec<usize> {
    let mut sizes: Vec<usize> = sym.sets.iter().map(Vec::len).collect();
    sizes.sort_unstable();
    sizes
}

pub fn hydrogens(points: &[[f64; 3]]) -> (Context, Vec<[f64; 3]>) {
    (Context::new(Some(2), 1 << 30).unwrap(), points.to_vec())
}

/// The options of an ADAPT problem in the particle-number sector, the fermionic pool, no taper.
pub fn adapt_options() -> ProblemOptions {
    ProblemOptions {
        mapping: "jordan_wigner".into(),
        sector: true,
        symmetry_sector: false,
        dense: false,
        include_singles: true,
        sparse: false,
        pool: "fermionic".into(),
        precision: Precision::Float64,
        taper: false,
        register_free: false,
        measurement: Measurement::Qwc,
        bloch_momentum: None,
        whole_pool: None,
    }
}

/// The bent H3 of the irreps test with symmetry on, and its three problems: the ground-state one
/// (pruned), the one of a method that keeps the whole pool for the reason `whole_pool` and the raw
/// whole one.
pub fn bent_h3_problems(
    ctx: &Context,
    points: &[[f64; 3]],
    whole_pool: &str,
) -> (QuantumProblem, QuantumProblem, QuantumProblem) {
    let base = integrals_with(ctx, points, "lda", 0, None);
    let state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
    let model = state
        .active_model(&base, r#"{"orbitals": 3, "symmetry": true}"#)
        .unwrap();
    let ground = model.problem_with(ctx, &adapt_options()).unwrap();
    let excited = model
        .problem_with(
            ctx,
            &ProblemOptions {
                whole_pool: Some(whole_pool.to_string()),
                ..adapt_options()
            },
        )
        .unwrap();
    let whole = model
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    (ground, excited, whole)
}

/// The aligned water of `quantum/tapering.rs`, in the xz plane with the twofold axis along z,
/// centered on a nonperiodic grid of an 8.4 Angstrom box.
pub const CENTER: f64 = 4.2;

/// The all-electron molecule of atoms `numbers` at `positions` (Angstrom) in the minimal Gaussian
/// basis, in the nonperiodic 8.4 Angstrom box of [`CENTER`], on a grid of `spacing_angstrom` (the
/// uniform grid whose index reversals realize the point group).
pub fn gto_molecule(
    ctx: &Context,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    spacing_angstrom: f64,
) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers,
        positions,
        [[8.4, 0., 0.], [0., 8.4, 0.], [0., 0., 8.4]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(
        &geometry,
        [spacing_angstrom / 0.529177210903; 3],
        false,
        false,
    )
    .unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        crate::basis_specs::GTO_MINIMAL,
        "spectral",
        None,
    )
    .unwrap()
}

/// The aligned water turned about the oxygen's z axis by `angle` radians: at zero its mirrors
/// follow the grid's axes, at any other angle they do not.
pub fn tilted_water(ctx: &Context, spacing_angstrom: f64, angle: f64) -> MolecularIntegrals {
    let (sin, cos) = angle.sin_cos();
    let turned = |dx: f64, dz: f64| [CENTER + dx * cos, CENTER + dx * sin, CENTER + dz];
    gto_molecule(
        ctx,
        vec![8, 1, 1],
        vec![
            [CENTER, CENTER, CENTER],
            turned(-0.7569, 0.5859),
            turned(0.7569, 0.5859),
        ],
        spacing_angstrom,
    )
}

pub fn aligned_water(ctx: &Context, spacing_angstrom: f64) -> MolecularIntegrals {
    tilted_water(ctx, spacing_angstrom, 0.)
}

/// The matrix of the grid operation that reverses the node index along the flagged axes, on the
/// orthonormal orbitals: `U[p][q] = dv sum_r chi_p(r) chi_q(sigma r)`. Unitary exactly when the
/// grid and the sampled orbitals close under the operation.
pub fn grid_operation(base: &MolecularIntegrals, flips: [bool; 3]) -> DMatrix<f64> {
    let [nx, ny, nz] = base.grid.index.shape();
    let g = nx * ny * nz;
    let m = base.m();
    let rows: Vec<Vec<f64>> = (0..m)
        .map(|p| {
            let mut row = vec![0.; g];
            base.orthonormal_samples
                .widen_range(p * g, &mut row)
                .unwrap();
            row
        })
        .collect();
    let image: Vec<usize> = (0..g)
        .map(|r| {
            let (i, j, k) = (r / (ny * nz), (r / nz) % ny, r % nz);
            let i = if flips[0] { nx - 1 - i } else { i };
            let j = if flips[1] { ny - 1 - j } else { j };
            let k = if flips[2] { nz - 1 - k } else { k };
            (i * ny + j) * nz + k
        })
        .collect();
    let dv = base.grid.index.dv();
    DMatrix::from_fn(m, m, |p, q| {
        dv * (0..g).map(|r| rows[p][r] * rows[q][image[r]]).sum::<f64>()
    })
}

pub fn real(matrix: &DMatrix<C64>) -> DMatrix<f64> {
    assert!(matrix.map(|c| c.im).amax() < 1e-12, "a real matrix");
    matrix.map(|c| c.re)
}

/// `max |U^T M U - M|` and `max |M|`.
pub fn defect(u: &DMatrix<f64>, matrix: &DMatrix<f64>) -> (f64, f64) {
    ((u.transpose() * matrix * u - matrix).amax(), matrix.amax())
}

/// The three nontrivial operations of the C2v of the aligned water, as the node-index reversals
/// that realize them on its grid (the molecule lies in the xz plane, the twofold axis is z).
pub const WATER_OPERATIONS: [(&str, [bool; 3]); 3] = [
    ("C2_z", [true, true, false]),
    ("sigma_yz (x to -x)", [true, false, false]),
    (
        "sigma_xz (y to -y, the molecular plane)",
        [false, true, false],
    ),
];
