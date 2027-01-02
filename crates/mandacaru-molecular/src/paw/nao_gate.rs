//! The `PAW-NAO` integration-level convergence gate (`G7-NAO`, PN-6.1): replaces uniform-grid
//! Fourier hardness and `grid_spacing` drift gates (`G7` / `G15`) with atom and dimer energy and
//! force convergence over atom-centered integration levels `0 -> 1 -> 2`, asserting both the
//! convergence rate and the level-2 precision and zero net force.
use crate::{paw::Setup, ScfOptions};
use mandacaru_math::{Context, Geometry, LengthUnit, Result, SpatialGrid};
use mandacaru_paw::{
    basis_recipe::Recipe,
    diagnose::quality::bonds,
    record::PawDataset,
    validate::report::{Row, Status},
};

/// Maximum tolerated level-1 to level-2 atom energy change (Hartree).
pub const ATOM_LEVEL_TOLERANCE_HA: f64 = 1e-4;
/// Maximum tolerated level-1 to level-2 dimer energy change per atom (Hartree/atom).
pub const DIMER_LEVEL_TOLERANCE_HA: f64 = 1e-4;
/// Maximum tolerated level-1 to level-2 dimer force change (Hartree/Bohr).
pub const DIMER_FORCE_LEVEL_TOLERANCE: f64 = 1e-4;
/// Maximum tolerated free-dimer net force magnitude at level 2 (Hartree/Bohr).
pub const DIMER_NET_FORCE_TOLERANCE: f64 = 1e-6;
/// Convergence-rate floor (Ha or Ha/Bohr): when `|L2 - L1|` is already below this noise floor,
/// the ratio `|L2 - L1| / |L1 - L0|` is not penalized.
pub const RATE_FLOOR: f64 = 1e-5;
/// Maximum ratio `|L2 - L1| / |L1 - L0|` above [`RATE_FLOOR`] confirming monotone convergence.
pub const MAX_CONVERGENCE_RATIO: f64 = 0.75;

/// Measured integration-level convergence of one `PawDataset` on the `PAW-NAO` engine.
#[derive(Debug, Clone)]
pub struct NaoConvergenceReport {
    pub symbol: String,
    pub functional: String,
    pub bond_bohr: f64,
    pub atom_energies: [f64; 3],
    pub dimer_energies: [f64; 3],
    pub dimer_force_z: [f64; 3],
    pub dimer_net_force_l2: f64,
    pub rows: Vec<Row>,
    pub passed: bool,
}

fn dummy_grid() -> SpatialGrid {
    SpatialGrid::new(
        [4, 4, 4],
        [0.0; 3],
        [5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
        false,
    )
    .expect("dummy grid")
}

/// Default dimer bond length (Bohr) for `G7-NAO`: the element's homonuclear bond from
/// [`mandacaru_paw::diagnose::quality::bonds`] stretched slightly (`1.08x`) so the force is
/// nonzero while keeping augmentation spheres strictly non-overlapping (`>= 2.05 * widest_rc`).
pub fn default_dimer_bond(dataset: &PawDataset) -> f64 {
    let widest = dataset
        .channels
        .values()
        .map(|c| c.r_cut)
        .fold(dataset.r_cut_local, f64::max);
    let homonuclear = bonds(dataset.atomic_number)
        .into_iter()
        .find(|(kind, _)| *kind == "homonuclear")
        .map(|(_, length)| length * 1.08)
        .unwrap_or(2.6 * widest);
    homonuclear.max(2.05 * widest)
}

/// Evaluate the `G7-NAO` integration-level convergence gate on `dataset` over levels `0 -> 1 -> 2`
/// (isolated atom energy + homonuclear dimer energy, restoring force, and net force).
pub fn nao_convergence_gate(
    ctx: &Context,
    dataset: &PawDataset,
    bond_bohr: Option<f64>,
) -> Result<NaoConvergenceReport> {
    let z = dataset.atomic_number as u8;
    let zv = dataset.valence_charge.round() as usize;
    let functional = dataset.xc.as_str();
    let bond = bond_bohr.unwrap_or_else(|| default_dimer_bond(dataset));
    let cell = [[24.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 24.0]];
    let recipe = Recipe::new(2, 1, None);
    let scf = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    // Atom spin occupation: spin-polarized for odd valence count (or ground-state triplet for C/O/Si/S).
    let atom_unrestricted = zv % 2 == 1 || matches!(z, 6 | 8 | 14 | 16);
    let atom_unpaired = if zv % 2 == 1 {
        1
    } else if matches!(z, 6 | 8 | 14 | 16) {
        2
    } else {
        0
    };
    let atom_particles = [(zv + atom_unpaired) / 2, (zv - atom_unpaired) / 2];

    // Homonuclear dimer (2 * zv electrons, always even): closed-shell (triplet for O2/S2).
    let dimer_unpaired = if matches!(z, 8 | 16) { 2 } else { 0 };
    let dimer_unrestricted = dimer_unpaired > 0;
    let dimer_particles = [zv + dimer_unpaired / 2, zv - dimer_unpaired / 2];

    let mut atom_energies = [0.0_f64; 3];
    let mut dimer_energies = [0.0_f64; 3];
    let mut dimer_force_z = [0.0_f64; 3];
    let mut dimer_net_force_l2 = 0.0_f64;

    for level in 0u8..3 {
        // 1. Isolated atom
        let g_atom = Geometry::new(
            vec![z],
            vec![[0.0, 0.0, 0.0]],
            cell,
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let setup_a = Setup::from_datasets(
            ctx,
            &g_atom,
            std::slice::from_ref(dataset),
            vec![0],
            std::slice::from_ref(&recipe),
            Some(functional),
            Some(level),
        )?;
        let ints_a =
            setup_a.at_geometry_atomic(ctx, g_atom, dummy_grid(), level, "spectral", 1e-9)?;
        let st_a = ints_a.kohn_sham(functional, atom_particles, atom_unrestricted, &scf)?;
        if !st_a.converged {
            return Err(crate::invalid(format!(
                "G7-NAO atom SCF did not converge for {} at level {level}",
                dataset.symbol
            )));
        }
        atom_energies[level as usize] = st_a.electronic_energy + ints_a.nuclear;

        // 2. Homonuclear dimer + analytic force
        let g_dimer = Geometry::new(
            vec![z, z],
            vec![[0.0, 0.0, -0.5 * bond], [0.0, 0.0, 0.5 * bond]],
            cell,
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let setup_d = Setup::from_datasets(
            ctx,
            &g_dimer,
            std::slice::from_ref(dataset),
            vec![0, 0],
            std::slice::from_ref(&recipe),
            Some(functional),
            Some(level),
        )?;
        let ints_d =
            setup_d.at_geometry_atomic(ctx, g_dimer, dummy_grid(), level, "spectral", 1e-9)?;
        let st_d = ints_d.kohn_sham(functional, dimer_particles, dimer_unrestricted, &scf)?;
        if !st_d.converged {
            return Err(crate::invalid(format!(
                "G7-NAO dimer SCF did not converge for {} at level {level}",
                dataset.symbol
            )));
        }
        dimer_energies[level as usize] = st_d.electronic_energy + ints_d.nuclear;
        let grad = ints_d.gradient(&st_d)?;
        let g = grad.total.as_slice();
        dimer_force_z[level as usize] = g[5];
        if level == 2 {
            dimer_net_force_l2 = (0..3)
                .map(|k| (g[k] + g[3 + k]).abs())
                .fold(0.0_f64, f64::max);
        }
    }

    let de_atom_01 = (atom_energies[1] - atom_energies[0]).abs();
    let de_atom_12 = (atom_energies[2] - atom_energies[1]).abs();
    let de_dimer_01 = (dimer_energies[1] - dimer_energies[0]).abs() * 0.5;
    let de_dimer_12 = (dimer_energies[2] - dimer_energies[1]).abs() * 0.5;
    let df_dimer_01 = (dimer_force_z[1] - dimer_force_z[0]).abs();
    let df_dimer_12 = (dimer_force_z[2] - dimer_force_z[1]).abs();

    let rate_row = |label: &str, d01: f64, d12: f64| -> Row {
        if d12 <= RATE_FLOOR {
            Row::at_most("G7", label, 0.0, MAX_CONVERGENCE_RATIO)
                .with_detail(format!("|L2-L1|={d12:.2e} <= floor {RATE_FLOOR:.0e}"))
        } else {
            let ratio = d12 / d01.max(1e-15);
            Row::at_most("G7", label, ratio, MAX_CONVERGENCE_RATIO)
                .with_detail(format!("|L1-L0|={d01:.2e}, |L2-L1|={d12:.2e}"))
        }
    };

    let rows = vec![
        Row::at_most(
            "G7",
            "G7-NAO atom energy convergence |L2 - L1| (Ha)",
            de_atom_12,
            ATOM_LEVEL_TOLERANCE_HA,
        )
        .with_detail(format!("|L1-L0|={de_atom_01:.2e}, |L2-L1|={de_atom_12:.2e}")),
        rate_row(
            "G7-NAO atom energy convergence rate |L2-L1|/|L1-L0|",
            de_atom_01,
            de_atom_12,
        ),
        Row::at_most(
            "G7",
            "G7-NAO dimer energy convergence |L2 - L1| (Ha/atom)",
            de_dimer_12,
            DIMER_LEVEL_TOLERANCE_HA,
        )
        .with_detail(format!(
            "bond={bond:.3} Bohr, |L1-L0|={de_dimer_01:.2e}, |L2-L1|={de_dimer_12:.2e}"
        )),
        rate_row(
            "G7-NAO dimer energy convergence rate |L2-L1|/|L1-L0|",
            de_dimer_01,
            de_dimer_12,
        ),
        Row::at_most(
            "G7",
            "G7-NAO dimer force convergence |L2 - L1| (Ha/Bohr)",
            df_dimer_12,
            DIMER_FORCE_LEVEL_TOLERANCE,
        )
        .with_detail(format!("|L1-L0|={df_dimer_01:.2e}, |L2-L1|={df_dimer_12:.2e}")),
        rate_row(
            "G7-NAO dimer force convergence rate |L2-L1|/|L1-L0|",
            df_dimer_01,
            df_dimer_12,
        ),
        Row::at_most(
            "G7",
            "G7-NAO free dimer net force at level 2 (Ha/Bohr)",
            dimer_net_force_l2,
            DIMER_NET_FORCE_TOLERANCE,
        ),
    ];

    let passed = rows
        .iter()
        .all(|r| !matches!(r.status, Status::Fail | Status::Unevaluated));
    Ok(NaoConvergenceReport {
        symbol: dataset.symbol.clone(),
        functional: dataset.xc.clone(),
        bond_bohr: bond,
        atom_energies,
        dimer_energies,
        dimer_force_z,
        dimer_net_force_l2,
        rows,
        passed,
    })
}
