//! Shared by `wannier_downfold`, `wannier_screening` and `wannier_screening_stars`: an H2 molecule
//! in a chain cell (and an HCl molecule in a cubic one), localized on a full mesh by the production
//! path; [`chain_with_degenerate_environment`] keeps the bonding function of the chain on the `DZP`
//! basis with every other band as its environment. Needs `MANDACARU_PAW_PATH`.
#![allow(dead_code)]
use crate::setup_shells_support::dataset;
use mandacaru_math::{Context, C64};
use mandacaru_periodic::{
    setup::parse::create_setup, setup::parse::AtomSpec, setup::parse::SetupInput,
    solver::Options as Scf, wannier::downfold::CoulombBox, wannier::downfold::Downfolded,
    wannier::downfold::Request, wannier::model, wannier::setup::Wannier, wannier::Options,
};
use nalgebra::{DMatrix, Matrix3};
use serde_json::json;
use std::sync::Arc;

/// H2 (1.4 Bohr bond along x) in a 6 x 8 x 8 Bohr cell, a mesh of `size` cells along x.
pub fn chain(size: [usize; 3]) -> (Context, Wannier) {
    chain_with(size, None)
}

/// [`chain`], two spin channels when `moments` (the starting moments of the two atoms) is given.
pub fn chain_with(size: [usize; 3], moments: Option<[f64; 2]>) -> (Context, Wannier) {
    chain_on(size, moments, 2)
}

/// [`chain_with`] on a context of `threads` workers.
pub fn chain_on(size: [usize; 3], moments: Option<[f64; 2]>, threads: usize) -> (Context, Wannier) {
    chain_build(
        size, moments, threads, "lda-sr", false, false, [0.; 2], None,
    )
}

/// The non-magnetic spinor chain on `lda-fr` (`SZ`), its second atom moved `skew` Bohr along y and
/// z (unequally), on a context of `threads` workers. The crystal keeps no space group and time
/// reversal alone relates its mesh vectors: the pairing of `q` with `-q` is the only reduction
/// the screening can take, and it needs a mesh axis of at least three.
pub fn chain_spinor_skewed(size: [usize; 3], skew: [f64; 2], threads: usize) -> (Context, Wannier) {
    chain_build(size, None, threads, "lda-fr", true, false, skew, None)
}

/// Every number of a downfolded problem (the two-body and one-body blocks and the head) as its
/// bit pattern, to compare two runs for identity.
pub fn bits(folded: &Downfolded) -> Vec<u64> {
    let problem = &folded.problem;
    let mut out: Vec<u64> = vec![];
    let mut push = |z: &C64| out.extend([z.re.to_bits(), z.im.to_bits()]);
    for matrix in &problem.wannier.two_body {
        matrix.iter().for_each(&mut push);
    }
    for matrix in &problem.wannier.one_body {
        matrix.iter().for_each(&mut push);
    }
    out.push(problem.dielectric_head.unwrap().to_bits());
    out
}

/// [`chain`] on a crystal that keeps its space group (the 16 operations of the chain's `D4h` that
/// carry the grid), so a Wannier mesh can be reduced by it.
pub fn chain_symmetric(size: [usize; 3]) -> (Context, Wannier) {
    chain_build(size, None, 2, "lda-sr", false, true, [0.; 2], None)
}

/// [`chain_symmetric`] with the second atom moved `skew` Bohr along y and z (unequally): the group
/// left is the identity (the symmetry is on, so the crystal stores its operations, and there is
/// only one).
pub fn chain_skewed(size: [usize; 3], skew: [f64; 2]) -> (Context, Wannier) {
    chain_build(size, None, 2, "lda-sr", false, true, skew, None)
}

/// Noncollinear/spinor chain (`spinor = true`) or restricted chain (`spinor = false`) on `dataset_set`.
pub fn chain_set(size: [usize; 3], dataset_set: &str, spinor: bool) -> (Context, Wannier) {
    chain_build(size, None, 2, dataset_set, spinor, false, [0.; 2], None)
}

/// [`chain_symmetric`] on the `DZP` basis (ten bands, the `p` functions of each atom among them),
/// localized onto the one bonding function of the H2 molecule at the middle of the cell. The
/// Wannier calculation keeps every band, and a frozen window around the lowest band (the bonding
/// level, separated from the others at every mesh point) fixes the subspace: the fragment is that
/// band, the other nine are the environment that screens it, and the `p` pairs perpendicular to
/// the chain are degenerate at Gamma.
pub fn chain_with_degenerate_environment(size: [usize; 3]) -> (Context, Wannier) {
    chain_build(size, None, 2, "lda-sr", false, true, [0.; 2], Some("DZP"))
}

/// Spin-orbit-coupled HCl dimer in an 8x8x8 Bohr cell on `"lda-fr"` (`DZ` basis), localized
/// onto the eight `H 1s + Cl 3p` spinor orbitals. The Wannier calculation keeps exactly those
/// eight Kohn-Sham states (`bands` 2 to 9), so a fragment of every function has nothing outside
/// it to screen: the bare downfold and the constrained one are the same by construction. A test of
/// screening takes [`hcl_spinor_with_environment`].
pub fn hcl_spinor(size: [usize; 3]) -> (Context, Wannier) {
    hcl_build(size, 0)
}

/// [`hcl_spinor`] with the states that screen kept as well: the Wannier calculation keeps the
/// two `Cl 3s` spinors below the eight target states and `above` `DZ` virtual states over them.
///
/// The subspace is the same eight-dimensional one, so the fragment's functions and every number
/// of its bare problem are those of [`hcl_spinor`]; the extra states only enter as the
/// transitions into and out of the fragment that the constrained RPA keeps. A frozen window that
/// brackets the target states at every mesh point (the mid-gap of the levels of every mesh point,
/// which must be separated there) fixes the subspace, and the gauge of the Wannier functions
/// carries weight on the eight frozen states alone.
pub fn hcl_spinor_with_environment(size: [usize; 3], above: usize) -> (Context, Wannier) {
    assert!(above > 0, "an environment keeps at least one virtual state");
    hcl_build(size, above)
}

/// The first target band and the number of target bands of the HCl fragment (`H 1s + Cl 3p`).
const HCL_TARGET: std::ops::Range<usize> = 2..10;

/// The mid-gap windows `[low, high]` that bracket `target` among the Kohn-Sham levels at every
/// mesh point of `size` (Hartree, the scale the Wannier windows take), asserting that every point
/// separates the target from the level below and above it.
fn target_window(
    crystal: &mandacaru_periodic::Crystal,
    setup: &mandacaru_periodic::setup::PeriodicSetup,
    state: &mandacaru_periodic::PeriodicResult,
    size: [usize; 3],
    target: std::ops::Range<usize>,
) -> [f64; 2] {
    let mut points = Vec::new();
    for i in 0..size[0] {
        for j in 0..size[1] {
            for l in 0..size[2] {
                points.push([
                    i as f64 / size[0] as f64,
                    j as f64 / size[1] as f64,
                    l as f64 / size[2] as f64,
                ]);
            }
        }
    }
    let levels = mandacaru_periodic::analysis::bands_at(crystal, setup, state, &points)
        .unwrap()
        .eigenvalues;
    let bands = crystal.bands();
    assert_eq!(crystal.spins, 1);
    assert_eq!(levels.len(), points.len() * bands);
    let level = |k: usize, b: usize| levels[k * bands + b];
    let over = |b: usize, pick: fn(f64, f64) -> f64, start: f64| {
        (0..points.len()).fold(start, |acc, k| pick(acc, level(k, b)))
    };
    // Without a level below the target (it starts at the lowest band) the window opens one
    // Hartree under it.
    let (below, lowest) = (
        match target.start {
            0 => f64::MIN,
            first => over(first - 1, f64::max, f64::MIN),
        },
        over(target.start, f64::min, f64::MAX),
    );
    let (highest, above) = (
        over(target.end - 1, f64::max, f64::MIN),
        over(target.end, f64::min, f64::MAX),
    );
    assert!(
        below < lowest && highest < above,
        "the target levels touch their neighbors on the mesh: below {below}, target {lowest} to \
         {highest}, above {above}"
    );
    let low = if target.start == 0 {
        lowest - 1.
    } else {
        0.5 * (below + lowest)
    };
    [low, 0.5 * (highest + above)]
}

fn hcl_build(size: [usize; 3], above: usize) -> (Context, Wannier) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join("lda-fr");
    let sha_ctx = mandacaru_math::Context::new(Some(1), 1 << 30).unwrap();
    let files: Vec<(String, String)> = ["H", "Cl"]
        .into_iter()
        .map(|sym| {
            let path = root.join(format!("{sym}.parquet"));
            let digest = mandacaru_paw::digest::dataset_content_sha256(&sha_ctx, &path).unwrap();
            (path.to_string_lossy().into_owned(), digest)
        })
        .collect();
    let cell = [8., 8., 8.];
    let cl_x = 3.5;
    let h_x = cl_x + 2.41;
    let input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::from(cell)),
        grid_shape: [16, 16, 16],
        atoms: vec![
            AtomSpec {
                species: 0,
                symbol: "H".into(),
                fractional: [h_x / cell[0], 0.5, 0.5],
                moment: 0.,
            },
            AtomSpec {
                species: 1,
                symbol: "Cl".into(),
                fractional: [cl_x / cell[0], 0.5, 0.5],
                moment: 0.,
            },
        ],
        kpoints_frac: vec![[0., 0., 0.]],
        weights: vec![1.],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "DZ".into(),
        spinor: true,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(files),
        hubbard_u: None,
        charge: None,
    };
    let datasets = vec![
        Arc::new(dataset(&ctx, "lda-fr", "H")),
        Arc::new(dataset(&ctx, "lda-fr", "Cl")),
    ];
    let setup = Arc::new(create_setup(&ctx, input, datasets).unwrap());
    let crystal = Arc::new(setup.build(&ctx).unwrap());
    let state = Arc::new(
        crystal
            .solve(&Scf {
                tolerance: 1e-8,
                density_tolerance: 1e-6,
                ..Scf::default()
            })
            .unwrap(),
    );
    assert!(state.converged);
    let mut request = json!({
        "size": size,
        "bands": HCL_TARGET.collect::<Vec<_>>(),
        "trials": [
            {"center": [h_x, 4., 4.], "orbital": "s", "label": "H_s"},
            {"center": [cl_x, 4., 4.], "orbital": "px", "label": "Cl_px"},
            {"center": [cl_x, 4., 4.], "orbital": "py", "label": "Cl_py"},
            {"center": [cl_x, 4., 4.], "orbital": "pz", "label": "Cl_pz"},
        ],
    });
    if above > 0 {
        // The two Cl 3s spinors, the eight target states and `above` virtuals, with a frozen window
        // that is exactly the target: the disentanglement has nothing to choose and keeps them.
        let kept = HCL_TARGET.end + above;
        assert!(
            kept <= crystal.bands(),
            "the cell has {} bands, {kept} asked",
            crystal.bands()
        );
        let window = target_window(&crystal, &setup, &state, size, HCL_TARGET);
        request["bands"] = json!((0..kept).collect::<Vec<_>>());
        request["windows"] = json!({"outer": window, "frozen": window});
    }
    let wannier = Wannier::build(
        crystal,
        state,
        setup,
        &request.to_string(),
        &Options::default(),
    )
    .unwrap();
    assert!(wannier.channels[0].localized.converged);
    (ctx, wannier)
}

/// `environment` names a larger basis and asks for the bonding function with every band kept
/// ([`chain_with_degenerate_environment`]); `None` is the `SZ` chain of two `s` functions.
#[allow(clippy::too_many_arguments)]
fn chain_build(
    size: [usize; 3],
    moments: Option<[f64; 2]>,
    threads: usize,
    dataset_set: &str,
    spinor: bool,
    symmetry: bool,
    skew: [f64; 2],
    environment: Option<&str>,
) -> (Context, Wannier) {
    let ctx = Context::new(Some(threads), 2 << 30).unwrap();
    chain_on_context(
        ctx,
        size,
        moments,
        dataset_set,
        spinor,
        symmetry,
        skew,
        environment,
        "float64",
        None,
    )
    .into_wide()
}

/// [`chain`] (or [`chain_symmetric`], which keeps its space group) on the context `ctx`, whatever
/// its threads, layout and memory limit.
pub fn chain_in(ctx: Context, size: [usize; 3], symmetry: bool) -> (Context, Wannier) {
    chain_on_context(
        ctx, size, None, "lda-sr", false, symmetry, [0.; 2], None, "float64", None,
    )
    .into_wide()
}

/// What the chain's builder localized: the float64 calculation, or the float32 one (a float32
/// crystal and its result are narrowed once and localized, screened and downfolded as
/// `Wannier<f32>`).
pub enum Chain {
    Wide(Context, Wannier),
    Narrow(Context, Wannier<f32>),
}

impl Chain {
    fn into_wide(self) -> (Context, Wannier) {
        match self {
            Chain::Wide(ctx, wannier) => (ctx, wannier),
            Chain::Narrow(..) => panic!("a float32 chain is not a float64 one"),
        }
    }
}

/// The chain solved and localized in float64, on the restricted chain (`moments`: two spin
/// channels), or with `spinor` the noncollinear one on the `lda-fr` set; `hubbard` is a DFT+U
/// request (JSON) on the atoms.
pub fn chain_wide(
    size: [usize; 3],
    spinor: bool,
    moments: Option<[f64; 2]>,
    hubbard: Option<&str>,
) -> (Context, Wannier) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let set = if spinor { "lda-fr" } else { "lda-sr" };
    chain_on_context(
        ctx, size, moments, set, spinor, false, [0.; 2], None, "float64", hubbard,
    )
    .into_wide()
}

/// [`chain_wide`] in float32: the crystal is solved in float32 and the localization, the
/// screening and the downfolding run on the `Wannier<f32>` it returns.
pub fn chain_narrow(
    size: [usize; 3],
    spinor: bool,
    moments: Option<[f64; 2]>,
    hubbard: Option<&str>,
) -> (Context, Wannier<f32>) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let set = if spinor { "lda-fr" } else { "lda-sr" };
    match chain_on_context(
        ctx, size, moments, set, spinor, false, [0.; 2], None, "float32", hubbard,
    ) {
        Chain::Narrow(ctx, wannier) => (ctx, wannier),
        Chain::Wide(..) => panic!("a float32 chain is localized in float32"),
    }
}

#[allow(clippy::too_many_arguments)]
fn chain_on_context(
    ctx: Context,
    size: [usize; 3],
    moments: Option<[f64; 2]>,
    dataset_set: &str,
    spinor: bool,
    symmetry: bool,
    skew: [f64; 2],
    environment: Option<&str>,
    precision: &str,
    hubbard: Option<&str>,
) -> Chain {
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join(dataset_set);
    let path = root.join("H.parquet");
    let files = vec![(
        path.to_string_lossy().into_owned(),
        mandacaru_paw::digest::dataset_content_sha256(
            &mandacaru_math::Context::new(Some(1), 1 << 30).unwrap(),
            &path,
        )
        .unwrap(),
    )];
    let cell = [6., 8., 8.];
    let input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::from(cell)),
        grid_shape: [15, 20, 20],
        atoms: [-0.7, 0.7]
            .iter()
            .enumerate()
            .map(|(i, dx)| AtomSpec {
                species: 0,
                symbol: "H".into(),
                fractional: [
                    0.5 + dx / cell[0],
                    0.5 + if *dx > 0. { skew[0] / cell[1] } else { 0. },
                    0.5 + if *dx > 0. { skew[1] / cell[2] } else { 0. },
                ],
                moment: moments.map_or(0., |m| m[i]),
            })
            .collect(),
        kpoints_frac: vec![[0., 0., 0.]],
        weights: vec![1.],
        functional: "lda".into(),
        precision: precision.into(),
        basis_size: environment.unwrap_or("SZ").into(),
        spinor,
        spin: moments.is_some(),
        symmetry,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(files),
        hubbard_u: hubbard
            .map(|spec| mandacaru_models::hubbard_request::Request::parse(spec).unwrap()),
        charge: None,
    };
    let datasets = vec![Arc::new(dataset(&ctx, dataset_set, "H"))];
    let setup = Arc::new(create_setup(&ctx, input, datasets).unwrap());
    let scf = Scf {
        tolerance: 1e-9,
        density_tolerance: 1e-7,
        ..Scf::default()
    };
    if precision == "float32" {
        // The crystal is solved and localized as `Crystal<f32>`.
        assert!(
            environment.is_none(),
            "the float32 chain has no environment"
        );
        let crystal = Arc::new(setup.build_in::<f32>(&ctx).unwrap());
        let state = Arc::new(crystal.solve(&scf).unwrap());
        assert!(state.converged);
        let request = json!({
            "size": size,
            "trials": [
                {"center": [2.3, 4., 4.], "orbital": "s", "label": "H0"},
                {"center": [3.7, 4. + skew[0], 4. + skew[1]], "orbital": "s", "label": "H1"},
            ],
        });
        let wannier = Wannier::build(
            crystal,
            state,
            setup,
            &request.to_string(),
            &Options::default(),
        )
        .unwrap();
        assert!(wannier.channels[0].localized.converged);
        return Chain::Narrow(ctx, wannier);
    }
    let crystal = Arc::new(setup.build(&ctx).unwrap());
    let state = Arc::new(crystal.solve(&scf).unwrap());
    assert!(state.converged);
    let request = if environment.is_some() {
        // Every band kept, the lowest one frozen: the subspace of the one function.
        let window = target_window(&crystal, &setup, &state, size, 0..1);
        json!({
            "size": size,
            "bands": (0..crystal.bands()).collect::<Vec<_>>(),
            "windows": {"outer": window, "frozen": window},
            "trials": [{"center": [3., 4., 4.], "orbital": "s", "label": "bond"}],
        })
    } else {
        json!({
            "size": size,
            "trials": [
                {"center": [2.3, 4., 4.], "orbital": "s", "label": "H0"},
                {"center": [3.7, 4. + skew[0], 4. + skew[1]], "orbital": "s", "label": "H1"},
            ],
        })
    };
    let wannier = Wannier::build(
        crystal,
        state,
        setup,
        &request.to_string(),
        &Options::default(),
    )
    .unwrap();
    assert!(wannier.channels[0].localized.converged);
    Chain::Wide(ctx, wannier)
}

pub fn request(functions: Option<Vec<(usize, [i64; 3])>>) -> Request {
    Request {
        functions,
        num_particles: None,
        screening: None,
        cutoff: None,
        bands: None,
        coulomb: CoulombBox::Supercell,
        workers: None,
        reduce: true,
    }
}

/// The same functions with a phase `exp(i theta_n)` on each: a different gauge of one model, in
/// which the Hamiltonian and density blocks are complex.
pub fn rephase(wannier: &mut Wannier, theta: [f64; 2]) {
    let ctx = wannier.crystal.context.clone();
    let size = wannier.size;
    let count = size.iter().product::<usize>();
    let (smearing, fermi, width) = (
        wannier.state.options.smearing,
        wannier.state.fermi,
        wannier.state.options.width,
    );
    for channel in &mut wannier.channels {
        let mut hk = vec![C64::default(); count * 4];
        let mut rho = vec![C64::default(); count * 4];
        for (k, gauge) in channel.localized.gauge.iter_mut().enumerate() {
            for n in 0..2 {
                let phase = C64::from_polar(1., theta[n]);
                for m in 0..gauge.nrows() {
                    gauge[(m, n)] *= phase;
                }
            }
            let energies = channel.frames[k].energies.as_slice();
            let h = gauge.adjoint()
                * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    energies.len(),
                    energies.iter().map(|e| C64::new(*e, 0.)),
                ))
                * &*gauge;
            let d = gauge.adjoint()
                * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    energies.len(),
                    energies
                        .iter()
                        .map(|e| C64::new(2. * smearing.occupation((e - fermi) / width), 0.)),
                ))
                * &*gauge;
            for i in 0..2 {
                for j in 0..2 {
                    hk[(k * 2 + i) * 2 + j] = h[(i, j)];
                    rho[(k * 2 + i) * 2 + j] = d[(i, j)];
                }
            }
        }
        channel.hamiltonian_bvk = model::fourier_blocks(&ctx, size, 2, &hk).unwrap();
        channel.density_bvk = model::fourier_blocks(&ctx, size, 2, &rho).unwrap();
    }
}

/// The chain's Born-von Karman supercell (`size` cells along the chain) as a Gamma-point crystal
/// with the PRIMITIVE cell's Kohn-Sham potential tiled onto its grid: the same Hamiltonian as the
/// mesh of `wannier` (a non-self-consistent state), so its Gamma states are the mesh's states.
pub fn supercell(
    wannier: &Wannier,
    size: usize,
) -> (
    mandacaru_periodic::Crystal,
    mandacaru_periodic::PeriodicResult,
) {
    let ctx = wannier.crystal.context.clone();
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join("lda-sr");
    let path = root.join("H.parquet");
    let files = vec![(
        path.to_string_lossy().into_owned(),
        mandacaru_paw::digest::dataset_content_sha256(
            &mandacaru_math::Context::new(Some(1), 1 << 30).unwrap(),
            &path,
        )
        .unwrap(),
    )];
    let cell = [6. * size as f64, 8., 8.];
    let mut atoms = vec![];
    for j in 0..size {
        for dx in [-0.7, 0.7] {
            atoms.push(AtomSpec {
                species: 0,
                symbol: "H".into(),
                fractional: [(3. + dx + 6. * j as f64) / cell[0], 0.5, 0.5],
                moment: 0.,
            });
        }
    }
    let input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::from(cell)),
        grid_shape: [15 * size, 20, 20],
        atoms,
        kpoints_frac: vec![[0., 0., 0.]],
        weights: vec![1.],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(files),
        hubbard_u: None,
        charge: None,
    };
    let datasets = vec![Arc::new(dataset(&ctx, "lda-sr", "H"))];
    let crystal = create_setup(&ctx, input, datasets)
        .unwrap()
        .build(&ctx)
        .unwrap();
    let mut state = crystal
        .solve(&Scf {
            tolerance: 1e-9,
            density_tolerance: 1e-7,
            ..Scf::default()
        })
        .unwrap();
    // the primitive potential, tiled: V_s(x, y, z) = V_p(x mod 15, y, z)
    let (p, q) = (
        wannier.crystal.grid.index.points(),
        crystal.grid.index.points(),
    );
    let primitive = &wannier.state.potential.as_slice()[..p];
    let shape = crystal.grid.index.shape();
    let tiled = state.potential.as_mut_slice();
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            for z in 0..shape[2] {
                tiled[(x * shape[1] + y) * shape[2] + z] = primitive[((x % 15) * 20 + y) * 20 + z];
            }
        }
    }
    assert_eq!(tiled.len(), q);
    // ... and what else of the Hamiltonian the density sets: the potential on each atom's
    // compensation charges and the operator of the PAW spheres, one copy of the primitive cell's
    // per cell (atoms are listed cell by cell).
    let primitive_moments = wannier.state.moment_potential.as_slice();
    for (i, to) in state.moment_potential.as_mut_slice().iter_mut().enumerate() {
        *to = primitive_moments[i % primitive_moments.len()];
    }
    let tile = |op: &nalgebra::DMatrix<C64>| {
        let p = op.nrows();
        nalgebra::DMatrix::from_fn(size * p, size * p, |i, j| {
            if i / p == j / p {
                op[(i % p, j % p)]
            } else {
                C64::new(0., 0.)
            }
        })
    };
    if let (Some(sphere), Some(primitive)) = (state.sphere.as_mut(), wannier.state.sphere.as_ref())
    {
        sphere.operators = primitive.operators.iter().map(tile).collect();
    }
    (crystal, state)
}
