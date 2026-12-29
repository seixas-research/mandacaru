//! The finite-size correction of one many-body state of a periodic supercell, in its own
//! precision, on the two integral routes: the atom-centered grid of a NAO-AE crystal and the
//! uniform grid of a real-space supercell.
//!
//! The state is its spin-summed density matrices `D` (`m^2`) and `Gamma` (`m^4`,
//! `Gamma_pqrs = <a+_p a+_q a_s a_r>`) in the orbitals of the integrals.
use mandacaru_math::{storage::Sample, Context, Error, Result};
use mandacaru_molecular::{
    atom_centered::periodic::FiniteSizeData, real::MolecularReal, MolecularIntegrals,
};
use mandacaru_periodic::finite_size::geometry::{Lattice, Rows};
use mandacaru_periodic::finite_size::{
    branch_densities, ccmh_extrapolate, ccmh_images, connected_structure_factor, dipole_images,
    grid_transforms, kzk_flexible, kzk_weighted, lit, mpc, mpc_from_hole_energies, reciprocal,
    reciprocal_shells, structure_factor, two_body, wave_magnitudes, Ccmh, FiniteReal, Kzk,
    LowDimensional, Mpc, DEFAULT_SHELLS, DENSITY_FLOOR, LOW_DIMENSIONAL_MULTIPLES,
};
use num_complex::Complex;

/// Lattice translations searched each way for the minimum image of MPC.
pub const MINIMUM_IMAGE_SHELLS: usize = 2;
/// The reciprocal box of the CCMH structure factor (`|i|,|j|,|k| <= 2`).
const STRUCTURE_LIMIT: i64 = 2;
/// The wave-vector cut-off of the MPC kernel difference on an atom-centered grid, Bohr^-1.
const MPC_CUTOFF: f64 = 10.;
/// The most Fourier waves per lattice vector the sampled kernel resolves.
const MPC_REACH: f64 = 45.;

/// The finite-size scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Mpc,
    Ccmh,
    Kzk,
}

impl Scheme {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "mpc" => Ok(Self::Mpc),
            "ccmh" => Ok(Self::Ccmh),
            "kzk" => Ok(Self::Kzk),
            other => Err(Error::Invalid(format!(
                "the finite-size scheme is \"mpc\", \"ccmh\" or \"kzk\", not {other:?}"
            ))),
        }
    }
}

/// The spin-summed density matrices of the state.
pub struct Rdms<R> {
    pub one: Vec<R>,
    pub two: Vec<R>,
}

/// What a scheme returns, per supercell.
pub enum Report<R> {
    Mpc(Mpc<R>),
    Ccmh(Ccmh<R>),
    Kzk(Kzk<R>),
}

fn trace<R: FiniteReal>(d: &[R], m: usize) -> R {
    (0..m).map(|p| d[p * m + p]).fold(R::ZERO, |a, b| a + b)
}

fn checked<R: FiniteReal>(rdms: &Rdms<R>, m: usize) -> Result<()> {
    if rdms.one.len() != m * m || rdms.two.len() != m * m * m * m {
        return Err(Error::Invalid(format!(
            "the finite-size corrections need the density matrices over the {m} orbitals of the integrals"
        )));
    }
    Ok(())
}

/// Rounding leaves a density of a positive one-body matrix within a few ulp of zero.
fn clamp_rounding<R: FiniteReal>(density: &mut [R]) {
    let slack: R = lit(-1e-10);
    for value in density {
        if *value < R::ZERO && *value > slack {
            *value = R::ZERO;
        }
    }
}

/// The wave-vector cut-off of the kernel difference of MPC on the cell `a`.
fn mpc_cutoff<R: FiniteReal>(a: &Rows<R>) -> R {
    let longest = a
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).root())
        .fold(R::ZERO, |m, x| if x > m { x } else { m });
    let resolved = lit::<R>(2. * std::f64::consts::PI * MPC_REACH) / longest;
    if resolved < lit(MPC_CUTOFF) {
        resolved
    } else {
        lit(MPC_CUTOFF)
    }
}

/// The correction of a state of the quantum model of a NAO-AE crystal. `shells` is the number of
/// minimum-image translations (MPC) or of reciprocal shells (CCMH).
pub fn atom_centered<R: MolecularReal + FiniteReal>(
    ctx: &Context,
    data: &FiniteSizeData<R>,
    rdms: &Rdms<R>,
    scheme: Scheme,
    n_cells: usize,
    shells: Option<usize>,
) -> Result<Report<R>> {
    let m = data.m;
    checked(rdms, m)?;
    let quad = reciprocal::Quadrature {
        points: data.points.as_slice(),
        weights: data.weights.as_slice(),
        orbitals: data.orbitals.as_slice(),
        m,
    };
    let (given, volume) = (data.cell.given.a, data.cell.given.volume);
    match scheme {
        Scheme::Mpc => {
            let (a, b) = (data.cell.lattice.a, data.cell.lattice.b);
            let indices = reciprocal::half_sphere(&a, &b, mpc_cutoff(&a));
            let zero_wave = reciprocal::pair_transforms(ctx, &quad, &b, &[[0; 3]])?;
            let rho = reciprocal::pair_transforms(ctx, &quad, &b, &indices)?;
            let (zero, values) = reciprocal::kernel_difference::<R>(
                ctx,
                (&a, &b),
                &indices,
                shells.unwrap_or(MINIMUM_IMAGE_SHELLS),
                &|g| data.periodic_kernel(g),
            )?;
            let difference =
                reciprocal::difference_tensor(ctx, (&zero_wave, zero), (&rho, &values), m)?;
            let two = data.two.as_slice();
            let model: Vec<R> = two.iter().zip(&difference).map(|(p, d)| *p + *d).collect();
            let (periodic, truncated, electrons) =
                mpc::hole_energies(two, &model, &rdms.one, &rdms.two, m)?;
            Ok(Report::Mpc(mpc_from_hole_energies(
                truncated,
                periodic,
                data.madelung,
                electrons,
                n_cells,
                volume,
            )?))
        }
        Scheme::Ccmh => {
            let periodic: Vec<[R; 3]> = (0..3)
                .filter(|&i| data.cell.is_periodic_axis(i))
                .map(|i| given[i])
                .collect();
            if periodic.len() < 3 {
                let shells = shells.unwrap_or(LOW_DIMENSIONAL_MULTIPLES);
                return low_dimensional(ctx, &quad, rdms, &periodic, (volume, n_cells), shells);
            }
            let flat: [R; 9] = std::array::from_fn(|k| given[k / 3][k % 3]);
            let (triples, waves) =
                mandacaru_periodic::finite_size::ccmh::reciprocal_triples(&flat, STRUCTURE_LIMIT)?;
            let indices: Vec<[i32; 3]> = triples
                .chunks(3)
                .map(|t| [t[0] as i32, t[1] as i32, t[2] as i32])
                .collect();
            let rho = reciprocal::pair_transforms(ctx, &quad, &data.cell.given.b, &indices)?;
            let (values, electrons) =
                connected_structure_factor(ctx, &rho, m, &rdms.one, &rdms.two)?;
            let magnitudes = wave_magnitudes(&waves);
            let shells = reciprocal_shells(&magnitudes, &values, shells.unwrap_or(DEFAULT_SHELLS));
            Ok(Report::Ccmh(ccmh_extrapolate(
                &shells, volume, n_cells, electrons,
            )?))
        }
        Scheme::Kzk => {
            // The functional jumps at `r_s(N = 2)`: the quadrature is cut at that density.
            let (mut density, weights) =
                data.density
                    .split(ctx, &rdms.one, &branch_densities(volume))?;
            clamp_rounding(&mut density);
            Ok(Report::Kzk(kzk_weighted(
                &density,
                &weights,
                &given,
                n_cells,
                lit(DENSITY_FLOOR),
            )?))
        }
    }
}

/// CCMH of a chain or a layer (`lattice`: one or two periodic vectors): the `k = 0` term the
/// truncated kernel drops is the interaction of the cell's fluctuating dipoles with their images,
/// with `S(k) / k^2` read along the periodic directions at the supercell's reciprocal vectors and
/// across them at the same wave number, each extrapolated from `count` multiples.
fn low_dimensional<R: MolecularReal + FiniteReal>(
    ctx: &Context,
    quad: &reciprocal::Quadrature<'_, R>,
    rdms: &Rdms<R>,
    lattice: &[[R; 3]],
    (volume, n_cells): (R, usize),
    count: usize,
) -> Result<Report<R>> {
    let sampling = LowDimensional::new(lattice)?;
    let count = count.clamp(1, 8);
    let indices: Vec<[i32; 3]> = (1..=count as i32).map(|n| [n, 0, 0]).collect();
    let (mut limits, mut spread, mut electrons) = (vec![], R::ZERO, R::ZERO);
    for &wave in &sampling.waves {
        let table = [wave, [R::ZERO; 3], [R::ZERO; 3]];
        let rho = reciprocal::pair_transforms(ctx, quad, &table, &indices)?;
        let (values, n_electrons) =
            connected_structure_factor(ctx, &rho, quad.m, &rdms.one, &rdms.two)?;
        let multiples: Vec<R> = indices
            .iter()
            .flat_map(|n| wave.map(|k| lit::<R>(n[0] as f64) * k))
            .collect();
        let shells = reciprocal_shells(&wave_magnitudes(&multiples), &values, count);
        let fit = ccmh_extrapolate(&shells, volume, n_cells, n_electrons)?;
        limits.push(fit.limit);
        if fit.quadratic_spread > spread {
            spread = fit.quadratic_spread;
        }
        electrons = n_electrons;
    }
    let tensor = sampling.tensor(&limits)?;
    let per_electron = dipole_images(&tensor, &sampling.lattice)?;
    let mean = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / lit(3.);
    Ok(Report::Ccmh(ccmh_images(
        per_electron,
        (mean, spread),
        volume,
        n_cells,
        electrons,
    )?))
}

/// The correction of a state on the integrals of a real-space supercell: `orbitals` the real
/// molecular-orbital coefficients (row-major `(m, m)`) of the density matrices, or `None` when
/// they are in the Loewdin basis already (a spin-orbit state).
pub fn supercell<R: MolecularReal + FiniteReal>(
    integrals: &MolecularIntegrals<R>,
    orbitals: Option<&[R]>,
    rdms: &Rdms<R>,
    scheme: Scheme,
    n_cells: usize,
    shells: Option<usize>,
) -> Result<Report<R>> {
    let ctx = &integrals.context;
    let psi = <R as Sample>::view(&integrals.samples)
        .ok_or_else(|| Error::Invalid("the orbital samples have another precision".into()))?;
    let shape = integrals.grid.index.shape();
    let points = integrals.grid.index.points();
    let m = psi.len() / points;
    checked(rdms, m)?;
    let x: Vec<R> = (0..m * m)
        .map(|k| integrals.lowdin[(k / m, k % m)])
        .collect();
    let v: Option<Vec<Complex<R>>> =
        orbitals.map(|v| v.iter().map(|&v| Complex::new(v, R::ZERO)).collect());
    // The grid's step matrix is converted once; the cell and every length follow from it.
    let step: [R; 9] = integrals.grid.step_values().map(lit);
    let dv = integrals.grid.step.map(lit::<R>).determinant().mag();
    let cell: Rows<R> =
        std::array::from_fn(|j| std::array::from_fn(|i| step[3 * i + j] * lit(shape[j] as f64)));
    let flat: [R; 9] = std::array::from_fn(|k| cell[k / 3][k % 3]);
    let lattice = Lattice::new(cell, [false; 3])?;
    let volume = lattice.volume;
    let electrons = trace(&rdms.one, m);
    match scheme {
        Scheme::Mpc => {
            let rho = two_body::pair_densities(psi, m, points);
            let tensor = |kernel: Vec<R>| -> Result<Vec<R>> {
                let phi = mpc::poisson_solve_stack(ctx, &kernel, shape, &rho, dv)?;
                two_body::pair_two_body(ctx, (&rho, &phi), (points, dv, m), (Some(&x), orbitals))
            };
            let periodic = tensor(mpc::periodic_poisson_kernel::<R>(shape, &step, dv)?)?;
            // The model kernel is the periodic one plus the smooth difference of the two, in
            // Fourier space at the waves the grid resolves: the singularity never meets the grid.
            let (a, b) = (cell, lattice.b);
            let cutoff = mpc_cutoff(&a);
            let mut indices = reciprocal::half_sphere(&a, &b, cutoff);
            indices.retain(|n| {
                n.iter()
                    .zip(shape)
                    .all(|(n, size)| 2 * (n.unsigned_abs() as usize) < size)
            });
            let rotation = two_body::orbital_rotation(m, Some(&x), v.as_deref())?;
            let transforms =
                |waves: &[[i32; 3]]| grid_transforms(ctx, psi, (shape, dv), waves, (&rotation, m));
            let coulomb = |g: [R; 3]| {
                lit::<R>(4. * std::f64::consts::PI)
                    / (volume * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]))
            };
            let (zero, values) = reciprocal::kernel_difference::<R>(
                ctx,
                (&a, &b),
                &indices,
                shells.unwrap_or(MINIMUM_IMAGE_SHELLS),
                &coulomb,
            )?;
            let difference = reciprocal::difference_tensor(
                ctx,
                (&transforms(&[[0; 3]])?, zero),
                (&transforms(&indices)?, &values),
                m,
            )?;
            let model: Vec<R> = periodic
                .iter()
                .zip(&difference)
                .map(|(p, d)| *p + *d)
                .collect();
            let (periodic, truncated, _) =
                mpc::hole_energies(&periodic, &model, &rdms.one, &rdms.two, m)?;
            Ok(Report::Mpc(mpc_from_hole_energies(
                truncated,
                periodic,
                integrals.exchange_madelung_in()?,
                electrons,
                n_cells,
                volume,
            )?))
        }
        Scheme::Ccmh => {
            let a = two_body::orbital_rotation(m, Some(&x), v.as_deref())?;
            let factor = structure_factor(
                ctx,
                psi,
                (shape, dv, &flat),
                STRUCTURE_LIMIT,
                (&a, m),
                (&rdms.one, &rdms.two),
            )?;
            let shells = reciprocal_shells(
                &factor.magnitudes,
                &factor.values,
                shells.unwrap_or(DEFAULT_SHELLS),
            );
            Ok(Report::Ccmh(ccmh_extrapolate(
                &shells,
                volume,
                n_cells,
                factor.n_electrons,
            )?))
        }
        Scheme::Kzk => {
            let a = two_body::orbital_rotation(m, Some(&x), v.as_deref())?;
            let mut density = two_body::rotated_density(ctx, psi, points, &a, &rdms.one, m)?;
            clamp_rounding(&mut density);
            Ok(Report::Kzk(kzk_flexible(
                &density,
                dv,
                &cell,
                n_cells,
                lit(DENSITY_FLOOR),
                false,
                None,
            )?))
        }
    }
}
