//! Molecular density matrices, natural orbitals and sampled scalar fields.
use super::real::MolecularReal;
use super::{invalid, MeanField, MolecularIntegrals};
use mandacaru_math::partial_charges::Weighted;
use mandacaru_math::{
    linalg::eigen, product, raised_tolerance, Buffer, Context, Reservation, Result, SpatialGrid,
};
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64 as C64};
pub mod kinetic;
type Matrix<R = f64> = DMatrix<Complex<R>>;

/// The multiples of the rounding unit of the scalar that the tolerances of the density analysis
/// are never under (float64: the values as entered, whose unit is zero).
const TOLERANCE_UNITS: u32 = 64;

pub struct ActiveDensity<'a, R: MolecularReal = f64> {
    /// <a_p^dagger a_q>, row-major, alpha then beta active modes.
    pub gamma: &'a [Complex<R>],
    pub active: &'a [usize],
    pub frozen: &'a [usize],
    pub rotation: Option<&'a Matrix<R>>,
}
pub struct Analysis<R: MolecularReal = f64> {
    pub occupations: Vec<R>,
    /// Columns in the original nonorthogonal atomic basis.
    pub coefficients: Matrix<R>,
    pub mo_coefficients: Option<Matrix<R>>,
    pub electrons: R,
    density: Matrix<R>,
    reference: Matrix<R>,
    orbitals: Matrix<R>,
    _memory: Reservation,
}

impl<R: MolecularReal> Analysis<R> {
    /// Total spin-summed density matrix in the orthonormal frame (`Tr[D] = N_e`).
    pub fn total_density(&self) -> &Matrix<R> {
        &self.density
    }
}

fn validate_gamma<R: MolecularReal>(gamma: &[Complex<R>], n: usize) -> Result<()> {
    if n == 0 || gamma.len() != product(&[n, n])? {
        return Err(invalid(
            "active one-particle RDM has inconsistent dimensions",
        ));
    }
    if gamma
        .iter()
        .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    {
        return Err(invalid("one-particle RDM must be finite"));
    }
    let tolerance = raised_tolerance::<R>(1e-9, TOLERANCE_UNITS);
    for p in 0..n {
        for q in 0..n {
            let gap = gamma[p * n + q] - gamma[q * n + p].conj();
            if gap.re.hyp(gap.im) > tolerance {
                return Err(invalid("one-particle RDM must be Hermitian"));
            }
        }
    }
    Ok(())
}

pub fn analyze<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    active: Option<ActiveDensity<'_, R>>,
) -> Result<Analysis<R>> {
    let m = integrals.m();
    let width = std::mem::size_of::<R>();
    let memory = integrals
        .context
        .reserve(product(&[m, m, 2 * width, 24])?)?;
    let (two, half) = (R::constant(2.), R::constant(0.5));
    let reference_density = if reference.method == SpinRep::Spinor {
        Matrix::<R>::from_fn(m, m, |a, b| {
            reference.densities[0][(a, b)] + reference.densities[0][(m + a, m + b)]
        })
    } else if reference.densities.len() == 1 {
        &reference.densities[0] * Complex::new(two, R::ZERO)
    } else {
        &reference.densities[0] + &reference.densities[1]
    };
    let density = if let Some(input) = active {
        let a = input.active.len();
        if reference.method == SpinRep::Spinor {
            let n = 2 * m;
            if a != n {
                return Err(invalid(
                    "spinor one-particle RDM must span all 2m GHF spin orbitals",
                ));
            }
            validate_gamma(input.gamma, n)?;
            let mut mo = Matrix::<R>::zeros(n, n);
            for (p, &i) in input.active.iter().enumerate() {
                for (q, &j) in input.active.iter().enumerate() {
                    mo[(i, j)] = input.gamma[q * n + p];
                }
            }
            let spinor = &reference.model_orbitals * mo * reference.model_orbitals.adjoint();
            Matrix::<R>::from_fn(m, m, |u, v| spinor[(u, v)] + spinor[(m + u, m + v)])
        } else {
            let n = a.checked_mul(2).ok_or(mandacaru_math::Error::Overflow)?;
            validate_gamma(input.gamma, n)?;
            let mut seen = vec![false; m];
            for &index in input.active.iter().chain(input.frozen) {
                if index >= m || seen[index] {
                    return Err(invalid(
                        "active and frozen orbitals must be disjoint valid indices",
                    ));
                }
                seen[index] = true;
            }
            let mut mo = Matrix::<R>::zeros(m, m);
            for &i in input.frozen {
                mo[(i, i)] = Complex::new(two, R::ZERO);
            }
            for (p, &i) in input.active.iter().enumerate() {
                for (q, &j) in input.active.iter().enumerate() {
                    // The orbital density D_pq is <a_q^dagger a_p>.
                    mo[(i, j)] = input.gamma[q * n + p] + input.gamma[(a + q) * n + a + p];
                }
            }
            let mo = if let Some(rotation) = input.rotation {
                let unitary = raised_tolerance::<R>(1e-8, TOLERANCE_UNITS);
                if rotation.shape() != (m, m)
                    || rotation
                        .iter()
                        .any(|c| !c.re.is_finite_value() || !c.im.is_finite_value())
                    || (rotation.adjoint() * rotation - Matrix::<R>::identity(m, m))
                        .iter()
                        .any(|c| c.re.hyp(c.im) > unitary)
                {
                    return Err(invalid(
                        "orbital rotation must be a finite unitary matrix matching the source orbitals",
                    ));
                }
                rotation * mo * rotation.adjoint()
            } else {
                mo
            };
            &reference.model_orbitals * mo * reference.model_orbitals.adjoint()
        }
    } else {
        reference_density.clone()
    };
    let density = (&density + density.adjoint()) * Complex::new(half, R::ZERO);
    let electrons = density.trace().re;
    let (values, vectors) = eigen(density.clone())?;
    let slack = raised_tolerance::<R>(1e-8, TOLERANCE_UNITS);
    if values.iter().any(|&v| v < -slack || v > two + slack) {
        return Err(invalid(
            "spatial natural occupations must be between zero and two",
        ));
    }
    let occupations = values
        .iter()
        .rev()
        .map(|&v| {
            if v < R::ZERO {
                R::ZERO
            } else if v > two {
                two
            } else {
                v
            }
        })
        .collect();
    let orbitals = Matrix::<R>::from_fn(m, m, |i, j| vectors[(i, m - 1 - j)]);
    let coefficients = integrals.lowdin.map(|v| Complex::new(v, R::ZERO)) * &orbitals;
    let mo_coefficients = if reference.method == SpinRep::Spinor {
        None
    } else {
        Some(reference.model_orbitals.adjoint() * &orbitals)
    };
    Ok(Analysis {
        occupations,
        coefficients,
        mo_coefficients,
        electrons,
        density,
        reference: reference_density,
        orbitals,
        _memory: memory,
    })
}

/// The units of the field a quantity samples: what `volumetric_field` labels it with.
pub fn field_units(quantity: &str) -> Result<&'static str> {
    Ok(match quantity {
        "density" | "reference_density" | "difference_density" => "e/Bohr^3",
        "natural_orbital" => "Bohr^-3/2",
        "kinetic_energy_density" => "Ha/Bohr^3",
        "elf" => "dimensionless",
        _ => return Err(invalid("unknown native molecular field quantity")),
    })
}
pub struct Field {
    pub values: Buffer<f64>,
    pub integral: f64,
    pub norm: f64,
    pub component: String,
    pub augmentation_charge: f64,
    pub electrons: f64,
}
pub fn sample<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &Analysis<R>,
    grid: &SpatialGrid,
    quantity: &str,
    index: usize,
    component: &str,
) -> Result<Field> {
    if grid.periodic {
        return Err(invalid("molecular fields need an isolated grid"));
    }
    if ![
        "density",
        "reference_density",
        "difference_density",
        "natural_orbital",
    ]
    .contains(&quantity)
    {
        return Err(invalid("unknown native molecular field quantity"));
    }
    if !["auto", "real", "imag", "modulus"].contains(&component) {
        return Err(invalid(
            "field component must be auto, real, imag or modulus",
        ));
    }
    let m = integrals.m();
    if quantity == "natural_orbital" && index >= m {
        return Err(invalid("natural orbital index outside the basis"));
    }
    let ctx: &Context = &integrals.context;
    let g = grid.index.points();
    let width = std::mem::size_of::<R>();
    let _work = ctx.reserve(
        product(&[m, m, 2 * width, 4])?
            .checked_add(product(&[m, 2 * width, 2])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut values = ctx.allocate::<f64>(g)?;
    let mut amplitudes = ctx.allocate::<Complex<R>>(g)?;
    let density = match quantity {
        "reference_density" => state.reference.clone(),
        "difference_density" => &state.density - &state.reference,
        _ => state.density.clone(),
    };
    let electrons = if quantity == "natural_orbital" {
        state.electrons.report()
    } else {
        density.trace().re.report()
    };
    // The displayed PAW field is the smooth valence density. Account for the
    // missing on-site charge separately, using the same metric as the solve.
    let augmentation_charge = if quantity == "natural_orbital" {
        0.
    } else {
        integrals.corrections.as_ref().map_or(0., |c| {
            let overlap = c.overlap.map(R::constant);
            let metric = integrals.lowdin.transpose() * &overlap * &integrals.lowdin;
            (0..m)
                .map(|a| {
                    (0..m)
                        .map(|b| density[(a, b)].re * metric[(b, a)])
                        .sum::<R>()
                })
                .sum::<R>()
                .report()
        })
    };
    // The field grid need not be the integration grid, so the orbitals are
    // evaluated point by point; no sample stack is built. The amplitude at each point is formed
    // in the scalar `R` of the state (the basis values rounded once).
    let mut phi = vec![R::ZERO; m];
    let mut raw = vec![0.; m];
    for k in 0..g {
        integrals.basis.evaluate_at(0, grid.point(k), &mut raw);
        for (p, value) in phi.iter_mut().enumerate() {
            *value = (0..m)
                .map(|a| integrals.lowdin[(a, p)] * R::constant(raw[a]))
                .sum();
        }
        let value = if quantity == "natural_orbital" {
            (0..m)
                .map(|p| state.orbitals[(p, index)] * phi[p])
                .sum::<Complex<R>>()
        } else {
            (0..m)
                .map(|p| {
                    (0..m)
                        .map(|q| density[(p, q)] * phi[p] * phi[q])
                        .sum::<Complex<R>>()
                })
                .sum()
        };
        amplitudes.as_mut_slice()[k] = value;
    }
    let pivot = amplitudes
        .as_slice()
        .iter()
        .max_by(|a, b| a.norm_sqr().total_order(b.norm_sqr()))
        .copied()
        .unwrap_or_default();
    let pivot_norm = pivot.re.hyp(pivot.im);
    let phase = if quantity == "natural_orbital" && pivot_norm > R::ZERO {
        pivot.conj() / pivot_norm
    } else {
        Complex::new(R::ONE, R::ZERO)
    };
    let component = if component == "auto" {
        let mut real = R::ZERO;
        let mut imaginary = R::ZERO;
        for value in amplitudes.as_slice() {
            let value = *value * phase;
            real = R::larger(real, value.re.mag());
            imaginary = R::larger(imaginary, value.im.mag());
        }
        let imaginary_part = raised_tolerance::<R>(1e-10, TOLERANCE_UNITS);
        if quantity == "natural_orbital"
            && imaginary > imaginary_part * R::larger(real, R::constant(1e-30))
        {
            return Err(invalid("the orbital is complex after phase alignment; choose component real, imag or modulus"));
        }
        "real"
    } else {
        component
    };
    for (out, value) in values.as_mut_slice().iter_mut().zip(amplitudes.as_slice()) {
        let value = *value * phase;
        let real = match component {
            "real" => value.re,
            "imag" => value.im,
            _ => value.re.hyp(value.im),
        }
        .report();
        if !real.is_finite() {
            return Err(invalid("nonfinite molecular field"));
        }
        *out = real;
    }
    let integral = values.as_slice().iter().sum::<f64>() * grid.index.dv();
    let norm = values.as_slice().iter().map(|v| v * v).sum::<f64>() * grid.index.dv();
    mandacaru_math::finite(&[integral, norm], "field integrals")?;
    Ok(Field {
        values,
        integral,
        norm,
        component: component.to_owned(),
        augmentation_charge,
        electrons,
    })
}

/// Sample a molecular orbital (or spinor component) given by its coefficients over the
/// nonorthogonal atomic basis `integrals.basis` on the isolated `grid`. The amplitude at each
/// point is formed in the precision `R` of the coefficients (the basis values rounded once); the
/// sampled field is its report (`f64`), as in [`sample_pairs`].
pub fn sample_atomic_orbital<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    grid: &SpatialGrid,
    alpha: &[num_complex::Complex<R>],
    beta: Option<&[num_complex::Complex<R>]>,
    component: &str,
    spin_component: Option<usize>,
) -> Result<Field> {
    let amplitude = |coefficients: &[num_complex::Complex<R>], raw: &[f64]| -> C64 {
        let value: num_complex::Complex<R> = (0..coefficients.len())
            .map(|a| coefficients[a] * R::constant(raw[a]))
            .sum();
        C64::new(value.re.report(), value.im.report())
    };
    if grid.periodic {
        return Err(invalid("molecular fields need an isolated grid"));
    }
    if !["auto", "real", "imag", "modulus"].contains(&component) {
        return Err(invalid(
            "field component must be auto, real, imag or modulus",
        ));
    }
    let m = integrals.m();
    if alpha.len() != m || beta.is_some_and(|b| b.len() != m) {
        return Err(invalid("orbital coefficients must match the atomic basis"));
    }
    if let Some(sc) = spin_component {
        if sc > 1 || (sc == 1 && beta.is_none()) {
            return Err(invalid(
                "spin_component must be 0 or 1 for a spinor orbital",
            ));
        }
    }
    let ctx: &Context = &integrals.context;
    let g = grid.index.points();
    let _work = ctx.reserve(product(&[m, 16, 2])?)?;
    let mut values = ctx.allocate::<f64>(g)?;
    let mut raw = vec![0.; m];
    if component == "modulus" && beta.is_some() && spin_component.is_none() {
        let beta = beta.unwrap_or(&[]);
        for k in 0..g {
            integrals.basis.evaluate_at(0, grid.point(k), &mut raw);
            let va = amplitude(alpha, &raw);
            let vb = amplitude(beta, &raw);
            let val = (va.norm_sqr() + vb.norm_sqr()).sqrt();
            if !val.is_finite() {
                return Err(invalid("nonfinite molecular field"));
            }
            values.as_mut_slice()[k] = val;
        }
        let integral = values.as_slice().iter().sum::<f64>() * grid.index.dv();
        let norm = values.as_slice().iter().map(|v| v * v).sum::<f64>() * grid.index.dv();
        mandacaru_math::finite(&[integral, norm], "field integrals")?;
        return Ok(Field {
            values,
            integral,
            norm,
            component: "modulus".to_owned(),
            augmentation_charge: 0.,
            electrons: 1.,
        });
    }
    let coeffs = match (spin_component, beta) {
        (Some(1), Some(b)) => b,
        _ => alpha,
    };
    let mut amplitudes = ctx.allocate::<C64>(g)?;
    for k in 0..g {
        integrals.basis.evaluate_at(0, grid.point(k), &mut raw);
        amplitudes.as_mut_slice()[k] = amplitude(coeffs, &raw);
    }
    let pivot = amplitudes
        .as_slice()
        .iter()
        .max_by(|a, b| a.norm_sqr().total_cmp(&b.norm_sqr()))
        .copied()
        .unwrap_or_default();
    let phase = if pivot.norm() > 0. {
        pivot.conj() / pivot.norm()
    } else {
        C64::new(1., 0.)
    };
    let component = if component == "auto" {
        let mut real = 0f64;
        let mut imaginary = 0f64;
        for value in amplitudes.as_slice() {
            let value = value * phase;
            real = real.max(value.re.abs());
            imaginary = imaginary.max(value.im.abs());
        }
        if imaginary > 1e-10 * real.max(1e-30) {
            return Err(invalid("the orbital is complex after phase alignment; choose component real, imag or modulus"));
        }
        "real"
    } else {
        component
    };
    for (out, value) in values.as_mut_slice().iter_mut().zip(amplitudes.as_slice()) {
        let value = value * phase;
        let real = match component {
            "real" => value.re,
            "imag" => value.im,
            _ => value.norm(),
        };
        if !real.is_finite() {
            return Err(invalid("nonfinite molecular field"));
        }
        *out = real;
    }
    let integral = values.as_slice().iter().sum::<f64>() * grid.index.dv();
    let norm = values.as_slice().iter().map(|v| v * v).sum::<f64>() * grid.index.dv();
    mandacaru_math::finite(&[integral, norm], "field integrals")?;
    Ok(Field {
        values,
        integral,
        norm,
        component: component.to_owned(),
        augmentation_charge: 0.,
        electrons: 1.,
    })
}

/// A real field of a matrix over the raw atomic basis ([`sample_pairs`]).
pub struct PairField {
    pub values: Buffer<f64>,
    /// `int f dV` and `int f^2 dV` of the sampled (smooth) field.
    pub integral: f64,
    pub norm: f64,
    /// `int r f dV` of the sampled field about the coordinates' origin (Bohr).
    pub moment: [f64; 3],
    /// On PAW-LCAO, the one-center charge and dipole (about the origin) of the pair density that
    /// the smooth field leaves out; zero on an all-electron basis.
    pub augmentation_charge: f64,
    pub augmentation_dipole: [f64; 3],
}

/// The field `f(r) = sum_ab chi_a(r) t_ab chi_b(r)` of the symmetric matrix `t` over the raw
/// atomic basis `chi` (a transition density matrix, `excitations::Excitations`) on the isolated
/// `grid`, with its integral, norm and first moments, and the PAW one-center charge and dipole
/// (`multipoles::one_center_positions`) that the smooth field omits: the sum of the two is the
/// all-electron pair density's.
///
/// The matrix `t` and the pair density at each point are formed in the precision `R` of the
/// calculation (the basis values rounded once); the sampled field is the report of those values
/// (`f64`, as every array the interface returns), and its integral, norm and moments accumulate
/// over that report.
pub fn sample_pairs<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    grid: &SpatialGrid,
    t: &DMatrix<R>,
) -> Result<PairField> {
    if grid.periodic {
        return Err(invalid("molecular fields need an isolated grid"));
    }
    let m = integrals.m();
    if t.shape() != (m, m) {
        return Err(invalid("the pair matrix must span the atomic basis"));
    }
    let ctx: &Context = &integrals.context;
    let g = grid.index.points();
    let _work = ctx.reserve(product(&[m, 8, 2])?)?;
    let mut values = ctx.allocate::<f64>(g)?;
    let mut raw = vec![0.; m];
    let mut chi = vec![R::ZERO; m];
    let mut moment = [0.; 3];
    for k in 0..g {
        let point = grid.point(k);
        integrals.basis.evaluate_at(0, point, &mut raw);
        for (c, r) in chi.iter_mut().zip(&raw) {
            *c = R::constant(*r);
        }
        let value: f64 = (0..m)
            .map(|a| chi[a] * (0..m).map(|b| t[(a, b)] * chi[b]).sum::<R>())
            .sum::<R>()
            .report();
        if !value.is_finite() {
            return Err(invalid("nonfinite molecular field"));
        }
        for (sum, x) in moment.iter_mut().zip(point) {
            *sum += x * value;
        }
        values.as_mut_slice()[k] = value;
    }
    let dv = grid.index.dv();
    let integral = values.as_slice().iter().sum::<f64>() * dv;
    let norm = values.as_slice().iter().map(|v| v * v).sum::<f64>() * dv;
    let moment = moment.map(|x| x * dv);
    let trace = |a: &DMatrix<R>| t.component_mul(a).sum().report();
    let augmentation_charge = integrals
        .corrections
        .as_ref()
        .map_or(0., |c| trace(&c.overlap.map(R::constant)));
    let augmentation_dipole = match super::multipoles::one_center_positions(integrals, [0.; 3])? {
        Some(blocks) => blocks.map(|b| trace(&b)),
        None => [0.; 3],
    };
    mandacaru_math::finite(
        &[
            integral,
            norm,
            moment[0],
            moment[1],
            moment[2],
            augmentation_charge,
        ],
        "field integrals",
    )?;
    Ok(PairField {
        values,
        integral,
        norm,
        moment,
        augmentation_charge,
        augmentation_dipole,
    })
}

/// A density matrix of the orthonormal frame over the raw atomic orbitals.
fn atomic_density<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &DMatrix<R>,
) -> DMatrix<R> {
    &integrals.lowdin * d * integrals.lowdin.transpose()
}

/// Evaluate the real-space density of a real symmetric orbital matrix `d_re` on `grid`.
fn sample_matrix_density<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d_re: &DMatrix<R>,
    grid: &SpatialGrid,
    native_grid: bool,
) -> Result<Buffer<R>> {
    let ctx: &Context = &integrals.context;
    let m = integrals.m();
    let g = grid.index.points();
    let _work = ctx.reserve(product(&[m, 3 * std::mem::size_of::<R>()])?)?;
    let mut values = ctx.allocate::<R>(g)?;
    let mut phi = vec![R::ZERO; m];
    if native_grid {
        for k in 0..g {
            for (p, slot) in phi.iter_mut().enumerate() {
                *slot = R::constant(integrals.orthonormal_samples.value(p * g + k));
            }
            let val = (0..m)
                .map(|p| phi[p] * (0..m).map(|q| d_re[(p, q)] * phi[q]).sum::<R>())
                .sum::<R>();
            values.as_mut_slice()[k] = val;
        }
        return Ok(values);
    }
    let mut raw = vec![0.; m];
    let shifts: Vec<[f64; 3]> = if grid.periodic {
        let shape = grid.index.shape();
        let a = grid.step.column(0) * shape[0] as f64;
        let b = grid.step.column(1) * shape[1] as f64;
        let c = grid.step.column(2) * shape[2] as f64;
        (-2..=2)
            .flat_map(|i| (-2..=2).flat_map(move |j| (-2..=2).map(move |k| (i, j, k))))
            .map(|(i, j, k)| (a * i as f64 + b * j as f64 + c * k as f64).into())
            .collect()
    } else {
        vec![[0., 0., 0.]]
    };
    let mut acc = vec![0.; m];
    for k in 0..g {
        let point = grid.point(k);
        raw.fill(0.);
        for &shift in &shifts {
            let shifted = [
                point[0] + shift[0],
                point[1] + shift[1],
                point[2] + shift[2],
            ];
            integrals.basis.evaluate_at(0, shifted, &mut acc);
            for (dst, &src) in raw.iter_mut().zip(&acc) {
                *dst += src;
            }
        }
        for (p, value) in phi.iter_mut().enumerate() {
            *value = (0..m)
                .map(|a| integrals.lowdin[(a, p)] * R::constant(raw[a]))
                .sum();
        }
        let val = (0..m)
            .map(|p| phi[p] * (0..m).map(|q| d_re[(p, q)] * phi[q]).sum::<R>())
            .sum::<R>();
        values.as_mut_slice()[k] = val;
    }
    Ok(values)
}

fn hirshfeld_proatomic<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    numbers: &[u8],
    valence_charges: &[f64],
) -> Vec<mandacaru_math::partial_charges::ProatomicRadial> {
    let n_atoms = numbers.len();
    let r_grid: Vec<f64> = (0..=800).map(|i| 0.015 * i as f64).collect();
    let mut radials = Vec::with_capacity(n_atoms);
    for (atom, (&z, &qv)) in numbers.iter().zip(valence_charges).enumerate() {
        let mut seen_l: Vec<Vec<f64>> = Vec::new();
        let mut shell_ls: Vec<usize> = Vec::new();
        let mut last_key: Option<(usize, i32)> = None;
        for orb in &integrals.basis.orbitals {
            if orb.atom != atom {
                continue;
            }
            if last_key.is_none_or(|(pl, pm)| orb.l != pl || orb.m <= pm) {
                let vals: Vec<f64> = r_grid.iter().map(|&r| orb.radial_value(r)).collect();
                seen_l.push(vals);
                shell_ls.push(orb.l);
            }
            last_key = Some((orb.l, orb.m));
        }
        let shell_refs: Vec<(usize, &[f64], &[f64])> = shell_ls
            .iter()
            .zip(&seen_l)
            .map(|(&l, vals)| (l, r_grid.as_slice(), vals.as_slice()))
            .collect();
        radials.push(
            mandacaru_models::configuration::proatomic_radial_from_shells(z, qv, &shell_refs),
        );
    }
    radials
}

/// The on-site charge of each atom that the smooth density `d_re` leaves out, formed at `R`.
fn paw_augmentation_for_matrix<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d_re: &DMatrix<R>,
) -> Vec<f64> {
    let n_atoms = integrals.geometry.positions().len();
    if let (Some(setup), Some(projections)) = (
        &integrals.paw_setup,
        integrals
            .corrections
            .as_ref()
            .and_then(|c| c.projections.as_deref()),
    ) {
        let d_raw = &integrals.lowdin * d_re * &integrals.lowdin.transpose();
        setup.atom_augmentation_charges(projections, &d_raw)
    } else {
        vec![0.; n_atoms]
    }
}

/// Partition electron density into atomic partial charges (`"bader"`, `"hirshfeld"`, or `"voronoi"`)
/// for molecular or supercell DFT, Hartree-Fock, GHF, and variational quantum states.
pub fn partial_charges<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    active: Option<ActiveDensity<'_, R>>,
    method: &str,
    grid: Option<&SpatialGrid>,
    interpolate: bool,
) -> Result<mandacaru_math::partial_charges::PartialCharges> {
    let positions = integrals.geometry.positions();
    let numbers = integrals.geometry.numbers();
    let valence_charges: Vec<f64> = if let Some(corr) = &integrals.corrections {
        corr.charges.clone()
    } else {
        integrals.geometry.charges()
    };
    let analysis = analyze(integrals, reference, active)?;
    let d_re = analysis.density.map(|z| z.re);
    if method.eq_ignore_ascii_case("mulliken") {
        let n_atoms = positions.len();
        let m = integrals.basis.orbitals.len();
        let ovl = nalgebra::DMatrix::from_row_slice(m, m, integrals.overlap.as_slice())
            .map(|v| v.report());
        let lowdin = nalgebra::DMatrix::from_row_slice(m, m, integrals.lowdin.as_slice())
            .map(|v| v.report());
        let d_f64 = d_re.map(|v| v.report());
        let s_half = lowdin.transpose() * &ovl;
        let ps = &lowdin * &d_f64 * s_half;
        let mut populations = vec![0.0f64; n_atoms];
        for (mu, orb) in integrals.basis.orbitals.iter().enumerate() {
            if orb.atom < n_atoms {
                populations[orb.atom] += ps[(mu, mu)];
            }
        }
        let charges: Vec<f64> = valence_charges
            .iter()
            .zip(&populations)
            .map(|(&z, &p)| z - p)
            .collect();
        let total_electrons: f64 = populations.iter().sum();
        let net_charge: f64 = charges.iter().sum();
        return Ok(mandacaru_math::partial_charges::PartialCharges {
            method: "mulliken".into(),
            charges,
            populations,
            total_electrons,
            net_charge,
            grid_electrons: total_electrons,
            augmentation: vec![0.0; n_atoms],
            interpolated: false,
            magnetic_moments: None,
        });
    }
    if let (Some(engine), true) = (
        integrals.atomic.as_ref(),
        ["hirshfeld", "voronoi", "bader"]
            .iter()
            .any(|m| method.eq_ignore_ascii_case(m)),
    ) {
        // The all-electron atom-centered basis integrates the populations on its own points: a
        // uniform grid does not resolve the core of an atom. Hirshfeld weights and Voronoi cells
        // are evaluated at the points; the Bader basins are traced on the uniform grid and each
        // atom-centered point takes the basin of its voxel.
        let d_ao = &integrals.lowdin * &d_re * integrals.lowdin.transpose();
        let rho = engine.density(&d_ao);
        let hirshfeld = method.eq_ignore_ascii_case("hirshfeld");
        let proatomic =
            hirshfeld.then(|| hirshfeld_proatomic(integrals, numbers, &valence_charges));
        let basins = if method.eq_ignore_ascii_case("bader") {
            let native_grid = false;
            let grid = grid.unwrap_or_else(|| integrals.output_grid());
            let density = sample_matrix_density(integrals, &d_re, grid, native_grid)?;
            Some(mandacaru_math::partial_charges::bader_basins(
                &integrals.context,
                grid,
                density.as_slice(),
                positions,
            )?)
        } else {
            None
        };
        let mut populations = vec![R::ZERO; positions.len()];
        let mut total = R::ZERO;
        let mut shares: Vec<(usize, f64)> = vec![];
        for (g, point) in engine.grid.points.iter().enumerate() {
            let weighted = engine.grid.weight[g] * rho[g];
            total += weighted;
            shares.clear();
            if let Some(basins) = &basins {
                shares.extend_from_slice(basins.at(*point));
            } else {
                let distance: Vec<f64> = positions
                    .iter()
                    .map(|r| {
                        let d = [point[0] - r[0], point[1] - r[1], point[2] - r[2]];
                        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                    })
                    .collect();
                if let Some(proatomic) = &proatomic {
                    let pro: Vec<f64> = proatomic
                        .iter()
                        .zip(&distance)
                        .map(|(p, d)| p.evaluate(*d))
                        .collect();
                    let sum: f64 = pro.iter().sum();
                    if sum > mandacaru_math::partial_charges::PROATOMIC_FLOOR {
                        shares.extend(pro.iter().enumerate().map(|(a, p)| (a, p / sum)));
                    }
                } else {
                    let nearest = distance.iter().copied().fold(f64::INFINITY, f64::min);
                    let ties: Vec<usize> = (0..distance.len())
                        .filter(|&a| distance[a] <= nearest + 1e-9)
                        .collect();
                    let fraction = 1. / ties.len() as f64;
                    shares.extend(ties.into_iter().map(|a| (a, fraction)));
                }
            }
            for &(atom, fraction) in shares.iter() {
                populations[atom] += weighted * R::constant(fraction);
            }
        }
        let populations: Vec<f64> = populations.iter().map(|p| p.report()).collect();
        let charges: Vec<f64> = valence_charges
            .iter()
            .zip(&populations)
            .map(|(&z, &p)| z - p)
            .collect();
        let n_atoms = positions.len();
        return Ok(mandacaru_math::partial_charges::PartialCharges {
            method: method.to_ascii_lowercase(),
            net_charge: charges.iter().sum(),
            total_electrons: populations.iter().sum(),
            charges,
            populations,
            grid_electrons: total.report(),
            augmentation: vec![0.0; n_atoms],
            interpolated: false,
            magnetic_moments: None,
        });
    }
    let native_grid = grid.is_none() && integrals.atomic.is_none();
    let grid = grid.unwrap_or_else(|| integrals.output_grid());
    let density = sample_matrix_density(integrals, &d_re, grid, native_grid)?;
    let augmentation = paw_augmentation_for_matrix(integrals, &d_re);
    let proatomic = if method.eq_ignore_ascii_case("hirshfeld") {
        Some(hirshfeld_proatomic(integrals, numbers, &valence_charges))
    } else {
        None
    };
    mandacaru_math::partial_charges::compute_partial_charges(
        &integrals.context,
        method,
        grid,
        density.as_slice(),
        mandacaru_math::partial_charges::AtomicChargeInputs {
            positions,
            valence_charges: &valence_charges,
            augmentation: &augmentation,
            proatomic: proatomic.as_deref(),
        },
        interpolate,
    )
}

/// Compute Hirshfeld effective-to-free atomic volume ratios $V_i^{\text{AIM}} / V_i^{\text{free}}$
/// from the converged molecular electron density on `grid`.
pub fn hirshfeld_volume_ratios<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    active: Option<ActiveDensity<'_, R>>,
    grid: Option<&SpatialGrid>,
) -> Result<Vec<f64>> {
    let analysis = analyze(integrals, reference, active)?;
    let d_re = analysis.density.map(|z| z.re);
    let positions = integrals.geometry.positions();
    let numbers = integrals.geometry.numbers();
    let valence_charges: Vec<f64> = if let Some(corr) = &integrals.corrections {
        corr.charges.clone()
    } else {
        integrals.geometry.charges()
    };
    let proatomic = hirshfeld_proatomic(integrals, numbers, &valence_charges);
    // An all-electron density is partitioned on the engine's own points unless a grid is asked.
    if let (Some(engine), None) = (integrals.atomic.as_ref(), grid) {
        let density = engine.density(&atomic_density(integrals, &d_re));
        return mandacaru_math::partial_charges::compute_hirshfeld_volume_ratios(
            &Weighted {
                points: &engine.grid.points,
                weights: &engine.grid.weight,
            },
            &density,
            positions,
            &proatomic,
        );
    }
    let native_grid = grid.is_none();
    let grid = grid.unwrap_or(&integrals.grid);
    let density = sample_matrix_density(integrals, &d_re, grid, native_grid)?;
    mandacaru_math::partial_charges::compute_hirshfeld_volume_ratios(
        grid,
        density.as_slice(),
        positions,
        &proatomic,
    )
}

/// Compute `MBD-NL` [`mandacaru_models::mbd::AimParameters`] from the converged molecular electron
/// density on `grid` via VV polarizability partitioning and jellium cutoff (`Hermann2020`).
pub fn mbd_nl_aim_parameters<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    active: Option<ActiveDensity<'_, R>>,
    grid: Option<&SpatialGrid>,
    n_freq: usize,
) -> Result<mandacaru_models::mbd::AimParameters> {
    let analysis = analyze(integrals, reference, active)?;
    let d_re = analysis.density.map(|z| z.re);
    if let (Some(engine), None) = (integrals.atomic.as_ref(), grid) {
        let d_ao = atomic_density(integrals, &d_re);
        let rho: Vec<f64> = engine.density(&d_ao).iter().map(|v| v.report()).collect();
        let n = rho.len();
        let weighted = &d_ao * &engine.phi;
        // grad rho = 2 sum_ab D_ab phi_b grad phi_a (the engine's own orbital gradients).
        let mut slopes = vec![0.0; 3 * n];
        for (axis, dphi) in engine.dphi.iter().enumerate() {
            for g in 0..n {
                slopes[axis * n + g] = 2.0 * weighted.column(g).dot(&dphi.column(g)).report();
            }
        }
        let weights: Vec<f64> = engine.grid.weight.iter().map(|w| w.report()).collect();
        let positions = integrals.geometry.positions();
        let numbers = integrals.geometry.numbers();
        let proatomic = hirshfeld_proatomic(integrals, numbers, &integrals.geometry.charges());
        return mandacaru_models::mbd_nl::compute_mbd_nl_aim_parameters_on(
            &Weighted {
                points: &engine.grid.points,
                weights: &weights,
            },
            &rho,
            &slopes,
            None,
            numbers,
            positions,
            &proatomic,
            n_freq,
        );
    }
    let native_grid = grid.is_none();
    let grid = grid.unwrap_or(&integrals.grid);
    let density = sample_matrix_density(integrals, &d_re, grid, native_grid)?;
    let rho_f64: Vec<f64> = density.as_slice().iter().map(|v| v.report()).collect();
    let positions = integrals.geometry.positions();
    let numbers = integrals.geometry.numbers();
    let valence_charges: Vec<f64> = if let Some(corr) = &integrals.corrections {
        corr.charges.clone()
    } else {
        integrals.geometry.charges()
    };
    let proatomic = hirshfeld_proatomic(integrals, numbers, &valence_charges);
    mandacaru_models::mbd_nl::compute_mbd_nl_aim_parameters(
        grid, &rho_f64, None, None, numbers, positions, &proatomic, n_freq,
    )
}

/// Per-atom magnetic moments (in Bohr magnetons) from Hirshfeld partitioning of the spin density
/// plus PAW on-site spin augmentation; returns zeros for closed-shell spin-unpolarized states.
pub fn magnetic_moments<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    grid: Option<&SpatialGrid>,
) -> Result<Vec<f64>> {
    let positions = integrals.geometry.positions();
    let n_atoms = positions.len();
    let spin_matrices: Vec<DMatrix<R>> = match reference.method {
        SpinRep::Restricted => return Ok(vec![0.0; n_atoms]),
        SpinRep::Unrestricted => {
            if reference.densities.len() < 2 {
                return Ok(vec![0.0; n_atoms]);
            }
            vec![(&reference.densities[0] - &reference.densities[1]).map(|z| z.re)]
        }
        SpinRep::Spinor => {
            let m = integrals.m();
            if reference.densities.is_empty() {
                return Ok(vec![0.0; n_atoms]);
            }
            (1..=3)
                .map(|a| {
                    mandacaru_models::noncollinear::component(&reference.densities[0], m, a)
                        .map(|z| z.re)
                })
                .collect()
        }
    };
    let engine = match grid {
        None => integrals.atomic.as_ref(),
        Some(_) => None,
    };
    let native_grid = grid.is_none();
    let grid = grid.unwrap_or(&integrals.grid);
    let positions = integrals.geometry.positions();
    let numbers = integrals.geometry.numbers();
    let valence_charges: Vec<f64> = if let Some(corr) = &integrals.corrections {
        corr.charges.clone()
    } else {
        integrals.geometry.charges()
    };
    let proatomic = hirshfeld_proatomic(integrals, numbers, &valence_charges);
    let mut spin_buffers = Vec::with_capacity(spin_matrices.len());
    let mut augmentations = Vec::with_capacity(spin_matrices.len());
    if let Some(engine) = engine {
        let densities: Vec<Vec<R>> = spin_matrices
            .iter()
            .map(|d| engine.density(&atomic_density(integrals, d)))
            .collect();
        let slices: Vec<&[R]> = densities.iter().map(Vec::as_slice).collect();
        return mandacaru_math::partial_charges::compute_magnetic_moments(
            &Weighted {
                points: &engine.grid.points,
                weights: &engine.grid.weight,
            },
            &slices,
            positions,
            &vec![vec![0.0; n_atoms]; slices.len()],
            &proatomic,
        );
    }
    for d_re in &spin_matrices {
        spin_buffers.push(sample_matrix_density(integrals, d_re, grid, native_grid)?);
        augmentations.push(paw_augmentation_for_matrix(integrals, d_re));
    }
    let spin_slices: Vec<&[R]> = spin_buffers.iter().map(|b| b.as_slice()).collect();
    mandacaru_math::partial_charges::compute_magnetic_moments(
        grid,
        &spin_slices,
        positions,
        &augmentations,
        &proatomic,
    )
}
