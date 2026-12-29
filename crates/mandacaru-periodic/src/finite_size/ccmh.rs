//! Finite-size correction from the structure factor (Chiesa-Ceperley-Martin-Holzmann).
//!
//! Chiesa, Ceperley, Martin, and Holzmann, Phys. Rev. Lett. 97, 076404 (2006).
//!
//! In periodic boundary conditions, the electron-electron interaction energy is evaluated as a
//! discrete sum over the reciprocal lattice of the supercell:
//!
//! $$ V_N = \frac{1}{2\Omega} \sum_{\mathbf{k} \neq 0} v(\mathbf{k}) [S(\mathbf{k}) - 1], \qquad
//!    v(\mathbf{k}) = \frac{4\pi}{k^2} $$
//!
//! In the thermodynamic limit this sum becomes an integral. The missing term at $\mathbf{k} = 0$ is:
//!
//! $$ \Delta V = \frac{1}{2\Omega} \lim_{\mathbf{k}\to 0} [v(\mathbf{k}) S(\mathbf{k})]
//!             = \frac{2\pi}{\Omega} \lim_{\mathbf{k}\to 0} \frac{S(\mathbf{k})}{k^2} $$
//!
//! The limit $\lim_{k\to 0} S(k)/k^2$ is finite because long-wavelength density fluctuations in a
//! Coulomb system are suppressed ($S(k) \propto k^2$ at small $k$).
//!
//! # Conventions
//!
//! 1. **Supercell total**: the omitted potential energy per electron is $\Delta V$; the total
//!    supercell correction is $N_e \Delta V$.
//! 2. **Connected structure factor**: the density fluctuations are $S_c(\mathbf{k}) =
//!    S(\mathbf{k}) - \frac{1}{N_e} |\langle \hat{\rho}_\mathbf{k} \rangle|^2$, which vanishes at
//!    $k = 0$.
//! 3. **RDM index order**: with the 2-RDM $\Gamma_{pqrs} = \langle a_p^\dagger a_q^\dagger a_s a_r
//!    \rangle$ and $M_{pq} = \langle p | e^{-i \mathbf{k} \cdot \mathbf{r}} | q \rangle$,
//!    $\langle \hat\rho_k \hat\rho_k^\dagger \rangle = \sum M_{pq} M^*_{sr} \Gamma_{prqs} + \sum
//!    M_{pq} M^*_{sq} D_{ps}$.
//!
//! Only the potential-energy term is corrected. The kinetic term of the same paper is the `k = 0`
//! term of the sum `sum_k k^2 u(k)^2` over the reciprocal vectors of the supercell that a Jastrow
//! factor `exp(-sum u(r_ij))` adds to the kinetic energy. The states corrected here (a
//! determinant or a configuration-interaction state on the orbitals of the cell) have no such
//! factor: their kinetic energy is the trace `sum_pq h_pq D_pq`, with no lattice sum and no
//! omitted term, so the kinetic correction is zero by construction.
//!
//! # Chains and layers
//!
//! With the Coulomb kernel truncated to one or two periodic directions the `k = 0` term is the
//! interaction of the fluctuating dipoles of the cell with their images ([`dipole_images`]),
//! with `A = lim S(k) / k^2` a tensor: read at the supercell's reciprocal vectors along the
//! periodic directions and at small `k` across them ([`LowDimensional`]).

use super::geometry::{cross3, dot3, unit3};
use super::{lit, FiniteReal, Scope};
use crate::invalid;
use mandacaru_math::{Real, Result};
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Maximum allowed fractional spread in $S(k)/k^2$ across fitted shells for the extrapolation to be
/// deemed in the quadratic regime.
pub const QUADRATIC_REGIME_SPREAD: f64 = 0.5;

/// Default number of reciprocal shells to use for the quadratic extrapolation.
pub const DEFAULT_SHELLS: usize = 3;

/// A shell of reciprocal wave vectors with common magnitude $|k|$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcmhShell<R = f64> {
    /// Magnitude $|k|$ in Bohr$^{-1}$.
    pub k: R,
    /// Average structure factor $S(k)$ on this shell.
    pub s: R,
    /// Number of reciprocal-lattice vectors in this shell.
    pub count: usize,
}

/// A computed or synthetic structure factor evaluated on reciprocal vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct StructureFactor {
    /// Reciprocal wave vectors $\mathbf{k}$, Bohr$^{-1}$.
    pub kvectors: Vec<[f64; 3]>,
    /// Magnitudes $|k|$ of the wave vectors, Bohr$^{-1}$.
    pub magnitudes: Vec<f64>,
    /// Values $S(\mathbf{k})$ of the structure factor at each wave vector.
    pub values: Vec<f64>,
    /// Number of electrons in the supercell.
    pub n_electrons: f64,
}

impl StructureFactor {
    /// Create a new `StructureFactor` and validate lengths.
    pub fn new(kvectors: Vec<[f64; 3]>, values: Vec<f64>, n_electrons: f64) -> Result<Self> {
        if kvectors.len() != values.len() {
            return Err(invalid(format!(
                "kvectors count ({}) must match values count ({})",
                kvectors.len(),
                values.len()
            )));
        }
        if !n_electrons.is_finite() || n_electrons <= 0.0 {
            return Err(invalid(format!(
                "n_electrons must be positive and finite, got {n_electrons}"
            )));
        }
        let magnitudes: Vec<f64> = kvectors
            .iter()
            .map(|k| (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt())
            .collect();
        Ok(Self {
            kvectors,
            magnitudes,
            values,
            n_electrons,
        })
    }

    /// Group reciprocal wave vectors into shells of common magnitude $|k|$.
    ///
    /// Magnitudes within `tolerance` (default $10^{-5}$ Bohr$^{-1}$) belong to the same shell.
    /// Returns up to `max_shells` shells sorted by increasing $|k|$.
    pub fn shells(&self, max_shells: usize) -> Vec<CcmhShell> {
        if self.magnitudes.is_empty() || max_shells == 0 {
            return Vec::new();
        }

        // Pair up (magnitude, value) and sort by magnitude
        let mut pairs: Vec<(f64, f64)> = self
            .magnitudes
            .iter()
            .copied()
            .zip(self.values.iter().copied())
            .filter(|(k, _)| *k > 1e-10) // omit k = 0 if present
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut shells = Vec::new();
        let tol = 1e-5;

        let mut current_k_sum = 0.0_f64;
        let mut current_s_sum = 0.0_f64;
        let mut current_count = 0usize;
        let mut current_k_ref = pairs[0].0;

        for (k, s) in pairs {
            if (k - current_k_ref).abs() > tol {
                shells.push(CcmhShell {
                    k: current_k_sum / current_count as f64,
                    s: current_s_sum / current_count as f64,
                    count: current_count,
                });
                if shells.len() >= max_shells {
                    return shells;
                }
                current_k_ref = k;
                current_k_sum = 0.0;
                current_s_sum = 0.0;
                current_count = 0;
            }
            current_k_sum += k;
            current_s_sum += s;
            current_count += 1;
        }

        if current_count > 0 && shells.len() < max_shells {
            shells.push(CcmhShell {
                k: current_k_sum / current_count as f64,
                s: current_s_sum / current_count as f64,
                count: current_count,
            });
        }

        shells
    }
}

/// The Chiesa-Ceperley-Martin-Holzmann (CCMH) finite-size correction. Energies in Hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ccmh<R = f64> {
    /// Corrected supercell total: $N_e \Delta V = \frac{2\pi N_e \times \text{limit}}{\Omega}$.
    pub correction: R,
    /// Omitted potential energy per electron: $\Delta V = \frac{2\pi \times \text{limit}}{\Omega}$.
    pub correction_per_electron: R,
    /// What the RPA limit would give per electron: $\frac{2\pi \times \text{rpa\_limit}}{\Omega} = \frac{\pi}{\Omega\omega_p}$.
    pub rpa_correction: R,
    /// Extrapolated limit $\lim_{k\to 0} S(k)/k^2$, Bohr$^2$.
    pub limit: R,
    /// Fractional variation of $S(k)/k^2$ across the fitted shells.
    pub quadratic_spread: R,
    /// Whether `quadratic_spread <= QUADRATIC_REGIME_SPREAD`.
    pub reliable: bool,
    /// Random-phase approximation (RPA) limit $1 / (2\omega_p)$.
    pub rpa_limit: R,
    /// Supercell plasma frequency $\omega_p = \sqrt{4\pi N_e / \Omega}$, Hartree.
    pub plasma_frequency: R,
    /// Supercell electron density $n_e = N_e / \Omega$, Bohr$^{-3}$.
    pub density: R,
    /// Number of electrons in the supercell.
    pub n_electrons: R,
    /// The supercell scope.
    pub scope: Scope<R>,
}

impl<R: Real> Ccmh<R> {
    /// The CCMH correction per primitive cell.
    pub fn correction_per_cell(&self) -> R {
        self.scope.per_cell(self.correction)
    }

    /// Add the per-cell correction to a variational energy per primitive cell.
    pub fn corrected_energy_per_cell(&self, energy_per_cell: R) -> R {
        energy_per_cell + self.correction_per_cell()
    }
}

/// Extrapolate $\lim_{k\to 0} S(k)/k^2$ from reciprocal shells by linear regression in $k^2$.
///
/// If only 1 shell is supplied, the limit is that shell's ratio $S(k)/k^2$ and the quadratic spread is 0.
/// For $\ge 2$ shells, a linear least-squares fit $S(k)/k^2 = c + m k^2$ gives intercept $c = \text{limit}$.
pub fn ccmh_extrapolate<R: FiniteReal>(
    shells: &[CcmhShell<R>],
    volume: R,
    n_cells: usize,
    n_electrons: R,
) -> Result<Ccmh<R>> {
    if shells.is_empty() {
        return Err(invalid("no reciprocal shells to extrapolate CCMH from"));
    }
    if !n_electrons.is_finite_value() || n_electrons <= R::ZERO {
        return Err(invalid(format!(
            "number of electrons must be positive and finite, got {}",
            n_electrons.report()
        )));
    }
    let scope = Scope::new(n_cells, volume)?;

    let mut ks = Vec::with_capacity(shells.len());
    let mut ratios = Vec::with_capacity(shells.len());
    for s in shells {
        if !s.k.is_finite_value() || s.k <= R::ZERO || !s.s.is_finite_value() {
            return Err(invalid(format!(
                "invalid reciprocal shell k={}, s={}",
                s.k.report(),
                s.s.report()
            )));
        }
        ks.push(s.k);
        ratios.push(s.s / (s.k * s.k));
    }

    let (limit, spread) = if shells.len() == 1 {
        (ratios[0], R::ZERO)
    } else {
        // Linear fit y = m * x + c with y = ratio, x = k^2
        let n: R = lit(ratios.len() as f64);
        let mut sum_x = R::ZERO;
        let mut sum_y = R::ZERO;
        let mut sum_xx = R::ZERO;
        let mut sum_xy = R::ZERO;
        let (mut min_r, mut max_r) = (ratios[0], ratios[0]);

        for (&k, &r) in ks.iter().zip(ratios.iter()) {
            let x = k * k;
            sum_x += x;
            sum_y += r;
            sum_xx += x * x;
            sum_xy += x * r;
            if r < min_r {
                min_r = r;
            }
            if r > max_r {
                max_r = r;
            }
        }

        let denom = n * sum_xx - sum_x * sum_x;
        let intercept = if denom.mag() < lit(1e-14) {
            sum_y / n
        } else {
            (sum_y * sum_xx - sum_x * sum_xy) / denom
        };

        let mean_r = sum_y / n;
        let spread = if mean_r.mag() > R::ZERO {
            (max_r - min_r) / mean_r.mag()
        } else {
            R::ZERO
        };

        (intercept, spread)
    };

    let omega = volume;
    let density = n_electrons / omega;
    let omega_p = (lit::<R>(4.0 * PI) * density).root();
    let rpa_limit = R::ONE / (lit::<R>(2.0) * omega_p);

    let correction_per_electron = lit::<R>(2.0 * PI) * limit / omega;
    let rpa_correction = lit::<R>(2.0 * PI) * rpa_limit / omega;
    let correction = n_electrons * correction_per_electron;
    let reliable = spread <= lit(QUADRATIC_REGIME_SPREAD);

    Ok(Ccmh {
        correction,
        correction_per_electron,
        rpa_correction,
        limit,
        quadratic_spread: spread,
        reliable,
        rpa_limit,
        plasma_frequency: omega_p,
        density,
        n_electrons,
        scope,
    })
}

/// What [`structure_factor`] returns: every G-vector `k` of the box `|i|,|j|,|k| <= limit` but
/// zero, the connected `S_c(k)`, `|k|`, `tr D` and `max |M'(0) - 1|` (the orthonormality of the
/// rotated orbitals).
pub struct StructureFactorGrid<R = f64> {
    pub kvectors: Vec<R>,
    pub values: Vec<R>,
    pub magnitudes: Vec<R>,
    pub n_electrons: R,
    pub overlap_error: R,
}

/// `(S_c(k), tr D)` of the state `(D, Gamma)` for the transforms `M_pq(k) = <p|e^{-ik r}|q>`,
/// `(n_k, m, m)` row-major in the orbitals of `D` and `Gamma`:
/// `N S_c = N + sum M_pq conj(M_sr) Gamma_prqs - |sum M_pq D_pq|^2`.
///
/// The `N` is the term of each electron with itself, `<sum_j e^{-ik r_j} e^{ik r_j}>`, exact in
/// any basis (projected on the orbitals it loses every fluctuation outside them), so
/// `S_c(0) = 0`; only the pairs of distinct electrons come from the state.
pub fn connected_structure_factor<R: FiniteReal>(
    ctx: &mandacaru_math::Context,
    transforms: &[Complex<R>],
    m: usize,
    d: &[R],
    gamma: &[R],
) -> Result<(Vec<R>, R)> {
    let mm = mandacaru_math::product(&[m, m])?;
    if m == 0
        || transforms.len() % mm != 0
        || d.len() != mm
        || gamma.len() != mandacaru_math::product(&[mm, mm])?
    {
        return Err(invalid(
            "the transforms are (n_k, M, M), D (M, M) and Gamma (M, M, M, M)",
        ));
    }
    let n_electrons = (0..m).map(|p| d[p * m + p]).fold(R::ZERO, |a, b| a + b);
    if !n_electrons.is_finite_value() || n_electrons <= R::ZERO {
        return Err(invalid("the state holds no electrons"));
    }
    let zero = Complex::new(R::ZERO, R::ZERO);
    let values = ctx.run(|| {
        transforms
            .par_chunks(mm)
            .map(|mk| {
                let mut pairs = R::ZERO;
                let mut mean = zero;
                for p in 0..m {
                    for q in 0..m {
                        let mpq = mk[p * m + q];
                        mean += mpq.scale(d[p * m + q]);
                        for s in 0..m {
                            for r in 0..m {
                                pairs += (mpq * mk[s * m + r].conj()).re
                                    * gamma[((p * m + r) * m + q) * m + s];
                            }
                        }
                    }
                }
                R::ONE + (pairs - mean.norm_sqr()) / n_electrons
            })
            .collect()
    });
    Ok((values, n_electrons))
}

/// `M'_k = A^dagger M_k A` of the real grid functions `psi` (`(n_ao, points)` row-major on the
/// `shape` grid of volume element `dv`), `M_ab(n) = FFT(psi_a psi_b)(n) dv`, at the wave vectors
/// `n` (integer triples), `(n_k, M, M)` row-major.
pub fn grid_transforms<R: FiniteReal>(
    ctx: &mandacaru_math::Context,
    psi: &[R],
    (shape, dv): ([usize; 3], R),
    waves: &[[i32; 3]],
    (a_matrix, a_cols): (&[Complex<R>], usize),
) -> Result<Vec<Complex<R>>> {
    use mandacaru_math::fft::Fft3;
    let n_grid = mandacaru_math::product(&shape)?;
    if n_grid == 0 || psi.len() % n_grid != 0 {
        return Err(invalid("psi must be (n_ao, points of the shape)"));
    }
    let n_ao = psi.len() / n_grid;
    if a_cols == 0 || a_matrix.len() != n_ao * a_cols {
        return Err(invalid("A must be (n_ao, M)"));
    }
    let mut fft = Fft3::<R>::new(ctx, shape)?;
    // M and M' over every wave vector, the pair line and the rotation scratch.
    let size = std::mem::size_of::<Complex<R>>();
    let _tensors = ctx.reserve(
        mandacaru_math::product(&[waves.len(), n_ao * n_ao + a_cols * a_cols, size])?
            .checked_add(mandacaru_math::product(&[n_grid + n_ao * a_cols, size])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;

    let zero = Complex::new(R::ZERO, R::ZERO);
    let nodes: Vec<usize> = waves
        .iter()
        .map(|t| {
            let w: [usize; 3] =
                std::array::from_fn(|i| (t[i] as i64).rem_euclid(shape[i] as i64) as usize);
            (w[0] * shape[1] + w[1]) * shape[2] + w[2]
        })
        .collect();
    let mut m_tensor = vec![zero; waves.len() * n_ao * n_ao];
    let mut buf = vec![zero; n_grid];
    for a in 0..n_ao {
        let psi_a = &psi[a * n_grid..(a + 1) * n_grid];
        for b in a..n_ao {
            let psi_b = &psi[b * n_grid..(b + 1) * n_grid];
            for idx in 0..n_grid {
                buf[idx] = Complex::new(psi_a[idx] * psi_b[idx], R::ZERO);
            }
            fft.transform(&mut buf, false)?;
            // The pair is real and symmetric in (a, b).
            for (layer, &node) in nodes.iter().enumerate() {
                let value = buf[node].scale(dv);
                m_tensor[(layer * n_ao + a) * n_ao + b] = value;
                m_tensor[(layer * n_ao + b) * n_ao + a] = value;
            }
        }
    }

    let mut m_prime = vec![zero; waves.len() * a_cols * a_cols];
    let mut temp = vec![zero; n_ao * a_cols];
    for (mk, out) in m_tensor
        .chunks(n_ao * n_ao)
        .zip(m_prime.chunks_mut(a_cols * a_cols))
    {
        for a in 0..n_ao {
            for q in 0..a_cols {
                let mut sum = zero;
                for b in 0..n_ao {
                    sum += mk[a * n_ao + b] * a_matrix[b * a_cols + q];
                }
                temp[a * a_cols + q] = sum;
            }
        }
        for p in 0..a_cols {
            for q in 0..a_cols {
                let mut sum = zero;
                for a in 0..n_ao {
                    sum += a_matrix[a * a_cols + p].conj() * temp[a * a_cols + q];
                }
                out[p * a_cols + q] = sum;
            }
        }
    }
    Ok(m_prime)
}

/// `S_c(k)` of the state `(D, Gamma)` in the orbitals `A` of the real grid functions `psi` at the
/// wave vectors of the box `limit` of the lattice rows `cell`: [`grid_transforms`], then
/// [`connected_structure_factor`].
pub fn structure_factor<R: FiniteReal>(
    ctx: &mandacaru_math::Context,
    psi: &[R],
    (shape, dv, cell): ([usize; 3], R, &[R]),
    limit: i64,
    (a_matrix, a_cols): (&[Complex<R>], usize),
    (d_slice, gamma_slice): (&[R], &[R]),
) -> Result<StructureFactorGrid<R>> {
    if !(0..=16).contains(&limit) {
        return Err(invalid("the limit must be in 0..=16"));
    }
    let cell: &[R; 9] = cell
        .try_into()
        .map_err(|_| invalid("the cell must be 3x3"))?;
    let (triples, wave) = reciprocal_triples(cell, limit)?;
    // The zero vector first, then every triple.
    let waves: Vec<[i32; 3]> = std::iter::once([0; 3])
        .chain(
            triples
                .chunks(3)
                .map(|t| [t[0] as i32, t[1] as i32, t[2] as i32]),
        )
        .collect();
    let m_prime = grid_transforms(ctx, psi, (shape, dv), &waves, (a_matrix, a_cols))?;

    let mut overlap_error = R::ZERO;
    for p in 0..a_cols {
        for q in 0..a_cols {
            let mut value = m_prime[p * a_cols + q];
            if p == q {
                value.re -= R::ONE;
            }
            let error = value.norm_sqr().root();
            if error > overlap_error {
                overlap_error = error;
            }
        }
    }

    let (values, n_electrons) = connected_structure_factor(
        ctx,
        &m_prime[a_cols * a_cols..],
        a_cols,
        d_slice,
        gamma_slice,
    )?;
    let magnitudes = wave_magnitudes(&wave);
    let kvectors = wave;

    Ok(StructureFactorGrid {
        kvectors,
        values,
        magnitudes,
        n_electrons,
        overlap_error,
    })
}

/// The multiples of each wave vector that enter the small-`k` fit of a chain or a layer.
pub const LOW_DIMENSIONAL_MULTIPLES: usize = 2;
/// The radius of the direct lattice sum of a layer, in lattice vectors.
const LAYER_REACH: f64 = 40.;
/// Apery's constant, `zeta(3)`.
const ZETA_3: f64 = 1.202_056_903_159_594_2;

/// Where the small-`k` limits of a chain or a layer are read: the base wave vectors
/// `waves` (each sampled at its multiples `1, 2, ..`; across a non-periodic direction the
/// localized orbitals allow any `k`, and the wave number of the first periodic one is taken, so
/// that the fits of an isotropic density err alike and its anisotropy is what remains) and the orthonormal `frame` whose first one
/// (chain) or two (layer) vectors span the periodic lattice.
#[derive(Clone, Debug)]
pub struct LowDimensional<R = f64> {
    pub waves: Vec<[R; 3]>,
    pub frame: [[R; 3]; 3],
    pub lattice: Vec<[R; 3]>,
}

impl<R: FiniteReal> LowDimensional<R> {
    /// The sampling of a chain (one periodic `lattice` vector) or a layer (two).
    pub fn new(lattice: &[[R; 3]]) -> Result<Self> {
        let tau: R = lit(2. * PI);
        let least_square: R = lit(1e-12);
        let independent = match lattice {
            [a] => dot3(*a, *a) > least_square,
            [a, b] => dot3(cross3(*a, *b), cross3(*a, *b)) > least_square,
            _ => false,
        };
        if !independent {
            return Err(invalid(
                "a chain has one periodic lattice vector and a layer two independent ones",
            ));
        }
        let e1 = unit3(lattice[0]);
        let (e2, e3, mut waves) = if lattice.len() == 1 {
            let mut axis = [R::ZERO; 3];
            let least = (0..3).fold(0, |m, i| if e1[i].mag() < e1[m].mag() { i } else { m });
            axis[least] = R::ONE;
            let e2 = unit3(cross3(e1, axis));
            let g = lattice[0].map(|x| tau * x / dot3(lattice[0], lattice[0]));
            let size = dot3(g, g).root();
            (e2, cross3(e1, e2), vec![g, e2.map(|x| size * x)])
        } else {
            let normal = cross3(lattice[0], lattice[1]);
            let (a1, a2) = (lattice[0], lattice[1]);
            let (c1, c2) = (cross3(a2, normal), cross3(normal, a1));
            let g1 = c1.map(|x| tau * x / dot3(a1, c1));
            let g2 = c2.map(|x| tau * x / dot3(a2, c2));
            let g12 = std::array::from_fn(|i| g1[i] + g2[i]);
            let e3 = unit3(normal);
            (cross3(e3, e1), e3, vec![g1, g2, g12])
        };
        let size = dot3(waves[0], waves[0]).root();
        waves.push(e3.map(|x| size * x));
        Ok(Self {
            waves,
            frame: [e1, e2, e3],
            lattice: lattice.to_vec(),
        })
    }

    /// The connected dipole fluctuation per electron, `A = lim S(k) / k^2` as a Cartesian tensor,
    /// from the limits along every entry of [`Self::waves`]. Only the components the images read
    /// are set: the block of the periodic lattice and the diagonal across it.
    pub fn tensor(&self, limits: &[R]) -> Result<[[R; 3]; 3]> {
        if limits.len() != self.waves.len() {
            return Err(invalid("one limit per wave direction"));
        }
        let mut inner = [[R::ZERO; 3]; 3];
        if self.lattice.len() == 1 {
            for (i, &limit) in limits.iter().enumerate() {
                inner[i][i] = limit;
            }
        } else {
            // c_k = u^2 A11 + 2 u v A12 + v^2 A22 along the three in-plane directions.
            let mut rows = [[R::ZERO; 4]; 3];
            for (k, row) in rows.iter_mut().enumerate() {
                let d = unit3(self.waves[k]);
                let (u, v) = (dot3(d, self.frame[0]), dot3(d, self.frame[1]));
                *row = [u * u, lit::<R>(2.) * u * v, v * v, limits[k]];
            }
            for column in 0..3 {
                let pivot = (column..3).fold(column, |best, r| {
                    if rows[r][column].mag() > rows[best][column].mag() {
                        r
                    } else {
                        best
                    }
                });
                rows.swap(column, pivot);
                let lead = rows[column];
                for (r, row) in rows.iter_mut().enumerate() {
                    if r != column {
                        let factor = row[column] / lead[column];
                        for c in column..4 {
                            row[c] -= factor * lead[c];
                        }
                    }
                }
            }
            let solved: [R; 3] = std::array::from_fn(|i| rows[i][3] / rows[i][i]);
            inner[0][0] = solved[0];
            inner[0][1] = solved[1];
            inner[1][0] = solved[1];
            inner[1][1] = solved[2];
            inner[2][2] = limits[3];
        }
        let frame = self.frame;
        Ok(std::array::from_fn(|x| {
            std::array::from_fn(|y| {
                let mut sum = R::ZERO;
                for i in 0..3 {
                    for j in 0..3 {
                        sum += inner[i][j] * frame[i][x] * frame[j][y];
                    }
                }
                sum
            })
        }))
    }
}

/// The interaction energy per electron of the fluctuating dipoles of a cell with their periodic
/// images in one or two directions, with the sign of a correction:
/// `(1/2) sum_{R != 0} [3 R^T A R / R^2 - tr A] / R^3`. A chain sums to `zeta(3) (3 A_par - tr A)
/// / L^3`; a layer is summed directly with the integral of the rest beyond the radius.
pub fn dipole_images<R: FiniteReal>(tensor: &[[R; 3]; 3], lattice: &[[R; 3]]) -> Result<R> {
    let trace = tensor[0][0] + tensor[1][1] + tensor[2][2];
    let form = |u: [R; 3], v: [R; 3]| {
        let mut sum = R::ZERO;
        for i in 0..3 {
            for j in 0..3 {
                sum += u[i] * tensor[i][j] * v[j];
            }
        }
        sum
    };
    let dot = |u: [R; 3], v: [R; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let three: R = lit(3.);
    match lattice {
        [a] => {
            let a = *a;
            let length = dot(a, a).root();
            let along = form(a, a) / dot(a, a);
            Ok(lit::<R>(ZETA_3) * (three * along - trace) / (length * length * length))
        }
        [a, b] => {
            let normal = cross3(*a, *b);
            let area = dot3(normal, normal).root();
            let (aa, bb) = (dot3(*a, *a), dot3(*b, *b));
            let radius = lit::<R>(LAYER_REACH) * (if aa > bb { aa } else { bb }).root();
            // |n_i| <= radius |a_j| / area.
            let n1 = nalgebra::ComplexField::ceil(radius * bb.root() / area).integer();
            let n2 = nalgebra::ComplexField::ceil(radius * aa.root() / area).integer();
            let e1 = unit3(*a);
            let e2 = unit3(cross3(normal, *a));
            let (a, b) = (*a, *b);
            let limit = radius;
            let mut sum = R::ZERO;
            let mut compensation = R::ZERO;
            for i in -n1..=n1 {
                for j in -n2..=n2 {
                    if i == 0 && j == 0 {
                        continue;
                    }
                    let (x, y): (R, R) = (lit(i as f64), lit(j as f64));
                    let r: [R; 3] = std::array::from_fn(|k| x * a[k] + y * b[k]);
                    let r2 = dot(r, r);
                    let d = r2.root();
                    if d > limit {
                        continue;
                    }
                    let term = (three * form(r, r) / r2 - trace) / (r2 * d) - compensation;
                    let next = sum + term;
                    compensation = (next - sum) - term;
                    sum = next;
                }
            }
            let in_plane = form(e1, e1) + form(e2, e2);
            let tail = lit::<R>(2. * PI) / (area * limit)
                * (lit::<R>(0.5) * in_plane - (trace - in_plane));
            Ok(lit::<R>(0.5) * (sum + tail))
        }
        _ => Err(invalid(
            "the dipole images of a chain take one lattice vector, of a layer two",
        )),
    }
}

/// The CCMH record of a chain or a layer: `per_electron` from [`dipole_images`], `limit` the
/// mean `tr A / 3` and `spread` the largest departure from the quadratic regime among the
/// directions. The density and the plasma frequency are those of the given cell.
pub fn ccmh_images<R: FiniteReal>(
    per_electron: R,
    (limit, spread): (R, R),
    volume: R,
    n_cells: usize,
    n_electrons: R,
) -> Result<Ccmh<R>> {
    let scope = Scope::new(n_cells, volume)?;
    let omega = volume;
    let density = n_electrons / omega;
    let omega_p = (lit::<R>(4.0 * PI) * density).root();
    let rpa_limit = R::ONE / (lit::<R>(2.0) * omega_p);
    Ok(Ccmh {
        correction: n_electrons * per_electron,
        correction_per_electron: per_electron,
        rpa_correction: lit::<R>(2.0 * PI) * rpa_limit / omega,
        limit,
        quadratic_spread: spread,
        reliable: spread <= lit(QUADRATIC_REGIME_SPREAD),
        rpa_limit,
        plasma_frequency: omega_p,
        density,
        n_electrons,
        scope,
    })
}

/// `|k|` of the wave vectors `waves` (flat triples).
pub fn wave_magnitudes<R: FiniteReal>(waves: &[R]) -> Vec<R> {
    waves
        .chunks(3)
        .map(|k| (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).root())
        .collect()
}

/// The shells of a structure factor sampled at `magnitudes` (values `values`): the samples sorted
/// by magnitude, grouped where consecutive magnitudes differ by more than the rounding of the
/// scalar (relative to the largest, at least 1), the means of the first `count` groups.
pub fn reciprocal_shells<R: FiniteReal>(
    magnitudes: &[R],
    values: &[R],
    count: usize,
) -> Vec<CcmhShell<R>> {
    let mut pairs: Vec<(R, R)> = magnitudes
        .iter()
        .copied()
        .zip(values.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let Some(&(largest, _)) = pairs.last() else {
        return vec![];
    };
    let relative: R = lit(if std::mem::size_of::<R>() == 4 {
        1e-5
    } else {
        1e-8
    });
    let tol = relative * if largest > R::ONE { largest } else { R::ONE };
    let shell = |k: R, s: R, members: usize| CcmhShell {
        k: k / lit(members as f64),
        s: s / lit(members as f64),
        count: members,
    };
    let mut shells = Vec::new();
    let (mut k_sum, mut s_sum, mut members) = (R::ZERO, R::ZERO, 0usize);
    let mut previous = pairs[0].0;
    for (k, s) in pairs {
        if members > 0 && (k - previous) > tol {
            if shells.len() >= count {
                break;
            }
            shells.push(shell(k_sum, s_sum, members));
            (k_sum, s_sum, members) = (R::ZERO, R::ZERO, 0);
        }
        k_sum += k;
        s_sum += s;
        members += 1;
        previous = k;
    }
    if members > 0 && shells.len() < count {
        shells.push(shell(k_sum, s_sum, members));
    }
    shells
}

/// The integer triples `(i, j, k)`, every component in `-limit..=limit` but the origin, and their
/// wave vectors `m^T B` with `B = 2 pi (cell^-1)^T` of the cell rows `cell` (row-major).
pub fn reciprocal_triples<R: FiniteReal>(cell: &[R; 9], limit: i64) -> Result<(Vec<i64>, Vec<R>)> {
    let mat = nalgebra::Matrix3::from_row_slice(cell);
    let inv_t = mat
        .try_inverse()
        .ok_or_else(|| invalid("singular cell matrix"))?
        .transpose();
    let b = inv_t * lit::<R>(2.0 * std::f64::consts::PI);
    let mut triples = Vec::new();
    let mut kvectors = Vec::new();
    for i in -limit..=limit {
        for j in -limit..=limit {
            for k in -limit..=limit {
                if i == 0 && j == 0 && k == 0 {
                    continue;
                }
                triples.extend([i, j, k]);
                let m: [R; 3] = [lit(i as f64), lit(j as f64), lit(k as f64)];
                for axis in 0..3 {
                    kvectors.push(m[0] * b[(0, axis)] + m[1] * b[(1, axis)] + m[2] * b[(2, axis)]);
                }
            }
        }
    }
    Ok((triples, kvectors))
}
