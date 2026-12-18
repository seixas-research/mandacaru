//! Orbital localization for the partition of an embedded system.
//!
//! A [`Localizer`] rotates the occupied orbitals of one shell among themselves (a unitary
//! mixing, so the density does not change) into orbitals that sit on atoms. Pipek-Mezey and SPADE
//! (the singular-value decomposition of the occupied orbitals on the active region, Claudino and
//! Mayhall 2019) are built; Foster-Boys and intrinsic bond orbitals are named in [`UNAVAILABLE`]
//! and refused by name until written. The periodic Wannier localization is
//! [`super::bloch`]'s.
use crate::real::MolecularReal;
use crate::{invalid, MolecularIntegrals};
use mandacaru_math::{raised_tolerance, Result};
use nalgebra::DMatrix;

/// Localizers that are planned and not yet written: asking for one raises, naming it.
pub const UNAVAILABLE: &[&str] = &["foster-boys", "ibo"];

/// The localizers that exist, in one place (the option parser and the bibliography read it).
pub const LOCALIZERS: &[&str] = &["pipek-mezey", "spade", "mlwf"];

/// What the atoms of a basis look like to a localizer: the orthonormal frame the orbitals are
/// in, the atom each basis function is centered on, and the overlap that Mulliken populations
/// need.
pub struct LocalizationFrame<R: MolecularReal> {
    /// The atom of each row of an orthonormal-frame orbital.
    pub atoms: Vec<usize>,
    pub n_atoms: usize,
    /// `S^(-1/2)`: AO coefficients are `lowdin * (orthonormal-frame coefficients)`.
    pub lowdin: DMatrix<R>,
    /// The AO overlap `S`.
    pub overlap: DMatrix<R>,
}

impl<R: MolecularReal> LocalizationFrame<R> {
    pub fn from_integrals(integrals: &MolecularIntegrals<R>) -> Self {
        let m = integrals.m();
        let atoms: Vec<usize> = integrals.basis.orbitals.iter().map(|o| o.atom).collect();
        Self {
            n_atoms: integrals.geometry.numbers().len(),
            atoms,
            lowdin: integrals.lowdin.clone(),
            overlap: DMatrix::from_row_slice(m, m, integrals.overlap.as_slice()),
        }
    }
}

/// The result of localizing one shell.
pub struct Localized<R: MolecularReal> {
    /// The localized orbitals, `orbitals * rotation` (columns, orthonormal-frame rows).
    pub orbitals: DMatrix<R>,
    /// The population of each localized orbital on each atom, `n x n_atoms`; rows sum to one.
    pub populations: DMatrix<R>,
    pub sweeps: usize,
    pub converged: bool,
    /// The localization functional at the end of the sweeps.
    pub objective: R,
    /// The singular values (descending, one per orbital, the amplitude of the orbital on the
    /// active region) of a localizer that ranks its orbitals by them (SPADE); `None` for one
    /// that does not. The partition may then cut the orbitals at a gap instead of a threshold.
    pub singular_values: Option<Vec<R>>,
}

/// A method that localizes a shell of occupied orbitals. A new method (Foster-Boys, IBO, SPADE,
/// Wannier) is another implementation of this trait.
pub trait Localizer<R: MolecularReal> {
    fn name(&self) -> &'static str;
    /// Rotate the orthonormal columns `orbitals` among themselves into localized ones.
    fn localize(&self, frame: &LocalizationFrame<R>, orbitals: &DMatrix<R>)
        -> Result<Localized<R>>;
}

/// Which atomic populations Pipek-Mezey maximizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Population {
    Mulliken,
    Lowdin,
}

impl Population {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "mulliken" => Ok(Self::Mulliken),
            "lowdin" => Ok(Self::Lowdin),
            other => Err(invalid(format!(
                "unknown population analysis {other:?} for the localization (mulliken or lowdin)"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Mulliken => "mulliken",
            Self::Lowdin => "lowdin",
        }
    }
}

/// Pipek-Mezey localization: the rotation maximizing `sum_i sum_A (q^A_ii)^p` of the atomic
/// populations of the orbitals (`p` 2 or 4), by Jacobi sweeps.
#[derive(Clone, Debug)]
pub struct PipekMezey {
    pub population: Population,
    pub exponent: usize,
    pub max_sweeps: usize,
    pub tolerance: f64,
}

impl Default for PipekMezey {
    fn default() -> Self {
        Self {
            population: Population::Lowdin,
            exponent: 2,
            max_sweeps: 200,
            tolerance: 1e-10,
        }
    }
}

impl<R: MolecularReal> Localizer<R> for PipekMezey {
    fn name(&self) -> &'static str {
        "pipek-mezey"
    }
    fn localize(
        &self,
        frame: &LocalizationFrame<R>,
        orbitals: &DMatrix<R>,
    ) -> Result<Localized<R>> {
        let (m, n) = orbitals.shape();
        if frame.atoms.len() != m {
            return Err(invalid(
                "the localization frame and the orbitals disagree on the basis size",
            ));
        }
        // `left` and `right` of the population `q^A_ij = 1/2 sum_{mu in A} (L_mi R_mj + L_mj R_mi)`:
        // the orthonormal-frame orbitals twice for Lowdin, the AO coefficients and `S C` for
        // Mulliken (`S C = S^(1/2) C'`, since `C = S^(-1/2) C'`).
        let (left, right) = match self.population {
            Population::Lowdin => (orbitals.clone(), orbitals.clone()),
            Population::Mulliken => {
                let ao = &frame.lowdin * orbitals;
                let sc = &frame.overlap * &ao;
                (ao, sc)
            }
        };
        let half = R::constant(0.5);
        let mut matrices: Vec<DMatrix<R>> = (0..frame.n_atoms)
            .map(|atom| {
                DMatrix::from_fn(n, n, |i, j| {
                    let mut q = R::ZERO;
                    for mu in (0..m).filter(|&mu| frame.atoms[mu] == atom) {
                        q += left[(mu, i)] * right[(mu, j)] + left[(mu, j)] * right[(mu, i)];
                    }
                    half * q
                })
            })
            .collect();
        let (rotation, sweeps, converged, objective) = if n <= 1 {
            (DMatrix::identity(n, n), 0, true, R::ZERO)
        } else {
            let out = mandacaru_math::localization::pipek_mezey(
                &mut matrices,
                self.exponent,
                self.max_sweeps,
                raised_tolerance::<R>(self.tolerance, 64),
            )?;
            (out.rotation, out.sweeps, out.converged, out.objective)
        };
        let localized = orbitals * &rotation;
        // After the sweeps `matrices` are rotated: their diagonals are the populations.
        let populations = DMatrix::from_fn(n, frame.n_atoms, |i, atom| matrices[atom][(i, i)]);
        Ok(Localized {
            orbitals: localized,
            populations,
            sweeps,
            converged,
            objective,
            singular_values: None,
        })
    }
}

/// SPADE (subsystem projected atomic orbital decomposition, Claudino and Mayhall 2019): the
/// occupied orbitals of one shell, in the Lowdin-orthonormal frame, are restricted to the rows
/// of the active atoms' functions, `C_A = U Sigma V^T`, and rotated by `V`. The rotated
/// orbitals come in descending singular value: the first ones live on A (`sigma` near one), the
/// last ones on B (`sigma` near zero), and `sigma^2` is the weight of each on the active region.
/// The cut between them is the partition's ([`super::partition::Selection`]).
#[derive(Clone, Debug)]
pub struct Spade {
    /// The rows of the orthonormal frame that belong to the active region.
    pub rows: Vec<bool>,
}

impl<R: MolecularReal> Localizer<R> for Spade {
    fn name(&self) -> &'static str {
        "spade"
    }
    fn localize(
        &self,
        frame: &LocalizationFrame<R>,
        orbitals: &DMatrix<R>,
    ) -> Result<Localized<R>> {
        let (m, n) = orbitals.shape();
        if frame.atoms.len() != m || self.rows.len() != m {
            return Err(invalid(
                "the localization frame, the active region and the orbitals disagree on the \
                 basis size",
            ));
        }
        // `C_A^T C_A = V Sigma^2 V^T`: the eigenvectors are the right singular vectors, the
        // eigenvalues the squared singular values (the weights of the orbitals on A).
        let mut gram = DMatrix::<R>::zeros(n, n);
        for mu in (0..m).filter(|&mu| self.rows[mu]) {
            for i in 0..n {
                for j in 0..n {
                    gram[(i, j)] += orbitals[(mu, i)] * orbitals[(mu, j)];
                }
            }
        }
        let (values, vectors) = mandacaru_math::linalg::real_eigen(gram)?;
        // Ascending eigenvalues: reverse to descending singular values.
        let order: Vec<usize> = (0..n).rev().collect();
        let rotation = DMatrix::from_fn(n, n, |i, j| vectors[(i, order[j])]);
        let singular_values: Vec<R> = order
            .iter()
            .map(|&i| {
                if values[i] > R::ZERO {
                    values[i].root()
                } else {
                    R::ZERO
                }
            })
            .collect();
        let localized = orbitals * &rotation;
        let populations = DMatrix::from_fn(n, frame.n_atoms, |i, atom| {
            (0..m)
                .filter(|&mu| frame.atoms[mu] == atom)
                .fold(R::ZERO, |sum, mu| {
                    sum + localized[(mu, i)] * localized[(mu, i)]
                })
        });
        Ok(Localized {
            orbitals: localized,
            populations,
            sweeps: 0,
            converged: true,
            objective: singular_values.iter().fold(R::ZERO, |s, v| s + *v * *v),
            singular_values: Some(singular_values),
        })
    }
}

/// The localizer named `name` with its settings (`rows`: the rows of the orthonormal frame of
/// the active region, which SPADE reads), or the refusal: a name of [`UNAVAILABLE`] says it is
/// not written yet, any other says what exists.
pub fn localizer<R: MolecularReal>(
    name: &str,
    population: Population,
    rows: &[bool],
) -> Result<Box<dyn Localizer<R>>> {
    match name {
        "pipek-mezey" => Ok(Box::new(PipekMezey {
            population,
            ..PipekMezey::default()
        })),
        "spade" => Ok(Box::new(Spade {
            rows: rows.to_vec(),
        })),
        "mlwf" => Err(mandacaru_math::Error::Unsupported(
            "the embedding localizer \"mlwf\" localizes the Bloch states of a PAW-LCAO k mesh: \
             it needs a periodic calculation with kpts (the supercell of the mesh), not a \
             molecule or a Gamma supercell"
                .into(),
        )),
        other if UNAVAILABLE.contains(&other) => Err(mandacaru_math::Error::Unsupported(format!(
            "the embedding localizer {other:?} is not available yet; the available localizers \
             are {LOCALIZERS:?}"
        ))),
        other => Err(invalid(format!(
            "unknown embedding localizer {other:?}; the available localizers are {LOCALIZERS:?}"
        ))),
    }
}
