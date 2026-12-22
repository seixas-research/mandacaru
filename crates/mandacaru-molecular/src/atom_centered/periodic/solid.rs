//! The self-consistent Kohn-Sham solution of an all-electron crystal on the atom-centered grid:
//! Bloch sums of the basis at the grid points, Hartree and nuclear potentials by the lattice
//! multipole/Ewald split, semilocal exchange-correlation at the points, and the generalized
//! Hermitian eigenproblem at every k-point.
use super::{
    bloch::{self, Bloch, Cx},
    ewald::Electrostatics,
    grid::PeriodicGrid,
    lattice::{self, Cell, KPoint},
    nonlocal,
};
use crate::atom_centered::grid::Level;
use crate::{invalid, real::MolecularReal};
use fock::Pass;
use mandacaru_basis::Basis;
use mandacaru_math::{
    linalg::eigen,
    smearing::{fermi, Smearing},
    Context, Result,
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

#[derive(Clone, Debug)]
pub struct Options {
    pub functional: String,
    pub mesh: [usize; 3],
    /// Fermi-Dirac width (Hartree); zero fills the lowest bands (an even electron count).
    pub smearing: f64,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub charge: f64,
    /// The total magnetic moment (`N_up - N_down`): a collinear spin-polarized solution with the
    /// two spin populations fixed; `None` is the spin-restricted solution.
    pub moment: Option<f64>,
    /// The reach of the rVV10 pair sum over the lattice images (Bohr; the kernel is switched off
    /// over its last two).
    pub nonlocal_reach: f64,
    /// Use the space group of the crystal: the grid is invariant under it, the density is averaged
    /// over its operations, and the Hartree potential and its adjoint are evaluated at the
    /// irreducible points only. The solution is the symmetric one (a spin-polarized state that
    /// would break the group is kept symmetric); a start moment that differs between atoms of an
    /// orbit, or a hybrid functional, runs on the full set of points.
    pub symmetry: bool,
    /// The distance (Bohr) within which an operation must map every atom onto an atom.
    pub symmetry_tolerance: f64,
    /// The initial magnetic moment of each atom: unequal starts bias the first iterations of the
    /// two spin channels toward them (an antiferromagnetic start); the populations stay those of
    /// `moment`.
    pub starts: Vec<f64>,
    /// A collinear spin-polarized solution whose two spin populations are free: the spin channels
    /// share one Fermi level (needs a smearing width) and the moment is the self-consistent one.
    /// Ignored when `moment` fixes it.
    pub free_moment: bool,
    /// The axes of the mesh shifted by half a spacing (an even Monkhorst-Pack mesh).
    pub shifted: [bool; 3],
}

impl Default for Options {
    fn default() -> Self {
        Self {
            functional: "lda".into(),
            mesh: [1, 1, 1],
            smearing: 0.,
            tolerance: 1e-8,
            max_iterations: 60,
            charge: 0.,
            moment: None,
            nonlocal_reach: nonlocal::REACH,
            symmetry: false,
            symmetry_tolerance: 1e-6,
            starts: vec![],
            free_moment: false,
            shifted: [false; 3],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Output {
    /// The total energy (the free energy when smeared).
    pub energy: f64,
    pub kinetic: f64,
    pub electron_nuclear: f64,
    pub hartree: f64,
    pub exchange_correlation: f64,
    pub nuclear_repulsion: f64,
    pub entropy_term: f64,
    /// The exact-exchange energy of a hybrid functional (Hartree), isolated-hole term included.
    pub exact_exchange: f64,
    /// The density integrated on the grid: the electron count the quadrature sees.
    pub grid_electrons: f64,
    /// The partial charge of each atom of the cell: its nuclear charge minus the density integrated
    /// over its cell of Becke's partition with the atomic-size adjustment (`solid/charges.rs`).
    pub atomic_charges: Vec<f64>,
    /// The Mulliken charge of each atom: nuclear charge minus the gross population of its basis
    /// functions, summed over the k-points and spins.
    pub mulliken_charges: Vec<f64>,
    /// The Mulliken spin population (up minus down gross electrons) of each atom (empty unless two spin channels).
    pub mulliken_spin: Vec<f64>,
    /// The total magnetic moment `N_up - N_down` of the occupations (0 for a restricted state).
    pub magnetic_moment: f64,
    pub fermi: f64,
    pub iterations: usize,
    /// The operations of the space group the solution used (1: the full set of points).
    pub symmetry_operations: usize,
    pub converged: bool,
    /// The eigenvalues of every k-point (Hartree).
    pub eigenvalues: Vec<Vec<f64>>,
    pub kpoints: Vec<([f64; 3], f64)>,
    /// The scaled-ZORA levels and total-energy correction of a scalar-relativistic basis.
    pub scaled_zora: Option<ScaledZora>,
}

/// The scaled-ZORA correction of a converged crystal state (Hartree): the levels
/// `eps / (1 + S)` per k-point block and the first-order energy `-sum w f eps S / (1 + S)`, with
/// `S = int k^2 / (4 c^2) |grad psi|^2`. The forces and the stress follow the unscaled energy.
#[derive(Clone, Debug)]
pub struct ScaledZora {
    pub eigenvalues: Vec<Vec<f64>>,
    pub correction: f64,
}

/// The converged orbitals, occupations and point fields of a solution.
#[derive(Clone)]
pub struct State<R: MolecularReal> {
    pub coefficients: Vec<Matrix<R>>,
    pub occupations: Vec<Vec<R>>,
    pub eigenvalues: Vec<Vec<R>>,
    /// The (symmetrized) Hartree potential at the points.
    pub hartree: Vec<R>,
    pub scalar: Vec<Vec<R>>,
    pub vector: Vec<[Vec<R>; 3]>,
    /// `dE/d tau` per channel at the points (empty unless the functional is a meta-GGA).
    pub tau_slope: Vec<Vec<R>>,
    pub energy_density: Vec<R>,
    pub channels: usize,
    pub adjoint_density: Vec<R>,
    /// The gradient of the total density at the points (empty unless the functional has the
    /// rVV10 pair term) and the parameter of that term.
    pub total_gradient: Vec<Vec<R>>,
    pub nonlocal_b: Option<f64>,
    pub nonlocal_reach: f64,
    /// The exact-exchange fraction of a hybrid functional (zero for a semilocal one).
    pub exchange_fraction: f64,
    /// The range separation of a screened hybrid (zero: the Coulomb kernel).
    pub exchange_omega: f64,
    /// The spin degeneracy of the occupations (2 for one spin-restricted channel, else 1).
    pub degeneracy: f64,
}

pub struct Solid<R: MolecularReal> {
    pub grid: PeriodicGrid,
    pub numbers: Vec<u8>,
    /// The atom each basis function sits on.
    function_atom: Vec<usize>,
    /// The nuclear charge of each atom (zero for a ghost atom).
    pub charges: Vec<f64>,
    pub kpoints: Vec<KPoint>,
    pub(super) weight: Vec<R>,
    pub(super) bloch: Vec<Bloch<R>>,
    /// The atomic ZORA kernel at the points (empty: nonrelativistic).
    pub(super) kernel: Vec<R>,
    pub(super) es: Electrostatics<R>,
    /// The short-range electrostatics of a range-separated hybrid, built when one is solved.
    pub(super) screened: std::sync::OnceLock<Electrostatics<R>>,
    overlap: Vec<Matrix<R>>,
    kinetic: Vec<Matrix<R>>,
    nuclear: Vec<Matrix<R>>,
    /// The space group the grid is invariant under, with the images of the points (None: the
    /// plain grid).
    pub(super) sym: Option<super::grid::Symmetric>,
    /// The context the lazily built atomic sizes of the charge partition are solved in.
    ctx: Context,
    /// The size of each cell atom for the charge partition (built at first use).
    radii: std::sync::OnceLock<Vec<f64>>,
}

mod bands;
mod charges;
mod embedding;
pub use embedding::EmbeddingReport;
mod field;
mod fock;
mod model;
mod variational;

fn hermitian<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    (a + a.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO))
}

/// Real orbitals at the Gamma point: each band gets the phase that makes its largest component
/// real, so a pair density is real unless a degenerate set mixes complex combinations.
fn real_phase<R: MolecularReal>(orbitals: &mut Matrix<R>) {
    for mut column in orbitals.column_iter_mut() {
        let largest = column
            .iter()
            .copied()
            .fold(Complex::new(R::ZERO, R::ZERO), |a, z| {
                if z.norm_sqr() > a.norm_sqr() * R::constant(1.0001) {
                    z
                } else {
                    a
                }
            });
        let norm = largest.norm_sqr().root();
        if norm > R::ZERO {
            let phase = largest.conj() * Complex::new(R::ONE / norm, R::ZERO);
            for z in column.iter_mut() {
                *z *= phase;
            }
        }
    }
}

fn flatten<R: MolecularReal>(a: &Matrix<R>) -> Vec<R> {
    a.iter().flat_map(|z| [z.re, z.im]).collect()
}

impl<R: MolecularReal> Solid<R> {
    pub fn new(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        numbers: &[u8],
        positions: &[[f64; 3]],
        levels: &[Level],
        mesh: [usize; 3],
    ) -> Result<Self> {
        let charges: Vec<f64> = numbers.iter().map(|&z| f64::from(z)).collect();
        Self::with_charges(
            ctx,
            basis,
            cell,
            (numbers, &charges),
            positions,
            levels,
            mesh,
        )
    }

    /// [`Self::new`] with the nuclear charge of each atom given (zero for a ghost atom).
    pub fn with_charges(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        (numbers, charges): (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        mesh: [usize; 3],
    ) -> Result<Self> {
        Self::with_kpoints(
            ctx,
            basis,
            cell,
            (numbers, charges),
            positions,
            levels,
            lattice::mesh(mesh)?,
        )
    }

    /// [`Self::with_charges`] on the k-points given (a shifted mesh, for instance).
    pub fn with_kpoints(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        labels: (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
    ) -> Result<Self> {
        Self::with_symmetry(ctx, basis, cell, labels, positions, levels, kpoints, None)
    }

    /// [`Self::with_kpoints`] on the grid invariant under the space group of the crystal when
    /// `symmetry` gives a tolerance (Bohr). The group is the lattice operations that map every atom
    /// onto an atom with the same species, charge, basis and grid level within the tolerance, keep
    /// the k list invariant and map the angular rule onto itself; the identity alone gives the
    /// plain grid (and the same numbers as without the group). The positions of the atoms of an
    /// orbit are replaced by the exact images of the first one (a change below the tolerance).
    #[allow(clippy::too_many_arguments)]
    pub fn with_symmetry(
        ctx: &Context,
        basis: &Basis,
        cell: &Cell,
        (numbers, charges): (&[u8], &[f64]),
        positions: &[[f64; 3]],
        levels: &[Level],
        kpoints: Vec<lattice::KPoint>,
        symmetry: Option<f64>,
    ) -> Result<Self> {
        let (grid, sym) = match symmetry {
            None => (PeriodicGrid::new(cell, numbers, positions, levels)?, None),
            Some(tolerance) => {
                let signature: Vec<Vec<(usize, i32)>> = (0..positions.len())
                    .map(|a| {
                        basis
                            .orbitals
                            .iter()
                            .filter(|o| o.atom == a)
                            .map(|o| (o.l, o.m))
                            .collect()
                    })
                    .collect();
                let same = |i: usize, j: usize| {
                    numbers[i] == numbers[j]
                        && charges[i] == charges[j]
                        && levels[i] == levels[j]
                        && signature[i] == signature[j]
                };
                let (grid, sym) = PeriodicGrid::symmetric(
                    cell, numbers, positions, levels, &same, &kpoints, tolerance,
                )?;
                (grid, sym.map(|(table, _)| table))
            }
        };
        let bloch = bloch::build::<R>(ctx, basis, &grid, &kpoints)?;
        let lmax = levels.iter().map(|l| l.lmax).max().unwrap_or(0);
        let es = match &sym {
            Some(table) => Electrostatics::<R>::new_symmetric(&grid, lmax, charges, table)?,
            None => Electrostatics::<R>::new(&grid, lmax, charges)?,
        };
        let weight: Vec<R> = grid.weight.iter().map(|&w| R::constant(w)).collect();
        let ones = vec![R::ONE; grid.len()];
        let mut overlap = vec![];
        let mut kinetic = vec![];
        let mut nuclear = vec![];
        let weighted =
            |f: &[R]| -> Vec<R> { f.iter().zip(&weight).map(|(f, w)| *f * *w).collect() };
        let w_one = weighted(&ones);
        let w_nuc = weighted(&es.nuclear);
        let kernel: Vec<R> = bloch::zora_kernel(basis, &grid)
            .into_iter()
            .map(R::constant)
            .collect();
        let w_kin = if kernel.is_empty() {
            w_one.clone()
        } else {
            weighted(&kernel)
        };
        let half = Complex::new(R::constant(0.5), R::ZERO);
        for b in &bloch {
            overlap.push(hermitian(&Cx::cross(&b.value, &b.value, &w_one)));
            let mut t = Matrix::<R>::zeros(basis.orbitals.len(), basis.orbitals.len());
            for c in 0..3 {
                t += Cx::cross(&b.gradient[c], &b.gradient[c], &w_kin);
            }
            kinetic.push(hermitian(&t.map(|z| z * half)));
            nuclear.push(hermitian(&Cx::cross(&b.value, &b.value, &w_nuc)));
        }
        Ok(Self {
            grid,
            numbers: numbers.to_vec(),
            function_atom: basis.orbitals.iter().map(|o| o.atom).collect(),
            charges: charges.to_vec(),
            kpoints,
            weight,
            bloch,
            kernel,
            es,
            screened: std::sync::OnceLock::new(),
            overlap,
            kinetic,
            nuclear,
            sym,
            ctx: ctx.clone(),
            radii: std::sync::OnceLock::new(),
        })
    }
    /// The operations of the space group the grid is invariant under (1: the plain grid).
    pub fn symmetry_operations(&self) -> usize {
        self.sym.as_ref().map_or(1, |s| s.len())
    }

    /// The group a Fock build averages over: the grid's when the option asks for it, the
    /// functional is semilocal and every atom of an orbit starts with the same moment.
    pub(super) fn active_symmetry(
        &self,
        options: &Options,
        exact: f64,
    ) -> Option<&super::grid::Symmetric> {
        let sym = self.sym.as_ref()?;
        let uniform = sym.atom.iter().all(|partner| {
            options.starts.is_empty()
                || partner
                    .iter()
                    .enumerate()
                    .all(|(a, &b)| options.starts.get(a) == options.starts.get(b as usize))
        });
        (options.symmetry && exact == 0. && uniform).then_some(sym)
    }
    /// The Hartree map of a density at the points and its adjoint (for the self-adjointness test).
    pub fn hartree_pair(&self, rho: &[R]) -> Result<(Vec<R>, Vec<R>)> {
        Ok((
            self.es.hartree(&self.grid, rho)?,
            self.es.hartree_adjoint(&self.grid, rho)?,
        ))
    }
    /// The images of the points under the space group of the grid (None on the plain grid).
    pub fn symmetry_table(&self) -> Option<&super::grid::Symmetric> {
        self.sym.as_ref()
    }
    /// [`Self::hartree_pair`] of a density invariant under the grid's space group, evaluated at
    /// the irreducible points (None on the plain grid).
    pub fn hartree_pair_symmetric(&self, rho: &[R]) -> Result<Option<(Vec<R>, Vec<R>)>> {
        let Some(sym) = &self.sym else {
            return Ok(None);
        };
        Ok(Some((
            self.es.hartree_sym(&self.grid, sym, rho)?,
            self.es.hartree_adjoint_sym(&self.grid, sym, rho)?,
        )))
    }
    pub fn m(&self) -> usize {
        self.overlap[0].nrows()
    }
    /// The overlap, kinetic and nuclear matrices of k-point `ik`.
    pub fn one_body(&self, ik: usize) -> (&Matrix<R>, &Matrix<R>, &Matrix<R>) {
        (&self.overlap[ik], &self.kinetic[ik], &self.nuclear[ik])
    }

    fn orthogonalizer(&self, ik: usize) -> Result<Matrix<R>> {
        let (values, vectors) = eigen(self.overlap[ik].clone())?;
        if values[0] <= R::OVERLAP_FLOOR {
            return Err(invalid(format!(
                "the periodic basis is linearly dependent (overlap eigenvalue {:e})",
                values[0].report()
            )));
        }
        let m = values.len();
        let scaled = Matrix::<R>::from_fn(m, m, |i, j| {
            vectors[(i, j)] * Complex::new(R::ONE / values[j].root(), R::ZERO)
        });
        Ok(scaled * vectors.adjoint())
    }

    /// The electron count.
    pub fn electrons(&self, charge: f64) -> f64 {
        self.charges.iter().sum::<f64>() - charge
    }

    pub fn solve(&self, options: &Options) -> Result<Output> {
        Ok(self.solve_state(options)?.0)
    }

    /// The solution with the state the derivatives need.
    pub fn solve_state(&self, options: &Options) -> Result<(Output, State<R>)> {
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let definition = mandacaru_models::functional(&options.functional)?;
        if definition.double_hybrid.is_some() {
            return Err(invalid(
                "the periodic NAO-AE engine has no second-order (MP2) correlation: a double-hybrid functional is not built for a crystal",
            ));
        }
        let nonlocal_b = definition.nonlocal_b;
        let mut omega = 0.;
        let exact = match definition.screened_exchange {
            None => 0.,
            Some((range, fraction)) => {
                omega = range;
                if omega > 0. && self.screened.get().is_none() {
                    let kernel = Electrostatics::<R>::screened(&self.grid, self.es.lmax, omega)?;
                    let _ = self.screened.set(kernel);
                }
                if nk != 1 {
                    return Err(invalid(
                        "the periodic NAO-AE engine builds the exact exchange of one k-point (the mesh 1x1x1) only",
                    ));
                }
                fraction
            }
        };
        let meta = definition.semilocal.meta();
        let electrons = self.electrons(options.charge);
        let smeared = options.smearing > 0.;
        let free = options.free_moment && options.moment.is_none();
        if free && options.smearing <= 0. {
            return Err(invalid("a free magnetic moment needs a smearing width"));
        }
        let channels = if options.moment.is_some() || free {
            2
        } else {
            1
        };
        let degeneracy = if channels == 2 { 1. } else { 2. };
        let populations: Vec<f64> = match options.moment {
            None if free => vec![electrons / 2.; 2],
            None => vec![electrons],
            Some(m) => vec![(electrons + m) / 2., (electrons - m) / 2.],
        };
        if populations.iter().any(|&p| p < -1e-9) {
            return Err(invalid("the magnetic moment exceeds the electron count"));
        }
        if !smeared
            && populations
                .iter()
                .any(|&p| ((p / degeneracy) - (p / degeneracy).round()).abs() > 1e-6)
        {
            return Err(invalid(
                "this electron count needs a smearing width (or a magnetic moment that fills whole bands)",
            ));
        }
        let blocks = channels * nk;
        let x: Vec<Matrix<R>> = (0..nk)
            .map(|k| self.orthogonalizer(k))
            .collect::<Result<_>>()?;
        let nk_of = |b: usize| b % nk;
        let half = R::constant(0.5);
        // A free moment with no (or all-zero) starts is biased toward spin up in the first iterations.
        let starts: Vec<f64> = if free && options.starts.iter().all(|v| v.abs() < 1e-12) {
            vec![1.; self.numbers.len()]
        } else {
            options.starts.clone()
        };
        let biased = channels == 2
            && starts.len() == self.numbers.len()
            && (free || starts.iter().any(|v| (v - starts[0]).abs() > 1e-12))
            && starts.iter().any(|v| v.abs() > 1e-12);
        let w_one = vec![R::ONE; n];
        let _ = w_one;
        let mut coefficients: Vec<Matrix<R>> = vec![];
        let mut occupations: Vec<Vec<R>> = vec![];
        let mut eigenvalues: Vec<Vec<R>> = vec![];
        let mut mu;
        let mut mus = vec![R::ZERO; channels];
        // The core Hamiltonian is the first Fock matrix.
        let mut fock: Vec<Matrix<R>> = (0..blocks)
            .map(|b| hermitian(&(&self.kinetic[nk_of(b)] + &self.nuclear[nk_of(b)])))
            .collect();
        let mut captured: Option<State<R>> = None;
        let mut previous: Option<Vec<Matrix<R>>> = None;
        let mut history: Vec<(Vec<R>, Vec<R>)> = vec![];
        let mut energy_old = R::ZERO;
        let mut out = Output {
            energy: 0.,
            kinetic: 0.,
            electron_nuclear: 0.,
            hartree: 0.,
            exchange_correlation: 0.,
            nuclear_repulsion: self.es.nuclear_repulsion,
            entropy_term: 0.,
            exact_exchange: 0.,
            grid_electrons: 0.,
            atomic_charges: vec![],
            mulliken_charges: vec![],
            mulliken_spin: vec![],
            magnetic_moment: 0.,
            fermi: 0.,
            iterations: 0,
            symmetry_operations: 1,
            converged: false,
            eigenvalues: vec![],
            kpoints: self
                .kpoints
                .iter()
                .map(|k| (k.fraction, k.weight))
                .collect(),
            scaled_zora: None,
        };
        out.symmetry_operations = self.active_symmetry(options, exact).map_or(1, |s| s.len());
        for iteration in 0..options.max_iterations {
            // Diagonalize.
            let damped: Vec<Matrix<R>> = match (&previous, iteration) {
                (Some(p), 1..=2) => fock
                    .iter()
                    .zip(p)
                    .map(|(f, p)| (f + p).map(|z| z * Complex::new(half, R::ZERO)))
                    .collect(),
                _ => fock.clone(),
            };
            let mut damped = damped;
            if biased && iteration < 3 {
                let scale = starts.iter().fold(0., |a: f64, v| a.max(v.abs()));
                for (b, f) in damped.iter_mut().enumerate() {
                    let s = &self.overlap[nk_of(b)];
                    let sign = if b / nk == 0 { -1. } else { 1. };
                    for i in 0..m {
                        for j in 0..m {
                            let weight = 0.5
                                * (starts[self.function_atom[i]] + starts[self.function_atom[j]])
                                / scale;
                            f[(i, j)] += s[(i, j)]
                                * Complex::new(R::constant(sign * 0.05 * weight), R::ZERO);
                        }
                    }
                }
            }
            coefficients.clear();
            eigenvalues.clear();
            for b in 0..blocks {
                let k = nk_of(b);
                let transformed = hermitian(&(x[k].adjoint() * &damped[b] * &x[k]));
                let (values, vectors) = eigen(transformed)?;
                let mut orbitals = &x[k] * vectors;
                if exact > 0. {
                    real_phase(&mut orbitals);
                }
                coefficients.push(orbitals);
                eigenvalues.push(values);
            }
            // Occupations (including the spin degeneracy).
            let weights: Vec<R> = self.kpoints.iter().map(|k| R::constant(k.weight)).collect();
            occupations.clear();
            for c in 0..channels {
                let own = &eigenvalues[c * nk..(c + 1) * nk];
                if smeared {
                    mus[c] = if free {
                        let both: Vec<R> = weights.iter().chain(weights.iter()).copied().collect();
                        fermi(
                            &eigenvalues[..2 * nk],
                            &both,
                            R::constant(electrons),
                            Smearing::FermiDirac,
                            R::constant(options.smearing),
                            R::constant(degeneracy),
                        )?
                    } else {
                        fermi(
                            own,
                            &weights,
                            R::constant(populations[c]),
                            Smearing::FermiDirac,
                            R::constant(options.smearing),
                            R::constant(degeneracy),
                        )?
                    };
                    for e in own {
                        occupations.push(
                            e.iter()
                                .map(|&v| {
                                    R::constant(degeneracy)
                                        * Smearing::FermiDirac.occupation(
                                            (v - mus[c]) / R::constant(options.smearing),
                                        )
                                })
                                .collect(),
                        );
                    }
                } else {
                    let filled = (populations[c] / degeneracy).round() as usize;
                    if filled > m {
                        return Err(invalid("the basis has fewer functions than occupied bands"));
                    }
                    for e in own {
                        occupations.push(
                            (0..e.len())
                                .map(|i| {
                                    if i < filled {
                                        R::constant(degeneracy)
                                    } else {
                                        R::ZERO
                                    }
                                })
                                .collect(),
                        );
                    }
                    if filled > 0 {
                        mus[c] = own.iter().map(|e| e[filled - 1]).fold(own[0][0], |a, b| {
                            if b > a {
                                b
                            } else {
                                a
                            }
                        });
                    }
                }
            }
            mu = mus[0];
            let Pass {
                next,
                rho,
                v_h,
                scalar,
                vector,
                tau_slope,
                eps,
                total_gradient,
                e_h,
                e_xc,
                e_exact,
                e_kin,
                e_en,
                grid_electrons,
            } = self.fock_pass(
                options,
                (exact, omega),
                &coefficients,
                &occupations,
                (channels, degeneracy),
            )?;
            out.grid_electrons = grid_electrons;
            out.atomic_charges = self.becke_charges(&rho)?;
            out.magnetic_moment = 0.;
            if channels == 2 {
                for (b, row) in occupations.iter().enumerate() {
                    let sign = if b / nk == 0 { 1. } else { -1. };
                    out.magnetic_moment +=
                        sign * (weights[nk_of(b)] * row.iter().copied().sum::<R>()).report();
                }
            }
            out.mulliken_charges = self.charges.clone();
            out.mulliken_spin = vec![];
            for (b, c) in coefficients.iter().enumerate() {
                let k = nk_of(b);
                let sc = &self.overlap[k] * c;
                for (n, occupation) in occupations[b].iter().enumerate() {
                    let f = *occupation * weights[k];
                    for (mu, atom) in self.function_atom.iter().enumerate() {
                        let gross = (c[(mu, n)].conj() * sc[(mu, n)]).re;
                        out.mulliken_charges[*atom] -= (f * gross).report();
                        if channels == 2 {
                            if out.mulliken_spin.is_empty() {
                                out.mulliken_spin = vec![0.; self.charges.len()];
                            }
                            let sign = if b / nk == 0 { 1. } else { -1. };
                            out.mulliken_spin[*atom] += sign * (f * gross).report();
                        }
                    }
                }
            }
            let mut entropy = R::ZERO;
            if smeared {
                for b in 0..blocks {
                    let wk = R::constant(self.kpoints[nk_of(b)].weight);
                    for v in &eigenvalues[b] {
                        let s = Smearing::FermiDirac
                            .entropy((*v - mus[b / nk]) / R::constant(options.smearing));
                        entropy += wk * R::constant(degeneracy) * s;
                    }
                }
                entropy *= R::constant(options.smearing);
            }
            let total =
                e_kin + e_en + e_h + e_xc + e_exact + R::constant(self.es.nuclear_repulsion)
                    - entropy;
            out.energy = total.report();
            out.exact_exchange = e_exact.report();
            out.kinetic = e_kin.report();
            out.electron_nuclear = e_en.report();
            out.hartree = e_h.report();
            out.exchange_correlation = e_xc.report();
            out.entropy_term = entropy.report();
            out.fermi = mu.report();
            out.iterations = iteration + 1;
            captured = Some(State {
                coefficients: coefficients.clone(),
                occupations: occupations.clone(),
                eigenvalues: eigenvalues.clone(),
                hartree: v_h.clone(),
                scalar: scalar.clone(),
                vector: vector.clone(),
                tau_slope: if meta { tau_slope.clone() } else { vec![] },
                energy_density: eps.clone(),
                channels,
                adjoint_density: rho.clone(),
                total_gradient,
                nonlocal_b,
                nonlocal_reach: options.nonlocal_reach,
                exchange_fraction: exact,
                exchange_omega: omega,
                degeneracy,
            });
            // Convergence: the commutator error and the energy change.
            let mut error = vec![];
            let mut size = R::ZERO;
            for b in 0..blocks {
                let k = nk_of(b);
                let c = DMatrix::from_fn(m, m, |a, i| coefficients[b][(a, i)]);
                let occupied = DMatrix::from_fn(m, m, |i, j| {
                    if i == j {
                        Complex::new(occupations[b][i], R::ZERO)
                    } else {
                        Complex::new(R::ZERO, R::ZERO)
                    }
                });
                let d = &c * occupied * c.adjoint();
                let commutator =
                    &next[b] * &d * &self.overlap[k] - &self.overlap[k] * &d * &next[b];
                let e = x[k].adjoint() * commutator * &x[k];
                size += e.iter().map(|z| z.re * z.re + z.im * z.im).sum::<R>();
                error.extend(flatten(&e));
            }
            let size = size.root();
            let change = (total - energy_old).mag();
            energy_old = total;
            if size.report() < options.tolerance.sqrt() * 1e-1
                && change.report() < options.tolerance
            {
                out.converged = true;
                // The orbitals of the state the forces read are the eigenvectors of the Fock matrix
                // of the converged density (the loop's own come from its damped or extrapolated
                // Fock matrix, which the commutator cannot tell apart when every band is filled:
                // the density matrix is then the inverse overlap and commutes with any Fock matrix).
                if let Some(state) = captured.as_mut() {
                    for b in 0..blocks {
                        let k = nk_of(b);
                        let transformed = hermitian(&(x[k].adjoint() * &next[b] * &x[k]));
                        let (values, vectors) = eigen(transformed)?;
                        state.coefficients[b] = &x[k] * vectors;
                        if exact > 0. {
                            real_phase(&mut state.coefficients[b]);
                        }
                        state.eigenvalues[b] = values;
                    }
                }
                break;
            }
            // Pulay extrapolation of the Fock matrices.
            previous = Some(fock.clone());
            history.push((next.iter().flat_map(flatten).collect(), error));
            if history.len() > 8 {
                history.remove(0);
            }
            let count = history.len();
            let weights = if count > 1 && iteration >= 2 {
                let mut gram = DMatrix::<R>::zeros(count + 1, count + 1);
                for i in 0..count {
                    for j in 0..count {
                        gram[(i, j)] = history[i]
                            .1
                            .iter()
                            .zip(&history[j].1)
                            .map(|(a, b)| *a * *b)
                            .sum();
                    }
                    gram[(i, count)] = -R::ONE;
                    gram[(count, i)] = -R::ONE;
                }
                let mut rhs = DVector::<R>::zeros(count + 1);
                rhs[count] = -R::ONE;
                gram.lu()
                    .solve(&rhs)
                    .map(|s| s.iter().take(count).copied().collect::<Vec<R>>())
            } else {
                None
            };
            fock = match weights {
                Some(w) if w.iter().all(|v| v.is_finite_value()) => {
                    let mut mixed = vec![R::ZERO; history[0].0.len()];
                    for (wi, (f, _)) in w.iter().zip(&history) {
                        for (a, b) in mixed.iter_mut().zip(f) {
                            *a += *wi * *b;
                        }
                    }
                    let mut it = mixed.chunks(2 * m * m);
                    (0..blocks)
                        .map(|_| {
                            let chunk = it.next().unwrap_or(&[]);
                            Matrix::<R>::from_fn(m, m, |i, j| {
                                let p = 2 * (j * m + i);
                                Complex::new(chunk[p], chunk[p + 1])
                            })
                        })
                        .collect()
                }
                _ => next,
            };
        }
        let state = captured.ok_or_else(|| invalid("the SCF ran no iteration"))?;
        // The levels of a converged state are those of the Fock matrix of its density (the loop's
        // own come from the extrapolated matrix, whose empty bands are not constrained).
        let levels = if out.converged {
            &state.eigenvalues
        } else {
            &eigenvalues
        };
        out.eigenvalues = levels
            .iter()
            .map(|e| e.iter().map(|v| v.report()).collect())
            .collect();
        out.scaled_zora = self.scaled_zora(&state);
        Ok((out, state))
    }

    /// The scaled-ZORA levels and energy correction of a converged state (`None` for a
    /// nonrelativistic basis): the operator `1/2 int k^2/(4 c^2) grad phi_a* . grad phi_b` of
    /// every k-point is built like the kinetic matrix.
    pub fn scaled_zora(&self, state: &State<R>) -> Option<ScaledZora> {
        if self.kernel.is_empty() {
            return None;
        }
        let nk = self.kpoints.len();
        let scale = R::constant(1. / mandacaru_basis::TWO_C2);
        let w_sq: Vec<R> = self
            .kernel
            .iter()
            .zip(&self.weight)
            .map(|(k, w)| *k * *k * scale * *w)
            .collect();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut operator = Vec::with_capacity(nk);
        for b in &self.bloch {
            let mut t = Matrix::<R>::zeros(self.m(), self.m());
            for c in 0..3 {
                t += Cx::cross(&b.gradient[c], &b.gradient[c], &w_sq);
            }
            operator.push(hermitian(&t.map(|z| z * half)));
        }
        let mut correction = R::ZERO;
        let mut levels = vec![];
        for (b, values) in state.eigenvalues.iter().enumerate() {
            let k = b % nk;
            let weight = R::constant(self.kpoints[k].weight);
            let mut shifted = Vec::with_capacity(values.len());
            for (i, e) in values.iter().enumerate() {
                let c = state.coefficients[b].column(i);
                let x = (c.adjoint() * &operator[k] * c)[(0, 0)].re;
                shifted.push((*e / (R::ONE + x)).report());
                correction -= weight * state.occupations[b][i] * *e * x / (R::ONE + x);
            }
            levels.push(shifted);
        }
        Some(ScaledZora {
            eigenvalues: levels,
            correction: correction.report(),
        })
    }
}
