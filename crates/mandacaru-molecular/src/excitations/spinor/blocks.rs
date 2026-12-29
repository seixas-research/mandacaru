//! The spinor response applied by double-group irrep. The canonical spinors are turned, inside
//! their degenerate clusters, into eigenvectors of the generators of the Abelian double subgroup
//! of the molecule ([`crate::spinor_irreps::double_generators`]). A transition `i -> a` then
//! carries the single-valued irrep `conj(chi_i) chi_a` (real characters: the turn by `2 pi`
//! cancels between the two spinors), the operator commutes with the group and is block diagonal in
//! that irrep, and one application carries one slice of every irrep at once, which takes the
//! number of applications from the whole dimension (or the number of trial vectors) to the largest
//! block. The amplitudes are turned back into the reference's canonical spinors before anything
//! reads them, so the roots and every property are those of the whole operator.
use super::Spinor;
use crate::excitations::{
    packed::{leakage_limit, PACK_CLEAN, PACK_DROP},
    Operator, Spin,
};
use crate::periodic::symmetry::symmetrize_degenerate_blocks;
use crate::real::MolecularReal;
use crate::spinor_irreps::{double_generators, DoubleGenerators};
use crate::MolecularIntegrals;
use mandacaru_math::{raised_tolerance, Result};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// A response operator on real columns `(Re k, Im k)` of complex amplitudes `k_ia` over spinor
/// pairs, which a turn of the spinors inside their degenerate levels carries into itself.
pub(in crate::excitations) trait Turnable<R: MolecularReal>:
    Operator<R>
{
    /// The complex amplitudes of a column (the column holds twice as many reals).
    fn complex_len(&self) -> usize;
    /// `A + B` (`plus`), `A - B` (`minus`) or `A` (both) on the columns of `block`.
    fn part_on(&self, block: &DMatrix<R>, plus: bool, minus: bool) -> Result<DMatrix<R>>;
    /// The column of `left K right` for the amplitude matrix `K` of `column`.
    fn rotate(&self, column: &[R], left: &Matrix<R>, right: &Matrix<R>) -> Vec<R>;
    /// Directions the start needs besides the lowest differences of every irrep (none by
    /// default).
    fn partners(&self, _units: &DMatrix<R>) -> Option<DMatrix<R>> {
        None
    }
}

impl<R: MolecularReal> Turnable<R> for Spinor<'_, R> {
    fn complex_len(&self) -> usize {
        self.o * self.v
    }
    fn part_on(&self, block: &DMatrix<R>, plus: bool, minus: bool) -> Result<DMatrix<R>> {
        self.paired(block, plus, minus)
    }
    fn rotate(&self, column: &[R], left: &Matrix<R>, right: &Matrix<R>) -> Vec<R> {
        let k = left * self.amplitudes(column) * right;
        self.column(&k)
    }
    fn partners(&self, units: &DMatrix<R>) -> Option<DMatrix<R>> {
        Some(self.spin_partners(units))
    }
}

/// The turn of the spinors and the irrep of every transition.
pub(in crate::excitations) struct Blocked<'o, R: MolecularReal, W: Turnable<R>> {
    whole: &'o W,
    /// `K = canonical.0 K' canonical.1` of the amplitudes `K'` in the turned spinors.
    to_canonical: (Matrix<R>, Matrix<R>),
    to_turned: (Matrix<R>, Matrix<R>),
    /// The irrep of every complex amplitude (`i * v + a`).
    irrep: Vec<usize>,
    /// The irreps that hold transitions, ascending, each with its real amplitudes.
    groups: Vec<(usize, Vec<usize>)>,
    /// The largest relative coupling between two irreps measured on the operator.
    pub(in crate::excitations) leakage: R,
}

/// The turn `T` of the spinors `canonical` (levels `values`, equal within a cluster) into
/// eigenvectors of the generators, and the sign bits of each, or the reason there is none.
fn frame<R: MolecularReal>(
    canonical: &Matrix<R>,
    values: &[f64],
    generators: &DoubleGenerators<R>,
) -> Result<std::result::Result<(Matrix<R>, Vec<usize>), String>> {
    let count = canonical.ncols();
    let tolerance = raised_tolerance::<R>(1e-6, 1 << 10);
    let matrices: Vec<Matrix<R>> = generators
        .lifts
        .iter()
        .map(|u| canonical.adjoint() * u * canonical)
        .collect();
    let mut turned = canonical.clone();
    symmetrize_degenerate_blocks(values, None, &mut turned, &matrices)?;
    let turn = canonical.adjoint() * &turned;
    let mut signs = vec![0usize; count];
    for (g, matrix) in matrices.iter().enumerate() {
        let rotated = turn.adjoint() * matrix * &turn;
        for p in 0..count {
            let off: R = (0..count)
                .filter(|&q| q != p)
                .map(|q| rotated[(q, p)].norm_sqr())
                .sum();
            let eigenvalue = rotated[(p, p)];
            let (value, other) = if generators.double_valued[g] {
                (eigenvalue.im, eigenvalue.re)
            } else {
                (eigenvalue.re, eigenvalue.im)
            };
            if off.sqrt() > tolerance
                || other.mag() > tolerance
                || (value.mag() - R::ONE).mag() > tolerance
            {
                return Ok(Err(
                    "the canonical spinors are no eigenvectors of the generators of the double \
                     group (a broken symmetry)"
                        .into(),
                ));
            }
            if value < R::ZERO {
                signs[p] |= 1 << g;
            }
        }
    }
    Ok(Ok((turn, signs)))
}

/// The levels `energies` with each cluster of a degenerate level (and of equal `occupations`)
/// set equal, to the rounding of the type (1e-8 in float64, the splitting of a converged state in
/// float32). The amplitudes are turned back, so a turn inside a near-degenerate cluster leaves
/// the operator exact.
fn clusters<R: MolecularReal>(energies: &[R], occupations: &[R]) -> Vec<f64> {
    let mut values: Vec<f64> = energies.iter().map(|e| e.report()).collect();
    let same = raised_tolerance::<R>(1e-8, 1 << 10).report();
    for p in 1..values.len() {
        let filled = occupations.is_empty()
            || (occupations[p] - occupations[p - 1]).mag() <= raised_tolerance::<R>(1e-8, 1 << 10);
        if filled && (values[p] - values[p - 1]).abs() <= same {
            values[p] = values[p - 1];
        }
    }
    values
}

impl<'o, 'a, R: MolecularReal> Blocked<'o, R, Spinor<'a, R>> {
    /// The blocks of `whole`, or the reason it has none. The coupling between the irreps is
    /// measured on the parts `parts` (`A + B`, `A - B` or both) of the operator, and a coupling
    /// above the leakage limit is a reason.
    pub(super) fn new(
        whole: &'o Spinor<'a, R>,
        parts: &[(bool, bool)],
    ) -> Result<std::result::Result<Self, String>> {
        let generators = match double_generators(whole.integrals)? {
            Ok(generators) => generators,
            Err(reason) => return Ok(Err(reason)),
        };
        let (o, v) = (whole.o, whole.v);
        let mut frames = Vec::with_capacity(2);
        let mut characters = Vec::with_capacity(2);
        for (first, count) in [(0, o), (o, v)] {
            let canonical = whole.orbitals.columns(first, count).into_owned();
            let values = clusters::<R>(&whole.energies[first..first + count], &[]);
            let (turn, signs) = match frame(&canonical, &values, &generators)? {
                Ok(found) => found,
                Err(reason) => return Ok(Err(reason)),
            };
            frames.push(turn);
            characters.push(signs);
        }
        let empty = frames.pop().unwrap_or_else(|| Matrix::<R>::identity(v, v));
        let occupied = frames.pop().unwrap_or_else(|| Matrix::<R>::identity(o, o));
        // `conj(chi_i) chi_a`: a double-valued character is `+-i`, so the product is `+-1` with
        // the sign the two signs' product.
        let irrep: Vec<usize> = (0..o)
            .flat_map(|i| (0..v).map(move |a| (i, a)))
            .map(|(i, a)| characters[0][i] ^ characters[1][a])
            .collect();
        // Canonical `K = conj(R_o) K' R_v^T`.
        Self::assemble(
            whole,
            (occupied.map(|z| z.conj()), empty.transpose()),
            (occupied.transpose(), empty.map(|z| z.conj())),
            irrep,
            parts,
        )
    }
}

impl<'o, R: MolecularReal, W: Turnable<R>> Blocked<'o, R, W> {
    /// The blocks of an operator whose amplitudes are spinor pairs `(i, a)` over one list of
    /// orbitals (`canonical`, levels `energies` with `occupations`): `irrep` of each pair is
    /// `conj(chi_i) chi_a`, the canonical amplitudes `K = R K' R^+`.
    pub(in crate::excitations) fn over_orbitals(
        integrals: &MolecularIntegrals<R>,
        whole: &'o W,
        (canonical, energies, occupations): (&Matrix<R>, &[R], &[R]),
        pairs: &[(usize, usize)],
        parts: &[(bool, bool)],
    ) -> Result<std::result::Result<Self, String>> {
        let generators = match double_generators(integrals)? {
            Ok(generators) => generators,
            Err(reason) => return Ok(Err(reason)),
        };
        let values = clusters::<R>(energies, occupations);
        let (turn, signs) = match frame(canonical, &values, &generators)? {
            Ok(found) => found,
            Err(reason) => return Ok(Err(reason)),
        };
        let irrep = pairs.iter().map(|&(i, a)| signs[i] ^ signs[a]).collect();
        Self::assemble(
            whole,
            (turn.clone(), turn.adjoint()),
            (turn.adjoint(), turn),
            irrep,
            parts,
        )
    }

    /// The irrep that holds the amplitudes `(Re k, Im k)` in `block`'s column `column` (turned
    /// spinors), and the weight it holds, relative to the column.
    pub(in crate::excitations) fn irrep_of(&self, block: &DMatrix<R>, column: usize) -> (usize, R) {
        let total = block.column(column).norm_squared();
        let mut best = (0, R::ZERO);
        for (bits, members) in &self.groups {
            let weight: R = members
                .iter()
                .map(|&t| block[(t, column)] * block[(t, column)])
                .sum();
            if weight > best.1 {
                best = (*bits, weight);
            }
        }
        if total > R::ZERO {
            (best.0, best.1 / total)
        } else {
            (best.0, R::ZERO)
        }
    }

    fn assemble(
        whole: &'o W,
        to_canonical: (Matrix<R>, Matrix<R>),
        to_turned: (Matrix<R>, Matrix<R>),
        irrep: Vec<usize>,
        parts: &[(bool, bool)],
    ) -> Result<std::result::Result<Self, String>> {
        let size = whole.complex_len();
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for t in 0..2 * size {
            let bits = irrep[t % size];
            match groups.iter_mut().find(|(b, _)| *b == bits) {
                Some((_, members)) => members.push(t),
                None => groups.push((bits, vec![t])),
            }
        }
        groups.sort_by_key(|(bits, _)| *bits);
        if groups.len() < 2 {
            return Ok(Err("only one irrep holds transitions".into()));
        }
        let mut out = Self {
            whole,
            to_canonical,
            to_turned,
            irrep,
            groups,
            leakage: R::ZERO,
        };
        out.leakage = out.measure(parts)?;
        if out.leakage > leakage_limit::<R>() {
            return Ok(Err(format!(
                "the operator couples the irreps (leakage {:.1e})",
                out.leakage.report()
            )));
        }
        Ok(Ok(out))
    }

    /// Unit vectors on the `count` lowest orbital-energy differences of every irrep: the search
    /// only reaches the irreps its start has weight in.
    pub(super) fn starts_of(&self, count: usize) -> DMatrix<R> {
        let delta = self.whole.delta();
        let size = delta.len();
        let chosen: Vec<usize> = self
            .groups
            .iter()
            .flat_map(|(_, members)| {
                let mut order = members.clone();
                order.sort_by(|&a, &b| delta[a].total_order(delta[b]).then(a.cmp(&b)));
                order.into_iter().take(count)
            })
            .collect();
        let mut units = DMatrix::zeros(size, chosen.len());
        for (column, &row) in chosen.iter().enumerate() {
            units[(row, column)] = R::ONE;
        }
        // Their spin partners, each split into its parts of one irrep.
        let Some(extra) = self.whole.partners(&self.canonical(&units)) else {
            return units;
        };
        let turned = self.adapted(&extra);
        let mut partners = DMatrix::zeros(size, turned.ncols() * self.groups.len());
        for c in 0..turned.ncols() {
            for (g, (_, members)) in self.groups.iter().enumerate() {
                for &t in members {
                    partners[(t, c * self.groups.len() + g)] = turned[(t, c)];
                }
            }
        }
        super::orthonormal_starts(&units, &partners)
    }

    /// The amplitudes of the largest irrep: the passes one application of the whole space takes.
    pub(super) fn largest(&self) -> usize {
        self.groups.iter().map(|(_, m)| m.len()).max().unwrap_or(0)
    }

    /// The largest weight the image of a vector of one irrep carries outside it, relative to the
    /// image.
    fn measure(&self, parts: &[(bool, bool)]) -> Result<R> {
        let n = self.whole.dimension();
        let size = self.whole.complex_len();
        let mut probes = DMatrix::zeros(n, self.groups.len());
        for (g, (_, members)) in self.groups.iter().enumerate() {
            for &t in members {
                let x = (t as f64 + 1.) * 0.618_033_988_749_895;
                probes[(t, g)] = R::constant(2. * x.fract() - 1.);
            }
        }
        let canonical = self.canonical(&probes);
        let mut worst = R::ZERO;
        for &(plus, minus) in parts {
            let image = self.adapted(&self.whole.part_on(&canonical, plus, minus)?);
            for (g, (bits, _)) in self.groups.iter().enumerate() {
                let total = image.column(g).norm();
                if !(total > R::ZERO) {
                    continue;
                }
                let outside: R = (0..n)
                    .filter(|&t| self.irrep[t % size] != *bits)
                    .map(|t| image[(t, g)] * image[(t, g)])
                    .sum::<R>()
                    .sqrt();
                worst = worst.larger(outside / total);
            }
        }
        Ok(worst)
    }

    /// The amplitudes of the canonical spinors of the columns in the turned ones.
    pub(in crate::excitations) fn canonical(&self, block: &DMatrix<R>) -> DMatrix<R> {
        self.turn(block, &self.to_canonical)
    }

    /// The inverse of [`Self::canonical`].
    pub(in crate::excitations) fn adapted(&self, block: &DMatrix<R>) -> DMatrix<R> {
        self.turn(block, &self.to_turned)
    }

    fn turn(&self, block: &DMatrix<R>, sides: &(Matrix<R>, Matrix<R>)) -> DMatrix<R> {
        let mut out = DMatrix::zeros(block.nrows(), block.ncols());
        for c in 0..block.ncols() {
            let column: Vec<R> = block.column(c).iter().copied().collect();
            out.set_column(
                c,
                &DVector::from_vec(self.whole.rotate(&column, &sides.0, &sides.1)),
            );
        }
        out
    }

    /// `operator` (in canonical spinors) on the columns of `block` (in the turned ones), one
    /// application carrying one slice of every irrep.
    pub(super) fn apply(
        &self,
        block: &DMatrix<R>,
        operator: impl Fn(&DMatrix<R>) -> Result<DMatrix<R>>,
    ) -> Result<DMatrix<R>> {
        let n = block.nrows();
        let drop = R::constant(PACK_DROP);
        // `(column, group)` of every slice, in the pass of its rank within its group.
        let mut seen = vec![0; self.groups.len()];
        let mut passes: Vec<Vec<(usize, usize)>> = Vec::new();
        for column in 0..block.ncols() {
            let total = block.column(column).norm_squared();
            for (g, (_, members)) in self.groups.iter().enumerate() {
                let weight: R = members
                    .iter()
                    .map(|&t| block[(t, column)] * block[(t, column)])
                    .sum();
                if weight > drop * total {
                    let at = seen[g];
                    seen[g] += 1;
                    if passes.len() <= at {
                        passes.push(Vec::new());
                    }
                    passes[at].push((column, g));
                }
            }
        }
        let mut out = DMatrix::zeros(n, block.ncols());
        if passes.is_empty() {
            return Ok(out);
        }
        let mut packed = DMatrix::zeros(n, passes.len());
        for (p, pass) in passes.iter().enumerate() {
            for &(column, g) in pass {
                for &t in &self.groups[g].1 {
                    packed[(t, p)] = block[(t, column)];
                }
            }
        }
        let image = self.adapted(&operator(&self.canonical(&packed))?);
        for (p, pass) in passes.iter().enumerate() {
            for &(column, g) in pass {
                for &t in &self.groups[g].1 {
                    out[(t, column)] = image[(t, p)];
                }
            }
        }
        Ok(out)
    }

    fn part(&self, block: &DMatrix<R>, plus: bool, minus: bool) -> Result<DMatrix<R>> {
        self.apply(block, |x| self.whole.part_on(x, plus, minus))
    }
}

impl<R: MolecularReal, W: Turnable<R>> Operator<R> for Blocked<'_, R, W> {
    fn dimension(&self) -> usize {
        self.whole.dimension()
    }
    fn delta(&self) -> &[R] {
        self.whole.delta()
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.part(block, true, false)
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.part(block, false, true)
    }
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.part(block, true, true)
    }
    fn spin(&self) -> Spin {
        Spin::Spinor
    }
    fn starts(&self, count: usize) -> Option<DMatrix<R>> {
        Some(self.starts_of(count))
    }
    fn clean(&self, vector: &mut DVector<R>) {
        let weights: Vec<R> = self
            .groups
            .iter()
            .map(|(_, members)| members.iter().map(|&t| vector[t] * vector[t]).sum())
            .collect();
        let total: R = weights.iter().copied().sum();
        let Some((best, &top)) = weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_order(*b.1).then(b.0.cmp(&a.0)))
        else {
            return;
        };
        if total > R::ZERO && total - top <= R::constant(PACK_CLEAN) * total {
            for (g, (_, members)) in self.groups.iter().enumerate() {
                if g != best {
                    for &t in members {
                        vector[t] = R::ZERO;
                    }
                }
            }
        }
    }
}
