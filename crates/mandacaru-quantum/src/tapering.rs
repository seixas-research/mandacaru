//! Z2 symmetry tapering: one qubit removed per conserved parity of a qubit Hamiltonian.
//!
//! The parity mapping's two-qubit reduction removes the two particle-number parities, known in
//! advance. A molecular Hamiltonian usually commutes with more Z2 operators (the spatial symmetries
//! of the molecule), and each is a qubit that carries no information. They are read off the
//! Hamiltonian itself, so nothing about the point group is supplied: a symmetry the orbitals break
//! is not found, and one the user did not think of is.
//!
//! * The Z-type strings commuting with every term are the kernel, over GF(2), of the matrix of the
//!   terms' X supports: a Z-type `tau` commutes with a term exactly when `x . tau = 0 (mod 2)`.
//! * The generators are brought to reduced row echelon form, so each has a pivot qubit no other
//!   generator acts on (its anchor `q_j`). Then `U_j = (tau_j + X_{q_j}) / sqrt 2` is a Hermitian
//!   Clifford that sends `tau_j` to `X_{q_j}` and commutes with every other `tau_i`.
//! * After conjugating by every `U_j`, the Hamiltonian commutes with each `X_{q_j}`. Each anchor is
//!   replaced by its eigenvalue, the sign of `tau_j` on the reference determinant (the sector that
//!   holds the reference), and deleted.
//! * The conjugation is done on the Pauli strings, never by composing operators: a string `P`
//!   that commutes with every `tau_j` goes to `P`, times `tau_j X_{q_j}` for each `j` whose anchor
//!   carries a `Z` or `Y` in `P` ([`Taper::map_term`]), so tapering holds the operator and its
//!   image and nothing of the size of a product.
//!
//! # Why only Z-type strings
//!
//! The Pauli strings that commute with every term of a Hamiltonian are the symplectic complement
//! of its terms' `(x|z)` span, and they hold a string with an X part only when the terms with no X
//! part fail to span the register's `n` single-qubit Z strings. The molecular, Bloch and spinor
//! Hamiltonians measured (H2, LiH, water, two Bloch chains and a spinor, under the Jordan-Wigner,
//! parity, reduced parity and Bravyi-Kitaev encodings) all span them, through their orbital
//! energies and Coulomb terms, so their commuting Pauli group is exactly this Z kernel
//! (`tests/quantum/tapering_pauli.rs`). A lattice model with no site term does have such strings,
//! but this search could not use them: the reference determinant is not an eigenstate of a string
//! with an X part, so it fixes no sector sign, and the tapered basis (`bits`, `expand_bits`,
//! `lift_phase`) maps determinants to determinants only for Z-type generators.
//!
//! * The spin flip is a permutation of modes, a Clifford and not a Pauli string. It exchanges the
//!   two spin parities, so it does not commute with either, and the largest commuting set stays
//!   two. It commutes with the Hamiltonian and splits the number sector in two, which makes it a
//!   sector symmetry (a basis of flipped pairs, with flip-symmetric pools), not a qubit.
//! * Complex conjugation is antiunitary and cannot be tapered. A Hamiltonian with no term of odd Y
//!   count is a real matrix, so its eigenvectors can be taken real.
//!
//! Tapering an operator that does not commute with the symmetries would replace it by its
//! projection, and `exp(PAP) != P exp(A) P`: an ansatz built from projected generators explores
//! the wrong manifold. [`Taper::operator`] therefore refuses a leaking operator;
//! [`Taper::observable`] projects one, which is exact for an expectation value in the sector.
//!
//! # The noise cut of the Hamiltonian
//!
//! A molecular Hamiltonian on a grid carries the point group only to the accuracy of its
//! integrals: the integrals a symmetry forbids are not zero but about 1e-10. One such term
//! with an X support that overlaps a spatial generator removes it from the kernel, so the search
//! reads only the terms at or above [`TAPER_CUT`]. That is a named, bounded choice, never a silent
//! one:
//!
//! * [`Taper::find`] counts the terms below the cut that anticommute with a generator it found,
//!   and their 1-norm, which bounds the energy error of removing them ([`TaperReport`], the
//!   `report` field). It refuses by name when that norm exceeds [`TAPER_DROP_BOUND`].
//! * [`Taper::hamiltonian`] is the one route that drops those terms (a leaking term at or above
//!   the cut is still refused). Every other operator, a pool generator included, goes through
//!   [`Taper::operator`], which checks the *full* operator and refuses any leaking term of any
//!   size: a generator is exact by construction, so a leak there is a bug, not noise.
//! * [`Taper::cleaned`] is the same drop with the register left whole: the Hamiltonian on its own
//!   register without the counted terms. `sector="symmetry"` finds its Z2 labels with
//!   [`Taper::find`] and checks its basis against that cleaned Hamiltonian, so the sector and the
//!   tapering find the same generators and share the cut, the report and the bound.
use super::{
    algebra::{Basis, Operator, Term},
    amplitude::Scalar,
    Encoding,
};
use mandacaru_math::{product, Buffer, Context, Error, Result};
use num_complex::Complex;

/// `|c|` of a complex number of `T`.
fn magnitude<T: Scalar>(c: Complex<T>) -> T {
    c.re.hyp(c.im)
}

/// A tapered coefficient below this is treated as cancelled.
pub const TAPER_TOLERANCE: f64 = 1e-12;

/// The generator search of [`Taper::find`] ignores the Hamiltonian terms with `|c|` below this.
///
/// Evidence (aligned water on a uniform real-space grid, `grid_spacing` 0.35 Angstrom, 6 active
/// orbitals, 12 qubits): 788 of the 1707 Pauli terms lie below 1e-9 (down to 2.3e-14) and none lies between
/// 1e-9 and 1e-7, while the 919 physical terms are above it. The integrals a point group forbids
/// leak at about 1e-10 between symmetry blocks, so any cut inside that gap separates noise from
/// physics. 1e-8 is a decade below the physical side of the gap; 1e-12 (the deleted finder's)
/// is below the noise and lets it remove the spatial generators.
pub const TAPER_CUT: f64 = 1e-8;

/// [`Taper::find`] refuses when the terms the cut ignored and that break a found generator have a
/// 1-norm above this (Hartree). The 1-norm of the dropped Pauli terms bounds the shift of any
/// eigenvalue, so this is the largest energy error tapering may introduce.
pub const TAPER_DROP_BOUND: f64 = 1e-6;

fn bit(n: usize, j: usize) -> u64 {
    1 << (n - 1 - j)
}

/// What the noise cut ignored: the terms below `tolerance` that anticommute with a generator
/// found, and so are dropped when the Hamiltonian is tapered. Their `norm` (Hartree) bounds the
/// energy error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TaperReport {
    /// The cut of the search: terms with `|c|` below it were not read (zero for an exact search).
    pub tolerance: f64,
    /// The number of terms dropped.
    pub dropped: usize,
    /// The sum of the `|c|` of the dropped terms.
    pub norm: f64,
}

/// What a Z2 generator is, read from its Z mask against the register's number parities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratorKind {
    /// The parity of the alpha electron number.
    AlphaParity,
    /// The parity of the beta electron number.
    BetaParity,
    /// The parity of the total electron number.
    TotalParity,
    /// Anything else: a spatial symmetry, or a product of one with a number parity (the reduced
    /// row echelon form can fold a number parity into a spatial generator, and this label is on
    /// that basis; [`Taper::spatial_count`] counts the independent spatial ones).
    Spatial,
}

impl GeneratorKind {
    /// The name the report prints.
    pub fn name(self) -> &'static str {
        match self {
            Self::AlphaParity => "alpha parity",
            Self::BetaParity => "beta parity",
            Self::TotalParity => "total parity",
            Self::Spatial => "spatial",
        }
    }
}

/// How [`Taper::reduce`] treats a term that does not commute with the generators.
#[derive(Clone, Copy)]
enum Leaks {
    /// Refuse it, whatever its size.
    Refuse,
    /// Drop it when [`Taper::is_noise`] says so (counted), refuse it otherwise.
    Noise,
}

/// The terms [`Leaks::Noise`] dropped.
#[derive(Clone, Copy, Default)]
struct Dropped<T> {
    count: usize,
    norm: T,
}

/// The Z2 symmetries of one Hamiltonian and the sector of its reference.
#[derive(Clone, Debug, PartialEq)]
pub struct Taper {
    /// The register width before tapering.
    pub n: usize,
    /// The Z-type generators found (masks in the register's bit order), the kernel basis.
    pub found: Vec<u64>,
    /// Their reduced row echelon form, one per removed qubit.
    pub generators: Vec<u64>,
    /// The anchor qubit of each reduced generator (its pivot).
    pub anchors: Vec<usize>,
    /// The eigenvalue of each reduced generator on the reference: `+1` or `-1`.
    pub signs: Vec<i8>,
    /// What the noise cut ignored in the Hamiltonian the symmetries were found on.
    pub report: TaperReport,
}

/// Gauss-Jordan elimination over GF(2) of `rows` (masks over `n` qubits, column `j` the qubit
/// `j`): the reduced rows with their pivot columns, zero rows dropped.
fn reduced_echelon(n: usize, mut rows: Vec<u64>) -> (Vec<u64>, Vec<usize>) {
    let mut pivots = Vec::new();
    let mut row = 0;
    for col in 0..n {
        if row == rows.len() {
            break;
        }
        let Some(pick) = (row..rows.len()).find(|&r| rows[r] & bit(n, col) != 0) else {
            continue;
        };
        rows.swap(row, pick);
        for other in 0..rows.len() {
            if other != row && rows[other] & bit(n, col) != 0 {
                rows[other] ^= rows[row];
            }
        }
        pivots.push(col);
        row += 1;
    }
    rows.truncate(pivots.len());
    (rows, pivots)
}

/// A basis of the GF(2) null space of `rows` (each a mask over `n` columns), one vector per free
/// column in increasing order.
pub(crate) fn kernel(n: usize, rows: Vec<u64>) -> Vec<u64> {
    let (reduced, pivots) = reduced_echelon(n, rows);
    (0..n)
        .filter(|c| !pivots.contains(c))
        .map(|free| {
            let mut v = bit(n, free);
            for (r, &p) in pivots.iter().enumerate() {
                if reduced[r] & bit(n, free) != 0 {
                    v |= bit(n, p);
                }
            }
            v
        })
        .collect()
}

impl Taper {
    /// The symmetries of `hamiltonian` and the sector of the reference determinant `reference`
    /// (its occupation bits in the encoding the Hamiltonian is written in), or `None` when there is
    /// no Z2 symmetry beyond the identity. The kernel is read off the distinct X masks of the
    /// terms with `|c|` at or above [`TAPER_CUT`] (a Hamiltonian has far fewer masks than terms),
    /// collected from the `Context`'s budget. The terms below the cut that break a generator
    /// found are counted into [`Taper::report`]; their 1-norm above [`TAPER_DROP_BOUND`] is
    /// refused by name, so no tapering is silent about what it removes.
    pub fn find<T: Scalar>(
        ctx: &Context,
        hamiltonian: &Operator<T>,
        reference: u64,
    ) -> Result<Option<Self>> {
        let cut = TAPER_CUT;
        let n = hamiltonian.n;
        let _masks = ctx.reserve(product(&[hamiltonian.terms.len(), 8])?)?;
        let mut masks: Vec<u64> = hamiltonian
            .terms
            .iter()
            .filter(|t| magnitude(t.coefficient) >= T::constant(cut))
            .map(|t| t.x)
            .collect();
        masks.sort_unstable();
        masks.dedup();
        let found: Vec<u64> = kernel(n, masks).into_iter().filter(|&v| v != 0).collect();
        if found.is_empty() {
            return Ok(None);
        }
        let (generators, anchors) = reduced_echelon(n, found.clone());
        let signs = generators
            .iter()
            .map(|&tau| {
                if (reference & tau).count_ones() % 2 == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        let mut taper = Self {
            n,
            found,
            generators,
            anchors,
            signs,
            report: TaperReport {
                tolerance: cut,
                ..TaperReport::default()
            },
        };
        let (mut dropped, mut norm) = (0, T::ZERO);
        for t in hamiltonian.terms.iter().filter(|t| taper.is_noise(t)) {
            dropped += 1;
            norm += magnitude(t.coefficient);
        }
        taper.report.dropped = dropped;
        taper.report.norm = norm.report();
        if taper.report.norm > TAPER_DROP_BOUND {
            return Err(Error::Invalid(format!(
                "Z2 symmetry search refused: the {} terms below {:.1e} that break the symmetries \
                 found have 1-norm {:.3e}, above the bound {:.1e} on the energy error that \
                 removing them (tapering, or the symmetry sector) may introduce (the integrals \
                 the symmetry forbids are not small enough to be noise)",
                taper.report.dropped, cut, taper.report.norm, TAPER_DROP_BOUND
            )));
        }
        Ok(Some(taper))
    }

    /// Whether `t` is a term the cut ignored that breaks a generator: below the cut and not
    /// commuting with a generator. The one rule of what is dropped; [`Taper::find`] counts these,
    /// and [`Taper::hamiltonian`] and [`Taper::cleaned`] remove them.
    fn is_noise<T: Scalar>(&self, t: &Term<T>) -> bool {
        magnitude(t.coefficient) < T::constant(self.report.tolerance) && self.leaks(t.x)
    }

    /// The register width after tapering.
    pub fn width(&self) -> usize {
        self.n - self.anchors.len()
    }

    /// Whether the term with X support `x` fails to commute with a generator.
    pub fn leaks(&self, x: u64) -> bool {
        self.generators
            .iter()
            .any(|&tau| (x & tau).count_ones() % 2 == 1)
    }

    /// `operator` reduced to the tapered register. Refuses an operator with a term that does not
    /// commute with the symmetries, which tapering would silently replace by its projection.
    pub fn operator<T: Scalar>(
        &self,
        ctx: &Context,
        operator: &Operator<T>,
    ) -> Result<Operator<T>> {
        self.check_symmetric(operator, 0.)?;
        Ok(self.reduce(ctx, operator, Leaks::Refuse)?.0)
    }

    /// The Hamiltonian the symmetries were found on, reduced to the tapered register. It drops
    /// the terms below the noise cut that break a generator, which [`Taper::report`] counted when
    /// they were found (this checks that the Hamiltonian given is that one), and refuses a leaking
    /// term at or above the cut. The groups of its decomposition follow the same rule.
    pub fn hamiltonian<T: Scalar>(
        &self,
        ctx: &Context,
        hamiltonian: &Operator<T>,
    ) -> Result<Operator<T>> {
        self.check_symmetric(hamiltonian, self.report.tolerance)?;
        let (out, dropped) = self.reduce(ctx, hamiltonian, Leaks::Noise)?;
        self.check_dropped(dropped)?;
        Ok(out)
    }

    /// The Hamiltonian the symmetries were found on, on its own register, without the terms
    /// [`Taper::report`] counted (the same drop as [`Taper::hamiltonian`], with no tapering). A
    /// term that breaks a generator at or above the cut is refused, and so is an operator that is
    /// not the Hamiltonian the symmetries were found on. The groups of its decomposition follow.
    pub fn cleaned<T: Scalar>(
        &self,
        ctx: &Context,
        hamiltonian: &Operator<T>,
    ) -> Result<Operator<T>> {
        if hamiltonian.n != self.n {
            return Err(Error::Invalid(
                "the operator is not on the Hamiltonian's register".into(),
            ));
        }
        self.check_symmetric(hamiltonian, self.report.tolerance)?;
        let (out, dropped) = self.without_noise(ctx, hamiltonian)?;
        self.check_dropped(dropped)?;
        Ok(out)
    }

    /// `operator` without the terms [`Taper::is_noise`] selects, counted from the top level; the
    /// groups of its decomposition are cleaned the same way and their counts are not added.
    fn without_noise<T: Scalar>(
        &self,
        ctx: &Context,
        operator: &Operator<T>,
    ) -> Result<(Operator<T>, Dropped<T>)> {
        let mut dropped = Dropped::<T>::default();
        let mut out = {
            let _kept = ctx.reserve(product(&[operator.terms.len(), 32])?)?;
            let mut kept = Vec::with_capacity(operator.terms.len());
            for t in &operator.terms {
                if self.is_noise(t) {
                    dropped.count += 1;
                    dropped.norm += magnitude(t.coefficient);
                } else {
                    kept.push(*t);
                }
            }
            Operator::from_terms(ctx, operator.n, kept)?
        };
        for group in &operator.decomposition {
            out.decomposition.push(self.without_noise(ctx, group)?.0);
        }
        Ok((out, dropped))
    }

    /// Whether `dropped` is what the search counted: the operator reduced or cleaned is the
    /// Hamiltonian the symmetries were found on.
    fn check_dropped<T: Scalar>(&self, dropped: Dropped<T>) -> Result<()> {
        let count = self.report.dropped;
        let norm = T::constant(self.report.norm);
        let larger = if dropped.norm > norm {
            dropped.norm
        } else {
            norm
        };
        if dropped.count != count || (dropped.norm - norm).mag() > T::OPTIMIZER_TOLERANCE * larger {
            return Err(Error::Invalid(
                "the operator is not the Hamiltonian the symmetries were found on: it drops a \
                 different set of terms than the symmetry report counted"
                    .into(),
            ));
        }
        Ok(())
    }

    /// What each reduced generator is: a number parity of `encoding`'s register (an exact match of
    /// the Z mask) or spatial. The reduced row echelon form can fold a number parity into a
    /// spatial generator, which then reads as spatial; [`Taper::spatial_count`] is basis
    /// independent. A reduced parity encoding fixes the parities by construction, so none of its
    /// generators is one.
    pub fn kinds(&self, encoding: &Encoding) -> Result<Vec<GeneratorKind>> {
        let [alpha, beta, total] = self.parities(encoding)?;
        Ok(self
            .generators
            .iter()
            .map(|&tau| match tau {
                t if t == alpha && t != 0 => GeneratorKind::AlphaParity,
                t if t == beta && t != 0 => GeneratorKind::BetaParity,
                t if t == total && t != 0 => GeneratorKind::TotalParity,
                _ => GeneratorKind::Spatial,
            })
            .collect())
    }

    /// The number of independent spatial symmetries among the generators: the rank of the
    /// generators together with the number parities, less the rank of the number parities.
    pub fn spatial_count(&self, encoding: &Encoding) -> Result<usize> {
        let parities: Vec<u64> = self
            .parities(encoding)?
            .into_iter()
            .filter(|&p| p != 0)
            .collect();
        let rank = |rows: Vec<u64>| reduced_echelon(self.n, rows).0.len();
        let mut all = parities.clone();
        all.extend(&self.generators);
        Ok(rank(all) - rank(parities))
    }

    fn parities(&self, encoding: &Encoding) -> Result<[u64; 3]> {
        if encoding.n_qubits() != self.n {
            return Err(Error::Invalid(format!(
                "the encoding has {} qubits, the tapered register {}",
                encoding.n_qubits(),
                self.n
            )));
        }
        Ok(encoding.number_parities())
    }

    /// The occupation bits of a determinant on the tapered register: the anchors deleted. Exact for
    /// a determinant of the sector (the Clifford leaves the other qubits as they are and puts each
    /// anchor in an X eigenstate).
    pub fn bits(&self, bits: u64) -> u64 {
        self.compress(bits)
    }

    /// The determinant of the reference's Z2 sector that the tapered ket `kept` stands for: the
    /// inverse of [`Taper::bits`] on that sector. The non-anchor bits are put back where they
    /// were, and each anchor bit is the one that gives its generator the sign the reference fixed:
    /// `parity(tau_j without q_j, kept) xor [sign_j = -1]` (the reduced echelon form puts no other
    /// anchor in `tau_j`, so the parity reads only kept bits).
    pub fn expand_bits(&self, kept: u64) -> u64 {
        let width = self.width();
        let mut out = 0;
        let mut at = 0;
        for j in 0..self.n {
            if self.anchors.contains(&j) {
                continue;
            }
            if kept & bit(width, at) != 0 {
                out |= bit(self.n, j);
            }
            at += 1;
        }
        let spread = out;
        for ((&tau, &q), &sign) in self.generators.iter().zip(&self.anchors).zip(&self.signs) {
            let odd = (spread & tau).count_ones() % 2 == 1;
            if odd == (sign == 1) {
                out |= bit(self.n, q);
            }
        }
        out
    }

    /// The sign with which the tapered ket of the determinant `ket` (of the reference's Z2
    /// sector, in the untapered encoding) enters [`Taper::lift`]: the lift of the tapered state
    /// `|c>` is `lift_phase(b) |b>` for `b = expand_bits(c)`. For each generator, the Clifford
    /// `U_j = (tau_j + X_{q_j}) / sqrt 2` sends `|b>` to `sign_j |c>|x_j>` when the anchor bit of
    /// `b` is 0 and to `|c>|x_j>` when it is 1 (`|x_j>` the `X` eigenstate of the sector sign), and
    /// `U_j^2 = 1`, so the factor is `sign_j` for each clear anchor bit.
    pub fn lift_phase<T: Scalar>(&self, ket: u64) -> T {
        self.anchors
            .iter()
            .zip(&self.signs)
            .fold(T::ONE, |factor, (&q, &sign)| {
                if ket & bit(self.n, q) == 0 {
                    factor * T::constant(f64::from(sign))
                } else {
                    factor
                }
            })
    }

    fn compress(&self, mask: u64) -> u64 {
        let width = self.width();
        let mut out = 0;
        let mut at = 0;
        for j in 0..self.n {
            if self.anchors.contains(&j) {
                continue;
            }
            if mask & bit(self.n, j) != 0 {
                out |= bit(width, at);
            }
            at += 1;
        }
        out
    }

    /// `U_j = (tau_j + X_{q_j}) / sqrt 2`, the Hermitian Clifford sending the `j`-th generator to
    /// the `X` on its anchor.
    fn clifford<T: Scalar>(&self, ctx: &Context, j: usize) -> Result<Operator<T>> {
        let root = T::constant(std::f64::consts::FRAC_1_SQRT_2);
        Operator::from_terms(
            ctx,
            self.n,
            vec![
                Term {
                    x: 0,
                    z: self.generators[j],
                    coefficient: Complex::new(root, T::ZERO),
                },
                Term {
                    x: bit(self.n, self.anchors[j]),
                    z: 0,
                    coefficient: Complex::new(root, T::ZERO),
                },
            ],
        )
    }

    /// The generators as `I`/`Z` labels over the untapered register, one per removed qubit.
    pub fn labels(&self) -> Vec<String> {
        self.generators
            .iter()
            .map(|&tau| {
                (0..self.n)
                    .map(|j| if tau & bit(self.n, j) != 0 { 'Z' } else { 'I' })
                    .collect()
            })
            .collect()
    }

    /// Whether the determinant `bits` (occupation bits in the untapered encoding) lies in the
    /// symmetry sector of the reference: every generator has the sign the reference fixed.
    /// Determinants of other sectors alias onto the same tapered register state.
    pub fn in_sector(&self, bits: u64) -> bool {
        self.generators
            .iter()
            .zip(&self.signs)
            .all(|(&tau, &sign)| ((bits & tau).count_ones() % 2 == 0) == (sign == 1))
    }

    /// The untapered-register state a tapered `state` stands for (qubit zero the most significant
    /// bit): each anchor is put in the `X` eigenstate of its sector sign and the Cliffords `U_j`
    /// are applied in reverse order, so every expectation value of a symmetric operator on the
    /// result equals the tapered one. The result has `2^n` amplitudes (`n` the untapered width),
    /// charged to the `Context` before it is allocated: this is the state-vector route, and the
    /// allocation is what a register too wide for one refuses.
    pub fn lift<T: Scalar>(
        &self,
        ctx: &Context,
        state: &[Complex<T>],
    ) -> Result<Buffer<Complex<T>>> {
        let width = self.width();
        let tapered = 1usize.checked_shl(width as u32).ok_or(Error::Overflow)?;
        if state.len() != tapered {
            return Err(Error::Invalid(format!(
                "a tapered state has {tapered} amplitudes, got {}",
                state.len()
            )));
        }
        let full_size = 1usize.checked_shl(self.n as u32).ok_or(Error::Overflow)?;
        let mut full = ctx.allocate::<Complex<T>>(full_size)?;
        let kept: Vec<usize> = (0..self.n).filter(|j| !self.anchors.contains(j)).collect();
        let root = T::constant(std::f64::consts::FRAC_1_SQRT_2).powi(self.anchors.len() as i32);
        for (t, amplitude) in state.iter().enumerate() {
            let amplitude = *amplitude;
            if amplitude == Complex::default() {
                continue;
            }
            let base = kept
                .iter()
                .enumerate()
                .filter(|&(position, _)| t as u64 & bit(width, position) != 0)
                .fold(0u64, |out, (_, &q)| out | bit(self.n, q));
            for pattern in 0..1usize << self.anchors.len() {
                let (mut index, mut factor) = (base, root);
                for (i, (&q, &sign)) in self.anchors.iter().zip(&self.signs).enumerate() {
                    if pattern >> i & 1 == 1 {
                        index |= bit(self.n, q);
                        factor *= T::constant(f64::from(sign));
                    }
                }
                full.as_mut_slice()[index as usize] = amplitude * factor;
            }
        }
        let basis = Basis::register(ctx, self.n)?;
        for j in (0..self.anchors.len()).rev() {
            full = self.clifford(ctx, j)?.apply(ctx, &basis, full.as_slice())?;
        }
        Ok(full)
    }

    /// The Pauli term `t` on the tapered register: the image of `t` under the conjugation by every
    /// `U_j`, the anchors replaced by their sector signs and deleted. `None` for a term that does
    /// not commute with the symmetries (tapering would replace it by its projection).
    ///
    /// For a string `P` that commutes with every `tau_j`, `U_j P U_j` is `P` when `P` has no `Z`
    /// or `Y` on the anchor `q_j`, and `P tau_j X_{q_j}` when it has one (`U_j^2 = 1`, `tau_j`
    /// anticommutes with `X_{q_j}`, and `P` commutes with `tau_j` and anticommutes with
    /// `X_{q_j}` exactly then). The generators commute and `tau_j` has no other anchor, so each
    /// `j` is decided on the original string and the selected `tau_j X_{q_j}` are multiplied in
    /// turn. What is left on an anchor is `I` or `X`; `X` is its sector sign.
    ///
    /// One term in, one term out: the conjugation of a whole operator is one pass over its
    /// terms, with no composition against the Cliffords. Anything but a sign on a real string
    /// (a non-real phase, a `Z` or `Y` left on an anchor) is an internal error, raised by name.
    pub fn map_term<T: Scalar>(&self, t: &Term<T>) -> Result<Option<Term<T>>> {
        if self.leaks(t.x) {
            return Ok(None);
        }
        let one = Complex::new(T::ONE, T::ZERO);
        let mut string = Term {
            x: t.x,
            z: t.z,
            coefficient: one,
        };
        for (&tau, &q) in self.generators.iter().zip(&self.anchors) {
            let anchor = bit(self.n, q);
            if t.z & anchor != 0 {
                let rotation = Term {
                    x: 0,
                    z: tau,
                    coefficient: one,
                }
                .times(&Term {
                    x: anchor,
                    z: 0,
                    coefficient: one,
                });
                string = string.times(&rotation);
            }
        }
        // A Hermitian string stays Hermitian under a Clifford conjugation: the phase is a sign.
        if string.coefficient.im != T::ZERO {
            return Err(Error::Invalid(format!(
                "internal error in tapering: the string {} has the non-real phase {}+{}i after \
                 the conjugation",
                t.label(self.n),
                string.coefficient.re.report(),
                string.coefficient.im.report()
            )));
        }
        let mut sign = string.coefficient.re;
        for (&q, &eigenvalue) in self.anchors.iter().zip(&self.signs) {
            let anchor = bit(self.n, q);
            match (string.x & anchor != 0, string.z & anchor != 0) {
                (false, false) => {}
                (true, false) => sign *= T::constant(f64::from(eigenvalue)),
                _ => {
                    return Err(Error::Invalid(format!(
                        "internal error in tapering: qubit {q} carries Z or Y after the \
                         conjugation of {}",
                        t.label(self.n)
                    )))
                }
            }
        }
        Ok(Some(Term {
            x: self.compress(string.x),
            z: self.compress(string.z),
            coefficient: t.coefficient * sign,
        }))
    }

    /// `operator` on the tapered register, term by term through [`Taper::map_term`], with the
    /// groups of its decomposition (the groups of a Hamiltonian-variational ansatz) tapered the
    /// same way. A coefficient at or below `TAPER_TOLERANCE` is treated as cancelled. A term that
    /// does not commute with the generators is handled as `leaks` says; the terms dropped are
    /// counted from the top level of `operator` (its decomposition groups hold the same terms
    /// again, so their counts are not added).
    fn reduce<T: Scalar>(
        &self,
        ctx: &Context,
        operator: &Operator<T>,
        leaks: Leaks,
    ) -> Result<(Operator<T>, Dropped<T>)> {
        if operator.n != self.n {
            return Err(Error::Invalid(
                "the operator is not on the tapered Hamiltonian's register".into(),
            ));
        }
        let tolerance = T::constant(TAPER_TOLERANCE);
        let mut dropped = Dropped::<T>::default();
        let mut out = {
            let _mapped = ctx.reserve(product(&[operator.terms.len(), 32])?)?;
            let mut terms = Vec::with_capacity(operator.terms.len());
            for t in &operator.terms {
                if self.leaks(t.x) {
                    if matches!(leaks, Leaks::Noise) && self.is_noise(t) {
                        dropped.count += 1;
                        dropped.norm += magnitude(t.coefficient);
                        continue;
                    }
                    return Err(leak_error(operator.n, t));
                }
                if magnitude(t.coefficient) <= tolerance {
                    continue;
                }
                match self.map_term(t)? {
                    Some(mapped) => terms.push(mapped),
                    None => return Err(leak_error(operator.n, t)),
                }
            }
            let out = Operator::from_terms(ctx, self.width(), terms)?;
            if out
                .terms
                .iter()
                .all(|t| magnitude(t.coefficient) > tolerance)
            {
                out
            } else {
                let kept: Vec<Term<T>> = out
                    .terms
                    .iter()
                    .filter(|t| magnitude(t.coefficient) > tolerance)
                    .copied()
                    .collect();
                Operator::from_terms(ctx, self.width(), kept)?
            }
        };
        // The groups of the decomposition have no consumer yet: they are carried for the
        // Hamiltonian-variational ansatz on a tapered register, which builds its stages
        // from them. The same rule of `leaks` applies to each, and its count is not added.
        for group in &operator.decomposition {
            out.decomposition.push(self.reduce(ctx, group, leaks)?.0);
        }
        Ok((out, dropped))
    }

    /// Refuses the first term, of `operator` or of a group of its decomposition, that does not
    /// commute with the symmetries: nothing is mapped before every group is known to be safe. It
    /// checks the full operator, every term of any size ([`Taper::operator`]'s contract, `cut`
    /// zero); [`Taper::hamiltonian`] passes the noise cut, below which a leaking term is not a
    /// refusal but a counted drop.
    fn check_symmetric<T: Scalar>(&self, operator: &Operator<T>, cut: f64) -> Result<()> {
        if let Some(term) = operator
            .terms
            .iter()
            .find(|t| self.leaks(t.x) && magnitude(t.coefficient) >= T::constant(cut))
        {
            return Err(leak_error(operator.n, term));
        }
        for (index, group) in operator.decomposition.iter().enumerate() {
            self.check_symmetric(group, cut).map_err(|e| match e {
                Error::Invalid(message) => Error::Invalid(format!(
                    "in group {index} of the decomposition: {message}; the groups of a \
                     Hamiltonian-variational ansatz must each commute with the symmetries"
                )),
                other => other,
            })?;
        }
        Ok(())
    }
}

fn leak_error<T: Scalar>(n: usize, term: &Term<T>) -> Error {
    Error::Invalid(format!(
        "a term of this operator ({}) does not commute with the Z2 symmetries: \
         tapering would replace it by its projection, and an ansatz built from projected \
         generators explores the wrong manifold",
        term.label(n)
    ))
}
