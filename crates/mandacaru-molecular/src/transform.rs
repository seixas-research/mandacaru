use super::real::MolecularReal;
use super::two_body::{BlockCut, DenseView, PackedBuilder, TwoBody};
use super::{integrals::Eri, invalid};
use mandacaru_algebra::{
    BlockRule, Encoding, Monomials, Operator, OperatorBuilder, Term, OPERATOR_SHARDS,
};
use mandacaru_math::C64;
use mandacaru_math::{product, raised_tolerance, Buffer, Context, Level, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

/// The rows of the dense visit each lane forms in one window ([`Model::feed`]): the lanes map a
/// window of rows, then the shards of the builders take their terms from it on lanes of their
/// own, each shard reading every row of the window in order. A bound on the memory held ahead
/// of the builders, not on the bits.
const WINDOW_ROWS_PER_LANE: usize = 4;

/// The Pauli terms of one row of the dense visit, each marked with whether its fermion term is
/// one-body, grouped by the shard of the builder their string belongs to (the order of the visit
/// kept inside a group), and the bytes they hold.
struct MappedRow<R: MolecularReal> {
    terms: Vec<(Term<R>, bool)>,
    /// `starts[s]..starts[s + 1]` are the terms of shard `s`.
    starts: Vec<usize>,
    _memory: Reservation,
}

impl<R: MolecularReal> MappedRow<R> {
    /// The terms of shard `shard`, in the order of the visit.
    fn shard(&self, shard: usize) -> &[(Term<R>, bool)] {
        &self.terms[self.starts[shard]..self.starts[shard + 1]]
    }
}

pub fn four<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    coefficients: [&DMatrix<Complex<R>>; 4],
) -> Result<Buffer<Complex<R>>> {
    four_with(ctx, eri, coefficients, None)
}

/// [`four`] of one orbital set (`coefficients` all over the `blocks.orbitals()` orbitals the
/// selection describes), computing only the elements `blocks` allows ([`BlockRule`]: the
/// crystal momentum of Bloch orbitals, or the irreps of a point group).
/// Each allowed element is the number [`four`] gives, bit for bit (the same products, summed in
/// the same order); every other element is zero where [`four`] has the round-off of a Coulomb
/// factorization that is not exactly symmetric. Refuses a packed (non-factorized)
/// Coulomb tensor, which it cannot restrict, by name.
pub(crate) fn four_in_blocks<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    coefficients: [&DMatrix<Complex<R>>; 4],
    blocks: &dyn BlockRule,
) -> Result<Buffer<Complex<R>>> {
    four_with(ctx, eri, coefficients, Some(blocks))
}

/// `out[p, q, r, s] += term(p, q, r, s)` over every element, or over those `blocks` allows.
fn accumulate<R: MolecularReal>(
    out: &mut [Complex<R>],
    sizes: [usize; 4],
    blocks: Option<&dyn BlockRule>,
    mut term: impl FnMut(usize, usize, usize, usize) -> Complex<R>,
) {
    let [np, nq, nr, ns] = sizes;
    let mut targets = Vec::new();
    for p in 0..np {
        for q in 0..nq {
            for r in 0..nr {
                let row = ((p * nq + q) * nr + r) * ns;
                match blocks {
                    None => {
                        for s in 0..ns {
                            out[row + s] += term(p, q, r, s);
                        }
                    }
                    Some(blocks) => {
                        blocks.targets(p, q, r, &mut targets);
                        for &s in &targets {
                            out[row + s] += term(p, q, r, s);
                        }
                    }
                }
            }
        }
    }
}

fn four_with<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    coefficients: [&DMatrix<Complex<R>>; 4],
    blocks: Option<&dyn BlockRule>,
) -> Result<Buffer<Complex<R>>> {
    let m = eri.m();
    let sizes = coefficients.map(DMatrix::ncols);
    let [np, nq, nr, ns] = sizes;
    let n = np.max(nq).max(nr).max(ns);
    if coefficients.iter().any(|c| c.nrows() != m) {
        return Err(invalid("MO transformation dimensions disagree"));
    }
    if let Some(blocks) = blocks {
        let noun = blocks.noun();
        if sizes.iter().any(|&size| size != blocks.orbitals()) {
            return Err(invalid(format!(
                "a {noun}-selected transformation takes four orbital sets of the orbitals the \
                 selection describes"
            )));
        }
        if matches!(eri, Eri::Packed { .. }) {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "a {noun}-selected transformation needs Cholesky two-electron factors; these \
                 integrals are a packed tensor, which it cannot restrict"
            )));
        }
    }
    if let Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let mut out = four_with(ctx, base, coefficients, blocks)?;
        let _work = ctx.reserve(product(&[n.max(m), n.max(m), 16, 8])?)?;
        for (weight, factor) in correction.iter() {
            let weight = R::constant(weight);
            let left = R::pair_block(factor, coefficients[0], coefficients[2]);
            let right = R::pair_block(factor, coefficients[1], coefficients[3]);
            accumulate(out.as_mut_slice(), sizes, blocks, |p, q, r, s| {
                left[(p, r)] * weight * right[(q, s)]
            });
        }
        return Ok(out);
    }
    if let Some(rank) = eri.factor_count() {
        let _work = ctx.reserve(product(&[n.max(m), n.max(m), 16, 8])?)?;
        let mut out = ctx.allocate::<Complex<R>>(product(&sizes)?)?;
        for column in 0..rank {
            let b = eri.factor(column).map(|v| Complex::new(v, R::ZERO));
            let left = coefficients[0].adjoint() * &b * coefficients[2];
            let right = coefficients[1].adjoint() * b * coefficients[3];
            accumulate(out.as_mut_slice(), sizes, blocks, |p, q, r, s| {
                left[(p, r)] * right[(q, s)]
            });
        }
        return Ok(out);
    }
    let mut current = ctx.allocate::<Complex<R>>(product(&[np, m, m, m])?)?;
    for p in 0..np {
        for b in 0..m {
            for c in 0..m {
                for d in 0..m {
                    current.as_mut_slice()[((p * m + b) * m + c) * m + d] = (0..m)
                        .map(|a| coefficients[0][(a, p)].conj() * eri.value(a, b, c, d))
                        .sum();
                }
            }
        }
    }
    let shapes = [[np, m, m, m], [np, nq, m, m], [np, nq, nr, m], sizes];
    for axis in 1..4 {
        let old = shapes[axis - 1];
        let new = shapes[axis];
        let mut next = ctx.allocate::<Complex<R>>(product(&new)?)?;
        for flat in 0..next.as_slice().len() {
            let mut index = [0; 4];
            let mut cursor = flat;
            for a in (0..4).rev() {
                index[a] = cursor % new[a];
                cursor /= new[a];
            }
            let target = index[axis];
            let mut value = Complex::<R>::default();
            for source in 0..m {
                index[axis] = source;
                let old_flat =
                    ((index[0] * old[1] + index[1]) * old[2] + index[2]) * old[3] + index[3];
                let c = coefficients[axis][(source, target)];
                value += current.as_slice()[old_flat] * if axis < 2 { c.conj() } else { c };
            }
            next.as_mut_slice()[flat] = value;
        }
        current = next;
    }
    Ok(current)
}

/// The most (relative to the larger of 1 and the largest element, Hartree) a dense transform of
/// real orbitals may break the eight-fold symmetry before [`two_electron`] refuses to pack it.
/// The round-off asymmetry of a transform is about 1e-15. The Cholesky and augmentation routes,
/// which build the packed tensor without a dense one, apply the same bound to each transformed
/// factor (relative to the larger of 1 and the largest element of the factor).
pub const PACK_ASYMMETRY: f64 = 1e-12;

/// The two-body tensor `<pq|rs>` of the orbitals `c` (columns over the basis), in the one form its
/// orbitals allow ([`TwoBody`]): the real-orbital tensor is built straight into the packed
/// eight-fold form (about `n^4 / 8` numbers, against the dense form's `n^4`), and a complex
/// orbital set keeps the dense `n^4` tensor of [`four`]. The packed element of an orbit is the
/// value [`four`] computes at the orbit's representative, bit for bit. Every route refuses, by
/// name, a factor that breaks the symmetry the packing assumes ([`PACK_ASYMMETRY`]).
pub fn two_electron<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    c: &DMatrix<Complex<R>>,
) -> Result<TwoBody<R>> {
    two_electron_with(ctx, eri, c, None)
}

/// The size below which a matrix element of a model is no fermion term: 1e-12 Hartree as entered,
/// and at float32 never below 16 rounding units of the matrix it came from.
fn negligible_term<R: MolecularReal>() -> R {
    raised_tolerance::<R>(1e-12, 16)
}

/// The packing bound of a tensor of scalar `R`: [`PACK_ASYMMETRY`] as entered at float64, and at
/// float32 never below 64 rounding units, the asymmetry of a transform in that arithmetic.
fn packing_bound<R: MolecularReal>() -> R {
    raised_tolerance::<R>(PACK_ASYMMETRY, 64)
}

/// [`two_electron`] of orbitals labeled by a symmetry, computing only the elements `blocks`
/// allows ([`BlockRule`]: crystal momentum conserved, or the irreps of a point group multiplying
/// to the identity) and leaving the others zero. Every allowed element is
/// the number [`two_electron`] gives, bit for bit, in either form. The packed form of real
/// orbitals applies the rule at the representative of each eight-fold orbit, so it needs the rule
/// to stand for the whole orbit ([`BlockRule::orbit_refusal`]: every orbital's momentum its own
/// negative) and refuses the selection by name otherwise. The tensor keeps the whole packed
/// layout; [`two_electron_blocked`] stores only the allowed numbers.
pub fn two_electron_in_blocks<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    c: &DMatrix<Complex<R>>,
    blocks: &dyn BlockRule,
) -> Result<TwoBody<R>> {
    two_electron_with(ctx, eri, c, Some(blocks))
}

/// [`two_electron_in_blocks`] of real orbitals, stored per pair class ([`TwoBody::Blocked`]): only
/// the allowed numbers are kept (`sum_c N_c (N_c + 1) / 2` of the packed `N (N + 1) / 2`, with
/// `N_c` the pairs of class `c`), each the number [`two_electron`] gives, bit for bit. The cut
/// reports what was kept and the largest of a sample of the elements left out
/// ([`super::two_body::SKIPPED_SAMPLE`], summed over the same factors as the stored numbers), which
/// is the one measurement of the symmetry the integrals really have: the caller refuses the tensor
/// when it is not below its bound. Refuses, by name, complex orbitals and a packed Coulomb tensor
/// (no factors to restrict).
pub fn two_electron_blocked<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    c: &DMatrix<Complex<R>>,
    blocks: &dyn BlockRule,
) -> Result<(TwoBody<R>, BlockCut)> {
    if c.iter().any(|v| v.im != R::ZERO) {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "a {}-blocked tensor is stored for real orbitals; these orbitals are complex",
            blocks.noun()
        )));
    }
    let builder = real_packed(ctx, eri, c, Some(blocks), true)?;
    let cut = builder
        .cut()
        .ok_or_else(|| invalid("a blocked build has a cut"))?;
    Ok((builder.finish(), cut))
}

fn two_electron_with<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    c: &DMatrix<Complex<R>>,
    blocks: Option<&dyn BlockRule>,
) -> Result<TwoBody<R>> {
    if c.iter().any(|v| v.im != R::ZERO) {
        return TwoBody::from_dense(c.ncols(), four_with(ctx, eri, [c; 4], blocks)?);
    }
    Ok(real_packed(ctx, eri, c, blocks, false)?.finish())
}

/// Refuses the transformed factor `block` of a Cholesky or augmentation term that is not
/// symmetric: the packed element of an orbit stands for all eight permutations of it, which holds
/// only when `(pr|qs)` is symmetric in `p, r` (and in `q, s`) as the factor is. The asymmetry is
/// measured, as for a dense tensor, relative to the larger of 1 and the largest element of the
/// block, against [`PACK_ASYMMETRY`].
fn require_symmetric<R: MolecularReal>(block: &DMatrix<Complex<R>>, what: &str) -> Result<()> {
    let scale = block.iter().fold(R::ONE, |a, v| a.larger(v.re.hyp(v.im)));
    let mut asymmetry = R::ZERO;
    for p in 0..block.nrows() {
        for r in 0..p {
            let difference = block[(p, r)] - block[(r, p)];
            asymmetry = asymmetry.larger(difference.re.hyp(difference.im));
        }
    }
    let bound = packing_bound::<R>() * scale;
    if asymmetry > bound {
        return Err(invalid(format!(
            "{what} of real orbitals is not symmetric in its two orbitals ({:.3e}, \
             above the packing bound {:.3e}); the two-body tensor cannot be packed",
            asymmetry.report(),
            bound.report()
        )));
    }
    Ok(())
}

/// The packed builder of the real orbitals `c` over the factors of `eri`: the whole packed layout,
/// or (`compact`, which takes `blocks`) one triangle per pair class of `blocks`.
fn real_packed<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    c: &DMatrix<Complex<R>>,
    blocks: Option<&dyn BlockRule>,
    compact: bool,
) -> Result<PackedBuilder<R>> {
    let (m, n) = (eri.m(), c.ncols());
    if c.nrows() != m {
        return Err(invalid("MO transformation dimensions disagree"));
    }
    if let Some(blocks) = blocks {
        if blocks.orbitals() != n {
            return Err(invalid(format!(
                "a {}-selected transformation takes the orbitals the selection describes",
                blocks.noun()
            )));
        }
        if let Some(reason) = blocks.orbit_refusal() {
            return Err(invalid(reason));
        }
    }
    // A compact build is laid out by the rule's pair classes and takes no rule when it adds.
    let (rule, layout) = match (compact, blocks) {
        (true, Some(rule)) => (None, Some(rule)),
        (true, None) => return Err(invalid("a blocked tensor needs its selection")),
        (false, rule) => (rule, None),
    };
    let builder = |ctx: &Context| match layout {
        Some(rule) => PackedBuilder::blocked(ctx, n, rule),
        None => PackedBuilder::new(ctx, n),
    };
    if let Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let mut out = real_packed(ctx, base, c, blocks, compact)?;
        let _work = ctx.reserve(product(&[n.max(m), n.max(m), 16, 8])?)?;
        for (weight, factor) in correction.iter() {
            let weight = R::constant(weight);
            let left = R::pair_block(factor, c, c);
            require_symmetric(&left, "an augmentation factor")?;
            let right = R::pair_block(factor, c, c);
            out.add_selected(rule, |p, q, r, s| {
                (left[(p, r)] * weight * right[(q, s)]).re
            });
        }
        return Ok(out);
    }
    if let Some(rank) = eri.factor_count() {
        let _work = ctx.reserve(product(&[n.max(m), n.max(m), 16, 8])?)?;
        let mut out = builder(ctx)?;
        for column in 0..rank {
            let b = eri.factor(column).map(|v| Complex::new(v, R::ZERO));
            let left = c.adjoint() * &b * c;
            require_symmetric(&left, "a Cholesky factor")?;
            let right = c.adjoint() * b * c;
            out.add_selected(rule, |p, q, r, s| (left[(p, r)] * right[(q, s)]).re);
        }
        return Ok(out);
    }
    let dense = four_with(ctx, eri, [c; 4], blocks)?;
    let scale = dense
        .as_slice()
        .iter()
        .fold(R::ONE, |a, v| a.larger(v.re.hyp(v.im)));
    PackedBuilder::from_dense(ctx, n, dense.as_slice(), packing_bound::<R>() * scale)
}

/// The second-quantized model of a molecular reference: every number it holds is of the scalar
/// `R` of the calculation that built it.
pub struct Model<R: MolecularReal = f64> {
    pub m: usize,
    pub particles: [usize; 2],
    pub one: Buffer<Complex<R>>,
    /// The two-body tensor `<pq|rs>`, packed for real orbitals ([`TwoBody`]); readers go through
    /// [`Model::two_body`], which also refuses a factorized model.
    pub two: TwoBody<R>,
    pub constant: R,
    pub spinor: bool,
    pub orbital_indices: Vec<usize>,
    pub frozen_indices: Vec<usize>,
    /// Full source-MO rotation, shared by reduced models and density views.
    pub orbital_rotation: Option<std::sync::Arc<OrbitalRotation<R>>>,
    /// Complex crystal-momentum Bloch orbitals (`m_full x m_full` or `m_full x active`)
    /// when built with `crystal_orbitals="k-space"`.
    pub bloch_orbitals: Option<DMatrix<Complex<R>>>,
    pub orbital_symmetry_sets: Vec<Vec<usize>>,
    /// Verified Abelian point-/space-group orbital characters of the active orbitals (one per
    /// orbital of this model; [`Self::reduce`] keeps the active ones). A crystal reads them with
    /// its momentum; a molecule's are the signs of its point-group generators
    /// ([`super::irreps::OrbitalIrreps::point_symmetry`]). A spinor model's are its double
    /// group's. The ADAPT pool is pruned by them in `ModelProblem::problem_with`, for a spinor
    /// model (molecule or crystal) only when the method prunes.
    pub crystal_point_symmetry: Option<mandacaru_algebra::CrystalPointSymmetry>,
    /// The point-group irreps of the source orbitals ([`super::irreps`]) of a molecule's
    /// active-space model built with `symmetry` on; `None` when it was off, or for a periodic
    /// supercell. Indexed by source orbital, like `orbital_symmetry_sets`. The orbital selection
    /// never reads it; the quantum layer reads its presence to prune the pool, and its reason
    /// when the pool is not pruned.
    pub orbital_irreps: Option<std::sync::Arc<super::irreps::OrbitalIrreps>>,
    /// Whether the model's orbitals are in the frame adapted to the point group
    /// ([`super::MeanField::adapted_orbitals`]) and not in the lab frame of the reference.
    /// `frame_response` differentiates the lab-frame operators only, so an analytic force on such
    /// a model refuses ([`super::MeanField::require_lab_frame`]).
    pub frame_adapted: bool,
    /// The double-factorized two-body representation, when the model holds one instead of the
    /// dense tensor; `two` is then empty and every reader of it goes through
    /// [`Model::dense_two`], which refuses by name.
    pub factorized: Option<std::sync::Arc<super::double_factorized::DoubleFactorized<R>>>,
    /// The double-factorized two-body representation of a spinor model
    /// ([`super::spinor_factorized`]), held instead of the dense `(2m)^4` tensor; `two` is then
    /// empty and every reader of it goes through [`Model::dense_two`].
    pub spinor_factorized: Option<std::sync::Arc<super::spinor_factorized::SpinorFactorized<R>>>,
    /// `v_M` (Hartree) of the Hamiltonian the model was built from
    /// ([`super::MolecularIntegrals::exchange_madelung`]): added to the occupied levels of the
    /// model's MP2 denominators; zero for a molecule.
    pub exchange_madelung: R,
    /// What the build of an active space with `symmetry` on did about storing the two-body tensor
    /// per point-group irrep ([`super::two_body::TwoBodyBlocking`]); `None` when it was not asked
    /// (symmetry off, a periodic supercell, a model that was not built from integrals).
    pub two_body_blocking: Option<super::two_body::TwoBodyBlocking>,
    /// The degenerate levels `(energy in Hartree, degeneracy)` of a crystal's orbitals that no
    /// operator resolves: their frame is the eigensolver's, so a truncated ansatz on them
    /// depends on its choice. Empty for every other model.
    pub unframed_levels: Vec<(f64, usize)>,
    /// What the analytic force of a projection-based embedded model needs of the embedding;
    /// `None` for every other model.
    pub embedded: Option<Arc<crate::embedding::EmbeddedResponse<R>>>,
    _memory: Reservation,
}
pub struct OrbitalRotation<R: MolecularReal = f64> {
    pub matrix: DMatrix<Complex<R>>,
    pub occupations: Vec<R>,
    pub correlation_energy: R,
    /// How a local (DLPNO) selection was made; `None` for canonical MP2.
    pub local: Option<super::local_correlation::Selection>,
    pub(crate) _memory: Reservation,
}
impl<R: MolecularReal> Model<R> {
    /// This model in the scalar `S`: every number taken exactly into float64 and rounded once
    /// into `S`, every index, label and record carried over. A calculation handed to a problem of
    /// another precision runs in the problem's, on the reference and the model it was given.
    pub fn converted<S: MolecularReal>(&self, ctx: &Context) -> Result<Model<S>> {
        let n = if self.spinor { 2 * self.m } else { self.m };
        let to = |v: R| S::constant(v.widen());
        let rotation = match &self.orbital_rotation {
            Some(rotation) => {
                let (rows, cols) = rotation.matrix.shape();
                Some(Arc::new(OrbitalRotation {
                    matrix: rotation.matrix.map(|c| Complex::new(to(c.re), to(c.im))),
                    occupations: rotation.occupations.iter().map(|&v| to(v)).collect(),
                    correlation_energy: to(rotation.correlation_energy),
                    local: rotation.local.clone(),
                    _memory: ctx.reserve(
                        product(&[rows, cols, 2 * std::mem::size_of::<S>()])?
                            .checked_add(product(&[rows, std::mem::size_of::<S>()])?)
                            .ok_or(mandacaru_math::Error::Overflow)?,
                    )?,
                }))
            }
            None => None,
        };
        Ok(Model {
            m: self.m,
            particles: self.particles,
            one: super::two_body::convert_complex_buffer(ctx, &self.one)?,
            two: self.two.converted(ctx)?,
            constant: to(self.constant),
            spinor: self.spinor,
            orbital_indices: self.orbital_indices.clone(),
            frozen_indices: self.frozen_indices.clone(),
            orbital_rotation: rotation,
            bloch_orbitals: self
                .bloch_orbitals
                .as_ref()
                .map(|b| b.map(|c| Complex::new(to(c.re), to(c.im)))),
            orbital_symmetry_sets: self.orbital_symmetry_sets.clone(),
            crystal_point_symmetry: self.crystal_point_symmetry.clone(),
            orbital_irreps: self.orbital_irreps.clone(),
            frame_adapted: self.frame_adapted,
            factorized: match &self.factorized {
                Some(f) => Some(Arc::new(f.converted(ctx)?)),
                None => None,
            },
            spinor_factorized: match &self.spinor_factorized {
                Some(f) => Some(Arc::new(f.converted(ctx)?)),
                None => None,
            },
            exchange_madelung: to(self.exchange_madelung),
            two_body_blocking: self.two_body_blocking.clone(),
            unframed_levels: self.unframed_levels.clone(),
            embedded: self.embedded.as_ref().map(|e| Arc::new(e.converted())),
            _memory: ctx.reserve(product(&[n.max(1), n.max(1), 64])?)?,
        })
    }
    /// Refuse `what` on a spinor model whose spinors are labeled by the double group. The labels
    /// are read in a frame turned inside the degenerate clusters of the reference: a molecule's
    /// active space built with `symmetry` on carries that frame in its irreps, and a spinor
    /// crystal's Bloch orbitals are turned before its characters are verified (it carries no
    /// irreps, so its characters are the label). Such a model is not in the reference's frame, so
    /// every reader that pairs it with the reference (the analytic force, a density in the
    /// reference's orbitals) refuses it. A turned model whose clusters gave no character is
    /// labeled by nothing and is not refused here.
    pub fn require_reference_spinors(&self, what: &str) -> Result<()> {
        let turned = self
            .orbital_irreps
            .as_ref()
            .is_some_and(|irreps| irreps.spinors)
            || (self.spinor
                && self
                    .crystal_point_symmetry
                    .as_ref()
                    .is_some_and(|symmetry| {
                        symmetry.kind == mandacaru_algebra::PointGroupKind::Crystal
                    }));
        if turned {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "{what} is refused: a spinor model built with symmetry on (an active space's, or a \
                 spinor crystal's Bloch orbitals) has its degenerate spinors turned into \
                 eigenvectors of the double-group generators, so it is not in the reference's \
                 frame; build the model without symmetry"
            )));
        }
        Ok(())
    }
    pub fn new(
        ctx: &Context,
        m: usize,
        particles: [usize; 2],
        one: Buffer<Complex<R>>,
        two: Buffer<Complex<R>>,
        constant: R,
        spinor: bool,
    ) -> Result<Self> {
        let n = if spinor { 2 * m } else { m };
        if two.as_slice().len() != product(&[n, n, n, n])? {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Self::with_two(
            ctx,
            m,
            particles,
            one,
            TwoBody::from_dense(n, two)?,
            constant,
            spinor,
        )
    }
    /// A model over the two-body tensor `two` in the form its orbitals allow
    /// ([`two_electron`]). A packed tensor is a real spin-free one: a spinor model refuses it.
    pub fn with_two(
        ctx: &Context,
        m: usize,
        particles: [usize; 2],
        one: Buffer<Complex<R>>,
        two: TwoBody<R>,
        constant: R,
        spinor: bool,
    ) -> Result<Self> {
        let n = if spinor { 2 * m } else { m };
        if one.as_slice().len() != product(&[n, n])?
            || two.n() != n
            || (spinor && two.is_packed())
            || particles.iter().any(|p| *p > m)
            || !constant.is_finite_value()
        {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Ok(Self {
            m,
            particles,
            one,
            two,
            constant,
            spinor,
            orbital_indices: (0..n).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            orbital_irreps: None,
            frame_adapted: false,
            factorized: None,
            spinor_factorized: None,
            exchange_madelung: R::ZERO,
            two_body_blocking: None,
            unframed_levels: Vec::new(),
            embedded: None,
            _memory: ctx.reserve(product(&[n, n, 64])?)?,
        })
    }
    /// A spin-free model whose two-body part is the double factorization `factorized` (no
    /// `n^4` tensor is held).
    pub fn double_factorized(
        ctx: &Context,
        particles: [usize; 2],
        one: Buffer<Complex<R>>,
        factorized: super::double_factorized::DoubleFactorized<R>,
        constant: R,
    ) -> Result<Self> {
        let m = factorized.n;
        if one.as_slice().len() != product(&[m, m])?
            || particles.iter().any(|p| *p > m)
            || !constant.is_finite_value()
        {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Ok(Self {
            m,
            particles,
            one,
            two: TwoBody::empty(ctx)?,
            constant,
            spinor: false,
            orbital_indices: (0..m).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            orbital_irreps: None,
            frame_adapted: false,
            factorized: Some(std::sync::Arc::new(factorized)),
            spinor_factorized: None,
            exchange_madelung: R::ZERO,
            two_body_blocking: None,
            unframed_levels: Vec::new(),
            embedded: None,
            _memory: ctx.reserve(product(&[m, m, 64])?)?,
        })
    }
    /// The same spin-restricted model with its two-body part double factorized at `truncation`
    /// Hartree, from the Cholesky factors of its own real tensor (a crystal's model, whose
    /// integrals are not factors of molecular orbitals). The model of an embedded spin-orbit
    /// molecule is factorized from its spinor tensor ([`Self::spinor_pair_factorize`]).
    pub fn double_factorize(&self, ctx: &Context, truncation: f64) -> Result<Self> {
        if self.spinor {
            return self.spinor_pair_factorize(ctx, truncation);
        }
        let n = self.m;
        let two = self.two_body("a double factorization of the model")?;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        if two.get(p, q, r, s).im.mag() > R::IMAGINARY_TOLERANCE {
                            return Err(invalid(
                                "the double-factorized representation needs real orbitals",
                            ));
                        }
                    }
                }
            }
        }
        let eri = super::double_factorized::pair_eri(ctx, n, |p, r, q, s| two.get(p, q, r, s).re)?;
        let identity = DMatrix::<Complex<R>>::identity(n, n);
        let factorized = super::double_factorized::DoubleFactorized::from_eri(
            ctx, &eri, &identity, truncation, None,
        )?;
        let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
        one.as_mut_slice().copy_from_slice(self.one.as_slice());
        let mut out = Self::double_factorized(ctx, self.particles, one, factorized, self.constant)?;
        out.orbital_indices = self.orbital_indices.clone();
        out.frozen_indices = self.frozen_indices.clone();
        out.orbital_rotation = self.orbital_rotation.clone();
        out.bloch_orbitals = self.bloch_orbitals.clone();
        out.orbital_symmetry_sets = self.orbital_symmetry_sets.clone();
        out.crystal_point_symmetry = self.crystal_point_symmetry.clone();
        out.orbital_irreps = self.orbital_irreps.clone();
        out.frame_adapted = self.frame_adapted;
        out.exchange_madelung = self.exchange_madelung;
        out.unframed_levels = self.unframed_levels.clone();
        out.embedded = self.embedded.clone();
        Ok(out)
    }
    /// [`Self::double_factorize`] of an embedded spin-orbit model, from the factors of its own
    /// tensor by the spectrum of its pair matrix ([`super::spinor_pairs`]).
    fn spinor_pair_factorize(&self, ctx: &Context, truncation: f64) -> Result<Self> {
        if !self.embedded.as_deref().is_some_and(|d| d.spinor.is_some()) {
            return Err(invalid(
                "a spinor model is factorized from its integrals, not from its tensor",
            ));
        }
        let n = 2 * self.m;
        let two = self.two_body("a double factorization of the model")?;
        let factorized =
            super::spinor_pairs::PairSpectrum::new(ctx, n, |p, r, q, s| two.get(p, q, r, s))?
                .factorized(ctx, truncation)?;
        let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
        one.as_mut_slice().copy_from_slice(self.one.as_slice());
        let mut out =
            Self::spinor_double_factorized(ctx, self.particles, one, factorized, self.constant)?;
        out.orbital_indices = self.orbital_indices.clone();
        out.frozen_indices = self.frozen_indices.clone();
        out.orbital_rotation = self.orbital_rotation.clone();
        out.bloch_orbitals = self.bloch_orbitals.clone();
        out.orbital_symmetry_sets = self.orbital_symmetry_sets.clone();
        out.crystal_point_symmetry = self.crystal_point_symmetry.clone();
        out.orbital_irreps = self.orbital_irreps.clone();
        out.frame_adapted = self.frame_adapted;
        out.exchange_madelung = self.exchange_madelung;
        out.unframed_levels = self.unframed_levels.clone();
        out.embedded = self.embedded.clone();
        Ok(out)
    }
    /// A spinor model whose two-body part is the double factorization `factorized` (no `(2m)^4`
    /// tensor is held); `one` is `n x n` over its `n = 2m` spinors.
    pub fn spinor_double_factorized(
        ctx: &Context,
        particles: [usize; 2],
        one: Buffer<Complex<R>>,
        factorized: super::spinor_factorized::SpinorFactorized<R>,
        constant: R,
    ) -> Result<Self> {
        let n = factorized.n;
        if n % 2 != 0
            || one.as_slice().len() != product(&[n, n])?
            || particles.iter().any(|p| *p > n / 2)
            || !constant.is_finite_value()
        {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Ok(Self {
            m: n / 2,
            particles,
            one,
            two: TwoBody::empty(ctx)?,
            constant,
            spinor: true,
            orbital_indices: (0..n).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            orbital_irreps: None,
            frame_adapted: false,
            factorized: None,
            spinor_factorized: Some(std::sync::Arc::new(factorized)),
            exchange_madelung: R::ZERO,
            two_body_blocking: None,
            unframed_levels: Vec::new(),
            embedded: None,
            _memory: ctx.reserve(product(&[n, n, 64])?)?,
        })
    }
    /// The `metadata.two_body` record a saved Hamiltonian carries for a double-factorized
    /// model (energies in eV, see [`mandacaru_core::persistence::TwoBodyRecord`]); a dense one has none.
    pub fn two_body_record(&self) -> Option<serde_json::Value> {
        let (truncation, bound) = match (&self.factorized, &self.spinor_factorized) {
            (Some(f), _) => (f.truncation, f.error_bound),
            (None, Some(f)) => (f.truncation, f.error_bound),
            (None, None) => return None,
        };
        Some(serde_json::json!({
            "representation": "double-factorized",
            "truncation_ev": truncation * mandacaru_math::units::HARTREE_TO_EV,
            "error_bound_ev": bound.report() * mandacaru_math::units::HARTREE_TO_EV,
        }))
    }
    /// The name of the two-body representation: `"dense"` or `"double-factorized"`.
    pub fn representation(&self) -> &'static str {
        if self.factorized.is_some() || self.spinor_factorized.is_some() {
            "double-factorized"
        } else {
            "dense"
        }
    }
    /// Refuses a double-factorized model by name (`what` says who asked): for a reader of
    /// every tensor element. The analytic forces ask [`Self::require_factorized_force`] instead.
    pub fn require_dense(&self, what: &str) -> Result<()> {
        if self.factorized.is_some() || self.spinor_factorized.is_some() {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "{what} needs the dense two-body representation, and this model holds the \
                 double-factorized one; use two_body representation 'dense'"
            )));
        }
        Ok(())
    }
    /// Refuses the analytic force of a double-factorized model where its derivative does not
    /// exist (`supercell`: the integrals are a PAW-LCAO supercell's). Every route now has it:
    /// molecular, PAW-LCAO supercell (`Eri::Translated` via its orbit-block eigenprojector
    /// adjoint), and Bloch orbitals (`crystal_orbitals='k-space'`, scalar and complex spinor).
    pub fn require_factorized_force(&self, _supercell: bool) -> Result<()> {
        Ok(())
    }
    /// The two-body tensor, for a reader that needs its elements ([`TwoBody::get`],
    /// [`TwoBody::dense`]); refuses a double-factorized model by name rather than densifying it.
    pub fn two_body(&self, what: &str) -> Result<&TwoBody<R>> {
        self.require_dense(what)?;
        Ok(&self.two)
    }
    /// The dense `n^4` tensor as a slice, for a reader that needs one (expanded under a `ctx`
    /// reservation when the tensor is packed); refuses a double-factorized model by name.
    pub fn dense_two(&self, ctx: &Context, what: &str) -> Result<DenseView<'_, R>> {
        self.two_body(what)?.dense(ctx)
    }
    /// Frozen core and active subspace of a spinor model by Kramers pairs: pair `k` is the model
    /// slots `k` and `m + k`, the reference spinors `2k` and `2k + 1`. A frozen pair is fully
    /// occupied; every occupied pair (the half-filled one of an odd electron count included) is
    /// frozen or active, so the reference determinant keeps its slot layout. The one-body part
    /// takes `sum_i (g_piqi - g_piiq)` of the core spinors `i` and the constant `sum_i h_ii + 1/2
    /// sum_ij (g_ijij - g_ijji)`: a spinor has no spin factor.
    fn reduce_pairs(&self, ctx: &Context, frozen: &[usize], active: &[usize]) -> Result<Self> {
        let m = self.m;
        let electrons = self.particles[0] + self.particles[1];
        let mut seen = vec![false; m];
        for &k in frozen.iter().chain(active) {
            if k >= m || seen[k] {
                return Err(invalid(
                    "frozen/active Kramers pairs must be distinct valid pair indices",
                ));
            }
            seen[k] = true;
        }
        if active.is_empty()
            || frozen.iter().any(|&k| 2 * k + 1 >= electrons)
            || (0..electrons.div_ceil(2)).any(|k| !seen[k])
        {
            return Err(invalid(
                "a frozen Kramers pair must be fully occupied, every occupied pair must be frozen or active, and the active space must be nonempty",
            ));
        }
        let n = 2 * m;
        let core: Vec<usize> = frozen
            .iter()
            .copied()
            .chain(frozen.iter().map(|&k| m + k))
            .collect();
        let slots: Vec<usize> = active
            .iter()
            .copied()
            .chain(active.iter().map(|&k| m + k))
            .collect();
        let h = |p: usize, q: usize| self.one.as_slice()[p * n + q];
        let mut constant = self.constant;
        for &i in &core {
            constant += h(i, i).re;
        }
        let size = slots.len();
        let mut one = ctx.allocate(product(&[size, size])?)?;
        for (a, &p) in slots.iter().enumerate() {
            for (b, &q) in slots.iter().enumerate() {
                one.as_mut_slice()[a * size + b] = h(p, q);
            }
        }
        let rest = electrons - core.len();
        let mut result = if let Some(factorized) = &self.spinor_factorized {
            for part in factorized.pairings() {
                let leaf = &part.matrix;
                let trace: R = core.iter().map(|&i| leaf[(i, i)].re).sum();
                let exchange: R = core
                    .iter()
                    .flat_map(|&i| core.iter().map(move |&j| (i, j)))
                    .map(|(i, j)| leaf[(i, j)].norm_sqr())
                    .sum();
                constant += R::constant(0.5) * part.sign * (trace * trace - exchange);
                for (a, &p) in slots.iter().enumerate() {
                    for (b, &q) in slots.iter().enumerate() {
                        let mut value = leaf[(p, q)] * trace;
                        for &i in &core {
                            value -= leaf[(p, i)] * leaf[(i, q)];
                        }
                        one.as_mut_slice()[a * size + b] += value * part.sign;
                    }
                }
            }
            let reduced = factorized.reduce(ctx, &slots)?;
            Self::spinor_double_factorized(
                ctx,
                [rest.div_ceil(2), rest / 2],
                one,
                reduced,
                constant,
            )?
        } else {
            let two = self.two_body("a frozen-core reduction of the model")?;
            let g = |p: usize, q: usize, r: usize, s: usize| two.get(p, q, r, s);
            for &i in &core {
                for &j in &core {
                    constant += R::constant(0.5) * (g(i, j, i, j) - g(i, j, j, i)).re;
                }
            }
            for (a, &p) in slots.iter().enumerate() {
                for (b, &q) in slots.iter().enumerate() {
                    one.as_mut_slice()[a * size + b] += core
                        .iter()
                        .map(|&i| g(p, i, q, i) - g(p, i, i, q))
                        .sum::<Complex<R>>();
                }
            }
            let reduced = two.select(ctx, &slots)?;
            Self::with_two(
                ctx,
                active.len(),
                [rest.div_ceil(2), rest / 2],
                one,
                reduced,
                constant,
                true,
            )?
        };
        result.exchange_madelung = self.exchange_madelung;
        result.orbital_indices = slots.iter().map(|&i| self.orbital_indices[i]).collect();
        result.frozen_indices = self
            .frozen_indices
            .iter()
            .copied()
            .chain(core.iter().map(|&i| self.orbital_indices[i]))
            .collect();
        Ok(result)
    }
    /// Frozen doubly occupied spatial orbitals and an explicit active subspace; on a spinor model
    /// the indices are Kramers pairs ([`Self::reduce_pairs`]).
    pub fn reduce(&self, ctx: &Context, frozen: &[usize], active: &[usize]) -> Result<Self> {
        if active.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("active orbital indices must be strictly ascending so reference occupations keep their order"));
        }
        if self.spinor {
            return self.reduce_pairs(ctx, frozen, active);
        }
        let two = self.two_body("a frozen-core reduction of the model")?;
        let mut seen = vec![false; self.m];
        for &i in frozen.iter().chain(active) {
            if i >= self.m || seen[i] {
                return Err(invalid(
                    "frozen/active orbitals must be distinct valid indices",
                ));
            }
            seen[i] = true;
        }
        if frozen
            .iter()
            .any(|&i| i >= self.particles[0].min(self.particles[1]))
            || active.is_empty()
            || frozen.len() > self.particles[0].min(self.particles[1])
        {
            return Err(invalid(
                "frozen core requires doubly occupied orbitals and a nonempty active space",
            ));
        }
        if (0..self.particles[0].max(self.particles[1])).any(|i| !seen[i]) {
            return Err(invalid("occupied orbitals must be frozen or active"));
        }
        let m = self.m;
        let n = active.len();
        let h = |p, q| self.one.as_slice()[p * m + q];
        let g = |p, q, r, s| two.get(p, q, r, s);
        let mut constant = self.constant;
        let two_electrons = R::constant(2.);
        for &i in frozen {
            constant += two_electrons * h(i, i).re;
            for &j in frozen {
                constant += (g(i, j, i, j) * two_electrons - g(i, j, j, i)).re;
            }
        }
        let mut one = ctx.allocate(product(&[n, n])?)?;
        for (a, &p) in active.iter().enumerate() {
            for (b, &q) in active.iter().enumerate() {
                one.as_mut_slice()[a * n + b] = h(p, q)
                    + frozen
                        .iter()
                        .map(|&i| g(p, i, q, i) * two_electrons - g(p, i, i, q))
                        .sum::<Complex<R>>();
            }
        }
        let reduced = two.select(ctx, active)?;
        let mut result = Self::with_two(
            ctx,
            n,
            [
                self.particles[0] - frozen.len(),
                self.particles[1] - frozen.len(),
            ],
            one,
            reduced,
            constant,
            false,
        )?;
        result.exchange_madelung = self.exchange_madelung;
        result.orbital_indices = active.iter().map(|&i| self.orbital_indices[i]).collect();
        result.frozen_indices = self
            .frozen_indices
            .iter()
            .copied()
            .chain(frozen.iter().map(|&i| self.orbital_indices[i]))
            .collect();
        result.orbital_rotation = self.orbital_rotation.clone();
        result.bloch_orbitals = self.bloch_orbitals.clone();
        result.orbital_symmetry_sets = self.orbital_symmetry_sets.clone();
        // The characters are per orbital of this model: the reduced model keeps the active ones.
        result.crystal_point_symmetry = match &self.crystal_point_symmetry {
            None => None,
            Some(point) if point.n_orbitals() == self.m => Some(
                mandacaru_algebra::CrystalPointSymmetry::new(
                    point.labels.clone(),
                    point
                        .characters
                        .iter()
                        .map(|row| active.iter().map(|&p| row[p]).collect())
                        .collect(),
                )?
                .with_kind(point.kind),
            ),
            Some(point) => {
                return Err(invalid(format!(
                    "the point characters hold {} orbitals but the model has {}",
                    point.n_orbitals(),
                    self.m
                )))
            }
        };
        result.orbital_irreps = self.orbital_irreps.clone();
        result.frame_adapted = self.frame_adapted;
        result.unframed_levels = self.unframed_levels.clone();
        result.embedded = self.embedded.clone();
        Ok(result)
    }
    /// Lightweight descriptor holding only orbital index sets on `0..m` for canonical CPHF relaxation.
    pub fn canonical_view(ctx: &Context, m: usize, particles: [usize; 2]) -> Result<Self> {
        Ok(Self {
            m,
            particles,
            one: ctx.allocate(0)?,
            two: TwoBody::empty(ctx)?,
            constant: R::ZERO,
            spinor: false,
            orbital_indices: (0..m).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            orbital_irreps: None,
            frame_adapted: false,
            factorized: None,
            spinor_factorized: None,
            exchange_madelung: R::ZERO,
            two_body_blocking: None,
            unframed_levels: Vec::new(),
            embedded: None,
            _memory: ctx.reserve(64)?,
        })
    }
    /// The second-quantized terms of the model, as a list ([`Self::visit_fermion_terms`] collected).
    pub fn fermion_terms(&self) -> Result<Vec<(Vec<(usize, bool)>, Complex<R>)>> {
        let mut out = Vec::new();
        self.visit_fermion_terms(|ladders, coefficient| {
            out.push((ladders.to_vec(), coefficient));
            Ok(())
        })?;
        Ok(out)
    }
    /// Calls `visit` with each second-quantized term of the model, the constant first, then for
    /// each `(p, q)` its one-body term and the two-body terms `(p, q, r, s)` over `r` and `s`, in
    /// the order of [`Self::fermion_terms`]. Nothing is listed: a model of 25 orbitals has 1.5
    /// million such terms, and a builder that merges them as they come ([`Self::operator`]) holds
    /// only the distinct Pauli strings. A refusal of `visit` ends the walk.
    pub fn visit_fermion_terms(
        &self,
        mut visit: impl FnMut(&[(usize, bool)], Complex<R>) -> Result<()>,
    ) -> Result<()> {
        if let Some(factorized) = &self.spinor_factorized {
            visit(&[], Complex::new(self.constant, R::ZERO))?;
            let n = 2 * self.m;
            let pairings: Vec<_> = factorized.pairings().collect();
            let negligible = negligible_term::<R>();
            let half = R::constant(0.5);
            for p in 0..n {
                for q in 0..n {
                    let h = self.one.as_slice()[p * n + q];
                    if h.re.hyp(h.im) > negligible {
                        visit(&[(p, true), (q, false)], h)?;
                    }
                    for r in 0..n {
                        for s in 0..n {
                            let g: Complex<R> = pairings
                                .iter()
                                .map(|part| part.matrix[(p, r)] * part.matrix[(q, s)] * part.sign)
                                .sum();
                            if g.re.hyp(g.im) > negligible {
                                visit(&[(p, true), (q, true), (s, false), (r, false)], g * half)?;
                            }
                        }
                    }
                }
            }
            return Ok(());
        }
        let two = self.two_body("the fermion term list")?;
        for row in 0..self.dense_rows() {
            self.visit_dense_row(two, row, &mut visit)?;
        }
        Ok(())
    }
    /// The rows of the dense visit: the constant, then one row for each `(p, q)`. A row is the
    /// unit [`Self::operator`] forms on a lane; the visit is the rows in order.
    fn dense_rows(&self) -> usize {
        let n = if self.spinor { 2 * self.m } else { self.m };
        1 + n * n
    }
    /// An upper bound of the Pauli terms row `row` maps to: its fermion terms, at most 16 strings
    /// each (a product of four ladders of two strings, merged).
    fn dense_row_terms(&self, row: usize) -> usize {
        if row == 0 {
            return 1;
        }
        let n = if self.spinor { 2 * self.m } else { self.m };
        let spins = if self.spinor { 1 } else { 2 };
        (spins + spins * spins * n * n) * 16
    }
    /// The terms of row `row` of the dense visit ([`Self::dense_rows`]), in the order of
    /// [`Self::fermion_terms`]: row 0 is the constant, row `1 + p * n + q` the one-body term of
    /// `(p, q)` and the two-body terms `(p, q, r, s)` over `r` and `s`.
    fn visit_dense_row(
        &self,
        two: &TwoBody<R>,
        row: usize,
        visit: &mut impl FnMut(&[(usize, bool)], Complex<R>) -> Result<()>,
    ) -> Result<()> {
        if row == 0 {
            return visit(&[], Complex::new(self.constant, R::ZERO));
        }
        let n = if self.spinor { 2 * self.m } else { self.m };
        let (p, q) = ((row - 1) / n, (row - 1) % n);
        let negligible = negligible_term::<R>();
        let h = self.one.as_slice()[p * n + q];
        if h.re.hyp(h.im) > negligible {
            for spin in 0..if self.spinor { 1 } else { 2 } {
                visit(&[(p + spin * n, true), (q + spin * n, false)], h)?;
            }
        }
        for r in 0..n {
            for s in 0..n {
                let g = two.get(p, q, r, s);
                if g.re.hyp(g.im) > negligible {
                    for alpha in 0..if self.spinor { 1 } else { 2 } {
                        for beta in 0..if self.spinor { 1 } else { 2 } {
                            visit(
                                &[
                                    (p + alpha * n, true),
                                    (q + beta * n, true),
                                    (s + beta * n, false),
                                    (r + alpha * n, false),
                                ],
                                g * R::constant(0.5),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    pub fn operator(&self, ctx: &Context, mapping: &str) -> Result<Operator<R>> {
        if self.spinor && mapping == "parity_reduced" {
            return Err(invalid("GHF spinors do not have a fixed alpha parity"));
        }
        let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
        if let Some(factorized) = &self.factorized {
            return factorized.operator(ctx, &encoding, self.one.as_slice(), self.constant);
        }
        if let Some(factorized) = &self.spinor_factorized {
            return factorized.operator(ctx, &encoding, self.one.as_slice(), self.constant);
        }
        // The terms are merged as they are mapped, so only the distinct Pauli strings are held,
        // each reserved before it is stored (`OperatorBuilder`). The operator and its one-body
        // group merge in a first visit of the terms and the two-body group in a second: the
        // builder of the whole is finished (it keeps its merged terms alone) before the largest
        // builder of the two-body strings starts, so two merge maps of the size of the Hamiltonian
        // never exist together. Each builder takes its terms in the order of the visit, so its
        // sums have the bits of one visit that fed all three. A visit maps its rows on the
        // context's lanes and feeds the shards of the builders on lanes, each shard the terms of
        // its strings in the order of the rows ([`Self::feed`]).
        let n = encoding.n_qubits();
        let monomials = encoding.monomials::<R>(ctx)?;
        let two = self.two_body("the fermion term list")?;
        let mut whole = OperatorBuilder::<R>::new(ctx, n)?;
        let mut one_body = OperatorBuilder::<R>::new(ctx, n)?;
        let mut shards: Vec<_> = whole
            .shards_mut()
            .iter_mut()
            .zip(one_body.shards_mut())
            .collect();
        self.feed(
            ctx,
            two,
            &monomials,
            false,
            &mut shards,
            |(w, _)| w.index(),
            |(w, o), terms| {
                for &(term, one) in terms {
                    w.add(term)?;
                    if one {
                        o.add(term)?;
                    }
                }
                Ok(())
            },
        )?;
        drop(shards);
        let merging = ctx.stage("operator merge");
        let mut operator = whole.finish()?;
        let one_body = one_body.finish()?;
        drop(merging);
        let mut two_body = OperatorBuilder::<R>::new(ctx, n)?;
        let mut shards: Vec<_> = two_body.shards_mut().iter_mut().collect();
        self.feed(
            ctx,
            two,
            &monomials,
            true,
            &mut shards,
            |shard| shard.index(),
            |shard, terms| {
                for &(term, _) in terms {
                    shard.add(term)?;
                }
                Ok(())
            },
        )?;
        drop(shards);
        let merging = ctx.stage("operator merge");
        let two_body = two_body.finish()?;
        drop(merging);
        for group in [one_body, two_body] {
            if !group.terms.is_empty() {
                operator.decomposition.push(group);
            }
        }
        Ok(operator)
    }
    /// Maps the rows of the dense visit to Pauli terms and hands them to the shards of a builder
    /// (`two_body_only`: the second pass, which maps the four-ladder terms alone). The rows are
    /// fixed by the problem; a window of them is mapped at once on the context's lanes. Then each
    /// shard, one state of `shards` that names its place (`index(state)`, the shard of the
    /// builder it holds), takes the terms of its strings from the rows of the window in the order
    /// of the visit (`take(state, terms)`, a row's terms with whether each is one-body), the
    /// shards on separate lanes: a string belongs to one shard alone, so every coefficient is
    /// summed in the order of a serial visit whatever the lane count. The states must name every
    /// shard once. A window holds at most a quarter of the free budget (one row at least, which
    /// is the serial route), and each lane reserves its row's worst case before forming it.
    fn feed<S: Send>(
        &self,
        ctx: &Context,
        two: &TwoBody<R>,
        monomials: &Monomials<'_, R>,
        two_body_only: bool,
        shards: &mut [S],
        index: impl Fn(&S) -> usize + Sync,
        take: impl Fn(&mut S, &[(Term<R>, bool)]) -> Result<()> + Sync,
    ) -> Result<()> {
        let mut named = [false; OPERATOR_SHARDS];
        for state in shards.iter() {
            match named.get_mut(index(state)) {
                Some(seen) if !*seen => *seen = true,
                _ => return Err(invalid("the shards of a builder are not named once each")),
            }
        }
        if !named.iter().all(|seen| *seen) {
            return Err(invalid("the shards of a builder are not named once each"));
        }
        let rows = self.dense_rows();
        let widest = (0..rows).map(|row| self.dense_row_terms(row)).max();
        let per_row = product(&[widest.unwrap_or(1), size_of::<(Term<R>, bool)>()])?;
        let mut next = 0;
        while next < rows {
            let left = rows - next;
            let lanes = ctx.independent_lanes(left, per_row, usize::MAX);
            let held = (ctx.free_budget_bytes() / 4 / per_row.max(1)).max(1);
            let window = (lanes * WINDOW_ROWS_PER_LANE).min(held).min(left);
            let formed = {
                let _stage = ctx.stage("operator terms");
                ctx.map_independent_lanes(lanes.min(window), window, |i| {
                    self.map_row(ctx, two, monomials, next + i, two_body_only)
                })?
            };
            let _stage = ctx.stage("operator merge");
            ctx.run_lanes(Level::Threads, shards, |_, state| {
                let shard = index(state);
                for row in &formed {
                    take(state, row.shard(shard))?;
                }
                Ok(())
            })?;
            next += window;
        }
        Ok(())
    }
    /// The Pauli terms of row `row` of the dense visit, scaled by their fermion terms'
    /// coefficients and marked with whether their fermion term is one-body, in the order of the
    /// visit. The bytes are reserved at the row's bound before the list is allocated and cut to
    /// what the row holds.
    fn map_row(
        &self,
        ctx: &Context,
        two: &TwoBody<R>,
        monomials: &Monomials<'_, R>,
        row: usize,
        two_body_only: bool,
    ) -> Result<MappedRow<R>> {
        let bound = self.dense_row_terms(row);
        let mut memory = ctx.reserve(product(&[bound, size_of::<(Term<R>, bool)>()])?)?;
        let mut terms = Vec::new();
        terms
            .try_reserve_exact(bound)
            .map_err(|_| mandacaru_math::Error::Allocation)?;
        let mut workspace = monomials.workspace(ctx)?;
        self.visit_dense_row(two, row, &mut |ladders, coefficient| {
            let four = ladders.len() == 4;
            if two_body_only && !four {
                return Ok(());
            }
            let one_body = !ladders.is_empty() && !four;
            let mapped = monomials.map_into(ctx, ladders, &mut workspace)?;
            // A product of at most four ladders has at most 16 strings, which is the bound.
            if terms.len() + mapped.len() > bound {
                return Err(invalid(
                    "a row of fermion terms maps to more Pauli terms than its bound",
                ));
            }
            terms.extend(mapped.iter().map(|t| {
                (
                    Term {
                        coefficient: t.coefficient * coefficient,
                        ..*t
                    },
                    one_body,
                )
            }));
            Ok(())
        })?;
        terms.shrink_to_fit();
        let bytes = product(&[terms.len(), size_of::<(Term<R>, bool)>()])?;
        memory.shrink_to(bytes)?;
        // Grouped by shard, stably: the order of the visit inside a shard is what fixes the sums.
        let shards = OPERATOR_SHARDS;
        let mut starts = vec![0usize; shards + 1];
        for (term, _) in &terms {
            starts[OperatorBuilder::shard_of(term) + 1] += 1;
        }
        for shard in 0..shards {
            starts[shard + 1] += starts[shard];
        }
        let Some(&filler) = terms.first() else {
            return Ok(MappedRow {
                terms,
                starts,
                _memory: memory,
            });
        };
        memory.absorb(ctx.reserve(bytes)?)?;
        let mut grouped = Vec::new();
        grouped
            .try_reserve_exact(terms.len())
            .map_err(|_| mandacaru_math::Error::Allocation)?;
        grouped.resize(terms.len(), filler);
        let mut cursor = starts.clone();
        for entry in &terms {
            let shard = OperatorBuilder::shard_of(&entry.0);
            grouped[cursor[shard]] = *entry;
            cursor[shard] += 1;
        }
        drop(terms);
        memory.shrink_to(bytes)?;
        Ok(MappedRow {
            terms: grouped,
            starts,
            _memory: memory,
        })
    }

    /// Return `true` iff every non-negligible 1- and 2-body matrix element of this active model
    /// conserves unit-modulus orbital characters `chars` (`len == m`, or `2 * m` for spinors).
    pub fn conserves_point_characters(&self, chars: &[C64]) -> bool {
        let m = if self.spinor { 2 * self.m } else { self.m };
        if chars.len() != m {
            return false;
        }
        // The characters are a label table of the point group, rounded once into the scalar of
        // the model; an element counts as nonzero above 1e-8 Hartree as entered, and never below
        // 64 rounding units of the scalar.
        let chars: Vec<Complex<R>> = chars
            .iter()
            .map(|c| Complex::new(R::constant(c.re), R::constant(c.im)))
            .collect();
        let element = raised_tolerance::<R>(1e-8, 64);
        let character = R::constant(1e-4);
        let unity = Complex::new(R::ONE, R::ZERO);
        let magnitude = |v: Complex<R>| v.re.hyp(v.im);
        let one = self.one.as_slice();
        for p in 0..m {
            for q in 0..m {
                if magnitude(one[p * m + q]) > element
                    && magnitude(chars[p].conj() * chars[q] - unity) > character
                {
                    return false;
                }
            }
        }
        let leaves: Option<Vec<(R, DMatrix<Complex<R>>)>> = if let Some(df) = &self.factorized {
            Some(df.pairings().map(|p| (p.sign, p.matrix)).collect())
        } else {
            self.spinor_factorized
                .as_ref()
                .map(|df| df.pairings().map(|p| (p.sign, p.matrix)).collect())
        };
        if let Some(leaves) = leaves {
            for p in 0..m {
                for r in 0..m {
                    for q in 0..m {
                        for s in 0..m {
                            let val: Complex<R> = leaves
                                .iter()
                                .map(|(sign, mat)| mat[(p, r)] * mat[(q, s)] * *sign)
                                .sum();
                            if magnitude(val) > element
                                && magnitude(
                                    chars[p].conj() * chars[q].conj() * chars[r] * chars[s] - unity,
                                ) > character
                            {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }
        let two = &self.two;
        if two.n() != m {
            return false;
        }
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        if magnitude(two.get(p, q, r, s)) > element
                            && magnitude(
                                chars[p].conj() * chars[q].conj() * chars[r] * chars[s] - unity,
                            ) > character
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}
