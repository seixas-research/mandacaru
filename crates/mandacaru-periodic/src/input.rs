//! Validated portable density-independent crystal data. No Python dependency.
use super::invalid;
use crate::node_map::NodeMap;
use mandacaru_math::Real;
use mandacaru_math::{archive::Archive, storage::ComplexSamples, storage::Precision};
use mandacaru_math::{
    linalg::eigen, product, Buffer, Context, Reservation, Result, SpatialGrid, C64,
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use serde_json::Value;
use std::collections::BTreeMap;

pub enum InputArray {
    Real(Buffer<f64>),
    Complex(Buffer<C64>),
    Indices(Buffer<u64>),
    Samples(ComplexSamples),
}
#[derive(Default)]
pub struct InputArrays(pub BTreeMap<String, InputArray>);
impl InputArrays {
    fn samples(
        &mut self,
        ctx: &Context,
        v: &Value,
        n: usize,
        precision: Precision,
    ) -> Result<ComplexSamples> {
        if let Some(key) = v.as_str() {
            let samples = match self.0.remove(key) {
                Some(InputArray::Samples(samples)) => samples,
                Some(InputArray::Complex(values)) => ComplexSamples::Float64(values),
                _ => {
                    return Err(invalid(format!(
                        "missing or invalid Bloch sample array {key}"
                    )))
                }
            };
            if samples.len() != n || !samples.finite() {
                return Err(invalid("Bloch samples have invalid dimensions or values"));
            }
            return samples.into_precision(ctx, precision);
        }
        ComplexSamples::Float64(complex(ctx, v, n, "Bloch samples")?).into_precision(ctx, precision)
    }
    fn real(&mut self, ctx: &Context, v: &Value, n: usize, name: &str) -> Result<Buffer<f64>> {
        if let Some(key) = v.as_str() {
            if let Some(InputArray::Real(out)) = self.0.remove(key) {
                if out.as_slice().len() == n && out.as_slice().iter().all(|x| x.is_finite()) {
                    return Ok(out);
                }
            }
            return Err(invalid(format!(
                "{name}: missing or invalid real array {key}"
            )));
        }
        real(ctx, v, n, name)
    }
    fn complex(&mut self, ctx: &Context, v: &Value, n: usize, name: &str) -> Result<Buffer<C64>> {
        if let Some(key) = v.as_str() {
            if let Some(InputArray::Complex(out)) = self.0.remove(key) {
                if out.as_slice().len() == n
                    && out
                        .as_slice()
                        .iter()
                        .all(|x| x.re.is_finite() && x.im.is_finite())
                {
                    return Ok(out);
                }
            }
            return Err(invalid(format!(
                "{name}: missing or invalid complex array {key}"
            )));
        }
        complex(ctx, v, n, name)
    }
}
/// The crystal snapshot's metadata text, kept for `Crystal::save`: in memory, or in the scratch
/// folder when it reaches the context's offload threshold, so a long SCF carries no copy of it.
enum Source {
    Resident(String),
    Archived(Archive<u8>),
}
impl Source {
    fn keep(ctx: &Context, text: &str) -> Result<Self> {
        if ctx.offloads(text.len()) {
            let bytes = text.as_bytes();
            Ok(Self::Archived(Archive::create(ctx, bytes.len(), |i| {
                Ok(bytes[i])
            })?))
        } else {
            Ok(Self::Resident(text.to_string()))
        }
    }
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident(text) => text.len(),
            Self::Archived(_) => 0,
        }
    }
    fn text(&self, ctx: &Context) -> Result<String> {
        match self {
            Self::Resident(text) => Ok(text.clone()),
            Self::Archived(bytes) => {
                let _reading = ctx.reserve(bytes.len())?;
                let mut text = vec![0u8; bytes.len()];
                bytes.read_range_into(0, &mut text)?;
                String::from_utf8(text).map_err(|_| invalid("the crystal metadata text is damaged"))
            }
        }
    }
}
/// One k-point of a crystal in the scalar `R` the crystal is solved in: the vectors are the
/// geometry's (float64, an outside interface), the weight and the matrices are `R`.
pub struct KPoint<R: Real = f64> {
    pub k: [f64; 3],
    pub fractional: [f64; 3],
    pub weight: R,
    pub psi: ComplexSamples,
    pub overlap: DMatrix<Complex<R>>,
    pub fixed: DMatrix<Complex<R>>,
    pub projections: DMatrix<Complex<R>>,
    /// The projections on the dual projectors, `C_raw G` ([`crate::projector_carry`]): present at
    /// float32 in a raw projector basis, where the exact sphere terms are formed from them (their
    /// entries are as large as the electrons, the raw ones as large as `cond(V)` times that).
    pub dual_projections: Option<DMatrix<Complex<R>>>,
    pub lowdin: DMatrix<Complex<R>>,
    pub spin_orbit: Option<DMatrix<Complex<R>>>,
}
/// A crystal in the scalar `R` (`f64` or `f32`): the grid tables, the moment blocks and the
/// matrices of its k-points are `R`, so a crystal solved at one precision never holds the other.
pub struct Crystal<R: Real = f64> {
    /// Which crystal this is, for the results that keep what they solved with it
    /// ([`super::kept_bands`]): drawn once when it is built, never reused in the process.
    pub(crate) identity: super::kept_bands::Identity,
    /// The geometry tables a force and a stress of this crystal share across calls
    /// ([`crate::response::Cache`]); dropped with the crystal.
    pub(crate) response_tables: super::response::Cache,
    /// The exact one-center Hartree of the spheres ([`super::sphere_hartree`]), built on first
    /// use from the setup block.
    pub(crate) sphere: std::sync::OnceLock<std::sync::Arc<super::sphere_hartree::SphereHartree<R>>>,
    /// Cached compensation pair shapes `T_a(G; k_diff)` keyed by quantized `k_diff`, kept in RAM
    /// up to 128 MiB total and spilled automatically to RAII temporary scratch files when larger.
    pub(crate) pair_shapes_cache: std::sync::Arc<
        std::sync::Mutex<std::collections::HashMap<[i64; 3], std::sync::Arc<ComplexSamples>>>,
    >,
    /// Cached screened-exchange reciprocal kernels `v^omega(G + kappa)` keyed by
    /// `(quantized kappa, weight_bits, omega_bits, exxdiv_tag)`.
    pub(crate) exchange_kernel_cache: std::sync::Arc<
        std::sync::Mutex<
            std::collections::HashMap<([i64; 3], u64, u64, u8), std::sync::Arc<Vec<R>>>,
        >,
    >,
    pub context: Context,
    pub grid: SpatialGrid,
    pub m: usize,
    pub p: usize,
    pub channels: usize,
    pub points: Vec<KPoint<R>>,
    pub blocks: Buffer<Complex<R>>,
    pub core: Buffer<R>,
    pub core_tau: Option<Buffer<R>>,
    pub precision: Precision,
    pub initial: Buffer<R>,
    pub initial_m: Buffer<R>,
    pub initial_q: Buffer<Complex<R>>,
    pub kernel: Buffer<R>,
    pub xc_wave: Buffer<R>,
    pub phase: Buffer<Complex<R>>,
    pub kerker: Buffer<R>,
    pub ion: Buffer<Complex<R>>,
    pub hats: ComplexSamples,
    pub u: Buffer<Complex<R>>,
    pub uion: Buffer<Complex<R>>,
    pub linear: Buffer<Complex<R>>,
    pub eion: R,
    pub ion_constant: R,
    pub constant: R,
    pub reference: R,
    pub electrons: R,
    pub spins: usize,
    pub spinor: bool,
    pub time_reversal: bool,
    pub functional: String,
    pub relativistic: bool,
    /// How each symmetry operation the density is averaged with moves the grid nodes (the images
    /// are computed, never stored: the file holds them as one table per operation).
    pub permutations: Vec<NodeMap>,
    /// For a collinear magnet whose operations include spin flips: per operation of
    /// `permutations`, whether it exchanges the up and down channels, so that the density, the
    /// kinetic-energy density and the potentials are averaged with the exchange
    /// (`solver::sym_spin_fields`). `None` when no operation does, which is what a snapshot
    /// without the entry means. It is part of the crystal, not of the `setup` block a derivative
    /// engine may set aside: a crystal that lost it would converge to another state.
    pub spin_flip: Option<Vec<bool>>,
    pub qsym: Buffer<Complex<R>>,
    /// DFT+U shells, when the snapshot carries a `hubbard` object.
    pub hubbard: Option<super::hubbard::Spec>,
    /// The PAW spheres of a hybrid crystal (its `sites` block); `None` for a semilocal one. Shared
    /// by the crystal and the crystal it is converted to ([`Crystal::converted`]).
    pub hybrid: Option<std::sync::Arc<super::hybrid_setup::Hybrid>>,
    /// The `setup` block (radial tables, function and projector lists, symmetry operations) the
    /// derivative engines rebuild the geometry from; `None` for a snapshot written without it.
    pub description: Option<super::description::Description>,
    /// Why the setup cannot be described (a `setup` block carrying `unavailable`), if so.
    pub description_unavailable: Option<String>,
    /// Implicit solvation continuum model (SCCS), if enabled.
    pub solvent: Option<super::solvation::SolventModel>,
    pub electric_field: Option<super::electric_field::ElectricFieldSpec>,
    /// Exact excess electron count $N_e - N_e^0$ during GC-DFT SCF (stored as `f64::to_bits`).
    pub(crate) solvation_excess_electrons: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The Coulomb interaction of a cluster alone in its box (`PeriodicSetup::with_open_boundaries`):
    /// the solver of the box's charge in open space, which replaces the product with `kernel` in
    /// the Hartree solve, the moments and the force weights. `None` for a periodic crystal.
    pub(crate) open: Option<std::sync::Arc<super::solver::open::OpenCoulomb<R>>>,
    /// The last solved solvent potential, the starting point of the next solve (the SCF and the
    /// GC-DFT loop change it little between calls). Empty until the first solve.
    pub(crate) solvation_guess: std::sync::Arc<std::sync::Mutex<Vec<f64>>>,
    /// Cached `(density_fingerprint, SolvationState)` from the most recent GPE solve so energy
    /// evaluation and reporting reuse the converged state without redundant GPE solves.
    pub(crate) solvation_cache:
        std::sync::Arc<std::sync::Mutex<Option<(u64, super::solvation::SolvationState)>>>,
    /// The k-points of `points` this process holds: all of them, unless the crystal was built
    /// on a group of ranks ([`crate::setup::PeriodicSetup::build_on`]), where the points of the
    /// other ranks are placeholders that keep their labels and carry no matrices.
    pub(crate) share: super::ranks::Share,
    source: Source,
    _memory: Reservation,
}
pub(super) fn number(v: &Value, name: &str) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("{name} must be finite")))
}
pub(super) fn count(v: &Value, name: &str) -> Result<usize> {
    v.as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid(format!("{name} must be a nonnegative integer")))
}
pub(super) fn real(ctx: &Context, v: &Value, n: usize, name: &str) -> Result<Buffer<f64>> {
    let values = v
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or_else(|| invalid(format!("{name} must contain {n} values")))?;
    let mut out = ctx.allocate(n)?;
    for (a, b) in out.as_mut_slice().iter_mut().zip(values) {
        *a = number(b, name)?;
    }
    Ok(out)
}
pub(super) fn complex(ctx: &Context, v: &Value, n: usize, name: &str) -> Result<Buffer<C64>> {
    let values = v
        .as_array()
        .filter(|v| v.len() == n)
        .ok_or_else(|| invalid(format!("{name} must contain {n} complex pairs")))?;
    let mut out = ctx.allocate(n)?;
    for (a, b) in out.as_mut_slice().iter_mut().zip(values) {
        let pair = b
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or_else(|| invalid(format!("{name} needs [real,imaginary] pairs")))?;
        *a = C64::new(number(&pair[0], name)?, number(&pair[1], name)?);
    }
    Ok(out)
}
fn vector(v: &Value, name: &str) -> Result<[f64; 3]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| invalid(format!("invalid {name}")))?;
    Ok([
        number(&a[0], name)?,
        number(&a[1], name)?,
        number(&a[2], name)?,
    ])
}
fn hermitian(a: &DMatrix<C64>, name: &str) -> Result<()> {
    let scale = a.iter().map(|v| v.norm()).fold(1f64, f64::max);
    if (a - a.adjoint()).iter().any(|v| v.norm() > 1e-10 * scale) {
        return Err(invalid(format!("{name} must be Hermitian")));
    }
    Ok(())
}
pub fn kpoint(
    ctx: &Context,
    value: &Value,
    m: usize,
    p: usize,
    n: usize,
    precision: Precision,
) -> Result<KPoint> {
    kpoint_arrays(ctx, value, m, p, n, &mut InputArrays::default(), precision)
}
pub fn kpoint_arrays(
    ctx: &Context,
    value: &Value,
    m: usize,
    p: usize,
    n: usize,
    arrays: &mut InputArrays,
    precision: Precision,
) -> Result<KPoint> {
    let psi = arrays.samples(ctx, &value["psi"], product(&[m, n])?, precision)?;
    let overlap = arrays.complex(ctx, &value["overlap"], product(&[m, m])?, "overlap")?;
    let overlap = DMatrix::from_row_slice(m, m, overlap.as_slice());
    hermitian(&overlap, "overlap")?;
    let fixed = arrays.complex(ctx, &value["fixed"], product(&[m, m])?, "fixed Hamiltonian")?;
    let fixed = DMatrix::from_row_slice(m, m, fixed.as_slice());
    hermitian(&fixed, "fixed Hamiltonian")?;
    let projections = arrays.complex(
        ctx,
        &value["projections"],
        product(&[m, p])?,
        "projector overlaps",
    )?;
    let projections = DMatrix::from_row_slice(m, p, projections.as_slice());
    let (s, c) = eigen(overlap.clone())?;
    if s[0] <= 1e-10 {
        return Err(invalid("periodic overlap is singular or indefinite"));
    }
    let lowdin =
        &c * DMatrix::from_diagonal(&DVector::from_iterator(
            m,
            s.iter().map(|s| C64::new(1. / s.sqrt(), 0.)),
        )) * c.adjoint();
    let spin_orbit = if value["spin_orbit"].is_null() {
        None
    } else {
        let values = arrays.complex(
            ctx,
            &value["spin_orbit"],
            product(&[2, m, 2, m])?,
            "spin-orbit Hamiltonian",
        )?;
        let matrix = DMatrix::from_row_slice(2 * m, 2 * m, values.as_slice());
        hermitian(&matrix, "spin-orbit Hamiltonian")?;
        Some(matrix)
    };
    Ok(KPoint {
        k: vector(&value["k"], "Cartesian k-point")?,
        fractional: vector(&value["fractional"], "fractional k-point")?,
        weight: number(&value["weight"], "k-point weight")?,
        psi,
        overlap,
        fixed,
        projections,
        dual_projections: None,
        lowdin,
        spin_orbit,
    })
}
/// What `serde_json` can take to parse `source` into a [`Value`] tree, read off the text.
///
/// Every array element and object member is one node, and each separator or opening bracket
/// ends or starts one, so the node count is at most the count of `,`, `[` and `{` plus the
/// root. A node is charged three `Value`s: the array holding it doubles its capacity, and for
/// a moment the old and the new buffer both exist. An object member also holds a key and a
/// tree entry, charged [`MEMBER_BYTES`] on top (counted by `:`), and the strings hold at most
/// the text itself. A separator inside a string raises the bound and never lowers it.
///
/// This is a bound from the structure of the text, not a multiple of its length. The densest
/// possible text (one-digit numbers) costs 48 bytes per text byte here, more than the flat 32 it
/// replaces, so a pathological file is charged more and refused sooner; a real crystal file of
/// 19-character numbers costs about 9 (NiO 348 MB for 39.5 MB of text, against 1263 MB), which
/// is what the counting-allocator test of `tests/periodic_load_memory.rs` pins against the heap.
fn tree_bytes(source: &str) -> Result<usize> {
    const MEMBER_BYTES: usize = 192;
    let (mut nodes, mut members) = (1usize, 0usize);
    for byte in source.bytes() {
        match byte {
            b',' | b'[' | b'{' => nodes += 1,
            b':' => members += 1,
            _ => {}
        }
    }
    product(&[nodes, 3 * std::mem::size_of::<Value>()])?
        .checked_add(product(&[members, MEMBER_BYTES])?)
        .and_then(|bytes| bytes.checked_add(source.len()))
        .ok_or(mandacaru_math::Error::Overflow)
}

/// Whether `-k` of listed point `q` is listed too (or `q` is its own partner, a
/// time-reversal-invariant point), modulo the reciprocal lattice in fractional coordinates.
pub(super) fn has_partner<R: Real>(points: &[KPoint<R>], q: usize) -> bool {
    const TOLERANCE: f64 = 1e-8;
    let k = points[q].fractional;
    points.iter().any(|other| {
        (0..3).all(|i| {
            let sum = k[i] + other.fractional[i];
            (sum - sum.round()).abs() < TOLERANCE
        })
    })
}

/// The periodic exact exchange sums over the whole mesh: it takes `Crystal::points` as that mesh
/// or as its time-reversal half (every listed point stands for itself and `-k`, its states at
/// `-k` the conjugate ones, `screened_exchange::occupied_states`). So the listed points, with
/// each one missing its partner counted twice, must have equal weights, and no symmetry table may
/// stand beside several points (an irreducible wedge of the point group would give a wrong
/// energy and wrong bands with no error). One Gamma point is complete whatever the table says.
pub(super) fn hybrid_needs_a_complete_mesh<R: Real>(
    points: &[KPoint<R>],
    permutations: usize,
) -> Result<()> {
    // A table of more than the identity is the point-group reduction of the mesh: the
    // exchange rotates the states of every listed point to the rest of its star
    // (`star::Reduction`, which also checks the weights against the stars).
    if permutations > 1 {
        return Ok(());
    }
    let unfolded = |q: usize| {
        let weight = points[q].weight.report();
        if has_partner(points, q) {
            weight
        } else {
            0.5 * weight
        }
    };
    let first = if points.is_empty() { 0. } else { unfolded(0) };
    let uniform = (0..points.len()).all(|q| (unfolded(q) - first).abs() < 1e-10);
    if uniform && (permutations <= 1 || points.len() == 1) {
        return Ok(());
    }
    Err(mandacaru_math::Error::Unsupported(
        "a hybrid functional needs the whole k mesh or its time-reversal half: its exact \
         exchange sums over the listed k-points (each one without its -k standing for both), and \
         these are a point-group reduction of the mesh or have unequal weights. The Mandacaru \
         setup reduces a hybrid's mesh by time reversal alone; a crystal from another source must \
         list every point of its mesh or of that half"
            .into(),
    ))
}

/// Components to assemble a [`Crystal`] directly from Rust setup engines.
pub struct CrystalComponents<R: Real = f64> {
    pub grid: SpatialGrid,
    pub m: usize,
    pub p: usize,
    pub channels: usize,
    pub points: Vec<KPoint<R>>,
    pub blocks: Buffer<Complex<R>>,
    pub core: Buffer<R>,
    pub core_tau: Option<Buffer<R>>,
    pub precision: Precision,
    pub initial: Buffer<R>,
    pub initial_m: Buffer<R>,
    pub initial_q: Buffer<Complex<R>>,
    pub kernel: Buffer<R>,
    pub xc_wave: Buffer<R>,
    pub phase: Buffer<Complex<R>>,
    pub kerker: Buffer<R>,
    pub ion: Buffer<Complex<R>>,
    pub hats: ComplexSamples,
    pub u: Buffer<Complex<R>>,
    pub uion: Buffer<Complex<R>>,
    pub linear: Buffer<Complex<R>>,
    pub eion: R,
    pub ion_constant: R,
    pub constant: R,
    pub reference: R,
    pub electrons: R,
    pub spins: usize,
    pub spinor: bool,
    pub time_reversal: bool,
    pub functional: String,
    pub relativistic: bool,
    pub permutations: Vec<NodeMap>,
    /// Per operation of `permutations`, whether it exchanges the two spin channels; `None` when
    /// none does (see [`Crystal::spin_flip`]).
    pub spin_flip: Option<Vec<bool>>,
    pub qsym: Buffer<Complex<R>>,
    pub hubbard: Option<super::hubbard::Spec>,
    pub hybrid: Option<super::hybrid_setup::Hybrid>,
    pub description: Option<super::description::Description>,
    pub description_unavailable: Option<String>,
    pub solvent: Option<super::solvation::SolventModel>,
    pub electric_field: Option<super::electric_field::ElectricFieldSpec>,
}

impl<R: Real> CrystalComponents<R> {
    /// The components of a crystal solved in `R`: the calculation's precision is `R`'s and the
    /// Bloch samples are stored at it.
    pub(crate) fn stored_in_scalar(&mut self, ctx: &Context) -> Result<()> {
        self.precision = R::PRECISION;
        for point in &mut self.points {
            let psi =
                std::mem::replace(&mut point.psi, ComplexSamples::zeros(ctx, R::PRECISION, 0)?);
            point.psi = psi.into_precision(ctx, R::PRECISION)?;
        }
        Ok(())
    }
}

impl<R: Real> Crystal<R> {
    /// Refuses, before any SCF, a DFT+U table the crystal's symmetry operations cannot complete
    /// (see `hubbard_symmetry`).
    fn check_hubbard_symmetry(&self) -> Result<()> {
        if let Some(spec) = &self.hubbard {
            super::hubbard_symmetry::Averager::for_crystal(spec, self)?;
        }
        Ok(())
    }

    /// Charge and three magnetization components for a spinor density.
    pub fn field_channels(&self) -> usize {
        if self.spinor && !self.time_reversal {
            4
        } else {
            self.spins
        }
    }

    /// How many of the symmetry operations the crystal averages with exchange the two spin
    /// channels (a collinear magnet's spin flips); 0 when none does. The one owner of the fact:
    /// the run log and the readers of spin-resolved data ask it here.
    pub fn flipped_operations(&self) -> usize {
        self.spin_flip
            .as_ref()
            .map_or(0, |flags| flags.iter().filter(|&&flag| flag).count())
    }

    /// Refuses, by name, a readout that follows ONE spin channel (`what`) on a crystal whose
    /// operations exchange the two. Its k points are the representatives of the stars of all the
    /// operations, and their weights count each star member once for the two channels together:
    /// the spin-up values of a member reached by an exchanging operation are the representative's
    /// spin-down values, so a per-spin sum with those weights is wrong, and only the spin-summed
    /// quantities are right.
    pub fn require_spin_summed(&self, what: &str) -> Result<()> {
        if self.flipped_operations() == 0 {
            return Ok(());
        }
        Err(mandacaru_math::Error::Unsupported(format!(
            "{what} follows one spin channel, but the k points of this crystal are the \
             representatives of stars reached by operations that exchange the two channels, and \
             their weights are valid for spin-summed quantities only: use symmetry=False or \
             symmetry='time_reversal' for per-spin eigenvalues and occupations"
        )))
    }

    /// Number of bands in each independently diagonalized spin block.
    pub fn bands(&self) -> usize {
        self.m * if self.spinor { 2 } else { 1 }
    }
    pub fn degeneracy(&self) -> f64 {
        mandacaru_math::derived::level_degeneracy(self.spins, self.spinor)
    }

    /// Refuses a crystal whose share counts another number of k-points than it lists: a sum
    /// over the points the share owns would drop the others without any other symptom.
    pub(crate) fn require_listed_share(&self) -> Result<()> {
        if self.share.total == self.points.len() {
            return Ok(());
        }
        Err(mandacaru_math::Error::Invalid(format!(
            "this crystal lists {} k-points but its share counts {} (it owns {}..{}): replace the \
             list with `Crystal::list_points`, which keeps the share with it",
            self.points.len(),
            self.share.total,
            self.share.points.start,
            self.share.points.end
        )))
    }

    /// Refuses a crystal built for another rank or group size than `ranks`, or whose share does
    /// not count the points it lists.
    pub(crate) fn agree(&self, ranks: mandacaru_communications::Ranks<'_>) -> Result<()> {
        self.require_listed_share()?;
        self.share.agree(ranks)
    }

    /// Refuses a crystal that holds only its share of the k-points (built on a group of ranks)
    /// where `what` needs every point: the other ranks' points carry no matrices, so a routine
    /// that visits all of them would calculate another crystal without any other symptom.
    pub(crate) fn require_whole(&self, what: &str) -> Result<()> {
        self.require_listed_share()?;
        self.require_own_every_point(what)
    }

    /// [`Crystal::require_whole`] without the check of the share's count: the share is the
    /// rank's block of the points, and this rank's block is all of them.
    pub(crate) fn require_own_every_point(&self, what: &str) -> Result<()> {
        if self.share.is_whole() {
            return Ok(());
        }
        Err(mandacaru_math::Error::Unsupported(format!(
            "{what} needs every k-point of the crystal; this one holds the points {}..{} of {} \
             (rank {} of {}). Only the self-consistent state, the force and the stress run on \
             a group of ranks",
            self.share.points.start,
            self.share.points.end,
            self.share.total,
            self.share.rank,
            self.share.size
        )))
    }
}

impl<R: Real> Crystal<R> {
    pub(crate) fn from_components(ctx: &Context, c: CrystalComponents<R>) -> Result<Self> {
        let labels = c
            .description
            .as_ref()
            .ok_or_else(|| invalid("native crystal needs channel labels"))?
            .channels
            .clone();
        // Components must satisfy the same DFT+U capability and table checks as a loaded snapshot.
        let hubbard = super::hubbard::Spec::parse(
            &c.hubbard.as_ref().map_or(Value::Null, |h| h.to_json()),
            c.p,
            c.spins,
            c.spinor,
            c.precision,
        )?;
        let step: Vec<f64> = (0..3)
            .flat_map(|i| (0..3).map(move |j| c.grid.step[(i, j)]))
            .collect();
        let points: Vec<Value> = c
            .points
            .iter()
            .map(|p| {
                serde_json::json!({
                    "k": p.k, "fractional": p.fractional, "weight": p.weight.report(),
                })
            })
            .collect();
        let metadata = serde_json::json!({
            "schema_version": 1, "representation": "periodic-paw-snapshot",
            "energy_unit": "Ha", "length_unit": "bohr",
            "grid": {"shape": c.grid.index.shape(), "origin": c.grid.origin, "step": step},
            "m": c.m, "p": c.p, "channels": c.channels, "channel_labels": labels,
            "kpoints": points, "eion": c.eion.report(), "ion_constant": c.ion_constant.report(),
            "constant": c.constant.report(), "reference": c.reference.report(),
            "electrons": c.electrons.report(),
            "spins": c.spins, "spinor": c.spinor, "time_reversal": c.time_reversal,
            "functional": c.functional, "precision": c.precision.name(),
            "relativistic": c.relativistic,
            "hubbard": c.hubbard.as_ref().map(|h| h.to_json()),
            "spin_flip": c.spin_flip,
        });
        // The geometry the derivative engines rebuild from: written from the crystal's own
        // description, so a loaded crystal has its forces and stress.
        let mut metadata = metadata;
        match (&c.description, &c.description_unavailable) {
            (Some(d), None) => {
                let (setup, sites) = d.blocks();
                metadata["setup"] = setup;
                metadata["sites"] = sites;
            }
            (_, cause) => {
                metadata["setup"] = serde_json::json!({"unavailable": cause.as_deref()
                    .unwrap_or("this crystal has no setup description")});
            }
        }
        let metadata = metadata.to_string();
        let source = Source::keep(ctx, &metadata)?;
        let shape = c.grid.index.shape();
        if c.permutations.iter().any(|map| map.grid() != shape) {
            return Err(invalid(
                "a symmetry node map acts on a grid other than the crystal's",
            ));
        }
        let memory = ctx.reserve(
            4096usize
                .checked_add(source.resident_bytes())
                .and_then(|n| {
                    n.checked_add(
                        c.permutations
                            .len()
                            .checked_mul(std::mem::size_of::<NodeMap>())?,
                    )
                })
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let share = super::ranks::Share::whole(c.points.len());
        let mut crystal = Self {
            identity: super::kept_bands::Identity::fresh(),
            response_tables: super::response::Cache::default(),
            sphere: std::sync::OnceLock::new(),
            pair_shapes_cache: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            exchange_kernel_cache: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            context: ctx.clone(),
            grid: c.grid,
            m: c.m,
            p: c.p,
            channels: c.channels,
            points: c.points,
            blocks: c.blocks,
            core: c.core,
            core_tau: c.core_tau,
            precision: c.precision,
            initial: c.initial,
            initial_m: c.initial_m,
            initial_q: c.initial_q,
            kernel: c.kernel,
            xc_wave: c.xc_wave,
            phase: c.phase,
            kerker: c.kerker,
            ion: c.ion,
            hats: c.hats,
            u: c.u,
            uion: c.uion,
            linear: c.linear,
            eion: c.eion,
            ion_constant: c.ion_constant,
            constant: c.constant,
            reference: c.reference,
            electrons: c.electrons,
            spins: c.spins,
            spinor: c.spinor,
            time_reversal: c.time_reversal,
            functional: c.functional,
            relativistic: c.relativistic,
            permutations: c.permutations,
            spin_flip: c.spin_flip,
            qsym: c.qsym,
            hubbard,
            hybrid: c.hybrid.map(std::sync::Arc::new),
            description: c.description,
            description_unavailable: c.description_unavailable,
            solvent: c.solvent,
            electric_field: c.electric_field,
            open: None,
            solvation_excess_electrons: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            solvation_guess: Default::default(),
            solvation_cache: Default::default(),
            share,
            source,
            _memory: memory,
        };
        crystal.check_hubbard_symmetry()?;
        crystal.share_samples_of_float32();
        Ok(crystal)
    }

    /// A crystal read from a float32 file holds its samples at float32 and is rounded into
    /// `Crystal<f32>` by [`Crystal::converted`], which shares the Bloch samples and the hat
    /// functions with it: they are made shareable (read-only) when the crystal is built, so
    /// nothing is stored twice.
    fn share_samples_of_float32(&mut self) {
        if self.precision != Precision::Float32 {
            return;
        }
        for point in &mut self.points {
            point.psi.make_shareable();
        }
        self.hats.make_shareable();
    }

    /// The crystal in the scalar `S`: every table, matrix and constant rounded once (`S::constant`
    /// of the value widened exactly), the samples and the hat functions shared with this crystal
    /// where they are shareable ([`Crystal::make_samples_shareable`]) and copied otherwise.
    /// Widening to `f64` is exact; narrowing to `f32` rounds each value once, as the setup does
    /// ([`CrystalComponents::narrowed`]). The converted crystal keeps this crystal's share of the
    /// k-points, so a rank's crystal converts to the rank's crystal.
    pub fn converted<S: crate::real::PeriodicReal>(&self) -> Result<Crystal<S>> {
        let ctx = &self.context;
        let real = |values: &Buffer<R>| -> Result<Buffer<S>> {
            let mut out = ctx.allocate::<S>(values.as_slice().len())?;
            for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
                *to = S::constant(from.report());
            }
            Ok(out)
        };
        let complex = |values: &Buffer<Complex<R>>| -> Result<Buffer<Complex<S>>> {
            let mut out = ctx.allocate::<Complex<S>>(values.as_slice().len())?;
            for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
                *to = Complex::new(S::constant(from.re.report()), S::constant(from.im.report()));
            }
            Ok(out)
        };
        let matrix = |m: &DMatrix<Complex<R>>| -> DMatrix<Complex<S>> {
            m.map(|z| Complex::new(S::constant(z.re.report()), S::constant(z.im.report())))
        };
        let mut points = Vec::with_capacity(self.points.len());
        for point in &self.points {
            points.push(KPoint {
                k: point.k,
                fractional: point.fractional,
                weight: S::constant(point.weight.report()),
                psi: point.psi.share_or_copy(ctx)?,
                overlap: matrix(&point.overlap),
                fixed: matrix(&point.fixed),
                projections: matrix(&point.projections),
                dual_projections: point.dual_projections.as_ref().map(matrix),
                lowdin: matrix(&point.lowdin),
                spin_orbit: point.spin_orbit.as_ref().map(matrix),
            });
        }
        let text = self.source.text(ctx)?;
        let source = Source::keep(ctx, &text)?;
        let memory = ctx.reserve(
            4096usize
                .checked_add(source.resident_bytes())
                .and_then(|n| {
                    n.checked_add(
                        self.permutations
                            .len()
                            .checked_mul(std::mem::size_of::<NodeMap>())?,
                    )
                })
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let one = |value: R| S::constant(value.report());
        let mut converted = Crystal {
            identity: super::kept_bands::Identity::fresh(),
            response_tables: super::response::Cache::default(),
            sphere: std::sync::OnceLock::new(),
            pair_shapes_cache: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            exchange_kernel_cache: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            context: ctx.clone(),
            grid: self.grid.clone(),
            m: self.m,
            p: self.p,
            channels: self.channels,
            points,
            blocks: complex(&self.blocks)?,
            core: real(&self.core)?,
            core_tau: self.core_tau.as_ref().map(real).transpose()?,
            precision: S::PRECISION,
            initial: real(&self.initial)?,
            initial_m: real(&self.initial_m)?,
            initial_q: complex(&self.initial_q)?,
            kernel: real(&self.kernel)?,
            xc_wave: real(&self.xc_wave)?,
            phase: complex(&self.phase)?,
            kerker: real(&self.kerker)?,
            ion: complex(&self.ion)?,
            hats: self.hats.share_or_copy(ctx)?,
            u: complex(&self.u)?,
            uion: complex(&self.uion)?,
            linear: complex(&self.linear)?,
            eion: one(self.eion),
            ion_constant: one(self.ion_constant),
            constant: one(self.constant),
            reference: one(self.reference),
            electrons: one(self.electrons),
            spins: self.spins,
            spinor: self.spinor,
            time_reversal: self.time_reversal,
            functional: self.functional.clone(),
            relativistic: self.relativistic,
            permutations: self.permutations.clone(),
            spin_flip: self.spin_flip.clone(),
            qsym: complex(&self.qsym)?,
            hubbard: self.hubbard.clone(),
            hybrid: self.hybrid.clone(),
            description: self
                .description
                .as_ref()
                .map(|d| d.try_clone(ctx))
                .transpose()?,
            description_unavailable: self.description_unavailable.clone(),
            solvent: self.solvent.clone(),
            electric_field: self.electric_field.clone(),
            open: self
                .open
                .as_ref()
                .map(|open| open.converted::<S>(&self.grid).map(std::sync::Arc::new))
                .transpose()?,
            solvation_excess_electrons: self.solvation_excess_electrons.clone(),
            solvation_guess: Default::default(),
            solvation_cache: Default::default(),
            share: self.share.clone(),
            source,
            _memory: memory,
        };
        // A float32 crystal in a raw projector basis that was not set up here (a snapshot, a
        // float64 crystal converted) gets its dual projections from its own float32 data.
        super::projector_carry::attach(&mut converted)?;
        Ok(converted)
    }

    /// Replaces the list of k-points of a crystal that holds every point of its list (not built
    /// on a group of ranks) and makes the share follow: the new list is the crystal's whole.
    /// The PAW-LCAO supercell builds its crystal at the points a time-reversal pairing
    /// computes and lists every mesh point, each partner the conjugate of its source; assigning
    /// the points alone would leave the share on the computed ones, and every sum that keeps the
    /// points of its share would drop the rest.
    pub fn list_points(&mut self, points: Vec<KPoint<R>>) -> Result<()> {
        self.require_own_every_point("replacing the k-point list")?;
        if points.is_empty() {
            return Err(mandacaru_math::Error::Invalid(
                "a crystal lists at least one k-point".into(),
            ));
        }
        self.share = super::ranks::Share::whole(points.len());
        self.points = points;
        // Another list is another crystal for every store keyed by the crystal's identity (the
        // kept bands): a fresh identity keeps them from serving the old list's bands.
        self.identity = super::kept_bands::Identity::fresh();
        Ok(())
    }
}

impl<R: crate::real::PeriodicReal> Crystal<R> {
    /// The crystal as the JSON a load reads back; its numbers are the `f64` the file holds (a
    /// float32 crystal writes its float32 values exactly).
    pub fn save(&self, path: &str) -> Result<()> {
        let mut value: Value = serde_json::from_str(&self.source.text(&self.context)?)
            .map_err(|e| invalid(e.to_string()))?;
        value["functional"] = serde_json::json!(self.functional);
        value["precision"] = serde_json::json!(self.precision.name());
        value["spinor"] = serde_json::json!(self.spinor);
        value["time_reversal"] = serde_json::json!(self.time_reversal);
        if let Some(core) = &self.core_tau {
            value["core_tau"] = serde_json::json!(core
                .as_slice()
                .iter()
                .map(|x| x.report())
                .collect::<Vec<_>>());
        }
        for (key, buffer) in [
            ("blocks", &self.blocks),
            ("initial_q", &self.initial_q),
            ("phase", &self.phase),
            ("ion", &self.ion),
            ("u", &self.u),
            ("uion", &self.uion),
            ("linear", &self.linear),
            ("qsym", &self.qsym),
        ] {
            value[key] = serde_json::json!(buffer
                .as_slice()
                .iter()
                .map(|x| [x.re.report(), x.im.report()])
                .collect::<Vec<_>>());
        }
        value["hats"] = serde_json::json!(self
            .hats
            .read(&self.context)?
            .iter()
            .map(|v| [v.re.report(), v.im.report()])
            .collect::<Vec<_>>());
        for (key, buffer) in [
            ("core", &self.core),
            ("initial", &self.initial),
            ("initial_m", &self.initial_m),
            ("kernel", &self.kernel),
            ("xc_wave", &self.xc_wave),
            ("kerker", &self.kerker),
        ] {
            value[key] = serde_json::json!(buffer
                .as_slice()
                .iter()
                .map(|x| x.report())
                .collect::<Vec<_>>());
        }
        // The file keeps one table of images per operation (the crystal holds only the affine
        // maps): the rows are written out here, one operation at a time.
        value["permutations"] = Value::Array(
            self.permutations
                .iter()
                .map(|map| {
                    let mut row = Vec::with_capacity(self.grid.index.points());
                    map.for_each(|_, image| row.push(Value::from(image)));
                    Value::Array(row)
                })
                .collect(),
        );
        if let Some(hubbard) = &self.hubbard {
            value["hubbard"] = hubbard.to_json();
        }
        for (row, point) in value["kpoints"]
            .as_array_mut()
            .ok_or_else(|| invalid("missing kpoint metadata"))?
            .iter_mut()
            .zip(&self.points)
        {
            row["psi"] = serde_json::json!(point
                .psi
                .read(&self.context)?
                .iter()
                .map(|x| [x.re.report(), x.im.report()])
                .collect::<Vec<_>>());
            if let Some(matrix) = &point.spin_orbit {
                row["spin_orbit"] = serde_json::json!((0..matrix.nrows())
                    .flat_map(|i| (0..matrix.ncols())
                        .map(move |j| [matrix[(i, j)].re.report(), matrix[(i, j)].im.report()]))
                    .collect::<Vec<_>>());
            }
            for (key, matrix) in [
                ("overlap", &point.overlap),
                ("fixed", &point.fixed),
                ("projections", &point.projections),
            ] {
                row[key] = serde_json::json!((0..matrix.nrows())
                    .flat_map(|i| (0..matrix.ncols())
                        .map(move |j| [matrix[(i, j)].re.report(), matrix[(i, j)].im.report()]))
                    .collect::<Vec<_>>());
            }
        }
        mandacaru_math::files::atomic_write(std::path::Path::new(path), |writer| {
            serde_json::to_writer(writer, &value)
                .map_err(|e| invalid(format!("crystal output: {e}")))
        })
    }
}

impl Crystal {
    pub fn from_json(ctx: &Context, source: &str) -> Result<Self> {
        Self::from_arrays(ctx, source, InputArrays::default())
    }
    pub fn from_arrays(ctx: &Context, source: &str, mut arrays: InputArrays) -> Result<Self> {
        let _parse = ctx.reserve(tree_bytes(source)?)?;
        let v: Value = serde_json::from_str(source)
            .map_err(|e| invalid(format!("invalid crystal JSON: {e}")))?;
        if v["schema_version"] != 1
            || v["representation"] != "periodic-paw-snapshot"
            || v["energy_unit"] != "Ha"
            || v["length_unit"] != "bohr"
        {
            return Err(invalid(
                "crystal cache needs schema 1, periodic-paw-snapshot, Ha and bohr",
            ));
        }
        let shape = v["grid"]["shape"]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| invalid("grid needs three dimensions"))?;
        let shape = [
            count(&shape[0], "grid shape")?,
            count(&shape[1], "grid shape")?,
            count(&shape[2], "grid shape")?,
        ];
        let step = arrays.real(ctx, &v["grid"]["step"], 9, "grid step")?;
        let grid = SpatialGrid::new(
            shape,
            vector(&v["grid"]["origin"], "grid origin")?,
            step.as_slice()
                .try_into()
                .map_err(|_| invalid("grid step needs nine entries"))?,
            true,
        )?;
        let n = grid.index.points();
        let precision = Precision::parse(v["precision"].as_str().unwrap_or("float64"))?;
        let m = count(&v["m"], "basis dimension")?;
        let p = count(&v["p"], "projector dimension")?;
        let channels = count(&v["channels"], "moment count")?;
        if m == 0 {
            return Err(invalid("periodic basis must be nonempty"));
        }
        let raw = v["kpoints"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| invalid("crystal needs k-points"))?;
        let permutation_count = if v["permutations"].is_string() {
            count(&v["permutation_count"], "permutation count")?
        } else {
            v["permutations"]
                .as_array()
                .ok_or_else(|| invalid("symmetry permutations must be supplied"))?
                .len()
        };
        let matrices = product(&[
            raw.len(),
            m,
            m.checked_mul(3)
                .and_then(|m| m.checked_add(p))
                .ok_or(mandacaru_math::Error::Overflow)?,
            16,
        ])?;
        let kept = Source::keep(ctx, source)?;
        // The matrices of every k-point, the node maps, the text kept for a save, and the record
        // of each k-point (`points` holds `raw.len()` of them, bounded by the file's own array).
        // What stays outside: the functional's name, the cause of an unavailable description (a
        // string copied from the file, bounded by its text) and, for a spinor crystal, the
        // `2m x 2m` spin-orbit matrix of each k-point (sized by the file, not reserved here).
        let records = product(&[raw.len(), std::mem::size_of::<KPoint>()])?;
        let memory = ctx.reserve(
            matrices
                .checked_add(product(&[
                    permutation_count,
                    std::mem::size_of::<NodeMap>(),
                ])?)
                .and_then(|n| n.checked_add(records))
                .and_then(|n| n.checked_add(kept.resident_bytes()))
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let _matrix_work = ctx.reserve(product(&[m, m, 16, 12])?)?;
        // The Bloch orbital stacks of all k-points go to the scratch folder together when their
        // total reaches the offload threshold (a stack the caller already archived stays as is).
        let archive_psi = ctx.offloads(product(&[
            raw.len(),
            m,
            n,
            if precision == Precision::Float32 {
                8
            } else {
                16
            },
        ])?);
        // Sized to the reservation (`raw.len()` records), not grown by doubling.
        let mut points = Vec::with_capacity(raw.len());
        for v in raw {
            let mut point = kpoint_arrays(ctx, v, m, p, n, &mut arrays, precision)?;
            if archive_psi && !point.psi.archived() {
                point.psi =
                    std::mem::replace(&mut point.psi, ComplexSamples::Float64(ctx.allocate(0)?))
                        .into_archived(ctx)?;
            }
            points.push(point);
        }
        if points.iter().any(|p| p.weight <= 0.)
            || (points.iter().map(|p| p.weight).sum::<f64>() - 1.).abs() > 1e-10
        {
            return Err(invalid("k-point weights must be positive and sum to one"));
        }
        // The file lists the image of every node under every operation; the crystal keeps the
        // affine map each table is (`NodeMap::from_table` checks every entry), one table at a time.
        // The vector is sized to the reservation (`permutation_count` records), not grown by
        // doubling, and only once the file's declared count is bounded by the arrays it holds.
        let mut permutations: Vec<NodeMap> = Vec::new();
        if let Some(key) = v["permutations"].as_str() {
            let Some(InputArray::Indices(indices)) = arrays.0.remove(key) else {
                return Err(invalid("missing symmetry index array"));
            };
            if indices.as_slice().len() != product(&[permutation_count, n])? {
                return Err(invalid("symmetry index array has wrong length"));
            }
            permutations.reserve_exact(permutation_count);
            for row in indices.as_slice().chunks(n) {
                permutations.push(NodeMap::from_table(shape, |k| {
                    usize::try_from(row[k]).map_err(|_| invalid("symmetry index overflow"))
                })?);
            }
        } else {
            let tables = v["permutations"]
                .as_array()
                .ok_or_else(|| invalid("symmetry permutations must be supplied"))?;
            permutations.reserve_exact(tables.len());
            for perm in tables {
                let row = perm
                    .as_array()
                    .filter(|p| p.len() == n)
                    .ok_or_else(|| invalid("symmetry permutation has wrong length"))?;
                permutations.push(NodeMap::from_table(shape, |k| {
                    count(&row[k], "symmetry index")
                })?);
            }
        }
        for map in &permutations {
            let _scratch = ctx.reserve(n)?;
            let mut seen = vec![false; n];
            if !map.is_permutation(&mut seen) {
                return Err(invalid("symmetry indices must form a permutation"));
            }
        }
        let blocks = arrays.complex(
            ctx,
            &v["blocks"],
            product(&[channels, p, p])?,
            "moment blocks",
        )?;
        let labels = v["channel_labels"]
            .as_array()
            .filter(|a| a.len() == channels)
            .ok_or_else(|| invalid("moment channel labels are required"))?;
        let labels = labels
            .iter()
            .map(|v| {
                let a = v
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or_else(|| invalid("invalid moment label"))?;
                let atom = count(&a[0], "moment atom")?;
                let l = count(&a[1], "moment degree")?;
                let m = a[2]
                    .as_i64()
                    .filter(|m| l <= 16 && m.unsigned_abs() <= l as u64)
                    .ok_or_else(|| invalid("invalid moment order"))?;
                Ok((atom, l, m))
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, &(atom, l, m_order)) in labels.iter().enumerate() {
            if labels[..i].contains(&(atom, l, m_order)) {
                return Err(invalid("duplicate moment label"));
            }
            let j = labels
                .iter()
                .position(|v| *v == (atom, l, -m_order))
                .ok_or_else(|| invalid("moment channels need conjugate partners"))?;
            let a = DMatrix::from_row_slice(p, p, &blocks.as_slice()[i * p * p..(i + 1) * p * p]);
            let b = DMatrix::from_row_slice(p, p, &blocks.as_slice()[j * p * p..(j + 1) * p * p]);
            let phase = if m_order.abs() % 2 == 0 { 1. } else { -1. };
            // The tolerance is per type: 1e-9 for float64, a few float32 epsilons of the
            // block scale for float32 blocks (a float32 file rounds each entry once).
            let tolerance = if precision == Precision::Float32 {
                let scale = a
                    .iter()
                    .chain(b.iter())
                    .map(|v| v.norm())
                    .fold(1., f64::max);
                32. * f64::from(f32::EPSILON) * scale
            } else {
                1e-9
            };
            if (a.adjoint() * C64::new(phase, 0.) - b)
                .iter()
                .any(|v| v.norm() > tolerance)
            {
                return Err(invalid(
                    "moment blocks violate spherical-harmonic conjugation",
                ));
            }
        }
        let u = arrays.complex(
            ctx,
            &v["u"],
            product(&[channels, channels])?,
            "compact Coulomb",
        )?;
        hermitian(
            &DMatrix::from_row_slice(channels, channels, u.as_slice()),
            "compact Coulomb",
        )?;
        let kernel = arrays.real(ctx, &v["kernel"], n, "Coulomb kernel")?;
        if kernel.as_slice()[0].abs() > 1e-14 || kernel.as_slice().iter().any(|v| *v < 0.) {
            return Err(invalid(
                "Coulomb kernel must be nonnegative with G=0 dropped",
            ));
        }
        let electrons = number(&v["electrons"], "electrons")?;
        let spins = count(&v["spins"], "spin channels")?;
        let spinor = v["spinor"].as_bool().unwrap_or(false);
        let time_reversal = v["time_reversal"].as_bool().unwrap_or(false);
        if electrons < 0. || electrons > 2. * m as f64 + 1e-10 || ![1, 2].contains(&spins) {
            return Err(invalid("invalid periodic electron count or spin channels"));
        }
        if time_reversal && !spinor {
            return Err(invalid(
                "spinor time-reversal constraint requires a spinor crystal",
            ));
        }
        if spinor && spins != 1 {
            return Err(invalid("a spinor crystal needs one spinor block"));
        }
        if points
            .iter()
            .any(|point| point.spin_orbit.is_some() != spinor)
        {
            return Err(invalid(
                "spin-orbit matrices must be supplied at every k-point of a spinor crystal",
            ));
        }
        let definition = mandacaru_models::functional(
            v["functional"]
                .as_str()
                .ok_or_else(|| invalid("missing functional"))?,
        )?;
        // The scope of a hybrid + U crystal is the setup's (`models::hubbard_request`): a snapshot
        // carries its functional and spinor flag, so a crystal built outside the setup meets the
        // same table and the same named refusal. The request is the table's presence, whatever its
        // `U`.
        if !v["hubbard"].is_null() {
            use mandacaru_models::{
                hubbard_request::check_crystal_case, hubbard_request::check_scope,
                hubbard_request::Use,
            };
            check_scope(definition.name, precision.name(), Use::CrystalScf)?;
            check_crystal_case(definition.name, spinor)?;
        }
        if definition.screened_exchange.is_some() {
            hybrid_needs_a_complete_mesh(&points, permutations.len())?;
        }
        let hubbard = super::hubbard::Spec::parse(&v["hubbard"], p, spins, spinor, precision)?;
        let functional = definition.name.to_string();
        let hybrid = match definition.screened_exchange {
            Some(range) => Some(super::hybrid_setup::Hybrid::parse(
                ctx,
                &grid,
                (
                    p,
                    &labels
                        .iter()
                        .map(|&(atom, l, order)| (atom, l, order as i32))
                        .collect::<Vec<_>>(),
                    blocks.as_slice(),
                ),
                &v["sites"],
                range,
                (spinor, time_reversal),
            )?),
            None => None,
        };
        // The block serves the derivative engines only: a block that cannot be used (an analytic basis,
        // or one the snapshot contradicts) leaves the energy intact and is refused, with its cause, when
        // a force or a stress asks for it. Only an invalid block is set aside; a budget error is not.
        let mut description_unavailable = v["setup"]["unavailable"].as_str().map(str::to_string);
        let description = if v["setup"].is_null() || description_unavailable.is_some() {
            None
        } else {
            let cell =
                nalgebra::Matrix3::from_fn(|i, j| grid.index.shape()[j] as f64 * grid.step[(i, j)]);
            match super::description::Description::parse(
                ctx,
                &v,
                m,
                p,
                &cell,
                grid.index.shape(),
                &permutations,
            ) {
                Ok(d) => Some(d),
                Err(mandacaru_math::Error::Invalid(why)) => {
                    description_unavailable = Some(format!("its 'setup' block is refused: {why}"));
                    None
                }
                Err(other) => return Err(other),
            }
        };
        if spinor && !permutations.is_empty() && !time_reversal {
            let has_magnetic_ops = description
                .as_ref()
                .and_then(|d| d.operations.as_ref())
                .and_then(|o| o.anti_unitary.as_ref())
                .is_some_and(|flags| flags.len() == permutations.len());
            if !has_magnetic_ops {
                return Err(invalid(
                    "a spinor crystal needs symmetry averaging only when it is time-reversal \
                     symmetric or carries magnetic group anti_unitary flags",
                ));
            }
        }
        // The exchange of the spin channels each operation carries, if any. A hard error, unlike
        // the `setup` block above: a crystal that lost the flags would average the density
        // channel by channel and converge to another state.
        let spin_flip = match &v["spin_flip"] {
            Value::Null => None,
            flags => {
                let flags = flags
                    .as_array()
                    .filter(|flags| flags.len() == permutations.len())
                    .ok_or_else(|| {
                        invalid(
                            "spin_flip must list one flag for each of the symmetry operations \
                             the snapshot averages with",
                        )
                    })?;
                if spinor || spins != 2 {
                    return Err(invalid(
                        "spin_flip flags belong to a collinear crystal of two spin channels",
                    ));
                }
                // What the setup declines (DFT+U, a hybrid, a meta-GGA, rVV10: one rule, the
                // setup's) is not averaged with the exchange of the channels, so a crystal that
                // has it cannot carry the flags.
                if let Some(why) = crate::setup::parse::spin_flip_declined_by(
                    definition.name,
                    hubbard.as_ref().is_some_and(|h| h.is_active()),
                )? {
                    return Err(invalid(format!(
                        "spin_flip flags belong to a plain semilocal crystal: {why}"
                    )));
                }
                let mut out = Vec::with_capacity(flags.len());
                for flag in flags {
                    out.push(
                        flag.as_bool()
                            .ok_or_else(|| invalid("a spin_flip entry must be a boolean"))?,
                    );
                }
                Some(out)
            }
        };
        let core_tau = if definition.requires_tau {
            let values = arrays.real(ctx, &v["core_tau"], n, "core kinetic density")?;
            if values.as_slice().iter().any(|v| *v < 0.) {
                return Err(invalid("core kinetic density must be nonnegative"));
            }
            Some(values)
        } else {
            None
        };
        let share = super::ranks::Share::whole(points.len());
        let mut result = Self {
            identity: super::kept_bands::Identity::fresh(),
            response_tables: super::response::Cache::default(),
            sphere: std::sync::OnceLock::new(),
            pair_shapes_cache: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            exchange_kernel_cache: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            context: ctx.clone(),
            grid,
            m,
            p,
            channels,
            points,
            blocks,
            u,
            kernel,
            electrons,
            spins,
            spinor,
            time_reversal,
            functional,
            core: arrays.real(ctx, &v["core"], n, "core density")?,
            core_tau,
            precision,
            initial: arrays.real(ctx, &v["initial"], n, "initial density")?,
            initial_m: arrays.real(
                ctx,
                &v["initial_m"],
                product(&[if spinor { 3 } else { 1 }, n])?,
                "initial magnetization",
            )?,
            initial_q: arrays.complex(ctx, &v["initial_q"], channels, "initial moments")?,
            xc_wave: arrays.real(
                ctx,
                &v["xc_wave"],
                product(&[3, n])?,
                "XC derivative symbols",
            )?,
            phase: arrays.complex(ctx, &v["phase"], n, "Fourier phase")?,
            kerker: arrays.real(ctx, &v["kerker"], n, "Kerker factors")?,
            ion: arrays.complex(ctx, &v["ion"], n, "ionic reciprocal density")?,
            hats: {
                let hats = arrays.samples(ctx, &v["hats"], product(&[channels, n])?, precision)?;
                let elem_bytes = if precision == Precision::Float32 {
                    8
                } else {
                    16
                };
                if ctx.offloads(product(&[channels, n, elem_bytes])?) {
                    hats.into_archived(ctx)?
                } else {
                    hats
                }
            },
            uion: arrays.complex(ctx, &v["uion"], channels, "compact ion couplings")?,
            linear: arrays.complex(ctx, &v["linear"], channels, "short-range moment couplings")?,
            eion: number(&v["eion"], "ionic energy")?,
            ion_constant: number(&v["ion_constant"], "ionic constant")?,
            constant: number(&v["constant"], "constant energy")?,
            reference: number(&v["reference"], "eigenvalue reference")?,
            relativistic: v["relativistic"]
                .as_bool()
                .ok_or_else(|| invalid("relativistic must be boolean"))?,
            permutations,
            spin_flip,
            qsym: arrays.complex(
                ctx,
                &v["qsym"],
                product(&[channels, channels])?,
                "moment symmetrization",
            )?,
            hubbard,
            hybrid: hybrid.map(std::sync::Arc::new),
            description,
            description_unavailable,
            solvent: None,
            electric_field: None,
            open: None,
            solvation_excess_electrons: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            solvation_guess: Default::default(),
            solvation_cache: Default::default(),
            share,
            source: kept,
            _memory: memory,
        };
        if !arrays.0.is_empty() {
            return Err(invalid("unreferenced arrays in crystal construction"));
        }
        if result.time_reversal && result.initial_m.as_slice().iter().any(|v| *v != 0.) {
            return Err(invalid(
                "time-reversal spinor SCF requires zero initial magnetization",
            ));
        }
        result.check_hubbard_symmetry()?;
        result.check_spin_flips()?;
        result.share_samples_of_float32();
        Ok(result)
    }
    /// Refuses `spin_flip` flags the stored data contradict: the identity cannot exchange the
    /// channels, and the initial magnetization (the snapshot's own record of the moments) must be
    /// carried onto its opposite by every flagged operation and onto itself by every other one,
    /// whichever atoms hold it. A flag that disagrees would average the density with an exchange
    /// the state does not have, and converge to another state. A snapshot without the entry
    /// (every file written before the exchange existed) says that no operation exchanges the
    /// channels, so the same grid check holds every operation to keep the initial magnetization:
    /// a file whose operations map a moment onto its opposite, with the flags lost, would
    /// symmetrize it away and converge to a nonmagnetic state.
    fn check_spin_flips(&self) -> Result<()> {
        let flags = self.spin_flip.as_deref();
        if let Some(flags) = flags {
            let identity = NodeMap::identity(self.grid.index.shape())?;
            if self
                .permutations
                .iter()
                .zip(flags)
                .any(|(map, &flip)| flip && *map == identity)
            {
                return Err(invalid(
                    "spin_flip marks the identity operation as one that exchanges the spin \
                     channels",
                ));
            }
        }
        // A spinor crystal never carries the flags (the loader refuses them) and its initial
        // magnetization has three components per node: its anti-unitary operations are its own.
        if self.spinor {
            return Ok(());
        }
        let moment = self.initial_m.as_slice();
        let peak = moment.iter().fold(0f64, |m, v| m.max(v.abs()));
        if peak <= 0. {
            if flags.is_some_and(|flags| flags.iter().any(|&flip| flip)) {
                return Err(invalid(
                    "spin_flip flags need initial moments to check them against: the snapshot's \
                     initial magnetization is zero, so no operation can exchange the channels",
                ));
            }
            return Ok(());
        }
        for (index, map) in self.permutations.iter().enumerate() {
            let flip = flags.and_then(|flags| flags.get(index)).copied() == Some(true);
            let sign = if flip { -1. } else { 1. };
            let mut miss = 0f64;
            map.for_each(|node, image| {
                miss = miss.max((moment[image] - sign * moment[node]).abs());
            });
            // A flag set the wrong way misses by twice the moment; the symmetry of a start is
            // exact to the position tolerance of the detection, a small fraction of the peak.
            if miss > 0.1 * peak {
                let recorded = if flags.is_some() {
                    format!("spin_flip says operation {index}")
                } else {
                    format!("the snapshot has no spin_flip entry, so operation {index}")
                };
                return Err(invalid(format!(
                    "{recorded} {} the spin channels, but the initial magnetization disagrees \
                     (it misses {} by {miss:.2e}, against a peak of {peak:.2e})",
                    if flip { "exchanges" } else { "keeps" },
                    if flip { "its opposite" } else { "itself" },
                )));
            }
        }
        Ok(())
    }

    pub fn load(ctx: &Context, path: &str) -> Result<Self> {
        let n = std::fs::metadata(path)
            .map_err(|e| invalid(format!("crystal input: {e}")))?
            .len();
        let n = usize::try_from(n).map_err(|_| mandacaru_math::Error::Overflow)?;
        let _memory = ctx.reserve(n)?;
        let text =
            std::fs::read_to_string(path).map_err(|e| invalid(format!("crystal input: {e}")))?;
        Self::from_json(ctx, &text)
    }
}

impl KPoint {
    /// The point in the scalar `S`: its matrices (float64 geometry) rounded once, its weight
    /// likewise, and its Bloch samples kept as they are. At float64 nothing is copied.
    pub fn in_scalar<S: crate::real::PeriodicReal>(self) -> KPoint<S> {
        KPoint {
            k: self.k,
            fractional: self.fractional,
            weight: S::constant(self.weight),
            psi: self.psi,
            overlap: S::from_geometry(self.overlap),
            fixed: S::from_geometry(self.fixed),
            projections: S::from_geometry(self.projections),
            dual_projections: self.dual_projections.map(S::from_geometry),
            lowdin: S::from_geometry(self.lowdin),
            spin_orbit: self.spin_orbit.map(S::from_geometry),
        }
    }
}

impl<R: Real> KPoint<R> {
    /// The record of a point another rank holds: its label and weight, and no matrices.
    pub(crate) fn elsewhere(
        ctx: &Context,
        precision: Precision,
        (k, fractional, weight): ([f64; 3], [f64; 3], f64),
    ) -> Result<Self> {
        Ok(Self {
            k,
            fractional,
            weight: R::constant(weight),
            psi: ComplexSamples::zeros(ctx, precision, 0)?,
            overlap: DMatrix::zeros(0, 0),
            fixed: DMatrix::zeros(0, 0),
            projections: DMatrix::zeros(0, 0),
            dual_projections: None,
            lowdin: DMatrix::zeros(0, 0),
            spin_orbit: None,
        })
    }
}
