//! The PAW-LCAO basis of one element: the radial shells a molecule and a crystal both use.
//!
//! One recipe for both geometries. The basis states are every occupied reference state of the
//! dataset (two in a semicore channel) and the bound level of every empty channel that has one
//! (except the scattering-only p channel of Li and Be). The first zeta of a state is the orbital
//! confined so that its level rises by `energy_shift` (eV) in the confining wall, or, unconfined,
//! the dataset's stored wave (an empty channel's bound eigenstate). Valence states are split into
//! `zetas` (`zeta_split`: every extra zeta from the first by tail norms, or from the previous one
//! by a squared-norm fraction); semicore states keep one. Polarization is either the
//! quasi-Gaussian shell sized from the confined orbital (`r_char = 0.25 r_c` at a fixed 0.3 eV in
//! the default wall) with `polarizations` zetas of one `l`, or
//! `r^k R_{l-1}` on the first empty channel, one shell per extra `l`. Every table is
//! Fourier-filtered at `cutoff` unless the basis is unfiltered.
use super::confinement::{orbital, ChannelData, Orbital, Prepared};
use super::record::PawDataset;
use mandacaru_basis::filter;
use mandacaru_math::{storage::Precision, Buffer, Context, Error, Level, Real, Result};
use nalgebra::ComplexField;

/// The dataset's float64 numbers in the arithmetic of the run, each rounded once.
fn convert<R: Real>(values: &[f64]) -> Vec<R> {
    values.iter().map(|&x| R::constant(x)).collect()
}

/// Numbers of the run's arithmetic in the float64 a [`Shell`] and the run log store them in.
fn widen<R: Real>(values: &[R]) -> Vec<f64> {
    values.iter().map(|x| x.report()).collect()
}

/// The default energy shift (eV) and confining wall `(amplitude Ha, r_i / r_c)` of the basis.
pub const DEFAULT_ENERGY_SHIFT: f64 = 0.02;
/// The default zetas of each semicore state (elements without semicore shells are unaffected).
pub const DEFAULT_SEMICORE_ZETAS: usize = 2;
pub const DEFAULT_WALL: (f64, f64) = (
    mandacaru_basis::confinement::AMPLITUDE,
    mandacaru_basis::confinement::INNER_FRACTION,
);
/// The smallest `energy_shift` (eV) accepted: below it the cutoff radius runs past the end of the
/// radial table and the request is indistinguishable from "no confinement", which has its own
/// spelling (`null`).
pub const MIN_ENERGY_SHIFT: f64 = 1e-3;
/// Diffuse shells: the highest `l` a `"present"` recipe covers, how far past the widest support
/// their grid reaches, and the squared-norm residual below which one is dropped as dependent.
pub const DIFFUSE_PRESENT_L_MAX: usize = 2;
pub const DIFFUSE_GRID_REACH: f64 = 1.6;
pub const DIFFUSE_LINEAR_DEPENDENCE_TOL: f64 = 1e-4;
/// The tail norms of `zeta_split="first_zeta"` and the split norm of `"last_zeta"`.
pub const DEFAULT_TAIL_NORMS: [f64; 3] = [0.15, 0.31, 0.54];
pub const DEFAULT_SPLIT_NORM: f64 = 0.15;
/// The shift (eV, default wall) the Gaussian polarization width is sized at, and its fraction.
const POLARIZATION_REFERENCE_SHIFT: f64 = 0.3;
const POLARIZATION_CHARACTER_FRACTION: f64 = 0.25;

/// The elements whose Gaussian polarization shell is narrower, and its fraction: the sp-bonded
/// members of groups 13 and 14 whose solid moves toward the all-electron lattice constant at 0.18
/// and whose molecule moves by less than 3 mA (B, C, Al, Si, Ge, Sn; at TZ2P Si +0.35 -> -0.13 %,
/// Al +0.48 -> -0.04 %, C +0.23 -> +0.15 % against all-electron PBE). Ga and In (solid moves
/// away), Pb (PbO +6.8 mA), the d-valence metals (Cu, Fe) and the halogens (F2, Cl2) keep the
/// general fraction. `PAW_MIGRATION_LOG` 2026-12-21.
const NARROW_POLARIZATION_ELEMENTS: [&str; 6] = ["B", "C", "Al", "Si", "Ge", "Sn"];
const NARROW_POLARIZATION_CHARACTER_FRACTION: f64 = 0.18;

/// The default fraction of the Gaussian polarization shell's character radius of `symbol`.
pub fn default_character_fraction(symbol: &str) -> f64 {
    if NARROW_POLARIZATION_ELEMENTS.contains(&symbol) {
        NARROW_POLARIZATION_CHARACTER_FRACTION
    } else {
        POLARIZATION_CHARACTER_FRACTION
    }
}

/// The largest reference radius (Bohr: the `s` orbital confined at [`POLARIZATION_REFERENCE_SHIFT`],
/// 0.3 eV, whatever the recipe's own shift) for which the default adds the orbital zeta to the
/// polarization shell. Measured at TZ2P on the pbe-sr set (lattice constant against the static
/// experiment and the all-electron PBE value, `PAW_MIGRATION_LOG` 2026-12-21, at the 0.1 eV shift,
/// where the cutoff radius cap was 12.6 Bohr): with the zeta Be, Mg, Ca, Li, Sr, Na and Ba improve
/// or hold, while K and Rb are pushed 1.1 to 1.3 % above the all-electron value they match without
/// it. The reference radii are Be 7.0, Mg 7.9, Ca 9.3, Li 9.4, Na 9.7, Sr 9.8, Ra 10.4, Ba 10.5
/// against K 10.8 to 11.0, Rb 11.1 to 11.3 (lda-sr and pbe-sr): the threshold lies in that gap, and
/// selects exactly the elements the 12.6 Bohr cutoff radius selected at 0.1 eV. A cutoff-radius cap
/// moves with `energy_shift` (at the default 0.02 eV Li, Na, Ca, Sr, Ba and Ra reach 13.1 to 14.7
/// Bohr and lost the zeta, so DZP was not a full DZP); the reference radius does not.
pub const ORBITAL_ZETA_MAX_REFERENCE_RADIUS: f64 = 10.7;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// What one element's basis is built with.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub zetas: usize,
    /// Zetas of a semicore state (3p of Cu): [`DEFAULT_SEMICORE_ZETAS`] unless asked.
    pub semicore_zetas: usize,
    pub polarizations: usize,
    /// `None`: unconfined.
    pub energy_shift: Option<f64>,
    pub wall: (f64, f64),
    pub split_norm: f64,
    /// `Some`: every extra zeta split from the first (`first_zeta`); `None`: from the previous one.
    pub tail_norms: Option<Vec<f64>>,
    /// `None`: Gaussian when confined, `r^k R_{l-1}` on the first empty channel when not.
    pub gaussian_polarization: Option<bool>,
    /// With the Gaussian shell: one more polarization zeta of the same `l`, the raised outermost
    /// orbital `r R_outer` of the channel below (`polarization="gaussian_and_orbital"`). The
    /// Gaussian alone is tight on a diffuse atom and its extra zetas are splits of it; this zeta
    /// restores the range, so the shell set contains both and the energy can only fall.
    /// `None` (the default, `polarization` unwritten or `"auto"`): decided per element from the
    /// dataset, yes when its occupied valence is the `s` channel only, of principal quantum number 2 or more (the polarization shell is
    /// then the one `p` freedom the valence electrons have, and the Gaussian alone leaves a
    /// lattice 1 to 2.5 % short) and the reference `s` orbital's radius is at most
    /// [`ORBITAL_ZETA_MAX_REFERENCE_RADIUS`] (of the reference orbital), no otherwise; `Some` is what was asked.
    pub orbital_zeta: Option<bool>,
    /// Which channel the polarization shell polarizes. `Some(false)`: the first `l`
    /// above the valence channels that has no state of its own. `None` (the default): the same,
    /// except that it is the `Some(true)` channel when an occupied non-semicore valence state has
    /// a larger `l` than the outermost shell (a compact `d` under the `p`). `Some(true)`: the one above the
    /// outermost shell (the highest `l` among the states of the largest `n`), also when a compact
    /// state of that `l` exists already (the 3d of Ga, Ge and As, which leaves their 4p without a
    /// diffuse `d` freedom).
    pub outer_channel: Option<bool>,
    /// The Gaussian shell's character radius as a fraction of the reference orbital's cutoff
    /// radius (`None`: [`default_character_fraction`] of the element).
    pub character_fraction: Option<f64>,
    /// The filter wave-vector (Bohr^-1); `None`: unfiltered.
    pub cutoff: Option<f64>,
    /// Diffuse shells after the ordinary ones: the channels (`None`: those present, up to
    /// `DIFFUSE_PRESENT_L_MAX`) and their sizing; `None`: no diffuse shell.
    pub diffuse: Option<(Option<Vec<usize>>, mandacaru_basis::diffuse::Recipe)>,
}

impl Recipe {
    /// The defaults of a basis size `(zetas, polarizations)` at the filter `cutoff`.
    pub fn new(zetas: usize, polarizations: usize, cutoff: Option<f64>) -> Self {
        Self {
            zetas,
            polarizations,
            energy_shift: Some(DEFAULT_ENERGY_SHIFT),
            wall: DEFAULT_WALL,
            split_norm: DEFAULT_SPLIT_NORM,
            tail_norms: Some(DEFAULT_TAIL_NORMS.to_vec()),
            semicore_zetas: DEFAULT_SEMICORE_ZETAS,
            gaussian_polarization: None,
            orbital_zeta: None,
            outer_channel: None,
            character_fraction: None,
            cutoff,
            diffuse: None,
        }
    }

    /// The recipe of a request: `zetas`, `polarizations`, `cutoff` (Bohr^-1, `null` unfiltered,
    /// `"auto"` the caller's `auto_cutoff`), `energy_shift` (eV, `null` unconfined), `wall`,
    /// `split_norm`, `tail_norms`, `polarization` (`"gaussian"` / `"gaussian_and_orbital"` / `"orbital"`; `"auto"` or absent: Gaussian where confined, with the orbital zeta for an `s`-only valence) and `diffuse`.
    pub fn from_json(v: &serde_json::Value, auto_cutoff: Option<f64>) -> Result<Self> {
        use serde_json::Value;
        let count = |key: &str| -> Result<usize> {
            v[key]
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| invalid(format!("the recipe needs {key}")))
        };
        let number = |value: &Value, what: &str| -> Result<f64> {
            value
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| invalid(format!("{what} must be a finite number")))
        };
        let mut out = Recipe::new(count("zetas")?, count("polarizations")?, None);
        out.cutoff = match &v["cutoff"] {
            Value::Null => None,
            Value::String(text) if text == "auto" => Some(
                auto_cutoff.ok_or_else(|| invalid("an \"auto\" filter cutoff needs the grid"))?,
            ),
            x => Some(number(x, "cutoff")?),
        };
        out.energy_shift = match &v["energy_shift"] {
            Value::Null => None,
            x => Some(number(x, "energy_shift")?),
        };
        if let Some(wall) = v["wall"].as_array() {
            if wall.len() != 2 {
                return Err(invalid("wall is [amplitude in Hartree, r_i / r_c]"));
            }
            out.wall = (
                number(&wall[0], "the wall amplitude")?,
                number(&wall[1], "the wall radius")?,
            );
        }
        if !v["split_norm"].is_null() {
            out.split_norm = number(&v["split_norm"], "split_norm")?;
        }
        out.tail_norms = match &v["tail_norms"] {
            Value::Null => None,
            Value::Array(list) => Some(
                list.iter()
                    .map(|x| number(x, "a tail norm"))
                    .collect::<Result<_>>()?,
            ),
            _ => return Err(invalid("tail_norms must be a list or null")),
        };
        if !v["semicore_zetas"].is_null() {
            out.semicore_zetas = count("semicore_zetas")?;
        }
        out.gaussian_polarization = match v["polarization"].as_str() {
            None => None,
            Some("gaussian") => {
                out.orbital_zeta = Some(false);
                Some(true)
            }
            Some("gaussian_and_orbital") => {
                out.orbital_zeta = Some(true);
                Some(true)
            }
            Some("auto") => None,
            Some("orbital") => Some(false),
            Some(other) => return Err(invalid(format!("unknown polarization {other:?}"))),
        };
        out.outer_channel = match v["polarization_channel"].as_str() {
            None | Some("auto") => None,
            Some("valence") => Some(false),
            Some("outer") => Some(true),
            Some(other) => return Err(invalid(format!("unknown polarization_channel {other:?}"))),
        };
        out.character_fraction = match &v["polarization_character"] {
            Value::Null => None,
            x => Some(number(x, "polarization_character")?),
        };
        out.diffuse = match &v["diffuse"] {
            Value::Null => None,
            d => {
                let channels = match &d["shells"] {
                    Value::Null => None,
                    Value::Array(list) => Some(
                        list.iter()
                            .map(|x| {
                                x.as_u64().map(|l| l as usize).ok_or_else(|| {
                                    invalid("a diffuse channel is an angular momentum")
                                })
                            })
                            .collect::<Result<Vec<_>>>()?,
                    ),
                    _ => return Err(invalid("diffuse shells are null or a list of l")),
                };
                let sizing = mandacaru_basis::diffuse::Recipe {
                    count: d["count"]
                        .as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| invalid("the diffuse recipe needs count"))?,
                    ratio: number(&d["ratio"], "the diffuse ratio")?,
                    cutoff_norm: number(&d["cutoff_norm"], "the diffuse cutoff_norm")?,
                    rms_ratio: number(&d["rms_ratio"], "the diffuse rms_ratio")?,
                    rms_radius: match &d["rms_radius"] {
                        Value::Null => None,
                        x => Some(number(x, "the diffuse rms_radius")?),
                    },
                };
                Some((channels, sizing))
            }
        };
        out.check()?;
        Ok(out)
    }

    fn check(&self) -> Result<()> {
        let (amplitude, inner) = self.wall;
        if !(amplitude.is_finite() && amplitude > 0. && inner > 0. && inner < 1.) {
            return Err(invalid(
                "the confinement potential needs a positive amplitude and r_i / r_c in (0, 1)",
            ));
        }
        if self
            .character_fraction
            .is_some_and(|x| !(x.is_finite() && x > 0.))
        {
            return Err(invalid("polarization_character must be a positive number"));
        }
        if self
            .energy_shift
            .is_some_and(|x| !(x.is_finite() && x >= MIN_ENERGY_SHIFT))
        {
            return Err(invalid(format!(
                "an energy_shift must be at least {MIN_ENERGY_SHIFT:e} eV"
            )));
        }
        if !(self.split_norm > 0. && self.split_norm < 1.)
            || self
                .tail_norms
                .as_ref()
                .is_some_and(|t| t.is_empty() || t.iter().any(|x| !(*x > 0. && *x < 1.)))
        {
            return Err(invalid("the split norm and tail norms must lie in (0, 1)"));
        }
        if self.zetas == 0 || self.semicore_zetas == 0 {
            return Err(invalid("a basis needs at least one zeta"));
        }
        Ok(())
    }
}

/// One radial shell: `R(r)` on `r` (the dataset's table; a diffuse shell's own, longer grid).
#[derive(Clone, Debug)]
pub struct Shell {
    pub n: usize,
    pub l: usize,
    /// 1 for the first zeta.
    pub zeta: usize,
    pub polarization: bool,
    pub diffuse: bool,
    pub r: Vec<f64>,
    pub values: Vec<f64>,
}

/// The confined orbital of one basis state, for the run log.
#[derive(Clone, Debug)]
pub struct Confined {
    pub n: usize,
    pub l: usize,
    pub state: usize,
    pub orbital: Orbital,
}

/// The Gaussian polarization shell, for the run log.
#[derive(Clone, Debug)]
pub struct GaussianShell {
    pub l: usize,
    pub base_l: usize,
    pub r_cut: f64,
    pub r_char: f64,
    pub reference_radius: f64,
    /// The shell set includes the `r R_outer` zeta of the same `l`.
    pub orbital_zeta: bool,
}

/// What the recipe resolved, beside the shells.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub confined: Vec<Confined>,
    pub polarization: Option<GaussianShell>,
    /// Every diffuse shell built, accepted or not.
    pub diffuse: Vec<mandacaru_basis::diffuse::Row>,
}

/// A shell before its Fourier filter: its labels and the values the filter takes.
struct Unfiltered<R> {
    n: usize,
    l: usize,
    zeta: usize,
    polarization: bool,
    values: Buffer<R>,
}

/// What one task of the confinement region returns.
enum Part<R> {
    /// A basis state: its confined orbital (if the recipe confines), the radial it splits and its
    /// zetas.
    State {
        confined: Option<Orbital<R>>,
        radial: Vec<R>,
        zetas: Vec<Buffer<R>>,
    },
    /// The reference orbital the Gaussian polarization shell is sized from.
    Reference(Orbital<R>),
}

/// `task(i)` for every `i` in `0..count`, the results in index order, on the context's workers:
/// at most as many lanes as half of what is free holds `per_lane` bytes of (an estimate; one lane
/// always). A lane only schedules, so no result depends on the lane count; a refusal by the
/// budget while several lanes ran is retried on one lane, so that a memory limit that holds the
/// serial run never refuses the parallel one.
fn tasks_within<T: Send>(
    ctx: &Context,
    count: usize,
    per_lane: usize,
    task: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let lanes = ctx
        .lanes(Level::Threads, count)
        .min((ctx.free_budget_bytes() / 2 / per_lane.max(1)).max(1));
    let run =
        |lanes: usize| ctx.map_tasks(Level::Threads, &mut vec![(); lanes], count, |_, i| task(i));
    match run(lanes) {
        Err(Error::Budget { .. }) if lanes > 1 => run(1),
        outcome => outcome,
    }
}

/// An upper bound of the bytes the confinement of one orbital of `ds` holds at once: its two
/// uniform grids (the nodes of the table's reach at the finest spacing) carry the potential,
/// the projectors and the solver's vectors.
fn confinement_bytes<R: Real>(ds: &PawDataset) -> usize {
    let reach = R::constant(ds.r.as_slice().last().copied().unwrap_or(0.));
    let spacing = R::constant(mandacaru_basis::confinement::SPACING);
    let nodes = (reach / spacing).report().ceil() as usize + 2;
    let rank = ds.channels.values().map(|c| c.projectors.len()).max();
    nodes
        .saturating_mul(rank.unwrap_or(0) + 16)
        .saturating_mul(2 * size_of::<R>())
}

/// What a finished basis is stored under: the content digest of the dataset (its physics, not its
/// file), the recipe as text (every field, floats in their round-trip form) and the width of the
/// calling thread's workers, so that a stored basis is the one the same call would build.
#[derive(Clone, PartialEq, Eq)]
struct StoreKey {
    dataset: String,
    recipe: String,
    width: usize,
    precision: Precision,
}

/// The finished bases kept for the next call that asks for the same one, oldest first. A basis
/// depends on its dataset and recipe alone, and a run asks for the same few elements again and
/// again; the store is bounded by [`STORE_ENTRIES`] and [`STORE_BYTES`], and a basis is copied
/// out of it, so what a caller gets is its own.
static STORE: std::sync::Mutex<Vec<(StoreKey, usize, (Vec<Shell>, Report))>> =
    std::sync::Mutex::new(Vec::new());
const STORE_ENTRIES: usize = 24;
const STORE_BYTES: usize = 48 << 20;
/// The smallest memory budget a context must have for the store to answer: a smaller budget is a
/// request to be held to what a build holds, so such a context always builds, and a refusal by the
/// budget never depends on what ran before.
const STORE_MIN_BUDGET: usize = 256 << 20;

fn shells_bytes((shells, _): &(Vec<Shell>, Report)) -> usize {
    shells
        .iter()
        .map(|shell| (shell.r.len() + shell.values.len()) * size_of::<f64>())
        .sum::<usize>()
        + (4 << 10)
}

/// The basis shells of the element of `ds`, in build order (states, then polarization).
///
/// The states are independent of each other (the confined orbital and the zetas of each): each
/// is one task on the context's workers, as is the reference orbital of the polarization shell
/// and the bound level of each empty channel. The shells are assembled in the order of the
/// states, so the result does not depend on the thread count. The filters run one after another,
/// each on all the workers.
///
/// A basis already built for the same dataset content and recipe on the same width is returned
/// from a bounded store instead of being built again ([`StoreKey`]): the values are the ones the
/// build returned, bit for bit. A context with a budget below [`STORE_MIN_BUDGET`] builds.
pub fn species(ctx: &Context, ds: &PawDataset, recipe: &Recipe) -> Result<(Vec<Shell>, Report)> {
    species_in::<f64>(ctx, ds, recipe)
}

/// [`species`] in the arithmetic of `R`: the dataset's numbers are rounded once into `R`, the
/// orbitals, zetas, filter and diffuse shells are formed there, and the shells hold those
/// values (stored in float64, which holds every `R` exactly).
pub fn species_in<R: Real>(
    ctx: &Context,
    ds: &PawDataset,
    recipe: &Recipe,
) -> Result<(Vec<Shell>, Report)> {
    recipe.check()?;
    if ctx.memory_limit() < STORE_MIN_BUDGET {
        return build_species::<R>(ctx, ds, recipe);
    }
    let key = StoreKey {
        dataset: ds.content_sha256(ctx)?,
        recipe: format!("{recipe:?}"),
        width: ctx.lanes(Level::Threads, usize::MAX),
        precision: R::PRECISION,
    };
    {
        let store = STORE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, found)) = store.iter().find(|(stored, _, _)| *stored == key) {
            return Ok(found.clone());
        }
    }
    let built = build_species::<R>(ctx, ds, recipe)?;
    let bytes = shells_bytes(&built);
    if bytes <= STORE_BYTES {
        let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
        if !store.iter().any(|(stored, _, _)| *stored == key) {
            while store.len() >= STORE_ENTRIES
                || store.iter().map(|(_, held, _)| held).sum::<usize>() + bytes > STORE_BYTES
            {
                store.remove(0);
            }
            store.push((key, bytes, built.clone()));
        }
    }
    Ok(built)
}

fn build_species<R: Real>(
    ctx: &Context,
    ds: &PawDataset,
    recipe: &Recipe,
) -> Result<(Vec<Shell>, Report)> {
    recipe.check()?;
    let table = convert::<R>(ds.r.as_slice());
    let r = table.as_slice();
    let states = basis_states_in::<R>(ctx, ds)?;
    let tails = recipe.tail_norms.as_deref();
    let mut report = Report::default();
    let mut valence = std::collections::BTreeMap::new();
    for state in states.iter().filter(|s| !s.semicore) {
        valence.insert(state.l, state.state);
    }
    // The Gaussian polarization shell is sized from a reference orbital that no state's result
    // enters: it is one more task beside the states.
    let outer_l = states
        .iter()
        .filter(|s| !s.semicore)
        .max_by_key(|s| (s.n, s.l))
        .map_or(0, |s| s.l);
    // The default channel (`polarization_channel` unwritten) polarizes the outermost shell when an
    // occupied valence state of a higher `l` but a smaller `n` (the compact 3d of Zn, Ga, Ge, As
    // and their neighbors) would otherwise take the polarization shell: the outer `p` then keeps
    // a `d` freedom of its own. Without such a state the two rules give the same channel.
    let resolved;
    let recipe = if recipe.outer_channel.is_none()
        && states
            .iter()
            .any(|s| !s.semicore && !s.empty && s.l > outer_l)
    {
        resolved = Recipe {
            outer_channel: Some(true),
            ..recipe.clone()
        };
        &resolved
    } else {
        recipe
    };
    let reference_job = gaussian_target(recipe, &valence, outer_l).and_then(|(_, base)| base);
    let confinement = ctx.stage("basis confinement");
    let tasks = states.len() + usize::from(reference_job.is_some());
    let mut parts = tasks_within(
        ctx,
        tasks,
        confinement_bytes::<R>(ds),
        |i| -> Result<Part<R>> {
            let Some(&BasisState {
                l,
                state,
                semicore,
                empty,
                ..
            }) = states.get(i)
            else {
                let (l, state) = reference_job.expect("a task beyond the states is the reference");
                return confined_orbital(
                    ctx,
                    ds,
                    l,
                    state,
                    POLARIZATION_REFERENCE_SHIFT,
                    DEFAULT_WALL,
                )
                .map(Part::Reference);
            };
            let (confined, radial) = match recipe.energy_shift {
                Some(shift) => {
                    let confined = confined_orbital(ctx, ds, l, state, shift, recipe.wall)?;
                    let radial = confined.radial.clone();
                    (Some(confined), radial)
                }
                None if empty => (None, empty_channel_radial(ctx, ds, l)?),
                None => (
                    None,
                    convert(
                        ds.channels[&l]
                            .pseudo_waves
                            .get(state)
                            .ok_or_else(|| invalid("occupied state has no pseudo wave"))?
                            .as_slice(),
                    ),
                ),
            };
            let count = if semicore {
                recipe.semicore_zetas
            } else {
                recipe.zetas
            };
            let zetas = mandacaru_basis::radial::zeta_values(
                ctx,
                r,
                &radial,
                l as usize,
                count,
                recipe.split_norm,
                tails,
            )?;
            Ok(Part::State {
                confined,
                radial,
                zetas,
            })
        },
    )?;
    drop(confinement);
    let reference = match (reference_job, parts.pop()) {
        (Some(_), Some(Part::Reference(orbital))) => Some(orbital),
        (None, Some(state)) => {
            parts.push(state);
            None
        }
        _ => unreachable!("the last task is the reference orbital exactly when one was asked"),
    };
    let mut unfiltered = Vec::new();
    let mut cutoffs = std::collections::BTreeMap::new();
    let mut first_radials = std::collections::BTreeMap::new();
    for (basis_state, part) in states.iter().zip(parts) {
        let Part::State {
            confined,
            radial,
            zetas,
        } = part
        else {
            unreachable!("the tasks of the states return states");
        };
        let (l, lu) = (basis_state.l, basis_state.l as usize);
        if let Some(confined) = confined {
            if !basis_state.semicore {
                cutoffs.insert((l, basis_state.state), confined.r_c);
            }
            report.confined.push(Confined {
                n: basis_state.n,
                l: lu,
                state: basis_state.state,
                orbital: Orbital {
                    r_c: confined.r_c.report(),
                    energy: confined.energy.report(),
                    free_energy: confined.free_energy.report(),
                    radial: widen(&confined.radial),
                },
            });
        }
        if !basis_state.semicore {
            first_radials.entry(l).or_insert(radial);
        }
        for (index, values) in zetas.into_iter().enumerate() {
            unfiltered.push(Unfiltered {
                n: basis_state.n,
                l: lu,
                zeta: index + 1,
                polarization: false,
                values,
            });
        }
    }
    // The occupied valence of the element is its `s` channel only (an empty bound `d` level, as in
    // Ca, Sr and Ba, does not count): the polarization shell is then the one freedom the valence
    // electrons have above `s`. Hydrogen and helium (valence `n = 1`, no core under the orbital)
    // are not part of the measured set and keep the Gaussian shell alone.
    let s_only = states
        .iter()
        .filter(|s| !s.semicore && !s.empty)
        .all(|s| s.l == 0 && s.n >= 2);
    polarize(
        ctx,
        ds,
        recipe,
        (
            &valence,
            &cutoffs,
            &first_radials,
            reference,
            (s_only, outer_l),
        ),
        &mut unfiltered,
        &mut report,
    )?;
    let mut shells = band_limit(ctx, r, recipe.cutoff, unfiltered)?;
    if let Some((channels, sizing)) = &recipe.diffuse {
        add_diffuse::<R>(
            ctx,
            ds,
            recipe,
            channels.as_deref(),
            sizing,
            &mut shells,
            &mut report,
        )?;
    }
    Ok((shells, report))
}

/// The shells of `unfiltered` band-limited at `cutoff` (Bohr^-1; `None`: as they are), in the
/// order given. One filter at a time: each runs its transforms on all the context's workers
/// (`filter::filter` splits the wave-vectors and the radii over them), which a task per shell
/// would not do for a basis of fewer shells than workers.
fn band_limit<R: Real>(
    ctx: &Context,
    r: &[R],
    cutoff: Option<f64>,
    unfiltered: Vec<Unfiltered<R>>,
) -> Result<Vec<Shell>> {
    let _stage = ctx.stage("basis filters");
    let options = filter::Options::default();
    let values = unfiltered
        .iter()
        .map(|shell| match cutoff {
            None => Ok(shell.values.as_slice().to_vec()),
            Some(k_c) => filter::filter(ctx, r, shell.values.as_slice(), shell.l, k_c, &options)
                .map(|(values, _)| values),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(unfiltered
        .into_iter()
        .zip(values)
        .map(|(shell, values)| Shell {
            n: shell.n,
            l: shell.l,
            zeta: shell.zeta,
            polarization: shell.polarization,
            diffuse: false,
            r: widen(r),
            values: widen(&values),
        })
        .collect())
}

/// The Gaussian polarization shell's `l` (the first channel above the valence ones that has no
/// valence state of its own) and the valence state of the channel below it, if the recipe asks
/// for that shell and has the valence channels it is sized from; `None` for a recipe without
/// one (no polarization, the `r^k` shell, an unconfined basis, no valence channel).
fn gaussian_target(
    recipe: &Recipe,
    valence: &std::collections::BTreeMap<u32, usize>,
    outer_l: u32,
) -> Option<(u32, Option<(u32, usize)>)> {
    if recipe.polarizations == 0
        || recipe.energy_shift.is_none()
        || !recipe
            .gaussian_polarization
            .unwrap_or(recipe.energy_shift.is_some())
    {
        return None;
    }
    let (l, base) = polarization_channel(recipe, valence, outer_l)?;
    Some((l, base.map(|base| (base, valence[&base]))))
}

/// The channel the polarization shell is built on, whatever its kind: `l` is the first channel up
/// to the highest valence one that has no valence state (`l_max + 1` when every one has one), or
/// the one above the outermost shell with `polarization_channel="outer"`; `base` is the channel
/// below it when that is a valence one. `None` without a valence channel.
fn polarization_channel(
    recipe: &Recipe,
    valence: &std::collections::BTreeMap<u32, usize>,
    outer_l: u32,
) -> Option<(u32, Option<u32>)> {
    let l_max = *valence.keys().max()?;
    let l = if recipe.outer_channel == Some(true) {
        outer_l + 1
    } else {
        (0..=l_max)
            .find(|l| !valence.contains_key(l))
            .unwrap_or(l_max + 1)
    };
    Some((
        l,
        l.checked_sub(1).filter(|below| valence.contains_key(below)),
    ))
}

/// The polarization shells of the recipe, appended unfiltered to `shells`.
fn polarize<R: Real>(
    ctx: &Context,
    ds: &PawDataset,
    recipe: &Recipe,
    (valence, cutoffs, first_radials, reference, (s_only, outer_l)): (
        &std::collections::BTreeMap<u32, usize>,
        &std::collections::BTreeMap<(u32, usize), R>,
        &std::collections::BTreeMap<u32, Vec<R>>,
        Option<Orbital<R>>,
        (bool, u32),
    ),
    shells: &mut Vec<Unfiltered<R>>,
    report: &mut Report,
) -> Result<()> {
    let table = convert::<R>(ds.r.as_slice());
    let r = table.as_slice();
    let tails = recipe.tail_norms.as_deref();
    if recipe.polarizations == 0 {
        return Ok(());
    }
    let l_max = *valence
        .keys()
        .max()
        .ok_or_else(|| invalid("polarization needs a valence channel"))?;
    if !recipe
        .gaussian_polarization
        .unwrap_or(recipe.energy_shift.is_some())
    {
        // r^k R_{l-1}: one shell per extra l from the first empty channel `l` (the channel
        // above the outermost one when none is empty), each a single zeta.
        let (first, base) = polarization_channel(recipe, valence, outer_l)
            .ok_or_else(|| invalid("polarization needs a valence channel"))?;
        let (first, top) = match base {
            Some(base) => (first as usize, base),
            None => (l_max as usize + 1, l_max),
        };
        let outermost = &first_radials[&top];
        for offset in 0..recipe.polarizations {
            let l = first + offset;
            let shape = mandacaru_basis::pao::power_shape(r, outermost, offset + 1)?;
            for values in
                mandacaru_basis::radial::zeta_values(ctx, r, &shape, l, 1, recipe.split_norm, None)?
            {
                shells.push(Unfiltered {
                    n: l + 1,
                    l,
                    zeta: 1,
                    polarization: true,
                    values,
                });
            }
        }
        return Ok(());
    }
    if recipe.energy_shift.is_none() {
        return Err(invalid(format!(
            "the Gaussian polarization shell is sized from a confined orbital; {} is unconfined",
            ds.symbol
        )));
    }
    let (l, base) =
        gaussian_target(recipe, valence, outer_l).expect("the valence channels were checked");
    let base = base.ok_or_else(|| invalid("polarization needs the preceding valence channel"))?;
    let r_cut = cutoffs[&base];
    let reference = reference
        .expect("the reference orbital was formed beside the states")
        .r_c;
    let r_char = R::constant(
        recipe
            .character_fraction
            .unwrap_or_else(|| default_character_fraction(&ds.symbol)),
    ) * reference;
    let shape = mandacaru_basis::pao::polarization_radial(r, l as usize, r_cut, r_char)?;
    let zetas = mandacaru_basis::radial::zeta_values_by_fraction(
        ctx,
        r,
        &shape,
        l as usize,
        recipe.polarizations,
        recipe.split_norm,
        tails,
    )?;
    let gaussian_zetas = zetas.len();
    for (index, values) in zetas.into_iter().enumerate() {
        shells.push(Unfiltered {
            n: l as usize + 1,
            l: l as usize,
            zeta: index + 1,
            polarization: true,
            values,
        });
    }
    let orbital_zeta = recipe
        .orbital_zeta
        .unwrap_or(s_only && reference <= R::constant(ORBITAL_ZETA_MAX_REFERENCE_RADIUS));
    if orbital_zeta {
        let outer = first_radials
            .get(&base.0)
            .ok_or_else(|| invalid("the orbital polarization zeta needs the channel below"))?;
        shells.push(Unfiltered {
            n: l as usize + 1,
            l: l as usize,
            zeta: gaussian_zetas + 1,
            polarization: true,
            values: ctx.copy_slice(&mandacaru_basis::pao::power_shape(r, outer, 1)?)?,
        });
    }
    report.polarization = Some(GaussianShell {
        l: l as usize,
        base_l: base.0 as usize,
        r_cut: r_cut.report(),
        r_char: r_char.report(),
        reference_radius: reference.report(),
        orbital_zeta,
    });
    Ok(())
}

/// The diffuse shells of the element, after its ordinary ones: sized from the free-atom valence rms
/// radius of each channel (the stored bound wave of each valence state, the outermost of a channel;
/// an empty channel's bound level), or of the outermost valence orbital for a channel without one.
fn add_diffuse<R: Real>(
    ctx: &Context,
    ds: &PawDataset,
    recipe: &Recipe,
    channels: Option<&[usize]>,
    sizing: &mandacaru_basis::diffuse::Recipe,
    shells: &mut Vec<Shell>,
    report: &mut Report,
) -> Result<()> {
    let table = convert::<R>(ds.r.as_slice());
    let r = table.as_slice();
    let mut reference = std::collections::BTreeMap::<usize, R>::new();
    for BasisState {
        l,
        state,
        semicore,
        empty,
        ..
    } in basis_states_in::<R>(ctx, ds)?
    {
        if semicore {
            continue;
        }
        let radial = if empty {
            empty_channel_radial::<R>(ctx, ds, l)?
        } else {
            convert(ds.channels[&l].pseudo_waves[state].as_slice())
        };
        let rms = mandacaru_basis::diffuse::rms(r, &radial);
        let entry = reference.entry(l as usize).or_insert(R::ZERO);
        if rms > *entry {
            *entry = rms;
        }
    }
    let (&outermost, _) = reference
        .iter()
        .max_by(|a, b| a.1.total_order(*b.1))
        .ok_or_else(|| {
            invalid(format!(
                "{} has no valence orbital to size diffuse shells from",
                ds.symbol
            ))
        })?;
    let present: std::collections::BTreeSet<usize> = shells.iter().map(|s| s.l).collect();
    let wanted: Vec<usize> = match channels {
        None => present
            .into_iter()
            .filter(|&l| l <= DIFFUSE_PRESENT_L_MAX)
            .collect(),
        Some(list) => list.to_vec(),
    };
    let info: Vec<(usize, usize, R)> = wanted
        .iter()
        .map(|&l| {
            let source = if reference.contains_key(&l) {
                l
            } else {
                outermost
            };
            (l, source, reference[&source])
        })
        .collect();
    // The shells' values are numbers of `R` stored in float64: they return to `R` exactly.
    let held: Vec<(Vec<R>, Vec<R>)> = shells
        .iter()
        .map(|s| (convert(&s.r), convert(&s.values)))
        .collect();
    let existing: Vec<(usize, usize, &[R], &[R])> = shells
        .iter()
        .zip(&held)
        .map(|(s, (grid, values))| (s.n, s.l, grid.as_slice(), values.as_slice()))
        .collect();
    let (tables, rows) = mandacaru_basis::diffuse::build_tables(
        ctx,
        r,
        &existing,
        &info,
        sizing,
        recipe.cutoff,
        DIFFUSE_GRID_REACH,
        DIFFUSE_LINEAR_DEPENDENCE_TOL,
    )?;
    for (grid, values, n, l) in tables {
        shells.push(Shell {
            n,
            l,
            zeta: 1,
            polarization: false,
            diffuse: true,
            r: widen(&grid),
            values: widen(&values),
        });
    }
    report.diffuse = rows;
    Ok(())
}

/// One state a dataset's basis is built on: channel `l`, its partial wave `state`, its principal
/// number `n`, whether it is semicore and, for the bound level of an empty channel (calcium's 3d),
/// `empty` and that `level` (Hartree).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BasisState {
    pub l: u32,
    pub state: usize,
    pub n: usize,
    pub semicore: bool,
    pub empty: bool,
    pub level: Option<f64>,
}

/// The basis states: every occupied reference state, then the bound level of every empty channel
/// that has one (Li and Be keep their p channel for scattering only).
pub fn basis_states(ctx: &Context, ds: &PawDataset) -> Result<Vec<BasisState>> {
    basis_states_in::<f64>(ctx, ds)
}

/// [`basis_states`] with the empty channels' levels found in the arithmetic of `R`.
pub fn basis_states_in<R: Real>(ctx: &Context, ds: &PawDataset) -> Result<Vec<BasisState>> {
    let mut states = Vec::new();
    let state_of = |l: u32, state: usize, level: Option<f64>| {
        let n = ds.channels[&l].n as usize + state;
        BasisState {
            l,
            state,
            n,
            semicore: is_semicore(ds, n, l),
            empty: level.is_some(),
            level,
        }
    };
    for (&l, channel) in &ds.channels {
        for (state, &occupation) in channel.occupations.data().iter().enumerate() {
            if occupation > 0. {
                states.push(state_of(l, state, None));
            }
        }
    }
    // The levels of the empty channels are independent searches.
    let _stage = ctx.stage("basis states");
    let empty: Vec<u32> = ds
        .channels
        .iter()
        .filter(|&(&l, channel)| {
            !(channel.occupations.data().iter().any(|&o| o > 0.)
                || (l == 1 && (ds.symbol == "Li" || ds.symbol == "Be")))
        })
        .map(|(&l, _)| l)
        .collect();
    let levels = tasks_within(ctx, empty.len(), confinement_bytes::<R>(ds), |i| {
        empty_channel_level::<R>(ctx, ds, empty[i])
    })?;
    for (&l, level) in empty.iter().zip(levels) {
        if level < R::constant(-1e-3) {
            states.push(state_of(l, 0, Some(level.report())));
        }
    }
    Ok(states)
}

fn is_semicore(ds: &PawDataset, n: usize, l: u32) -> bool {
    ds.semicore_subshells
        .iter()
        .any(|shell| shell.len() >= 2 && shell[0] == n as i64 && shell[1] == l as i64)
}

/// The arrays of one channel in the arithmetic of the run.
struct ChannelArrays<R> {
    table: Vec<R>,
    local: Vec<R>,
    projectors: Vec<R>,
    coupling: Vec<R>,
    overlap: Vec<R>,
    wave: Vec<R>,
    rank: usize,
    l: usize,
    r_cut: R,
}

impl<R: Real> ChannelArrays<R> {
    fn new(ds: &PawDataset, l: u32, wave: &[f64]) -> Self {
        let channel = &ds.channels[&l];
        Self {
            table: convert(ds.r.as_slice()),
            local: convert(ds.v_local_screened.as_slice()),
            projectors: channel
                .projectors
                .iter()
                .flat_map(|p| p.as_slice().iter().map(|&x| R::constant(x)))
                .collect(),
            coupling: convert(channel.coupling_screened.data()),
            overlap: convert(channel.overlap_correction.data()),
            wave: convert(wave),
            rank: channel.projectors.len(),
            l: l as usize,
            r_cut: R::constant(channel.r_cut),
        }
    }

    fn data(&self) -> ChannelData<'_, R> {
        ChannelData {
            table: &self.table,
            local: &self.local,
            projectors: &self.projectors,
            rank: self.rank,
            coupling: &self.coupling,
            overlap: &self.overlap,
            wave: &self.wave,
            l: self.l,
            r_cut: self.r_cut,
        }
    }
}

fn spectrum_box<R: Real>(data: &ChannelData<'_, R>) -> Result<R> {
    let (lo, hi) = super::diagnose::spectrum::EXTENT_BOUNDS;
    super::checks::spectrum_extent(
        data.table,
        data.wave,
        super::diagnose::spectrum::EXTENT_FLOOR,
        lo,
        hi,
    )
}

/// The lowest level (Hartree) of an empty channel in the box of the spectrum rule.
pub fn empty_channel_level<R: Real>(ctx: &Context, ds: &PawDataset, l: u32) -> Result<R> {
    let wave = ds.channels[&l]
        .pseudo_waves
        .first()
        .ok_or_else(|| invalid("empty channel has no reference pseudo wave"))?;
    let arrays = ChannelArrays::<R>::new(ds, l, wave.as_slice());
    let extent = spectrum_box(&arrays.data())?;
    super::pao::bound_level(ctx, arrays.data(), extent)
}

/// The lowest eigenstate of an empty channel, `R(r)` on the dataset's table.
pub fn empty_channel_radial<R: Real>(ctx: &Context, ds: &PawDataset, l: u32) -> Result<Vec<R>> {
    let wave = ds.channels[&l]
        .pseudo_waves
        .first()
        .ok_or_else(|| invalid("empty channel has no reference pseudo wave"))?;
    let arrays = ChannelArrays::<R>::new(ds, l, wave.as_slice());
    let extent = spectrum_box(&arrays.data())?;
    Ok(super::pao::bound_radial(ctx, arrays.data(), extent)?.0)
}

/// The orbital of channel `l`, `state`, confined so that its level rises by `shift` eV in `wall`.
pub fn confined_orbital<R: Real>(
    ctx: &Context,
    ds: &PawDataset,
    l: u32,
    state: usize,
    shift: f64,
    (amplitude, inner_fraction): (f64, f64),
) -> Result<Orbital<R>> {
    let wave = ds.channels[&l]
        .pseudo_waves
        .get(state)
        .ok_or_else(|| invalid("occupied state has no corresponding pseudo wave"))?;
    let arrays = ChannelArrays::<R>::new(ds, l, wave.as_slice());
    let prepared = Prepared::new(ctx, arrays.data())?;
    let wall = mandacaru_basis::confinement::Potential {
        amplitude,
        inner_fraction,
    };
    orbital(ctx, &prepared, shift, &wall, state, None)?.map_err(|reach| {
        invalid(format!(
            "orbital does not fit table at reach {}",
            reach.report()
        ))
    })
}
