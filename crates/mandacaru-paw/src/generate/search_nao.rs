//! Candidate recipe generation and parallel gate/transferability search for `PAW-NAO` datasets
//! (PN-6).
//!
//! Because `PAW-NAO` replaces the uniform Cartesian grid with atom-centered radial and angular
//! quadrature, the Fourier-softness constraints that exist only for uniform meshes or plane-wave
//! cutoffs (`q_cut`, `norm_deficit`, wide spheres) can be relaxed and measured one knob class at a
//! time against the `v4` baseline.
use super::{
    channel_radii,
    recipe::{Cutoffs, Recipe},
    reference::solve_reference,
    search::{self, Attempt, Mode, Options as SearchOptions, Pinned, Review},
};
use crate::{
    atom_scf::AtomSolver,
    diagnose::{self, reference::AeLogs},
    record::{digits::LIBRARY_STRIDE, Family, PawDataset},
    validate::{self, report::Row, transfer, GateReport, Measured, Options as GateOptions},
};
use mandacaru_math::{Context, Result};
use mandacaru_models::{atom::Atom, relativity::Treatment};
use std::collections::BTreeMap;

/// The knob class relaxed relative to the `v4` `PAW-LCAO` baseline recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnobClass {
    /// Identical construction to `v4`, tagged `Family::PawNao`.
    Baseline,
    /// Relaxed wave-vector cutoff `q_cut` (higher Fourier reach allowed on radial grids).
    RelaxedQCut,
    /// Norm-conserving smooth partial waves (`norm_deficit = Some(0.0)`).
    NormConserving,
    /// Free smooth partial waves without a norm-deficit constraint (`norm_deficit = None`).
    FreeSmoothWaves,
    /// Smaller augmentation radii (`rc_scale < 1.0`, tighter non-overlapping spheres).
    TighterRadii,
    /// Third scattering projector per channel (`third_reference`) with orthonormalized rebasing.
    ThirdProjector,
    /// Empty `l = 2` channel on p-block elements (`extra_l = 1`).
    EmptyDChannel,
    /// Smaller compensation-charge radius (`r_g < min(r_c)`).
    SmallerCompensation,
    /// Adjusted local potential (`local_factor` / `local_shift`).
    LocalPotential,
    /// Combined multi-knob relaxation (tighter radii + high `q_cut` + norm/projector/comp knobs).
    Combined,
}

impl KnobClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::RelaxedQCut => "q_cut",
            Self::NormConserving => "norm_deficit=0",
            Self::FreeSmoothWaves => "norm_deficit=none",
            Self::TighterRadii => "tighter_rc",
            Self::ThirdProjector => "third_proj",
            Self::EmptyDChannel => "empty_d",
            Self::SmallerCompensation => "smaller_rg",
            Self::LocalPotential => "local_pot",
            Self::Combined => "combined",
        }
    }
}

/// One named `PAW-NAO` candidate recipe to build, gate-check, and score.
#[derive(Debug, Clone)]
pub struct NaoCandidate {
    pub label: String,
    pub knob: KnobClass,
    pub recipe: Recipe,
    /// Whether augmentation radii / local potential are pinned during ghost repair.
    pub pinned: Pinned,
}

/// The result of generating and gating one `PAW-NAO` candidate against the all-electron atom.
#[derive(Debug)]
pub struct CandidateEval {
    pub label: String,
    pub knob: KnobClass,
    pub recipe: Recipe,
    pub dataset: PawDataset,
    pub report: GateReport,
    /// `true` iff every non-advisory `PAW-NAO` per-file gate (G1–G6, G8–G11, G13, G14, T0) passed.
    pub passed: bool,
    /// Maximum `|PAW - AE|` T0 transferability error (meV) across bound configurations.
    pub t0_max_mev: f64,
    /// RMS `|PAW - AE|` T0 transferability error (meV) across bound configurations.
    pub t0_rms_mev: f64,
    /// Worst near-window (`+-0.5 Ha`) scalar scattering phase error (rad).
    pub phase_near: f64,
    /// Worst far-window (`+-1.0 Ha`) scalar scattering phase error (rad).
    pub phase_far: f64,
    /// Worst projector overlap matrix `B` condition number (G6).
    pub cond_b: f64,
    /// Widest augmentation / local sphere radius (Bohr).
    pub widest_rc: f64,
    /// Worst G14 ionic tail deviation `|r v_local + Zv|` (e).
    pub ionic_tail: f64,
}

/// Resolve the baseline `PAW-NAO` recipe for `symbol` (`v4` policy tables with `Family::PawNao`).
pub fn baseline_recipe(symbol: &str, functional: &str, treatment: Treatment) -> Result<Recipe> {
    let mut recipe = Recipe::for_dataset(symbol, functional, treatment)?;
    recipe.family = Family::PawNao;
    Ok(recipe)
}

/// Build scaled per-channel augmentation radii `scale * r_c(l)` from the resolved reference atom.
fn scaled_radii(base: &BTreeMap<usize, f64>, scale: f64) -> BTreeMap<usize, f64> {
    base.iter()
        .map(|(&l, &r)| (l, (r * scale).max(0.55)))
        .collect()
}

/// Build the structured PN-6 candidate list for `symbol` covering every relaxed knob class
/// (single-knob ablations plus promising multi-knob combinations).
pub fn nao_candidates(
    ctx: &Context,
    symbol: &str,
    functional: &str,
    treatment: Treatment,
) -> Result<(Atom, Vec<NaoCandidate>)> {
    let base = baseline_recipe(symbol, functional, treatment)?;
    let atom = solve_reference(ctx, &base)?;
    let base_radii = channel_radii(ctx, &base, &atom)?;
    let min_rc = base_radii
        .values()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(0.6);

    let mut out = Vec::new();
    let mut push = |label: &str, knob: KnobClass, recipe: Recipe, pin_rc: bool| {
        out.push(NaoCandidate {
            label: label.to_string(),
            knob,
            recipe,
            pinned: Pinned {
                r_cut: pin_rc,
                r_cut_local: false,
                local_shift: false,
            },
        });
    };

    // 0. Baseline (v4 recipe tagged PawNao) + un-hardened policy baseline (without plane-wave
    // softness overrides from `tables_hardness`)
    push("v4_baseline", KnobClass::Baseline, base.clone(), false);
    if let Ok(mut raw) = Recipe::tabulated(symbol, functional, treatment, true) {
        raw.family = Family::PawNao;
        raw.rebasis = Some(1.0);
        if raw != base {
            push("unhardened", KnobClass::RelaxedQCut, raw, false);
        }
    }

    // 1. Relaxed q_cut (higher wave-vector reach on radial grids; rebasis keeps B well-conditioned)
    for q in [10.0_f64, 14.0] {
        let mut r = base.clone();
        r.q_cut = q;
        r.q_cut_by_l.clear();
        r.rebasis = Some(1.0);
        push(&format!("qcut_{q:.0}"), KnobClass::RelaxedQCut, r, false);
    }

    // 2. Norm conservation (`norm_deficit = 0`) and free smooth waves (`norm_deficit = None`)
    {
        let mut r = base.clone();
        r.norm_deficit = Some(0.0);
        r.rebasis = Some(1.0);
        push("norm_deficit_0", KnobClass::NormConserving, r, false);
    }
    {
        let mut r = base.clone();
        r.norm_deficit = None;
        r.rebasis = Some(1.0);
        push("norm_deficit_none", KnobClass::FreeSmoothWaves, r, false);
    }

    // 3. Smaller augmentation radii (better transferability, less overlap at short bonds)
    for (tag, scale, q) in [
        ("rc_0.90", 0.90, 10.0_f64),
        ("rc_0.85", 0.85, 12.0_f64),
        ("rc_0.82", 0.82, 14.0_f64),
        ("rc_0.75", 0.75, 14.0_f64),
    ] {
        let mut r = base.clone();
        r.cutoff_table = scaled_radii(&base_radii, scale);
        r.cutoffs = Cutoffs::Rule;
        r.q_cut = q;
        r.q_cut_by_l.clear();
        r.rebasis = Some(1.0);
        push(tag, KnobClass::TighterRadii, r, false);
    }

    // 4. Three projectors per channel (`third_reference` + orthonormalized rebasing)
    for (tag, e3) in [("proj3_1.5", 1.5_f64), ("proj3_2.5", 2.5)] {
        let mut r = base.clone();
        r.third_reference = Some(e3);
        r.third_valence_only = true;
        r.rebasis = Some(1.0);
        r.q_cut = 12.0;
        r.q_cut_by_l.clear();
        push(tag, KnobClass::ThirdProjector, r, false);
    }

    // 5. Empty l=2 channel for p-block / light elements (if not already present)
    if base.extra_l == 0 {
        let mut r = base.clone();
        r.extra_l = 1;
        r.rebasis = Some(1.0);
        push("extra_l_1", KnobClass::EmptyDChannel, r, false);
    }

    // 6. Smaller compensation radius (strictly inside the smallest augmentation sphere)
    for (tag, frac) in [("rg_0.85", 0.85), ("rg_0.75", 0.75)] {
        let mut r = base.clone();
        r.compensation_radius = Some(min_rc * frac);
        r.rebasis = Some(1.0);
        push(tag, KnobClass::SmallerCompensation, r, false);
    }

    // 7. Local potential choices (tighter local radius & shifted origin)
    {
        let mut r = base.clone();
        r.local_factor = 0.90;
        r.rebasis = Some(1.0);
        push("local_0.90", KnobClass::LocalPotential, r, false);
    }
    for (tag, shift) in [("local_shift_-0.5", -0.5_f64), ("local_shift_+0.5", 0.5)] {
        let mut r = base.clone();
        r.local_shift += shift;
        r.rebasis = Some(1.0);
        push(tag, KnobClass::LocalPotential, r, false);
    }

    // 8. Combined relaxed recipes (tighter radii + norm conservation / free waves + rg)
    for (tag, scale, q, nd, rg_frac) in [
        ("comb_rc90_nd0", 0.90, 10.0_f64, Some(0.0), None),
        ("comb_rc90_ndnone", 0.90, 10.0_f64, None, None),
        ("comb_rc88_nd0", 0.88, 12.0_f64, Some(0.0), None),
        ("comb_rc88_ndnone", 0.88, 12.0_f64, None, None),
        ("comb_rc82_nd0", 0.82, 14.0_f64, Some(0.0), None),
        ("comb_rc82_ndnone", 0.82, 14.0_f64, None, None),
        ("comb_rc85_nd0_rg85", 0.85, 12.0_f64, Some(0.0), Some(0.85)),
        ("comb_rc85_ndnone_rg85", 0.85, 12.0_f64, None, Some(0.85)),
        ("comb_rc90_rg80", 0.90, 10.0_f64, base.norm_deficit, Some(0.80)),
    ] {
        let mut r = base.clone();
        r.cutoff_table = scaled_radii(&base_radii, scale);
        r.cutoffs = Cutoffs::Rule;
        r.q_cut = q;
        r.q_cut_by_l.clear();
        r.norm_deficit = nd;
        r.rebasis = Some(1.0);
        if let Some(frac) = rg_frac {
            r.compensation_radius = Some(min_rc * scale * frac);
        }
        push(tag, KnobClass::Combined, r, false);
    }

    Ok((atom, out))
}

/// Cap repair remedies during parallel candidate screening so dead-end recipes fail fast instead
/// of exhausting all fallback ladders; winning recipes still pass through full `build_at_library_stride`.
struct FastRepair(usize);

impl Review for FastRepair {
    fn remedies(&self, mut table: Vec<Attempt>) -> Vec<Attempt> {
        table.truncate(self.0);
        table
    }
}

/// Evaluate one `PAW-NAO` candidate against the shared solved reference `atom` and all per-file
/// `PAW-NAO` gates (`G2–G6, G8–G11, G13, G14, T0`, with `G7` advisory).
pub fn evaluate_candidate(
    ctx: &Context,
    candidate: &NaoCandidate,
    atom: &Atom,
    atom_solver: Option<AtomSolver>,
) -> Option<CandidateEval> {
    let mut logs = AeLogs::new();
    let search_opts = SearchOptions {
        mode: Mode::Repair,
        pinned: candidate.pinned,
    };
    let searched = search::search_reviewed_logged(
        ctx,
        &candidate.recipe,
        &search_opts,
        atom,
        &FastRepair(5),
        &mut logs,
    )
    .ok()?;
    let dataset = searched.generated.dataset;
    let diagnosis = searched.diagnosis?;
    let smooth = diagnose::view::Smooth::scalar(ctx, &dataset).ok()?;
    let ae = diagnose::reference::AllElectron::new(
        atom,
        smooth.atomic_number,
        &smooth.frozen,
        &smooth.semicore,
    );
    let unprojected_missing = diagnose::quality::unprojected_missing_states(&smooth, &ae).ok()?;
    let measured = Measured {
        diagnosis: diagnosis.clone(),
        unprojected_missing,
    };
    let gate_opts = GateOptions {
        measured: Some(&measured),
        reload_shift: None,
        twin: None,
        bond: None,
        recorded_defects: false,
        spin_orbit_width: None,
        atom_solver,
        transfer: false,
    };
    let mut report = validate::validate(ctx, &dataset, &gate_opts).ok()?;
    // Evaluate T0 transferability at `LIBRARY_STRIDE` (matching the stored file's radial grid
    // density rather than the dense in-memory generator grid) only when fast per-file gates pass.
    if report.passed() && !transfer::configurations(&dataset.symbol).is_empty() {
        const HARTREE_MEV: f64 = 27_211.386_245_988;
        if let Ok(transfers) = transfer::transfer(ctx, &dataset, true, LIBRARY_STRIDE) {
            for t in transfers {
                let name = format!("G-transfer {}", t.label);
                let error = (t.error * HARTREE_MEV).abs();
                report.rows.push(if !t.bound {
                    Row::not_applicable(
                        "T0",
                        name,
                        "the final configuration has a level above zero: its energy depends on the box",
                    )
                } else {
                    match transfer::bound_mev(&dataset.symbol) {
                        Some(bound) => Row::at_most("T0", name, error, bound),
                        None => Row::measured("T0", name, error, "meV, no bound for this element"),
                    }
                });
            }
        }
    }
    let passed = report.passed();

    let t0_vals: Vec<f64> = report
        .rows
        .iter()
        .filter(|row| row.gate == "T0")
        .filter_map(|row| row.value)
        .filter(|v| v.is_finite())
        .collect();
    let t0_max_mev = t0_vals.iter().copied().fold(0.0_f64, f64::max);
    let t0_rms_mev = if t0_vals.is_empty() {
        0.0
    } else {
        (t0_vals.iter().map(|v| v * v).sum::<f64>() / t0_vals.len() as f64).sqrt()
    };
    let phase_near = diagnosis
        .phases
        .iter()
        .filter(|(k, _)| k.kappa.is_none())
        .map(|(_, p)| p[0].abs())
        .fold(0.0_f64, f64::max);
    let phase_far = diagnosis
        .phases
        .iter()
        .filter(|(k, _)| k.kappa.is_none())
        .map(|(_, p)| p[1].abs())
        .fold(0.0_f64, f64::max);
    let cond_b = dataset
        .channels
        .values()
        .map(validate::record_gates::projector_condition)
        .fold(0.0_f64, f64::max);
    let widest_rc = dataset
        .channels
        .values()
        .map(|c| c.r_cut)
        .fold(dataset.r_cut_local, f64::max);
    let ionic_tail = report
        .rows
        .iter()
        .find(|row| row.gate == "G14" && row.check.starts_with("ionic tail"))
        .and_then(|row| row.value)
        .unwrap_or(f64::NAN);

    Some(CandidateEval {
        label: candidate.label.clone(),
        knob: candidate.knob,
        recipe: candidate.recipe.clone(),
        dataset,
        report,
        passed,
        t0_max_mev,
        t0_rms_mev,
        phase_near,
        phase_far,
        cond_b,
        widest_rc,
        ionic_tail,
    })
}

/// Evaluate every candidate in `candidates` in parallel across worker lanes using the shared
/// reference `atom`, returning all candidates that built cleanly sorted by
/// `(passed desc, t0_rms_mev asc, phase_near asc)`.
pub fn evaluate_candidates_parallel(
    ctx: &Context,
    candidates: &[NaoCandidate],
    atom: &Atom,
    atom_solver: Option<AtomSolver>,
) -> Vec<CandidateEval> {
    let mut results: Vec<CandidateEval> = ctx.run(|| {
        mandacaru_kernels::runtime::run_tasks(candidates.iter().map(|cand| {
            move || evaluate_candidate(ctx, cand, atom, atom_solver)
        }))
        .into_iter()
        .flatten()
        .collect()
    });
    results.sort_by(|a, b| {
        b.passed
            .cmp(&a.passed)
            .then_with(|| a.t0_rms_mev.total_cmp(&b.t0_rms_mev))
            .then_with(|| a.phase_near.total_cmp(&b.phase_near))
    });
    results
}
