//! DFT+U in the periodic SCF: shell tables, occupations, energy and per-spin operators.
//!
//! The correction acts on the occupation matrix `n^sigma = W^T R^sigma W` of a few shells
//! (`R^sigma = sum_k w_k C^dagger D^sigma_k C` over the shell's projectors, `W` the PAW
//! partial-wave weights of `paw::shell`). `models::hubbard` supplies `E_U(n)` and
//! `V = dE_U/dn`; the operator `O = W V W^T` is scattered into the `p x p` projector space and
//! enters the Fock matrix through the same `C O C^dagger` seam as the PAW moment operator.
//!
//! Energies are Hartree, like the rest of the snapshot. A restricted run holds the spin-summed
//! density, so each spin channel gets `n = (W^T R W) / 2` and `E_U` counts both.
//!
//! On a k mesh reduced by the crystal's operations or time reversal the occupations are completed
//! over them (`hubbard_symmetry`), so the wedge gives the occupations of the full mesh.
//!
//! Persistence: the snapshot JSON carries a self-contained `hubbard` object
//! (`form`, `shells[{atom, symbol, l, u, j, projectors, weights, projector_basis, seed}]`; `form` is
//! a [`Form`] name). The table is built from the user's option by `hubbard_table`. Projectors are
//! global indices ordered `m = -l..l` then radial index; `seed` is `{n_electrons, moment}` or
//! explicit per-spin occupations (`{occupations: [spin][p*p][re, im]}`).
use super::{
    input::{count, number},
    invalid, Crystal,
};
use crate::real::PeriodicReal;
use mandacaru_math::{product, storage::MatrixSource, storage::Precision, Real, Result, C64};
use mandacaru_models::{
    hubbard as model, hubbard::Form, hubbard::Hubbard, hubbard::Projector, hubbard::Spin,
    hubbard_liechtenstein as liechtenstein_model, hubbard_slater::Basis, hubbard_slater::Ratios,
    hubbard_spinor as spinor_model, hubbard_spinor::Layout as SpinorLayout,
    hubbard_spinor::Occupation as SpinorOcc,
};
use mandacaru_paw::shell::{self, OrthonormalMetric};
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::{json, Value};
use std::mem::size_of;

type Matrix = DMatrix<C64>;

/// A float64 table of the run (a seed) rounded once to the scalar `R` of the SCF that starts
/// from it: the identity at float64.
pub fn round<R: Real>(table: &[Vec<C64>]) -> Vec<Vec<Complex<R>>> {
    table
        .iter()
        .map(|m| {
            m.iter()
                .map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
                .collect()
        })
        .collect()
}
pub const MAX_SHELLS: usize = 4096;
const MAX_WEIGHTS: usize = 8;
/// Most integer starts [`Spec::integer_starts`] offers a stalled run.
pub const MAX_INTEGER_STARTS: usize = 64;
/// Heap bytes one parsed shell holds at most (logical sizes): eight weights, the `7 x 8`
/// projector indices of an f shell and a two-spin explicit seed. `Spec::parse` takes no
/// `Context`: this bound times [`MAX_SHELLS`] (about 9 MB, 2x with `Vec` slack) is all the table
/// adds outside the budget.
pub const MAX_SHELL_BYTES: usize = size_of::<Shell>()
    + MAX_WEIGHTS * size_of::<f64>()
    + 7 * MAX_WEIGHTS * size_of::<usize>()
    + 2 * 49 * size_of::<C64>();
/// Bound on the table of a snapshot ([`MAX_SHELL_BYTES`] per shell).
pub const MAX_TABLE_BYTES: usize = MAX_SHELLS * MAX_SHELL_BYTES;

/// Where the occupation matrices start: a diagonal seed cannot break orbital degeneracy.
#[derive(Debug, Clone, PartialEq)]
pub enum Seed {
    /// `n_sigma = clamp((N +- moment) / (2 (2l+1)), 0, 1)` times the identity; the first spin
    /// channel takes `+ moment`, the shell's own signed moment (an antiferromagnetic seed gives
    /// its sites opposite signs). A restricted run has none: `N / (2 (2l+1))`; a nonzero moment
    /// there is refused at parse time. A run that this seed leaves unconverged is repeated from
    /// [`Spec::integer_starts`] (`Crystal::solve_with`).
    Moment { n_electrons: f64, moment: f64 },
    /// One Hermitian `p x p` row-major matrix per spin channel.
    Occupations(Vec<Vec<C64>>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Shell {
    pub atom: usize,
    pub symbol: String,
    pub l: usize,
    /// Hartree.
    pub u: f64,
    pub j: f64,
    pub ratios: Ratios,
    /// Global projector indices, `m = -l..l` then radial index.
    pub projectors: Vec<usize>,
    /// One partial-wave weight per radial index (`paw::shell::weights`).
    pub weights: Vec<f64>,
    /// Informational: the projector basis the weights were taken in.
    pub basis: Option<String>,
    /// Origin of `(U, J)` (e.g. `"user"`, `"linear-response"`, `"lr-scf"`).
    pub source: Option<String>,
    /// Sphere norm fraction of the reference partial wave inside `r_cut` (`U8-a`).
    pub sphere_fraction: Option<f64>,
    pub seed: Seed,
}

impl Shell {
    pub fn size(&self) -> usize {
        2 * self.l + 1
    }
    /// `U - J` in Hartree.
    pub fn u_eff(&self) -> f64 {
        self.u - self.j
    }
    fn parse(v: &Value, form: Form, projectors: usize, spins: usize, spinor: bool) -> Result<Self> {
        let l = count(&v["l"], "Hubbard shell l")?;
        if model::shell_letter(l).is_none() {
            return Err(invalid(format!(
                "Hubbard shells are s, p, d, or f (l = 0..=3), not l = {l}"
            )));
        }
        let (u, j) = (number(&v["u"], "Hubbard U")?, number(&v["j"], "Hubbard J")?);
        Hubbard::with_form(u, j, form)?;
        let f4_f2 = (!v["f4_f2"].is_null())
            .then(|| number(&v["f4_f2"], "Hubbard F^4/F^2 ratio"))
            .transpose()?;
        let f6_f2 = (!v["f6_f2"].is_null())
            .then(|| number(&v["f6_f2"], "Hubbard F^6/F^2 ratio"))
            .transpose()?;
        let ratios = Ratios::new(l, f4_f2, f6_f2)?;
        let weights = v["weights"]
            .as_array()
            .filter(|w| (1..=MAX_WEIGHTS).contains(&w.len()))
            .ok_or_else(|| invalid("Hubbard weights need one to eight values"))?
            .iter()
            .map(|w| number(w, "Hubbard weight"))
            .collect::<Result<Vec<_>>>()?;
        let listed = v["projectors"]
            .as_array()
            .filter(|p| p.len() == (2 * l + 1) * weights.len())
            .ok_or_else(|| {
                invalid(format!(
                    "a Hubbard shell with l = {l} and {} radial projectors needs {} projector indices",
                    weights.len(),
                    (2 * l + 1) * weights.len()
                ))
            })?
            .iter()
            .map(|i| count(i, "Hubbard projector index"))
            .collect::<Result<Vec<_>>>()?;
        if listed.iter().any(|i| *i >= projectors) {
            return Err(invalid(format!(
                "a Hubbard projector index is outside the basis ({projectors} projectors)"
            )));
        }
        let seed = &v["seed"];
        let seed = if seed["occupations"].is_null() {
            let n_electrons = number(&seed["n_electrons"], "Hubbard seed electrons")?;
            if !(0. ..=(4 * l + 2) as f64).contains(&n_electrons) {
                return Err(invalid("Hubbard seed electrons must lie in [0, 2(2l+1)]"));
            }
            let moment = number(&seed["moment"], "Hubbard seed moment")?;
            if spins == 1 && !spinor && moment != 0. {
                return Err(invalid(format!(
                    "a restricted run has no spin polarization: the Hubbard seed moment {moment} \
                     of a shell must be 0 (use an unrestricted crystal)"
                )));
            }
            Seed::Moment {
                n_electrons,
                moment,
            }
        } else {
            let channels = seed["occupations"]
                .as_array()
                .filter(|a| a.len() == if spinor { 1 } else { spins })
                .ok_or_else(|| invalid("Hubbard seed needs one occupation matrix per spin"))?;
            let p = 2 * l + 1;
            let side = if spinor { 2 * p } else { p };
            let matrices = channels
                .iter()
                .map(|channel| {
                    let pairs = channel
                        .as_array()
                        .filter(|a| a.len() == side * side)
                        .ok_or_else(|| invalid("Hubbard seed matrix has the wrong size"))?;
                    let n = pairs
                        .iter()
                        .map(|z| {
                            let z = z
                                .as_array()
                                .filter(|z| z.len() == 2)
                                .ok_or_else(|| invalid("Hubbard seed needs [re, im] pairs"))?;
                            Ok(C64::new(
                                number(&z[0], "Hubbard seed")?,
                                number(&z[1], "Hubbard seed")?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    validate_occupation(l, spinor, &n)?;
                    Ok(n)
                })
                .collect::<Result<Vec<_>>>()?;
            Seed::Occupations(matrices)
        };
        let sphere_fraction = (!v["sphere_fraction"].is_null())
            .then(|| number(&v["sphere_fraction"], "Hubbard sphere fraction"))
            .transpose()?;
        Ok(Self {
            atom: count(&v["atom"], "Hubbard atom")?,
            symbol: v["symbol"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| invalid("a Hubbard shell needs an element symbol"))?
                .to_string(),
            l,
            u,
            j,
            ratios,
            projectors: listed,
            weights,
            basis: v["projector_basis"].as_str().map(str::to_string),
            source: v["U_source"]
                .as_str()
                .or_else(|| v["u_source"].as_str())
                .map(str::to_string),
            sphere_fraction,
            seed,
        })
    }
    fn to_json(&self) -> Value {
        let seed = match &self.seed {
            Seed::Moment {
                n_electrons,
                moment,
            } => json!({"n_electrons": n_electrons, "moment": moment}),
            Seed::Occupations(m) => json!({"occupations": m.iter().map(|n| n.iter()
                .map(|z| [z.re, z.im]).collect::<Vec<_>>()).collect::<Vec<_>>()}),
        };
        let mut out = json!({"atom": self.atom, "symbol": self.symbol, "l": self.l, "u": self.u, "j": self.j,
               "projectors": self.projectors, "weights": self.weights, "projector_basis": self.basis,
               "seed": seed});
        if let Some(map) = out.as_object_mut() {
            if let Some(source) = &self.source {
                map.insert("U_source".into(), json!(source));
            }
            if let Some(frac) = self.sphere_fraction {
                map.insert("sphere_fraction".into(), json!(frac));
            }
            if Ratios::default_for(self.l).is_ok_and(|d| self.ratios != d) {
                map.insert("f4_f2".into(), json!(self.ratios.f4_f2));
                if let Some(f6) = self.ratios.f6_f2 {
                    map.insert("f6_f2".into(), json!(f6));
                }
            }
        }
        out
    }
}

/// The `hubbard` object of a snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub form: Form,
    pub projector: Projector,
    pub shells: Vec<Shell>,
}

/// Occupations and the converged per-spin operators, as the SCF leaves them.
pub struct Report<R: Real = f64> {
    pub shells: usize,
    /// `[spin * shells + shell]`, each `(2l+1)^2` row-major and Hermitian.
    pub occupations: Vec<Vec<Complex<R>>>,
    /// The `p x p` operator of each spin channel that the last diagonalization used.
    pub operators: Vec<DMatrix<Complex<R>>>,
}

impl<R: Real> Report<R> {
    /// The report in the scalar `S`, each value widened exactly and rounded once.
    pub fn converted<S: Real>(&self) -> Report<S> {
        let one =
            |z: &Complex<R>| Complex::new(S::constant(z.re.report()), S::constant(z.im.report()));
        Report {
            shells: self.shells,
            occupations: self
                .occupations
                .iter()
                .map(|row| row.iter().map(one).collect())
                .collect(),
            operators: self.operators.iter().map(|m| m.map(|z| one(&z))).collect(),
        }
    }
}

/// The explicit seed of a table is read in float64: the tolerance is the model's as entered.
fn validate_occupation(l: usize, spinor: bool, n: &[C64]) -> Result<()> {
    if !spinor {
        return model::validate(l, n).map(|_| ());
    }
    let layout = SpinorLayout::new(l, false)?;
    let d = layout.size();
    if n.len() != d * d {
        return Err(invalid(format!(
            "spinor occupation matrix has {} entries, a shell with l = {l} needs {}",
            n.len(),
            d * d
        )));
    }
    if n.iter().any(|x| !x.re.is_finite() || !x.im.is_finite()) {
        return Err(invalid("spinor occupation matrix has a non-finite entry"));
    }
    let scale = n.iter().fold(1f64, |m, x| m.max(x.norm()));
    for a in 0..d {
        for b in a..d {
            if (n[a * d + b] - n[b * d + a].conj()).norm() > model::HERMITIAN_TOLERANCE * scale {
                return Err(invalid(format!(
                    "spinor occupation matrix is not Hermitian at ({a}, {b})"
                )));
            }
        }
    }
    Ok(())
}

impl<R: Real> Report<R> {
    pub fn occupation(&self, spin: usize, shell: usize) -> &[Complex<R>] {
        &self.occupations[spin * self.shells + shell]
    }
    /// The trace of the occupation matrix of `shell` (`p x p`, or `2p x 2p` for a spinor,
    /// row-major) in `spin`.
    pub fn occupation_trace(&self, spin: usize, shell: usize, p: usize) -> R {
        let n = self.occupation(spin, shell);
        let d = (n.len() as f64).sqrt().round() as usize;
        debug_assert!(d == p || d == 2 * p);
        (0..d)
            .map(|a| n[a * d + a].re)
            .fold(-R::ZERO, |sum, x| sum + x)
    }
}

impl Spec {
    /// Validates the `hubbard` value of a snapshot with `projectors` projectors and `spins` spin
    /// channels; `None` when the key is absent. Combinations the engine does not implement raise.
    pub fn parse(
        value: &Value,
        projectors: usize,
        spins: usize,
        spinor: bool,
        _precision: Precision,
    ) -> Result<Option<Self>> {
        if value.is_null() {
            return Ok(None);
        }
        let form = Form::parse(
            value["form"]
                .as_str()
                .ok_or_else(|| invalid("a Hubbard object needs a form name"))?,
        )?;
        let projector = match value.get("projector") {
            None | Some(Value::Null) => Projector::Raw,
            Some(v) => Projector::parse(
                v.as_str()
                    .ok_or_else(|| invalid("a Hubbard projector must be a string"))?,
            )?,
        };
        let listed = value["shells"]
            .as_array()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("a Hubbard object needs at least one shell"))?;
        if listed.len() > MAX_SHELLS {
            return Err(invalid(format!(
                "a Hubbard object holds at most {MAX_SHELLS} shells, not {}",
                listed.len()
            )));
        }
        let shells = listed
            .iter()
            .map(|s| Shell::parse(s, form, projectors, spins, spinor))
            .collect::<Result<Vec<_>>>()?;
        let mut seen = vec![false; projectors];
        for (i, shell) in shells.iter().enumerate() {
            if shells[..i]
                .iter()
                .any(|o| o.atom == shell.atom && o.l == shell.l)
            {
                return Err(invalid("one Hubbard shell per atom and l"));
            }
            for &index in &shell.projectors {
                if std::mem::replace(&mut seen[index], true) {
                    return Err(invalid("Hubbard shells share a projector"));
                }
            }
        }
        Ok(Some(Self {
            form,
            projector,
            shells,
        }))
    }
    /// Logical heap bytes of the table: at most [`MAX_TABLE_BYTES`] for a table that parsed.
    pub fn table_bytes(&self) -> usize {
        let seed = |s: &Shell| match &s.seed {
            Seed::Moment { .. } => 0,
            Seed::Occupations(m) => m.iter().map(Vec::len).sum::<usize>() * size_of::<C64>(),
        };
        (self.shells.iter())
            .map(|s| {
                size_of::<Shell>()
                    + s.projectors.len() * size_of::<usize>()
                    + s.weights.len() * size_of::<f64>()
                    + seed(s)
            })
            .sum()
    }
    pub fn to_json(&self) -> Value {
        let mut out = json!({"form": self.form.name(), "shells": self.shells.iter().map(Shell::to_json).collect::<Vec<_>>()});
        if self.projector != Projector::Raw {
            if let Some(map) = out.as_object_mut() {
                map.insert("projector".into(), json!(self.projector.name()));
            }
        }
        out
    }
    /// Sets `U` and `J` (Hartree) on every shell.
    pub fn set_interaction(&mut self, u: f64, j: f64) -> Result<()> {
        Hubbard::with_form(u, j, self.form)?;
        for shell in &mut self.shells {
            shell.u = u;
            shell.j = j;
        }
        Ok(())
    }
    /// Sets `(U, J)` per shell (Hartree) and records a `U_source` provenance label.
    pub fn set_interactions_with_source(
        &mut self,
        updates: &[(f64, f64)],
        source: &str,
    ) -> Result<()> {
        if updates.len() != self.shells.len() {
            return Err(invalid("one (U, J) update per Hubbard shell is needed"));
        }
        for (shell, &(u, j)) in self.shells.iter_mut().zip(updates) {
            Hubbard::with_form(u, j, self.form)?;
            shell.u = u;
            shell.j = j;
            shell.source = Some(source.to_string());
        }
        Ok(())
    }
    /// False when the shell interactions are identically zero: the SCF then runs as plain DFT.
    pub fn is_active(&self) -> bool {
        match self.form {
            Form::Dudarev => self.shells.iter().any(|s| s.u_eff() != 0.),
            Form::Liechtenstein | Form::Amf => self.shells.iter().any(|s| s.u != 0. || s.j != 0.),
        }
    }
    /// Bytes of the occupations and operators held during the SCF.
    pub fn bytes<R: Real>(&self, c: &Crystal<R>) -> Result<usize> {
        let factor = if c.spinor { 4 } else { 1 };
        let complex = size_of::<Complex<R>>();
        let numbers: usize = self
            .shells
            .iter()
            .map(|s| factor * s.size() * s.size())
            .sum();
        product(&[c.spins, numbers, complex, 4])?
            .checked_add(product(&[c.spins, factor, c.p, c.p, complex, 3])?)
            .ok_or(mandacaru_math::Error::Overflow)
    }
    /// The starting occupations, `[spin * shells + shell]` (`p x p` collinear, `2p x 2p` spinor).
    pub fn seed(&self, spins: usize) -> Result<Vec<Vec<C64>>> {
        self.seed_for(spins, false)
    }
    /// [`Spec::seed`] for either collinear (`spinor = false`) or spin-major `2p x 2p` spinor shells.
    pub fn seed_for(&self, spins: usize, spinor: bool) -> Result<Vec<Vec<C64>>> {
        let k = self.shells.len();
        if spinor {
            let mut out = Vec::with_capacity(k);
            for shell in &self.shells {
                let p = shell.size();
                let d = 2 * p;
                match &shell.seed {
                    Seed::Moment {
                        n_electrons,
                        moment,
                    } => {
                        let up = ((n_electrons + moment) / d as f64).clamp(0., 1.);
                        let dn = ((n_electrons - moment) / d as f64).clamp(0., 1.);
                        let mut m = vec![C64::default(); d * d];
                        for a in 0..p {
                            m[a * d + a] = C64::new(up, 0.);
                            m[(p + a) * d + (p + a)] = C64::new(dn, 0.);
                        }
                        out.push(m);
                    }
                    Seed::Occupations(matrices) => {
                        if matrices.len() != 1 {
                            return Err(invalid("spinor Hubbard seed needs one 2p x 2p matrix"));
                        }
                        validate_occupation(shell.l, true, &matrices[0])?;
                        out.push(matrices[0].clone());
                    }
                }
            }
            return Ok(out);
        }
        let mut out = vec![vec![]; spins * k];
        for (index, shell) in self.shells.iter().enumerate() {
            let p = shell.size();
            for spin in 0..spins {
                out[spin * k + index] = match &shell.seed {
                    Seed::Moment {
                        n_electrons,
                        moment,
                    } => {
                        let sign = if spin == 0 { 1. } else { -1. };
                        let total = if spins == 1 {
                            *n_electrons
                        } else {
                            n_electrons + sign * moment
                        };
                        let value = (total / (2 * p) as f64).clamp(0., 1.);
                        (0..p * p)
                            .map(|i| C64::new(if i / p == i % p { value } else { 0. }, 0.))
                            .collect()
                    }
                    Seed::Occupations(matrices) => {
                        if matrices.len() != spins {
                            return Err(invalid("Hubbard seed needs one matrix per spin"));
                        }
                        model::validate(shell.l, &matrices[spin])?;
                        matrices[spin].clone()
                    }
                };
            }
        }
        Ok(out)
    }
    /// Integer diagonal starts for a run that the moment seed leaves unconverged, in
    /// `[spin * shells + shell]` layout like [`Spec::seed`] (`2p x 2p` spin-diagonal for spinors).
    ///
    /// The shell's count is the nearest integer to its `n_electrons`: that number is the occupation
    /// of the dataset's reference atom, which a generator may set to a fraction (3d8.375 of Ni), and
    /// a start only chooses where the SCF begins. A moment that does not split the integer count
    /// into integer spin channels has no start.
    pub fn integer_starts<R: Real>(&self, c: &Crystal<R>) -> Result<Vec<Vec<Vec<C64>>>> {
        let (effective_spins, k) = (if c.spinor { 2 } else { c.spins }, self.shells.len());
        let mut counts = vec![0usize; effective_spins * k];
        // (element, l, electrons, the orbital choices of that class)
        let mut classes: Vec<(&str, usize, usize, Vec<usize>)> = vec![];
        for (index, shell) in self.shells.iter().enumerate() {
            let Seed::Moment {
                n_electrons,
                moment,
            } = &shell.seed
            else {
                return Ok(vec![]);
            };
            let p = shell.size();
            let n_electrons = n_electrons.round();
            for spin in 0..effective_spins {
                let electrons = if (c.spinor && c.time_reversal) || effective_spins == 1 {
                    n_electrons / 2.
                } else {
                    (n_electrons + if spin == 0 { *moment } else { -moment }) / 2.
                };
                let whole = electrons.round();
                if (electrons - whole).abs() > 1e-9 || whole < 0. || whole > p as f64 {
                    return Ok(vec![]);
                }
                let whole = whole as usize;
                counts[spin * k + index] = whole;
                if 0 < whole
                    && whole < p
                    && !classes
                        .iter()
                        .any(|(s, l, e, _)| *s == shell.symbol && *l == shell.l && *e == whole)
                {
                    let choices: Vec<usize> = (0..1usize << p)
                        .filter(|mask| mask.count_ones() as usize == whole)
                        .collect();
                    classes.push((&shell.symbol, shell.l, whole, choices));
                }
            }
        }
        let mut total = 1usize;
        for (_, _, _, choices) in &classes {
            total = total.saturating_mul(choices.len());
        }
        if total > MAX_INTEGER_STARTS {
            return Ok(vec![]);
        }
        let mut starts = Vec::with_capacity(total);
        for combination in 0..total {
            let mut rest = combination;
            let mut picked = vec![0usize; classes.len()];
            for (slot, (_, _, _, choices)) in picked.iter_mut().zip(&classes).rev() {
                *slot = choices[rest % choices.len()];
                rest /= choices.len();
            }
            let start = if c.spinor {
                let mut per_shell = Vec::with_capacity(k);
                for (index, shell) in self.shells.iter().enumerate() {
                    let p = shell.size();
                    let d = 2 * p;
                    let mut m = vec![C64::default(); d * d];
                    for spin in 0..2 {
                        let whole = counts[spin * k + index];
                        let mask = match classes.iter().position(|(s, l, e, _)| {
                            *s == shell.symbol && *l == shell.l && *e == whole
                        }) {
                            Some(class) => picked[class],
                            None if whole == 0 => 0,
                            None => (1usize << p) - 1,
                        };
                        for a in 0..p {
                            if (mask >> a) & 1 == 1 {
                                let row = spin * p + a;
                                m[row * d + row] = C64::new(1., 0.);
                            }
                        }
                    }
                    per_shell.push(m);
                }
                per_shell
            } else {
                let mut per_chan = vec![vec![]; c.spins * k];
                for (index, shell) in self.shells.iter().enumerate() {
                    let p = shell.size();
                    for spin in 0..c.spins {
                        let whole = counts[spin * k + index];
                        let mask = match classes.iter().position(|(s, l, e, _)| {
                            *s == shell.symbol && *l == shell.l && *e == whole
                        }) {
                            Some(class) => picked[class],
                            None if whole == 0 => 0,
                            None => (1usize << p) - 1,
                        };
                        per_chan[spin * k + index] = (0..p * p)
                            .map(|i| {
                                let filled = i / p == i % p && mask >> (i / p) & 1 == 1;
                                C64::new(if filled { 1. } else { 0. }, 0.)
                            })
                            .collect();
                    }
                }
                per_chan
            };
            if super::hubbard_symmetry::check_seed(self, c, &start).is_ok() {
                starts.push(start);
            }
        }
        Ok(starts)
    }
    /// [`Spec::seed`] of the crystal's spin channels, refused when it breaks the symmetry the
    /// crystal's mesh was reduced with ([`super::hubbard_symmetry::check_seed`]).
    /// The seed is a float64 table of the run, rounded once to the scalar of the crystal.
    pub fn start<R: Real>(&self, c: &Crystal<R>) -> Result<Vec<Vec<Complex<R>>>> {
        let seed = self.seed_for(c.spins, c.spinor)?;
        super::hubbard_symmetry::check_seed(self, c, &seed)?;
        Ok(round(&seed))
    }
    /// `n^sigma = W^T R^sigma W` of every shell from the band density matrices (`[spin * shells + shell]`
    /// for collinear, or `[shell]` with `2p x 2p` spin-major matrices for spinor).
    /// On a mesh reduced by symmetry or time reversal the sum over the wedge is completed first
    /// ([`super::hubbard_symmetry`]).
    pub fn occupations<R: PeriodicReal, M: MatrixSource<R>>(
        &self,
        c: &Crystal<R>,
        matrices: &[M],
    ) -> Result<Vec<Vec<Complex<R>>>> {
        let mut out = self.raw_occupations(c, matrices)?;
        // The wedge sum visits one point of every star: complete it over the kept operations and
        // time reversal, so `n` is symmetric exactly when the density is.
        if let Some(averager) = super::hubbard_symmetry::Averager::for_crystal(self, c)? {
            averager.apply(self, &mut out);
        }
        Ok(out)
    }
    /// Raw shell projector `q_raw(k) = C_shell(k) W` (`m x (2l+1)`) from the k-point's projections.
    pub fn shell_q_raw<R: Real>(
        shell: &Shell,
        projections: &DMatrix<Complex<R>>,
    ) -> DMatrix<Complex<R>> {
        let m = projections.nrows();
        let p = shell.size();
        let w = shell.weights.len();
        DMatrix::from_fn(m, p, |mu, a| {
            let mut sum = Complex::new(R::ZERO, R::ZERO);
            for i in 0..w {
                sum +=
                    projections[(mu, shell.projectors[a * w + i])] * R::constant(shell.weights[i]);
            }
            sum
        })
    }

    /// Löwdin orthonormalization metric `M(k) = q_raw(k)^dagger S(k)^{-1} q_raw(k)` (`(2l+1) x (2l+1)`)
    /// from the k-point's projections `C(k)` and Löwdin matrix `X(k) = S(k)^{-1/2}`.
    pub fn shell_metric_from_matrices<R: Real>(
        shell: &Shell,
        projections: &DMatrix<Complex<R>>,
        lowdin: &DMatrix<Complex<R>>,
    ) -> Result<OrthonormalMetric<R>> {
        let q_raw = Self::shell_q_raw(shell, projections);
        let q_ortho_basis = lowdin.adjoint() * &q_raw;
        let gram = q_ortho_basis.adjoint() * &q_ortho_basis;
        OrthonormalMetric::from_gram(&gram)
    }

    /// Löwdin orthonormalization metric `M(k)` of `shell` at k-point `point`.
    pub fn shell_metric<R: Real>(
        shell: &Shell,
        point: &super::input::KPoint<R>,
    ) -> Result<OrthonormalMetric<R>> {
        Self::shell_metric_from_matrices(shell, &point.projections, &point.lowdin)
    }

    /// Unsymmetrized shell occupations `n^sigma` summed directly over `c.points`
    /// with no point-group or time-reversal averaging; for full-BZ propagations where an external
    /// field breaks time reversal (such as the moved-basis `k + A` mesh).
    pub fn raw_occupations<R: PeriodicReal, M: MatrixSource<R>>(
        &self,
        c: &Crystal<R>,
        matrices: &[M],
    ) -> Result<Vec<Vec<Complex<R>>>> {
        type Mat<R> = DMatrix<Complex<R>>;
        let (ctx, nk, k) = (&c.context, c.points.len(), self.shells.len());
        let czero = Complex::new(R::ZERO, R::ZERO);
        let widest = self
            .shells
            .iter()
            .map(|s| s.projectors.len())
            .max()
            .unwrap_or(0);
        let _work = ctx.reserve(product(&[
            c.bands(),
            widest,
            size_of::<Complex<R>>(),
            if c.spinor { 12 } else { 6 },
        ])?)?;
        let mut out = if self.projector == Projector::Orthonormal {
            self.raw_occupations_orthonormal(c, matrices)?
        } else if c.spinor {
            let mut projected: Vec<[Mat<R>; 4]> = self
                .shells
                .iter()
                .map(|s| {
                    std::array::from_fn(|_| Mat::<R>::zeros(s.projectors.len(), s.projectors.len()))
                })
                .collect();
            for (index, data) in c.points.iter().enumerate() {
                let d = matrices[index].matrix(ctx)?;
                for (shell, blocks) in self.shells.iter().zip(&mut projected) {
                    let columns = Mat::<R>::from_fn(c.m, shell.projectors.len(), |a, b| {
                        data.projections[(a, shell.projectors[b])]
                    });
                    let weight = Complex::new(data.weight, R::ZERO);
                    for st in 0..4 {
                        let (s, t) = (st / 2, st % 2);
                        let sub = d.view((s * c.m, t * c.m), (c.m, c.m));
                        blocks[st] += columns.adjoint() * (sub * &columns) * weight;
                    }
                }
            }
            let mut spinor_out = Vec::with_capacity(k);
            for (shell, blocks) in self.shells.iter().zip(&projected) {
                let p = shell.size();
                let dim = 2 * p;
                let mut flat = vec![czero; dim * dim];
                for st in 0..4 {
                    let (s, t) = (st / 2, st % 2);
                    let n_st = shell::occupation(shell.l, &shell.weights, &blocks[st])?;
                    for a in 0..p {
                        for b in 0..p {
                            flat[(s * p + a) * dim + (t * p + b)] = n_st[(a, b)];
                        }
                    }
                }
                spinor_out.push(flat);
            }
            spinor_out
        } else {
            let mut col_out = Vec::with_capacity(c.spins * k);
            for spin in 0..c.spins {
                let mut projected: Vec<Mat<R>> = self
                    .shells
                    .iter()
                    .map(|s| Mat::<R>::zeros(s.projectors.len(), s.projectors.len()))
                    .collect();
                for (index, data) in c.points.iter().enumerate() {
                    let d = matrices[spin * nk + index].matrix(ctx)?;
                    for (shell, sum) in self.shells.iter().zip(&mut projected) {
                        let columns = Mat::<R>::from_fn(c.m, shell.projectors.len(), |a, b| {
                            data.projections[(a, shell.projectors[b])]
                        });
                        // The restricted density holds both spins: each channel gets half.
                        let weight =
                            Complex::new(data.weight / R::constant(c.degeneracy()), R::ZERO);
                        *sum += columns.adjoint() * (&*d * &columns) * weight;
                    }
                }
                for (shell, sum) in self.shells.iter().zip(&projected) {
                    let n = shell::occupation(shell.l, &shell.weights, sum)?;
                    let p = shell.size();
                    col_out.push((0..p * p).map(|i| n[(i / p, i % p)]).collect());
                }
            }
            col_out
        };
        hermitian_part(&mut out);
        Ok(out)
    }
    /// `n^sigma = W^T R^sigma W` of every shell from the occupation matrices of the projector
    /// space, `R^sigma[i, j] = sum_k w_k sum_b f_b <p_i|psi_b><psi_b|p_j>` summed over the whole
    /// mesh (a plane-wave run holds the projections, with no orbital basis to project on): one
    /// `p x p` matrix per spin channel (the spin sum of a restricted run, halved here), or one
    /// `2p x 2p` spin-major matrix of a spinor run. Layout as [`Spec::occupations`]; completed
    /// over the star of the crystal's operations the same way. The raw projector only: the
    /// orthonormalized one needs the overlap of an orbital basis.
    pub fn occupations_of_projected<R: PeriodicReal>(
        &self,
        c: &Crystal<R>,
        projected: &[DMatrix<Complex<R>>],
    ) -> Result<Vec<Vec<Complex<R>>>> {
        if self.projector != Projector::Raw {
            return Err(mandacaru_math::Error::Unsupported(
                "DFT+U on the projector space of plane waves is built for the raw projector, \
                 not the orthonormalized one (it needs the overlap of an orbital basis)"
                    .into(),
            ));
        }
        let mut out = Vec::new();
        if c.spinor {
            let full = c.p;
            let [matrix] = projected else {
                return Err(invalid(
                    "a spinor run holds one projector-space occupation matrix",
                ));
            };
            for shell in &self.shells {
                let p = shell.size();
                let dim = 2 * p;
                let mut flat = vec![Complex::new(R::ZERO, R::ZERO); dim * dim];
                for (s, t) in (0..2).flat_map(|s| (0..2).map(move |t| (s, t))) {
                    let block =
                        DMatrix::from_fn(shell.projectors.len(), shell.projectors.len(), |a, b| {
                            matrix[(
                                s * full + shell.projectors[a],
                                t * full + shell.projectors[b],
                            )]
                        });
                    let n = shell::occupation(shell.l, &shell.weights, &block)?;
                    for a in 0..p {
                        for b in 0..p {
                            flat[(s * p + a) * dim + (t * p + b)] = n[(a, b)];
                        }
                    }
                }
                out.push(flat);
            }
        } else {
            let share = R::constant(c.degeneracy());
            for matrix in projected {
                for shell in &self.shells {
                    let block =
                        DMatrix::from_fn(shell.projectors.len(), shell.projectors.len(), |a, b| {
                            let value = matrix[(shell.projectors[a], shell.projectors[b])];
                            Complex::new(value.re / share, value.im / share)
                        });
                    let n = shell::occupation(shell.l, &shell.weights, &block)?;
                    let p = shell.size();
                    out.push((0..p * p).map(|i| n[(i / p, i % p)]).collect());
                }
            }
        }
        hermitian_part(&mut out);
        if let Some(averager) = super::hubbard_symmetry::Averager::for_crystal(self, c)? {
            averager.apply(self, &mut out);
        }
        Ok(out)
    }
    fn evaluate<R: Real>(
        &self,
        c: &Crystal<R>,
        n: &[Vec<Complex<R>>],
        shell: usize,
    ) -> Result<model::Evaluation<R>> {
        let k = self.shells.len();
        let s = &self.shells[shell];
        let (spin, channels): (_, Vec<&[Complex<R>]>) = if c.spins == 1 {
            (Spin::Restricted, vec![&n[shell]])
        } else {
            (Spin::Unrestricted, vec![&n[shell], &n[k + shell]])
        };
        let hubbard = Hubbard::with_form(s.u, s.j, self.form)?;
        match self.form {
            Form::Dudarev => model::evaluate(&c.context, &hubbard, s.l, spin, &channels),
            Form::Liechtenstein | Form::Amf => liechtenstein_model::evaluate_with_form_and_ratios(
                &c.context,
                &hubbard,
                s.l,
                &s.ratios,
                Basis::Complex,
                spin,
                &channels,
            ),
        }
    }
    fn evaluate_spinor<R: Real>(
        &self,
        c: &Crystal<R>,
        n: &[Vec<Complex<R>>],
        shell: usize,
    ) -> Result<spinor_model::Evaluation<R>> {
        let s = &self.shells[shell];
        let layout = SpinorLayout::new(s.l, false)?;
        let occ = SpinorOcc::new(&c.context, layout, &n[shell])?;
        let hubbard = Hubbard::with_form(s.u, s.j, self.form)?;
        match self.form {
            Form::Dudarev => spinor_model::evaluate(&c.context, &hubbard, &occ),
            Form::Liechtenstein | Form::Amf => {
                spinor_model::evaluate_with_ratios(&c.context, &hubbard, &s.ratios, &occ)
            }
        }
    }
    /// `E_U` (Hartree) of the occupations `n`.
    pub fn energy<R: Real>(&self, c: &Crystal<R>, n: &[Vec<Complex<R>>]) -> Result<R> {
        Ok(self
            .shell_energies(c, n)?
            .iter()
            .fold(-R::ZERO, |sum, x| sum + *x))
    }
    /// `E_U` (Hartree) of each shell, in table order; their sum is [`Spec::energy`].
    pub fn shell_energies<R: Real>(&self, c: &Crystal<R>, n: &[Vec<Complex<R>>]) -> Result<Vec<R>> {
        if c.spinor {
            return (0..self.shells.len())
                .map(|shell| Ok(self.evaluate_spinor(c, n, shell)?.energy))
                .collect();
        }
        (0..self.shells.len())
            .map(|shell| Ok(self.evaluate(c, n, shell)?.energy))
            .collect()
    }
    /// The `p x p` operator `O^sigma = sum_shells W V^sigma W^T` per spin channel, or a single
    /// spin-major `2p x 2p` operator for a spinor crystal.
    pub fn operators<R: Real>(
        &self,
        c: &Crystal<R>,
        n: &[Vec<Complex<R>>],
    ) -> Result<Vec<DMatrix<Complex<R>>>> {
        type Mat<R> = DMatrix<Complex<R>>;
        if c.spinor {
            let mut op = Mat::<R>::zeros(2 * c.p, 2 * c.p);
            for (index, shell) in self.shells.iter().enumerate() {
                let evaluation = self.evaluate_spinor(c, n, index)?;
                let (p, w) = (shell.size(), shell.weights.len());
                let d = 2 * p;
                let v = evaluation.potential.as_slice();
                for s in 0..2 {
                    for t in 0..2 {
                        for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                            let val = v[(s * p + a) * d + (t * p + b)];
                            for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                                op[(
                                    s * c.p + shell.projectors[a * w + i],
                                    t * c.p + shell.projectors[b * w + j],
                                )] += val * R::constant(shell.weights[i] * shell.weights[j]);
                            }
                        }
                    }
                }
            }
            return Ok(vec![op]);
        }
        let mut out: Vec<Mat<R>> = (0..c.spins).map(|_| Mat::<R>::zeros(c.p, c.p)).collect();
        for (index, shell) in self.shells.iter().enumerate() {
            let evaluation = self.evaluate(c, n, index)?;
            let (p, w) = (shell.size(), shell.weights.len());
            for (spin, operator) in out.iter_mut().enumerate() {
                let v = evaluation.potentials[spin].as_slice();
                for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                    for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                        operator[(shell.projectors[a * w + i], shell.projectors[b * w + j])] +=
                            v[a * p + b] * R::constant(shell.weights[i] * shell.weights[j]);
                    }
                }
            }
        }
        Ok(out)
    }

    fn raw_occupations_orthonormal<R: PeriodicReal, M: MatrixSource<R>>(
        &self,
        c: &Crystal<R>,
        matrices: &[M],
    ) -> Result<Vec<Vec<Complex<R>>>> {
        type Mat<R> = DMatrix<Complex<R>>;
        let (ctx, nk, k) = (&c.context, c.points.len(), self.shells.len());
        let czero = Complex::new(R::ZERO, R::ZERO);
        if c.spinor {
            let mut accum: Vec<[Mat<R>; 4]> = self
                .shells
                .iter()
                .map(|s| std::array::from_fn(|_| Mat::<R>::zeros(s.size(), s.size())))
                .collect();
            for (index, data) in c.points.iter().enumerate() {
                let d = matrices[index].matrix(ctx)?;
                let weight = Complex::new(data.weight, R::ZERO);
                for (shell, blocks) in self.shells.iter().zip(&mut accum) {
                    let q_raw = Self::shell_q_raw(shell, &data.projections);
                    let metric = Self::shell_metric(shell, data)?;
                    let q_eff = &q_raw * &metric.inv_sqrt;
                    for st in 0..4 {
                        let (s, t) = (st / 2, st % 2);
                        let sub = d.view((s * c.m, t * c.m), (c.m, c.m));
                        blocks[st] += q_eff.adjoint() * (sub * &q_eff) * weight;
                    }
                }
            }
            let mut spinor_out = Vec::with_capacity(k);
            for (shell, blocks) in self.shells.iter().zip(&accum) {
                let p = shell.size();
                let dim = 2 * p;
                let mut flat = vec![czero; dim * dim];
                for st in 0..4 {
                    let (s, t) = (st / 2, st % 2);
                    for a in 0..p {
                        for b in 0..p {
                            flat[(s * p + a) * dim + (t * p + b)] = blocks[st][(a, b)];
                        }
                    }
                }
                spinor_out.push(flat);
            }
            return Ok(spinor_out);
        }
        let mut col_out = Vec::with_capacity(c.spins * k);
        for spin in 0..c.spins {
            let mut accum: Vec<Mat<R>> = self
                .shells
                .iter()
                .map(|s| Mat::<R>::zeros(s.size(), s.size()))
                .collect();
            for (index, data) in c.points.iter().enumerate() {
                let d = matrices[spin * nk + index].matrix(ctx)?;
                let weight = Complex::new(data.weight / R::constant(c.degeneracy()), R::ZERO);
                for (shell, sum) in self.shells.iter().zip(&mut accum) {
                    let q_raw = Self::shell_q_raw(shell, &data.projections);
                    let metric = Self::shell_metric(shell, data)?;
                    let q_eff = &q_raw * &metric.inv_sqrt;
                    *sum += q_eff.adjoint() * (&*d * &q_eff) * weight;
                }
            }
            for (shell, sum) in self.shells.iter().zip(&accum) {
                let p = shell.size();
                col_out.push((0..p * p).map(|i| sum[(i / p, i % p)]).collect());
            }
        }
        Ok(col_out)
    }

    /// Per-k-point `+U` projector operators `O^sigma(k)` (`[spin][k]`) for
    /// `Projector::Orthonormal`: `W (M(k)^{-1/2} V^sigma M(k)^{-1/2}) W^T`. For `Projector::Raw`,
    /// every k-point shares the k-independent `self.operators(c, n)`.
    pub fn operators_per_k<R: Real>(
        &self,
        c: &Crystal<R>,
        n: &[Vec<Complex<R>>],
    ) -> Result<Vec<Vec<DMatrix<Complex<R>>>>> {
        type Mat<R> = DMatrix<Complex<R>>;
        let nk = c.points.len();
        if self.projector == Projector::Raw {
            let base = self.operators(c, n)?;
            return Ok(base.into_iter().map(|o| vec![o; nk]).collect());
        }
        if c.spinor {
            let evals: Vec<spinor_model::Evaluation<R>> = (0..self.shells.len())
                .map(|i| self.evaluate_spinor(c, n, i))
                .collect::<Result<Vec<_>>>()?;
            let mut per_k = Vec::with_capacity(nk);
            for point in &c.points {
                let mut op = Mat::<R>::zeros(2 * c.p, 2 * c.p);
                for (index, shell) in self.shells.iter().enumerate() {
                    let metric = Self::shell_metric(shell, point)?;
                    let (p, w) = (shell.size(), shell.weights.len());
                    let d = 2 * p;
                    let v_slice = evals[index].potential.as_slice();
                    for s in 0..2 {
                        for t in 0..2 {
                            let v_st = Mat::<R>::from_fn(p, p, |a, b| {
                                v_slice[(s * p + a) * d + (t * p + b)]
                            });
                            let v_eff = &metric.inv_sqrt * &v_st * &metric.inv_sqrt;
                            for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                                let val = v_eff[(a, b)];
                                for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                                    op[(
                                        s * c.p + shell.projectors[a * w + i],
                                        t * c.p + shell.projectors[b * w + j],
                                    )] += val * R::constant(shell.weights[i] * shell.weights[j]);
                                }
                            }
                        }
                    }
                }
                per_k.push(op);
            }
            return Ok(vec![per_k]);
        }
        let evals: Vec<model::Evaluation<R>> = (0..self.shells.len())
            .map(|i| self.evaluate(c, n, i))
            .collect::<Result<Vec<_>>>()?;
        let mut out: Vec<Vec<Mat<R>>> = (0..c.spins)
            .map(|_| (0..nk).map(|_| Mat::<R>::zeros(c.p, c.p)).collect())
            .collect();
        for (k_idx, point) in c.points.iter().enumerate() {
            for (index, shell) in self.shells.iter().enumerate() {
                let metric = Self::shell_metric(shell, point)?;
                let (p, w) = (shell.size(), shell.weights.len());
                for (spin, spin_ops) in out.iter_mut().enumerate() {
                    let v_slice = evals[index].potentials[spin].as_slice();
                    let v_mat = Mat::<R>::from_fn(p, p, |a, b| v_slice[a * p + b]);
                    let v_eff = &metric.inv_sqrt * &v_mat * &metric.inv_sqrt;
                    let operator = &mut spin_ops[k_idx];
                    for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                        let val = v_eff[(a, b)];
                        for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                            operator[(shell.projectors[a * w + i], shell.projectors[b * w + j])] +=
                                val * R::constant(shell.weights[i] * shell.weights[j]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Operator `O_eff(k)` at an arbitrary k-point given its projections `C(k)` and Löwdin matrix
    /// `X(k)` (for `optics/momentum.rs` and band/frame postprocessing).
    pub fn operator_at_matrices<R: Real>(
        &self,
        c: &Crystal<R>,
        n: &[Vec<Complex<R>>],
        spin: usize,
        projections: &DMatrix<Complex<R>>,
        lowdin: &DMatrix<Complex<R>>,
    ) -> Result<DMatrix<Complex<R>>> {
        type Matrix<R> = DMatrix<Complex<R>>;
        if self.projector == Projector::Raw {
            let ops = self.operators(c, n)?;
            let idx = if c.spinor { 0 } else { spin };
            return Ok(ops[idx].clone());
        }
        if c.spinor {
            let mut op = Matrix::<R>::zeros(2 * c.p, 2 * c.p);
            for (index, shell) in self.shells.iter().enumerate() {
                let metric = Self::shell_metric_from_matrices(shell, projections, lowdin)?;
                let eval = self.evaluate_spinor(c, n, index)?;
                let (p, w) = (shell.size(), shell.weights.len());
                let d = 2 * p;
                let v_slice = eval.potential.as_slice();
                for s in 0..2 {
                    for t in 0..2 {
                        let v_st = Matrix::<R>::from_fn(p, p, |a, b| {
                            v_slice[(s * p + a) * d + (t * p + b)]
                        });
                        let v_eff = &metric.inv_sqrt * &v_st * &metric.inv_sqrt;
                        for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                            let val = v_eff[(a, b)];
                            for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                                op[(
                                    s * c.p + shell.projectors[a * w + i],
                                    t * c.p + shell.projectors[b * w + j],
                                )] += val * R::constant(shell.weights[i] * shell.weights[j]);
                            }
                        }
                    }
                }
            }
            return Ok(op);
        }
        let mut operator = Matrix::<R>::zeros(c.p, c.p);
        for (index, shell) in self.shells.iter().enumerate() {
            let metric = Self::shell_metric_from_matrices(shell, projections, lowdin)?;
            let eval = self.evaluate(c, n, index)?;
            let (p, w) = (shell.size(), shell.weights.len());
            let v_slice = eval.potentials[spin].as_slice();
            let v_mat = Matrix::<R>::from_fn(p, p, |a, b| v_slice[a * p + b]);
            let v_eff = &metric.inv_sqrt * &v_mat * &metric.inv_sqrt;
            for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                let val = v_eff[(a, b)];
                for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                    operator[(shell.projectors[a * w + i], shell.projectors[b * w + j])] +=
                        val * R::constant(shell.weights[i] * shell.weights[j]);
                }
            }
        }
        Ok(operator)
    }

    /// Exact per-(spin, k) derivative data (`o_eff`, `z_metric`, `dw_metric`) for crystal forces
    /// and crystal stress when `self.projector == Projector::Orthonormal`.
    pub fn orthonormal_gradient_terms<R: Real>(
        &self,
        c: &Crystal<R>,
        n: &[Vec<Complex<R>>],
        state: &crate::gradient::State<R>,
    ) -> Result<crate::gradient::OrthonormalHubbard<R>> {
        let nk = c.points.len();
        let operators = self.operators_per_k(c, n)?;
        if c.spinor {
            let evals: Vec<spinor_model::Evaluation<R>> = (0..self.shells.len())
                .map(|i| self.evaluate_spinor(c, n, i))
                .collect::<Result<Vec<_>>>()?;
            let mut z_k = Vec::with_capacity(nk);
            let mut dw_k = Vec::with_capacity(nk);
            for (k_idx, point) in c.points.iter().enumerate() {
                let d_full = state.bands[0][k_idx].density();
                let s_inv = &point.lowdin * point.lowdin.adjoint();
                let mut o_k_scalar = DMatrix::<Complex<R>>::zeros(c.p, c.p);
                let mut dw_scalar = DMatrix::<Complex<R>>::zeros(c.m, c.m);
                for (index, shell) in self.shells.iter().enumerate() {
                    let metric = Self::shell_metric(shell, point)?;
                    let q_raw = Self::shell_q_raw(shell, &point.projections);
                    let q_eff = &q_raw * &metric.inv_sqrt;
                    let (p, w) = (shell.size(), shell.weights.len());
                    let d = 2 * p;
                    let v_slice = evals[index].potential.as_slice();
                    let mut a_mat = DMatrix::<Complex<R>>::zeros(p, p);
                    for s in 0..2 {
                        for t in 0..2 {
                            let v_st = DMatrix::<Complex<R>>::from_fn(p, p, |a, b| {
                                v_slice[(s * p + a) * d + (t * p + b)]
                            });
                            let d_ts = d_full.view((t * c.m, s * c.m), (c.m, c.m));
                            let n_ts = q_eff.adjoint() * (d_ts * &q_eff);
                            a_mat += &v_st * &n_ts * &metric.sqrt;
                        }
                    }
                    let b_mat = &a_mat + a_mat.adjoint();
                    let k_mat = metric.frechet_inv_sqrt(&b_mat);
                    for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                        let val = k_mat[(a, b)];
                        for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                            o_k_scalar
                                [(shell.projectors[a * w + i], shell.projectors[b * w + j])] +=
                                val * R::constant(shell.weights[i] * shell.weights[j]);
                        }
                    }
                    let y = &s_inv * &q_raw;
                    dw_scalar += &y * &k_mat * y.adjoint();
                }
                let z_scalar = -(&o_k_scalar * point.projections.adjoint() * &s_inv);
                let mut z_2 = DMatrix::<Complex<R>>::zeros(2 * c.p, 2 * c.m);
                let mut dw_2 = DMatrix::<Complex<R>>::zeros(2 * c.m, 2 * c.m);
                let half = Complex::new(R::constant(0.5), R::ZERO);
                for s in 0..2 {
                    z_2.view_mut((s * c.p, s * c.m), (c.p, c.m))
                        .copy_from(&(&z_scalar * half));
                    dw_2.view_mut((s * c.m, s * c.m), (c.m, c.m))
                        .copy_from(&(&dw_scalar * half));
                }
                z_k.push(z_2);
                dw_k.push(dw_2);
            }
            return Ok(crate::gradient::OrthonormalHubbard {
                operators,
                z_metric: vec![z_k],
                dw_metric: vec![dw_k],
            });
        }
        let evals: Vec<model::Evaluation<R>> = (0..self.shells.len())
            .map(|i| self.evaluate(c, n, i))
            .collect::<Result<Vec<_>>>()?;
        let mut z_all = Vec::with_capacity(c.spins);
        let mut dw_all = Vec::with_capacity(c.spins);
        for spin in 0..c.spins {
            let mut z_k = Vec::with_capacity(nk);
            let mut dw_k = Vec::with_capacity(nk);
            for (k_idx, point) in c.points.iter().enumerate() {
                let d_mat = state.bands[spin][k_idx].density();
                let s_inv = &point.lowdin * point.lowdin.adjoint();
                let mut o_k = DMatrix::<Complex<R>>::zeros(c.p, c.p);
                let mut dw = DMatrix::<Complex<R>>::zeros(c.m, c.m);
                for (index, shell) in self.shells.iter().enumerate() {
                    let metric = Self::shell_metric(shell, point)?;
                    let q_raw = Self::shell_q_raw(shell, &point.projections);
                    let q_eff = &q_raw * &metric.inv_sqrt;
                    let (p, w) = (shell.size(), shell.weights.len());
                    let v_slice = evals[index].potentials[spin].as_slice();
                    let v_mat = DMatrix::<Complex<R>>::from_fn(p, p, |a, b| v_slice[a * p + b]);
                    let n_k = q_eff.adjoint() * (&d_mat * &q_eff);
                    let a_mat = &v_mat * &n_k * &metric.sqrt;
                    let b_mat = &a_mat + a_mat.adjoint();
                    let k_mat = metric.frechet_inv_sqrt(&b_mat);
                    for (a, b) in (0..p).flat_map(|a| (0..p).map(move |b| (a, b))) {
                        let val = k_mat[(a, b)];
                        for (i, j) in (0..w).flat_map(|i| (0..w).map(move |j| (i, j))) {
                            o_k[(shell.projectors[a * w + i], shell.projectors[b * w + j])] +=
                                val * R::constant(shell.weights[i] * shell.weights[j]);
                        }
                    }
                    let y = &s_inv * &q_raw;
                    dw += &y * &k_mat * y.adjoint();
                }
                let z = -(&o_k * point.projections.adjoint() * &s_inv);
                z_k.push(z);
                dw_k.push(dw);
            }
            z_all.push(z_k);
            dw_all.push(dw_k);
        }
        Ok(crate::gradient::OrthonormalHubbard {
            operators,
            z_metric: z_all,
            dw_metric: dw_all,
        })
    }
    pub fn report<R: Real>(
        &self,
        occupations: Vec<Vec<Complex<R>>>,
        operators: Vec<DMatrix<Complex<R>>>,
    ) -> Report<R> {
        Report {
            shells: self.shells.len(),
            occupations,
            operators,
        }
    }

    /// Quadratic response kernel `dV_dc / dn_ba` for periodic optics (`dielectric` and `bse`):
    /// builds the shell projector contraction metadata and the `size x size` Hermitian response
    /// matrix in Hartree (singlet/unrestricted/spinor, plus restricted triplet), in the scalar of
    /// the crystal.
    ///
    /// The Hubbard energy of every form (Dudarev, Liechtenstein, AMF; collinear and spinor) is
    /// quadratic in the occupations, so its potential `V(n)` is affine and a central quotient of
    /// it is the exact response for any step. A float64 crystal keeps the step `1e-3` it has
    /// always had (its kernel is bit for bit what it was); a float32 crystal takes the half step
    /// `1/2` over a width of one, which keeps every perturbed occupation a valid one and has no
    /// quotient of two nearly equal potentials to round (a step of `1e-3` would leave float32
    /// with the rounding of the potentials, divided by `2e-3`).
    pub fn optical_kernel<R: PeriodicReal>(&self, c: &Crystal<R>) -> Result<OpticalKernel> {
        type Mat<R> = DMatrix<Complex<R>>;
        let mut shells_meta = Vec::with_capacity(self.shells.len());
        let mut offset = 0usize;
        let spin_channels = if c.spinor { 1 } else { c.spins };
        let mut diag_offsets = Vec::with_capacity(self.shells.len());
        for s in &self.shells {
            let p = s.size();
            let width = if c.spinor { 2 * p } else { p };
            let block = width * width;
            shells_meta.push(OpticalShell {
                offset,
                p,
                width,
                projectors: s.projectors.clone(),
                weights: s.weights.clone(),
                traced: false,
            });
            diag_offsets.push((offset, block, width, p));
            offset += spin_channels * block;
        }
        let size = offset;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut singlet = Mat::<R>::zeros(size, size);
        let mut triplet = (!c.spinor && c.spins == 1).then(|| Mat::<R>::zeros(size, size));
        // The step of the central difference, and its width.
        let (step, span) = if R::PRECISION == Precision::Float64 {
            (R::constant(1e-3), R::constant(2. * 1e-3))
        } else {
            (R::constant(0.5), R::ONE)
        };
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let imaginary = Complex::new(R::ZERO, R::ONE);
        let hermitian_pair =
            |dim: usize, row: usize, col: usize| -> (Vec<Complex<R>>, Vec<Complex<R>>) {
                let mut h = vec![zero; dim * dim];
                let mut a = vec![zero; dim * dim];
                h[row * dim + col] += Complex::new(R::constant(0.5), R::ZERO);
                h[col * dim + row] += Complex::new(R::constant(0.5), R::ZERO);
                a[row * dim + col] += Complex::new(R::ZERO, R::constant(0.5));
                a[col * dim + row] += Complex::new(R::ZERO, R::constant(-0.5));
                (h, a)
            };
        let add_scaled =
            |base: &[Complex<R>], delta: &[Complex<R>], factor: R| -> Vec<Complex<R>> {
                base.iter()
                    .zip(delta)
                    .map(|(&b, &d)| b + d * factor)
                    .collect()
            };
        for (shell_idx, &(base_off, block, width, p)) in diag_offsets.iter().enumerate() {
            let s = &self.shells[shell_idx];
            let mut n_ref = vec![zero; width * width];
            for i in 0..width {
                n_ref[i * width + i] = half;
            }
            if c.spinor {
                let eval_v = |occ_slice: &[Complex<R>]| -> Result<Vec<Complex<R>>> {
                    let layout = SpinorLayout::new(s.l, false)?;
                    let occ = SpinorOcc::new(&c.context, layout, occ_slice)?;
                    let hubbard = Hubbard::with_form(s.u, s.j, self.form)?;
                    let eval = match self.form {
                        Form::Dudarev => spinor_model::evaluate(&c.context, &hubbard, &occ)?,
                        Form::Liechtenstein | Form::Amf => spinor_model::evaluate_with_ratios(
                            &c.context, &hubbard, &s.ratios, &occ,
                        )?,
                    };
                    Ok(eval.potential.as_slice().to_vec())
                };
                for a in 0..width {
                    for b in 0..width {
                        let col_idx = base_off + a * width + b;
                        // Perturbation delta n_{ba} = 1 corresponds to E_{ba} = H_{ba} - i A_{ba}.
                        let (h_mat, a_mat) = hermitian_pair(width, b, a);
                        let response = |mat: &[Complex<R>]| -> Result<Vec<Complex<R>>> {
                            let vp = eval_v(&add_scaled(&n_ref, mat, step))?;
                            let vm = eval_v(&add_scaled(&n_ref, mat, -step))?;
                            Ok(vp
                                .into_iter()
                                .zip(vm)
                                .map(|(p, m)| (p - m) / span)
                                .collect())
                        };
                        let (vh, va) = (response(&h_mat)?, response(&a_mat)?);
                        for c_idx in 0..width {
                            for d_idx in 0..width {
                                let row_idx = base_off + c_idx * width + d_idx;
                                singlet[(row_idx, col_idx)] = vh[d_idx * width + c_idx]
                                    - imaginary * va[d_idx * width + c_idx];
                            }
                        }
                    }
                }
            } else {
                let eval_v_unres = |up: &[Complex<R>],
                                    dn: &[Complex<R>]|
                 -> Result<[Vec<Complex<R>>; 2]> {
                    let chans = [up, dn];
                    let hubbard = Hubbard::with_form(s.u, s.j, self.form)?;
                    let eval = match self.form {
                        Form::Dudarev => {
                            model::evaluate(&c.context, &hubbard, s.l, Spin::Unrestricted, &chans)?
                        }
                        Form::Liechtenstein | Form::Amf => {
                            liechtenstein_model::evaluate_with_form_and_ratios(
                                &c.context,
                                &hubbard,
                                s.l,
                                &s.ratios,
                                Basis::Complex,
                                Spin::Unrestricted,
                                &chans,
                            )?
                        }
                    };
                    Ok([
                        eval.potentials[0].as_slice().to_vec(),
                        eval.potentials[1].as_slice().to_vec(),
                    ])
                };
                for s_in in 0..c.spins {
                    for a in 0..p {
                        for b in 0..p {
                            let col_idx = base_off + s_in * block + a * p + b;
                            let (h_mat, a_mat) = hermitian_pair(p, b, a);
                            let pert =
                                |sign_dn: R,
                                 mat: &[Complex<R>],
                                 step: R|
                                 -> Result<[Vec<Complex<R>>; 2]> {
                                    let p_in = add_scaled(&n_ref, mat, step);
                                    if c.spins == 1 {
                                        let p_dn = add_scaled(&n_ref, mat, sign_dn * step);
                                        eval_v_unres(&p_in, &p_dn)
                                    } else if s_in == 0 {
                                        eval_v_unres(&p_in, &n_ref)
                                    } else {
                                        eval_v_unres(&n_ref, &p_in)
                                    }
                                };
                            let fill_mode = |sign_dn: R, target: &mut Mat<R>| -> Result<()> {
                                let vp_h = pert(sign_dn, &h_mat, step)?;
                                let vm_h = pert(sign_dn, &h_mat, -step)?;
                                let vp_a = pert(sign_dn, &a_mat, step)?;
                                let vm_a = pert(sign_dn, &a_mat, -step)?;
                                for s_out in 0..c.spins {
                                    for c_idx in 0..p {
                                        for d_idx in 0..p {
                                            let row_idx =
                                                base_off + s_out * block + c_idx * p + d_idx;
                                            let dv_h = (vp_h[s_out][d_idx * p + c_idx]
                                                - vm_h[s_out][d_idx * p + c_idx])
                                                / span;
                                            let dv_a = (vp_a[s_out][d_idx * p + c_idx]
                                                - vm_a[s_out][d_idx * p + c_idx])
                                                / span;
                                            target[(row_idx, col_idx)] = dv_h - imaginary * dv_a;
                                        }
                                    }
                                }
                                Ok(())
                            };
                            fill_mode(R::ONE, &mut singlet)?;
                            if let Some(tri) = triplet.as_mut() {
                                fill_mode(-R::ONE, tri)?;
                            }
                        }
                    }
                }
            }
        }
        // The kernel is Hermitian: the part of the columns that is not is rounding. It leaves the
        // scalar here, the one place it is carried to `Complex64` (the pair space rounds it back).
        let hermitian = |m: Mat<R>| -> Matrix {
            ((&m + m.adjoint()) * half).map(|z| C64::new(z.re.report(), z.im.report()))
        };
        Ok(OpticalKernel {
            spinor: c.spinor,
            spins: c.spins,
            size,
            singlet: hermitian(singlet),
            triplet: triplet.map(hermitian),
            shells: shells_meta,
        })
    }
}

/// Projector contraction metadata for one Hubbard shell in optical pair space.
#[derive(Clone, Debug)]
pub struct OpticalShell {
    offset: usize,
    p: usize,
    width: usize,
    projectors: Vec<usize>,
    weights: Vec<f64>,
    /// A spinor shell whose variable is the spin-summed `p x p` occupation (the charge): its rows
    /// are the sum over the two spin components of the pair density, `width == p`.
    traced: bool,
}

impl OpticalShell {
    /// One orbital set of `p` projector columns of a crystal (`projectors`, weights one) whose
    /// `p x p` occupation matrices (the spin sum, for a `traced` spinor shell) start at `offset` of
    /// the kernel's row space.
    pub(crate) fn of_columns(offset: usize, projectors: Vec<usize>, traced: bool) -> Self {
        let p = projectors.len();
        Self {
            offset,
            p,
            width: p,
            projectors,
            weights: vec![1.],
            traced,
        }
    }
}

/// Finite-rank adiabatic DFT+U response kernel `dV / dn` across all Hubbard shells.
#[derive(Clone, Debug)]
pub struct OpticalKernel {
    pub spinor: bool,
    pub spins: usize,
    pub size: usize,
    pub singlet: Matrix,
    pub triplet: Option<Matrix>,
    pub shells: Vec<OpticalShell>,
}

impl OpticalKernel {
    /// A kernel from its parts (the sizes are the caller's).
    pub(crate) fn from_parts(
        spinor: bool,
        spins: usize,
        size: usize,
        singlet: Matrix,
        triplet: Option<Matrix>,
        shells: Vec<OpticalShell>,
    ) -> Self {
        Self {
            spinor,
            spins,
            size,
            singlet,
            triplet,
            shells,
        }
    }

    /// The kernel of `self` and `other` as one: the row spaces side by side, no coupling between
    /// them (two energy terms, each with variables of its own, add their second derivatives).
    pub(crate) fn joined(self, other: Self) -> Self {
        debug_assert!(self.spinor == other.spinor && self.spins == other.spins);
        let (first, second) = (self.size, other.size);
        let size = first + second;
        let stack = |a: &Matrix, b: &Matrix| -> Matrix {
            let mut out = Matrix::zeros(size, size);
            out.view_mut((0, 0), (first, first)).copy_from(a);
            out.view_mut((first, first), (second, second)).copy_from(b);
            out
        };
        let singlet = stack(&self.singlet, &other.singlet);
        let triplet = match (&self.triplet, &other.triplet) {
            (Some(a), Some(b)) => Some(stack(a, b)),
            _ => None,
        };
        let mut shells = self.shells;
        shells.extend(other.shells.into_iter().map(|mut shell| {
            shell.offset += first;
            shell
        }));
        Self {
            spinor: self.spinor,
            spins: self.spins,
            size,
            singlet,
            triplet,
            shells,
        }
    }

    /// Projects one Bloch band (`band` into `frame.projections`, which has `(component * bands, p)`)
    /// onto every shell's Hubbard orbital basis (`p` or `2p` entries per shell), in the scalar of
    /// the projections (the shells' weights are tables, rounded once).
    pub fn band_amplitudes<R: Real>(
        &self,
        projections: &DMatrix<Complex<R>>,
        bands: usize,
        band: usize,
    ) -> Vec<Vec<Complex<R>>> {
        self.shells
            .iter()
            .map(|shell| {
                let w = shell.weights.len();
                let components = if self.spinor { 2 } else { 1 };
                let mut out = vec![Complex::<R>::default(); components * shell.p];
                for s in 0..components {
                    let row = s * bands + band;
                    for a in 0..shell.p {
                        let mut acc = Complex::<R>::default();
                        for i in 0..w {
                            acc += projections[(row, shell.projectors[a * w + i])]
                                * R::constant(shell.weights[i]);
                        }
                        out[s * shell.p + a] = acc;
                    }
                }
                out
            })
            .collect()
    }

    /// Fills `forward` (`<v | w_a><w_b | c>`) and `backward` (`<c | w_a><w_b | v>`) transition rows
    /// of length `self.size` for transition `(v, c)` in spin channel `channel`.
    pub fn transition_rows<R: Real>(
        &self,
        channel: usize,
        v_amp: &[Vec<Complex<R>>],
        c_amp: &[Vec<Complex<R>>],
        forward: &mut [Complex<R>],
        backward: &mut [Complex<R>],
    ) {
        forward.fill(Complex::<R>::default());
        backward.fill(Complex::<R>::default());
        let spin_slot = if self.spinor { 0 } else { channel };
        for (i, shell) in self.shells.iter().enumerate() {
            let d = shell.width;
            let start = shell.offset + spin_slot * (d * d);
            let qv = &v_amp[i];
            let qc = &c_amp[i];
            if shell.traced {
                for a in 0..d {
                    for b in 0..d {
                        let idx = start + a * d + b;
                        let (mut f, mut g) = (Complex::<R>::default(), Complex::<R>::default());
                        for s in 0..2 {
                            f += qv[s * d + a] * qc[s * d + b].conj();
                            g += qc[s * d + a] * qv[s * d + b].conj();
                        }
                        forward[idx] = f;
                        backward[idx] = g;
                    }
                }
                continue;
            }
            for a in 0..d {
                for b in 0..d {
                    let idx = start + a * d + b;
                    forward[idx] = qv[a] * qc[b].conj();
                    backward[idx] = qc[a] * qv[b].conj();
                }
            }
        }
    }
}

/// Each occupation matrix made exactly Hermitian: `(n + n^H) / 2`.
fn hermitian_part<R: Real>(out: &mut [Vec<Complex<R>>]) {
    let half = R::constant(0.5);
    for matrix in out {
        let p = (matrix.len() as f64).sqrt().round() as usize;
        let raw = matrix.clone();
        for (i, to) in matrix.iter_mut().enumerate() {
            let sum = raw[i] + raw[(i % p) * p + i / p].conj();
            *to = Complex::new(half * sum.re, half * sum.im);
        }
    }
}

/// The occupations as one vector, for the mixer.
pub fn flatten<R: Real>(n: &[Vec<Complex<R>>]) -> Vec<Complex<R>> {
    n.iter().flatten().copied().collect()
}

/// Inverse of [`flatten`]; the matrices are made exactly Hermitian.
pub fn restore<R: Real>(n: &mut [Vec<Complex<R>>], flat: &[Complex<R>]) {
    let half = R::constant(0.5);
    let mut at = 0;
    for matrix in n.iter_mut() {
        let p = (matrix.len() as f64).sqrt().round() as usize;
        let raw = &flat[at..at + p * p];
        for (i, to) in matrix.iter_mut().enumerate() {
            let sum = raw[i] + raw[(i % p) * p + i / p].conj();
            *to = Complex::new(half * sum.re, half * sum.im);
        }
        at += p * p;
    }
}
