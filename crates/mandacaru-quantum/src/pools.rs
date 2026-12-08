//! Fermionic, singlet-adapted, spin-orbit, qubit-excitation and coupled-exchange ADAPT pools,
//! plus optional Bloch crystal-momentum symmetry filtering.
use super::algebra::{excitation_pool_filtered, Generator, Term};
use super::{Encoding, Operator};
use mandacaru_algebra::{CrystalMomentum, CrystalPointSymmetry, Scalar};
use num_complex::Complex;
use mandacaru_math::{product, Context, Error, Reservation, Result};
use std::collections::BTreeSet;

fn label_matches_excitation(
    label: &str,
    predicate: impl Fn(&[usize], &[usize]) -> bool,
) -> Option<bool> {
    let mut saw_excitation = false;
    let mut rest = label;
    while let Some(open) = rest.find('(') {
        let after_open = &rest[open + 1..];
        let close = after_open.find(')')?;
        let inner = &after_open[..close];
        if let Some((lhs, rhs)) = inner.split_once("->") {
            let ann: Vec<usize> = lhs
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            let cre: Vec<usize> = rhs
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            if ann.is_empty() || cre.is_empty() {
                return None;
            }
            saw_excitation = true;
            if !predicate(&ann, &cre) {
                return Some(false);
            }
        }
        rest = &after_open[close + 1..];
    }
    saw_excitation.then_some(true)
}

/// Check crystal-momentum conservation for labeled excitation/CEO generators (`Some(bool)`),
/// returning `None` for unlabeled Pauli-string generators (`qubit`).
pub(crate) fn label_conserves_momentum(label: &str, momentum: &CrystalMomentum) -> Option<bool> {
    label_matches_excitation(label, |ann, cre| momentum.conserves_modes(ann, cre))
}

/// Check Abelian crystal point-/space-group character conservation for labeled excitation/CEO
/// generators (`Some(bool)`), returning `None` for unlabeled Pauli-string generators (`qubit`).
pub(crate) fn label_conserves_point_symmetry(
    label: &str,
    symmetry: &CrystalPointSymmetry,
) -> Option<bool> {
    label_matches_excitation(label, |ann, cre| symmetry.conserves_modes(ann, cre))
}

pub struct Pool<T: Scalar = f64> {
    pub operators: Vec<Generator<T>>,
    pub screenable: Vec<bool>,
    pub growth_members: Vec<Vec<usize>>,
    pub memory: Reservation,
}

fn qubit_excitation<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    ladders: &[(usize, bool)],
) -> Result<Operator<T>> {
    let modes = encoding.modes;
    let mut value = Operator::from_terms(
        ctx,
        modes,
        vec![Term {
            x: 0,
            z: 0,
            coefficient: Complex::new(T::ONE, T::ZERO),
        }],
    )?;
    for &(mode, dagger) in ladders {
        let bit = 1u64 << (modes - 1 - mode);
        let ladder = Operator::from_terms(
            ctx,
            modes,
            vec![
                Term {
                    x: bit,
                    z: 0,
                    coefficient: Complex::new(T::constant(0.5), T::ZERO),
                },
                Term {
                    x: bit,
                    z: bit,
                    coefficient: Complex::new(
                        T::ZERO,
                        T::constant(if dagger { -0.5 } else { 0.5 }),
                    ),
                },
            ],
        )?;
        value = value.compose(ctx, &ladder)?;
    }
    let anti = value.add(ctx, &value.dagger(ctx)?, Complex::new(-T::ONE, T::ZERO))?;
    encoding.map_operator(ctx, &anti)
}

fn spin_orbit_pair<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    ladders: &[(usize, bool)],
) -> Result<[Operator<T>; 2]> {
    let excitation = encoding.monomial::<T>(ctx, ladders)?;
    let adjoint = excitation.dagger(ctx)?;
    let real = excitation.add(ctx, &adjoint, Complex::new(-T::ONE, T::ZERO))?;
    let sum = excitation.add(ctx, &adjoint, Complex::new(T::ONE, T::ZERO))?;
    let imaginary = Operator::from_terms(
        ctx,
        encoding.n_qubits(),
        sum.terms
            .iter()
            .map(|term| Term {
                coefficient: Complex::new(T::ZERO, T::ONE) * term.coefficient,
                ..*term
            })
            .collect(),
    )?;
    Ok([real, imaginary])
}

/// The spin-summed excitation `E = a†_{to,alpha} a_{from,alpha} + a†_{to,beta} a_{from,beta}` of
/// spatial orbitals: a rank-zero spin tensor, so it commutes with S^2 and Sz.
fn spin_summed_excitation<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    from: usize,
    to: usize,
) -> Result<Operator<T>> {
    let m = encoding.modes / 2;
    let alpha = encoding.monomial::<T>(ctx, &[(to, true), (from, false)])?;
    let beta = encoding.monomial::<T>(ctx, &[(to + m, true), (from + m, false)])?;
    alpha.add(ctx, &beta, Complex::new(T::ONE, T::ZERO))
}

/// `value - value†`, the anti-Hermitian generator of an excitation.
fn antihermitian_part<T: Scalar>(ctx: &Context, value: &Operator<T>) -> Result<Operator<T>> {
    value.add(ctx, &value.dagger(ctx)?, Complex::new(-T::ONE, T::ZERO))
}

/// The singlet-adapted excitations of a closed-shell reference: every generator is built from
/// spin-summed excitations `E_ai` of the occupied spatial orbital `i` into the empty one `a`, so
/// the alpha and beta partners share one parameter and the generator commutes with S^2 and Sz.
///
/// - Singles: `E_ai - E_ai†`, labeled `SS(i->a)`.
/// - Doubles: one generator for each unordered pair of singles, `E_ai E_bj - h.c.`, labeled
///   `SD(i,j->a,b)` (the first list pairs with the second in order, `i->a` and `j->b`). A set of
///   four orbitals with two distinct occupied and two distinct empty ones therefore gives the two
///   independent singlet couplings, `SD(i,j->a,b)` and `SD(i,j->b,a)`. The count is `N (N + 1) / 2`
///   for `N` singles, the dimension of the singlet doubles.
///
/// A label carries the one spatial excitation that the generator is made of, so its character
/// under an Abelian group (momentum, point group) is that of the whole generator, and `keep`
/// receives spatial indices.
fn singlet_excitation_pool<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    singles: bool,
    keep: impl Fn(&[usize], &[usize]) -> bool,
) -> Result<Vec<Generator<T>>> {
    let m = encoding.modes / 2;
    let [alpha, beta] = encoding.particles;
    if alpha != beta {
        return Err(Error::Unsupported(format!(
            "the singlet pool needs a closed-shell reference (equal alpha and beta electrons, \
             got {alpha} and {beta}): its generators keep the spin of a singlet, which an \
             open-shell reference does not have; use pool='fermionic' or 'qeb'"
        )));
    }
    let mut excitations = Vec::new();
    for i in 0..alpha {
        for a in alpha..m {
            excitations.push((i, a, spin_summed_excitation(ctx, encoding, i, a)?));
        }
    }
    let mut pool = Vec::new();
    if singles {
        for (i, a, excitation) in &excitations {
            if keep(&[*i], &[*a]) {
                pool.push(Generator {
                    label: format!("SS({i}->{a})"),
                    operator: antihermitian_part(ctx, excitation)?,
                });
            }
        }
    }
    for (first, (i, a, left)) in excitations.iter().enumerate() {
        for (j, b, right) in &excitations[first..] {
            if keep(&[*i, *j], &[*a, *b]) {
                pool.push(Generator {
                    label: format!("SD({i},{j}->{a},{b})"),
                    operator: antihermitian_part(ctx, &left.compose(ctx, right)?)?,
                });
            }
        }
    }
    Ok(pool)
}

/// One pool `build` accepts: its name, what it generates, and the bibliography keys of the papers
/// that define it (`"ceo"` couples the qubit excitations of Yordanov2021, so it cites both).
struct PoolEntry {
    name: &'static str,
    kind: &'static str,
    citations: &'static [&'static str],
    /// Whether every generator is a product of Pauli rotations, which a circuit can run (`false`:
    /// some generator has Pauli terms that do not commute, so only the state vector exponentiates it).
    circuits: bool,
    /// Whether the pool can reach a level above the lowest state of its sector, as a subspace
    /// method (references of every spin pattern) or deflation does (`false`: every state of the
    /// ansatz has the spin of the reference, so a level of another spin would be skipped).
    excited: bool,
    /// Whether the generators are the spin-orbit excitations of the reference or of every spinor
    /// pair and quadruple (`"spin-orbit"`, `"spin-orbit-generalized"`): they change the alpha/beta
    /// parity, so they need an untapered register and belong to a spinor model.
    spin_orbit: bool,
    /// Whether every generator keeps the particle number (`false`: the individual Pauli strings
    /// of the qubit pool change it, so a number-sector basis cannot hold them).
    conserves_number: bool,
}

/// What the table says about a pool, for a caller that decides by capability and never by the
/// pool's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// A circuit can run every generator ([`runs_on_circuits`]).
    pub circuits: bool,
    /// The pool reaches excited levels ([`reaches_excited_levels`]).
    pub excited: bool,
    /// The pool is a spin-orbit pool ([`is_spin_orbit`]).
    pub spin_orbit: bool,
    /// Every generator keeps the particle number ([`conserves_number`]).
    pub conserves_number: bool,
}

/// Every pool `build` accepts, in one table: the owner of its description for a run log and of the
/// papers a run that used it cites.
const POOLS: [PoolEntry; 8] = [
    PoolEntry {
        name: "fermionic",
        spin_orbit: false,
        conserves_number: true,
        kind: "fermionic excitations",
        citations: &["Grimsley2019"],
        circuits: true,
        excited: true,
    },
    PoolEntry {
        name: "singlet",
        spin_orbit: false,
        conserves_number: true,
        kind: "singlet-adapted excitations, one parameter for both spins",
        citations: &["Grimsley2019", "Lee2019"],
        circuits: false,
        excited: false,
    },
    PoolEntry {
        name: "spin-orbit",
        spin_orbit: true,
        conserves_number: true,
        kind: "spin-orbit excitations of the reference",
        citations: &["Grimsley2019"],
        circuits: true,
        excited: true,
    },
    PoolEntry {
        name: "spin-orbit-generalized",
        spin_orbit: true,
        conserves_number: true,
        kind: "spin-orbit generalized excitations",
        citations: &["Grimsley2019", "Yordanov2021"],
        circuits: true,
        excited: true,
    },
    PoolEntry {
        name: "qubit",
        spin_orbit: false,
        conserves_number: false,
        kind: "individual Pauli strings",
        citations: &["Tang2021"],
        circuits: true,
        excited: true,
    },
    PoolEntry {
        name: "qeb",
        spin_orbit: false,
        conserves_number: true,
        kind: "qubit excitations",
        citations: &["Yordanov2021"],
        circuits: true,
        excited: true,
    },
    PoolEntry {
        name: "ceo",
        spin_orbit: false,
        conserves_number: true,
        kind: "coupled exchange operators",
        citations: &["Yordanov2021", "Ramoa2025"],
        circuits: true,
        excited: true,
    },
    PoolEntry {
        name: "ceo-ovp",
        spin_orbit: false,
        conserves_number: true,
        kind: "coupled exchange operators, one parameter per growth step",
        citations: &["Yordanov2021", "Ramoa2025"],
        circuits: true,
        excited: true,
    },
];

/// The name of every pool `build` accepts: the one list the request layer validates `pool=`
/// against.
pub fn names() -> Vec<&'static str> {
    POOLS.iter().map(|pool| pool.name).collect()
}

/// Whether a circuit can run every generator of the pool called `name` (a product of Pauli
/// rotations); `false` for a pool only the state vector exponentiates. Raises for an unknown name.
pub fn runs_on_circuits(name: &str) -> Result<bool> {
    entry(name).map(|pool| pool.circuits)
}

/// Whether the pool called `name` can reach the excited levels a subspace method or deflation
/// looks for; `false` for a pool whose ansatz keeps the spin of its reference. Raises for an
/// unknown name.
pub fn reaches_excited_levels(name: &str) -> Result<bool> {
    entry(name).map(|pool| pool.excited)
}

/// Why no circuit can run the pool called `name`, or `None` when one can (or when the name is
/// unknown, which `build` and the request layer raise): the one sentence a refusal before a job and
/// a profile that is skipped both say.
pub fn circuit_refusal(name: &str) -> Option<String> {
    match runs_on_circuits(name) {
        Ok(false) => Some(format!(
            "pool={name:?} runs on the state vector only: some of its generators have Pauli terms \
             that do not commute, so a circuit cannot apply them as one rotation each"
        )),
        _ => None,
    }
}

/// What the table says about the pool called `name`, every flag at once. Raises for an unknown
/// name.
pub fn capabilities(name: &str) -> Result<Capabilities> {
    entry(name).map(|pool| Capabilities {
        circuits: pool.circuits,
        excited: pool.excited,
        spin_orbit: pool.spin_orbit,
        conserves_number: pool.conserves_number,
    })
}

fn entry(name: &str) -> Result<&'static PoolEntry> {
    POOLS
        .iter()
        .find(|pool| pool.name == name)
        .ok_or_else(|| Error::Invalid("unknown ADAPT operator pool".into()))
}

/// What the pool called `name` generates, for a run log. Raises for a name
/// `build` does not accept, so a log never describes a pool that was not built.
pub fn kind(name: &str) -> Result<&'static str> {
    entry(name).map(|pool| pool.kind)
}

/// The bibliography keys of the papers that define the pool called `name`. Raises for a name
/// `build` does not accept.
pub fn citations(name: &str) -> Result<&'static [&'static str]> {
    entry(name).map(|pool| pool.citations)
}

/// The refusal of a pool that is register-based by construction, which only an untapered register
/// can hold: a parity-reduced one (two qubits tapered) and a Z2-tapered one (`QuantumProblem::taper`)
/// both raise it.
pub fn untapered_register(name: &str) -> Error {
    Error::Invalid(
        if is_spin_orbit(name) {
            "the spin-orbit pool changes alpha/beta parity and requires an untapered register"
        } else {
            "the individual Pauli pool uses an untapered register; use qeb for a particle-conserving tapered pool"
        }
        .into(),
    )
}
/// Whether the pool called `name` is register-based and so needs an untapered register: the
/// spin-orbit pools (they change the alpha/beta parity) and the pool whose generators change the
/// particle number. An unknown name needs one (fail closed).
pub fn needs_untapered_register(name: &str) -> bool {
    match entry(name) {
        Ok(pool) => pool.spin_orbit || !pool.conserves_number,
        Err(_) => true,
    }
}
/// The spin-orbit pools: the excitations of the reference (`"spin-orbit"`, the fixed ansatz of a
/// VQE) or, generalized, of every spinor pair and quadruple (`"spin-orbit-generalized"`, the pool
/// a growing ansatz screens, as the coupled-exchange pool of a collinear model). Read from the
/// table; an unknown name is not one.
pub fn is_spin_orbit(name: &str) -> bool {
    entry(name).is_ok_and(|pool| pool.spin_orbit)
}
/// Whether every generator of the pool called `name` keeps the particle number, so that a basis
/// of the number sector can hold them. Read from the table; an unknown name does not (fail
/// closed).
pub fn conserves_number(name: &str) -> bool {
    entry(name).is_ok_and(|pool| pool.conserves_number)
}

pub fn build<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    name: &str,
    singles: bool,
) -> Result<Pool<T>> {
    build_with_momentum(ctx, encoding, name, singles, None)
}

/// Build an operator pool optionally restricted to excitations conserving crystal momentum
/// (`Bloch-*` domain extension, preserving spin-orbit/fermionic/qeb/ceo/qubit parity).
pub fn build_with_momentum<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    name: &str,
    singles: bool,
    momentum: Option<&CrystalMomentum>,
) -> Result<Pool<T>> {
    build_with_crystal_symmetry(ctx, encoding, name, singles, momentum, None)
}

/// Build an operator pool optionally restricted to excitations conserving crystal momentum
/// and Abelian crystal point-/space-group characters.
pub fn build_with_crystal_symmetry<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    name: &str,
    singles: bool,
    momentum: Option<&CrystalMomentum>,
    point_symmetry: Option<&CrystalPointSymmetry>,
) -> Result<Pool<T>> {
    let m = encoding.modes / 2;
    if let Some(mom) = momentum {
        if encoding.modes % 2 != 0 || mom.orbital_k.len() != m {
            return Err(Error::Invalid(
                "crystal momentum orbital count must match the spatial orbitals".into(),
            ));
        }
    }
    if let Some(sym) = point_symmetry {
        if encoding.modes % 2 != 0 || (sym.n_orbitals() != m && sym.n_orbitals() != encoding.modes)
        {
            return Err(Error::Invalid(
                "crystal point symmetry orbital count must match spatial or spin-orbital count"
                    .into(),
            ));
        }
    }
    let conserves = |ann: &[usize], cre: &[usize]| -> bool {
        momentum.is_none_or(|mom| mom.conserves_modes(ann, cre))
            && point_symmetry.is_none_or(|sym| sym.conserves_modes(ann, cre))
    };
    let mut operators = Vec::new();
    let mut screenable = Vec::new();
    let mut growth_members = Vec::new();
    let mut append = |generator: Generator<T>, visible: bool, members: Vec<usize>| {
        let index = operators.len();
        operators.push(generator);
        screenable.push(visible);
        growth_members.push(members);
        index
    };
    match name {
        "fermionic" => {
            for generator in
                excitation_pool_filtered(ctx, encoding, singles, |a, c| conserves(a, c))?
            {
                append(generator, true, vec![]);
            }
        }
        "singlet" => {
            for generator in
                singlet_excitation_pool(ctx, encoding, singles, |a, c| conserves(a, c))?
            {
                append(generator, true, vec![]);
            }
        }
        "spin-orbit" | "spin-orbit-generalized" => {
            if encoding.mapping == "parity_reduced" {
                return Err(untapered_register(name));
            }
            let modes = encoding.modes;
            let (single_pairs, quadruples) = if name == "spin-orbit" {
                // The excitations of the reference: occupied to empty spinors.
                let occupied: Vec<_> = (0..encoding.particles[0])
                    .chain(m..m + encoding.particles[1])
                    .collect();
                let virtuals: Vec<_> = (0..modes).filter(|i| !occupied.contains(i)).collect();
                let mut pairs = Vec::new();
                for &i in &occupied {
                    for &a in &virtuals {
                        pairs.push((i, a));
                    }
                }
                let mut quadruples = Vec::new();
                for (ii, &i) in occupied.iter().enumerate() {
                    for &j in &occupied[ii + 1..] {
                        for (aa, &a) in virtuals.iter().enumerate() {
                            for &b in &virtuals[aa + 1..] {
                                quadruples.push([i, j, a, b]);
                            }
                        }
                    }
                }
                (pairs, quadruples)
            } else {
                // Generalized, as the coupled-exchange pool: every pair of spinors for a single,
                // every set of four in its three pairings for a double, whatever the reference
                // fills (a subspace calculation grows one ansatz over several references).
                let mut pairs = Vec::new();
                for i in 0..modes {
                    for a in i + 1..modes {
                        pairs.push((i, a));
                    }
                }
                let mut quadruples = Vec::new();
                for p in 0..modes {
                    for q in p + 1..modes {
                        for r in q + 1..modes {
                            for s in r + 1..modes {
                                quadruples.extend([[p, q, r, s], [p, r, q, s], [p, s, q, r]]);
                            }
                        }
                    }
                }
                (pairs, quadruples)
            };
            if singles {
                for (i, a) in single_pairs {
                    if !conserves(&[i], &[a]) {
                        continue;
                    }
                    let [real, imaginary] =
                        spin_orbit_pair(ctx, encoding, &[(a, true), (i, false)])?;
                    append(
                        Generator {
                            label: format!("S({i}->{a})"),
                            operator: real,
                        },
                        true,
                        vec![],
                    );
                    append(
                        Generator {
                            label: format!("iS({i}->{a})"),
                            operator: imaginary,
                        },
                        true,
                        vec![],
                    );
                }
            }
            for [i, j, a, b] in quadruples {
                if !conserves(&[i, j], &[a, b]) {
                    continue;
                }
                let [real, imaginary] = spin_orbit_pair(
                    ctx,
                    encoding,
                    &[(a, true), (b, true), (j, false), (i, false)],
                )?;
                append(
                    Generator {
                        label: format!("D({i},{j}->{a},{b})"),
                        operator: real,
                    },
                    true,
                    vec![],
                );
                append(
                    Generator {
                        label: format!("iD({i},{j}->{a},{b})"),
                        operator: imaginary,
                    },
                    true,
                    vec![],
                );
            }
        }
        "qubit" => {
            if encoding.mapping == "parity_reduced" {
                return Err(untapered_register("qubit"));
            }
            let mut masks = BTreeSet::new();
            for generator in
                excitation_pool_filtered::<T>(ctx, encoding, singles, |a, c| conserves(a, c))?
            {
                for term in &generator.operator.terms {
                    if term.x != 0 {
                        masks.insert((term.x, term.z));
                    }
                }
            }
            for (x, z) in masks {
                let operator = Operator::from_terms(
                    ctx,
                    encoding.n_qubits(),
                    vec![Term {
                        x,
                        z,
                        coefficient: Complex::new(T::ZERO, T::ONE),
                    }],
                )?;
                let label = format!("iP[{}]", operator.labels()[0].0);
                append(Generator { label, operator }, true, vec![]);
            }
        }
        "qeb" => {
            let occupied: Vec<_> = (0..encoding.particles[0])
                .chain(m..m + encoding.particles[1])
                .collect();
            let virtuals: Vec<_> = (encoding.particles[0]..m)
                .chain(m + encoding.particles[1]..2 * m)
                .collect();
            if singles {
                for &i in &occupied {
                    for &a in &virtuals {
                        if i / m == a / m && conserves(&[i], &[a]) {
                            append(
                                Generator {
                                    label: format!("QS({i}->{a})"),
                                    operator: qubit_excitation(
                                        ctx,
                                        encoding,
                                        &[(a, true), (i, false)],
                                    )?,
                                },
                                true,
                                vec![],
                            );
                        }
                    }
                }
            }
            for (ii, &i) in occupied.iter().enumerate() {
                for &j in &occupied[ii + 1..] {
                    for (aa, &a) in virtuals.iter().enumerate() {
                        for &b in &virtuals[aa + 1..] {
                            if i / m + j / m == a / m + b / m && conserves(&[i, j], &[a, b]) {
                                append(
                                    Generator {
                                        label: format!("QD({i},{j}->{a},{b})"),
                                        operator: qubit_excitation(
                                            ctx,
                                            encoding,
                                            &[(a, true), (b, true), (j, false), (i, false)],
                                        )?,
                                    },
                                    true,
                                    vec![],
                                );
                            }
                        }
                    }
                }
            }
        }
        "ceo" | "ceo-ovp" => {
            if singles {
                for i in 0..2 * m {
                    for a in i + 1..2 * m {
                        if i / m == a / m && conserves(&[i], &[a]) {
                            append(
                                Generator {
                                    label: format!("CEO[o{i},o{a}]{{S({i}->{a})}}"),
                                    operator: qubit_excitation(
                                        ctx,
                                        encoding,
                                        &[(a, true), (i, false)],
                                    )?,
                                },
                                true,
                                vec![],
                            );
                        }
                    }
                }
            }
            for p in 0..2 * m {
                for q in p + 1..2 * m {
                    for r in q + 1..2 * m {
                        for s in r + 1..2 * m {
                            let modes = [p, q, r, s];
                            let mut members = vec![];
                            for (left, right) in
                                [([0, 1], [2, 3]), ([0, 2], [1, 3]), ([0, 3], [1, 2])]
                            {
                                let [i, j] = left.map(|n| modes[n]);
                                let [a, b] = right.map(|n| modes[n]);
                                if i / m + j / m == a / m + b / m && conserves(&[i, j], &[a, b]) {
                                    members.push(Generator {
                                        label: format!("D({i},{j}->{a},{b})"),
                                        operator: qubit_excitation(
                                            ctx,
                                            encoding,
                                            &[(a, true), (b, true), (i, false), (j, false)],
                                        )?,
                                    });
                                }
                            }
                            if members.is_empty() {
                                continue;
                            }
                            if members.len() == 1 {
                                let mut only = members.swap_remove(0);
                                only.label = format!("CEO[o{p},o{q},o{r},o{s}]{{{}}}", only.label);
                                append(only, true, vec![]);
                                continue;
                            }
                            let mut indices = vec![];
                            for member in &members {
                                indices.push(append(
                                    Generator {
                                        label: member.label.clone(),
                                        operator: member.operator.copy_into(ctx)?,
                                    },
                                    false,
                                    vec![],
                                ));
                            }
                            for x in 0..members.len() {
                                for y in x + 1..members.len() {
                                    for (sign, mark) in [(T::ONE, "+"), (-T::ONE, "-")] {
                                        let operator = members[x].operator.add(
                                            ctx,
                                            &members[y].operator,
                                            Complex::new(sign, T::ZERO),
                                        )?;
                                        let label = format!(
                                            "CEO[o{p},o{q},o{r},o{s}]{{{}{mark}{}}}",
                                            members[x].label, members[y].label
                                        );
                                        append(
                                            Generator { label, operator },
                                            true,
                                            if name == "ceo" {
                                                vec![indices[x], indices[y]]
                                            } else {
                                                vec![]
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => return Err(Error::Invalid("unknown ADAPT operator pool".into())),
    }
    let memory = ctx.reserve(product(&[operators.len(), 256])?)?;
    Ok(Pool {
        operators,
        screenable,
        growth_members,
        memory,
    })
}
