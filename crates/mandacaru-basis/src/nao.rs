//! All-electron numerical species: confined LDA reference, zeta and polarization shells and
//! three-pass channel Gram–Schmidt. No precomputed atomic orbital tables.
use super::{invalid, radial::Table, AtomPotential};
use mandacaru_math::{kernels, Buffer, Context, Result};
use mandacaru_models::{
    atom,
    atom::{AtomModel, AtomOptions, MAX_L},
    configuration::JShares,
    relativity::Treatment,
};
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc};
/// The largest `Z h` (`h` the radial step) at which the uniform radial grid is taken to resolve
/// the 1s core. At 0.1 the energy of the free atom in the basis moved by 5 mHa (zinc) when the
/// table doubled, because the table and the radial integration rule errors cancelled by chance;
/// at 0.05 the table is converged and the rule alone limits it (see `Level::preset`).
const RESOLUTION: f64 = 0.05;
/// The highest wall (Hartree) of the scalar-relativistic reference atom.
const WALL_CAP: f64 = 1e3;
struct Function {
    l: usize,
    u: Buffer<f64>,
    energy: f64,
    minimal: bool,
    /// The outermost occupied shell of its angular momentum in the reference atom.
    valence: bool,
    /// The wall of the function (Bohr): `(end, width)`. Diffuse functions have their own.
    wall: Option<(f64, f64)>,
}
fn trap(values: impl Iterator<Item = f64>, n: usize, h: f64) -> f64 {
    values
        .enumerate()
        .map(|(i, v)| v * if i == 0 || i == n - 1 { 0.5 } else { 1. })
        .sum::<f64>()
        * h
}
/// One up to `start`, zero from `end`, a quintic smooth step between (value, slope and curvature
/// continuous at both ends, and the cube of the distance to the wall near it).
fn fade(r: f64, start: f64, end: f64) -> f64 {
    if r <= start {
        return 1.;
    }
    if r >= end {
        return 0.;
    }
    let y = (end - r) / (end - start);
    y * y * y * (10. - 15. * y + 6. * y * y)
}

fn wall(r: f64, onset: f64, width: f64, scale: f64) -> f64 {
    if r <= onset {
        0.
    } else if r >= onset + width {
        1e5
    } else {
        (scale * (-width / (r - onset)).exp() / (onset + width - r).powi(2)).min(1e5)
    }
}
fn radial_state(
    ctx: &Context,
    r: &[f64],
    potential: &[f64],
    l: usize,
    n: usize,
    radius: f64,
) -> Result<(Buffer<f64>, f64)> {
    let keep = r.partition_point(|&v| v < radius);
    let h = r[1] - r[0];
    if keep < 3 || n <= l || n - l > keep || l > MAX_L {
        return Err(invalid("radial state is not resolved inside the NAO wall"));
    }
    let mut diag = ctx.allocate::<f64>(keep)?;
    let mut off = ctx.allocate::<f64>(keep - 1)?;
    off.as_mut_slice().fill(-0.5 / (h * h));
    for i in 0..keep {
        diag.as_mut_slice()[i] =
            1. / (h * h) + potential[i] + (l * (l + 1)) as f64 / (2. * r[i] * r[i]);
    }
    let (energy, u) = kernels::eigenpair(ctx, diag.as_slice(), off.as_slice(), n - l - 1)?;
    let norm = trap(u.as_slice().iter().map(|v| v * v), keep, h)
        .sqrt()
        .copysign(u.as_slice()[0]);
    let mut full = ctx.allocate::<f64>(r.len())?;
    for i in 0..keep {
        full.as_mut_slice()[i] = u.as_slice()[i] / norm;
    }
    Ok((full, energy))
}
fn hydrogenic(
    ctx: &Context,
    r: &[f64],
    (n, l, z): (usize, usize, f64),
    (onset, width, scale): (f64, f64, f64),
    tail: Option<f64>,
) -> Result<Function> {
    if !z.is_finite() || z <= 0. {
        return Err(invalid(
            "NAO extra effective charges must be positive and finite",
        ));
    }
    let h = r[1] - r[0];
    let mut potential = ctx.allocate::<f64>(r.len())?;
    let mut solve = |r0| {
        for (i, &radius) in r.iter().enumerate() {
            potential.as_mut_slice()[i] = -z / radius + wall(radius, r0, width, scale);
        }
        radial_state(ctx, r, potential.as_slice(), l, n, r0 + width)
    };
    let (mut u, mut energy) = solve(onset)?;
    if let Some(tail) = tail.filter(|t| *t > 0.) {
        let norm = trap(u.as_slice().iter().map(|v| v * v), r.len(), h);
        let mut inner = 0.;
        let mut tail_radius = *r.last().ok_or_else(|| invalid("empty radial grid"))?;
        for (i, &radius) in r.iter().enumerate() {
            if i > 0 {
                inner += 0.5 * (u.as_slice()[i - 1].powi(2) + u.as_slice()[i].powi(2)) * h;
            }
            if 1. - inner / norm < tail {
                tail_radius = radius;
                break;
            }
        }
        if tail_radius < onset {
            (u, energy) = solve(tail_radius)?;
        }
    }
    Ok(Function {
        l,
        u,
        energy,
        minimal: false,
        valence: false,
        wall: None,
    })
}
/// `(onset, width, wall radius)` in Bohr of a confining wall given by `onset` and `width` in
/// Angstrom: the wall ends where its width does, `onset + width`.
pub fn wall_radii(onset_angstrom: f64, width_angstrom: f64) -> (f64, f64, f64) {
    let onset = mandacaru_math::LengthUnit::Angstrom.to_bohr(onset_angstrom);
    let width = mandacaru_math::LengthUnit::Angstrom.to_bohr(width_angstrom);
    (onset, width, onset + width)
}
/// The radius beyond which every outermost-principal-shell orbital of a free atom holds less
/// than `fraction` of its charge (the largest over those orbitals).
fn valence_radius(free: &atom::Atom, fraction: f64) -> f64 {
    let outer = free.occupations.iter().map(|s| s.0).max().unwrap_or(0);
    let r = free.r.as_slice();
    let mut radius = 0f64;
    for (i, &(n, _, _)) in free.occupations.iter().enumerate() {
        if n != outer {
            continue;
        }
        let density: Vec<f64> = free.orbitals[i].as_slice().iter().map(|v| v * v).collect();
        let total: f64 = density.iter().sum();
        let mut inner = 0.;
        for (j, d) in density.iter().enumerate() {
            inner += d;
            if 1. - inner / total < fraction {
                radius = radius.max(r[j]);
                break;
            }
        }
    }
    radius
}
fn real(spec: &Value, name: &str) -> Result<f64> {
    spec[name]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("NAO {name} must be finite")))
}
/// `spec` with `reference_functional` filled in from the functional `xc` of the calculation wherever
/// it is unset (a per-element spec is filled element by element; a spec of another basis is
/// returned as is).
///
/// A gradient-corrected calculation in a basis of local-density orbitals sits 3-6 mHa per atom
/// above the radial atom of its own functional (neon 2.9, zinc 6.0 mHa); with the orbitals of the
/// matching atom it is 0.4 and 0.8 mHa. A meta functional or a hybrid takes the gradient-corrected
/// atom (a meta-GGA atom has no confinement), scalar-relativistic or not.
pub fn with_reference_functional(spec: &Value, xc: &str) -> Value {
    if spec.get("name").and_then(Value::as_str) == Some("per_element") {
        let mut out = spec.clone();
        if let Some(elements) = out.get_mut("elements").and_then(Value::as_object_mut) {
            for each in elements.values_mut() {
                *each = with_reference_functional(each, xc);
            }
        }
        return out;
    }
    if spec.get("name").and_then(Value::as_str) != Some("NAO")
        || spec
            .get("reference_functional")
            .is_some_and(|v| !v.is_null())
    {
        return spec.clone();
    }
    let gradient = [
        "pbe", "rpbe", "pbesol", "reg-pbe", "r2scan", "pbe0", "hse06", "pbe0-dh",
    ]
    .contains(&xc.to_lowercase().as_str());
    let mut out = spec.clone();
    out["reference_functional"] = Value::from(if gradient { "pbe" } else { "lda" });
    out
}

/// Whether a molecular `NAO` Kohn-Sham run (`method == "dft"`) sweeps the wedge of the grid's
/// point group: the explicit `symmetrize` of the SCF options, else the `symmetry` switch of the
/// calculation (default on). Any other method or basis never does.
pub fn wedge_requested(
    method: &str,
    spec: &Value,
    symmetrize: Option<bool>,
    symmetry: bool,
) -> bool {
    method == "dft"
        && spec.get("name").and_then(Value::as_str) == Some("NAO")
        && symmetrize.unwrap_or(symmetry)
}

/// The recipe of a molecular `NAO` run: `spec` with the `hubbard` text (the validated option)
/// attached and, when the wedge of the point group is swept, `oriented_grid` set (the angular
/// rules of the grid are turned into the frame of the molecule's point group; nothing moves when
/// the group is already on the axes).
pub fn molecular_spec(spec: &Value, hubbard: Option<&str>, wedge: bool) -> Value {
    let mut out = spec.clone();
    if let (Some(text), Some(map)) = (hubbard, out.as_object_mut()) {
        map.insert("hubbard".into(), Value::from(text));
    }
    if wedge {
        out["oriented_grid"] = Value::Bool(true);
    }
    out
}

/// The level of the atom-centered integration grid a specification asks for (0, 1 or 2; default 1).
pub fn integration_level(spec: &Value) -> Result<u8> {
    match spec.get("integration_level") {
        None => Ok(1),
        Some(v) if v.is_null() => Ok(1),
        Some(v) => v
            .as_u64()
            .filter(|v| *v <= 2)
            .map(|v| v as u8)
            .ok_or_else(|| invalid("NAO integration_level must be 0, 1 or 2")),
    }
}
pub fn build(ctx: &Context, z: u8, spec: &Value) -> Result<Vec<(usize, Arc<Table>)>> {
    Ok(build_species(ctx, z, spec)?.0)
}
/// [`build`] with the free-atom potential of the atomic ZORA kinetic operator when
/// `relativity` is `"scalar"`.
pub fn build_species(
    ctx: &Context,
    z: u8,
    spec: &Value,
) -> Result<(Vec<(usize, Arc<Table>)>, Option<AtomPotential>)> {
    let points = spec["points"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("NAO points must be an integer"))?;
    let r_max = real(spec, "r_max")?;
    let onset = real(spec, "onset")?;
    let width = real(spec, "width")?;
    let scale = real(spec, "scale")?;
    let end = real(spec, "wall_radius")?;
    let tolerance = real(spec, "linear_dependence_tol")?;
    // The basis size: `n_zeta` radial functions per valence channel (1 to 4) and `n_polarization`
    // polarization shells (0 to 2); `diffuse` shells of diffuse s, p and `l_max` functions, each
    // with its own wall far enough out not to cut the tail of an anion (absent: none).
    let n_zeta = spec["n_zeta"]
        .as_u64()
        .filter(|v| (1..=4).contains(v))
        .ok_or_else(|| invalid("NAO n_zeta must be 1, 2, 3 or 4"))?;
    let n_polarization = spec["n_polarization"]
        .as_u64()
        .filter(|v| *v <= 2)
        .ok_or_else(|| invalid("NAO n_polarization must be 0, 1 or 2"))?;
    let diffuse = match spec.get("diffuse").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v
            .as_u64()
            .filter(|v| *v <= 2)
            .ok_or_else(|| invalid("NAO diffuse must be 0, 1 or 2"))? as usize,
    };
    let tail = if spec["tail_norm"].is_null() {
        None
    } else {
        Some(real(spec, "tail_norm")?)
    };
    if points < 4
        || points > i32::MAX as usize
        || r_max <= 0.
        || onset < 0.
        || width <= 0.
        || scale < 0.
        || onset + width > r_max
        || end <= 0.
        || end > r_max
        || tolerance <= 0.
        || tail.is_some_and(|v| !(0. ..1.).contains(&v))
    {
        return Err(invalid("invalid NAO radial grid, wall or norm options"));
    }
    // The radial grid is uniform: it resolves the 1s core (width 1/Z) only while `Z h` is small,
    // so a heavy element gets as many points as that takes (nothing changes up to Z = 16:
    // at 0.2 the total energy of the free zinc atom was 0.16 Ha high, at 0.1 it is 1 mHa).
    let points = points.max((z as f64 * r_max / RESOLUTION).ceil() as usize);
    let relativity = match spec.get("relativity").and_then(Value::as_str) {
        None | Some("none") => Treatment::None,
        Some("scalar") => Treatment::Scalar,
        Some(_) => return Err(invalid("NAO relativity must be \"none\" or \"scalar\"")),
    };
    // The functional of the reference atom (absent: `"lda"`). A gradient-corrected calculation
    // gets its basis from the atom of its own functional, whose orbitals differ in shape from
    // the local-density ones.
    let reference = match spec.get("reference_functional").filter(|v| !v.is_null()) {
        None => "lda",
        Some(v) => v
            .as_str()
            .ok_or_else(|| invalid("NAO reference_functional must be a functional name"))?,
    };
    let h = r_max / (points as f64 + 1.);
    let options = AtomOptions {
        points,
        r_max,
        max_iterations: 200,
        tolerance: 1e-6,
        mixing: 0.3,
    };
    // `valence_tail` (absent, null or 0 switches it off) keeps the wall outside the charge of the
    // outermost free-atom shell: the wall starts no closer than the radius beyond which that
    // shell holds less than this fraction of its charge. A diffuse valence shell (an alkali's
    // s, a group-13 p) is otherwise squeezed by the default onset, which lifts its level by tens
    // of mHa and lengthens or shortens the bonds.
    let (onset, end) = match spec.get("valence_tail").filter(|v| !v.is_null()) {
        None => (onset, end),
        Some(v) => {
            let fraction = v
                .as_f64()
                .filter(|t| (0. ..1.).contains(t))
                .ok_or_else(|| invalid("NAO valence_tail must be in [0, 1)"))?;
            if fraction == 0. {
                (onset, end)
            } else {
                let free = if relativity == Treatment::None {
                    atom::solve_converged(ctx, z, &options, reference, None, None)?
                } else {
                    atom::solve(ctx, z, &options, None, None)?
                };
                let floor = valence_radius(&free, fraction);
                if floor > onset {
                    if floor + width > r_max {
                        return Err(invalid("NAO valence_tail needs a wall beyond r_max"));
                    }
                    (floor, floor + width)
                } else {
                    (onset, end)
                }
            }
        }
    };
    let mut confinement = ctx.allocate::<f64>(points)?;
    for i in 0..points {
        confinement.as_mut_slice()[i] = wall((i + 1) as f64 * h, onset, width, scale);
    }
    let capped: Vec<f64> = confinement
        .as_slice()
        .iter()
        .map(|v| v.min(WALL_CAP))
        .collect();
    let atom = if relativity == Treatment::None {
        // The mapped grid resolves the 1s cusp the uniform grid does not: the reference atom's
        // total energy is converged (below 1 mHa) and its potential is that of the converged
        // density.
        atom::solve_converged(
            ctx,
            z,
            &options,
            reference,
            None,
            Some(confinement.as_slice()),
        )?
    } else {
        let model = AtomModel {
            functional: reference.to_string(),
            relativity,
            j_shares: JShares::LowerFirst,
        };
        // The scalar-relativistic radial equation carries the mass factor
        // `1 + (E - V) alpha^2 / 2`, which the full wall (1e5 Ha) turns negative inside it:
        // the equation then has spurious nucleus-localized states of energy -1e8 Ha. The wall
        // of the relativistic atom is capped where the factor stays positive (1e3 Ha still
        // confines: the decay constant is 45 per Bohr).
        atom::solve_model_converged(ctx, z, &options, &model, None, Some(&capped))?
    };
    if !atom.converged {
        return Err(invalid(
            "the native confined LDA reference atom did not converge",
        ));
    }
    let r = atom.r.as_slice();
    let mut potential = ctx.allocate::<f64>(points)?;
    for i in 0..points {
        potential.as_mut_slice()[i] = atom.effective.as_slice()[i] + confinement.as_slice()[i];
    }
    // The reference atom of a lanthanide or an actinide may leave empty a shell the solid uses:
    // most fill `f` by the aufbau rule and leave the `d` shell (5d, 6d) empty, and the
    // scalar-relativistic actinium (6d1 7s2) has no 5f. The basis gets such a shell as a bound
    // state of the confined potential, and it, not the filled inner shell of the same `l`, is
    // the shell of `+U`.
    let (n_d, n_f) = match z {
        57..=71 => (Some(5), Some(4)),
        89..=103 => (Some(6), Some(5)),
        _ => (None, None),
    };
    let virtual_shells: Vec<(usize, usize)> = [(n_d, 2), (n_f, 3)]
        .into_iter()
        .filter_map(|(n, l)| n.map(|n| (n, l)))
        .filter(|&(n, l)| !atom.occupations.iter().any(|s| s.0 == n && s.1 == l))
        .collect();
    let mut functions = vec![];
    for (i, &(n, l, q)) in atom.occupations.iter().enumerate() {
        let valence = q > 0.
            && !virtual_shells.iter().any(|s| s.1 == l)
            && !atom
                .occupations
                .iter()
                .any(|s| s.1 == l && s.0 > n && s.2 > 0.);
        // The scalar-relativistic shells are the atom's own (its radial equation carries the mass
        // and Darwin terms); the others are bound states of the confined effective potential.
        let (u, energy) = if relativity == Treatment::None {
            radial_state(ctx, r, potential.as_slice(), l, n, onset + width)?
        } else {
            let mut u = ctx.allocate::<f64>(points)?;
            u.as_mut_slice()
                .copy_from_slice(atom.orbitals[i].as_slice());
            (u, atom.eigenvalues[i])
        };
        functions.push(Function {
            l,
            u,
            energy,
            minimal: true,
            valence,
            wall: None,
        });
    }
    // The guards against a spurious reference shell: a shell must be normalizable, carry the node
    // count its label says, and (scalar-relativistic) keep the mass factor positive on the grid.
    let alpha2 = 1. / (137.035999084_f64 * 137.035999084);
    for (i, &(n, l, _)) in atom.occupations.iter().enumerate() {
        let f = &functions[i];
        let u = f.u.as_slice();
        let norm2 = trap(u.iter().map(|v| v * v), points, h);
        let peak = u.iter().fold(0f64, |a, v| a.max(v.abs()));
        let mut nodes = 0;
        let mut sign = 0.;
        for (v, &radius) in u.iter().zip(r) {
            if radius < end && v.abs() > 1e-6 * peak {
                if sign * v < 0. {
                    nodes += 1;
                }
                sign = v.signum();
            }
        }
        let mass = (0..points)
            .map(|k| 1. + (f.energy - atom.effective.as_slice()[k] - capped[k]) * alpha2 / 2.)
            .fold(f64::INFINITY, f64::min);
        if !(norm2 > 1e-6) || nodes != n - l - 1 || (relativity != Treatment::None && mass <= 0.) {
            return Err(invalid(format!(
                "the NAO reference shell {n}{} of element {z} is spurious (energy {:e} Ha, norm^2 {:e}, {nodes} nodes, smallest mass factor {mass:e}): the wall or the element is outside what the reference atom supports",
                ["s", "p", "d", "f", "g"].get(l).copied().unwrap_or("?"),
                f.energy,
                norm2
            )));
        }
    }
    for &(n, l) in &virtual_shells {
        let (u, energy) = radial_state(ctx, r, potential.as_slice(), l, n, onset + width)?;
        functions.push(Function {
            l,
            u,
            energy,
            minimal: true,
            valence: true,
            wall: None,
        });
    }
    let outer = atom
        .occupations
        .iter()
        .map(|s| s.0)
        .max()
        .ok_or_else(|| invalid("empty atomic occupations"))?;
    let mut valence = BTreeMap::new();
    for (i, &(n, l, _)) in atom.occupations.iter().enumerate() {
        if n == outer || (l == 2 && n + 1 == outer) || (l == 3 && n + 2 == outer) {
            let u = atom.orbitals[i].as_slice();
            let radius = trap(u.iter().zip(r).map(|(u, r)| u * u * r), points, h)
                / trap(u.iter().map(|u| u * u), points, h);
            valence.insert(l, (n, radius));
        }
    }
    let l_max = *valence
        .keys()
        .last()
        .ok_or_else(|| invalid("empty valence shells"))?;
    let outer_radius = valence.values().map(|s| s.1).fold(0f64, f64::max);
    let mut extras = vec![];
    if n_polarization >= 1 {
        extras.push((l_max + 2, l_max + 1, outer_radius));
        // The outermost shell needs its own polarization function. When an inner shell of a
        // higher angular momentum is valence (the d shell of a transition metal or of a post-
        // transition element), the function above `l_max` is not it: Br2 without this d shell
        // is 0.1 A too long and the transition metals have no p function at all.
        let l_outer = atom
            .occupations
            .iter()
            .filter(|s| s.0 == outer)
            .map(|s| s.1)
            .max()
            .unwrap_or(l_max);
        let outer_polarization = spec
            .get("outer_polarization")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if l_outer < l_max && outer_polarization {
            extras.push((l_outer + 2, l_outer + 1, outer_radius));
        }
    }
    // The extra zetas of every valence channel, as hydrogenic functions sized from the shell's
    // own radius: the second at twice that radius, the third a tight one at 0.6 of it, the
    // fourth at 1.4 times it (the gap between the valence function and the second zeta).
    // The second polarization shell is one angular momentum higher, at the valence radius.
    // Both were chosen by the energy of N2 and NaCl among the alternatives measured (a fourth
    // zeta at 0.4, 3 or 4 times the radius; a second l_max+1 shell at 0.6, 0.8 or 1.5 times it).
    if n_zeta >= 2 {
        for (&l, &(n, radius)) in &valence {
            extras.push((n + 1, l, 2. * radius));
        }
    }
    if n_zeta >= 3 {
        for (&l, &(n, radius)) in &valence {
            extras.push((n, l, 0.6 * radius));
        }
    }
    if n_zeta >= 4 {
        for (&l, &(n, radius)) in &valence {
            extras.push((n, l, 1.4 * radius));
        }
    }
    if n_polarization >= 2 {
        extras.push((l_max + 3, l_max + 2, outer_radius));
    }
    for (n, l, radius) in extras {
        let charge = (3. * (n * n) as f64 - (l * (l + 1)) as f64) / (2. * radius);
        functions.push(hydrogenic(
            ctx,
            r,
            (n, l, charge),
            (onset, width, scale),
            tail,
        )?);
    }
    // Diffuse shells for anions: nodeless hydrogenic s, p and `l_max` functions at growing
    // multiples of the outermost valence radius, each in a wall of its own that starts at five
    // times its radius (as far out as the radial grid allows) so that the tail is not cut.
    // At most two shells: the energy of F-, Cl- and H- is converged with the second (below 1 mHa
    // from the first to the second), and a third only describes free-electron states of an anion
    // the local and gradient approximations leave unbound, whose SCF does not converge.
    for k in 1..=diffuse {
        let radius = outer_radius * 3. * 1.8f64.powi(k as i32 - 1);
        let wall_onset = (5. * radius).min(r_max - width - 0.5).max(onset);
        let mut ls = vec![0, 1];
        if l_max > 1 {
            ls.push(l_max);
        }
        for l in ls {
            let n = l + 1;
            let charge = (3. * (n * n) as f64 - (l * (l + 1)) as f64) / (2. * radius);
            let mut f = hydrogenic(ctx, r, (n, l, charge), (wall_onset, width, scale), tail)?;
            f.wall = Some((wall_onset + width, width));
            functions.push(f);
        }
    }
    if let Some(extra) = spec.get("extra").filter(|v| !v.is_null()) {
        for item in extra
            .as_array()
            .ok_or_else(|| invalid("NAO extra must be triples"))?
        {
            let values = item
                .as_array()
                .filter(|v| v.len() == 3)
                .ok_or_else(|| invalid("NAO extra must be triples"))?;
            let n = values[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("invalid extra principal number"))?;
            let l = values[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("invalid extra angular number"))?;
            let charge = values[2]
                .as_f64()
                .ok_or_else(|| invalid("invalid extra charge"))?;
            functions.push(hydrogenic(
                ctx,
                r,
                (n, l, charge),
                (onset, width, scale),
                tail,
            )?);
        }
    }
    // The confined solution reaches the wall as a power of the distance to it, so its tabulated
    // tail would end with a kink (a jump in the slope): it is multiplied by
    // a quintic smooth step before the functions are orthonormalized, so that every
    // matrix element is a smooth function of the atoms' positions as a grid point crosses the wall.
    let window_start = end - 0.5 * width.min(end);
    for f in functions.iter_mut() {
        let (f_end, f_width) = f.wall.unwrap_or((end, width));
        let f_start = f_end - 0.5 * f_width.min(f_end);
        for (u, r) in f.u.as_mut_slice().iter_mut().zip(r) {
            *u *= fade(*r, f_start, f_end);
        }
    }
    functions.sort_by_key(|f| {
        (
            !f.minimal,
            if f.minimal {
                0
            } else {
                f.u.as_slice()
                    .iter()
                    .rposition(|v| v.abs() > 1e-6)
                    .map_or(0, |i| i + 1)
            },
        )
    });
    let mut accepted: Vec<Function> = vec![];
    for mut f in functions {
        let mut dropped = false;
        for pass in 0..3 {
            for g in accepted.iter().filter(|g| g.l == f.l) {
                let overlap = trap(
                    g.u.as_slice()
                        .iter()
                        .zip(f.u.as_slice())
                        .map(|(a, b)| a * b),
                    points,
                    h,
                );
                for (u, g) in f.u.as_mut_slice().iter_mut().zip(g.u.as_slice()) {
                    *u -= overlap * g;
                }
            }
            let norm2 = trap(f.u.as_slice().iter().map(|v| v * v), points, h);
            if pass == 0 && norm2 < tolerance {
                if f.minimal {
                    return Err(invalid("minimal NAO function is linearly dependent"));
                }
                dropped = true;
                break;
            }
            if !norm2.is_finite() || norm2 <= 0. {
                return Err(invalid("invalid NAO residual norm"));
            }
            for value in f.u.as_mut_slice() {
                *value /= norm2.sqrt();
            }
        }
        if !dropped {
            if let Some((pivot, _)) =
                f.u.as_slice()
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            {
                if f.u.as_slice()[pivot] < 0. {
                    for value in f.u.as_mut_slice() {
                        *value = -*value;
                    }
                }
            }
            accepted.push(f);
        }
    }
    let keep = r.partition_point(|&r| r < end);
    if keep < 2 {
        return Err(invalid("NAO wall has too few grid points"));
    }
    let mut tables = vec![];
    for f in accepted {
        let f_end = f.wall.map_or(end, |w| w.0);
        let keep = r.partition_point(|&r| r < f_end);
        let mut values = ctx.allocate::<f64>(keep + 2)?;
        for (i, r) in r.iter().enumerate().take(keep) {
            values.as_mut_slice()[i + 1] = f.u.as_slice()[i] / r;
        }
        if f.l == 0 {
            // The value at the nucleus: the cubic through the first four nodes. A core `s`
            // function is `exp(-Z r)`-shaped, so the straight line through two nodes is off by
            // `(Z h)^2 / 2` there and the spline of the whole function inherits it.
            let v = values.as_slice();
            let at_nucleus = 4. * v[1] - 6. * v[2] + 4. * v[3] - v[4];
            values.as_mut_slice()[0] = at_nucleus;
        }
        let table = Table::with_radius(ctx, h, values, f.energy, f.l, f_end)?;
        let table = if f.valence {
            table.into_valence()
        } else {
            table
        };
        tables.push((f.l, Arc::new(table)));
    }
    let potential = (relativity != Treatment::None).then(|| {
        let values: Vec<f64> = (0..keep)
            .map(|i| {
                let radius = (i + 1) as f64 * h;
                radius * atom.effective.as_slice()[i] * fade(radius, window_start, end)
            })
            .collect();
        AtomPotential::new(h, z as f64, &values, end)
    });
    Ok((tables, potential))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reference_functional_follows_the_functional_of_the_calculation() {
        let spec = json!({"name": "NAO", "relativity": "none"});
        let of =
            |s: &Value, xc: &str| with_reference_functional(s, xc)["reference_functional"].clone();
        assert_eq!(of(&spec, "PBE"), "pbe");
        assert_eq!(of(&spec, "lda"), "lda");
        assert_eq!(
            of(&json!({"name": "NAO", "relativity": "scalar"}), "pbe"),
            "pbe"
        );
        let set = json!({"name": "NAO", "reference_functional": "lda"});
        assert_eq!(of(&set, "pbe"), "lda");
        let each = json!({"name": "per_element", "elements": {"H": spec}});
        assert_eq!(
            with_reference_functional(&each, "pbe")["elements"]["H"]["reference_functional"],
            "pbe"
        );
        let other = json!({"name": "gaussian"});
        assert_eq!(with_reference_functional(&other, "pbe"), other);
    }

    #[test]
    fn wedge_is_a_kohn_sham_nao_switch() {
        let spec = json!({"name": "NAO"});
        assert!(wedge_requested("dft", &spec, None, true));
        assert!(!wedge_requested("dft", &spec, None, false));
        assert!(wedge_requested("dft", &spec, Some(true), false));
        assert!(!wedge_requested("rhf", &spec, None, true));
        assert!(!wedge_requested(
            "dft",
            &json!({"name": "gaussian"}),
            None,
            true
        ));
        let out = molecular_spec(&spec, Some("{}"), true);
        assert_eq!(out["oriented_grid"], true);
        assert_eq!(out["hubbard"], "{}");
    }
}
