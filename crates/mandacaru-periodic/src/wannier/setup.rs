//! The Wannier calculation of a converged crystal: the request (mesh, trials, bands, windows),
//! the mesh frames made from the crystal's own setup (`bloch_mesh`), the localization of every
//! spin channel and its result. Everything numerical is native; the request carries what the
//! user chose. The localization reads the setup's own geometry; the only structure in a request
//! is the user's (`atoms`, in Angstrom), which a named `guess` reads to place its trials.
use super::{
    interpolation, invalid,
    model::{self, Channel, Windows},
    populations::{AtomPartition, PopulationScheme},
    sampling::{self, Trial},
    Localization, Options,
};
use crate::{
    berry::hall::Hall,
    bloch_mesh::{check_isolated, MeshIndex, Sampler},
    real::PeriodicReal,
    setup::PeriodicSetup,
    Crystal, PeriodicResult,
};
use mandacaru_math::{product, Reservation, Result, C64};
use serde_json::Value;
use std::sync::Arc;

/// The Wannier calculation of a converged crystal in the scalar `R` of the crystal: a float32
/// crystal is localized, screened and downfolded in float32 ([`Crystal::converted`] makes the
/// float32 crystal of a float64 container that holds float32 values).
pub struct Wannier<R: PeriodicReal = f64> {
    pub crystal: Arc<Crystal<R>>,
    pub state: Arc<PeriodicResult<R>>,
    pub size: [usize; 3],
    pub bands: Vec<usize>,
    pub trials: Vec<Trial>,
    pub channels: Vec<Channel<R>>,
    pub localization: Localization,
    /// The periodic setup the crystal was built from, which makes states at any k-point (the
    /// mesh frames, and the long-wavelength limit of the screening).
    pub setup: Arc<PeriodicSetup>,
    _memory: Reservation,
}

/// The keys a Wannier request may carry; any other key raises. `guess` and `atoms` (the
/// structure a named guess reads) resolve to `trials` (`guess_trials`); the centers and PAW
/// channels of the localization are the setup's.
const REQUEST_KEYS: [&str; 11] = [
    "size",
    "trials",
    "guess",
    "atoms",
    "n_functions",
    "windows",
    "bands",
    "localization",
    "populations",
    "exponent",
    "spin_channels",
];

/// The keys a `spin_channels` entry may carry: the choices that differ between the spin channels
/// of a collinear crystal (each channel has its own occupied bands, starting functions and windows).
const CHANNEL_KEYS: [&str; 6] = [
    "trials",
    "guess",
    "atoms",
    "n_functions",
    "windows",
    "bands",
];

/// What one spin channel's localization is asked for: its starting functions, its windows and the
/// bands it localizes.
struct ChannelRequest {
    trials: Vec<Trial>,
    windows: Option<Windows>,
    bands: Vec<usize>,
}
fn real(value: &Value) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid("Wannier inputs must contain finite numbers"))
}
fn vector(value: &Value) -> Result<[f64; 3]> {
    let values = value
        .as_array()
        .filter(|v| v.len() == 3)
        .ok_or_else(|| invalid("Wannier positions need three Cartesian components in Bohr"))?;
    Ok([real(&values[0])?, real(&values[1])?, real(&values[2])?])
}
fn pair(value: &Value) -> Result<[f64; 2]> {
    let values = value
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or_else(|| invalid("Wannier windows need two energies in Hartree"))?;
    Ok([real(&values[0])?, real(&values[1])?])
}
fn integer(value: &Value) -> Result<usize> {
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("Wannier dimensions and indices must be nonnegative integers"))
}

type AngularParts = Vec<(String, Vec<(usize, i32, f64)>)>;
fn named(name: &str) -> Result<AngularParts> {
    let orbitals = [
        ("s", 0, 0),
        ("py", 1, -1),
        ("pz", 1, 0),
        ("px", 1, 1),
        ("dxy", 2, -2),
        ("dyz", 2, -1),
        ("dz2", 2, 0),
        ("dxz", 2, 1),
        ("dx2-y2", 2, 2),
    ];
    if let Some((_, l, m)) = orbitals.iter().find(|(n, _, _)| *n == name) {
        return Ok(vec![(name.into(), vec![(*l, *m, 1.)])]);
    }
    if let Some(l) = ["s", "p", "d", "f"].iter().position(|n| *n == name) {
        return Ok((-(l as i32)..=l as i32)
            .map(|m| {
                (
                    orbitals
                        .iter()
                        .find(|(_, a, b)| *a == l && *b == m)
                        .map_or_else(|| format!("{name}:{m}"), |(n, _, _)| n.to_string()),
                    vec![(l, m, 1.)],
                )
            })
            .collect());
    }
    if name == "t2g" || name == "eg" {
        let subset: &[&str] = if name == "t2g" {
            &["dxy", "dyz", "dxz"]
        } else {
            &["dz2", "dx2-y2"]
        };
        return subset
            .iter()
            .map(|n| named(n))
            .collect::<Result<Vec<_>>>()
            .map(|v| v.into_iter().flatten().collect());
    }
    let rows: Vec<[f64; 4]> = match name {
        "sp" => vec![
            [1. / 2f64.sqrt(), 0., 0., 1. / 2f64.sqrt()],
            [1. / 2f64.sqrt(), 0., 0., -1. / 2f64.sqrt()],
        ],
        "sp2" => vec![
            [1. / 3f64.sqrt(), -1. / 6f64.sqrt(), 1. / 2f64.sqrt(), 0.],
            [1. / 3f64.sqrt(), -1. / 6f64.sqrt(), -1. / 2f64.sqrt(), 0.],
            [1. / 3f64.sqrt(), 2. / 6f64.sqrt(), 0., 0.],
        ],
        "sp3" => vec![
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, -0.5, -0.5, 0.5],
        ],
        _ => return Err(invalid(format!("unknown Wannier trial orbital {name}"))),
    };
    Ok(rows
        .into_iter()
        .enumerate()
        .map(|(i, row)| (format!("{name}-{}", i + 1), hybrid(row)))
        .collect())
}
fn hybrid(row: [f64; 4]) -> Vec<(usize, i32, f64)> {
    [(0, 0), (1, 1), (1, -1), (1, 0)]
        .into_iter()
        .zip(row)
        .filter(|(_, c)| *c != 0.)
        .map(|((l, m), c)| (l, m, c))
        .collect()
}
/// The trial records of the `guess=` option (Bohr): `"bonds"` (a trial at the middle of each
/// nearest bond) or `"sp3"` (hybrids pointing to the neighbors) on every atom, the neighbors within
/// 6 Angstrom periodic images included; `{"selectors": [[selector, names], ...]}`, atomic orbitals
/// `names` (one or a list) on the atoms of an element (`selector` a symbol) or of one index; or
/// `{"centers": [[x, y, z], ...]}` (Angstrom), s orbitals at those points. `atoms` (`symbols`,
/// `positions` and `cell` in Angstrom, `pbc`) is the structure a named guess reads.
pub fn guess_trials(guess: &Value, atoms: &Value) -> Result<Value> {
    use mandacaru_math::units::length_factor_to_bohr;
    let to_bohr = length_factor_to_bohr("angstrom")?;
    let bohr = |v: &[f64; 3]| -> [f64; 3] { v.map(|x| x * to_bohr) };
    if let Some(centers) = guess.get("centers") {
        let rows = centers
            .as_array()
            .filter(|rows| {
                rows.iter()
                    .all(|r| r.as_array().is_some_and(|r| r.len() == 3))
            })
            .ok_or_else(|| {
                invalid(
                    "a Wannier guess names bonds, sp3, atomic orbitals or centers of shape (n,3)",
                )
            })?;
        let mut out = vec![];
        for (i, row) in rows.iter().enumerate() {
            out.push(serde_json::json!({
                "center": bohr(&vector(row)?), "orbital": "s", "label": format!("center{i}"),
            }));
        }
        return Ok(Value::Array(out));
    }
    let symbols: Vec<&str> = atoms["symbols"]
        .as_array()
        .ok_or_else(|| invalid("a named Wannier guess needs the atoms' symbols"))?
        .iter()
        .map(|s| s.as_str().ok_or_else(|| invalid("an atom symbol is text")))
        .collect::<Result<_>>()?;
    let positions: Vec<[f64; 3]> = atoms["positions"]
        .as_array()
        .ok_or_else(|| invalid("a named Wannier guess needs the atoms' positions"))?
        .iter()
        .map(vector)
        .collect::<Result<_>>()?;
    if positions.len() != symbols.len() {
        return Err(invalid("one Wannier guess position per atom symbol"));
    }
    if let Some(selectors) = guess.get("selectors").and_then(Value::as_array) {
        let mut out = vec![];
        for pair in selectors {
            let (selector, names) = (&pair[0], &pair[1]);
            let names: Vec<&Value> = match names.as_array() {
                Some(list) => list.iter().collect(),
                None => vec![names],
            };
            let sites: Vec<usize> = match selector.as_str() {
                Some(symbol) => (0..symbols.len())
                    .filter(|&i| symbols[i] == symbol)
                    .collect(),
                // An index counts from the end when negative, as a Python index does.
                None => {
                    let n = symbols.len() as i64;
                    let i = selector
                        .as_i64()
                        .map(|i| if i < 0 { i + n } else { i })
                        .filter(|i| (0..n).contains(i))
                        .ok_or_else(|| {
                            invalid(format!("no atom {selector} for the Wannier guess"))
                        })?;
                    vec![i as usize]
                }
            };
            if sites.is_empty() {
                // Only a symbol selects no atom (an index is checked above); written as Python's
                // `repr` of the string.
                return Err(invalid(format!(
                    "the Wannier guess names no atoms for '{}'",
                    selector.as_str().unwrap_or_default()
                )));
            }
            for &site in &sites {
                for name in &names {
                    out.push(serde_json::json!({
                        "center": bohr(&positions[site]), "orbital": name,
                        "label": format!("{}{site}", symbols[site]),
                    }));
                }
            }
        }
        return Ok(Value::Array(out));
    }
    let key = match guess.as_str() {
        Some("sp3") => "neighbors",
        Some("bonds") => "bond_neighbors",
        _ => {
            return Err(invalid(
                "a Wannier guess names bonds, sp3, atomic orbitals or centers of shape (n,3)",
            ))
        }
    };
    let cell: [[f64; 3]; 3] = {
        let rows = atoms["cell"]
            .as_array()
            .filter(|r| r.len() == 3)
            .ok_or_else(|| invalid("a Wannier guess needs the cell"))?;
        [vector(&rows[0])?, vector(&rows[1])?, vector(&rows[2])?]
    };
    let pbc: [bool; 3] = {
        let flags = atoms["pbc"]
            .as_array()
            .filter(|f| f.len() == 3)
            .ok_or_else(|| invalid("a Wannier guess needs the periodic axes"))?;
        [0, 1, 2].map(|a| flags[a].as_bool().unwrap_or(false))
    };
    // The neighbors within 6 Angstrom of every atom, periodic images included.
    let neighbors = mandacaru_math::geometry::neighbor_vectors(&cell, pbc, &positions, 6.0)?;
    Ok(Value::Array(
        positions
            .iter()
            .zip(&neighbors)
            .enumerate()
            .map(|(i, (center, near))| {
                let mut record = serde_json::json!({
                    "center": bohr(center), "label": format!("{}{i}", symbols[i]),
                });
                record[key] = near.iter().map(&bohr).collect::<Vec<_>>().into();
                record
            })
            .collect(),
    ))
}

fn trials(value: &Value, cell: nalgebra::Matrix3<f64>) -> Result<Vec<Trial>> {
    let inverse = cell
        .try_inverse()
        .ok_or_else(|| invalid("singular Wannier trial cell"))?;
    let mut out = vec![];
    for raw in value
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| invalid("Wannier setup needs localized trial orbitals"))?
    {
        let center = vector(&raw["center"])?;
        let width = if raw["width"].is_null() {
            1.
        } else {
            real(&raw["width"])?
        };
        let label = raw["label"].as_str().unwrap_or("trial");
        if let Some(neighbors) = raw["bond_neighbors"].as_array() {
            let neighbors = neighbors.iter().map(vector).collect::<Result<Vec<_>>>()?;
            let norm = |v: &[f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nearest = neighbors
                .iter()
                .map(norm)
                .filter(|r| *r > 1e-8)
                .fold(f64::INFINITY, f64::min);
            for direction in neighbors
                .iter()
                .filter(|v| norm(v) <= 1.1 * nearest && norm(v) > 1e-8)
            {
                let midpoint =
                    nalgebra::Vector3::from(center) + 0.5 * nalgebra::Vector3::from(*direction);
                let fractional = (inverse * midpoint).map(|v| v.rem_euclid(1.));
                if out.iter().any(|t: &Trial| {
                    let delta = inverse * nalgebra::Vector3::from(t.center) - fractional;
                    delta.iter().all(|v| (v - v.round()).abs() < 1e-6)
                }) {
                    continue;
                }
                out.push(Trial {
                    center: (cell * fractional).into(),
                    angular: vec![(0, 0, 1.)],
                    width,
                    spin: None,
                    label: format!("bond:{}", out.len() + 1),
                });
            }
            continue;
        }
        if let Some(neighbors) = raw["neighbors"].as_array() {
            let neighbors = neighbors.iter().map(vector).collect::<Result<Vec<_>>>()?;
            let norm = |v: &[f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nearest = neighbors
                .iter()
                .map(norm)
                .filter(|r| *r > 1e-8)
                .fold(f64::INFINITY, f64::min);
            let directions = neighbors
                .iter()
                .filter(|v| norm(v) <= 1.1 * nearest && norm(v) > 1e-8)
                .collect::<Vec<_>>();
            if directions.len() != 4 {
                return Err(invalid(format!(
                    "{label} has {} nearest neighbors; an sp3 set needs four",
                    directions.len()
                )));
            }
            for (bond, direction) in directions.into_iter().enumerate() {
                let r = norm(direction);
                let trial = Trial {
                    center,
                    angular: hybrid([
                        0.5,
                        0.5 * 3f64.sqrt() * direction[0] / r,
                        0.5 * 3f64.sqrt() * direction[1] / r,
                        0.5 * 3f64.sqrt() * direction[2] / r,
                    ]),
                    width,
                    spin: None,
                    label: format!("{label}:sp3-{}", bond + 1),
                };
                trial.validate()?;
                out.push(trial);
            }
            continue;
        }
        let parts = if !raw["direction"].is_null() {
            let direction = vector(&raw["direction"])?;
            let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm <= 1e-12 {
                return Err(invalid("an sp3 trial needs a nonzero bond direction"));
            }
            vec![(
                "sp3".into(),
                hybrid([
                    0.5,
                    0.5 * 3f64.sqrt() * direction[0] / norm,
                    0.5 * 3f64.sqrt() * direction[1] / norm,
                    0.5 * 3f64.sqrt() * direction[2] / norm,
                ]),
            )]
        } else {
            named(
                raw["orbital"]
                    .as_str()
                    .ok_or_else(|| invalid("a Wannier trial needs an orbital name"))?,
            )?
        };
        for (name, angular) in parts {
            let trial = Trial {
                center,
                angular,
                width,
                spin: None,
                label: format!("{label}:{name}"),
            };
            trial.validate()?;
            out.push(trial);
        }
    }
    Ok(out)
}

/// The request of one spin channel: the trial functions (`trials`, or a `guess` resolved to them),
/// the energy windows and the bands, validated against the crystal.
fn channel_request<R: PeriodicReal>(
    raw: &Value,
    crystal: &Crystal<R>,
    cell: nalgebra::Matrix3<f64>,
) -> Result<ChannelRequest> {
    // The `guess=` option resolved here (`guess_trials`), or trial records given directly.
    let resolved = if raw["guess"].is_null() {
        raw["trials"].clone()
    } else {
        guess_trials(&raw["guess"], &raw["atoms"])?
    };
    let mut trials = trials(&resolved, cell)?;
    if crystal.spinor {
        trials = trials
            .into_iter()
            .flat_map(|t| {
                [0, 1].map(|s| Trial {
                    center: t.center,
                    angular: t.angular.clone(),
                    width: t.width,
                    spin: Some(if s == 0 {
                        [C64::new(1., 0.), C64::default()]
                    } else {
                        [C64::default(), C64::new(1., 0.)]
                    }),
                    label: format!("{}:{}", t.label, if s == 0 { "up" } else { "down" }),
                })
            })
            .collect();
    }
    if !raw["n_functions"].is_null() && integer(&raw["n_functions"])? != trials.len() {
        return Err(invalid(
            "give one localized trial per requested Wannier function",
        ));
    }
    let windows = if raw["windows"].is_null() {
        None
    } else {
        Some(Windows {
            outer: pair(&raw["windows"]["outer"])?,
            frozen: if raw["windows"]["frozen"].is_null() {
                None
            } else {
                Some(pair(&raw["windows"]["frozen"])?)
            },
        })
    };
    let bands = if let Some(bands) = raw["bands"].as_array() {
        bands.iter().map(integer).collect::<Result<Vec<_>>>()?
    } else {
        (0..if windows.is_some() {
            crystal.bands()
        } else {
            trials.len()
        })
            .collect()
    };
    if bands.is_empty()
        || bands.len() < trials.len()
        || bands.iter().any(|b| *b >= crystal.bands())
        || bands
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != bands.len()
    {
        return Err(invalid(
            "Wannier bands must be unique valid indices spanning the trial space",
        ));
    }
    Ok(ChannelRequest {
        trials,
        windows,
        bands,
    })
}

impl<R: PeriodicReal> Wannier<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    /// Localize the Bloch states of a converged crystal as `source` (JSON: `size`, `trials`,
    /// optional `n_functions`, `windows` in Hartree on the eigenvalue scale, `bands`) asks. The
    /// frames of the full Gamma-anchored mesh are made from `setup`; the PAW one-center geometry
    /// is the setup's. Without windows the bands must form a group isolated from every other band
    /// at every mesh point. A spinor crystal without time reversal is refused when its subspace
    /// carries a Chern number ([`super::chern_guard`]).
    pub fn build(
        crystal: Arc<Crystal<R>>,
        state: Arc<PeriodicResult<R>>,
        setup: Arc<PeriodicSetup>,
        source: &str,
        options: &Options,
    ) -> Result<Self> {
        if crystal.precision != R::PRECISION {
            return Err(invalid(format!(
                "a {} crystal is localized in {}: convert it first (`Crystal::converted`)",
                crystal.precision.name(),
                crystal.precision.name()
            )));
        }
        let ctx = crystal.context.clone();
        ctx.run(|| Self::build_inner(crystal, state, setup, source, options))
    }
    fn build_inner(
        crystal: Arc<Crystal<R>>,
        state: Arc<PeriodicResult<R>>,
        setup: Arc<PeriodicSetup>,
        source: &str,
        options: &Options,
    ) -> Result<Self> {
        let ctx = &crystal.context;
        let memory = ctx.reserve(product(&[source.len(), 32])?)?;
        let raw: Value = serde_json::from_str(source).map_err(|e| invalid(e.to_string()))?;
        let object = raw
            .as_object()
            .ok_or_else(|| invalid("a Wannier request is a JSON object"))?;
        if let Some(key) = object.keys().find(|k| !REQUEST_KEYS.contains(&k.as_str())) {
            return Err(invalid(format!(
                "unknown Wannier request key {key:?}; the keys are {REQUEST_KEYS:?} (the \
                 localization's atom centers and PAW channels are the crystal setup's)"
            )));
        }
        let values = raw["size"]
            .as_array()
            .filter(|v| v.len() == 3)
            .ok_or_else(|| invalid("Wannier mesh needs three dimensions"))?;
        let size = [
            integer(&values[0])?,
            integer(&values[1])?,
            integer(&values[2])?,
        ];
        let mesh = MeshIndex::new(size, [0.; 3])?;
        // One request for every spin channel, or one per channel under `spin_channels`.
        let cell = sampling::lattice(&crystal.grid);
        let mut requests = match raw["spin_channels"].as_array() {
            None if raw["spin_channels"].is_null() => (0..crystal.spins)
                .map(|_| channel_request(&raw, &crystal, cell))
                .collect::<Result<Vec<_>>>()?,
            Some(list) if list.len() == crystal.spins => list
                .iter()
                .map(|one| {
                    if let Some(key) = one
                        .as_object()
                        .ok_or_else(|| invalid("each spin channel request is a JSON object"))?
                        .keys()
                        .find(|k| !CHANNEL_KEYS.contains(&k.as_str()))
                    {
                        return Err(invalid(format!(
                            "unknown spin channel key {key:?}; the keys are {CHANNEL_KEYS:?}"
                        )));
                    }
                    channel_request(one, &crystal, cell)
                })
                .collect::<Result<Vec<_>>>()?,
            _ => {
                return Err(invalid(format!(
                    "spin_channels needs one request for each of the crystal's {} spin channels",
                    crystal.spins
                )))
            }
        };
        let scheme_str = raw["populations"].as_str().unwrap_or("mulliken");
        if !raw["populations"].is_null() && raw["populations"].as_str().is_none() {
            return Err(invalid("populations scheme must be a string"));
        }
        let scheme = PopulationScheme::parse(scheme_str)?;
        let exponent = if raw["exponent"].is_null() {
            2usize
        } else {
            integer(&raw["exponent"])?
        };
        if ![2, 4].contains(&exponent) {
            return Err(invalid(format!(
                "Pipek-Mezey exponent must be 2 or 4; got {exponent}"
            )));
        }
        let loc_mode = match raw["localization"].as_str() {
            None if raw["localization"].is_null() => options.localization,
            Some("spread") => Localization::Spread,
            Some("populations") => Localization::Populations { scheme, exponent },
            Some(other) => {
                return Err(invalid(format!(
                    "Wannier localization must be 'spread' or 'populations'; got {other:?}"
                )));
            }
            None => return Err(invalid("Wannier localization must be a string")),
        };
        let channel_options = Options {
            localization: loc_mode,
            ..*options
        };

        let channels: Vec<Channel<R>> = {
            {
                let sampler = Sampler::new(&crystal, &state, &setup)?;
                let sorted: Vec<Vec<usize>> = requests
                    .iter()
                    .map(|r| {
                        let mut sorted = r.bands.clone();
                        sorted.sort_unstable();
                        sorted
                    })
                    .collect();
                let wanted: Vec<Vec<usize>> = requests.iter().map(|r| r.bands.clone()).collect();
                let need_overlap = matches!(loc_mode, Localization::Populations { .. });
                let mut frames: Vec<Vec<_>> = (0..crystal.spins).map(|_| Vec::new()).collect();
                let mut ao_metrics = Vec::new();
                sampler.visit_points(
                &mesh,
                &wanted,
                |s, frame, kp| {
                    if requests[s].windows.is_none() {
                        // A windowless group must be a smooth subspace: one that touches an outside band
                        // localizes without an error into a gauge that is not smooth.
                        check_isolated(
                            &frame,
                            s,
                            &sorted[s],
                            "so its Wannier functions are not defined without disentanglement: give \
                         windows= (an outer and a frozen energy window)",
                        )?;
                    }
                    if need_overlap && s == 0 {
                        ao_metrics.push((kp.overlap.clone(), kp.lowdin.clone()));
                    }
                    frames[s].push(frame);
                    Ok(())
                },
            )?;
                let partition = if need_overlap {
                    Some(AtomPartition::from_setup(&setup)?)
                } else {
                    None
                };
                let pop_arg = partition.as_ref().map(|p| (p, ao_metrics.as_slice()));

                // Only a Hamiltonian without time-reversal symmetry (a spinor crystal with a moment) can
                // give a subspace a Chern number; every collinear or time-reversal-invariant channel has
                // C = 0 by symmetry.
                let guard = crystal.spinor && !setup.time_reversal;
                frames
                    .into_iter()
                    .enumerate()
                    .map(|(s, frames)| {
                        model::localize_channel(
                            sampler.crystal,
                            sampler.state,
                            frames,
                            model::Localization {
                                size,
                                augmentation: sampler.augmentation(),
                                trials: &requests[s].trials,
                                windows: requests[s].windows.as_ref(),
                                reciprocal: sampler.reciprocal,
                                chern_guard: guard,
                                populations: pop_arg,
                            },
                            &channel_options,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?
            }
        };
        // The first channel's bands and trials stand for the crystal (every channel's, unless
        // `spin_channels` gave each its own).
        let first = requests.swap_remove(0);
        Ok(Self {
            crystal,
            state,
            size,
            bands: first.bands,
            trials: first.trials,
            channels,
            localization: loc_mode,
            setup,
            _memory: memory,
        })
    }

    /// Interpolate the anomalous Hall conductivity onto `size` via Wannier interpolation (`W4`).
    pub fn anomalous_hall(&self, size: [usize; 3], refine: bool) -> Result<Hall> {
        let models: Vec<&interpolation::Model> =
            self.channels.iter().map(|c| &c.interpolation).collect();
        let total_subspace_e: f64 = self.channels.iter().map(|c| c.subspace_electrons).sum();
        let electrons = self.crystal.electrons.report();
        let target_electrons =
            if self.bands.first() == Some(&0) && (total_subspace_e - electrons).abs() < 1e-2 {
                electrons
            } else {
                total_subspace_e
            };
        interpolation::anomalous_hall(
            &self.crystal.context,
            &models,
            size,
            interpolation::HallOccupation {
                target_electrons,
                fermi_scf: self.state.fermi.report(),
                smearing: self.state.options.smearing,
                width: self.state.options.width,
                degeneracy: self.crystal.degeneracy(),
            },
            refine,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn to_bohr() -> f64 {
        mandacaru_math::units::length_factor_to_bohr("angstrom").unwrap()
    }

    /// H2 at 0.74 Angstrom in a large box, not periodic.
    fn h2() -> Value {
        json!({"symbols": ["H", "H"], "positions": [[0., 0., 0.], [0., 0., 0.74]],
               "cell": [[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]], "pbc": [false, false, false]})
    }

    #[test]
    fn centers_are_s_trials_in_bohr() {
        let out = guess_trials(&json!({"centers": [[1., 0., 0.]]}), &Value::Null).unwrap();
        assert_eq!(out[0]["center"][0].as_f64().unwrap(), to_bohr());
        assert_eq!(out[0]["orbital"], "s");
        assert_eq!(out[0]["label"], "center0");
        let e = guess_trials(&json!({"centers": [[1., 0.]]}), &Value::Null).unwrap_err();
        assert!(e.to_string().contains("centers of shape (n,3)"), "{e}");
    }

    #[test]
    fn selectors_name_every_atom_of_an_element_or_one_index() {
        let out = guess_trials(&json!({"selectors": [["H", "s"]]}), &h2()).unwrap();
        let labels: Vec<_> = out
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["label"].clone())
            .collect();
        assert_eq!(labels, [json!("H0"), json!("H1")]);
        let out = guess_trials(&json!({"selectors": [[1, ["s", "p"]]]}), &h2()).unwrap();
        assert_eq!(out.as_array().unwrap().len(), 2);
        assert_eq!(out[0]["center"][2].as_f64().unwrap(), 0.74 * to_bohr());
        // A negative index counts from the end; one past either end names no atom.
        let out = guess_trials(&json!({"selectors": [[-1, "s"]]}), &h2()).unwrap();
        assert_eq!(out[0]["label"], "H1");
        assert!(guess_trials(&json!({"selectors": [[2, "s"]]}), &h2()).is_err());
        assert!(guess_trials(&json!({"selectors": [[-3, "s"]]}), &h2()).is_err());
        let e = guess_trials(&json!({"selectors": [["C", "s"]]}), &h2()).unwrap_err();
        assert_eq!(e.to_string(), "the Wannier guess names no atoms for 'C'");
    }

    #[test]
    fn a_bond_guess_carries_each_atoms_neighbors() {
        let out = guess_trials(&json!("bonds"), &h2()).unwrap();
        // Each H sees the other at 0.74 Angstrom, opposite directions.
        let near = |i: usize| out[i]["bond_neighbors"][0][2].as_f64().unwrap();
        assert_eq!(near(0), 0.74 * to_bohr());
        assert_eq!(near(1), -0.74 * to_bohr());
        let out = guess_trials(&json!("sp3"), &h2()).unwrap();
        assert!(out[0]["neighbors"].is_array());
        assert!(guess_trials(&json!("orbitals"), &h2()).is_err());
    }
}
