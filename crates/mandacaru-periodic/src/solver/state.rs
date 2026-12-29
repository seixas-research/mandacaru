//! The converged state of a crystal's self-consistent field as a file: what a later run reads to
//! use the SCF's result (bands off the mesh, projected densities of states, quasiparticle
//! energies, spectra) without running the SCF again.
//!
//! **What is saved.** Everything the readers of a converged crystal take from its
//! [`PeriodicResult`]: the density and moments, the potentials of the last diagonalization (a
//! band structure off the mesh rebuilds the Hamiltonian from them), the eigenvalues, occupations
//! and eigenvectors of every `(spin, k-point)`, the density matrices (an exact-exchange operator
//! and several reports read them), a meta-GGA's kinetic-energy density and potential, the
//! iteration record, the energies and the solvation terms; and the k-points (fractional position
//! and weight) of the mesh the numbers belong to. The crystal itself (the setup, the PAW
//! projectors, the grid tables) is not in the file: the caller rebuilds it, and the file's
//! identity says which crystal that must be. A crystal with DFT+U or an external field does not
//! save a state yet (the shell occupations and the field's grid are not in the file), and a
//! crystal split across ranks saves none (a rank holds its own points): each raises by name.
//!
//! **Identity.** The file is refused unless the crystal it is read for has the same system (the
//! grid, every k-point, the electron count and the starting state), the same method (functional
//! and precision), the same PAW datasets (the SHA-256 of every dataset file the setup was built
//! from, or "unrecorded" for a crystal built from no files), and the same physical options
//! (smearing and its width, the exchange-divergence treatment, a fixed electron count). The
//! options that only steer the iteration (mixing, tolerances, the iteration limit) are not in it.
//!
//! **Precision.** A float32 crystal's state arrays are float32 in memory and four-byte numbers in
//! the file; reading it gives back the very values. The energies, the k-points and the iteration
//! record are written as the bit patterns of float64 numbers (each value of a float32 run is
//! exactly a float32).
//!
//! **Reading.** The reader streams the file through its checksum first, compares the size of
//! every section with what the crystal says it must be before reserving anything, and reserves
//! each section from the context before it allocates it.
use super::super::irreps::{PointBlocking, WholeReason};
use super::checkpoint::{datasets_digest, physical_options, system_digest};
use super::*;
use mandacaru_math::checkpoint::{write_as, Reader};
use mandacaru_math::sha256::sha256;
use std::path::Path;

/// The kind of file.
const KIND: &str = "crystal-state";
/// Numbers of the iteration record.
const RECORD: usize = 10;
/// Numbers of the scalar section.
const SCALARS: usize = 11;
/// Numbers of the solvation section.
const SOLVATION: usize = 9;
/// Bits of the flag word.
const CONVERGED: u64 = 1;
const SPIN_ORBIT: u64 = 2;
const KINETIC: u64 = 4;
const SOLVATED: u64 = 8;
const KINETIC_POTENTIAL: u64 = 16;
/// The file holds the sphere record (`sphere_*`), written whether or not the run had spheres.
const SPHERE_RECORD: u64 = 32;
/// The sections of the sphere record.
const SPHERE_SECTIONS: usize = 5;

fn identity<R: PeriodicReal>(c: &Crystal<R>, options: &Options) -> [(String, String); 4] {
    [
        ("system".to_string(), system_digest(c)),
        (
            "method".to_string(),
            format!("{} at {}", c.functional, c.precision.name()),
        ),
        (
            "options".to_string(),
            sha256(physical_options(options).as_bytes()),
        ),
        ("datasets".to_string(), datasets_digest(c)),
    ]
}

fn refuse(what: &str) -> Error {
    Error::Unsupported(format!(
        "{what}: a converged state is saved only for a crystal on one process with no DFT+U and no \
         external field"
    ))
}

/// The bits of numbers kept exactly in a file of either precision (the k-points, the scalars and
/// the records are float64 values whatever the file's word, so they travel as integers).
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The exact numbers of the section `name`, the copy reserved from `ctx` beside the integers it
/// is made from.
fn exact(ctx: &mandacaru_math::Context, reader: &mut Reader, name: &str) -> Result<Vec<f64>> {
    let section = reader.get_indices(name)?;
    let _copy = ctx.reserve(product(&[section.len(), 8])?)?;
    Ok(section.iter().map(|&b| f64::from_bits(b)).collect())
}

/// How each k-point was diagonalized in the last iteration, as integers: the count, then per point
/// a tag, one number (the bits of a float64, or an order) and the length and bytes of a message.
/// The file keeps the record the SCF made (including a coupling it found in the last iteration)
/// rather than a rebuild of the blocks, which would cost the irrep projectors' memory again.
fn encode_blocking(blocking: &[PointBlocking]) -> Vec<u64> {
    let mut out = vec![blocking.len() as u64];
    for point in blocking {
        let (tag, number, message): (u64, u64, &str) = match point {
            PointBlocking::Blocked => (0, 0, ""),
            PointBlocking::Whole(reason) => match reason {
                WholeReason::Off => (1, 0, ""),
                WholeReason::NoOperations => (2, 0, ""),
                WholeReason::Hybrid => (3, 0, ""),
                WholeReason::LittleGroupIdentity => (4, 0, ""),
                WholeReason::LittleGroupTooLarge { order } => (5, *order as u64, ""),
                WholeReason::OverlapNotInvariant { residual } => (6, residual.to_bits(), ""),
                WholeReason::BareOperatorCoupled { coupling } => (7, coupling.to_bits(), ""),
                WholeReason::Refused(message) => (8, 0, message.as_str()),
                WholeReason::Budget => (9, 0, ""),
                WholeReason::HamiltonianCoupled { coupling } => (10, coupling.to_bits(), ""),
                WholeReason::OtherRank => (11, 0, ""),
            },
        };
        out.extend([tag, number, message.len() as u64]);
        out.extend(message.bytes().map(u64::from));
    }
    out
}

/// The record [`encode_blocking`] wrote; a tag, a count or a message that the words cannot hold
/// is refused.
fn decode_blocking(words: &[u64], shown: &dyn std::fmt::Display) -> Result<Vec<PointBlocking>> {
    let bad = || {
        invalid(format!(
            "{shown} holds a damaged record of the irrep blocks"
        ))
    };
    let (&count, mut rest) = words.split_first().ok_or_else(bad)?;
    let mut out = Vec::new();
    for _ in 0..count {
        let [tag, number, length, tail @ ..] = rest else {
            return Err(bad());
        };
        let length = usize::try_from(*length).map_err(|_| bad())?;
        if length > tail.len() {
            return Err(bad());
        }
        let (message, after) = tail.split_at(length);
        rest = after;
        let reason = match tag {
            0 => {
                out.push(PointBlocking::Blocked);
                continue;
            }
            1 => WholeReason::Off,
            2 => WholeReason::NoOperations,
            3 => WholeReason::Hybrid,
            4 => WholeReason::LittleGroupIdentity,
            5 => WholeReason::LittleGroupTooLarge {
                order: usize::try_from(*number).map_err(|_| bad())?,
            },
            6 => WholeReason::OverlapNotInvariant {
                residual: f64::from_bits(*number),
            },
            7 => WholeReason::BareOperatorCoupled {
                coupling: f64::from_bits(*number),
            },
            8 => {
                let bytes: Vec<u8> = message
                    .iter()
                    .map(|&b| u8::try_from(b).map_err(|_| bad()))
                    .collect::<Result<_>>()?;
                WholeReason::Refused(String::from_utf8(bytes).map_err(|_| bad())?)
            }
            9 => WholeReason::Budget,
            10 => WholeReason::HamiltonianCoupled {
                coupling: f64::from_bits(*number),
            },
            11 => WholeReason::OtherRank,
            _ => return Err(bad()),
        };
        out.push(PointBlocking::Whole(reason));
    }
    if !rest.is_empty() {
        return Err(bad());
    }
    Ok(out)
}

fn flat_complex<'a, R: PeriodicReal>(values: impl Iterator<Item = &'a Complex<R>>) -> Vec<R> {
    values.flat_map(|z| [z.re, z.im]).collect()
}

fn unflat<R: PeriodicReal>(values: &[R]) -> Vec<Complex<R>> {
    values
        .chunks_exact(2)
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

impl<R: PeriodicReal + mandacaru_math::storage::Sample> Crystal<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// Refuses, before any SCF, a crystal whose converged state the file does not carry: DFT+U
    /// (the shell occupations are not in it), an external electric field (its grid is not) and a
    /// crystal that holds the points of some ranks only.
    pub fn require_state_support(&self) -> Result<()> {
        if self.hubbard.is_some() {
            return Err(refuse("a DFT+U crystal"));
        }
        if self.electric_field.is_some() {
            return Err(refuse("a crystal in an external electric field"));
        }
        self.require_whole("a converged state file")
    }

    /// Writes the converged `result` of this crystal, solved with `options`, to `path`
    /// (atomically). Refuses a crystal or a result the file does not carry.
    pub fn save_state(
        &self,
        result: &PeriodicResult<R>,
        options: &Options,
        path: &Path,
    ) -> Result<()> {
        self.require_state_support()?;
        if result.hubbard.is_some() || result.electric_field.is_some() {
            return Err(refuse("a result with DFT+U or an electric field"));
        }
        let (spins, nk, bands) = (self.spins, self.points.len(), self.bands());
        let tasks = spins * nk;
        if result.eigenvalues.len() != tasks
            || result.occupations.len() != tasks
            || result.coefficients.len() != tasks
        {
            return Err(refuse("a result that holds the points of some ranks only"));
        }
        let ctx = &self.context;
        for stored in &result.coefficients {
            if stored.matrix(ctx)?.nrows() == 0 {
                return Err(refuse("a result that holds the points of some ranks only"));
            }
        }
        let identity = identity(self, options);
        let named: Vec<(&str, &str)> = identity
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect();
        let has_matrices = result.matrices.len() == tasks && tasks > 0;
        let n = self.grid.index.points();
        let flag = |on: bool, bit: u64| u64::from(on) * bit;
        let flags = flag(result.converged, CONVERGED)
            | flag(result.spin_orbit_energy.is_some(), SPIN_ORBIT)
            | flag(result.kinetic_density.is_some(), KINETIC)
            | flag(result.kinetic_potential.is_some(), KINETIC_POTENTIAL)
            | flag(result.solvation.is_some(), SOLVATED)
            | SPHERE_RECORD;
        let shape: Vec<u64> = [
            spins,
            nk,
            bands,
            n,
            self.field_channels(),
            self.channels,
            self.m,
            result.history.len(),
            usize::from(has_matrices),
        ]
        .iter()
        .map(|&v| v as u64)
        .chain([flags])
        .collect();
        let sections = 14 + SPHERE_SECTIONS + (tasks + 1) * (1 + usize::from(has_matrices));
        // The sphere report: the blocks and operators the last spectrum was diagonalized with
        // (the input state), which the output density matrices below do not reproduce.
        let sphere = result.sphere.as_ref();
        let operators = sphere.map_or(&[][..], |s| s.operators.as_slice());
        let dual = sphere
            .and_then(|s| s.dual_operators.as_deref())
            .unwrap_or(&[]);
        let sphere_shape = [
            u64::from(sphere.is_some()),
            operators.len() as u64,
            operators.first().map_or(0, |m| m.nrows()) as u64,
            dual.len() as u64,
        ];
        let sphere_state: Vec<R> =
            flat_complex(sphere.iter().flat_map(|s| s.state.iter().flatten()));
        let sphere_operators: Vec<R> = flat_complex(operators.iter().flat_map(|m| m.iter()));
        let sphere_dual: Vec<R> = flat_complex(dual.iter().flat_map(|m| m.iter()));
        let sphere_energies =
            sphere.map_or_else(Vec::new, |s| vec![s.hartree.report(), s.xc.report()]);
        let kpoints: Vec<f64> = self
            .points
            .iter()
            .flat_map(|p| {
                [
                    p.fractional[0],
                    p.fractional[1],
                    p.fractional[2],
                    p.weight.report(),
                ]
            })
            .collect();
        let scalars = [
            result.energy.report(),
            result.free_energy.report(),
            result.extrapolated_energy.report(),
            result.fermi.report(),
            result.magnetization.report(),
            result.terms[0].report(),
            result.terms[1].report(),
            result.terms[2].report(),
            result.terms[3].report(),
            result.terms[4].report(),
            result.spin_orbit_energy.map_or(0., |e| e.report()),
        ];
        let history: Vec<f64> = result
            .history
            .iter()
            .flat_map(|it| {
                [
                    it.iteration as f64,
                    it.free_energy,
                    f64::from(u8::from(it.delta.is_some())),
                    it.delta.unwrap_or(0.),
                    it.residual,
                    it.moment_residual,
                    it.magnetization,
                    it.kinetic_residual,
                    f64::from(u8::from(it.exchange_residual.is_some())),
                    it.exchange_residual.unwrap_or(0.),
                ]
            })
            .collect();
        let solvation: Vec<f64> = result.solvation.as_ref().map_or_else(Vec::new, |s| {
            vec![
                s.e_electrostatic,
                s.e_cavitation,
                s.e_ionic,
                s.e_total,
                s.diffuse_ionic_charge,
                s.surface_area,
                s.bulk_potential_plateau,
                s.gpe_iterations as f64,
                s.residual,
            ]
        });
        let eigenvalues: Vec<R> = result.eigenvalues.iter().flatten().copied().collect();
        let occupations: Vec<R> = result.occupations.iter().flatten().copied().collect();
        let mut dims = Vec::with_capacity(2 * tasks);
        write_as(path, KIND, &named, self.precision, sections, |file| {
            file.put_indices("shape", &shape)?;
            file.put_indices("kpoints", &bits(&kpoints))?;
            file.put_indices("scalars", &bits(&scalars))?;
            file.put_indices("history", &bits(&history))?;
            file.put_indices("solvation", &bits(&solvation))?;
            file.put_indices("blocking", &encode_blocking(&result.irrep_blocking))?;
            file.put_indices("sphere_shape", &sphere_shape)?;
            file.put_as("sphere_state", &sphere_state)?;
            file.put_as("sphere_operators", &sphere_operators)?;
            file.put_as("sphere_dual", &sphere_dual)?;
            file.put_indices("sphere_energies", &bits(&sphere_energies))?;
            file.put_as("eigenvalues", &eigenvalues)?;
            file.put_as("occupations", &occupations)?;
            file.put_as("density", result.density.as_slice())?;
            file.put_as("potential", result.potential.as_slice())?;
            file.put_as("moments", &flat_complex(result.moments.as_slice().iter()))?;
            file.put_as(
                "moment_potential",
                &flat_complex(result.moment_potential.as_slice().iter()),
            )?;
            for (name, buffer) in [
                ("kinetic_density", &result.kinetic_density),
                ("kinetic_potential", &result.kinetic_potential),
            ] {
                file.put_as(name, buffer.as_ref().map_or(&[][..], |b| b.as_slice()))?;
            }
            for (group, list) in [("c", &result.coefficients), ("d", &result.matrices)] {
                if group == "d" && !has_matrices {
                    continue;
                }
                dims.clear();
                for (i, stored) in list.iter().enumerate() {
                    let matrix = stored.matrix(ctx)?;
                    let _held = ctx.reserve(product(&[matrix.len(), 16])?)?;
                    dims.push(matrix.nrows() as u64);
                    dims.push(matrix.ncols() as u64);
                    file.put_as(&format!("{group}{i}"), &flat_complex(matrix.iter()))?;
                }
                file.put_indices(&format!("{group}dims"), &dims)?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// The sphere report of a file's sphere record, `None` for a run without one. Every section
    /// is checked against the shape this crystal's spheres have before it is read.
    fn read_spheres(
        &self,
        reader: &mut Reader,
    ) -> Result<Option<super::super::sphere_hartree::Report<R>>> {
        let ctx = &self.context;
        let bad = || invalid("the file holds sphere terms of another shape than this crystal's");
        let shape = reader.get_indices("sphere_shape")?;
        let [present, count, rows, dual] = shape[..] else {
            return Err(bad());
        };
        if present == 0 {
            return Ok(None);
        }
        let spheres = self.sphere_hartree()?.ok_or_else(bad)?;
        let blocks = spheres.working().reference_blocks();
        let (count, rows, dual) = (count as usize, rows as usize, dual as usize);
        if count != self.sphere_channels()
            || (rows != self.p && rows != 2 * self.p)
            || (dual != 0 && dual != count)
        {
            return Err(bad());
        }
        let mut complex = |name: &str, len: usize| -> Result<Vec<Complex<R>>> {
            if reader.len(name) != Some(product(&[2, len])?) {
                return Err(bad());
            }
            let values = reader.get_as::<R>(name)?;
            let _pairs = ctx.reserve(product(&[values.len(), 8])?)?;
            Ok(unflat(&values))
        };
        let state = complex("sphere_state", blocks.iter().map(Vec::len).sum())?;
        let mut rest = state.as_slice();
        let state: Vec<Vec<Complex<R>>> = blocks
            .iter()
            .map(|block| {
                let (head, tail) = rest.split_at(block.len());
                rest = tail;
                head.to_vec()
            })
            .collect();
        let size = product(&[rows, rows])?;
        let mut matrices = |name: &str, n: usize| -> Result<Vec<DMatrix<Complex<R>>>> {
            Ok(complex(name, product(&[n, size])?)?
                .chunks_exact(size.max(1))
                .map(|m| DMatrix::from_column_slice(rows, rows, m))
                .collect())
        };
        let operators = matrices("sphere_operators", count)?;
        let dual_operators = matrices("sphere_dual", dual)?;
        let energies = exact(ctx, reader, "sphere_energies")?;
        let [hartree, xc] = energies[..] else {
            return Err(bad());
        };
        Ok(Some(super::super::sphere_hartree::Report {
            state,
            operators,
            dual_operators: (dual != 0).then_some(dual_operators),
            hartree: R::constant(hartree),
            xc: R::constant(xc),
            p: self.p,
        }))
    }

    /// The result saved in `path` for this crystal and these `options`: the SCF is not run. A
    /// file written for another crystal, another PAW dataset, another functional or precision or
    /// other physical options, a damaged or edited file, and a file of another format version are
    /// refused by name; so is a section whose size is not the one this crystal gives it.
    pub fn load_state(&self, options: &Options, path: &Path) -> Result<PeriodicResult<R>> {
        self.require_state_support()?;
        let ctx = &self.context;
        let identity = identity(self, options);
        let named: Vec<(&str, &str)> = identity
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect();
        let shown = path.display();
        // The texts of the identity and of the path, held for the call.
        let _texts = ctx.reserve(
            identity
                .iter()
                .map(|(key, value)| key.len() + value.len() + 2 * std::mem::size_of::<String>())
                .sum::<usize>()
                .saturating_add(shown.to_string().len())
                .saturating_add(named.len() * std::mem::size_of::<(&str, &str)>()),
        )?;
        let mut reader = Reader::open(ctx, path, KIND, &named)?;
        let (spins, nk, bands) = (self.spins, self.points.len(), self.bands());
        let tasks = spins * nk;
        let n = self.grid.index.points();
        let field = self.field_channels() * n;
        let moment = 2 * self.channels;
        let shape = reader.get_indices("shape")?;
        let expected = [
            spins,
            nk,
            bands,
            n,
            self.field_channels(),
            self.channels,
            self.m,
        ];
        if shape.len() != 10
            || shape[..7]
                .iter()
                .zip(expected)
                .any(|(&stored, wanted)| stored != wanted as u64)
        {
            return Err(invalid(format!(
                "{shown} holds a state of another size than this crystal's"
            )));
        }
        let (history_len, has_matrices, flags) = (shape[7] as usize, shape[8] == 1, shape[9]);
        let sizes = |reader: &Reader, name: &str, want: usize| -> Result<()> {
            match reader.len(name) {
                Some(have) if have == want => Ok(()),
                _ => Err(invalid(format!(
                    "{shown} holds the section {name} with another size than this crystal's"
                ))),
            }
        };
        sizes(&reader, "kpoints", 4 * nk)?;
        sizes(&reader, "scalars", SCALARS)?;
        sizes(&reader, "history", product(&[RECORD, history_len])?)?;
        sizes(
            &reader,
            "solvation",
            if flags & SOLVATED != 0 { SOLVATION } else { 0 },
        )?;
        sizes(&reader, "eigenvalues", tasks * bands)?;
        sizes(&reader, "occupations", tasks * bands)?;
        sizes(&reader, "density", field)?;
        sizes(&reader, "potential", field)?;
        sizes(&reader, "moments", moment)?;
        sizes(&reader, "moment_potential", moment)?;
        let kinetic = reader.len("kinetic_density").unwrap_or(usize::MAX);
        if (flags & KINETIC == 0 && kinetic != 0)
            || (flags & KINETIC != 0 && (kinetic == 0 || kinetic % n != 0))
        {
            return Err(invalid(format!(
                "{shown} holds a kinetic-energy density that is no whole number of grid fields"
            )));
        }
        sizes(
            &reader,
            "kinetic_potential",
            if flags & KINETIC_POTENTIAL != 0 {
                kinetic
            } else {
                0
            },
        )?;
        let kpoints = exact(ctx, &mut reader, "kpoints")?;
        for (point, stored) in self.points.iter().zip(kpoints.chunks_exact(4)) {
            let same = (0..3).all(|a| stored[a].to_bits() == point.fractional[a].to_bits())
                && stored[3].to_bits() == point.weight.report().to_bits();
            if !same {
                return Err(invalid(format!(
                    "{shown} holds another k-point mesh than this crystal's"
                )));
            }
        }
        drop(kpoints);
        let scalars = exact(ctx, &mut reader, "scalars")?;
        let history = exact(ctx, &mut reader, "history")?
            .chunks_exact(RECORD)
            .map(|r| Iteration {
                iteration: r[0] as usize,
                free_energy: r[1],
                delta: (r[2] == 1.).then_some(r[3]),
                residual: r[4],
                moment_residual: r[5],
                magnetization: r[6],
                kinetic_residual: r[7],
                exchange_residual: (r[8] == 1.).then_some(r[9]),
            })
            .collect();
        let solvation = if flags & SOLVATED != 0 {
            let s = exact(ctx, &mut reader, "solvation")?;
            Some(super::super::solvation::SolvationState {
                e_electrostatic: s[0],
                e_cavitation: s[1],
                e_ionic: s[2],
                e_total: s[3],
                diffuse_ionic_charge: s[4],
                surface_area: s[5],
                bulk_potential_plateau: s[6],
                gpe_iterations: s[7] as usize,
                residual: s[8],
            })
        } else {
            None
        };
        let table = |reader: &mut Reader, name: &str| -> Result<Vec<Vec<R>>> {
            let flat = reader.get_as::<R>(name)?;
            let _copy = ctx.reserve(product(&[flat.len(), 8])?)?;
            Ok(flat.chunks_exact(bands.max(1)).map(<[R]>::to_vec).collect())
        };
        let eigenvalues = table(&mut reader, "eigenvalues")?;
        let occupations = table(&mut reader, "occupations")?;
        let real = |reader: &mut Reader, name: &str, len: usize| -> Result<Buffer<R>> {
            let values = reader.get_as::<R>(name)?;
            let mut out = ctx.allocate::<R>(len)?;
            out.as_mut_slice().copy_from_slice(&values);
            Ok(out)
        };
        let complex = |reader: &mut Reader, name: &str, len: usize| -> Result<Buffer<Complex<R>>> {
            let values = reader.get_as::<R>(name)?;
            let _pairs = ctx.reserve(product(&[values.len(), 8])?)?;
            let mut out = ctx.allocate::<Complex<R>>(len)?;
            out.as_mut_slice().copy_from_slice(&unflat(&values));
            Ok(out)
        };
        let density = real(&mut reader, "density", field)?;
        let potential = real(&mut reader, "potential", field)?;
        let moments = complex(&mut reader, "moments", self.channels)?;
        let moment_potential = complex(&mut reader, "moment_potential", self.channels)?;
        let kinetic_density = (flags & KINETIC != 0)
            .then(|| real(&mut reader, "kinetic_density", kinetic))
            .transpose()?;
        let kinetic_potential = (flags & KINETIC_POTENTIAL != 0)
            .then(|| real(&mut reader, "kinetic_potential", kinetic))
            .transpose()?;
        let archive = ctx.offloads(product(&[tasks, self.m, self.m, 32])?);
        let stored_list = |reader: &mut Reader, group: &str| -> Result<Vec<StoredMatrix<R>>> {
            let dims = reader.get_indices(&format!("{group}dims"))?;
            if dims.len() != 2 * tasks {
                return Err(invalid(format!(
                    "{shown} holds the matrices {group} with another count than this crystal's"
                )));
            }
            let mut list = Vec::with_capacity(tasks);
            for i in 0..tasks {
                let (rows, columns) = (dims[2 * i] as usize, dims[2 * i + 1] as usize);
                if rows > 2 * self.m || columns > bands || rows == 0 || columns == 0 {
                    return Err(invalid(format!(
                        "{shown} holds a matrix {group}{i} of another shape than this crystal's"
                    )));
                }
                sizes(&*reader, &format!("{group}{i}"), 2 * rows * columns)?;
                let values = reader.get_as::<R>(&format!("{group}{i}"))?;
                // The pairs and the matrix built from them, held beside the section.
                let _pairs = ctx.reserve(product(&[values.len(), 8])?)?;
                let matrix = DMatrix::from_vec(rows, columns, unflat(&values));
                list.push(StoredMatrix::new(ctx, matrix, archive)?);
            }
            Ok(list)
        };
        let coefficients = stored_list(&mut reader, "c")?;
        let matrices = if has_matrices {
            stored_list(&mut reader, "d")?
        } else {
            Vec::new()
        };
        let outcome = {
            let words = reader.get_indices("blocking")?;
            // The records decoded from it, each at most a few dozen bytes per word of the section.
            let _records = ctx.reserve(product(&[words.len(), 64])?)?;
            decode_blocking(&words, &shown)?
        };
        let mut result = PeriodicResult {
            energy: R::constant(scalars[0]),
            free_energy: R::constant(scalars[1]),
            extrapolated_energy: R::constant(scalars[2]),
            fermi: R::constant(scalars[3]),
            converged: flags & CONVERGED != 0,
            history,
            eigenvalues,
            occupations,
            coefficients,
            matrices,
            density,
            moments,
            potential,
            moment_potential,
            kinetic_density,
            kinetic_potential,
            terms: [5, 6, 7, 8, 9].map(|i| R::constant(scalars[i])),
            magnetization: R::constant(scalars[4]),
            spin_orbit_energy: (flags & SPIN_ORBIT != 0).then(|| R::constant(scalars[10])),
            hubbard_energy: None,
            hubbard: None,
            sphere: None,
            sphere_linearization: self.sphere_linearization(),
            projector_operators: Vec::new(),
            solvation,
            electric_field: None,
            options: options.clone(),
            irrep_blocking: outcome,
            kept_bands: Default::default(),
            // The result holds its record and the two band tables (the buffers are reserved).
            _memory: ctx.reserve(
                product(&[history_len.max(1), 128])?
                    .saturating_add(product(&[2, tasks, bands, 8])?)
                    .saturating_add(product(&[2, tasks, std::mem::size_of::<Vec<f64>>()])?),
            )?,
        };
        // The sphere terms are those the live run diagonalized with, as stored. A file without
        // the record (written before it existed) rebuilds them from its density matrices, which
        // agrees with the live run to the SCF residual; a result without them says why.
        if flags & SPHERE_RECORD != 0 {
            result.sphere = self.read_spheres(&mut reader)?;
            result.projector_operators = super::super::sphere_hartree::combined_operators(
                self.spinor,
                result.hubbard.as_ref(),
                result.sphere.as_ref(),
            );
            if result.sphere.is_none() && self.sphere_hartree()?.is_some() {
                result.sphere_linearization =
                    Some("the SCF stopped before the sphere terms were switched on".to_string());
            }
        } else if let Some(spheres) = self.sphere_hartree()? {
            if has_matrices {
                let working = spheres.working();
                let mut blocks = working.blocks(&self.projected_on(
                    mandacaru_communications::Ranks::whole(),
                    &result.matrices,
                    spheres.is_dual(),
                )?);
                working.complete(self, &mut blocks)?;
                let evaluation = working.evaluate(ctx, self.p, &blocks)?;
                let report =
                    spheres.report(ctx, self.p, blocks, (evaluation.hartree, evaluation.xc))?;
                result.projector_operators = super::super::sphere_hartree::combined_operators(
                    self.spinor,
                    result.hubbard.as_ref(),
                    Some(&report),
                );
                result.sphere = Some(report);
            } else {
                result.sphere_linearization = Some(
                    "the stored state holds no density matrices, so its sphere terms are not \
                     rebuilt"
                        .to_string(),
                );
            }
        }
        Ok(result)
    }
}
