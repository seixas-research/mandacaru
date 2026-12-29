//! The PAW spheres of a hybrid crystal: where the atoms are, the datasets their projectors were
//! built from, the compensation shape tables and the one-center screened terms.
//!
//! A hybrid snapshot carries a `sites` block, the one place the engine learns the geometry of
//! the spheres (the moment blocks, projections and Hamiltonian pieces of the snapshot do not
//! hold it):
//!
//! ```text
//! "sites": { "centers": [[x, y, z], ...]          (Bohr, one per atom, in the grid's frame)
//!            "projector_basis": "raw" | "dual",   (the basis the projections were built in)
//!            "datasets": [{"symbol", "file", "content_sha256"}, ...] }   (one per atom)
//! ```
//!
//! The engine reads each dataset file through [`PawDataset`], refuses it if its content digest
//! (`paw::digest`) is not the recorded one (the projections were built from that physics) and
//! builds the species' screened one-center terms once, here, so a hybrid that cannot be
//! completed fails at construction and never runs without its spheres. A hybrid crystal without
//! the block raises.
use super::{
    invalid,
    screened_augmentation::{Augmentation, OneCenter},
    screened_exchange::{
        exchange_operator_at_k_with, exchange_operators_with, Exchange, ExxDivTreatment, Screening,
    },
    screened_onecenter::{Species, Sphere, SphereModel},
    setup::{
        electrostatics::max_wavenumber,
        shapes::{Atom, Channel, Shapes, Sites},
    },
    Crystal, KPoint,
};
use crate::real::PeriodicReal;
use mandacaru_math::{storage::MatrixSource, Context, Result, SpatialGrid};
use mandacaru_paw::{
    onecenter::Basis, pair_tables::layout, record::PawDataset, species_tables::SpeciesTables,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use serde_json::Value;
use std::path::Path;

/// The spheres of a hybrid crystal, built once from its `sites` block.
pub struct Hybrid {
    atoms: Vec<Atom>,
    channels: Vec<Channel>,
    lattice: Matrix3<f64>,
    shapes: Shapes,
    model: SphereModel,
    reversal: Vec<(usize, usize, f64)>,
}

fn text<'a>(value: &'a Value, what: &str) -> Result<&'a str> {
    value
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid(format!("the sites block needs {what}")))
}

/// The time reversal of one atom's complex-harmonic projectors: `conj(p_{l m}) = (-1)^m p_{l -m}`,
/// so `<p_{l -m} | psi_{-k}> = (-1)^m conj(<p_{l m} | psi_k>)`. Entries `(target, source, sign)`
/// over the crystal's projector index (the atom's projectors start at `offset`).
fn time_reversal_map(
    layout: &[mandacaru_paw::pair_tables::Projector],
    offset: usize,
) -> Result<Vec<(usize, usize, f64)>> {
    layout
        .iter()
        .enumerate()
        .map(|(j, a)| {
            let i = layout
                .iter()
                .position(|b| {
                    b.channel == a.channel && b.radial == a.radial && b.l == a.l && b.m == -a.m
                })
                .ok_or_else(|| invalid("a projector has no (l, -m) partner"))?;
            Ok((offset + i, offset + j, if a.m % 2 == 0 { 1. } else { -1. }))
        })
        .collect()
}

impl Hybrid {
    /// Builds the spheres. `labels` are the snapshot's moment channels `(atom, L, M)` and
    /// `blocks` its moment matrices (`channels x p x p`).
    pub(super) fn parse<R: PeriodicReal>(
        ctx: &Context,
        grid: &SpatialGrid,
        (p, labels, blocks): (usize, &[Channel], &[Complex<R>]),
        sites: &Value,
        (omega, fraction): (f64, f64),
        (spinor, time_reversal): (bool, bool),
    ) -> Result<Self> {
        if sites.is_null() {
            return Err(invalid(
                "a hybrid crystal needs the PAW spheres its projections were built from: the \
                 snapshot has no 'sites' block (atom centers, projector basis, dataset files)",
            ));
        }
        let centers = sites["centers"]
            .as_array()
            .ok_or_else(|| invalid("the sites block needs the atom centers"))?;
        let datasets = sites["datasets"]
            .as_array()
            .filter(|d| d.len() == centers.len() && !d.is_empty())
            .ok_or_else(|| invalid("the sites block needs one dataset per atom"))?;
        let basis = Basis::parse(text(&sites["projector_basis"], "the projector basis")?)?;
        let mut files: Vec<(&str, &str)> = Vec::new();
        let mut kind = Vec::new();
        for entry in datasets {
            let key = (
                text(&entry["file"], "the dataset file of every atom (a dataset not read from a file cannot be handed over)")?,
                match mandacaru_paw::digest::pinned_content(entry)? {
                    "" => return Err(invalid("the sites block needs the content SHA-256 of every dataset")),
                    digest => digest,
                },
            );
            kind.push(match files.iter().position(|f| *f == key) {
                Some(at) => at,
                None => {
                    files.push(key);
                    files.len() - 1
                }
            });
        }
        let mut species = Vec::new();
        let mut layouts = Vec::new();
        let mut charges = Vec::new();
        let mut radii = Vec::new();
        for (file, digest) in files {
            let path = Path::new(file);
            let record = PawDataset::read(ctx, path)?;
            if record.content_sha256(ctx)? != digest {
                return Err(invalid(format!(
                    "{file} is not the dataset file the snapshot was built from (content SHA-256 differs)"
                )));
            }
            let tables = SpeciesTables::from_record_in::<R>(ctx, &record, basis)?;
            let view = tables.view();
            let projectors = layout(&view);
            species.push(Species::new(
                R::screened_hybrid_atom(ctx, &view, &projectors, omega, fraction)?,
                &projectors,
            ));
            layouts.push(projectors);
            charges.push(record.valence_charge);
            radii.push(record.compensation_radius);
        }
        let mut atoms = Vec::new();
        let mut spheres = Vec::new();
        let mut reversal = Vec::new();
        let mut offset = 0;
        for (center, &which) in centers.iter().zip(&kind) {
            let c = center
                .as_array()
                .filter(|c| c.len() == 3)
                .and_then(|c| c.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
                .ok_or_else(|| invalid("an atom center needs three numbers"))?;
            atoms.push(Atom {
                center: [c[0], c[1], c[2]],
                charge: charges[which],
                compensation_radius: radii[which],
            });
            spheres.push(Sphere {
                offset,
                species: which,
            });
            reversal.extend(time_reversal_map(&layouts[which], offset)?);
            offset += species[which].projectors();
        }
        if offset != p {
            return Err(invalid(format!(
                "the datasets give {offset} projectors, the crystal has {p}"
            )));
        }
        for (a, &(atom, _, _)) in labels.iter().enumerate() {
            let sphere = spheres
                .get(atom)
                .ok_or_else(|| invalid("a moment channel names an atom the sites block lacks"))?;
            let own = sphere.offset..sphere.offset + species[sphere.species].projectors();
            let block = &blocks[a * p * p..(a + 1) * p * p];
            if (0..p * p).any(|ij| {
                !(own.contains(&(ij / p)) && own.contains(&(ij % p)))
                    && block[ij].norm_sqr().root().report() > 1e-12
            }) {
                return Err(invalid(
                    "the datasets' projector layout is not the layout of the moment blocks",
                ));
            }
        }
        let shape = grid.index.shape();
        let lattice = grid.step * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| shape[i] as f64));
        let shapes = {
            let view = Sites {
                atoms: &atoms,
                channels: labels,
                lattice,
                sigma: 1.0,
            };
            Shapes::new(ctx, &view, max_wavenumber(ctx, grid)?)?
        };
        Ok(Self {
            atoms,
            channels: labels.to_vec(),
            lattice,
            shapes,
            model: SphereModel::new(species, spheres, p, fraction)?
                .with_time_reversal(spinor && time_reversal),
            reversal,
        })
    }

    /// The one-center model of the spheres: the object the exchange and its derivative read.
    pub fn one_center<R: PeriodicReal>(&self) -> &dyn OneCenter<R> {
        &self.model
    }

    /// The augmentation of the crystal's pair densities with the one-center terms attached.
    pub fn augmentation<'a, R: PeriodicReal>(
        &'a self,
        c: &Crystal<R>,
    ) -> Result<Augmentation<'a, R>> {
        let sites = Sites {
            atoms: &self.atoms,
            channels: &self.channels,
            lattice: self.lattice,
            // The ion width is read by the lattice sums of the setup, not by the shape transforms.
            sigma: 1.0,
        };
        Ok(Augmentation::new(c, sites, &self.shapes)?
            .with_one_center(&self.model)
            .with_time_reversal(&self.reversal))
    }
}

impl<R: PeriodicReal> Crystal<R> {
    fn spheres(&self) -> Result<&Hybrid> {
        self.hybrid.as_deref().ok_or_else(|| {
            invalid(format!(
                "exact exchange needs a hybrid functional, not '{}'",
                self.functional
            ))
        })
    }

    /// How the images of a reduced mesh's stars were reached (hidden: for the gates that must
    /// know a feature of the rotation is used). Raises for a crystal on a whole or halved mesh.
    #[doc(hidden)]
    pub fn image_census(&self) -> Result<super::ImageCensus> {
        if !super::star::reduced(self) {
            return Err(invalid(
                "the crystal's mesh is not reduced by space-group operations",
            ));
        }
        Ok(super::star::Reduction::new(self)?.census(self))
    }

    /// The augmentation of this hybrid crystal's pair densities with its one-center terms: the
    /// object [`Crystal::hybrid_exchange`] builds, for the callers that differentiate it.
    pub fn hybrid_augmentation(&self) -> Result<Augmentation<'_, R>> {
        self.spheres()?.augmentation(self)
    }

    /// The screened exact exchange of every (spin channel, k-point) of the mesh with the
    /// compensation charges and the one-center terms of the spheres, and its energy.
    pub fn hybrid_exchange<M: MatrixSource<R>>(
        &self,
        matrices: &[M],
        exxdiv: ExxDivTreatment,
    ) -> Result<Exchange<R>> {
        let augmentation = self.spheres()?.augmentation(self)?;
        exchange_operators_with(
            self,
            matrices,
            Screening::of(self)?,
            exxdiv,
            Some(&augmentation),
        )
    }

    /// The same operator `K(k)` at an arbitrary (off-mesh) point, from the converged density.
    pub fn hybrid_exchange_at_k<M: MatrixSource<R>>(
        &self,
        matrices: &[M],
        point: &KPoint<R>,
        spin: usize,
        exxdiv: ExxDivTreatment,
    ) -> Result<DMatrix<Complex<R>>> {
        let augmentation = self.spheres()?.augmentation(self)?;
        exchange_operator_at_k_with(
            self,
            matrices,
            point,
            spin,
            Screening::of(self)?,
            exxdiv,
            Some(&augmentation),
        )
    }

    /// Exact-exchange velocity commutator `i [V_x, r]` (grid + compensation) and the scaled
    /// one-center operator (`-fraction * O^{1c}`) at `point`.
    pub fn hybrid_exchange_velocity_at_k<M: MatrixSource<R>>(
        &self,
        matrices: &[M],
        point: &KPoint<R>,
        spin: usize,
    ) -> Result<([DMatrix<Complex<R>>; 3], Option<DMatrix<Complex<R>>>)> {
        let augmentation = self.spheres()?.augmentation(self)?;
        crate::screened_exchange::exchange_velocity_at_k_with(
            self,
            matrices,
            point,
            spin,
            Screening::of(self)?,
            Some(&augmentation),
        )
    }
}
