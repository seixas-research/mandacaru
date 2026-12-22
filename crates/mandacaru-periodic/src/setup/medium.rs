//! The medium of a crystal without an atomic-orbital basis: the density-level tables of
//! [`PeriodicSetup`] (grid, Coulomb kernel, Gaussian ions, compensation shapes, the dense sums,
//! the constants, the placed core, the symmetry node maps, the multipole blocks) and the k points
//! with their weights, which a basis of plane waves stands on in place of the orbitals. It is the
//! orbital crystal's own build with the k-point matrices left out, so every table is the one the
//! orbital crystal of the same request holds, bit for bit.

use super::PeriodicSetup;
use crate::{
    input::Crystal,
    ranks::Share,
    real::PeriodicReal,
    solver::{fields, open::OpenCoulomb},
};
use mandacaru_communications::Ranks;
use mandacaru_math::{fft::Fft3, Context, Real, Result};

/// The reach of a molecule's density beyond its outermost atoms (Bohr) that the box of a cluster must
/// hold, measured on the carbon atom: the electrostatic energy of its density in a box of 7 Bohr
/// agrees with the periodic route to 6e-6 Ha, and the gap grows to 2.8e-4 Ha (7.7 meV) at 6 Bohr.
const CLUSTER_TAIL: f64 = 3.5;

impl PeriodicSetup {
    /// Whether the setup has an atomic-orbital basis; a setup made by
    /// [`super::parse::create_medium_setup`] has none and builds only its
    /// [`PeriodicSetup::medium_in`].
    pub fn has_orbitals(&self) -> bool {
        self.shells.functions() > 0
    }

    /// The setup of the points of a band path: they are the targets of the exact exchange of the
    /// occupied states of the solve's own mesh (`plane_waves::bands`), not a mesh whose states
    /// the exchange sums over, so a hybrid crystal built from them does not need to list a whole
    /// mesh or its time-reversal half.
    pub fn with_exchange_targets(mut self) -> Self {
        self.pins.exchange_targets = true;
        self
    }

    /// This setup for a cluster alone in its cell (a molecule in a box): the Coulomb kernel of the
    /// medium, of the dense sums and of the forces is truncated at half the shortest lattice
    /// translation, so the periodic sums give the electrostatics of the open space for charges that
    /// lie within a quarter of it. Only the Gamma point is a state of a cluster; any other k-point
    /// raises, and so does a cell with no volume.
    pub fn with_open_boundaries(mut self) -> Result<Self> {
        if self.kpoints_cart.iter().flatten().any(|&k| k != 0.) || self.kpoints_cart.len() != 1 {
            return Err(mandacaru_math::Error::Unsupported(
                "a cluster in a box has the Gamma point alone: a k mesh needs a periodic crystal"
                    .into(),
            ));
        }
        let columns = [0, 1, 2].map(|axis| self.lattice.column(axis).into_owned());
        let mut shortest = f64::INFINITY;
        for i in -1i32..=1 {
            for j in -1i32..=1 {
                for k in -1i32..=1 {
                    if (i, j, k) == (0, 0, 0) {
                        continue;
                    }
                    let vector = columns[0] * f64::from(i)
                        + columns[1] * f64::from(j)
                        + columns[2] * f64::from(k);
                    shortest = shortest.min(vector.norm());
                }
            }
        }
        if !(shortest.is_finite() && shortest > 0.) {
            return Err(crate::invalid("the cell of a cluster has no finite volume"));
        }
        let radius = 0.5 * shortest;
        // The interaction of the box with itself is the open-space one for charge that vanishes at the
        // faces of the box (the density wraps around them otherwise): the atoms' largest separation
        // plus the density's tail on both ends must fit the shortest translation.
        let mut separation: f64 = 0.;
        for (i, a) in self.centers.iter().enumerate() {
            for b in &self.centers[i + 1..] {
                let d =
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                separation = separation.max(d);
            }
        }
        let extent = separation + 2. * CLUSTER_TAIL;
        if extent > shortest {
            return Err(crate::invalid(format!(
                "the molecule's charge extends over {extent:.2} Bohr (its largest interatomic \
                 distance {separation:.2} plus {CLUSTER_TAIL} Bohr of density on each side) but \
                 the density of a cluster must vanish at the faces of its box, whose shortest \
                 lattice vector is {shortest:.2} Bohr: use a box of at least {extent:.2} Bohr"
            )));
        }
        self.pins.truncation = Some(radius);
        Ok(self)
    }

    /// The medium of a setup without an orbital basis, in the scalar `R`: every table of the
    /// density level and the k points with their weights, with no orbital matrix (`m = 0`, and
    /// each k point is the record of a label and a weight). The setup is built in float64 and
    /// its tables rounded once to `R`, as [`PeriodicSetup::build_in`] does.
    pub fn medium_in<R: PeriodicReal>(&self, ctx: &Context) -> Result<Crystal<R>> {
        if self.has_orbitals() {
            return Err(mandacaru_math::Error::Unsupported(
                "the medium is the density level of a setup without an orbital basis: build a \
                 setup with `create_medium_setup`, or the crystal of this one with `build_in`"
                    .into(),
            ));
        }
        let share = Share::whole(self.kpoints_cart.len());
        let mut components = self.components_with::<R>(ctx, Ranks::whole(), &share)?;
        components.stored_in_scalar(ctx)?;
        let _assembly = ctx.stage("setup assembly");
        let mut crystal = Crystal::from_components(ctx, components)?;
        crystal.share = share;
        crystal.open = self.open_coulomb(ctx)?;
        Ok(crystal)
    }

    /// The solver of the open-space Coulomb interaction of a cluster in its box
    /// ([`PeriodicSetup::with_open_boundaries`]), in the scalar `R` of the crystal that holds it;
    /// `None` for a periodic crystal.
    pub(super) fn open_coulomb<R: Real>(
        &self,
        ctx: &Context,
    ) -> Result<Option<std::sync::Arc<OpenCoulomb<R>>>> {
        if self.pins.truncation.is_none() {
            return Ok(None);
        }
        OpenCoulomb::new(ctx, &self.grid, &self.lattice, &self.centers)
            .map(|open| Some(std::sync::Arc::new(open)))
    }
}

impl<R: PeriodicReal> Crystal<R> {
    /// The electrostatic energy (Hartree) of the superposed atomic charge of a crystal without
    /// spin polarization: the valence density `initial` and the compensation moments
    /// `initial_q`, through the crystal's own electrostatic model (the ionic and constant terms,
    /// the Hartree and ion cross terms in reciprocal space, the on-site moment terms).
    pub fn atomic_electrostatic_energy(&self) -> Result<R> {
        if self.spins != 1 || self.spinor {
            return Err(mandacaru_math::Error::Unsupported(
                "the electrostatic energy of the superposed atoms is built for a crystal \
                 without spin polarization"
                    .into(),
            ));
        }
        let n = self.grid.index.points();
        let mut fft = Fft3::new(&self.context, self.grid.index.shape())?;
        fields::electrostatic_energy_in(
            self,
            &mut fft,
            &self.initial.as_slice()[..n],
            self.initial_q.as_slice(),
        )
    }
}
