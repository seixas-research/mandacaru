//! The noncollinear meta-GGA kernel of the atom-centered spinor state: the second derivative of
//! the four-branch reduction of r2SCAN on the engine's own points, weights and multipole Hartree
//! map (the Pauli kinetic densities `tau_c = 1/2 sum_ab Re(D_c)_ab grad phi_a . grad phi_b` of the
//! SCF, the paramagnetic current neglected as the SCF neglects it). Its poles read no
//! `grid_spacing`. The fields of the curve `D + t change` are linear in `t`, so the first and the
//! second coefficients of the potentials, fluxes and kinetic potentials are the kernel's action
//! and half the third derivative of the reduction ([`noncollinear_meta::second_change_on_series`]).
use super::engine::Engine;
use super::spinor::XcFields;
use crate::invalid;
use mandacaru_math::Result;
use mandacaru_models::grid_xc::GridReal;
use mandacaru_models::noncollinear_meta::{self, MetaFields, MetaPartials, R2scanRelativistic, K};
use nalgebra::DMatrix;

/// The entries of the upper triangle of a symmetric 20 x 20 matrix.
const PACKED: usize = K * (K + 1) / 2;

fn index(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * K - a * (a + 1) / 2 + b
}

/// The reference's fields and packed Hessian at each point (`None` below the weight threshold).
pub struct SpinorMetaXc<R: GridReal> {
    points: Vec<Option<(MetaFields<R>, Vec<R>)>>,
}

/// The densities, density gradients and kinetic densities of AO channel matrices at point `g`.
fn fields_at<R: GridReal>(
    rho: &[Vec<R>],
    slope: &[[Vec<R>; 3]],
    tau: &[Vec<R>],
    g: usize,
) -> MetaFields<R> {
    let mut fields = MetaFields {
        n: rho[0][g],
        m: [rho[1][g], rho[2][g], rho[3][g]],
        tau: tau[0][g],
        t: [tau[1][g], tau[2][g], tau[3][g]],
        ..MetaFields::default()
    };
    for i in 0..3 {
        fields.grad_n[i] = slope[0][i][g];
        for a in 0..3 {
            fields.grad_m[i][a] = slope[a + 1][i][g];
        }
    }
    fields
}

/// The sum of the partials against the change of the fields: the first derivative of the energy
/// per volume.
fn slope_of<R: GridReal>(p: &MetaPartials<R>, d: &MetaFields<R>) -> R {
    p.to_array()
        .iter()
        .zip(d.to_array())
        .map(|(a, b)| *a * b)
        .sum()
}

impl<R: GridReal> Engine<R> {
    /// The kernel of r2SCAN at the AO-frame Pauli channel matrices `ao` (`n, m_x, m_y, m_z`).
    pub fn spinor_meta_kernel(&self, ao: &[DMatrix<R>]) -> Result<SpinorMetaXc<R>> {
        if ao.len() != 4 {
            return Err(invalid("the spinor meta-GGA kernel has four channels"));
        }
        let n = self.grid.len();
        let (mut rho, mut slope) = self.channel_fields(ao, true);
        let mut tau: Vec<Vec<R>> = ao.iter().map(|a| self.kinetic_density(a)).collect();
        let relativistic = if let Some(core) = &self.paw_core {
            for (val, &rc) in rho[0].iter_mut().zip(&core.rho) {
                *val += rc;
            }
            for i in 0..3 {
                for (val, &gc) in slope[0][i].iter_mut().zip(&core.grho[i]) {
                    *val += gc;
                }
            }
            for (val, &tc) in tau[0].iter_mut().zip(&core.tau) {
                *val += tc;
            }
            core.relativistic_exchange
        } else {
            false
        };
        let functional = R2scanRelativistic(relativistic);
        let points = (0..n)
            .map(|g| {
                if rho[0][g] <= R::WEIGHT_CUTOFF {
                    return Ok(None);
                }
                let fields = fields_at(&rho, &slope, &tau, g);
                let h = noncollinear_meta::hessian(&functional, &fields)?;
                let mut packed = vec![R::ZERO; PACKED];
                for i in 0..K {
                    for j in i..K {
                        packed[index(i, j)] = h[i][j];
                    }
                }
                Ok(Some((fields, packed)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SpinorMetaXc { points })
    }
}

impl<R: GridReal> SpinorMetaXc<R> {
    fn empty(n: usize) -> XcFields<R> {
        XcFields {
            energy: R::ZERO,
            density: vec![R::ZERO; n],
            potential: vec![vec![R::ZERO; n]; 4],
            flux: (0..4)
                .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
                .collect(),
            tau: vec![vec![R::ZERO; n]; 4],
        }
    }

    fn store(out: &mut XcFields<R>, g: usize, p: &MetaPartials<R>) {
        out.potential[0][g] = p.n;
        out.tau[0][g] = p.tau;
        for a in 0..3 {
            out.potential[a + 1][g] = p.m[a];
            out.tau[a + 1][g] = p.t[a];
        }
        for i in 0..3 {
            out.flux[0][i][g] = p.flux_n[i];
            for a in 0..3 {
                out.flux[a + 1][i][g] = p.flux_m[i][a];
            }
        }
    }

    /// The potentials, fluxes, kinetic potentials and energy density of the reference itself.
    pub(crate) fn ground_fields(&self, engine: &Engine<R>) -> Result<XcFields<R>> {
        let mut out = Self::empty(engine.grid.len());
        let functional = R2scanRelativistic(false);
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, _)) = entry else {
                continue;
            };
            let p = noncollinear_meta::evaluate(&functional, fields)?;
            Self::store(&mut out, g, &p);
            out.density[g] = p.energy;
        }
        Ok(out)
    }

    /// The change of the fields of `change` (four AO channel matrices, real, symmetric) at every
    /// point.
    fn changes(&self, engine: &Engine<R>, change: &[DMatrix<R>]) -> Result<Vec<MetaFields<R>>> {
        let n = engine.grid.len();
        if self.points.len() != n || change.len() != 4 {
            return Err(invalid("the kernel and the grid disagree in size"));
        }
        let (rho, slope) = engine.channel_fields(change, true);
        let tau: Vec<Vec<R>> = change.iter().map(|a| engine.kinetic_density(a)).collect();
        Ok((0..n).map(|g| fields_at(&rho, &slope, &tau, g)).collect())
    }

    /// The first derivative along `change` of the potentials, fluxes and kinetic potentials (the
    /// kernel's action) and of the energy density (the partials against the change).
    pub(crate) fn first_fields(
        &self,
        engine: &Engine<R>,
        change: &[DMatrix<R>],
    ) -> Result<XcFields<R>> {
        self.first(engine, change, true)
    }

    fn first(
        &self,
        engine: &Engine<R>,
        change: &[DMatrix<R>],
        with_energy: bool,
    ) -> Result<XcFields<R>> {
        let delta = self.changes(engine, change)?;
        let mut out = Self::empty(engine.grid.len());
        let functional = R2scanRelativistic(false);
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, packed)) = entry else {
                continue;
            };
            let dq = delta[g].to_array();
            let acted: [R; K] =
                std::array::from_fn(|i| (0..K).map(|j| packed[index(i, j)] * dq[j]).sum());
            let p = MetaFields::from_array(acted);
            Self::store(
                &mut out,
                g,
                &MetaPartials {
                    energy: R::ZERO,
                    n: p.n,
                    m: p.m,
                    flux_n: p.grad_n,
                    flux_m: p.grad_m,
                    tau: p.tau,
                    t: p.t,
                },
            );
            if with_energy {
                let ground = noncollinear_meta::evaluate(&functional, fields)?;
                out.density[g] = slope_of(&ground, &delta[g]);
            }
        }
        Ok(out)
    }

    /// The `t^2` coefficient of the same fields: half the third derivative of the reduction along
    /// the change, and half the kernel's action against it for the energy density.
    pub(crate) fn second_fields(
        &self,
        engine: &Engine<R>,
        change: &[DMatrix<R>],
    ) -> Result<XcFields<R>> {
        let delta = self.changes(engine, change)?;
        let mut out = Self::empty(engine.grid.len());
        let functional = R2scanRelativistic(false);
        let half = R::constant(0.5);
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, packed)) = entry else {
                continue;
            };
            let p = noncollinear_meta::second_change_on_series(
                &functional,
                fields,
                &delta[g],
                [R::ZERO; 4],
            )?;
            Self::store(&mut out, g, &p);
            let dq = delta[g].to_array();
            let quadratic: R = (0..K)
                .map(|i| dq[i] * (0..K).map(|j| packed[index(i, j)] * dq[j]).sum::<R>())
                .sum();
            out.density[g] = half * quadratic;
        }
        Ok(out)
    }

    /// The channel matrices (AO frame, one per Pauli channel) of the potentials, fluxes and
    /// kinetic potentials of `fields`, as the SCF assembles its own.
    pub(crate) fn channel_matrices(
        &self,
        engine: &Engine<R>,
        fields: &XcFields<R>,
    ) -> Vec<DMatrix<R>> {
        let sc: Vec<Option<&[R]>> = (0..4)
            .map(|c| Some(fields.potential[c].as_slice()))
            .collect();
        let vc: Vec<Option<[&[R]; 3]>> = (0..4)
            .map(|c| {
                Some([
                    fields.flux[c][0].as_slice(),
                    fields.flux[c][1].as_slice(),
                    fields.flux[c][2].as_slice(),
                ])
            })
            .collect();
        let kc: Vec<Option<&[R]>> = (0..4).map(|c| Some(fields.tau[c].as_slice())).collect();
        engine
            .accumulate_weighted_matrices(None, &engine.grid.weight, &sc, &vc, &kc, &[])
            .0
    }

    /// The change of the four channel potential matrices (AO frame) under `change`.
    pub(crate) fn apply(
        &self,
        engine: &Engine<R>,
        change: &[DMatrix<R>],
    ) -> Result<Vec<DMatrix<R>>> {
        let fields = self.first(engine, change, false)?;
        Ok(self.channel_matrices(engine, &fields))
    }
}
