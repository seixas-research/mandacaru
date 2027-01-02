//! The linear response of the rVV10 nonlocal correlation on the atom-centered points: the exact
//! second derivative of the discrete pair-sum energy [`super::nonlocal::evaluate`] sums, so the
//! response poles of a `+rvv10` functional read the same points, weights and kernel the SCF
//! minimized (no second, uniform grid).
use super::engine::Engine;
use super::nonlocal::{locals, seconds, Local, Second, SOURCE_FLOOR};
use mandacaru_math::Real;
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::sync::Arc;

/// The pair kernel `K` with the derivatives the linear response needs: `dK/dh_i`, `dK/dh_j`,
/// `d2K/dh_i2` and `d2K/dh_i dh_j`, at the squared distance `x`.
struct PairSecond<R> {
    k: R,
    d_i: R,
    d_j: R,
    d_ii: R,
    d_ij: R,
}

#[inline(always)]
fn pair_second<R: Real>(hi: R, hj: R, x: R) -> PairSecond<R> {
    let d1 = hi * x + R::ONE;
    let d2 = hj * x + R::ONE;
    let d3 = (hi + hj) * x + R::constant(2.);
    // One division: `1/d1 = d2 d3 / (d1 d2 d3)` and so on.
    let inverse = R::ONE / (d1 * d2 * d3);
    let (a, b, c) = (d2 * d3 * inverse, d1 * d3 * inverse, d1 * d2 * inverse);
    PairSecond {
        k: inverse,
        d_i: -x * inverse * (a + c),
        d_j: -x * inverse * (b + c),
        d_ii: x * x * inverse * ((a + c) * (a + c) + a * a + c * c),
        d_ij: x * x * inverse * ((b + c) * (a + c) + c * c),
    }
}

/// The linearization of the pair sum about a ground density: the change of its density and
/// `sigma` potentials under a change `(dn, dsigma)` of the fields at the points. The pair sums
/// `F`, `G = dF/dh_i` and `H = d2F/dh_i2` of the ground state are formed once, and every
/// application is one pair sum of the first-order source terms `w T' dn` and `w T dh`.
pub struct NonlocalKernel<R> {
    weight: Vec<R>,
    local: Vec<Option<Local<R>>>,
    second: Vec<Option<Second<R>>>,
    active: Vec<usize>,
    /// `(w T, h, position)` of every active point.
    source: Vec<(R, R, [R; 3])>,
    /// The sources the pair sum keeps (the others weigh less than the source floor).
    kept: Vec<usize>,
    /// `F`, `G` and `H` at the active points.
    sums: Vec<[R; 3]>,
    /// The ground potential `dE/d sigma` per unit weight at every point.
    pub sigma_potential: Vec<R>,
}

impl<R: Real> NonlocalKernel<R> {
    pub fn new(
        points: &[[f64; 3]],
        weight: &[R],
        (n, sigma): (&[R], &[R]),
        (b, cutoff): (f64, R),
    ) -> Self {
        let count = points.len();
        let local = locals(n, sigma, b, cutoff);
        let second = seconds(n, sigma, b, cutoff);
        let active: Vec<usize> = (0..count).filter(|&g| local[g].is_some()).collect();
        let source: Vec<(R, R, [R; 3])> = active
            .iter()
            .map(|&g| {
                let l = local[g].as_ref().unwrap();
                (weight[g] * l.t, l.h, points[g].map(R::constant))
            })
            .collect();
        let kept: Vec<usize> = (0..source.len())
            .filter(|&k| source[k].0 > R::constant(SOURCE_FLOOR))
            .collect();
        let sums: Vec<[R; 3]> = source
            .par_iter()
            .map(|&(_, hi, pi)| {
                let (mut f, mut g, mut h) = (R::ZERO, R::ZERO, R::ZERO);
                for &j in &kept {
                    let (wt, hj, pj) = source[j];
                    let d = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
                    let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let p = pair_second(hi, hj, x);
                    f += wt * p.k;
                    g += wt * p.d_i;
                    h += wt * p.d_ii;
                }
                [f, g, h]
            })
            .collect();
        let mut sigma_potential = vec![R::ZERO; count];
        for (k, &g) in active.iter().enumerate() {
            let l = local[g].as_ref().unwrap();
            sigma_potential[g] = R::constant(-1.5) * l.t * sums[k][1] * l.dh_ds;
        }
        Self {
            weight: weight.to_vec(),
            local,
            second,
            active,
            source,
            kept,
            sums,
            sigma_potential,
        }
    }

    /// `(dV, dS)` at every point for the change `(dn, dsigma)` (zero where the ground density is
    /// below the cutoff): the changes of the potentials `dE/dn` and `dE/dsigma` per unit weight.
    pub fn apply(&self, dn: &[R], dsigma: &[R]) -> (Vec<R>, Vec<R>) {
        let count = self.local.len();
        let dh: Vec<R> = self
            .active
            .iter()
            .map(|&g| {
                let l = self.local[g].as_ref().unwrap();
                l.dh_dn * dn[g] + l.dh_ds * dsigma[g]
            })
            .collect();
        let p: Vec<R> = self
            .active
            .iter()
            .map(|&g| {
                let l = self.local[g].as_ref().unwrap();
                self.weight[g] * l.dt_dn * dn[g]
            })
            .collect();
        let r: Vec<R> = self.source.iter().zip(&dh).map(|(s, d)| s.0 * *d).collect();
        let pairs: Vec<[R; 2]> = self
            .source
            .par_iter()
            .map(|&(_, hi, pi)| {
                let (mut df, mut dg) = (R::ZERO, R::ZERO);
                for &j in &self.kept {
                    let (_, hj, pj) = self.source[j];
                    let d = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
                    let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let q = pair_second(hi, hj, x);
                    df += p[j] * q.k + r[j] * q.d_j;
                    dg += p[j] * q.d_i + r[j] * q.d_ij;
                }
                [df, dg]
            })
            .collect();
        let (mut d_v, mut d_s) = (vec![R::ZERO; count], vec![R::ZERO; count]);
        let c = R::constant(-1.5);
        for (k, &g) in self.active.iter().enumerate() {
            let l = self.local[g].as_ref().unwrap();
            let sec = self.second[g].as_ref().unwrap();
            let [f, gs, hs] = self.sums[k];
            let (dnk, dsk) = (dn[g], dsigma[g]);
            let d_t = l.dt_dn * dnk;
            let d_f = pairs[k][0] + gs * dh[k];
            let d_g = pairs[k][1] + hs * dh[k];
            let d_hn = sec.h_nn * dnk + sec.h_ns * dsk;
            let d_hs = sec.h_ns * dnk + sec.h_ss * dsk;
            d_v[g] = c
                * (d_f * l.dt_dn
                    + f * sec.t2 * dnk
                    + d_t * gs * l.dh_dn
                    + l.t * d_g * l.dh_dn
                    + l.t * gs * d_hn);
            d_s[g] = c * (d_t * gs * l.dh_ds + l.t * d_g * l.dh_ds + l.t * gs * d_hs);
        }
        (d_v, d_s)
    }
}

/// The response of the rVV10 nonlocal correlation of an engine's points: the pair-sum kernel and
/// the ground state's gradient of the total density there.
pub struct NonlocalResponse<R: GridReal> {
    engine: Arc<Engine<R>>,
    kernel: NonlocalKernel<R>,
    gradient: [Vec<R>; 3],
}

impl<R: GridReal> NonlocalResponse<R> {
    /// The kernel about the ground spin densities `ground` (one matrix standing for two equal
    /// spins, or two; atomic orbitals) on the points of `engine`, the rule the SCF sums the
    /// correlation on.
    pub fn new(engine: Arc<Engine<R>>, b: f64, ground: &[DMatrix<R>]) -> Self {
        let (_, total, gradient, sigma) = engine.nonlocal_terms(b, ground);
        let kernel = NonlocalKernel::new(
            &engine.grid.points,
            &engine.grid.weight,
            (&total, &sigma),
            (b, R::WEIGHT_CUTOFF),
        );
        Self {
            engine,
            kernel,
            gradient,
        }
    }

    /// The change of the (spin-independent) nonlocal potential matrix under the change `change`
    /// of the total density matrix (atomic orbitals): a local potential and a gradient one, the
    /// derivative of the matrix of [`Engine::nonlocal_correlation`].
    pub fn apply(&self, change: &DMatrix<R>) -> DMatrix<R> {
        let engine = &*self.engine;
        let n = engine.grid.len();
        let two = R::constant(2.);
        let (mut dn_v, mut dg_v, _, _) =
            engine.eval_density_fields(None, std::slice::from_ref(change), true, false, &[]);
        let dn = dn_v.remove(0);
        let dgradient = dg_v.remove(0);
        let dsigma: Vec<R> = (0..n)
            .map(|g| {
                two * (0..3)
                    .map(|a| self.gradient[a][g] * dgradient[a][g])
                    .sum::<R>()
            })
            .collect();
        let (dv, ds) = self.kernel.apply(&dn, &dsigma);
        let vec_field: [Vec<R>; 3] = std::array::from_fn(|a| {
            (0..n)
                .map(|g| {
                    two * (ds[g] * self.gradient[a][g]
                        + self.kernel.sigma_potential[g] * dgradient[a][g])
                })
                .collect()
        });
        engine
            .accumulate_weighted_matrices(
                None,
                &engine.grid.weight,
                &[Some(dv.as_slice())],
                &[Some([
                    vec_field[0].as_slice(),
                    vec_field[1].as_slice(),
                    vec_field[2].as_slice(),
                ])],
                &[],
                &[],
            )
            .0
            .into_iter()
            .next()
            .unwrap_or_else(|| DMatrix::zeros(engine.m(), engine.m()))
    }
}
