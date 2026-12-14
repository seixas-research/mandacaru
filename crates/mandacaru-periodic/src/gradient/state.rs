//! The converged-state data of the force: `D = C f C^+`, `W = C f (eps - reference) C^+`, the
//! channel moments `q`, and the output-density freeze that closes the traps of `solve()`.
//!
//! `solve()` diagonalizes with the operator of the INPUT density of its last iteration, returns
//! the potentials of that input density, and shifts the eigenvalues by the reference. A force
//! built from those is wrong at first order in the SCF residual (and by `reference * tr[D dS]`
//! in `W`). [`freeze`] recomputes `q`, the potentials and the +U operator from the density the
//! last diagonalization produced, re-diagonalizes with them, and keeps the new bands.
use super::{invalid, Derivatives, Hubbard, Matrix};
use mandacaru_communications::Ranks;
use mandacaru_math::{Error, Real, Result};
use num_complex::Complex;

/// The occupied (and partly occupied) orbitals of one spin and k-point.
#[derive(Clone, Debug)]
pub struct Bands<R: Real = f64> {
    /// `m x nb`, `c^+ S c = 1`.
    pub coefficients: Matrix<R>,
    /// As the solver returns them: shifted by the reference.
    pub eigenvalues: Vec<R>,
    /// Occupation of each band, `0..=1` per spin channel.
    pub occupations: Vec<R>,
}

impl<R: Real> Bands<R> {
    /// The bands of a point another rank owns: no band, `m` rows.
    pub(crate) fn elsewhere(m: usize) -> Self {
        Self {
            coefficients: Matrix::<R>::zeros(m, 0),
            eigenvalues: Vec::new(),
            occupations: Vec::new(),
        }
    }

    fn check(&self, m: usize) -> Result<()> {
        let nb = self.coefficients.ncols();
        if self.coefficients.nrows() != m
            || self.eigenvalues.len() != nb
            || self.occupations.len() != nb
            || self.eigenvalues.iter().any(|x| !x.is_finite())
            || self
                .occupations
                .iter()
                .any(|f| !f.is_finite() || *f < R::ZERO)
        {
            return Err(invalid("crystal gradient: inconsistent bands"));
        }
        Ok(())
    }

    /// `sum_i f_i s_i c_i c_i^+`.
    fn weighted_sum(&self, scale: impl Fn(usize) -> R) -> Matrix<R> {
        let c = &self.coefficients;
        let scaled = Matrix::from_fn(c.nrows(), c.ncols(), |i, j| {
            c[(i, j)] * (self.occupations[j] * scale(j))
        });
        &scaled * c.adjoint()
    }

    /// `D = C f C^+`.
    pub fn density(&self) -> Matrix<R> {
        self.weighted_sum(|_| R::ONE)
    }

    /// `W = C f (eps - reference) C^+`: the eigenvalues are the UNSHIFTED ones.
    pub fn weighted(&self, reference: f64) -> Matrix<R> {
        let reference = R::constant(reference);
        self.weighted_sum(|j| self.eigenvalues[j] - reference)
    }
}

/// `bands[spin][k]`.
#[derive(Clone, Debug)]
pub struct State<R: Real = f64> {
    pub bands: Vec<Vec<Bands<R>>>,
}

impl<R: Real> State<R> {
    pub fn check<D: Derivatives<R>>(&self, d: &D) -> Result<()> {
        let l = d.layout();
        if self.bands.len() != l.spins || self.bands.iter().any(|s| s.len() != l.weights.len()) {
            return Err(invalid(
                "crystal gradient: one set of bands per spin and k-point",
            ));
        }
        self.bands.iter().flatten().try_for_each(|b| b.check(l.m))
    }
}

/// `q_a = deg sum_{s,k} w_k tr[B_a C^+ D C]`, the channel moments of the density of `state`.
pub fn moments<R: Real, D: Derivatives<R>>(d: &D, state: &State<R>) -> Result<Vec<Complex<R>>> {
    moments_on(d, Ranks::whole(), state)
}

/// [`moments`] with the k-points split across `ranks`: the running sum passes from rank to rank
/// in rank order, each rank adding the points it owns, so the sum is taken in the order of the
/// points and every rank ends with it.
pub(crate) fn moments_on<R: Real, D: Derivatives<R>>(
    d: &D,
    ranks: Ranks<'_>,
    state: &State<R>,
) -> Result<Vec<Complex<R>>> {
    let l = d.layout();
    let mut q = vec![Complex::new(R::ZERO, R::ZERO); d.blocks().len()];
    let owned = ranks.block(0..l.weights.len());
    let add = |q: &mut [Complex<R>]| -> Result<()> {
        for k in owned.clone() {
            let c = d.projection(k)?;
            for s in 0..l.spins {
                let r = c.adjoint() * state.bands[s][k].density() * &c;
                for (qa, block) in q.iter_mut().zip(d.blocks()) {
                    let trace: Complex<R> = (0..l.p)
                        .flat_map(|i| (0..l.p).map(move |j| (i, j)))
                        .map(|(i, j)| block[(i, j)] * r[(j, i)])
                        .sum();
                    *qa += trace * R::constant(l.degeneracy * l.weights[k]);
                }
            }
        }
        Ok(())
    };
    if ranks.is_whole() {
        add(&mut q)?;
    } else {
        // The accumulator, as numbers, for the hand-over (two per moment).
        let _payload = ranks.hold(2 * q.len())?;
        let mut numbers: Vec<f64> = q
            .iter()
            .flat_map(|z| [z.re.report(), z.im.report()])
            .collect();
        ranks.fold(&mut numbers, &mut |numbers| {
            for (z, pair) in q.iter_mut().zip(numbers.chunks(2)) {
                *z = Complex::new(R::constant(pair[0]), R::constant(pair[1]));
            }
            add(&mut q)?;
            for (z, pair) in q.iter().zip(numbers.chunks_mut(2)) {
                pair[0] = z.re.report();
                pair[1] = z.im.report();
            }
            Ok(())
        })?;
        for (z, pair) in q.iter_mut().zip(numbers.chunks(2)) {
            *z = Complex::new(R::constant(pair[0]), R::constant(pair[1]));
        }
    }
    // The k-sum visited one point per star: the moments the potentials are made of are the group average.
    d.symmetrize_moments(&mut q)?;
    Ok(q)
}

/// Per-(spin, k) orthonormal-projector +U terms for forces and stress (`Projector::Orthonormal`).
#[derive(Clone, Debug)]
pub struct OrthonormalHubbard<R: Real = f64> {
    /// `[spin][k]`: effective projector operator `O_eff(s, k)` (`p x p` or `2p x 2p`).
    pub operators: Vec<Vec<Matrix<R>>>,
    /// `[spin][k]`: metric projection term `-O_K(s, k) C_k^\dagger S_k^{-1}` added to `Z`.
    pub z_metric: Vec<Vec<Matrix<R>>>,
    /// `[spin][k]`: metric overlap term `S_k^{-1} q_k K_{s,k} q_k^\dagger S_k^{-1}` subtracted from `W`.
    pub dw_metric: Vec<Vec<Matrix<R>>>,
}

/// A consistent state for the contraction: bands, the fields and `q` of the density the bands
/// were re-diagonalized for, and the +U operator of the same density.
pub struct Frozen<F, R: Real = f64> {
    pub state: State<R>,
    pub fields: F,
    pub q: Vec<Complex<R>>,
    /// `O_s` per spin channel, `None` without +U.
    pub hubbard: Option<Vec<Matrix<R>>>,
    /// Per-(spin, k) orthonormal +U derivative terms, `Some` only for `Projector::Orthonormal`.
    pub hubbard_orthonormal: Option<OrthonormalHubbard<R>>,
}

/// Recomputes everything from the OUTPUT density of `input`, then re-diagonalizes.
pub fn freeze<R: Real, D: Derivatives<R>>(
    d: &D,
    input: &State<R>,
    hubbard: Option<&dyn Hubbard<R>>,
) -> Result<Frozen<D::Fields, R>> {
    freeze_on(d, Ranks::whole(), input, hubbard)
}

/// [`freeze`] with the k-points split across `ranks`: `input` holds the bands of the points this
/// rank owns, and so does the frozen state (empty bands for the others').
pub(crate) fn freeze_on<R: Real, D: Derivatives<R>>(
    d: &D,
    ranks: Ranks<'_>,
    input: &State<R>,
    hubbard: Option<&dyn Hubbard<R>>,
) -> Result<Frozen<D::Fields, R>> {
    let _stage = d.context().map(|c| c.stage("force state"));
    let hubbard_hook = hubbard.or_else(|| d.hubbard());
    if !ranks.is_whole() && hubbard_hook.is_some() {
        return Err(Error::Unsupported(
            "the force of a DFT+U crystal does not split its k-points across ranks".into(),
        ));
    }
    input.check(d)?;
    // The k-independent tables, formed here by every rank together on a group, before the first
    // read of a k-point (the moments read the projections inside the ordered fold, where a rank
    // that forms a table waits for the ranks before it).
    d.prepare(ranks)?;
    let l = d.layout();
    let q = moments_on(d, ranks, input)?;
    let fields = d.fields_on(ranks, input, &q)?;
    let hubbard = hubbard_hook.map(|h| h.operators(input)).transpose()?;
    if let Some(o) = &hubbard {
        if o.len() != l.spins || o.iter().any(|m| m.shape() != (l.p, l.p)) {
            return Err(invalid("crystal gradient: one p x p +U operator per spin"));
        }
    }
    let owned = ranks.block(0..l.weights.len());
    let bands = (0..l.spins)
        .map(|s| {
            (0..l.weights.len())
                .map(|k| {
                    if owned.contains(&k) {
                        d.bands(s, k, &fields, hubbard.as_ref().map(|o| &o[s]))
                    } else {
                        Ok(Bands::<R>::elsewhere(l.m))
                    }
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let state = State { bands };
    state.check(d)?;
    let hubbard_orthonormal = hubbard_hook
        .map(|h| h.orthonormal(input, &state))
        .transpose()?
        .flatten();
    Ok(Frozen {
        state,
        fields,
        q,
        hubbard,
        hubbard_orthonormal,
    })
}
