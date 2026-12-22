//! The k points of a Gamma-centered mesh that time reversal makes redundant, and the blocks of
//! the point `-k` obtained from those of `k` by conjugation.
//!
//! A scalar crystal without moments has a real Hamiltonian, so on a mesh closed under `k -> -k`
//! the blocks of the point `-k` are the complex conjugates of those of `k`. [`Pairing`] says, for
//! the points a caller lists, which ones are computed (one of each pair, the self-conjugate points
//! once) and which one each remaining point is the partner of. The pairs are the classes of
//! [`spectrum::mesh`] under time reversal alone, the same grouping every reduction of a mesh
//! (the density of states, the dielectric function) is built on, so the rule has one owner; the
//! listed order is a caller's own (the supercell lists `j / n`, the mesh `(2 j + 1 - n) / 2 n`)
//! and the two are matched modulo a reciprocal vector.
//!
//! The crystal's functions and projectors carry complex (Condon-Shortley) harmonics, where plain
//! conjugation is not the partner: `Y_{l,-m} = (-1)^m Y_{lm}^*` makes the Bloch sum of `chi_mu` at
//! `-k` equal to `(-1)^m conj(chi_{mu'})` at `k`, `mu'` the function of the same shell with the
//! label `-m`. [`Conjugation`] holds those signed permutations of the functions and of the
//! projectors, so for every block of a point
//!
//! - an operator: `X(-k)_{mu nu} = s_mu s_nu conj(X(k)_{mu' nu'})` (the overlap, `fixed`, the
//!   Lowdin matrix, any real operator the caller formed in the crystal's rows);
//! - the projections: `C(-k)_{mu i} = s_mu s_i conj(C(k)_{mu' i'})`;
//! - the Bloch samples on the grid: `psi_mu(-k) = s_mu conj(psi_mu'(k))`.
//!
//! Not paired, and so declined by name ([`Pairing::for_setup`]): a spin-orbit crystal (its
//! spinor blocks pair through the spinor time reversal, which swaps the spin blocks), a magnetic
//! crystal, a hybrid functional (its exchange is formed over the whole mesh) and a setup that
//! holds no request. A declined mesh is listed whole, with its reason.
use super::{description::Description, invalid, setup::PeriodicSetup, spectrum, KPoint};
use mandacaru_math::{
    storage::{ComplexSamples, Precision},
    Context, Error, Result, C64,
};
use nalgebra::{Complex, DMatrix};
use std::collections::HashMap;

/// Where the blocks of a listed point come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// Built from the crystal.
    Computed,
    /// The conjugate partner of the listed point with this index, which is computed.
    Conjugate(usize),
}

/// Which listed points are computed and which are conjugates of them.
#[derive(Clone, Debug)]
pub struct Pairing {
    sources: Vec<Source>,
    reason: Option<&'static str>,
}

impl Pairing {
    /// Every listed point computed because `reason` forbids pairing them.
    fn declined(count: usize, reason: &'static str) -> Self {
        Self {
            sources: vec![Source::Computed; count],
            reason: Some(reason),
        }
    }

    /// The pairing of the `listed` fractional points, which must be exactly the Gamma-centered
    /// mesh of `size` (in any order, each point modulo a reciprocal vector).
    pub fn of(ctx: &Context, size: [usize; 3], listed: &[[f64; 3]]) -> Result<Self> {
        let mesh = spectrum::mesh(ctx, size, true, &[], true)?;
        if listed.len() != mesh.full.len() {
            return Err(invalid(
                "the listed k points are not the Gamma-centered mesh of that size",
            ));
        }
        let mut at: HashMap<[i64; 3], usize> = HashMap::with_capacity(listed.len());
        for (index, k) in listed.iter().enumerate() {
            if at.insert(spectrum::key(*k), index).is_some() {
                return Err(invalid("a k point is listed twice"));
            }
        }
        let on_mesh: HashMap<[i64; 3], usize> = mesh
            .full
            .iter()
            .enumerate()
            .map(|(index, k)| (spectrum::key(*k), index))
            .collect();
        let mut sources = Vec::with_capacity(listed.len());
        for (index, k) in listed.iter().enumerate() {
            let full = on_mesh.get(&spectrum::key(*k)).ok_or_else(|| {
                invalid("a listed k point is not a point of the Gamma-centered mesh")
            })?;
            let class = mesh.mapping[*full];
            let root = at
                .get(&spectrum::key(mesh.points[class]))
                .ok_or_else(|| invalid("a time-reversal class has no listed representative"))?;
            sources.push(if *root == index {
                Source::Computed
            } else {
                Source::Conjugate(*root)
            });
        }
        Ok(Self {
            sources,
            reason: None,
        })
    }

    /// The pairing of the `listed` points of the supercell mesh of `setup`, or the whole mesh
    /// with the reason it is not paired ([`Pairing::reason`]).
    pub fn for_setup(
        ctx: &Context,
        setup: &PeriodicSetup,
        size: [usize; 3],
        listed: &[[f64; 3]],
    ) -> Result<Self> {
        match Self::declination(setup)? {
            Some(reason) => Ok(Self::declined(listed.len(), reason)),
            None => Self::of(ctx, size, listed),
        }
    }

    /// Why the blocks of `setup` are not paired, or `None` when they are.
    fn declination(setup: &PeriodicSetup) -> Result<Option<&'static str>> {
        if setup.spinor {
            return Ok(Some(
                "a spin-orbit crystal: its spinor blocks pair k with -k through the spinor time \
                 reversal, which is not applied here",
            ));
        }
        let Some(recipe) = &setup.recipe else {
            return Ok(Some(
                "the setup holds no request, so its time reversal is not known",
            ));
        };
        // The crystal the blocks are built from has the moments of `setup.moments` (a copy of the
        // request's, made at construction): magnetism is read from them, the rest of the rule
        // (the request's collinear options, spin and spinor) from the request.
        let magnetic = setup.moments.iter().any(|&moment| moment != 0.);
        if !recipe.halves_mesh_of(magnetic) {
            return Ok(Some(
                "a magnetic crystal: time reversal does not pair k with -k",
            ));
        }
        if mandacaru_models::functional(&setup.functional)?
            .screened_exchange
            .is_some()
        {
            return Ok(Some(
                "a hybrid functional: its exchange is formed over the whole mesh",
            ));
        }
        Ok(None)
    }

    /// Why a mesh that could be paired is listed whole, `None` when it is paired.
    pub fn reason(&self) -> Option<&'static str> {
        self.reason
    }

    /// The listed indices of the points to compute, in listed order.
    pub fn computed(&self) -> Vec<usize> {
        self.sources
            .iter()
            .enumerate()
            .filter_map(|(index, source)| (*source == Source::Computed).then_some(index))
            .collect()
    }

    /// The number of points to compute.
    pub fn computed_count(&self) -> usize {
        self.sources
            .iter()
            .filter(|source| **source == Source::Computed)
            .count()
    }

    /// The number of listed points, computed or conjugate.
    pub fn listed(&self) -> usize {
        self.sources.len()
    }

    /// Whether some listed point is the conjugate of another, so that a sum over the computed
    /// points alone needs [`Conjugation::completed`].
    pub fn is_paired(&self) -> bool {
        self.sources
            .iter()
            .any(|source| matches!(source, Source::Conjugate(_)))
    }

    /// The weight of each computed point (in the order of [`Pairing::computed`]) when every
    /// listed point weighs `1 / len`: its own and its partner's.
    pub fn weights(&self) -> Vec<f64> {
        let mut multiplicity = vec![1usize; self.sources.len()];
        for source in &self.sources {
            if let Source::Conjugate(from) = source {
                multiplicity[*from] += 1;
            }
        }
        self.computed()
            .into_iter()
            .map(|index| multiplicity[index] as f64 / self.sources.len() as f64)
            .collect()
    }

    /// The listed order from `built` (one item per computed point, in the order of
    /// [`Pairing::computed`]): each partner is `derive(item of its source, listed index)`.
    pub fn expand<T>(
        &self,
        built: Vec<T>,
        mut derive: impl FnMut(&T, usize) -> Result<T>,
    ) -> Result<Vec<T>> {
        if built.len() != self.computed_count() {
            return Err(invalid(
                "one block per computed k point is needed to list the mesh",
            ));
        }
        let mut slots: Vec<Option<T>> = Vec::with_capacity(self.sources.len());
        let mut built = built.into_iter();
        for source in &self.sources {
            slots.push(match source {
                Source::Computed => built.next(),
                Source::Conjugate(_) => None,
            });
        }
        for (index, source) in self.sources.iter().enumerate() {
            if let Source::Conjugate(from) = source {
                let item = slots[*from]
                    .as_ref()
                    .ok_or_else(|| invalid("a partner's source is not computed"))?;
                let derived = derive(item, index)?;
                slots[index] = Some(derived);
            }
        }
        slots
            .into_iter()
            .map(|slot| slot.ok_or_else(|| invalid("a listed k point has no block")))
            .collect()
    }
}

/// The signed permutations of the crystal's functions and projectors that take a block at `k` to
/// the block at `-k` (see the module).
pub struct Conjugation {
    /// Per function `mu`: `mu'` and `s_mu = (-1)^m`.
    functions: Vec<(usize, f64)>,
    /// Per projector `i`: `i'` and `s_i`.
    projectors: Vec<(usize, f64)>,
}

fn sign(m: i32) -> f64 {
    if m % 2 == 0 {
        1.
    } else {
        -1.
    }
}

impl Conjugation {
    /// The rule of the functions and projectors a crystal's `description` lists. A shell that
    /// lacks the `-m` partner of a function is refused.
    pub fn of(description: &Description) -> Result<Self> {
        let (atom, table, label) = (
            &description.function_atom,
            &description.function_table,
            &description.function_m,
        );
        if atom.len() != label.len() || table.len() != label.len() {
            return Err(invalid(
                "the crystal's basis description does not list its functions",
            ));
        }
        let functions = (0..label.len())
            .map(|mu| {
                let partner = (0..label.len()).find(|&nu| {
                    atom[nu] == atom[mu] && table[nu] == table[mu] && label[nu] == -label[mu]
                });
                partner.map(|nu| (nu, sign(label[mu]))).ok_or_else(|| {
                    invalid("a shell of the basis lacks the -m partner of a function")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let listed = &description.projectors;
        let projectors = listed
            .iter()
            .map(|&(a, l, m, radial)| {
                let partner = listed
                    .iter()
                    .position(|&(b, k, n, r)| b == a && k == l && r == radial && n == -m);
                partner
                    .map(|i| (i, sign(m)))
                    .ok_or_else(|| invalid("a projector shell lacks the -m partner of a channel"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            functions,
            projectors,
        })
    }

    /// The functions: `X(-k)` of an operator `X(k)` in the crystal's rows.
    pub fn operator<R: mandacaru_math::Real>(
        &self,
        x: &DMatrix<Complex<R>>,
    ) -> Result<DMatrix<Complex<R>>> {
        let m = self.functions.len();
        if x.shape() != (m, m) {
            return Err(invalid("an operator block has one row per function"));
        }
        Ok(DMatrix::from_fn(m, m, |i, j| {
            let ((a, si), (b, sj)) = (self.functions[i], self.functions[j]);
            x[(a, b)].conj() * R::constant(si * sj)
        }))
    }

    /// `C(-k)` of the projections `C(k)` (functions by projectors).
    pub fn projections<R: mandacaru_math::Real>(
        &self,
        c: &DMatrix<Complex<R>>,
    ) -> Result<DMatrix<Complex<R>>> {
        let (m, p) = (self.functions.len(), self.projectors.len());
        if c.shape() != (m, p) {
            return Err(invalid(
                "a projection block has one row per function and one column per projector",
            ));
        }
        Ok(DMatrix::from_fn(m, p, |i, j| {
            let ((a, si), (b, sj)) = (self.functions[i], self.projectors[j]);
            c[(a, b)].conj() * R::constant(si * sj)
        }))
    }

    /// The projector-space sum of a whole mesh from the sum over the computed points alone.
    ///
    /// `projected` is `sum_k w_k C(k)^H D(k) C(k)` over the computed points of a [`Pairing`],
    /// each weighted by [`Pairing::weights`] (a pair's two points together, a self-conjugate
    /// point alone). A pair's partner contributes the conjugate block through the signed
    /// permutation of the projectors, so the sum over the whole mesh is the mean of `projected`
    /// and that conjugate: a pair gives its two blocks once each, and a self-conjugate point,
    /// whose block is its own conjugate, gives itself. Every moment of the compensation charge
    /// is linear in this matrix, so the moments `q_{L,-M} = (-1)^M conj(q_{LM})` of the
    /// conjugate partner follow from it without a rule of their own.
    pub fn completed<R: mandacaru_math::Real>(
        &self,
        projected: &DMatrix<Complex<R>>,
    ) -> Result<DMatrix<Complex<R>>> {
        let p = self.projectors.len();
        if projected.shape() != (p, p) {
            return Err(invalid(
                "a projector-space block has one row and one column per projector",
            ));
        }
        let half = R::constant(0.5);
        Ok(DMatrix::from_fn(p, p, |i, j| {
            let ((a, si), (b, sj)) = (self.projectors[i], self.projectors[j]);
            (projected[(i, j)] + projected[(a, b)].conj() * R::constant(si * sj)) * half
        }))
    }

    /// The Bloch samples at `-k` of the samples `psi` at `k` (`functions x grid points`, row
    /// major), resident or archived as the source is, in the source's precision.
    pub fn samples(&self, ctx: &Context, psi: &ComplexSamples) -> Result<ComplexSamples> {
        let rows = self.functions.len();
        if rows == 0 || psi.len() % rows != 0 {
            return Err(invalid(
                "the Bloch samples are not one row of grid values per function",
            ));
        }
        let points = psi.len() / rows;
        if matches!(
            psi,
            ComplexSamples::Float32(_) | ComplexSamples::ArchivedFloat32(_)
        ) {
            let mut out = ctx.allocate::<Complex<f32>>(rows * points)?;
            let mut scratch = ctx.allocate::<Complex<f32>>(points)?;
            for (row, (from, s)) in self.functions.iter().enumerate() {
                let source = psi.slice_c32(from * points, scratch.as_mut_slice())?;
                let sign = *s as f32;
                for (to, value) in out.as_mut_slice()[row * points..(row + 1) * points]
                    .iter_mut()
                    .zip(source)
                {
                    *to = value.conj() * sign;
                }
            }
            let out = ComplexSamples::Float32(out);
            return if psi.archived() {
                out.into_archived(ctx)
            } else {
                Ok(out)
            };
        }
        let mut out = ctx.allocate::<C64>(rows * points)?;
        let mut scratch = ctx.allocate::<C64>(points)?;
        for (row, (from, s)) in self.functions.iter().enumerate() {
            let source = psi.slice(from * points, scratch.as_mut_slice())?;
            for (to, value) in out.as_mut_slice()[row * points..(row + 1) * points]
                .iter_mut()
                .zip(source)
            {
                *to = value.conj() * *s;
            }
        }
        if psi.archived() {
            ComplexSamples::archived_copy(ctx, out.as_slice(), Precision::Float64)
        } else {
            Ok(ComplexSamples::Float64(out))
        }
    }

    /// The point at `-k` of `source`: the point listed at the fractional vector `fractional`
    /// (Cartesian `k`, weight `weight`), every block conjugated. A spin-orbit term is refused.
    pub fn point<R: mandacaru_math::Real>(
        &self,
        ctx: &Context,
        source: &KPoint<R>,
        fractional: [f64; 3],
        k: [f64; 3],
        weight: R,
    ) -> Result<KPoint<R>> {
        if source.spin_orbit.is_some() {
            return Err(Error::Unsupported(
                "the spin-orbit term of a crystal point is not paired by conjugation".into(),
            ));
        }
        Ok(KPoint {
            k,
            fractional,
            weight,
            psi: self.samples(ctx, &source.psi)?,
            overlap: self.operator(&source.overlap)?,
            fixed: self.operator(&source.fixed)?,
            projections: self.projections(&source.projections)?,
            dual_projections: source
                .dual_projections
                .as_ref()
                .map(|c| self.projections(c))
                .transpose()?,
            lowdin: self.operator(&source.lowdin)?,
            spin_orbit: None,
        })
    }
}
