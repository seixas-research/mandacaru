use super::{integrals::Eri, invalid};
use crate::quantum::{
    algebra::Term, factorized_measurement::FactorizedMeasurement, Encoding, Operator,
    QuantumProblem, Space, C64,
};
use crate::{product, Buffer, Context, Reservation, Result};
use nalgebra::DMatrix;

pub fn four(ctx: &Context, eri: &Eri, coefficients: [&DMatrix<C64>; 4]) -> Result<Buffer<C64>> {
    let m = eri.m();
    let sizes = coefficients.map(DMatrix::ncols);
    let [np, nq, nr, ns] = sizes;
    let n = *sizes.iter().max().unwrap();
    if coefficients.iter().any(|c| c.nrows() != m) {
        return Err(invalid("MO transformation dimensions disagree"));
    }
    if let Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let mut out = four(ctx, base, coefficients)?;
        let _work = ctx.reserve(product(&[n.max(m), n.max(m), 16, 8])?)?;
        for (weight, factor) in correction.iter() {
            let left = factor.block(coefficients[0], coefficients[2]);
            let right = factor.block(coefficients[1], coefficients[3]);
            for p in 0..np {
                for q in 0..nq {
                    for r in 0..nr {
                        for s in 0..ns {
                            out.as_mut_slice()[((p * nq + q) * nr + r) * ns + s] +=
                                weight * left[(p, r)] * right[(q, s)];
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    if let Some(rank) = eri.factor_count() {
        let _work = ctx.reserve(product(&[n.max(m), n.max(m), 16, 8])?)?;
        let mut out = ctx.allocate::<C64>(product(&sizes)?)?;
        for column in 0..rank {
            let b = eri.factor(column).map(|v| C64::new(v, 0.));
            let left = coefficients[0].adjoint() * &b * coefficients[2];
            let right = coefficients[1].adjoint() * b * coefficients[3];
            for p in 0..np {
                for q in 0..nq {
                    for r in 0..nr {
                        for s in 0..ns {
                            out.as_mut_slice()[((p * nq + q) * nr + r) * ns + s] +=
                                left[(p, r)] * right[(q, s)];
                        }
                    }
                }
            }
        }
        return Ok(out);
    }
    let mut current = ctx.allocate::<C64>(product(&[np, m, m, m])?)?;
    for p in 0..np {
        for b in 0..m {
            for c in 0..m {
                for d in 0..m {
                    current.as_mut_slice()[((p * m + b) * m + c) * m + d] = (0..m)
                        .map(|a| coefficients[0][(a, p)].conj() * eri.value(a, b, c, d))
                        .sum();
                }
            }
        }
    }
    let shapes = [[np, m, m, m], [np, nq, m, m], [np, nq, nr, m], sizes];
    for axis in 1..4 {
        let old = shapes[axis - 1];
        let new = shapes[axis];
        let mut next = ctx.allocate::<C64>(product(&new)?)?;
        for flat in 0..next.as_slice().len() {
            let mut index = [0; 4];
            let mut cursor = flat;
            for a in (0..4).rev() {
                index[a] = cursor % new[a];
                cursor /= new[a];
            }
            let target = index[axis];
            let mut value = C64::default();
            for source in 0..m {
                index[axis] = source;
                let old_flat =
                    ((index[0] * old[1] + index[1]) * old[2] + index[2]) * old[3] + index[3];
                let c = coefficients[axis][(source, target)];
                value += current.as_slice()[old_flat] * if axis < 2 { c.conj() } else { c };
            }
            next.as_mut_slice()[flat] = value;
        }
        current = next;
    }
    Ok(current)
}
pub struct Model {
    pub m: usize,
    pub particles: [usize; 2],
    pub one: Buffer<C64>,
    pub two: Buffer<C64>,
    pub constant: f64,
    pub spinor: bool,
    pub orbital_indices: Vec<usize>,
    pub frozen_indices: Vec<usize>,
    /// Full source-MO rotation, shared by reduced models and density views.
    pub orbital_rotation: Option<std::sync::Arc<OrbitalRotation>>,
    /// Complex crystal-momentum Bloch orbitals (`m_full x m_full` or `m_full x active`)
    /// when built with `crystal_orbitals="k-space"`.
    pub bloch_orbitals: Option<DMatrix<C64>>,
    pub orbital_symmetry_sets: Vec<Vec<usize>>,
    /// Verified Abelian crystal point-/space-group orbital characters for active orbitals.
    pub crystal_point_symmetry: Option<crate::quantum::CrystalPointSymmetry>,
    /// The double-factorized two-body representation, when the model holds one instead of the
    /// dense tensor; `two` is then empty and every reader of it goes through
    /// [`Model::dense_two`], which refuses by name.
    pub factorized: Option<std::sync::Arc<super::double_factorized::DoubleFactorized>>,
    /// The double-factorized two-body representation of a spinor model
    /// ([`super::spinor_factorized`]), held instead of the dense `(2m)^4` tensor; `two` is then
    /// empty and every reader of it goes through [`Model::dense_two`].
    pub spinor_factorized: Option<std::sync::Arc<super::spinor_factorized::SpinorFactorized>>,
    /// `v_M` (Hartree) of the Hamiltonian the model was built from
    /// ([`super::MolecularIntegrals::exchange_madelung`]): added to the occupied levels of the
    /// model's MP2 denominators; zero for a molecule.
    pub exchange_madelung: f64,
    _memory: Reservation,
}
pub struct OrbitalRotation {
    pub matrix: DMatrix<C64>,
    pub occupations: Vec<f64>,
    pub correlation_energy: f64,
    /// How a local (DLPNO) selection was made; `None` for canonical MP2.
    pub local: Option<super::local_correlation::Selection>,
    pub(crate) _memory: Reservation,
}
impl Model {
    /// The qubit-Hamiltonian document of this model (terms and native term
    /// groups), validated, without a JSON text in between.
    pub fn document(&self, ctx: &Context, mapping: &str) -> Result<crate::persistence::Document> {
        let operator = self.operator(ctx, mapping)?;
        let terms: Vec<_> = operator
            .labels()
            .into_iter()
            .map(|(s, c)| serde_json::json!([s, c.re, c.im]))
            .collect();
        let groups:Vec<_>=operator.decomposition.iter().map(|g|serde_json::json!({"num_qubits":g.n,"terms":g.labels().into_iter().map(|(s,c)|serde_json::json!([s,c.re,c.im])).collect::<Vec<_>>()})).collect();
        let mut value = serde_json::json!({"format":"mandacaru-qubit-hamiltonian","version":1 + u64::from(self.spinor),"num_qubits":operator.n,"mapping":mapping,"num_particles":self.particles,"n_spatial_orbitals":self.m,"metadata":{"energy_unit":"Ha","source_engine":"rust","groups":groups},"terms":terms});
        if self.spinor {
            value["metadata"]["spinor"] = true.into();
        }
        if let Some(record) = self.two_body_record() {
            value["metadata"]["two_body"] = record;
        }
        crate::persistence::Document::from_value(ctx, value, crate::persistence::HAMILTONIAN)
    }
    pub fn save(&self, ctx: &Context, path: &std::path::Path, mapping: &str) -> Result<()> {
        self.document(ctx, mapping)?.save(path)
    }
    /// Writes the same document as Parquet, atomically, straight from the
    /// operator: no JSON payload is built, so the memory is the term list and
    /// the three columns, not a JSON tree of every term (twice, with the
    /// groups). The file equals `document(..).save_parquet(..)`.
    pub fn save_parquet(
        &self,
        ctx: &Context,
        path: &std::path::Path,
        mapping: &str,
        codec: crate::parquet::Codec,
    ) -> Result<()> {
        use std::fmt::Write as _;
        let operator = self.operator(ctx, mapping)?;
        let text = |label: &str, c: &C64| {
            serde_json::to_string(&(label, c.re, c.im)).map_err(|e| invalid(e.to_string()))
        };
        // Compact JSON of {"energy_unit","groups","source_engine"}, keys in
        // the order serde_json gives a map.
        let mut metadata_json = String::from(r#"{"energy_unit":"Ha","groups":["#);
        for (i, group) in operator.decomposition.iter().enumerate() {
            if i > 0 {
                metadata_json.push(',');
            }
            write!(metadata_json, r#"{{"num_qubits":{},"terms":["#, group.n)
                .map_err(|e| invalid(e.to_string()))?;
            for (j, (label, c)) in group.labels().into_iter().enumerate() {
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(invalid("real coefficient must be finite"));
                }
                if j > 0 {
                    metadata_json.push(',');
                }
                metadata_json.push_str(&text(&label, &c)?);
            }
            metadata_json.push_str("]}");
        }
        metadata_json.push_str(r#"],"source_engine":"rust""#);
        if self.spinor {
            metadata_json.push_str(r#","spinor":true"#);
        }
        if let Some(record) = self.two_body_record() {
            metadata_json.push_str(r#","two_body":"#);
            metadata_json
                .push_str(&serde_json::to_string(&record).map_err(|e| invalid(e.to_string()))?);
        }
        metadata_json.push('}');
        let terms = operator
            .labels()
            .into_iter()
            .map(|(label, c)| (label, c.re, c.im))
            .collect();
        let table = crate::snapshot_table::table_from_terms(
            ctx,
            &crate::snapshot_table::TermsHeader {
                num_qubits: operator.n,
                mapping,
                num_particles: Some(self.particles),
                n_spatial_orbitals: Some(self.m),
                spinor: self.spinor,
                metadata_json,
            },
            terms,
        )?;
        crate::parquet::write_table(
            ctx,
            path,
            &table,
            &crate::parquet::WriteOptions {
                codec,
                ..crate::parquet::WriteOptions::default()
            },
        )
    }
    pub fn new(
        ctx: &Context,
        m: usize,
        particles: [usize; 2],
        one: Buffer<C64>,
        two: Buffer<C64>,
        constant: f64,
        spinor: bool,
    ) -> Result<Self> {
        let n = if spinor { 2 * m } else { m };
        if one.as_slice().len() != product(&[n, n])?
            || two.as_slice().len() != product(&[n, n, n, n])?
            || particles.iter().any(|p| *p > m)
            || !constant.is_finite()
        {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Ok(Self {
            m,
            particles,
            one,
            two,
            constant,
            spinor,
            orbital_indices: (0..n).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            factorized: None,
            spinor_factorized: None,
            exchange_madelung: 0.,
            _memory: ctx.reserve(product(&[n, n, 64])?)?,
        })
    }
    /// A spin-free model whose two-body part is the double factorization `factorized` (no
    /// `n^4` tensor is held).
    pub fn double_factorized(
        ctx: &Context,
        particles: [usize; 2],
        one: Buffer<C64>,
        factorized: super::double_factorized::DoubleFactorized,
        constant: f64,
    ) -> Result<Self> {
        let m = factorized.n;
        if one.as_slice().len() != product(&[m, m])?
            || particles.iter().any(|p| *p > m)
            || !constant.is_finite()
        {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Ok(Self {
            m,
            particles,
            one,
            two: ctx.allocate(0)?,
            constant,
            spinor: false,
            orbital_indices: (0..m).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            factorized: Some(std::sync::Arc::new(factorized)),
            spinor_factorized: None,
            exchange_madelung: 0.,
            _memory: ctx.reserve(product(&[m, m, 64])?)?,
        })
    }
    /// A spinor model whose two-body part is the double factorization `factorized` (no `(2m)^4`
    /// tensor is held); `one` is `n x n` over its `n = 2m` spinors.
    pub fn spinor_double_factorized(
        ctx: &Context,
        particles: [usize; 2],
        one: Buffer<C64>,
        factorized: super::spinor_factorized::SpinorFactorized,
        constant: f64,
    ) -> Result<Self> {
        let n = factorized.n;
        if n % 2 != 0
            || one.as_slice().len() != product(&[n, n])?
            || particles.iter().any(|p| *p > n / 2)
            || !constant.is_finite()
        {
            return Err(invalid("invalid molecular model dimensions or occupation"));
        }
        Ok(Self {
            m: n / 2,
            particles,
            one,
            two: ctx.allocate(0)?,
            constant,
            spinor: true,
            orbital_indices: (0..n).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            factorized: None,
            spinor_factorized: Some(std::sync::Arc::new(factorized)),
            exchange_madelung: 0.,
            _memory: ctx.reserve(product(&[n, n, 64])?)?,
        })
    }
    /// The `metadata.two_body` record a saved Hamiltonian carries for a double-factorized
    /// model (energies in eV, see [`crate::persistence::TwoBodyRecord`]); a dense one has none.
    fn two_body_record(&self) -> Option<serde_json::Value> {
        let (truncation, bound) = match (&self.factorized, &self.spinor_factorized) {
            (Some(f), _) => (f.truncation, f.error_bound),
            (None, Some(f)) => (f.truncation, f.error_bound),
            (None, None) => return None,
        };
        Some(serde_json::json!({
            "representation": "double-factorized",
            "truncation_ev": truncation * crate::units::HARTREE_TO_EV,
            "error_bound_ev": bound * crate::units::HARTREE_TO_EV,
        }))
    }
    /// The name of the two-body representation: `"dense"` or `"double-factorized"`.
    pub fn representation(&self) -> &'static str {
        if self.factorized.is_some() || self.spinor_factorized.is_some() {
            "double-factorized"
        } else {
            "dense"
        }
    }
    /// Refuses a double-factorized model by name (`what` says who asked): for a reader of
    /// every tensor element. The analytic forces ask [`Self::require_factorized_force`] instead.
    pub fn require_dense(&self, what: &str) -> Result<()> {
        if self.factorized.is_some() || self.spinor_factorized.is_some() {
            return Err(crate::Error::Unsupported(format!(
                "{what} needs the dense two-body representation, and this model holds the \
                 double-factorized one; use two_body representation 'dense'"
            )));
        }
        Ok(())
    }
    /// Refuses the analytic force of a double-factorized model where its derivative does not
    /// exist (`supercell`: the integrals are a PAW-LCAO supercell's). On a molecule every route
    /// has it: at a truncation of exactly 0 the model equals the dense one, and the pivot-side
    /// derivative of the truncated leaves (`cholesky_force`, `FACTORIZED_FORCES_PLAN.md` FF-4c and
    /// FF-5) covers a truncation above zero, for the state-vector, subspace and device routes,
    /// closed-shell and unrestricted. On a supercell the Cholesky factors are stored per
    /// translation orbit ([`Eri::Translated`]), whose derivative is not implemented: a model that
    /// drops pairs (a truncation above zero, or a replayed kept set that cuts) is refused, while a
    /// truncation of 0 takes the dense route and equals it. A model over complex Bloch orbitals is
    /// refused at every truncation: its density is lifted to a dense canonical view with no
    /// factorization, so the force would silently be the dense one.
    pub fn require_factorized_force(&self, supercell: bool) -> Result<()> {
        let Some(f) = &self.factorized else {
            return Ok(());
        };
        if self.bloch_orbitals.is_some() {
            return Err(crate::Error::Unsupported(
                "an analytic force of a double-factorized model over complex Bloch orbitals \
                 (crystal_orbitals='k-space') is not implemented: its densities are lifted to the \
                 real canonical orbitals of the supercell, which carry no factorization; use \
                 two_body representation 'dense'"
                    .into(),
            ));
        }
        if supercell && (f.truncation != 0. || f.cut) {
            return Err(crate::Error::Unsupported(format!(
                "an analytic force of a double-factorized PAW supercell model needs the dense \
                 two-body representation or a truncation of exactly 0, and this model's truncation \
                 is {:.3e} eV{}: its Cholesky factors are stored per translation orbit \
                 (Eri::Translated), whose derivative is not implemented; use two_body \
                 representation 'dense' or truncation 0",
                f.truncation * crate::units::HARTREE_TO_EV,
                if f.truncation == 0. {
                    " with a replayed kept set that drops pairs"
                } else {
                    ""
                }
            )));
        }
        Ok(())
    }
    /// The dense two-body tensor, for a reader that needs every element; refuses a
    /// double-factorized model by name rather than densifying it.
    pub fn dense_two(&self, what: &str) -> Result<&[C64]> {
        self.require_dense(what)?;
        Ok(self.two.as_slice())
    }
    /// Frozen core and active subspace of a spinor model by Kramers pairs: pair `k` is the model
    /// slots `k` and `m + k`, the reference spinors `2k` and `2k + 1`. A frozen pair is fully
    /// occupied; every occupied pair (the half-filled one of an odd electron count included) is
    /// frozen or active, so the reference determinant keeps its slot layout. The one-body part
    /// takes `sum_i (g_piqi - g_piiq)` of the core spinors `i` and the constant `sum_i h_ii + 1/2
    /// sum_ij (g_ijij - g_ijji)`: a spinor has no spin factor.
    fn reduce_pairs(&self, ctx: &Context, frozen: &[usize], active: &[usize]) -> Result<Self> {
        let m = self.m;
        let electrons = self.particles[0] + self.particles[1];
        let mut seen = vec![false; m];
        for &k in frozen.iter().chain(active) {
            if k >= m || seen[k] {
                return Err(invalid(
                    "frozen/active Kramers pairs must be distinct valid pair indices",
                ));
            }
            seen[k] = true;
        }
        if active.is_empty()
            || frozen.iter().any(|&k| 2 * k + 1 >= electrons)
            || (0..electrons.div_ceil(2)).any(|k| !seen[k])
        {
            return Err(invalid(
                "a frozen Kramers pair must be fully occupied, every occupied pair must be frozen or active, and the active space must be nonempty",
            ));
        }
        let two = self.dense_two("a frozen-core reduction of the model")?;
        let n = 2 * m;
        let core: Vec<usize> = frozen
            .iter()
            .copied()
            .chain(frozen.iter().map(|&k| m + k))
            .collect();
        let slots: Vec<usize> = active
            .iter()
            .copied()
            .chain(active.iter().map(|&k| m + k))
            .collect();
        let h = |p: usize, q: usize| self.one.as_slice()[p * n + q];
        let g = |p: usize, q: usize, r: usize, s: usize| two[((p * n + q) * n + r) * n + s];
        let mut constant = self.constant;
        for &i in &core {
            constant += h(i, i).re;
            for &j in &core {
                constant += 0.5 * (g(i, j, i, j) - g(i, j, j, i)).re;
            }
        }
        let size = slots.len();
        let mut one = ctx.allocate(product(&[size, size])?)?;
        let mut reduced = ctx.allocate(product(&[size, size, size, size])?)?;
        for (a, &p) in slots.iter().enumerate() {
            for (b, &q) in slots.iter().enumerate() {
                one.as_mut_slice()[a * size + b] = h(p, q)
                    + core
                        .iter()
                        .map(|&i| g(p, i, q, i) - g(p, i, i, q))
                        .sum::<C64>();
                for (c, &r) in slots.iter().enumerate() {
                    for (d, &s) in slots.iter().enumerate() {
                        reduced.as_mut_slice()[((a * size + b) * size + c) * size + d] =
                            g(p, q, r, s);
                    }
                }
            }
        }
        let rest = electrons - core.len();
        let mut result = Self::new(
            ctx,
            active.len(),
            [rest.div_ceil(2), rest / 2],
            one,
            reduced,
            constant,
            true,
        )?;
        result.exchange_madelung = self.exchange_madelung;
        result.orbital_indices = slots.iter().map(|&i| self.orbital_indices[i]).collect();
        result.frozen_indices = self
            .frozen_indices
            .iter()
            .copied()
            .chain(core.iter().map(|&i| self.orbital_indices[i]))
            .collect();
        Ok(result)
    }
    /// Frozen doubly occupied spatial orbitals and an explicit active subspace; on a spinor model
    /// the indices are Kramers pairs ([`Self::reduce_pairs`]).
    pub fn reduce(&self, ctx: &Context, frozen: &[usize], active: &[usize]) -> Result<Self> {
        if active.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("active orbital indices must be strictly ascending so reference occupations keep their order"));
        }
        if self.spinor {
            return self.reduce_pairs(ctx, frozen, active);
        }
        let two = self.dense_two("a frozen-core reduction of the model")?;
        let mut seen = vec![false; self.m];
        for &i in frozen.iter().chain(active) {
            if i >= self.m || seen[i] {
                return Err(invalid(
                    "frozen/active orbitals must be distinct valid indices",
                ));
            }
            seen[i] = true;
        }
        if frozen
            .iter()
            .any(|&i| i >= self.particles[0].min(self.particles[1]))
            || active.is_empty()
            || frozen.len() > self.particles[0].min(self.particles[1])
        {
            return Err(invalid(
                "frozen core requires doubly occupied orbitals and a nonempty active space",
            ));
        }
        if (0..self.particles[0].max(self.particles[1])).any(|i| !seen[i]) {
            return Err(invalid("occupied orbitals must be frozen or active"));
        }
        let m = self.m;
        let n = active.len();
        let h = |p, q| self.one.as_slice()[p * m + q];
        let g = |p, q, r, s| two[((p * m + q) * m + r) * m + s];
        let mut constant = self.constant;
        for &i in frozen {
            constant += 2. * h(i, i).re;
            for &j in frozen {
                constant += (2. * g(i, j, i, j) - g(i, j, j, i)).re;
            }
        }
        let mut one = ctx.allocate(product(&[n, n])?)?;
        let mut two = ctx.allocate(product(&[n, n, n, n])?)?;
        for (a, &p) in active.iter().enumerate() {
            for (b, &q) in active.iter().enumerate() {
                one.as_mut_slice()[a * n + b] = h(p, q)
                    + frozen
                        .iter()
                        .map(|&i| 2. * g(p, i, q, i) - g(p, i, i, q))
                        .sum::<C64>();
                for (c, &r) in active.iter().enumerate() {
                    for (d, &s) in active.iter().enumerate() {
                        two.as_mut_slice()[((a * n + b) * n + c) * n + d] = g(p, q, r, s);
                    }
                }
            }
        }
        let mut result = Self::new(
            ctx,
            n,
            [
                self.particles[0] - frozen.len(),
                self.particles[1] - frozen.len(),
            ],
            one,
            two,
            constant,
            false,
        )?;
        result.exchange_madelung = self.exchange_madelung;
        result.orbital_indices = active.iter().map(|&i| self.orbital_indices[i]).collect();
        result.frozen_indices = self
            .frozen_indices
            .iter()
            .copied()
            .chain(frozen.iter().map(|&i| self.orbital_indices[i]))
            .collect();
        result.orbital_rotation = self.orbital_rotation.clone();
        result.bloch_orbitals = self.bloch_orbitals.clone();
        result.orbital_symmetry_sets = self.orbital_symmetry_sets.clone();
        result.crystal_point_symmetry = self.crystal_point_symmetry.clone();
        Ok(result)
    }
    /// Lightweight descriptor holding only orbital index sets on `0..m` for canonical CPHF relaxation.
    pub(super) fn canonical_view(ctx: &Context, m: usize, particles: [usize; 2]) -> Result<Self> {
        Ok(Self {
            m,
            particles,
            one: ctx.allocate(0)?,
            two: ctx.allocate(0)?,
            constant: 0.,
            spinor: false,
            orbital_indices: (0..m).collect(),
            frozen_indices: vec![],
            orbital_rotation: None,
            bloch_orbitals: None,
            orbital_symmetry_sets: Vec::new(),
            crystal_point_symmetry: None,
            factorized: None,
            spinor_factorized: None,
            exchange_madelung: 0.,
            _memory: ctx.reserve(64)?,
        })
    }
    pub fn fermion_terms(&self) -> Result<Vec<(Vec<(usize, bool)>, C64)>> {
        let two = self.dense_two("the fermion term list")?;
        let mut out = vec![(vec![], C64::new(self.constant, 0.))];
        let n = if self.spinor { 2 * self.m } else { self.m };
        for p in 0..n {
            for q in 0..n {
                let h = self.one.as_slice()[p * n + q];
                if h.norm() > 1e-12 {
                    for spin in 0..if self.spinor { 1 } else { 2 } {
                        out.push((vec![(p + spin * n, true), (q + spin * n, false)], h));
                    }
                }
                for r in 0..n {
                    for s in 0..n {
                        let g = two[((p * n + q) * n + r) * n + s];
                        if g.norm() > 1e-12 {
                            for alpha in 0..if self.spinor { 1 } else { 2 } {
                                for beta in 0..if self.spinor { 1 } else { 2 } {
                                    out.push((
                                        vec![
                                            (p + alpha * n, true),
                                            (q + beta * n, true),
                                            (s + beta * n, false),
                                            (r + alpha * n, false),
                                        ],
                                        0.5 * g,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
    pub fn operator(&self, ctx: &Context, mapping: &str) -> Result<Operator> {
        if self.spinor && mapping == "parity_reduced" {
            return Err(invalid("GHF spinors do not have a fixed alpha parity"));
        }
        let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
        if let Some(factorized) = &self.factorized {
            return factorized.operator(ctx, &encoding, self.one.as_slice(), self.constant);
        }
        if let Some(factorized) = &self.spinor_factorized {
            return factorized.operator(ctx, &encoding, self.one.as_slice(), self.constant);
        }
        // Budget the finite polynomial expansion before constructing it.
        let _terms = ctx.reserve(product(&[
            2 * self.m,
            2 * self.m,
            2 * self.m,
            2 * self.m,
            384,
        ])?)?;
        let mut terms = Vec::new();
        let mut groups = [Vec::new(), Vec::new()];
        for (ladders, coefficient) in self.fermion_terms()? {
            let mapped = encoding.monomial(ctx, &ladders)?;
            let entries: Vec<_> = mapped
                .terms
                .iter()
                .map(|t| Term {
                    coefficient: t.coefficient * coefficient,
                    ..*t
                })
                .collect();
            if !ladders.is_empty() {
                groups[usize::from(ladders.len() == 4)].extend_from_slice(&entries);
            }
            terms.extend(entries);
        }
        let mut operator = Operator::from_terms(ctx, encoding.n_qubits(), terms)?;
        for terms in groups {
            let group = Operator::from_terms(ctx, encoding.n_qubits(), terms)?;
            if !group.terms.is_empty() {
                operator.decomposition.push(group);
            }
        }
        Ok(operator)
    }
    /// The `O(M)` basis-rotation measurement plan of this model's energy: its double
    /// factorization, Jordan-Wigner, with the Givens networks and the diagonal observables.
    /// Refuses a spinor model and complex integrals (the scheme is spin-free and real).
    pub fn factorized_measurement(&self, ctx: &Context) -> Result<FactorizedMeasurement> {
        if self.spinor {
            return Err(invalid(
                "the factorized measurement needs a spin-free model; this one is a spinor",
            ));
        }
        let (one, two) = (
            self.one.as_slice(),
            self.dense_two("measurement_scheme='double-factorized'")?,
        );
        let scale = one.iter().chain(two).fold(1., |a: f64, c| a.max(c.norm()));
        if one.iter().chain(two).any(|c| c.im.abs() > 1e-10 * scale) {
            return Err(invalid(
                "the factorized measurement needs real integrals; this model has an imaginary part",
            ));
        }
        let h: Vec<f64> = one.iter().map(|c| c.re).collect();
        let eri: Vec<f64> = two.iter().map(|c| c.re).collect();
        FactorizedMeasurement::from_integrals(ctx, self.m, &h, &eri, self.constant)
    }
    pub fn problem(
        &self,
        ctx: &Context,
        mapping: &str,
        sector: bool,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem> {
        let space = if sector {
            Space::Sector
        } else {
            Space::Register
        };
        self.problem_in(ctx, mapping, space, dense, singles)
    }
    /// The quantum problem of this model in `space` (see [`Space`]).
    ///
    /// For two-component GHF / spinor models (`spinor = true`), occupies `n_e = particles[0] +
    /// particles[1]` lowest spinor orbitals in canonical `[0..n_a, m..m+n_b]` slots, builds the
    /// total-electron-number sector (or register/Pauli space) with the `"spin-orbit"` pool, and
    /// applies any double-group [`CrystalPointSymmetry`].
    pub fn problem_in(
        &self,
        ctx: &Context,
        mapping: &str,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem> {
        if self.spinor {
            if mapping == "parity_reduced" {
                return Err(invalid("GHF spinors do not have a fixed alpha parity"));
            }
            let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
            let h = self.operator(ctx, mapping)?;
            let mut prob = QuantumProblem::spinor_in(ctx, encoding, h, space, dense, singles)?;
            if let Some(sym) = &self.crystal_point_symmetry {
                prob = prob.with_point_symmetry(sym)?;
            }
            return Ok(prob);
        }
        let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
        let h = self.operator(ctx, mapping)?;
        QuantumProblem::new_in(ctx, encoding, h, space, dense, singles)
    }

    /// Return `true` iff every non-negligible 1- and 2-body matrix element of this active model
    /// conserves unit-modulus orbital characters `chars` (`len == m`, or `2 * m` for spinors).
    pub fn conserves_point_characters(&self, chars: &[C64]) -> bool {
        let m = if self.spinor { 2 * self.m } else { self.m };
        if chars.len() != m {
            return false;
        }
        let one = self.one.as_slice();
        for p in 0..m {
            for q in 0..m {
                if one[p * m + q].norm() > 1e-8
                    && (chars[p].conj() * chars[q] - C64::new(1., 0.)).norm() > 1e-4
                {
                    return false;
                }
            }
        }
        if let Some(df) = &self.factorized {
            let leaves: Vec<(f64, DMatrix<f64>)> =
                df.leaves.iter().map(|l| (l.sign, l.matrix())).collect();
            for p in 0..m {
                for r in 0..m {
                    for q in 0..m {
                        for s in 0..m {
                            let val: f64 = leaves
                                .iter()
                                .map(|(sign, mat)| sign * mat[(p, r)] * mat[(q, s)])
                                .sum();
                            if val.abs() > 1e-8
                                && (chars[p].conj() * chars[q].conj() * chars[r] * chars[s]
                                    - C64::new(1., 0.))
                                .norm()
                                    > 1e-4
                            {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }
        let two = self.two.as_slice();
        if two.len() != m * m * m * m {
            return false;
        }
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        let idx = ((p * m + q) * m + r) * m + s;
                        if two[idx].norm() > 1e-8
                            && (chars[p].conj() * chars[q].conj() * chars[r] * chars[s]
                                - C64::new(1., 0.))
                            .norm()
                                > 1e-4
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}
