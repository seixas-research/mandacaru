use super::*;

/// The Lehmann spectral function of a correlated supercell state at the mesh points:
/// `A_{nu nu}(k, omega)` for every primitive orbital `nu` (the diagonal of the spectral
/// matrix in the Lowdin orbitals of the primitive cell), both spins.
pub struct BlochSpectral {
    pub kpoints: Vec<[f64; 3]>,
    pub n_primitive: usize,
    /// `parts[k * n_primitive + nu]`.
    pub parts: crate::spectral::Spectral,
}

/// `A(k, omega)` of `state` (occupation form, the model's spin-orbital order) in the supercell
/// model `model` built on the orbitals of `mean_field`. The model must span every supercell
/// orbital with no frozen core and no rotation, since the Bloch operators are expansions over
/// all of them; `kpoints` must be mesh points (the commensurate ones are the only ones a
/// supercell state resolves).
pub fn bloch_spectral(
    ctx: &Context,
    integrals: &MolecularIntegrals,
    mean_field: &crate::MeanField,
    model: &crate::transform::Model,
    state: &crate::spectral::OccupationState,
    kpoints: &[[f64; 3]],
    krylov: usize,
) -> Result<BlochSpectral> {
    let supercell = integrals.supercell.as_ref().ok_or_else(|| {
        invalid("a spectral function on the Brillouin zone needs a periodic supercell calculation")
    })?;
    let m = integrals.m();
    // A spinor model lists its 2m spinors.
    let side = if model.spinor { 2 * m } else { m };
    let full: Vec<usize> = (0..side).collect();
    if model.m != m
        || !model.frozen_indices.is_empty()
        || model.orbital_rotation.is_some()
        || model.orbital_indices != full
    {
        return Err(invalid(
            "the spectral function needs the full orbital space of the supercell: run without active_space",
        ));
    }
    if mean_field.model_orbitals.shape() != (side, side) {
        return Err(invalid("the mean field does not span the supercell basis"));
    }
    for k in kpoints {
        mandacaru_math::finite(k, "k-point")?;
        for axis in 0..3 {
            let x = k[axis] * supercell.mesh[axis] as f64;
            if (x - x.round()).abs() > 1e-9 {
                return Err(invalid(format!(
                    "k = {k:?} is not a point of the {}x{}x{} mesh: a supercell state resolves the spectral function at its commensurate k-points only",
                    supercell.mesh[0], supercell.mesh[1], supercell.mesh[2]
                )));
            }
        }
    }
    let cells = supercell.orbital_cells(&integrals.basis)?;
    if model.spinor {
        // A spin-orbit crystal: the Bloch orbital `(k, nu)` of each spin is an expansion over the
        // model's `2m` spinors, through the spin block of their Lowdin coefficients.
        let spinors = model
            .bloch_orbitals
            .as_ref()
            .unwrap_or(&mean_field.model_orbitals);
        let blocks: Vec<Vec<DMatrix<C64>>> = (0..2)
            .map(|s| {
                let rows = spinors.rows(s * m, m).into_owned();
                supercell.bloch_operators(&cells, &rows, kpoints)
            })
            .collect::<Result<_>>()?;
        let mut rows = Vec::with_capacity(kpoints.len() * cells.n_primitive);
        for k in 0..kpoints.len() {
            for nu in 0..cells.n_primitive {
                let row = |s: usize| {
                    (0..2 * m)
                        .map(|p| blocks[s][k][(nu, p)])
                        .collect::<Vec<_>>()
                };
                rows.push([row(0), row(1)]);
            }
        }
        let electrons = model.particles[0] + model.particles[1];
        let parts = ctx
            .run(|| crate::spectral::lehmann_spinor(ctx, model, electrons, state, &rows, krylov))?;
        return Ok(BlochSpectral {
            kpoints: kpoints.to_vec(),
            n_primitive: cells.n_primitive,
            parts,
        });
    }
    let orbitals = model
        .bloch_orbitals
        .as_ref()
        .unwrap_or(&mean_field.model_orbitals);
    let operators = supercell.bloch_operators(&cells, orbitals, kpoints)?;
    let mut rows = Vec::with_capacity(kpoints.len() * cells.n_primitive);
    for w in &operators {
        for nu in 0..cells.n_primitive {
            rows.push((0..m).map(|p| w[(nu, p)]).collect::<Vec<_>>());
        }
    }
    let parts =
        ctx.run(|| crate::spectral::lehmann(ctx, model, model.particles, state, &rows, krylov))?;
    Ok(BlochSpectral {
        kpoints: kpoints.to_vec(),
        n_primitive: cells.n_primitive,
        parts,
    })
}

impl BlochSpectral {
    /// Per `(k, nu, spin)`, first axis slowest: the energy and weight of the strongest pole of
    /// `A_{nu nu}(k, omega)` (addition and removal together), and the total weight, which is
    /// 1 by the sum rule.
    pub fn summary(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let rows = self.parts.addition.len();
        let mut energy = Vec::with_capacity(rows * 2);
        let mut weight = Vec::with_capacity(rows * 2);
        let mut total = Vec::with_capacity(rows * 2);
        for (add, remove) in self.parts.addition.iter().zip(&self.parts.removal) {
            for s in 0..2 {
                let mut best = (f64::NAN, 0f64);
                for poles in [&add[s], &remove[s]] {
                    for (e, w) in poles.energies.iter().zip(&poles.weights) {
                        if *w > best.1 {
                            best = (*e, *w);
                        }
                    }
                }
                energy.push(best.0);
                weight.push(best.1);
                total.push(add[s].weight() + remove[s].weight());
            }
        }
        (energy, weight, total)
    }
}

impl BlochSpectral {
    /// The highest removal pole and the lowest addition pole carrying weight above
    /// `threshold`, over every k, orbital and spin: `-IP` and `-EA` relative to `E0`. Their
    /// midpoint is the chemical potential of the state.
    pub fn edges(&self, threshold: f64) -> (f64, f64) {
        let mut removal = f64::NEG_INFINITY;
        let mut addition = f64::INFINITY;
        for (add, remove) in self.parts.addition.iter().zip(&self.parts.removal) {
            for s in 0..2 {
                for (e, w) in remove[s].energies.iter().zip(&remove[s].weights) {
                    if *w > threshold {
                        removal = removal.max(*e);
                    }
                }
                for (e, w) in add[s].energies.iter().zip(&add[s].weights) {
                    if *w > threshold {
                        addition = addition.min(*e);
                    }
                }
            }
        }
        (removal, addition)
    }

    /// The chemical potential of the state: the midpoint of the two [`edges`](Self::edges).
    pub fn chemical_potential(&self, threshold: f64) -> f64 {
        let (removal, addition) = self.edges(threshold);
        0.5 * (removal + addition)
    }

    /// The fundamental gap of the state: the lowest addition pole minus the highest removal pole.
    pub fn gap(&self, threshold: f64) -> f64 {
        let (removal, addition) = self.edges(threshold);
        addition - removal
    }
}

impl BlochSpectral {
    /// `points` energies spanning every pole with `8 eta` of margin on each side.
    pub fn default_axis(&self, eta: f64, points: usize) -> Result<Vec<f64>> {
        if !eta.is_finite() || eta <= 0. || points < 2 {
            return Err(invalid(
                "the axis needs a positive broadening and at least two points",
            ));
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for part in self.parts.addition.iter().chain(&self.parts.removal) {
            for poles in part {
                for e in &poles.energies {
                    low = low.min(*e);
                    high = high.max(*e);
                }
            }
        }
        if !low.is_finite() {
            return Err(invalid("the spectral function has no poles"));
        }
        let (low, high) = (low - 8. * eta, high + 8. * eta);
        Ok((0..points)
            .map(|i| low + (high - low) * i as f64 / (points - 1) as f64)
            .collect())
    }
    /// `(nk, axis)`: the trace of `A(k, omega)` over orbitals and spins, Lorentzian of
    /// half-width `eta` (per energy unit, per cell).
    pub fn broadened(&self, axis: &[f64], eta: f64) -> Result<Vec<f64>> {
        let n = self.n_primitive;
        let mut out = Vec::with_capacity(self.kpoints.len() * axis.len());
        for k in 0..self.kpoints.len() {
            let mut parts = Vec::with_capacity(4 * n);
            for row in k * n..(k + 1) * n {
                for s in 0..2 {
                    parts.push(&self.parts.addition[row][s]);
                    parts.push(&self.parts.removal[row][s]);
                }
            }
            out.extend(crate::spectral::lorentzian(&parts, axis, eta)?);
        }
        Ok(out)
    }
}

impl crate::MeanField {
    /// The `k`-space Bloch model of a generalized (spinor) reference of a spin-orbit crystal: the
    /// Bloch sums of each spin block (`I2 x U`) block-diagonalize its `2m x 2m` Fock by crystal
    /// momentum (checked; spin-orbit coupling conserves it, not the spin), each `2n x 2n` block
    /// gives `2n` Bloch spinors of one momentum, sorted by energy, and the model is built on them
    /// with one momentum label per spinor. The full space with a dense two-body only: an active
    /// space and a factorized two-body are refused by name, and no crystal point symmetry is
    /// attached (a spinor needs the double group).
    fn spinor_bloch_model(
        &self,
        integrals: &MolecularIntegrals,
        specification: Option<&str>,
        representation: crate::double_factorized::Representation,
    ) -> Result<(
        Arc<crate::transform::Model>,
        mandacaru_algebra::CrystalMomentum,
    )> {
        use crate::double_factorized::Representation;
        if specification.is_some() || !matches!(representation, Representation::Dense) {
            return Err(mandacaru_math::Error::Unsupported(
                "crystal_orbitals='k-space' on a spin-orbit crystal takes the full space with a \
                 dense two-body: an active space or a factorized two-body runs with \
                 crystal_orbitals='real-space'"
                    .into(),
            ));
        }
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let supercell = integrals.supercell.as_ref().ok_or_else(|| {
            invalid("crystal_orbitals='k-space' needs a periodic supercell calculation")
        })?;
        let m = integrals.m();
        let cells = supercell.orbital_cells(&integrals.basis)?;
        let (np, mesh) = (cells.n_primitive, supercell.mesh);
        let nk = supercell.n_cells();
        if self.model_orbitals.shape() != (2 * m, 2 * m)
            || self.energies.len() != 1
            || self.energies[0].len() != 2 * m
        {
            return Err(invalid(
                "the spinor mean field does not span the supercell basis",
            ));
        }
        // `I2 x U`: column `s m + q n + b` is the Bloch sum of primitive orbital `b`, momentum `q`,
        // spin `s`.
        let translations = supercell.cell_translations();
        let norm = 1. / (nk as f64).sqrt();
        let mut u = DMatrix::<C64>::zeros(2 * m, 2 * m);
        let mut momenta = Vec::with_capacity(nk);
        for q0 in 0..mesh[0] {
            for q1 in 0..mesh[1] {
                for q2 in 0..mesh[2] {
                    let q = momenta.len();
                    momenta.push([q0, q1, q2]);
                    for mu in 0..m {
                        let t = translations[cells.cell[mu]];
                        let phase = 2.
                            * PI
                            * (q0 as f64 * t[0] / mesh[0] as f64
                                + q1 as f64 * t[1] / mesh[1] as f64
                                + q2 as f64 * t[2] / mesh[2] as f64);
                        for s in 0..2 {
                            u[(s * m + mu, s * m + q * np + cells.orbital[mu])] =
                                C64::from_polar(norm, phase);
                        }
                    }
                }
            }
        }
        let levels = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            2 * m,
            self.energies[0].iter().map(|v| C64::new(*v, 0.)),
        ));
        let fock = u.adjoint() * &self.model_orbitals * levels * self.model_orbitals.adjoint() * &u;
        let momentum_of = |r: usize| (r % m) / np;
        for r in 0..2 * m {
            for c in 0..2 * m {
                if momentum_of(r) != momentum_of(c) && fock[(r, c)].norm() > 1e-6 {
                    return Err(invalid(
                        "the spinor mean-field Fock matrix breaks crystal translation symmetry across k-blocks",
                    ));
                }
            }
        }
        let mut orbitals = Vec::with_capacity(2 * m);
        for (q, &k) in momenta.iter().enumerate() {
            let slots: Vec<usize> = (0..2)
                .flat_map(|s| (0..np).map(move |b| s * m + q * np + b))
                .collect();
            let block = DMatrix::from_fn(2 * np, 2 * np, |i, j| fock[(slots[i], slots[j])]);
            let (values, vectors) = eigen((&block + block.adjoint()) * C64::new(0.5, 0.))?;
            for b in 0..2 * np {
                let column: Vec<C64> = (0..2 * m)
                    .map(|row| {
                        slots
                            .iter()
                            .enumerate()
                            .map(|(i, &slot)| u[(row, slot)] * vectors[(i, b)])
                            .sum()
                    })
                    .collect();
                orbitals.push((values[b], k, b, column));
            }
        }
        orbitals.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut bloch = DMatrix::<C64>::zeros(2 * m, 2 * m);
        let mut labels = Vec::with_capacity(2 * m);
        for (column, (_, k, _, values)) in orbitals.into_iter().enumerate() {
            labels.push([k[0] as i64, k[1] as i64, k[2] as i64]);
            for (row, v) in values.into_iter().enumerate() {
                bloch[(row, column)] = v;
            }
        }
        let mut model = self.build_model_from_orbitals(integrals, &bloch)?;
        model.bloch_orbitals = Some(bloch);
        let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, labels)?;
        Ok((Arc::new(model), momentum))
    }

    /// Builds the `k`-space Bloch [`Model`] and [`CrystalMomentum`] supporting both `rhf` and `uhf`
    /// references as well as optional active-space JSON specifications and two-body representations.
    pub fn bloch_model(
        &self,
        integrals: &MolecularIntegrals,
        specification: Option<&str>,
        representation: crate::double_factorized::Representation,
    ) -> Result<(
        Arc<crate::transform::Model>,
        mandacaru_algebra::CrystalMomentum,
    )> {
        use crate::double_factorized::{DoubleFactorized, Representation};
        use crate::{scf, transform};
        use serde_json::Value;

        if self.method == SpinRep::Spinor {
            return self.spinor_bloch_model(integrals, specification, representation);
        }
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let supercell = integrals.supercell.as_ref().ok_or_else(|| {
            invalid("crystal_orbitals='k-space' needs a periodic supercell calculation")
        })?;
        let m = integrals.m();
        let cells = supercell.orbital_cells(&integrals.basis)?;
        let np = cells.n_primitive;
        let nk = supercell.n_cells();
        let mesh = supercell.mesh;
        if self.model_orbitals.shape() != (m, m)
            || self.energies.is_empty()
            || self.energies[0].len() != m
        {
            return Err(invalid("the mean field does not span the supercell basis"));
        }
        let translations = supercell.cell_translations();
        let norm = 1. / (nk as f64).sqrt();
        let mut u = DMatrix::<C64>::zeros(m, m);
        let mut q_coords = Vec::with_capacity(nk);
        for q0 in 0..mesh[0] {
            for q1 in 0..mesh[1] {
                for q2 in 0..mesh[2] {
                    let q_idx = q_coords.len();
                    q_coords.push([q0, q1, q2]);
                    for mu in 0..m {
                        let t = translations[cells.cell[mu]];
                        let phase = 2.
                            * PI
                            * (q0 as f64 * t[0] / mesh[0] as f64
                                + q1 as f64 * t[1] / mesh[1] as f64
                                + q2 as f64 * t[2] / mesh[2] as f64);
                        u[(mu, q_idx * np + cells.orbital[mu])] = C64::from_polar(norm, phase);
                    }
                }
            }
        }
        let check_bloch_symmetry = |op_bloch: &DMatrix<C64>, label: &str| -> Result<()> {
            for r in 0..m {
                for col in 0..m {
                    if r / np != col / np && op_bloch[(r, col)].norm() > 1e-6 {
                        return Err(invalid(format!(
                            "{label} breaks crystal translation symmetry across k-blocks"
                        )));
                    }
                }
            }
            Ok(())
        };
        let op_bloch = if self.method == SpinRep::Unrestricted {
            if self.densities.len() != 2 {
                return Err(invalid(
                    "unrestricted Bloch model requires alpha and beta densities",
                ));
            }
            let d_alpha = u.adjoint() * &self.densities[0] * &u;
            let d_beta = u.adjoint() * &self.densities[1] * &u;
            check_bloch_symmetry(&d_alpha, "unrestricted alpha density")?;
            check_bloch_symmetry(&d_beta, "unrestricted beta density")?;
            -(d_alpha + d_beta)
        } else {
            let diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                self.energies[0].iter().map(|v| C64::new(*v, 0.)),
            ));
            let f_low = &self.model_orbitals * diag * self.model_orbitals.adjoint();
            let f_bloch = u.adjoint() * f_low * &u;
            check_bloch_symmetry(&f_bloch, "mean-field Fock matrix")?;
            f_bloch
        };
        let mut orbitals = Vec::with_capacity(m);
        for (q_idx, &k) in q_coords.iter().enumerate() {
            let block = op_bloch.view((q_idx * np, q_idx * np), (np, np));
            let herm = (block + block.adjoint()) * C64::new(0.5, 0.);
            let (vals, vecs) = eigen(herm)?;
            let full_vecs = u.columns(q_idx * np, np) * vecs;
            for b in 0..np {
                let col: Vec<C64> = (0..m).map(|row| full_vecs[(row, b)]).collect();
                orbitals.push((vals[b], k, b, col));
            }
        }
        orbitals.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut c_bloch = DMatrix::<C64>::zeros(m, m);
        let mut orbital_k = Vec::with_capacity(m);
        let mut sorted_vals = Vec::with_capacity(m);
        for (col_idx, (val, k, _, col)) in orbitals.into_iter().enumerate() {
            sorted_vals.push(val);
            orbital_k.push([k[0] as i64, k[1] as i64, k[2] as i64]);
            for (row_idx, v) in col.into_iter().enumerate() {
                c_bloch[(row_idx, col_idx)] = v;
            }
        }
        let initial_reps = crate::symmetry::periodic_representations(integrals, &c_bloch)?;
        crate::symmetry::symmetrize_degenerate_blocks(
            &sorted_vals,
            &mut c_bloch,
            &initial_reps.matrices,
        )?;
        let reps = crate::symmetry::periodic_representations(integrals, &c_bloch)?;
        let attach_crystal_symmetry = |model: &mut crate::transform::Model,
                                       active_indices: &[usize]|
         -> Result<()> {
            let mut pos_of = vec![None; m];
            for (local, &orig) in active_indices.iter().enumerate() {
                pos_of[orig] = Some(local);
            }
            model.orbital_symmetry_sets = reps
                .orbital_symmetry
                .sets
                .iter()
                .filter_map(|set| {
                    let mapped: Vec<usize> = set.iter().filter_map(|&idx| pos_of[idx]).collect();
                    (!mapped.is_empty()).then_some(mapped)
                })
                .collect();
            model.crystal_point_symmetry = crate::symmetry::verified_point_symmetry(
                &reps.labels,
                &reps.matrices,
                active_indices,
                model,
            )?;
            Ok(())
        };

        if specification.is_none() && matches!(representation, Representation::Dense) {
            let mut model = self.build_model_from_orbitals(integrals, &c_bloch)?;
            let full_active: Vec<usize> = (0..m).collect();
            attach_crystal_symmetry(&mut model, &full_active)?;
            model.bloch_orbitals = Some(c_bloch);
            let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, orbital_k)?;
            return Ok((Arc::new(model), momentum));
        }

        let spec_str = specification.unwrap_or("{}");
        let spec: Value = serde_json::from_str(spec_str).map_err(|e| invalid(e.to_string()))?;
        let object = spec
            .as_object()
            .ok_or_else(|| invalid("active_space must be an object"))?;
        if object
            .keys()
            .any(|k| !["method", "orbitals", "frozen", "symmetry"].contains(&k.as_str()))
        {
            return Err(invalid(
                "crystal_orbitals='k-space' active_space accepts method, orbitals, frozen, and symmetry",
            ));
        }
        if !spec["method"].is_null() && spec["method"].as_str() != Some("energy") {
            return Err(mandacaru_math::Error::Unsupported(
                "crystal_orbitals='k-space' active spaces support method='energy'".into(),
            ));
        }
        let symmetry = spec["symmetry"].as_bool().unwrap_or(false);
        if !spec["symmetry"].is_null() && spec["symmetry"].as_bool().is_none() {
            return Err(invalid("active-space symmetry must be a boolean"));
        }
        let occupied = self.particles[0].max(self.particles[1]);
        let doubly = self.particles[0].min(self.particles[1]);
        let frozen: Vec<usize> = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(s) if s == "auto" => vec![],
            Value::Array(items) => {
                let mut seen = vec![false; m];
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let i = item
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|&i| i < m)
                        .ok_or_else(|| invalid("frozen orbital index out of range"))?;
                    if seen[i] {
                        return Err(invalid("duplicate frozen orbital index"));
                    }
                    seen[i] = true;
                    out.push(i);
                }
                out
            }
            _ => {
                return Err(invalid(
                    "frozen must be a list of orbital indices or 'auto'",
                ))
            }
        };
        if frozen.iter().any(|&i| i >= doubly) {
            return Err(invalid("frozen orbitals must be doubly occupied"));
        }
        let mut active: Vec<usize> = match &spec["orbitals"] {
            Value::Null => (0..m).filter(|i| !frozen.contains(i)).collect(),
            Value::Array(items) => {
                let mut seen = vec![false; m];
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let i = item
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|&i| i < m)
                        .ok_or_else(|| invalid("active orbital index out of range"))?;
                    if seen[i] {
                        return Err(invalid("duplicate active orbital index"));
                    }
                    seen[i] = true;
                    out.push(i);
                }
                out.sort_unstable();
                out
            }
            Value::Number(num) => {
                let count = num
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&n| n > 0 && n <= m - frozen.len())
                    .ok_or_else(|| invalid("active orbital count is out of range"))?;
                let mut selected: Vec<usize> =
                    (0..occupied).filter(|i| !frozen.contains(i)).collect();
                if selected.len() > count {
                    return Err(invalid(
                        "active orbital count must hold every unfrozen occupied orbital",
                    ));
                }
                for virt in occupied..m {
                    if selected.len() >= count {
                        break;
                    }
                    if !frozen.contains(&virt) {
                        selected.push(virt);
                    }
                }
                selected
            }
            _ => {
                return Err(invalid(
                    "active orbitals must be a count or list of indices",
                ))
            }
        };
        if symmetry && !active.is_empty() {
            let mut expanded = active.clone();
            for &idx in &active {
                let e = sorted_vals[idx];
                if let Some(set) = reps.orbital_symmetry.sets.iter().find(|s| s.contains(&idx)) {
                    for &j in set {
                        if !frozen.contains(&j) && !expanded.contains(&j) {
                            expanded.push(j);
                        }
                    }
                }
                for j in 0..m {
                    if !frozen.contains(&j)
                        && (sorted_vals[j] - e).abs() <= 1e-7
                        && !expanded.contains(&j)
                    {
                        expanded.push(j);
                    }
                }
            }
            expanded.sort_unstable();
            active = expanded;
        }
        if active.is_empty()
            || active.iter().any(|i| frozen.contains(i))
            || (0..occupied).any(|i| !frozen.contains(&i) && !active.contains(&i))
        {
            return Err(invalid(
                "occupied orbitals must be frozen or active, and the Bloch active space must be nonempty",
            ));
        }

        let ctx = &integrals.context;
        let eri = integrals.eri()?;
        let c_active = DMatrix::from_fn(m, active.len(), |r, c| c_bloch[(r, active[c])]);
        let h_full = DMatrix::from_fn(m, m, |i, j| {
            C64::new(integrals.one.as_slice()[i * m + j], 0.)
        });
        let mut effective = h_full.clone();
        let mut constant = integrals.nuclear;
        if !frozen.is_empty() {
            let core = DMatrix::from_fn(m, frozen.len(), |r, c| c_bloch[(r, frozen[c])]);
            let d_core = &core * core.adjoint();
            let (j_mat, k_mat) = scf::jk(&eri, m, &d_core);
            let potential = j_mat * C64::new(2., 0.) - k_mat;
            constant += (d_core.clone() * (h_full * C64::new(2., 0.) + &potential))
                .trace()
                .re;
            effective += potential;
        }
        let n = active.len();
        let h_act = c_active.adjoint() * effective * &c_active;
        let mut one = ctx.allocate::<C64>(product(&[n, n])?)?;
        for i in 0..n {
            for j in 0..n {
                one.as_mut_slice()[i * n + j] = h_act[(i, j)];
            }
        }
        let particles = [
            self.particles[0] - frozen.len(),
            self.particles[1] - frozen.len(),
        ];
        let mut model = match representation {
            Representation::Dense => {
                let two = transform::four(ctx, &eri, [&c_active; 4])?;
                transform::Model::new(ctx, n, particles, one, two, constant, false)?
            }
            Representation::DoubleFactorized { truncation } => {
                let factorized =
                    DoubleFactorized::from_eri(ctx, &eri, &c_active, truncation, None)?;
                transform::Model::double_factorized(ctx, particles, one, factorized, constant)?
            }
        };
        model.orbital_indices = active.clone();
        model.frozen_indices = frozen;
        model.bloch_orbitals = Some(c_bloch);
        model.exchange_madelung = integrals.exchange_madelung()?;
        attach_crystal_symmetry(&mut model, &active)?;
        let active_k: Vec<[i64; 3]> = active.iter().map(|&i| orbital_k[i]).collect();
        let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, active_k)?;
        Ok((Arc::new(model), momentum))
    }
}
