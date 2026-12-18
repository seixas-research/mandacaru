use super::*;

/// The orbital samples and Bloch gradients of every k-point for a meta-GGA run. They depend on
/// the static basis only, so they are made once and kept for the run when they fit in a quarter
/// of the free budget, and made at each use otherwise (the same numbers either way). A build
/// reads them twice per k-point: `tau` and the current `j` in one pass, the `tau` operator and
/// `F^j` in the other ([`meta_operator`]), so a run that cannot keep them transforms the basis
/// twice per build, not four times.
pub(super) struct Gradients<R: PeriodicReal> {
    kept: Option<Vec<(Matrix<R>, [Matrix<R>; 3])>>,
    _memory: Option<mandacaru_math::Reservation>,
}

impl<R: PeriodicReal> Gradients<R>
where
    Complex<R>: Scalar,
{
    pub(super) fn new(c: &Crystal<R>, meta: bool) -> Result<Self> {
        let ctx = &c.context;
        let bytes = product(&[
            c.points.len(),
            4,
            c.m,
            c.grid.index.points(),
            std::mem::size_of::<Complex<R>>(),
        ])?;
        let free = ctx.memory_limit().saturating_sub(ctx.memory_used());
        if !meta || bytes > free / 4 {
            return Ok(Self {
                kept: None,
                _memory: None,
            });
        }
        let memory = ctx.reserve(bytes)?;
        let kept = c
            .points
            .iter()
            .map(|point| samples_and_gradients(c, point))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            kept: Some(kept),
            _memory: Some(memory),
        })
    }

    /// `apply(samples, gradients)` of k-point `k`.
    fn with<T>(
        &self,
        c: &Crystal<R>,
        k: usize,
        apply: impl FnOnce(&Matrix<R>, &[Matrix<R>; 3]) -> Result<T>,
    ) -> Result<T> {
        match &self.kept {
            Some(kept) => apply(&kept[k].0, &kept[k].1),
            None => {
                let (samples, gradients) = samples_and_gradients(c, &c.points[k])?;
                apply(&samples, &gradients)
            }
        }
    }
}

/// The gauge-invariant kinetic density of complex Bloch orbitals: the
/// paramagnetic current `j_s = Im sum_ab D_ba conj(phi_a) grad phi_b` (summed over the mesh with
/// its weights; the partial core carries none), made kinetic in the uniform vector potential
/// `field` (`j_s + n_v,s A`, `tau_s + A . j_s + n_v,s A^2 / 2`), the per-spin density `n_s` with
/// the core, and the `tau` the functional reads, `tau_s - |j_s|^2 / (2 n_s)` per spin (one block of
/// the total for an unpolarized crystal).
pub(super) struct GaugeInvariant<R: PeriodicReal> {
    pub(super) tau: Buffer<R>,
    /// `[spin][axis][point]`, per spin channel (half the total current when unpolarized).
    pub(super) current: Vec<R>,
    /// `n_s` with half the partial core, `[spin][point]`.
    pub(super) density: Vec<R>,
    pub(super) field: [R; 3],
}

/// `max(x, 0)` that leaves a positive zero for either zero (the clamp of a kinetic density).
fn clamped<R: Real>(x: R) -> R {
    if x > R::ZERO {
        x
    } else {
        R::ZERO
    }
}

pub(super) fn gauge_invariant_kinetic<R: PeriodicReal>(
    c: &Crystal<R>,
    matrices: &[StoredMatrix<R>],
    rho: &[R],
    shared: &Gradients<R>,
    field: [R; 3],
) -> Result<GaugeInvariant<R>>
where
    Complex<R>: Scalar,
{
    if c.spinor {
        return spinor_gauge_invariant_kinetic(c, matrices, rho, shared, field);
    }
    let (n, nk) = (c.grid.index.points(), c.points.len());
    let share = R::constant(if c.spins == 1 { 0.5 } else { 1. });
    let mut current = vec![R::ZERO; c.spins * 3 * n];
    // `tau_s = 1/2 sum_k w_k sum_axis sum_ab conj(d phi_a) D_ba d phi_b`, from the same gradients
    // as `j` (the SCF's `fields::kinetic_density`, then its group average and clamp below).
    let mut raw = vec![R::ZERO; c.spins * n];
    // Each k-point's share in parallel, a batch of k-points at a time, then summed in k order (the
    // serial sum, so the fields do not depend on the thread count).
    let lanes = c.context.lanes(Level::Kpts, nk);
    let mut states = vec![(); lanes];
    let batch = 4 * lanes;
    for first in (0..nk).step_by(batch) {
        let parts =
            c.context
                .map_tasks(Level::Kpts, &mut states, batch.min(nk - first), |_, i| {
                    let k = first + i;
                    let weight = c.points[k].weight;
                    shared.with(c, k, |samples, gradients| {
                        // `[spin][axis][point]` of the current, then `[spin][point]` of tau.
                        let mut part = vec![R::ZERO; c.spins * 4 * n];
                        let mut x = vec![Complex::new(R::ZERO, R::ZERO); n];
                        for s in 0..c.spins {
                            let d = matrices[s * nk + k].matrix(&c.context)?;
                            // conj(Phi D)_rb = sum_a conj(Phi_ra) D_ba for a Hermitian D, then
                            // X_r = sum_b conj(Phi D)_rb G_rb (and the same with G for tau).
                            let t = complex_product(samples.as_view(), false, d.as_view())?;
                            for (axis, g) in gradients.iter().enumerate() {
                                contract(&t, g, &mut x);
                                let out = &mut part[(s * 3 + axis) * n..(s * 3 + axis + 1) * n];
                                for (to, x) in out.iter_mut().zip(&x) {
                                    *to = share * weight * x.im;
                                }
                                let u = complex_product(g.as_view(), false, d.as_view())?;
                                contract(&u, g, &mut x);
                                let out =
                                    &mut part[(c.spins * 3 + s) * n..(c.spins * 3 + s + 1) * n];
                                for (to, x) in out.iter_mut().zip(&x) {
                                    *to += R::constant(0.5) * weight * x.re;
                                }
                            }
                        }
                        Ok(part)
                    })
                })?;
        for part in parts {
            for (to, from) in current.iter_mut().zip(&part[..c.spins * 3 * n]) {
                *to += *from;
            }
            for (to, from) in raw.iter_mut().zip(&part[c.spins * 3 * n..]) {
                *to += *from;
            }
        }
    }
    // A mesh reduced to the stars of a group lists one point of each: the current is completed
    // by the group like `tau` below, before `tau~` and the Fock matrix read it point by point.
    let mut current = {
        let mut complete = vec![R::ZERO; current.len()];
        sym_polar_fields(c, &current, &mut complete)?;
        complete
    };
    let mut tau = c.context.allocate::<R>(c.spins * n)?;
    sym_spin_fields(c, &raw, tau.as_mut_slice())?;
    for value in tau.as_mut_slice() {
        *value = clamped(*value);
    }
    let mut density = vec![R::ZERO; c.spins * n];
    let square: R = field.iter().map(|a| *a * *a).sum();
    for s in 0..c.spins {
        for r in 0..n {
            if square > R::ZERO {
                // The kinetic fields of the valence in the field; the functional reads per-spin tau
                // as share * tau.
                let valence = share * rho[s * n + r];
                let mut dot = R::ZERO;
                for (axis, a) in field.iter().enumerate() {
                    let j = &mut current[(s * 3 + axis) * n + r];
                    dot += *a * *j;
                    *j += valence * *a;
                }
                tau.as_mut_slice()[s * n + r] +=
                    (dot + R::constant(0.5) * valence * square) / share;
            }
            let n_s = share * rho[s * n + r] + R::constant(0.5) * c.core.as_slice()[r];
            density[s * n + r] = n_s;
            if n_s > R::ZERO {
                let j2: R = (0..3)
                    .map(|axis| {
                        let j = current[(s * 3 + axis) * n + r];
                        j * j
                    })
                    .sum();
                // The functional reads per-spin tau as share * tau: the total loses both spins'.
                tau.as_mut_slice()[s * n + r] -= R::constant(0.5) * j2 / n_s / share;
            }
        }
    }
    Ok(GaugeInvariant {
        tau,
        current,
        density,
        field,
    })
}

/// Noncollinear (spinor) gauge-invariant kinetic density `(\tilde{\tau}_0, \tilde{\mathbf{T}})`
/// on the Pauli channels (`c.field_channels()` = 4 magnetic/non-TR or 1 TR): uses the SO(3)-invariant
/// shift [`mandacaru_models::noncollinear::current_tau_shift`] with the shifted currents
/// `u_0 = j_0^para - n_core A`, `u_a = j_a^para`.
fn spinor_gauge_invariant_kinetic<R: PeriodicReal>(
    c: &Crystal<R>,
    matrices: &[StoredMatrix<R>],
    rho: &[R],
    shared: &Gradients<R>,
    field: [R; 3],
) -> Result<GaugeInvariant<R>>
where
    Complex<R>: Scalar,
{
    let (n, nk) = (c.grid.index.points(), c.points.len());
    let channels = c.field_channels();
    let mut current = vec![R::ZERO; channels * 3 * n];
    let mut raw = vec![R::ZERO; channels * n];
    let lanes = c.context.lanes(Level::Kpts, nk);
    let mut states = vec![(); lanes];
    let batch = 4 * lanes;
    for first in (0..nk).step_by(batch) {
        let parts =
            c.context
                .map_tasks(Level::Kpts, &mut states, batch.min(nk - first), |_, i| {
                    let k = first + i;
                    let weight = c.points[k].weight;
                    shared.with(c, k, |samples, gradients| {
                        let mut part = vec![R::ZERO; channels * 4 * n];
                        let mut x = vec![Complex::new(R::ZERO, R::ZERO); n];
                        let d_full = matrices[k].matrix(&c.context)?;
                        for a in 0..channels {
                            let d = mandacaru_models::noncollinear::component(&d_full, c.m, a);
                            let t = complex_product(samples.as_view(), false, d.as_view())?;
                            for (axis, g) in gradients.iter().enumerate() {
                                contract(&t, g, &mut x);
                                let out = &mut part[(a * 3 + axis) * n..(a * 3 + axis + 1) * n];
                                for (to, x) in out.iter_mut().zip(&x) {
                                    *to = weight * x.im;
                                }
                                let u = complex_product(g.as_view(), false, d.as_view())?;
                                contract(&u, g, &mut x);
                                let out =
                                    &mut part[(channels * 3 + a) * n..(channels * 3 + a + 1) * n];
                                for (to, x) in out.iter_mut().zip(&x) {
                                    *to += R::constant(0.5) * weight * x.re;
                                }
                            }
                        }
                        Ok(part)
                    })
                })?;
        for part in parts {
            for (to, from) in current.iter_mut().zip(&part[..channels * 3 * n]) {
                *to += *from;
            }
            for (to, from) in raw.iter_mut().zip(&part[channels * 3 * n..]) {
                *to += *from;
            }
        }
    }
    // A mesh reduced to the stars of a group lists one point of each: `tau` (a scalar and an axial
    // vector) and the currents (a polar vector and the spin-current tensor) are completed by the
    // group before `tau~` and the Fock matrix read them point by point.
    let mut tau = complete_spinor_kinetic(c, &raw)?;
    let mut current = {
        let mut complete = vec![R::ZERO; current.len()];
        sym_spinor_currents(c, &current, &mut complete)?;
        complete
    };
    let mut density = vec![R::ZERO; channels * n];
    let square: R = field.iter().map(|a| *a * *a).sum();
    for r in 0..n {
        let core = c.core.as_slice()[r];
        let mut n_pauli = [R::ZERO; 4];
        let mut u = [[R::ZERO; 3]; 4];
        for a in 0..channels {
            let n_v = rho[a * n + r];
            let n_tot = if a == 0 { n_v + core } else { n_v };
            density[a * n + r] = n_tot;
            n_pauli[a] = n_tot;
            for axis in 0..3 {
                let j_para = current[(a * 3 + axis) * n + r];
                let j_kin = j_para + n_v * field[axis];
                current[(a * 3 + axis) * n + r] = j_kin;
                u[a][axis] = j_kin - n_tot * field[axis];
            }
        }
        let shift = mandacaru_models::noncollinear::current_tau_shift(n_pauli, u);
        tau.as_mut_slice()[r] = tau.as_slice()[r] - shift[0] + R::constant(0.5) * core * square;
        for a in 1..channels {
            tau.as_mut_slice()[a * n + r] -= shift[a];
        }
    }
    Ok(GaugeInvariant {
        tau,
        current,
        density,
        field,
    })
}

/// `x_r = sum_b conj(t_rb) g_rb` of two `n x m` column-major matrices, column by column.
pub(super) fn contract<R: Real>(t: &Matrix<R>, g: &Matrix<R>, x: &mut [Complex<R>]) {
    x.fill(Complex::new(R::ZERO, R::ZERO));
    for (tc, gc) in t.column_iter().zip(g.column_iter()) {
        for ((to, a), b) in x.iter_mut().zip(tc.iter()).zip(gc.iter()) {
            *to += a.conj() * b;
        }
    }
}

impl<R: PeriodicReal> GaugeInvariant<R> {
    /// Adds `v_tau,s |u_s|^2 / (2 n_s^2)` to the local potential `[spin][point]` and returns the
    /// weights `(v_tau,s / n_s) u_s` of [`meta_operator`], `[spin][axis * n + point]`, with
    /// `u_s = j_s - n_s A` (the paramagnetic current when there is no field or no partial core).
    pub(super) fn current_terms(
        &self,
        c: &Crystal<R>,
        v_tau: &[R],
        local: &mut [R],
    ) -> Vec<Vec<R>> {
        let n = c.grid.index.points();
        if c.spinor {
            let channels = c.field_channels();
            let mut weights = vec![vec![R::ZERO; 3 * n]; channels];
            for r in 0..n {
                let mut n_pauli = [R::ZERO; 4];
                let mut u = [[R::ZERO; 3]; 4];
                let mut vt = [R::ZERO; 4];
                for a in 0..channels {
                    n_pauli[a] = self.density[a * n + r];
                    vt[a] = v_tau[a * n + r];
                    for axis in 0..3 {
                        u[a][axis] =
                            self.current[(a * 3 + axis) * n + r] - n_pauli[a] * self.field[axis];
                    }
                }
                let (delta_v, w) =
                    mandacaru_models::noncollinear::current_tau_derivatives(n_pauli, u, vt);
                for a in 0..channels {
                    local[a * n + r] += delta_v[a];
                    for axis in 0..3 {
                        weights[a][axis * n + r] = w[a][axis];
                    }
                }
            }
            return weights;
        }
        (0..c.spins)
            .map(|s| {
                let mut weights = vec![R::ZERO; 3 * n];
                for r in 0..n {
                    let n_s = self.density[s * n + r];
                    if n_s <= R::ZERO {
                        continue;
                    }
                    let v = v_tau[s * n + r];
                    let mut j2 = R::ZERO;
                    for axis in 0..3 {
                        let j = self.current[(s * 3 + axis) * n + r] - n_s * self.field[axis];
                        j2 += j * j;
                        weights[axis * n + r] = v / n_s * j;
                    }
                    local[s * n + r] += R::constant(0.5) * v * j2 / (n_s * n_s);
                }
                weights
            })
            .collect()
    }

    /// `dE_xc / dA` at fixed `D`: `sum_s (dv / share) int v_tau,s (1 - n_v,s / n_s) j_s`, the
    /// derivative of the `tau~` the functional reads (`(A . j_s + n_v,s A^2 / 2 - |j_s|^2 /
    /// (2 n_s)) / share` beyond the paramagnetic `tau_s`, `j_s` kinetic); zero without a partial
    /// core, where `n_v,s = n_s`.
    pub(super) fn exchange_correlation_current(&self, c: &Crystal<R>, v_tau: &[R]) -> [R; 3] {
        let n = c.grid.index.points();
        if c.spinor {
            let channels = c.field_channels();
            let dv = R::constant(c.grid.index.dv());
            let mut out = [R::ZERO; 3];
            for r in 0..n {
                let core = c.core.as_slice()[r];
                if core == R::ZERO {
                    continue;
                }
                let mut n_pauli = [R::ZERO; 4];
                let mut u = [[R::ZERO; 3]; 4];
                let mut vt = [R::ZERO; 4];
                for a in 0..channels {
                    n_pauli[a] = self.density[a * n + r];
                    vt[a] = v_tau[a * n + r];
                    for axis in 0..3 {
                        u[a][axis] =
                            self.current[(a * 3 + axis) * n + r] - n_pauli[a] * self.field[axis];
                    }
                }
                let (_, w) =
                    mandacaru_models::noncollinear::current_tau_derivatives(n_pauli, u, vt);
                for (axis, to) in out.iter_mut().enumerate() {
                    *to += dv * core * (w[0][axis] + vt[0] * self.field[axis]);
                }
            }
            return out;
        }
        let share = R::constant(if c.spins == 1 { 0.5 } else { 1. });
        let scale = R::constant(c.grid.index.dv()) / share;
        let mut out = [R::ZERO; 3];
        for s in 0..c.spins {
            for r in 0..n {
                let n_s = self.density[s * n + r];
                let core = R::constant(0.5) * c.core.as_slice()[r];
                // 1 - n_v,s / n_s; where n_s <= 0 tau~ keeps the kinetic tau alone.
                let factor = if n_s > R::ZERO { core / n_s } else { R::ONE };
                if factor == R::ZERO {
                    continue;
                }
                let v = v_tau[s * n + r];
                for (axis, to) in out.iter_mut().enumerate() {
                    *to += scale * v * factor * self.current[(s * 3 + axis) * n + r];
                }
            }
        }
        out
    }
}

/// A meta-GGA's operators in the Bloch basis of k-point `k`, from one read of its gradients: the
/// `tau` operator `1/2 sum_axis int v_tau conj(d phi_a) d phi_b` (the SCF's
/// `fields::kinetic_operator`) and, with `weights`,
/// `F^j_ab = (i/2) sum_axis int w_axis (conj(phi_a) d phi_b - conj(d phi_a) phi_b)`, that is
/// `(i/2) (Y - Y^dagger)` with `Y = Phi^dagger diag(w dv) G`.
pub(super) fn meta_operator<R: PeriodicReal>(
    c: &Crystal<R>,
    k: usize,
    v_tau: &[R],
    weights: Option<&[R]>,
    shared: &Gradients<R>,
) -> Result<Matrix<R>>
where
    Complex<R>: Scalar,
{
    let n = c.grid.index.points();
    let dv = R::constant(c.grid.index.dv());
    // `diag(w) G`, column by column.
    let scaled = |g: &Matrix<R>, w: &dyn Fn(usize) -> R| {
        let mut out = g.clone();
        for mut column in out.column_iter_mut() {
            for (r, value) in column.iter_mut().enumerate() {
                *value *= w(r);
            }
        }
        out
    };
    shared.with(c, k, |samples, gradients| {
        let mut out = Matrix::zeros(c.m, c.m);
        for (axis, g) in gradients.iter().enumerate() {
            let product = scaled(g, &|r| R::constant(0.5) * dv * v_tau[r]);
            out += complex_product(g.as_view(), true, product.as_view())?;
            let Some(weights) = weights else { continue };
            let product = scaled(g, &|r| weights[axis * n + r] * dv);
            let y = complex_product(samples.as_view(), true, product.as_view())?;
            out += (&y - y.adjoint()) * Complex::new(R::ZERO, R::constant(0.5));
        }
        Ok(out)
    })
}
