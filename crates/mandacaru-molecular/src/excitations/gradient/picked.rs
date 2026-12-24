use super::*;

/// One excited state picked for its energy: the excitation solve and the choice of the root.
/// [`Picked::gradient`] adds the gradient (the Z-vector and the explicit derivative), several
/// times the solve's cost (6.7 times on water, PBE DZP, grid 0.2 A), so an energy needs no more.
pub struct Picked<R: MolecularReal = f64> {
    found: crate::excitations::Excitations<R>,
    model: Model,
    /// The roots degenerate with `root` (within [`DEGENERATE`]), `root` included: one root, or
    /// a spinor group whose state-averaged energy and gradient this state carries.
    group: Vec<usize>,
    pub root: usize,
    pub spin: Spin,
    /// `omega` and `E_0 + omega` with the ion-ion repulsion, Hartree.
    pub excitation: R,
    pub energy: R,
    /// The distance to the nearest other root of the solve, Hartree.
    pub separation: R,
    pub root_residual: R,
    /// The state as the next geometry of a scan follows it.
    pub followed: Followed<R>,
    /// The overlap with the previous geometry's state that picked this root, between 0 and 1;
    /// `None` for a root picked by index.
    pub overlap: Option<R>,
}

/// The root `root` of `request` ([`excited_state`]) or, given `previous`, the one that follows it
/// ([`followed_excited_state`]), without its gradient.
pub fn pick<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
    root: usize,
    previous: Option<&Followed<R>>,
) -> Result<Picked<R>> {
    let model = check(integrals, reference, request)?;
    let mut solve = request.clone();
    solve.num_states = solve
        .num_states
        .max(root + if previous.is_some() { 3 } else { 2 });
    // The neighbor roots of the degeneracy and overlap checks exist only when the basis has the
    // transitions for them: a minimal basis keeps the roots asked for.
    let asked = request.num_states.max(root + 1);
    let found = loop {
        match crate::excitations::excitations(integrals, reference, &solve) {
            Err(_) if solve.num_states > asked => solve.num_states -= 1,
            other => break other?,
        }
    };
    let spin = found.spin;
    let count = found.energies.len();
    // A spinor state is followed by its complex half transition density (real and imaginary
    // parts), with a phase-invariant overlap, in the precision of the reference.
    let spinor = found.spinor.as_ref();
    let densities = |j: usize| -> Result<Vec<DMatrix<R>>> {
        if let Some(spinors) = spinor {
            return Ok(crate::excitations::spinor::gradient::followed_transition(
                spinors,
                found.channels[0].occupied,
                j,
            ));
        }
        (0..found.channels.len())
            .map(|c| found.transition_density(j, c))
            .collect()
    };
    let (root, overlap) = match previous {
        None => (root, None),
        Some(previous) => {
            let m = integrals.m();
            let (parts, size) = match spinor {
                Some(_) => (2, 2 * m),
                None => (found.channels.len(), m),
            };
            if previous.transition.len() != parts
                || previous
                    .transition
                    .iter()
                    .any(|t| t.shape() != (size, size))
            {
                return Err(invalid(
                    "the state followed from the previous geometry has a different basis",
                ));
            }
            let s = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
            let mut best = (0, -R::ONE);
            for j in 0..count {
                let current = densities(j)?;
                let value = match spinor {
                    Some(_) => crate::excitations::spinor::gradient::transition_overlap(
                        &s,
                        &previous.transition,
                        &current,
                    ),
                    None => transition_overlap(&s, &previous.transition, &current),
                };
                if value > best.1 {
                    best = (j, value);
                }
            }
            (best.0, Some(best.1))
        }
    };
    if root >= count {
        return Err(invalid(format!(
            "root {root} is beyond the {count} roots of this basis"
        )));
    }
    let followed = Followed {
        root,
        transition: densities(root)?,
    };
    // A spinor group of degenerate roots (an |Omega| >= 1 pair) has no gradient of one member,
    // but the mean of its energies is smooth and its gradient is the mean of the members'
    // (invariant under turns within the group): the state-averaged energy and gradient.
    let degenerate = R::constant(DEGENERATE);
    let group: Vec<usize> = (0..count)
        .filter(|&j| (found.energies[j] - found.energies[root]).mag() < degenerate)
        .collect();
    let omega =
        group.iter().map(|&j| found.energies[j]).sum::<R>() / R::constant(group.len() as f64);
    let separation = (0..count)
        .filter(|j| !group.contains(j))
        .map(|j| (found.energies[j] - omega).mag())
        .fold(R::constant(f64::INFINITY), |a, b| a.smaller(b));
    if group.len() > 1 && model != Model::Spinor {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "root {root} is degenerate with another root (within {DEGENERATE:.0e} Ha): a multiplet has no single gradient"
        )));
    }
    Ok(Picked {
        root_residual: group
            .iter()
            .map(|&j| found.residuals[j])
            .fold(R::ZERO, |a, b| a.larger(b)),
        found,
        model,
        group,
        root,
        spin,
        excitation: omega,
        energy: reference.free_energy() + integrals.nuclear + omega,
        separation,
        followed,
        overlap,
    })
}

impl<R: MolecularReal> Picked<R> {
    /// The state-averaged gradient of a spinor reference's group of degenerate roots, in the
    /// precision of the reference.
    fn spinor_gradient(
        &self,
        integrals: &MolecularIntegrals<R>,
        reference: &MeanField<R>,
    ) -> Result<ExcitedState<R>> {
        let found = &self.found;
        let state_of = |j: usize| {
            if integrals.atomic.is_some() {
                crate::excitations::spinor::atomic_gradient::state_gradient(
                    integrals, reference, found, j,
                )
            } else {
                crate::excitations::spinor::gradient::state_gradient(integrals, reference, found, j)
            }
        };
        let mut state = state_of(self.group[0])?.0;
        for &j in &self.group[1..] {
            let other = state_of(j)?.0;
            let total = state.gradient.total.as_mut_slice();
            total
                .iter_mut()
                .zip(other.gradient.total.as_slice())
                .for_each(|(a, &b)| *a += b);
            for ((_, a), (_, b)) in state.parts.iter_mut().zip(&other.parts) {
                a.iter_mut().zip(b).for_each(|(x, &y)| *x += y);
            }
            state.relaxed += &other.relaxed;
            for (a, b) in state.transition.iter_mut().zip(&other.transition) {
                *a += b;
            }
            state.energy_weighted += &other.energy_weighted;
            state.z_residual = nalgebra::RealField::max(state.z_residual, other.z_residual);
            state.z_iterations += other.z_iterations;
        }
        if self.group.len() > 1 {
            let share = R::constant(1. / self.group.len() as f64);
            state
                .gradient
                .total
                .as_mut_slice()
                .iter_mut()
                .for_each(|a| *a *= share);
            state
                .parts
                .iter_mut()
                .for_each(|(_, a)| a.iter_mut().for_each(|x| *x *= share));
            state.relaxed *= share;
            state.transition.iter_mut().for_each(|a| *a *= share);
            state.energy_weighted *= share;
        }
        Ok(ExcitedState {
            root: self.root,
            spin: self.spin,
            excitation: self.excitation,
            energy: self.energy,
            gradient: state.gradient,
            parts: state.parts,
            relaxed: state.relaxed,
            transition: state.transition,
            energy_weighted: state.energy_weighted,
            separation: self.separation,
            z_residual: state.z_residual,
            z_iterations: state.z_iterations,
            root_residual: self.root_residual,
            followed: self.followed.clone(),
            overlap: self.overlap,
        })
    }

    /// The excited state with its analytic gradient (`integrals` and `reference` those it was
    /// picked from).
    pub fn gradient(
        &self,
        integrals: &MolecularIntegrals<R>,
        reference: &MeanField<R>,
    ) -> Result<ExcitedState<R>> {
        let (found, model, root, spin) = (&self.found, self.model, self.root, self.spin);
        let (omega, separation) = (self.excitation, self.separation);
        if model == Model::Spinor {
            return self.spinor_gradient(integrals, reference);
        }
        if integrals.atomic.is_some() {
            return integrals.context.run(|| {
                let state = super::atomic::state_gradient(integrals, reference, found, root, spin)?;
                Ok(ExcitedState {
                    root,
                    spin,
                    excitation: omega,
                    energy: self.energy,
                    gradient: state.gradient,
                    parts: state.parts,
                    relaxed: state.relaxed,
                    transition: state.transition,
                    energy_weighted: state.energy_weighted,
                    separation,
                    z_residual: state.z_residual,
                    z_iterations: state.z_iterations,
                    root_residual: self.root_residual,
                    followed: self.followed.clone(),
                    overlap: self.overlap,
                })
            });
        }
        integrals.context.run(|| {
            // A closed shell's Z-vector solves with the singlet Hessian whatever the root's
            // spin; an unrestricted reference's with its spin-conserving one.
            let unrestricted = spin == Spin::Unrestricted;
            // The Hessian holds the response's grid and factor arrays: it is dropped after the
            // Z-vector, before the explicit derivative's grid stage.
            let (ground, hessian): (Ground<R>, Box<dyn Hessian<R> + '_>) = if unrestricted {
                let open = Unrestricted::new(integrals, reference, realtime::Kernel::Adiabatic)?;
                let channels = (0..2)
                    .map(|s| {
                        (
                            found.channels[s].occupied,
                            open.orbital_energies(s).to_vec(),
                            open.orbitals(s).clone(),
                        )
                    })
                    .collect();
                (
                    Ground::new(integrals, reference, channels, model)?,
                    Box::new(open),
                )
            } else {
                let singlet = Response::new(
                    integrals,
                    reference,
                    Spin::Singlet,
                    realtime::Kernel::Adiabatic,
                )?;
                let channel = (
                    singlet.occupied(),
                    singlet.orbital_energies().to_vec(),
                    singlet.orbitals().clone(),
                );
                (
                    Ground::new(integrals, reference, vec![channel], model)?,
                    Box::new(singlet),
                )
            };
            for (s, channel) in ground.channels.iter().enumerate() {
                let c = &found.channels[s];
                if c.occupied + c.virtual_orbitals != ground.m
                    || (&c.atomic_orbitals - &channel.raw).amax() > raised_tolerance::<R>(1e-10, 64)
                {
                    return Err(invalid(
                        "the excitation and the gradient see different canonical orbitals",
                    ));
                }
            }
            let m = ground.m;
            let sizes = [0, 1].map(|s| (ground.channel(s).o, m - ground.channel(s).o));
            // Spin-orbital amplitudes of each spin: U = X + Y (the kernel's), V = X - Y. A closed
            // shell's spin-adapted root is 1/sqrt(2) of each spin, with the triplet's sign.
            let half = R::constant(0.5);
            let two = R::constant(2.);
            let (us, vs): ([DMatrix<R>; 2], [DMatrix<R>; 2]) = if unrestricted {
                (
                    [found.plus[root][0].clone(), found.plus[root][1].clone()],
                    [found.minus[root][0].clone(), found.minus[root][1].clone()],
                )
            } else {
                let root_half = R::constant(std::f64::consts::FRAC_1_SQRT_2);
                let x = &found.plus[root][0] * root_half;
                let y = &found.minus[root][0] * root_half;
                let sign = if spin == Spin::Triplet {
                    -R::ONE
                } else {
                    R::ONE
                };
                ([x.clone(), &x * sign], [y.clone(), &y * sign])
            };
            let xs = &us;
            let qvv =
                [0, 1].map(|s| (us[s].transpose() * &us[s] + vs[s].transpose() * &vs[s]) * half);
            let qoo =
                [0, 1].map(|s| (&us[s] * us[s].transpose() + &vs[s] * vs[s].transpose()) * half);
            // The transition and unrelaxed difference densities of each spin (orbital matrices).
            let ov_symmetric = |s: usize, a: &DMatrix<R>| {
                let (o, v) = sizes[s];
                let mut t = DMatrix::zeros(m, m);
                t.view_mut((0, o), (o, v)).copy_from(&(a * half));
                t.view_mut((o, 0), (v, o))
                    .copy_from(&(a.transpose() * half));
                t
            };
            let t = [0, 1].map(|s| ov_symmetric(s, &xs[s]));
            let difference = [0, 1].map(|s| {
                let (o, v) = sizes[s];
                let mut d = DMatrix::zeros(m, m);
                d.view_mut((o, o), (v, v)).copy_from(&qvv[s]);
                d.view_mut((0, 0), (o, o)).copy_from(&(-&qoo[s]));
                d
            });
            let (kt, dv_t) = ground.fock1([&t[0], &t[1]])?;
            let (kd, dv_d) = ground.fock1([&difference[0], &difference[1]])?;
            // The imaginary transition density `i T'` of `V` (`T'` antisymmetric) and
            // `Im F1[i T']`, the antisymmetric (A - B) channel of the kernel: `omega` is the
            // second derivative of the energy along `D + t T` plus that along `D + t i T'`.
            let imaginary = [0, 1].map(|s| {
                let (o, v) = sizes[s];
                let mut t = DMatrix::zeros(m, m);
                t.view_mut((0, o), (o, v)).copy_from(&(&vs[s] * half));
                t.view_mut((o, 0), (v, o))
                    .copy_from(&(vs[s].transpose() * -half));
                t
            });
            let ki = ground.imaginary_fock([&imaginary[0], &imaginary[1]])?;
            // The third-order XC change (none for Hartree-Fock, whose energy is quadratic): along
            // `T`, and for a meta-GGA along `i T'` too.
            let second = match ground.semilocal {
                Some(_) => Some(ground.second([&t[0], &t[1]], [&imaginary[0], &imaginary[1]])?),
                None => None,
            };
            let mut g = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
            if let Some(second) = &second {
                for (s, g) in g.iter_mut().enumerate() {
                    *g = ground.xc_elements(s, second.as_slice(), None)?;
                }
            }
            if let Some(spheres) = ground.hybrid_second([&t[0], &t[1]])? {
                for (g, x) in g.iter_mut().zip(spheres) {
                    *g += x;
                }
            }
            // The spheres' remainders: `d^2 O / dt^2` along `T` is twice the `t^2` coefficient.
            if let Some((_, half_second)) = ground.sphere_focks([&t[0], &t[1]], true)? {
                for (g, x) in g.iter_mut().zip(half_second) {
                    *g += x * R::constant(2.);
                }
            }
            let block = |a: &DMatrix<R>, r: usize, c: usize, nr: usize, nc: usize| {
                a.view((r, c), (nr, nc)).into_owned()
            };
            // The orbital gradient R of each spin (a closed shell's down spin equals its up spin
            // for a singlet and a triplet alike, and its Hessian acts on the up block).
            let r = [0, 1].map(|s| {
                let (o, v) = sizes[s];
                let mut r = (block(&kd[s], 0, o, o, v) * two)
                    + (&xs[s] * block(&kt[s], o, o, v, v)) * two
                    - (block(&kt[s], 0, 0, o, o) * &xs[s]) * two
                    + block(&g[s], 0, o, o, v) * two;
                if let Some(ki) = &ki {
                    r += (block(&ki[s], 0, 0, o, o) * &vs[s]) * two
                        - (&vs[s] * block(&ki[s], o, o, v, v)) * two;
                }
                r
            });
            let spins: &[usize] = if unrestricted { &[0, 1] } else { &[0] };
            let rhs: Vec<R> = spins
                .iter()
                .flat_map(|&s| {
                    let (o, v) = sizes[s];
                    let r = &r[s];
                    (0..o).flat_map(move |i| (0..v).map(move |a| -r[(i, a)]))
                })
                .collect();
            let (z, z_residual, z_iterations) = z_vector(&*hessian, &rhs, z_tolerance::<R>(), 500)?;
            drop(hessian);
            let z = {
                let (oa, va) = sizes[0];
                let alpha = DMatrix::from_row_slice(oa, va, &z[..oa * va]);
                let beta = if unrestricted {
                    let (ob, vb) = sizes[1];
                    DMatrix::from_row_slice(ob, vb, &z[oa * va..oa * va + ob * vb])
                } else {
                    alpha.clone()
                };
                [alpha, beta]
            };
            let zt = [0, 1].map(|s| ov_symmetric(s, &z[s]));
            let (kz, dv_z) = ground.fock1([&zt[0], &zt[1]])?;
            // The energy-weighted density of the excitation of each spin, in its canonical orbitals.
            let w = [0, 1].map(|s| {
                let (o, v) = sizes[s];
                let eps = &ground.channel(s).energies;
                let xs = &xs[s];
                let mt = block(&kt[s], 0, o, o, v);
                let mut oo = block(&kd[s], 0, 0, o, o)
                    + block(&kz[s], 0, 0, o, o)
                    + block(&g[s], 0, 0, o, o)
                    + (xs * mt.transpose() + &mt * xs.transpose()) * half;
                for i in 0..o {
                    for j in 0..o {
                        oo[(i, j)] -= half * (eps[i] + eps[j]) * qoo[s][(i, j)];
                    }
                }
                let mut vv = (xs.transpose() * &mt + mt.transpose() * xs) * half;
                for a in 0..v {
                    for b in 0..v {
                        vv[(a, b)] += half * (eps[o + a] + eps[o + b]) * qvv[s][(a, b)];
                    }
                }
                let mut ov = block(&kt[s], 0, 0, o, o) * xs;
                for i in 0..o {
                    for a in 0..v {
                        ov[(i, a)] += half * eps[i] * z[s][(i, a)];
                    }
                }
                if let Some(ki) = &ki {
                    let (vs, mi) = (&vs[s], block(&ki[s], 0, o, o, v));
                    oo += (&mi * vs.transpose() + vs * mi.transpose()) * half;
                    vv += (mi.transpose() * vs + vs.transpose() * &mi) * half;
                    ov -= block(&ki[s], 0, 0, o, o) * vs;
                }
                let mut ws = DMatrix::zeros(m, m);
                ws.view_mut((0, 0), (o, o)).copy_from(&oo);
                ws.view_mut((o, o), (v, v)).copy_from(&vv);
                ws.view_mut((0, o), (o, v)).copy_from(&ov);
                ws.view_mut((o, 0), (v, o)).copy_from(&ov.transpose());
                ws
            });
            // The explicit derivative, exact in both directions (module documentation).
            let d0 = [0, 1].map(|s| {
                let mut d = DMatrix::zeros(m, m);
                d.view_mut((0, 0), (sizes[s].0, sizes[s].0))
                    .fill_with_identity();
                d
            });
            let p = [0, 1].map(|s| &difference[s] + &zt[s]);
            let gradient = integrals.gradient(reference)?;
            let size = gradient.total.as_slice().len();
            // The orthonormal frames of the two channels, for the result's matrices.
            let frames = [0, 1].map(|s| ground.channel(s).frame.clone());
            // The state from the ground gradient and the parts of the excitation's.
            let finish = |mut gradient: Gradient<R>, parts: Vec<(&'static str, Vec<R>)>| {
                let total: Vec<R> = (0..size)
                    .map(|k| parts.iter().map(|(_, v)| v[k]).sum())
                    .collect();
                if total.iter().any(|v| !v.is_finite_value()) {
                    return Err(invalid("nonfinite excited-state gradient"));
                }
                gradient.total.as_mut_slice().copy_from_slice(&total);
                gradient.terms.clear();
                // Orbital matrices of each spin to the orthonormal frame.
                let framed = |s: usize, a: &DMatrix<R>| {
                    let frame = &frames[s];
                    frame * a * frame.transpose()
                };
                Ok(ExcitedState {
                    root,
                    spin,
                    excitation: omega,
                    energy: self.energy,
                    gradient,
                    parts,
                    relaxed: framed(0, &p[0]) + framed(1, &p[1]),
                    transition: [0, 1].map(|s| framed(s, &t[s])),
                    energy_weighted: framed(0, &w[0]) + framed(1, &w[1]),
                    separation,
                    z_residual,
                    z_iterations,
                    root_residual: self.root_residual,
                    followed: self.followed.clone(),
                    overlap: self.overlap,
                })
            };
            let (Some(semilocal), Some(second), Some(dv_t), Some(dv_d), Some(dv_z)) =
                (ground.semilocal.as_ref(), second, dv_t, dv_d, dv_z)
            else {
                // Hartree-Fock: the whole Lagrangian in one fixed-density contraction.
                let total = ground.hartree_fock_explicit(&d0, &p, &t, &imaginary, &w)?;
                let total = total.total.as_slice();
                let parts = vec![
                    ("ground", gradient.total.as_slice().to_vec()),
                    (
                        "excitation",
                        (0..size)
                            .map(|k| total[k] - gradient.total.as_slice()[k])
                            .collect(),
                    ),
                ];
                return finish(gradient, parts);
            };
            let v0 = semilocal.potentials.as_slice();
            let sec = second.as_slice();
            let (dt, dp) = (dv_t.as_slice(), (dv_d.as_slice(), dv_z.as_slice()));
            let along = |sign: R| -> Vec<R> {
                (0..v0.len())
                    .map(|k| v0[k] + sign * (dp.0[k] + dp.1[k]))
                    .collect()
            };
            let across = |sign: R| -> Vec<R> {
                (0..v0.len())
                    .map(|k| v0[k] + sign * dt[k] + half * sec[k])
                    .collect()
            };
            let one = R::ONE;
            let shifted = |a: &[DMatrix<R>; 2], sign: R| [0, 1].map(|s| &d0[s] + &a[s] * sign);
            let (pp, pm) = (shifted(&p, one), shifted(&p, -one));
            let (tp, tm) = (shifted(&t, one), shifted(&t, -one));
            // The spheres' operators of the shifted densities (the potentials `v0 +- dv` of the
            // grid's xc, as the module documentation has them): the reference's, and its first
            // change along `P` and along `T`, with the `t^2` coefficient along `T`.
            let o0 = ground.sphere_value()?;
            let along_p = ground.sphere_direction([&p[0], &p[1]], false)?;
            let along_t = ground.sphere_direction([&t[0], &t[1]], true)?;
            let sphere = |first: Option<&_>, sign: R, second: Option<&_>| match (&o0, first) {
                (Some(o0), Some(first)) => {
                    let mut terms = vec![(one, o0), (sign, first)];
                    terms.extend(second.map(|s| (one, s)));
                    Some(combine_ops(&terms))
                }
                _ => None,
            };
            let (first_p, first_t) = (
                along_p.as_ref().map(|d| &d.0),
                along_t.as_ref().map(|d| &d.0),
            );
            let second_t = along_t.as_ref().map(|d| &d.1);
            let (o_plus, o_minus) = (sphere(first_p, one, None), sphere(first_p, -one, None));
            let (o_up, o_down) = (
                sphere(first_t, one, second_t),
                sphere(first_t, -one, second_t),
            );
            let plus = ground.fixed_with_operators(
                [&pp[0], &pp[1]],
                None,
                &along(one),
                o_plus.as_ref(),
            )?;
            let minus = ground.fixed_with_operators(
                [&pm[0], &pm[1]],
                None,
                &along(-one),
                o_minus.as_ref(),
            )?;
            let up =
                ground.fixed_with_operators([&tp[0], &tp[1]], None, &across(one), o_up.as_ref())?;
            let down = ground.fixed_with_operators(
                [&tm[0], &tm[1]],
                None,
                &across(-one),
                o_down.as_ref(),
            )?;
            let middle = ground.fixed_with_operators([&d0[0], &d0[1]], None, v0, o0.as_ref())?;
            // The overlap term: the same contraction with and without `W`.
            let weighted = ground.fixed_with_operators(
                [&d0[0], &d0[1]],
                Some([&w[0], &w[1]]),
                v0,
                o0.as_ref(),
            )?;
            let mut parts: Vec<(&'static str, Vec<R>)> = vec![
                ("ground", gradient.total.as_slice().to_vec()),
                (
                    "relaxed",
                    (0..size).map(|k| half * (plus[k] - minus[k])).collect(),
                ),
                (
                    "transition",
                    (0..size)
                        .map(|k| up[k] + down[k] - two * middle[k])
                        .collect(),
                ),
                (
                    "overlap",
                    (0..size).map(|k| weighted[k] - middle[k]).collect(),
                ),
            ];
            // The +U share of `d^2 E[i T']`, which the symmetric contractions cannot carry.
            let setup = integrals
                .paw_setup
                .as_ref()
                .ok_or_else(|| invalid("excited-state forces need a PAW setup"))?;
            let raw = [0, 1].map(|s| {
                let c = &ground.channel(s).raw;
                c * &imaginary[s] * c.transpose()
            });
            if let Some(force) =
                crate::paw::gradient::hubbard_imaginary_force(setup, integrals, [&raw[0], &raw[1]])?
            {
                parts.push(("hubbard_imaginary", force));
            }
            // A meta-GGA's share through its current, at fixed `v_tau / n`.
            if let Some(force) = ground.current_force([&imaginary[0], &imaginary[1]])? {
                parts.push(("current", force));
            }
            if let Some(hybrid) = &ground.hybrid {
                let (orbitals, couplings) = ground.coupled_directions(&p, &t, &vs)?;
                let ao = |x: &[DMatrix<R>; 2]| {
                    [0, 1].map(|s| {
                        let c = &ground.channel(s).raw;
                        c * &x[s] * c.transpose()
                    })
                };
                let (d0, p, t) = (ao(&d0), ao(&p), ao(&t));
                let fraction = hybrid.fraction.report();
                parts.push((
                    "hybrid_spheres",
                    setup.hybrid_sphere_derivative(
                        integrals,
                        hybrid.omega,
                        fraction,
                        [&d0[0], &d0[1]],
                        [&p[0], &p[1]],
                        [&t[0], &t[1]],
                    )?,
                ));
                parts.push((
                    "hybrid_exchange",
                    integrals.coupled_exchange_gradient(
                        setup,
                        &orbitals,
                        &couplings,
                        hybrid.omega,
                        fraction,
                    )?,
                ));
            }
            finish(gradient, parts)
        })
    }
}

/// Test seams: the pieces of the Lagrangian against which the gates check the engine's own
/// numbers.
#[doc(hidden)]
pub mod seams {
    use super::*;
    pub use crate::excitations::two_body::{forms as hartree_fock_forms, SpinDensities};

    /// The gradient of spinor state `state` of `found` (the spinor excitations of `reference`)
    /// without the degeneracy check, and the identities the gates read (`omega` rebuilt, the
    /// Lagrangian's asymmetry, the time-odd share of `P`, the ground contraction's miss).
    pub fn spinor_state(
        integrals: &MolecularIntegrals,
        reference: &MeanField,
        found: &crate::excitations::Excitations,
        state: usize,
    ) -> Result<(
        Vec<f64>,
        Vec<(&'static str, Vec<f64>)>,
        crate::excitations::spinor::gradient::Diagnostics,
    )> {
        let (g, diagnostics) = crate::excitations::spinor::gradient::state_gradient(
            integrals, reference, found, state,
        )?;
        Ok((g.gradient.total.as_slice().to_vec(), g.parts, diagnostics))
    }

    /// The fixed-density gradient of the reference's own densities, energy-weighted density and
    /// XC potentials: it equals the ground-state gradient.
    pub fn ground_fixed(integrals: &MolecularIntegrals, reference: &MeanField) -> Result<Vec<f64>> {
        let model = check(integrals, reference, &Request::new(1))?;
        integrals.context.run(|| {
            let ground = Ground::closed(integrals, reference, model)?;
            let (o, m) = (ground.channel(0).o, ground.m);
            let mut d0 = DMatrix::zeros(m, m);
            d0.view_mut((0, 0), (o, o)).fill_with_identity();
            let w = DMatrix::from_fn(m, m, |p, q| {
                if p == q && p < o {
                    ground.channel(0).energies[p]
                } else {
                    0.
                }
            });
            ground.fixed(
                [&d0, &d0],
                Some([&w, &w]),
                ground.semilocal()?.potentials.as_slice(),
            )
        })
    }
    /// The fixed-density contraction at the spin densities `d` and energy-weighted density `w`
    /// (canonical-orbital matrices), with the XC potentials of `d` itself; and the canonical
    /// orbitals in the raw atomic basis.
    pub fn fixed_at(
        integrals: &MolecularIntegrals,
        reference: &MeanField,
        d: [&DMatrix<f64>; 2],
        w: Option<&DMatrix<f64>>,
    ) -> Result<(Vec<f64>, DMatrix<f64>)> {
        let model = check(integrals, reference, &Request::new(1))?;
        integrals.context.run(|| {
            let ground = Ground::closed(integrals, reference, model)?;
            let frame = d.map(|x| {
                (&ground.channel(0).frame * x * ground.channel(0).frame.transpose())
                    .map(|z| C64::new(z, 0.))
            });
            let name = reference
                .functional
                .as_deref()
                .unwrap_or(ground.semilocal()?.kind.name());
            let (_, fields, _) = dft::response_with_energy(integrals, &frame, name)?;
            let zero = DMatrix::zeros(ground.m, ground.m);
            let meta = ground.semilocal()?.meta.is_some();
            let potentials = packed(&integrals.context, &fields.terms, meta)?;
            Ok((
                ground.fixed(d, w.map(|w| [w, &zero]), potentials.as_slice())?,
                ground.channel(0).raw.clone(),
            ))
        })
    }
    /// The fixed-density contraction at the spin densities `d` (canonical-orbital matrices) with
    /// the given XC potentials `v` (`[spin][point]`), and the ground-state potentials.
    pub fn fixed_with(
        integrals: &MolecularIntegrals,
        reference: &MeanField,
        d: [&DMatrix<f64>; 2],
        v: Option<&[f64]>,
    ) -> Result<(Vec<(&'static str, Vec<f64>)>, Vec<f64>)> {
        let model = check(integrals, reference, &Request::new(1))?;
        integrals.context.run(|| {
            let ground = Ground::closed(integrals, reference, model)?;
            let v0 = ground.semilocal()?.potentials.as_slice().to_vec();
            let g = ground.fixed_gradient(d, None, v.unwrap_or(&v0))?;
            Ok((
                g.terms
                    .iter()
                    .map(|(n, b)| (*n, b.as_slice().to_vec()))
                    .collect(),
                v0,
            ))
        })
    }
    /// `F1_s[V]` (canonical orbitals) of the symmetric spin changes `v` and the second change
    /// `d^2 v_s / dt^2` along them (empty for Hartree-Fock; a meta-GGA's three parts, packed
    /// `[local 2n | tau 2n | flux 6n]`), with the canonical orbitals in the orthonormal frame.
    pub fn first_and_second(
        integrals: &MolecularIntegrals,
        reference: &MeanField,
        v: [&DMatrix<f64>; 2],
    ) -> Result<([DMatrix<f64>; 2], Vec<f64>, DMatrix<f64>)> {
        let model = check(integrals, reference, &Request::new(1))?;
        integrals.context.run(|| {
            let ground = Ground::closed(integrals, reference, model)?;
            let (f, _) = ground.fock1(v)?;
            let zero = DMatrix::zeros(ground.m, ground.m);
            let second = match ground.semilocal {
                Some(_) => ground.second(v, [&zero, &zero])?.as_slice().to_vec(),
                None => vec![],
            };
            Ok((f, second, ground.channel(0).frame.clone()))
        })
    }
    /// The +U first-order Fock (canonical orbitals) of the spin changes `v`, real or along
    /// `i v` (`v` antisymmetric), with the canonical orbitals in the orthonormal frame; `None`
    /// without +U.
    pub fn hubbard_fock(
        integrals: &MolecularIntegrals,
        reference: &MeanField,
        v: [&DMatrix<f64>; 2],
        imaginary: bool,
    ) -> Result<(Option<[DMatrix<f64>; 2]>, DMatrix<f64>)> {
        let model = check(integrals, reference, &Request::new(1))?;
        integrals.context.run(|| {
            let ground = Ground::closed(integrals, reference, model)?;
            Ok((
                ground.hubbard_fock(v, imaginary)?,
                ground.channel(0).frame.clone(),
            ))
        })
    }
    /// A screened hybrid's coupled exchange of `orbitals` (complex coefficients over the raw
    /// atomic basis) with the real symmetric `couplings`: its energy
    /// `-(a/2) sum_kl c_kl (rho_kl | rho_lk)` from the screened pair factors the response uses
    /// (`sum_P w_P |phi_k^+ L^P phi_l|^2`), and its explicit gradient at fixed coefficients
    /// ([`MolecularIntegrals::coupled_exchange_gradient`]).
    pub fn coupled_exchange(
        integrals: &MolecularIntegrals,
        functional: &str,
        orbitals: &[Vec<C64>],
        couplings: &DMatrix<f64>,
    ) -> Result<(f64, Vec<f64>)> {
        integrals.context.run(|| {
            let (Some(screening), Some((omega, fraction))) = (
                integrals.screening(functional)?,
                mandacaru_models::functional(functional)?.screened_exchange,
            ) else {
                return Err(invalid("the coupled exchange needs a screened hybrid"));
            };
            let setup = integrals
                .paw_setup
                .as_ref()
                .ok_or_else(|| invalid("the coupled exchange needs a PAW setup"))?;
            let m = integrals.m();
            let lu = integrals.lowdin.clone().lu();
            let solve = |part: Vec<f64>| {
                lu.solve(&nalgebra::DVector::from_vec(part))
                    .ok_or_else(|| invalid("a singular orthonormalization"))
            };
            let frame = orbitals
                .iter()
                .map(|c| {
                    let re = solve(c.iter().map(|z| z.re).collect())?;
                    let im = solve(c.iter().map(|z| z.im).collect())?;
                    Ok(re.zip_map(&im, C64::new))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut energy = 0.;
            crate::excitations::response::each_factor(&screening.eri, m, |w, l| {
                let projected: Vec<_> = frame.iter().map(|x| l.apply(x)).collect();
                for k in 0..frame.len() {
                    for j in 0..frame.len() {
                        let c = couplings[(k, j)];
                        if c != 0. {
                            energy -=
                                0.5 * fraction * c * w * frame[k].dotc(&projected[j]).norm_sqr();
                        }
                    }
                }
            })?;
            let gradient =
                integrals.coupled_exchange_gradient(setup, orbitals, couplings, omega, fraction)?;
            Ok((energy, gradient))
        })
    }
    /// The Fock matrices (orthonormal frame) of `functional` at the densities `d`, which may be
    /// complex, from the builder of the real-time path that reads `Im D` (a meta-GGA's current,
    /// +U's complex occupations).
    pub fn complex_fock(
        integrals: &MolecularIntegrals,
        functional: &str,
        d: &[DMatrix<C64>],
    ) -> Result<Vec<DMatrix<C64>>> {
        integrals.context.run(|| {
            let ctx = &integrals.context;
            let n = integrals.grid.index.points();
            let mut poisson = Poisson::isolated(ctx, &integrals.grid)?;
            let gradients = if mandacaru_models::functional(functional)?.requires_tau {
                Some(dft::orbital_gradients(integrals)?)
            } else {
                None
            };
            let screening = integrals.screening(functional)?;
            let (mut total, mut hartree) = (ctx.allocate::<C64>(n)?, ctx.allocate::<C64>(n)?);
            let (fock, _, _) = dft::fock_and_energy(
                integrals,
                &integrals.kohn_sham_core(),
                d,
                functional,
                &mut poisson,
                dft::EvalExtras {
                    orbital_gradients: gradients.as_ref(),
                    screened: screening.as_ref(),
                    field: None,
                    frozen_xc: None,
                },
                (total.as_mut_slice(), hartree.as_mut_slice()),
            )?;
            Ok(fock)
        })
    }
    /// `Im F1_s[i V]` (canonical orbitals) of the antisymmetric spin changes `v`: the
    /// antisymmetric channel of the kernel, `None` for a density-only one.
    pub fn imaginary_fock(
        integrals: &MolecularIntegrals,
        reference: &MeanField,
        v: [&DMatrix<f64>; 2],
    ) -> Result<Option<[DMatrix<f64>; 2]>> {
        let model = check(integrals, reference, &Request::new(1))?;
        integrals
            .context
            .run(|| Ground::closed(integrals, reference, model)?.imaginary_fock(v))
    }
}
