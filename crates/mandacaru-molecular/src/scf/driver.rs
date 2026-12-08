//! The restricted and unrestricted Hartree-Fock SCF in the scalar of the integrals: the same
//! starts, the same restarts off a saddle and the same settled second pass as the float64
//! driver, with every number (the one-body operator, the guesses, the Fock matrices, the DIIS
//! window, the orbitals, the energies) of the scalar `R`, and so of float32 for float32
//! integrals.
use super::*;

/// `c` with columns `i` and `a` rotated into each other by `angle` (radians).
fn rotate_pair<R: MolecularReal>(c: &Matrix<R>, i: usize, a: usize, angle: f64) -> Matrix<R> {
    let mut out = c.clone();
    let (cos, sin) = (R::constant(angle.cos()), R::constant(angle.sin()));
    for k in 0..c.nrows() {
        out[(k, i)] = c[(k, i)] * cos + c[(k, a)] * sin;
        out[(k, a)] = -c[(k, i)] * sin + c[(k, a)] * cos;
    }
    out
}

/// The determinant of the spinors of the two spin channels' orbitals: the occupied orbitals of
/// both spins first (spin up over the first `m` rows, spin down over the second), then the empty.
fn collinear<R: MolecularReal>(ca: &Matrix<R>, cb: &Matrix<R>, particles: [usize; 2]) -> Matrix<R> {
    let m = ca.nrows();
    let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
    let mut column = 0;
    for occupied in [true, false] {
        for (spin, (c, &n)) in [ca, cb].into_iter().zip(&particles).enumerate() {
            let range = if occupied { 0..n } else { n..m };
            for j in range {
                for i in 0..m {
                    out[(spin * m + i, column)] = c[(i, j)];
                }
                column += 1;
            }
        }
    }
    out
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The core operator of `method` in the orthonormal frame (two-component spin-orbit included
    /// for GHF on a spin-orbit PAW dataset).
    pub(crate) fn core_operator(&self, method: SpinRep) -> Result<Matrix<R>> {
        let m = self.m();
        let spatial = Matrix::<R>::from_fn(m, m, |i, j| {
            Complex::new(self.one.as_slice()[i * m + j], R::ZERO)
        });
        if method != SpinRep::Spinor {
            return Ok(spatial);
        }
        let mut h = Matrix::<R>::from_fn(2 * m, 2 * m, |i, j| {
            if i / m == j / m {
                spatial[(i % m, j % m)]
            } else {
                Complex::default()
            }
        });
        if let Some(spin_orbit) = super::super::spinor_dft::spin_orbit_term(self)? {
            if spin_orbit.shape() != (2 * m, 2 * m) {
                return Err(invalid("spin-orbit matrix must be (2m, 2m)"));
            }
            h += spin_orbit;
        }
        Ok(h)
    }

    /// The Hartree-Fock SCF (`"rhf"` or `"uhf"`) of `particles` (spin-up and spin-down
    /// electrons) in the scalar of the integrals, from the guesses of `options`.
    pub fn mean_field_generic(
        &self,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField<R>> {
        self.context.run(|| {
            let method = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            self.scf(method, particles, options, None)
        })
    }

    /// [`Self::mean_field_generic`] on a group of `ranks`, the Fock matrices built from this
    /// rank's share of the Cholesky vectors ([`MolecularIntegrals::cholesky_on`]). Every rank of
    /// the group calls it and ends with the same state: each Coulomb and exchange matrix is the
    /// left fold over the vectors in pivot order, passed from rank to rank, and everything else
    /// is computed alike on every rank. A generalized (spinor) method, a symmetrized SCF and a
    /// complex density are refused by name.
    pub fn mean_field_generic_on(
        &self,
        shared: &crate::SharedCholesky<R>,
        ranks: mandacaru_transport::Ranks<'_>,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField<R>> {
        self.require_share(shared, ranks)?;
        self.context.run(|| {
            let method = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            if method == SpinRep::Spinor {
                return Err(mandacaru_math::Error::Unsupported(
                    "generalized Hartree-Fock is not run on a group of ranks".into(),
                ));
            }
            if options.symmetrize {
                return Err(mandacaru_math::Error::Unsupported(
                    "an SCF symmetrized onto the point group is not run on a group of ranks".into(),
                ));
            }
            // The share holds the group's endpoint, which is not `Sync`: the `Arc` only counts
            // the owners on this thread (the SCF runs on the calling thread of `context.run`).
            #[allow(clippy::arc_with_non_send_sync)]
            let two_body: Arc<dyn TwoBody<R> + '_> =
                Arc::new(crate::shared_cholesky::SharedFock::new(shared, ranks));
            self.scf(method, particles, options, Some(two_body))
        })
    }

    fn scf<'a>(
        &'a self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        two_body: Option<Arc<dyn TwoBody<R> + 'a>>,
    ) -> Result<MeanField<R>> {
        let m = self.m();
        if particles.iter().any(|n| *n > m)
            || (method == SpinRep::Restricted && particles[0] != particles[1])
            || options.max_iterations == 0
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
        {
            return Err(invalid(INVALID_SCF));
        }
        // Refused (or built) before the integrals: a request the projection cannot serve costs
        // nothing.
        self.require_hartree_fock_core()?;
        self.require_no_supercell_hubbard()?;
        let has_spin_orbit = self.has_spin_orbit();
        if method != SpinRep::Spinor && has_spin_orbit {
            return Err(mandacaru_math::Error::Unsupported(
                "spin-collinear Hartree-Fock of a molecule with spin-orbit datasets is not \
                 available: use generalized Hartree-Fock (ghf), a variational solver, or \
                 spinor Kohn-Sham (spinor_kohn_sham)"
                    .into(),
            ));
        }
        let projector = self.density_projector(method, options)?;
        let projector = projector.as_ref();
        let source = match two_body {
            Some(two_body) => FockSource {
                integrals: self,
                two_body,
                session: None,
            },
            None => FockSource::whole(self)?,
        };
        let workspace = self.context.reserve(
            product(&[2 * m, 2 * m, 16, 160])?
                .checked_add(product(&[options.max_iterations, 128, 4])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let h = self.core_operator(method)?;
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let (_, core) = eigen(h.clone())?;
        let mut starts = vec![if method == SpinRep::Unrestricted {
            vec![core.clone(), core.clone()]
        } else {
            vec![core.clone()]
        }];
        if options.guesses >= 2 {
            if method == SpinRep::Unrestricted {
                let da = density(&core, particles[0]);
                let db = density(&core, particles[1]);
                let f = fock(
                    source.two_body.as_ref(),
                    &h,
                    &[da, db],
                    SpinRep::Unrestricted,
                )?;
                let mut spin_starts = Vec::with_capacity(2);
                for f_s in f {
                    let (_, c) = eigen(hermitian((&h + f_s) * half))?;
                    spin_starts.push(c);
                }
                starts.push(spin_starts);
            } else {
                let d = density(
                    &core,
                    if method == SpinRep::Restricted {
                        particles[0]
                    } else {
                        particles.iter().sum()
                    },
                );
                let f = fock(source.two_body.as_ref(), &h, &[d], method)?.remove(0);
                let (_, c) = eigen(hermitian((&h + f) * half))?;
                starts.push(vec![c]);
            }
        }
        if method == SpinRep::Unrestricted
            && options.guesses >= 3
            && particles[0] == particles[1]
            && particles[0] > 0
            && particles[0] < m
        {
            let (i, a) = (particles[0] - 1, particles[0]);
            let ca = rotate_pair(&core, i, a, 0.3);
            let cb = rotate_pair(&core, i, a, -0.3);
            starts.push(vec![ca, cb]);
        }
        if method == SpinRep::Spinor && options.guesses >= 3 && !has_spin_orbit {
            let uhf = self.scf(SpinRep::Unrestricted, particles, options, None)?;
            starts.push(vec![collinear(
                &uhf.coefficients[0],
                &uhf.coefficients[1],
                particles,
            )]);
        }
        let better = |candidate: &Candidate<R>, best: Option<&Candidate<R>>| {
            best.is_none_or(|best| candidate.beats(best, options.tolerance))
        };
        let mut best: Option<Candidate<R>> = None;
        let mut restarts = Vec::new();
        for start in &starts {
            let candidate = iterate(
                &source,
                method,
                &h,
                particles,
                start.clone(),
                options,
                projector,
                0,
            )?;
            // A non-aufbau RHF stationary point is a saddle: restart once from it with the
            // offending pair mixed.
            if let Some((i, a)) = candidate.unstable_pair {
                restarts.push(vec![rotate_pair(&candidate.coefficients[0], i, a, 0.3)]);
            }
            if better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        for start in restarts {
            let candidate = iterate(&source, method, &h, particles, start, options, projector, 0)?;
            if better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        if !best.as_ref().is_some_and(|b| b.converged) {
            for start in starts.into_iter().rev() {
                let candidate = iterate(
                    &source,
                    method,
                    &h,
                    particles,
                    start,
                    options,
                    projector,
                    SETTLE_ITERATIONS,
                )?;
                if better(&candidate, best.as_ref()) {
                    best = Some(candidate);
                }
            }
        }
        let best = best.ok_or_else(|| invalid("SCF requires at least one start"))?;
        self.finish_collinear(
            method, particles, options, best, workspace, &h, &source, projector,
        )
    }

    /// The state of the converged `best`: its natural orbitals, the reference energy and the
    /// occupations of the determinant.
    fn finish_collinear(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        best: Candidate<R>,
        mut workspace: Reservation,
        h: &Matrix<R>,
        source: &FockSource<'_, R>,
        projector: Option<&Arc<DensityProjector<R>>>,
    ) -> Result<MeanField<R>> {
        let m = self.m();
        let mut natural_occupations = vec![];
        let model_orbitals = if method == SpinRep::Unrestricted {
            let (mut occupations, c) =
                DensityProjector::diagonalize(projector, &best.densities[0] + &best.densities[1])?;
            occupations.reverse();
            natural_occupations = occupations;
            Matrix::from_fn(m, m, |i, j| c[(i, m - 1 - j)])
        } else if method == SpinRep::Spinor {
            Matrix::from_fn(2 * m, 2 * m, |i, j| {
                best.coefficients[0][(i, if j < m { 2 * j } else { 2 * (j - m) + 1 })]
            })
        } else {
            best.coefficients[0].clone()
        };
        let model_particles = if method == SpinRep::Spinor {
            let n: usize = particles.iter().sum();
            [n.div_ceil(2), n / 2]
        } else {
            particles
        };
        let kramers_pairing = if method == SpinRep::Spinor {
            (0..particles.iter().sum::<usize>() / 2)
                .map(|i| best.energies[0][2 * i + 1] - best.energies[0][2 * i])
                .fold(R::ZERO, R::larger)
        } else {
            R::ZERO
        };
        let reference_energy = if method == SpinRep::Unrestricted {
            let d = vec![
                density(&model_orbitals, particles[0]),
                density(&model_orbitals, particles[1]),
            ];
            let f = fock(source.two_body.as_ref(), h, &d, method)?;
            energy(&d, &f, h, method)
        } else {
            best.energy
        };
        let occupations = {
            let filled: Vec<usize> = match method {
                SpinRep::Spinor => vec![particles.iter().sum()],
                SpinRep::Restricted => vec![particles[0]],
                SpinRep::Unrestricted => particles.to_vec(),
            };
            best.energies
                .iter()
                .zip(filled)
                .map(|(levels, n)| super::super::occupation::aufbau(levels.len(), n))
                .collect()
        };
        workspace.shrink_to(
            product(&[2 * m, 2 * m, 16, 24])?
                .checked_add(product(&[options.max_iterations, 128])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let mut state = MeanField {
            method,
            electronic_energy: best.energy,
            reference_energy,
            converged: best.converged,
            iterations: best.history,
            particles: model_particles,
            energies: best.energies,
            coefficients: best.coefficients,
            densities: best.densities,
            occupations,
            aufbau_inversion: best.aufbau_inversion,
            entropy_energy: best.entropy,
            smearing_width: None,
            natural_occupations,
            model_orbitals,
            frame_error: None,
            model: Mutex::new(None),
            kramers_pairing,
            functional: None,
            hartree_energy: R::ZERO,
            xc_energy: R::ZERO,
            hubbard_energy: None,
            hubbard: None,
            projection: projector.map(|projector| projector.record()),
            periodic_reference: None,
            _memory: workspace,
        };
        state.fix_frame(self)?;
        Ok(state)
    }
}
