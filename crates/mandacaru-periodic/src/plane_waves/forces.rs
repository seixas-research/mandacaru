//! The forces of a converged plane-wave state, by the theorem of Hellmann and Feynman.
//!
//! The plane waves do not depend on the atoms, so no basis-set term exists. At the frozen
//! output density `rho`, its compensation moments `q` and the re-diagonalized bands the energy
//! depends on an atom `a` through
//!
//! * the projectors, `P[G, (a, i, l, m)] ~ exp(-i (k + G) . R_a)`, so `dP / dR_a = -i (k + G) P`
//!   on the columns of the atom: the projector term
//!   `2 sum f Im sum_(j in a) conj(T_j) [(D_ion + sum_b w_b B_b - eps dS) A]_j` with
//!   `A = P^H c` and `T = P^H [(k + G)_x c]` (`w_b = dE / dq_b`, `eps` the unshifted level);
//! * the short-range ionic potential, `E_sr = int rho v_sr`, in reciprocal space;
//! * the electrostatics and the partial core, whose derivatives are the orbital crystal's own
//!   (`gradient::electrostatic::contract`, `gradient::core::contract`) contracted with the
//!   reciprocal weights of the output density.
//!
//! As for the orbital crystal, the bands are re-diagonalized with the potentials of the OUTPUT
//! density first, so the force is exact to first order in the density residual.

use super::{
    basis::Basis,
    projectors::Projections,
    scf::{coupling, diagonalize_spins, spin_couplings, total_density, Couplings, Group},
    spinor::SpinOrbit,
};
use crate::{
    gradient::{self, core as core_forces, electrostatic, scf as gradient_scf, Layout, State},
    input::Crystal,
    real::PeriodicReal,
    setup::{
        electrostatics::max_wavenumber,
        fields::core_table,
        provider::{Core, Fields, Inputs, SetupDerivatives},
        shapes::{Atom, Shapes, Sites},
        PeriodicSetup,
    },
    solver::{
        fields::{exchange_correlation_in, local_potential_in, reciprocal_in},
        smeared_occupations_in, Options,
    },
};
use mandacaru_communications::Ranks;
use mandacaru_math::{
    block_eigen::Options as EigenOptions,
    fft::{frequency, Fft3},
    running_sum, Result,
};
use mandacaru_paw::reciprocal_tables::SpeciesTables;
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64};
use std::f64::consts::PI;

/// The converged state the forces are formed at.
pub(super) struct Converged<'a, R: PeriodicReal> {
    pub setup: &'a PeriodicSetup,
    pub medium: &'a Crystal<R>,
    pub basis: &'a Basis<R>,
    pub projections: &'a Projections<R>,
    /// The spin-orbit term of a spinor crystal (its `j`-resolved projectors and `W`).
    pub spin_orbit: Option<&'a SpinOrbit<R>>,
    pub tables: &'a [SpeciesTables],
    /// The short-range ionic potential on the grid.
    pub v_sr: &'a [R],
    /// The pseudo density of the output states and its compensation moments.
    pub density: &'a [R],
    /// The kinetic-energy density of the output states of a meta-GGA (one block per spin channel).
    pub tau: Option<&'a [R]>,
    pub moments: &'a [Complex<R>],
    /// The DFT+U correction and its converged shell occupations, when it is on.
    pub hubbard: Option<(&'a crate::hubbard::Spec, &'a [Vec<Complex<R>>])>,
    /// The converged state of the spheres' exact one-center terms (empty without them).
    pub sphere: &'a [Vec<Complex<R>>],
    /// The dual projections of a float32 run in a raw projector basis, which its sphere terms are
    /// applied through ([`super::scf::Couplings`]).
    pub dual_projections: Option<&'a Projections<R>>,
    /// The states of the last diagonalization (`n_G x bands` per k-point; `2 n_G` rows, the alpha
    /// block first, for a spinor).
    pub vectors: &'a [DMatrix<Complex<R>>],
    /// The occupations of those states, degeneracy included (the exchange of a hybrid is built from
    /// them).
    pub occupations: &'a [Vec<R>],
    pub options: &'a Options,
    /// The residual the re-diagonalization converges to.
    pub tolerance: R,
}

/// The owned geometry the orbital crystal's force provider borrows (`Inputs`), built from the
/// setup instead of a snapshot: the atoms, the compensation shapes and the partial cores.
pub(super) struct Geometry {
    atoms: Vec<Atom>,
    shapes: Shapes,
    /// The radius, the density and the kinetic-energy density (version 4 records) of the core.
    cores: Vec<Option<Core3>>,
}

type Core3 = (Vec<f64>, Vec<f64>, Option<Vec<f64>>);

impl Geometry {
    pub(super) fn new<R: PeriodicReal>(setup: &PeriodicSetup, medium: &Crystal<R>) -> Result<Self> {
        let atoms: Vec<Atom> = setup
            .centers
            .iter()
            .zip(&setup.atoms_species)
            .enumerate()
            .map(|(i, (&center, &species))| {
                let dataset = &setup.datasets[species];
                Atom {
                    center,
                    charge: if setup.is_ghost(i) {
                        0.0
                    } else {
                        dataset.valence_charge
                    },
                    compensation_radius: dataset.compensation_radius,
                }
            })
            .collect();
        let sites = Sites {
            atoms: &atoms,
            channels: &setup.channels,
            lattice: setup.lattice,
            sigma: setup.sigma,
        };
        let q_max = max_wavenumber(&medium.context, &setup.grid)?;
        let shapes = Shapes::new_on(Ranks::whole(), &medium.context, &sites, q_max)?;
        let cores = atoms
            .iter()
            .zip(&setup.atoms_species)
            .map(|(atom, &species)| {
                if atom.charge == 0.0 {
                    return Ok(None);
                }
                let dataset = &setup.datasets[species];
                Ok(core_table(
                    dataset.nlcc.applied,
                    dataset.nlcc.source.as_deref().unwrap_or(""),
                    dataset.smooth_core_density.as_slice(),
                )?
                .map(|values| {
                    (
                        dataset.r.as_slice().to_vec(),
                        values.to_vec(),
                        dataset
                            .smooth_core_tau
                            .as_ref()
                            .map(|t| t.as_slice().to_vec()),
                    )
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            atoms,
            shapes,
            cores,
        })
    }

    /// The atoms with their charges and compensation radii.
    pub(super) fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// The smooth core of every atom's dataset, where it has one.
    pub(super) fn cores(&self) -> Vec<Option<Core<'_>>> {
        self.cores
            .iter()
            .map(|core| {
                core.as_ref().map(|(radius, values, tau)| Core {
                    radius,
                    values,
                    kinetic: tau.as_deref(),
                })
            })
            .collect()
    }

    /// The borrowed geometry the orbital crystal's providers read.
    pub(super) fn inputs<'a>(
        &'a self,
        setup: &'a PeriodicSetup,
        cores: &'a [Option<Core<'a>>],
    ) -> Inputs<'a> {
        Inputs {
            grid: &setup.grid,
            shells: &setup.shells,
            projectors: &setup.projectors,
            kpoints: &setup.kpoints_cart,
            sites: Sites {
                atoms: &self.atoms,
                channels: &setup.channels,
                lattice: setup.lattice,
                sigma: setup.sigma,
            },
            shapes: &self.shapes,
            potentials: &setup.potentials,
            cores,
            dense_cutoff: setup.pins.dense_cutoff,
            truncation: setup.pins.truncation,
        }
    }

    /// The layout of a crystal without an orbital basis.
    pub(super) fn layout<R: PeriodicReal>(
        &self,
        setup: &PeriodicSetup,
        medium: &Crystal<R>,
    ) -> Layout {
        Layout {
            atoms: self.atoms.len(),
            m: 0,
            p: medium.p,
            spins: medium.spins,
            degeneracy: medium.degeneracy(),
            weights: setup.weights.clone(),
            row_owner: Vec::new(),
            projector_owner: setup.projectors.iter().map(|q| q.atom).collect(),
            reference: medium.reference.report(),
            request: gradient_scf::request(medium),
        }
    }
}

/// The spin components of a state block: the block itself, or for a spinor its alpha and beta
/// halves (`n_G` rows each).
pub(super) fn components<R: PeriodicReal>(
    vector: &DMatrix<Complex<R>>,
    spinor: bool,
) -> Vec<DMatrix<Complex<R>>> {
    if spinor {
        let n = vector.nrows() / 2;
        vec![
            vector.rows(0, n).into_owned(),
            vector.rows(n, n).into_owned(),
        ]
    } else {
        vec![vector.clone()]
    }
}

/// `sum_t block[s][t] x[t]` for each spin row `s`: a spin-blocked operator in projector space.
pub(super) fn spin_blocks<R: PeriodicReal>(
    blocks: &[[DMatrix<Complex<R>>; 2]; 2],
    x: &[DMatrix<Complex<R>>],
) -> Vec<DMatrix<Complex<R>>> {
    (0..2)
        .map(|s| &blocks[s][0] * &x[0] + &blocks[s][1] * &x[1])
        .collect()
}

/// The projector term, per atom: see the module documentation. A spinor adds the spin-orbit
/// projectors' own term and the DFT+U operator's, with the same `2 f Im conj(T) y` form.
fn projector_term<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    out: &mut [[R; 3]],
) -> Result<()> {
    let ctx = &c.medium.context;
    let spinor = c.medium.spinor;
    let owners: Vec<usize> = c.setup.projectors.iter().map(|q| q.atom).collect();
    let so_owners: Vec<usize> = c
        .setup
        .spin_orbit_projectors
        .iter()
        .map(|q| q.atom)
        .collect();
    let nk = c.medium.points.len();
    for (set, vector) in f.vectors.iter().enumerate() {
        let k = set % nk;
        let parts = components(vector, spinor);
        let bands = vector.ncols();
        let projection = c.projections.matrix(k);
        let amplitudes: Vec<DMatrix<Complex<R>>> = parts
            .iter()
            .map(|part| projection.adjoint() * part)
            .collect();
        let mut y: Vec<DMatrix<Complex<R>>> = amplitudes
            .iter()
            .map(|a| {
                let coupled = &f.couples[set / nk] * a;
                let overlapped = &f.augmentation * a;
                DMatrix::from_fn(a.nrows(), bands, |j, b| {
                    coupled[(j, b)] - overlapped[(j, b)].scale(f.eigenvalues[set][b])
                })
            })
            .collect();
        if let Some(blocks) = &f.hubbard_blocks {
            for (to, extra) in y.iter_mut().zip(spin_blocks(blocks, &amplitudes)) {
                *to += extra;
            }
        }
        let weights: Vec<R> = f.occupations[set]
            .iter()
            .map(|&occupation| c.medium.points[k].weight * occupation)
            .collect();
        let momenta = c.basis.sphere(k).cartesian::<R>(ctx)?;
        let so = c.spin_orbit.filter(|_| spinor).map(|term| {
            let sa: Vec<DMatrix<Complex<R>>> = parts
                .iter()
                .map(|part| term.projections.matrix(k).adjoint() * part)
                .collect();
            let ys = spin_blocks(&term.blocks, &sa);
            (term, ys)
        });
        for axis in 0..3 {
            for (s, part) in parts.iter().enumerate() {
                let waves = part.nrows();
                let moved = DMatrix::from_fn(waves, bands, |g, b| {
                    part[(g, b)].scale(momenta.as_slice()[3 * g + axis])
                });
                let t = projection.adjoint() * &moved;
                for (j, &atom) in owners.iter().enumerate() {
                    for b in 0..bands {
                        let term = (t[(j, b)].conj() * y[s][(j, b)]).im;
                        out[atom][axis] += R::constant(2.) * weights[b] * term;
                    }
                }
                if let Some((term, ys)) = &so {
                    let t = term.projections.matrix(k).adjoint() * &moved;
                    for (j, &atom) in so_owners.iter().enumerate() {
                        for b in 0..bands {
                            let value = (t[(j, b)].conj() * ys[s][(j, b)]).im;
                            out[atom][axis] += R::constant(2.) * weights[b] * value;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// `dE_sr / dR_a` of `E_sr = int rho v_sr`, with `v_sr(G) = sum_a t_a(|G|) exp(-i G . R_a) / Omega`:
/// `dv * sum_G Re conj(F(G)) (-i G) v_a(G)`, `F` the unnormalized transform of `rho`.
fn short_range_term<R: PeriodicReal>(
    c: &Converged<'_, R>,
    fft: &mut Fft3<R>,
    out: &mut [[R; 3]],
) -> Result<()> {
    let setup = c.setup;
    let ctx = &c.medium.context;
    let shape = setup.grid.index.shape();
    let total = setup.grid.index.points();
    let volume = setup.lattice.determinant().abs();
    let inverse = setup
        .lattice
        .try_inverse()
        .ok_or_else(|| crate::invalid("singular crystal lattice matrix"))?;
    let reciprocal = 2. * PI * inverse.transpose();
    let mut spectrum = ctx.allocate::<Complex<R>>(total)?;
    let total_rho = total_density(c.density, c.medium.spins, total);
    for (to, &rho) in spectrum.as_mut_slice().iter_mut().zip(&total_rho) {
        *to = Complex::new(rho, R::ZERO);
    }
    fft.transform(spectrum.as_mut_slice(), false)?;
    let dv = R::constant(c.medium.grid.index.dv());
    let mut at = 0;
    for ix in 0..shape[0] {
        for iy in 0..shape[1] {
            for iz in 0..shape[2] {
                let g = reciprocal
                    * nalgebra::Vector3::new(
                        frequency(ix, shape[0]),
                        frequency(iy, shape[1]),
                        frequency(iz, shape[2]),
                    );
                let length = g.norm();
                let density = spectrum.as_slice()[at].conj();
                at += 1;
                for (atom, &species) in setup.atoms_species.iter().enumerate() {
                    if setup.is_ghost(atom) {
                        continue;
                    }
                    let center = setup.centers[atom];
                    let angle = -(g[0] * center[0] + g[1] * center[1] + g[2] * center[2]);
                    let value =
                        Complex64::from_polar(c.tables[species].local.at(length)? / volume, angle);
                    for axis in 0..3 {
                        // -i G v
                        let d = Complex64::new(0., -g[axis]) * value;
                        let d = Complex::new(R::constant(d.re), R::constant(d.im));
                        out[atom][axis] += (density * d).re * dv;
                    }
                }
            }
        }
    }
    Ok(())
}

/// The converged state with the potentials of its OUTPUT density and the bands re-diagonalized
/// with them (as the orbital crystal's `freeze`): what the forces and the stress contract.
pub(super) struct Frozen<R: PeriodicReal> {
    pub vectors: Vec<DMatrix<Complex<R>>>,
    /// The unshifted levels of the re-diagonalization.
    pub eigenvalues: Vec<Vec<R>>,
    /// The occupations of those levels, degeneracy included.
    pub occupations: Vec<Vec<R>>,
    /// `D_ion + sum_a w_a B_a` at the output moments, plus the DFT+U operator of the spin channel
    /// (one matrix per channel): the coupling the forces and the stress differentiate the
    /// projectors against.
    pub couples: Vec<DMatrix<Complex<R>>>,
    pub augmentation: DMatrix<Complex<R>>,
    /// The DFT+U operator of a spinor crystal in its four spin blocks, when it is on.
    pub hubbard_blocks: Option<[[DMatrix<Complex<R>>; 2]; 2]>,
    /// The channel potentials `w_a = dE / dq_a` of the output density.
    pub moment_potentials: Vec<Complex<R>>,
    /// `v_ee + v_xc` on the grid (without the short-range ionic potential).
    pub local: Vec<R>,
    /// `v_xc` alone (the potential the partial core is differentiated against).
    pub xc: Vec<R>,
    /// `E_xc` of the output density, and the gradients and flux of a gradient functional.
    pub xc_energy: R,
    /// A meta-GGA's `v_tau`, one block per spin channel and its spin average.
    pub kinetic: Option<(Vec<Vec<R>>, Vec<R>)>,
    /// `dE_nl / d eps` of the rVV10 kernel at the output density, for that functional.
    pub nonlocal: Option<[[R; 3]; 3]>,
    pub gradients: Option<Vec<R>>,
    pub flux: Option<Vec<R>>,
    /// `rho_G` of the output density (the crystal's phase and the volume element included).
    pub density_g: Vec<Complex<R>>,
    _held: mandacaru_math::Reservation,
}

/// The potentials of the output density and the re-diagonalized bands of `c`.
pub(super) fn freeze<R: PeriodicReal>(
    c: &Converged<'_, R>,
    fft: &mut Fft3<R>,
) -> Result<Frozen<R>> {
    let (setup, medium) = (c.setup, c.medium);
    let ctx = &medium.context;
    let n = medium.grid.index.points();
    let operators = setup.operators()?.rounded::<R>();
    let terms = exchange_correlation_in(medium, fft, c.density, c.tau)?;
    let nonlocal = match (
        &terms.nonlocal_source,
        mandacaru_models::functional(&medium.functional)?.nonlocal_b,
    ) {
        (Some(source), Some(b)) => Some(mandacaru_models::nonlocal::strain(
            ctx,
            &medium.grid,
            source.density.as_slice(),
            source.sigma.as_slice(),
            mandacaru_models::nonlocal::Options {
                b,
                ..Default::default()
            },
        )?),
        _ => None,
    };
    // The spin average of the exchange-correlation potential: what the partial core, split in
    // halves between the spins, is differentiated against.
    let spins = medium.spins;
    let xc: Vec<R> = (0..n)
        .map(|k| {
            running_sum((0..spins).map(|s| terms.potential.as_slice()[s * n + k]))
                / R::constant(spins as f64)
        })
        .collect();
    let xc_energy = terms.energy;
    // A spinor's blocks are its Pauli channels and the potential the core's kinetic density is
    // differentiated against is the charge channel's.
    let kinetic: Option<(Vec<Vec<R>>, Vec<R>)> = terms.kinetic_potential.as_ref().map(|v| {
        let channels = if medium.spinor {
            medium.field_channels()
        } else {
            spins
        };
        let blocks: Vec<Vec<R>> = (0..channels)
            .map(|s| v.as_slice()[s * n..(s + 1) * n].to_vec())
            .collect();
        let average = if medium.spinor {
            blocks[0].clone()
        } else {
            (0..n)
                .map(|k| running_sum(blocks.iter().map(|b| b[k])) / R::constant(spins as f64))
                .collect()
        };
        (blocks, average)
    });
    let gradients = terms.gradients.map(|b| b.as_slice().to_vec());
    let flux = terms.flux.map(|b| b.as_slice().to_vec());
    let local = local_potential_in(medium, fft, c.density, c.moments, terms.potential, None)?;
    // A spinor keeps all its Pauli channels in one potential; a collinear crystal one per spin.
    let potentials: Vec<Vec<R>> = if medium.spinor {
        let mut all = local.local.as_slice().to_vec();
        for (a, &b) in all[..n].iter_mut().zip(c.v_sr) {
            *a += b;
        }
        vec![all]
    } else {
        (0..spins)
            .map(|s| {
                local.local.as_slice()[s * n..(s + 1) * n]
                    .iter()
                    .zip(c.v_sr)
                    .map(|(&a, &b)| a + b)
                    .collect()
            })
            .collect()
    };
    let couple = coupling(medium, &operators.ion_operator, local.moments.as_slice());
    let mut hubbard_blocks = match (medium.spinor, c.hubbard) {
        (true, Some((spec, occupations))) => {
            Some(super::spinor::hubbard_blocks(spec, medium, occupations)?)
        }
        _ => None,
    };
    let mut coupled = if medium.spinor {
        Couplings::plain(vec![couple])
    } else {
        spin_couplings(
            c.hubbard.map(|(spec, _)| spec),
            medium,
            &couple,
            c.hubbard.map_or(&[][..], |(_, n)| n),
            c.sphere,
        )?
    };
    // The exact exchange of a screened hybrid, built from the converged states: the bands are
    // re-diagonalized with it, and the sphere terms of its coupling are differentiated with the rest.
    let fock = if mandacaru_models::functional(&medium.functional)?
        .screened_exchange
        .is_some()
    {
        let fock = super::exchange::build(
            medium,
            c.basis,
            c.projections,
            fft,
            c.vectors,
            c.occupations,
            super::exchange::Divergence::of(c.options.exxdiv_treatment, c.setup.pins.truncation),
        )?;
        if medium.spinor {
            // The spheres of the exchange act on the projections like the DFT+U operator.
            hubbard_blocks = Some(super::spinor::add_blocks(
                hubbard_blocks.take(),
                super::spinor::split_blocks(&fock.one_center[0]),
            ));
        } else {
            for (couple, one_center) in coupled.couples.iter_mut().zip(&fock.one_center) {
                *couple += one_center;
            }
        }
        Some(fock)
    } else {
        None
    };

    // The copy of the states the re-diagonalization overwrites, the levels and occupations, and
    // the largest k-point's states scaled by one momentum component (one is alive at a time).
    let scalar = std::mem::size_of::<Complex<R>>();
    let copies = c.vectors.iter().map(|v| v.len().saturating_mul(scalar));
    let largest = copies.clone().max().unwrap_or(0);
    let held = ctx.reserve(copies.fold(largest, usize::saturating_add))?;
    let mut vectors = c.vectors.to_vec();
    let when = "the re-diagonalization of the forces and stress";
    let eigenvalues = if medium.spinor {
        let v_tau: Option<Vec<R>> = kinetic
            .as_ref()
            .map(|(blocks, _)| blocks.iter().flatten().copied().collect());
        super::spinor::diagonalize_frozen(
            ctx,
            &super::spinor::Frame {
                basis: c.basis,
                projections: c.projections,
                spin_orbit: c.spin_orbit,
                couple: &coupled.couples[0],
                augmentation: &operators.augmentation,
                hubbard: hubbard_blocks.as_ref(),
                potential: &potentials[0],
                channels: medium.field_channels(),
                exchange: fock.as_ref().map(|f| f.compressed.as_slice()),
                kinetic: v_tau.as_deref(),
            },
            fft,
            &mut vectors,
            &EigenOptions::with_tolerance(c.tolerance),
            when,
        )?
    } else {
        diagonalize_spins(
            &potentials,
            kinetic.as_ref().map(|(blocks, _)| blocks.as_slice()),
            fock.as_ref().map(|f| f.compressed.as_slice()),
            ctx,
            c.basis,
            c.projections,
            &coupled.couples,
            coupled.sphere(c.dual_projections),
            &operators.augmentation,
            fft,
            &mut vectors,
            &Group::whole(
                c.basis.counts().len(),
                c.vectors.first().map_or(0, |v| v.ncols()),
            ),
            &EigenOptions::with_tolerance(c.tolerance),
            false,
            when,
        )?
        .0
    };
    let (_, occupations, _) = smeared_occupations_in(
        medium,
        &eigenvalues,
        c.options,
        R::constant(medium.degeneracy()),
    )?;
    let total = total_density(c.density, spins, n);
    let density_g = reciprocal_in(medium, fft, &total)?.as_slice().to_vec();
    Ok(Frozen {
        vectors,
        eigenvalues,
        occupations,
        couples: coupled.with_raw_sphere(),
        augmentation: operators.augmentation,
        hubbard_blocks,
        moment_potentials: local.moments.as_slice().to_vec(),
        local: local.local.as_slice().to_vec(),
        xc,
        xc_energy,
        kinetic,
        nonlocal,
        gradients,
        flux,
        density_g,
        _held: held,
    })
}

/// The force on every atom (Hartree per Bohr, Cartesian) at the frozen state `f` of `c`.
pub(super) fn forces<R: PeriodicReal>(
    c: &Converged<'_, R>,
    f: &Frozen<R>,
    fft: &mut Fft3<R>,
) -> Result<Vec<[R; 3]>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let (setup, medium) = (c.setup, c.medium);
    let ctx = &medium.context;
    let atoms = setup.centers.len();
    let mut dedr = vec![[R::ZERO; 3]; atoms];
    projector_term(c, f, &mut dedr)?;
    short_range_term(c, fft, &mut dedr)?;
    if mandacaru_models::functional(&medium.functional)?
        .screened_exchange
        .is_some()
    {
        let owners: Vec<usize> = setup.projectors.iter().map(|q| q.atom).collect();
        super::exchange::forces(
            medium,
            c.basis,
            c.projections,
            fft,
            &f.vectors,
            &f.occupations,
            super::exchange::Divergence::of(c.options.exxdiv_treatment, c.setup.pins.truncation),
            &owners,
            &mut dedr,
        )?;
    }

    // The electrostatics and the partial core, through the orbital crystal's own contraction.
    let geometry = Geometry::new(setup, medium)?;
    let cores = geometry.cores();
    let provider = SetupDerivatives::new(
        ctx,
        geometry.inputs(setup, &cores),
        geometry.layout(setup, medium),
        setup.operators()?.rounded::<R>(),
    )?;
    let mut weights: Vec<Complex<R>> = f.density_g.clone();
    crate::solver::fields::weigh_by_coulomb(medium, &mut weights)?;
    let frozen = gradient_frozen(weights, f, c.moments);
    let es = electrostatic::contract(&provider, &frozen)?;
    let core = core_forces::contract(&provider, &frozen)?;
    let core_kinetic = core_forces::kinetic(&provider, &frozen)?;
    for atom in 0..atoms {
        for axis in 0..3 {
            dedr[atom][axis] += es.hats[atom][axis]
                + es.ion[atom][axis]
                + es.dense[atom][axis]
                + es.constants[atom][axis]
                + core[atom][axis]
                + core_kinetic[atom][axis];
        }
    }
    if let Some(group) = point_group(medium)? {
        symmetrize_vectors(group, &mut dedr);
    }
    Ok(dedr.into_iter().map(|d| [-d[0], -d[1], -d[2]]).collect())
}

/// The point group that completes a sum over the k points of a reduced mesh, `None` for a whole
/// mesh (or one halved by time reversal, whose pairs give equal contributions).
pub(super) fn point_group<R: PeriodicReal>(
    medium: &Crystal<R>,
) -> Result<Option<&crate::point_group::PointGroup>> {
    if medium.permutations.is_empty() {
        return Ok(None);
    }
    medium
        .description
        .as_ref()
        .and_then(|d| d.point_group.as_ref())
        .filter(|g| g.len() == medium.permutations.len())
        .map(Some)
        .ok_or_else(|| {
            crate::invalid(
                "completing a sum over the k stars needs the point group of the kept operations",
            )
        })
}

/// `(1/n) sum_s R_s^T f_{s(A)}` of a per-atom vector, in the precision `R` (each rotation entry
/// is rounded once).
pub(super) fn symmetrize_vectors<R: PeriodicReal>(
    group: &crate::point_group::PointGroup,
    per_atom: &mut [[R; 3]],
) {
    let source = per_atom.to_vec();
    let weight = R::constant(1. / group.len() as f64);
    for (a, out) in per_atom.iter_mut().enumerate() {
        let mut sum = [R::ZERO; 3];
        for (r, map) in group.rotations().iter().zip(group.atom_maps()) {
            for (i, entry) in sum.iter_mut().enumerate() {
                for j in 0..3 {
                    *entry += R::constant(r[(j, i)]) * source[map[a]][j];
                }
            }
        }
        *out = sum.map(|x| x * weight);
    }
}

/// `(1/n) sum_s R_s g R_s^T` of a rank-2 tensor, in the precision `R`.
pub(super) fn symmetrize_tensor<R: PeriodicReal>(
    group: &crate::point_group::PointGroup,
    g: &mut [[R; 3]; 3],
) {
    let source = *g;
    let weight = R::constant(1. / group.len() as f64);
    for (a, row) in g.iter_mut().enumerate() {
        for (b, entry) in row.iter_mut().enumerate() {
            let mut sum = R::ZERO;
            for r in group.rotations() {
                for i in 0..3 {
                    for j in 0..3 {
                        sum += R::constant(r[(a, i)] * r[(b, j)]) * source[i][j];
                    }
                }
            }
            *entry = sum * weight;
        }
    }
}

/// The frozen fields the orbital crystal's force contraction reads, from the reciprocal weights.
fn gradient_frozen<R: PeriodicReal>(
    weights: Vec<Complex<R>>,
    f: &Frozen<R>,
    moments: &[Complex<R>],
) -> gradient::Frozen<Fields<R>, R> {
    gradient::Frozen {
        state: State { bands: Vec::new() },
        fields: {
            let mut fields = Fields::new(Vec::new(), f.xc.clone(), weights, moments.to_vec());
            fields.kinetic = f.kinetic.clone();
            fields
        },
        q: moments.to_vec(),
        hubbard: None,
        hubbard_orthonormal: None,
    }
}
