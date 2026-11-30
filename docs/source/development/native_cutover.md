# Native computational architecture

The target architecture has one Rust computational engine. Python supplies the
public interface, array conversion, ASE integration, visualization and external
service adapters. Numerical routines have one implementation, with no Python
fallback and no alternative-backend aliases.

Scientific behavior must be preserved through independent reference cases,
analytic limits, derivative checks and the existing ASE examples. The earlier
cutover removed public functionality before replacement paths were complete;
the features that were never ported are collected in
[the not-yet-available table](#not-yet-available). Removing an old implementation
requires identifying every caller and moving its numerical work first; an
unsupported feature must never silently select an unrelated calculation.

See [the implemented ownership and dependency boundaries](architecture.md) for
the current calculator, lazy Hamiltonian and array-transfer contracts, and
[the history](history.md) for how each phase of the migration closed. This page is
the single live status page.

(cutover-state)=
## Where the migration stands

The boundary of this page is that a package is done when no numerics are left in
its Python. By that boundary the numerical migration is complete: every package
of the plan has moved to Rust, the variational quantum paths included, and what
remains of `src/mandacaru` is option validation, array hand-off, result views, log
tables and the SDK adapters. The public `mandacaru.basis` and
`mandacaru.pseudopotentials` exports are thin hand-offs to Rust.

- **Periodic quantum forces.** The force of a quantum method on a PAW-LCAO
  supercell is analytic, in Rust. The forces on an HAO or Gaussian supercell are
  central differences, which the engine runs from one request
  (`engine::session::periodic_quantum`): every displaced full calculation and the
  difference are Rust; `force_details["scheme"]` says so. The crystal stress of a
  quantum method raises for every basis.

The Wannier setup is no longer on the boundary: `calc.wannier(...)` sends Rust only
the user's choices (mesh, trial functions, bands, windows), and the mesh states, the
atom centers and the PAW channels of the overlaps come from the crystal's native
setup, shared with the Berry code.

Beside the migration, and in Rust only, the following engine work is open: the
forces and stress per k-point of the parallel layout, then the setup's per-k loop,
the post-processing and an automatic crystal layout; the spinor response kernel of the
noncollinear meta-GGA (r2SCAN); and, in the variational kernels, a parallel scatter
that reproduces the serial sums bit for bit. The open defects are under
[Open findings](#cutover-open-findings), and each row of the coverage table says
what is partial in its own area.

## Coverage audit

`scripts/numerics_budget.py` counts, for every module of `src/mandacaru`, the
Python that still does numerical work: NumPy and SciPy calls outside array
hand-off, `@`, `math` calls, builtin reductions, loops and comprehensions over
data, dynamic access to numerical modules and imports outside the allowlist. It
reads the syntax tree, so docstrings, comments and strings score zero and an
alias, a from-import or a function-local import is still counted.
`test/architecture/python_numerics_budget.toml` is the allowlist: one row per
module with its measured counts, 33 rows in all. Thirty-two are zero-tier rows
(3,286 source lines): 22 name the category hand-off, 9 validation and one
result-view, and none shows a hard counter. A zero-tier row would carry a wave
and a `dies` date only while it still held a hard counter or a policy to port;
none does now. Function-level exceptions waive the exact counts of one function
in a closed category (hand-off, validation or log-table, the last for the
printed tables). A row can only be lowered; a module without a row in the zero
tier (`pseudopotentials`, `basis`, `integrals`, `models` and the PAW
integrations, the `integrations/paw*.py` modules) is budgeted at zero. Every
other module (the calculator, the quantum side and the utilities) is
ratchet-only: its counts can only fall, with no date. One row remains there,
`backends/providers.py`, and its only count is the SDK import probe:
`provider_available` imports the SDK on purpose, because the import proves that
it loads.
`python scripts/check_architecture.py` runs the comparison and warns 30 days
before a `dies` date, and `python scripts/numerics_budget.py --ratchet` records
a port by lowering the row. The coverage table below says which native routine
replaces which numerical Python; it does not infer parity from a module name.

| Area | Current native coverage | Not yet native, or raises |
| --- | --- | --- |
| Molecular mean field | RHF/UHF/GHF, all six all-electron molecular XC choices, PAW Kohn–Sham (including HSE06 screened exchange, one-center terms and, for open shells, the spin-scaling remainder of the spheres' short-range semilocal exchange), stationary all-electron forces, stationary PAW-LCAO RHF/UHF/KS forces (including HSE06), analytic spinor Hartree–Fock (`ghf`) forces on a PAW-LCAO molecule (the spin-orbit projection term and the exact exchange of the occupied spinors in the four spin blocks), variational molecular PAW forces, Fermi–Dirac occupations of a degenerate frontier shell, real/radial bases, and a deterministic frame for the exactly degenerate orbital clusters (within 1e-8: fixed lab-frame orientation about the nuclear charge centroid) and the orbital signs of the RHF canonical and UHF natural orbitals (`molecular/frame.rs`; mean-field energies and forces unchanged), and a deterministic frame for the Kramers pairs of a GHF state (the spin projection on a fixed axis diagonal inside the pair, the second spinor the time reversal of the first: `molecular/kramers_frame.rs`), and the projection of an RHF density onto the point group at every iteration (`scf_options={"symmetrize": True}`, off by default, `molecular/scf/symmetrize.rs`: a constraint, with a stationarity and a stability test on the totally symmetric rotations) | Hartree–Fock frozen-core exchange for a partially filled core subshell (it raises, naming the element). The density projection raises by name for `uhf`, `ghf`, every Kohn–Sham method, a PAW molecule, a periodic supercell and a molecule whose sampled operations are not orthogonal on the grid. The frame leaves a cluster of more than two degenerate spinors of a GHF state, spinor Kohn–Sham states, periodic grids and supercells, and fractional or non-aufbau occupations as the SCF returned them (on a periodic grid, a supercell or a non-aufbau restricted or unrestricted reference, an active space that splits an exactly degenerate group is refused for a force and warned in the run log; an active space of Kramers pairs that cuts a degenerate group of more than one pair is refused by name; spinor Kohn–Sham states are not checked); a cluster no lab-frame moment resolves raises when a model or active space is built on it ([Degenerate orbitals](#degenerate-orbitals)) |
| Periodic calculations | LDA/PBE/meta-GGA/HSE06 iterations (a hybrid crystal carries the compensation charges and the one-center screened terms of its PAW spheres, read from the dataset files recorded with the SHA-256 of their content (`content_sha256`) in the snapshot's `sites` block; the exchange operator is part of the mixed state), two-component LDA/PBE/r²SCAN/rVV10/HSE06 spinor SCF and bands, spectra, Ewald primitives, the crystal build itself (the setup reduces the k mesh by the space group, builds the basis and the PAW spheres, and writes the `setup` and `sites` blocks of a saved crystal, all in Rust), analytic forces and stress, DFT+U (Dudarev and Liechtenstein forms, linear-response U, a symmetry-reduced k mesh whose occupation matrices are completed over the kept operations, a collinear magnetic crystal that keeps the operations preserving its moments, the screened hybrid on top of them (`E = E_HSE06[D] + E_U[n(D)]` for an unpolarized, spin-polarized or antiferromagnetic crystal on the whole mesh, its time-reversal half or a mesh the space group reduces: SCF, analytic forces and stress, the snapshot route and the bands and Berry frames; reduced against whole mesh to 4e-12 Ha or better, forces and stress against finite differences of the reconverged free energy), and the repetition of a moment-seeded SCF that ends unconverged from the integer diagonal occupation starts, keeping the converged run of lowest free energy (`Crystal::solve_with`; [DFT+U](../guide/dft_u.md)) and native finite-size corrections (KZK, MPC, CCMH) | Spinor DFT+U on a screened hybrid (a spinor crystal with `hse06` and `hubbard_u` raises by name). The electronic response is native for insulating crystals only (the Bethe-Salpeter equation, the velocity-gauge real-time propagation and the dielectric function: see the excited-states and real-time rows below); metals and hybrids raise, and so does a spinor meta-GGA crystal in the real-time propagation (a spinor crystal with `lda` or `pbe` propagates; the xenon test gates its TD-Hartree kick against the remainder-free dielectric function at 2.1e-4, gate 1e-3); the Bethe-Salpeter equation and the dielectric function take a spinor crystal, with or without spin-orbit coupling, because the momentum matrix carries the velocity of the spin-orbit term. A hybrid (HSE06) crystal runs on a k mesh reduced by the space group, spin-orbit crystals included: its exact exchange sums over the listed points and rotates the states of each to the rest of its star. When the group does not reduce the mesh beyond time reversal, the setup halves a nonmagnetic hybrid crystal's mesh by time reversal alone, and the exchange builds the states at a missing `-k` from those at `k` (their conjugates, a spinor's Kramers partners, the projections reversed through the complex-harmonic projectors). With `symmetry=False` the mesh of a magnetic crystal is never halved by time reversal; a magnetic spinor hybrid runs on the whole mesh or on the mesh reduced by its magnetic group, and the `kmesh_symmetry` line of the run log's `[SYMMETRY]` block says which ([run log](#run-log-symmetry)). Periodic forces and stress are analytic (Rust) for LDA, PBE, r²SCAN, rVV10 and HSE06, unpolarized, spin-polarized and with spin-orbit coupling ([Forces](../guide/forces_relaxation.md)). The analytic gradient and stress of a hybrid carry its compensation and one-center screened terms. The forces and stress of a spinor hybrid DFT+U crystal, the stress of a Tkatchenko–Scheffler crystal and `float32` forces, stress and DFT+U raise; so do `hubbard_response`, excited states, real time and Wannier or cRPA on a hybrid with `hubbard_u`. Crystal HSE06 energies and gaps are not validated against an all-electron reference; a hybrid snapshot without its `sites` block raises, and a crystal saved when snapshots pinned a dataset by the SHA-256 of its file's bytes is refused with the remedy to save the crystal again: a semilocal one still loads and gives its energy, but its forces and stress raise, and a hybrid one raises at load ([DFT](../guide/dft.md)) |
| Variational quantum methods | UCCSD/HVA VQE, fermionic/singlet-adapted/qubit/QEB/CEO/spin-orbit/generalized spin-orbit ADAPT (the `singlet` pool, closed shell and state vector only), shared subspaces, sequential deflation, VASQA/VALSQA, ranker and graph proposals, Z2 tapering, the point-group pruning of an `adapt-vqe` pool on a molecule whose active space asks for `symmetry` (`QuantumProblem::prune_by_point_group`, recorded and written as the run log's `pool_point_group`) and a search checkpoint that records its pool, the dense or double-factorized two-body representation (`two_body=`, with its truncation in eV, truncating the Cholesky leaves only (a PAW molecule's correction leaves stay whole), and a run log that states the bound; [Scalability](../guide/scalability.md)), analytic variational forces (no `M^4` tensor on the molecular route, a relaxation measured to `M = 176` under 2 GB; for a double-factorized molecule the dense force at truncation 0 and the exact derivative of the truncated operator at its fixed kept set on the state-vector, device and subspace routes, closed shell and unrestricted, plus the dense force of a PAW supercell at truncation 0; at force-grade settings for a `dlpno-mp2` active space; [Forces](#forces-factorized)), SDK execution, and truncated-ansatz energies that are a function of the geometry on molecules with exactly degenerate orbitals (the deterministic frame; transfer between geometries is no longer refused for a rotated cluster), and the spinor model of a spin-orbit molecule, supplied, loaded or Wannier-downfolded spin-mixing Hamiltonian and PAW-LCAO supercell of a spin-orbit dataset (`vqe`, `adapt-vqe`, `vasqa` and `valsqa`, and `subspace-adapt-vqe` on a molecule, with the `spin-orbit-generalized` pool as the default of the growing ADAPT methods and `spin-orbit` as that of the others, the pools that conserve the spin refused by name, the total electron number as the sector, and a Hamiltonian file of schema version 2 that records the model; a frozen core and an active space of Kramers pairs; the double-factorized spinor two-body for the energy; analytic `vqe` and `adapt-vqe` forces that follow the rotation of a Kramers pair, [Forces](#forces-variational-spinor); the analytic force of a spin-orbit supercell, its generalized Hartree-Fock reference's and its quantum state's, through the crystal's spinor force engine at the mesh points with the derivative of the folded spin-orbit term, [the spin-orbit crystal](#bloch-spin-orbit)) | `pool="singlet"` with an open-shell reference, a subspace method, `energy_levels()` or a circuit run (`shots > 0`, a device or `execute_circuits=True`; each raises by name, the circuit run at construction), and the `singlet` pool on a spinor model (refused with the other pools that keep the spin of an excitation); `subspace-vqe`, `subspace-vasqa` and `subspace-valsqa` on a spinor model with their default `spin-orbit` pool (refused by name: the excitations of the first reference miss the excited roots by 2.7e-3 Ha; `pool="spin-orbit-generalized"` is accepted), the force of a truncated double-factorized spinor model (at truncation 0 it is the dense force) and its measurement plan (the dense spinor model has one), and `transfer=True` and the device and subspace forces on a spinor reference (each raises by name); on a double-factorized model MP2 natural orbitals and the factorized measurement raise, and so does the analytic force of a PAW supercell model that drops pairs, of a model over complex Bloch orbitals, of a packed table, a spinor reference and a Z2-tapered register, and of a kept set whose smallest kept/dropped relative gap is under 1e-5 (the gap is verified to the gate down to 1.75e-6; the crossing distance of the leaf of smallest gap is reported, not refused); the PAW supercell's pair engine works in blocks of 8 forms and holds no object indexed by the form count (it was about `68 M^4` bytes), and the Hartree–Fock excited-state gradient holds its density as forms, about `15 M^3` bytes (it was about `18.4 M^4`); the PAW augmentation leaves are stored compactly (a one-center leaf is an atom frame and a core of rank at most 8), which takes the peak of a 24-atom water cluster at `M = 184` from 947 to 699 MB, and the Cholesky factors of a real PAW-LCAO basis grow as `M^3` (rank 11 to 20.6 `M` at the default tolerance), with the tolerance as the user's lever (the force-run memory of the molecular route is 1.23 to 1.26 times the energy's on water, and every excited-state force is 1.05 to 1.20 times on H₄ and LiH, Hartree–Fock and Kohn–Sham: the 1.3 aimed at is met; the supercell's is 1.14 to 1.15 at `M` = 12, 16 and 24, at about 6 % more time; the moving block and the mesh crystal, about 7 and 4 MB at `M = 24`, are still held); a `dlpno-mp2` active space gives a force at force-grade settings only (`pno_cutoff` 0, full domains, `amplitude_tolerance` at most 1e-12, no frozen orbitals) and raises otherwise, and a closed-shell MP2 cut inside a near-degenerate block (occupations 1e-8 to 1e-5 apart) raises; the analytic force of a truncated UHF ansatz whose active space cuts the exact zero-occupation cluster is 20.1 meV/Å of 15.4 eV/Å (0.13 %) off the derivative of its energy on linear H₃ (cause open, not the frame; [Forces](#forces-variational)). A Hamiltonian action on a sparse state (under one row in eight nonzero) is a serial scatter whatever the thread count, so added threads speed up only dense states; a parallel scatter that reproduces its sums bit for bit is not built, and the numbers do not depend on the thread count either way; the double group prunes the pool of a spinor molecule through the labels of an Abelian subgroup (`C2`, `Cs`, `Ci`, `C2h`; `spinor_irreps`, an odd electron count or an unlabeled spinor prunes nothing, and a model with labels refuses its analytic force), and `vqe`, the `subspace-*` methods, `vasqa` and `valsqa` keep the whole pool on a molecule (`pool_point_group` says why; a learned-proposal method's trained model reads the whole pool), and a search checkpoint written before the pool was recorded is refused |
| Molecular PAW | Native quadratures, overlap/compensation augmentation, signed one-center factors, HF/semilocal KS/variational methods and their forces (multi-shell frozen cores included in the force contraction); molecular DFT+U (Dudarev and Liechtenstein, restricted and spin-polarized) with its energy and analytic forces; empty/closed-1s cores, HSE06 screened exchange; diffuse shells with their box diagnostic (`molecular::paw::Setup::diffuse_box`: the norm of every diffuse function on the grid over its radial norm, and each atom's largest accepted `r_cut` against its distance to the cell face), which warns when the cell cuts one, for an energy and for a force alike, the analytic force of a molecule with diffuse shells (mean-field RHF, UHF and Kohn–Sham with PBE, r²SCAN and HSE06, gated against the reconverged energy to 1.0e-7 eV/Å at worst, and variational on an MP2 active space of H₂, to 2.8e-7 eV/Å; [Forces](#forces-diffuse)), and the refusal of an energy-ranked truncation of the virtual orbitals of such a basis (`basis::diffuse::refuse_energy_ranking`); spinor Kohn–Sham with the PAW spin-orbit projector term on a spin-orbit dataset (LDA, PBE, PBE+rVV10, r²SCAN, HSE06) and its analytic forces, a spinor molecule started once from the core guess, semilocal DFT+U on a spinor molecule (energy, forces and, for a smeared or magnetic state, the linear-response `hubbard_response`), and the noncollinear LDA, PBE, PBE+rVV10 and HSE06 of a molecule on one smooth formulation with no global spin axis (a smoothed form of the Scalmani–Frisch variables, exact in the collinear limit, one point function for the grid, the PAW spheres and the response kernel) | Hartree–Fock frozen-core exchange for a partially filled core subshell, spinor DFT+U with a screened hybrid (it raises by name), and the noncollinear meta-GGA (r²SCAN keeps the local spin frame until its own formulation lands) |
| Radial PAW spectrum | Generalized separable eigenpairs, overlap normalization, confined and free channel spectra, and the basis recipe that molecules and crystals share; PAW-LCAO and UPAW-LCAO dataset generation, its ghost search, its diagnosis and the read-back check of a written file, `paw::record::reload_errors` (`lda` and `pbe` reference atoms; nonrelativistic, scalar-relativistic and Dirac recipes); `mandacaru-build` runs the whole of one element natively (search, staged write, read back, level check, diagnosis, rename: `paw::generate::build`) and writes dataset format 3, which carries the reference atom's core states ([Format 3 and core states](#paw-lcao-format-versions)); the installed library is regenerated in format 3, with the core states of every element and, in `lda-fr` and `pbe-fr`, the spin-orbit coupling calibrated against the Dirac splittings during generation (`paw::generate::spin_orbit_scale`); Hartree–Fock reads the core states for the frozen-core exchange | Free smooth waves (`norm_deficit=None`) and a reference atom solved elsewhere raise ([not yet available](../reference/not_yet_available.md)); only format 3 is read: format 2 is retired, and a file of an older format is refused by name, with its version in the message |
| Correlation | Closed-shell MP2/FNO, local pair domains and PNOs, coupled local MP2 amplitudes, symmetry-preserving active spaces, open-shell MP2 ranking on a UHF reference, correlating-pair constraints and the MP2 natural-orbital rotation in the deterministic frame (degenerate natural-occupation clusters and signs fixed) | Open-shell local (`dlpno-mp2`) correlation; correlating pairs together with symmetry-preserving selection; the natural-orbital response of a `dlpno-mp2` selection as such (its force exists only at the force-grade settings, where the natural orbitals are the canonical ones, and raises by name at any other, with partial domains or with frozen orbitals) |
| Molecular result fields | Native natural orbitals, charge/reference/difference densities, orbital sampling and cube/XSF output; PAW augmentation charge accounting; the `Viewer3D` weights, isovalue, point-cloud brightness, surface normals and lighting, bonds, marker sizes, view extent and camera path (Python hands the arrays to Matplotlib) | Periodic field views |
| Molecular excited states | `molecular::excitations`: linear-response TD-DFT for LDA, PBE, r²SCAN and HSE06, with or without DFT+U, closed-shell spin-adapted and open-shell spin-unrestricted (the kernel is the exact second derivative of the implemented energy, with the Poisson Hartree term, the PAW compensation pairs, a generic-jet exchange-correlation kernel in `models/xc_kernel.rs`, for r²SCAN the meta-GGA kernel of the density, gradient and kinetic-density changes (`MetaKernel` in `models/xc_kernel.rs`, `molecular/excitations/meta.rs`), for DFT+U the constant kernel of the shell occupations, quadratic in the Dudarev and Liechtenstein energies (`molecular/excitations/hubbard.rs`; it acts in `A - B` too) and, for HSE06, the short-range exact exchange on the SCF's screened factors and the linearized spin polarization of the spheres' short-range semilocal exchange for triplets), and CIS/TDHF on an RHF or UHF state; the Tamm-Dancoff and Casida forms, singlets and triplets of a closed shell and the spin-conserving excitations of both spins of an open shell (`molecular/excitations/unrestricted.rs`: UKS with the spin-resolved exchange-correlation kernel, the HSE06 short-range exchange of each spin and the sphere polarization's kernel at the polarized reference, and UHF; `spin=None` by default, `<S^2>` of each root and of the reference as a contamination diagnostic), on the matrix-free Davidson solvers of `math/davidson.rs`; a reference that is unstable in its symmetry raises; position integrals with the PAW L = 0 and 1 one-center part (`molecular/multipoles.rs`) and the matching gradient integrals; the electric dipole moment of an RHF, UHF or Kohn-Sham molecule (`multipoles::dipole_moment`, `calc.get_dipole_moment`: the ions' charges less the electrons' position expectation with the PAW one-center dipole, about the coordinate origin; with `excited_state=` the ground-state reference's moment; a crystal raises `NotImplementedError` naming `get_polarization` and a correlated method `ValueError`; [the dipole moment](../guide/charges.md)); length- and velocity-gauge strengths, natural transition orbitals, the transition density matrix, the one-center Hartree diagnostic, for LDA and PBE the one-center exchange-correlation diagnostic beside it (`molecular/excitations/properties.rs`, `XcSpheres::second_change`), the transition density sampled as a volumetric field (`Excitations::transition_field`, `Excitations.transition_density`: the charge transition density or the spatial factor of one spin's change, whose dipole with the PAW one-center part is the transition dipole) and the line broadening; `calc.get_excitations` and the `[EXCITED STATES]` block ([Excited states](../guide/excited_states.md)), whose roots carry the irrep of their excitation in an Abelian subgroup of the point group (`molecular/excitations/blocks.rs`, `Excitations.irreps`; no labels when an orbital has no signature or on a spinor reference); the two-component response of a spinor reference: Kohn-Sham with the noncollinear semilocal kernel of LDA and PBE, HSE06 at a Kramers-unpolarized reference (the short-range exact exchange of the four spin blocks, the spheres' polarization kernel and the semilocal part), and two-component Hartree-Fock (TDHF on GHF, no grid) (`molecular/excitations/spinor.rs`: Tamm-Dancoff and Casida, complex moments and amplitudes, equal roots taken as one group; Casida on a magnetized reference where both spins flip or the magnetization is noncollinear is a dense solve, `dense_casida`, up to 3000 real amplitudes and a subspace solve out of the spin turns above (`subspace_casida`); the spinor transition density matrix, its fields on the grid (one Pauli component, real or imaginary part) and its natural transition orbitals, through the same `Excitations` methods); and the energy and the analytic nuclear gradient of one excited state, `E_0 + omega` (`molecular/excitations/gradient.rs`, `Mandacaru(excited_state=...)`): the relaxed Z-vector Lagrangian of CIS and TDHF and of LDA, PBE, r²SCAN and HSE06, with or without DFT+U (HSE06 with `hubbard_u` raises by name), closed shell and open shell, and of a spinor reference (a Kramers-unpolarized one with LDA or PBE; a magnetized one without spin-orbit coupling with LDA or PBE, PBE short of full polarization; each with or without DFT+U, Dudarev or Liechtenstein, the spinor response directions carrying the imaginary +U term in their spin blocks), the root picked by index or followed by the overlap of its transition density ([One excited state as the calculation](../guide/excited_states.md)) | The rVV10 kernel (the pairings raise), the r²SCAN response near magnetization nodes (not validated), the spinor response of r²SCAN and rVV10 and of a hybrid at a magnetized reference (they raise: the first needs the noncollinear meta-GGA kernel, the second a second variation of the nonlocal kernel, the third the second variation of the spheres' vector polarization), the excited-state forces of a magnetized spinor reference with a spin-orbit dataset or, with PBE, at full polarization (no minority spin), of a spinor HSE06 reference and of two-component Hartree-Fock (they raise) and of a root with a degenerate partner outside the spinor case, fractional occupations, `float32`, crystals beyond the insulating LDA or PBE Bethe-Salpeter equation, closed shell, spin-polarized (the spin-conserving excitons of both channels, coupled by the exchange, with no triplet apart: `spin="triplet"` raises `ValueError`, and `dominant_channels` names the channel of each exciton's largest transition) or spinor, with or without spin-orbit coupling (`periodic::optics::bse`, through `calc.get_excitations`: the Tamm-Dancoff form, and with `approximation="casida"` the coupling form, dense and limited to 1500 transitions, which raises on a reference unstable against the coupling; a band window above the memory budget raises, naming the largest `bands=` that fits; the adiabatic kernel, metals, hybrids, DFT+U and meta-GGAs raise), the natural transition orbitals as volumetric fields, the one-center exchange-correlation part of the diagnostic for r²SCAN and HSE06 (`one_center_xc` is `None` there); an independent check of the velocity gauge's PAW one-center gradient blocks beyond their antisymmetry, and a cache of the screening across requests (each HSE06 request builds it again); each refused request raises by name ([not yet available](../reference/not_yet_available.md)) |
| Molecular real time | `molecular::realtime`, `math::propagator` and `models::time_spectrum`: the occupied orbitals of an LDA, PBE, r²SCAN (the gauge-invariant kinetic density of the complex orbitals, with its current-density Fock term) or HSE06 Kohn-Sham reference (DFT+U on the complex shell occupations, Dudarev and Liechtenstein, with the first three; HSE06 with `hubbard_u` raises by name) or an RHF/UHF reference are propagated in the orthonormal frame under the reference's own Fock builder at the complex density (the Poisson solver, the HSE06 screening and the grid scratch built once; Hartree-Fock as `h + J - K`), closed shell and open shell, after a density, spin or velocity-gauge kick; ETRS is the default propagator (corrector tolerance scaled with the kick strength), AETRS and the exponential midpoint the one-build alternatives, every step an exact exponential, with `dt W` refused above 4 (ETRS) or 1, a norm error above 1e-8, an unconverged corrector and an energy drift above `max_energy_drift` raising; the damped Fourier transform gives `S(omega)` and `alpha(omega)`; `calc.get_real_time`, the `RealTime` view and the `[REAL TIME]` block ([Real-time TD-DFT of molecules](../guide/real_time.md)); the weak-kick limit is checked against the dense Casida response function of `molecular::excitations` for LDA, PBE, Hartree-Fock, the unrestricted references, HSE06 and DFT+U | rVV10 (the pairings raise), fractional occupations, `float32`, pulses and restart files; a spinor Kohn-Sham reference (a spin-orbit dataset) propagates with `lda`, `pbe` or `hse06` and raises with any other functional (HSE06 is held against the restricted twin for a closed shell, against the unrestricted run for a magnetized state and against the spinor linear response; rVV10 has no linear-response oracle, and r²SCAN waits for its noncollinear formulation), and a spin kick raises for it; a crystal is propagated in the velocity gauge with its macroscopic current (`periodic::optics::realtime`, and `calc.get_dielectric_function` in the frequency domain) for insulators with `lda`, `pbe` or `r2scan`, with or without DFT+U, and raises for a spinor meta-GGA crystal (the noncollinear kinetic-density current is not implemented; a spinor crystal with `lda` or `pbe` propagates, with or without spin-orbit coupling (xenon with `kernel="hartree"` is held against the dielectric function without the PAW on-site remainder to within 2.1e-4 at the converged cutoff (gate 1e-3)); `calc.get_dielectric_function` takes a spinor crystal, with or without spin-orbit coupling), hybrids, rVV10, metals and fractional occupations, and for a meta-GGA with `kernel="hartree"` or `formulation="moved"` (DFT+U is not refused with either: a crystal's Hartree run is checked against the linear-response tensor of the pair densities of the self-consistent field, which omits the PAW on-site remainder that the production `calc.get_dielectric_function` adds, and its moved run by the independence of the first moment from the kick strength and of the moved/fixed ratio from U, not only by energy drift); each refused request raises by name ([not yet available](../reference/not_yet_available.md)) |
| Dynamics | Propagation, checkpoint preparation, QPE, the echo correlation loop, the nested OTOC and the spectrum of an echo series, and the values their result views report (the QPE readout, ground-state overlap and collapsed state, the spectrum's magnitudes, bin spacing, Nyquist frequency and peaks, the pulse bound and the Hamiltonian's real terms and norm bound); Python keeps the validation, the circuit builders and the text of the views | Response orchestration |
| Wannier functions and cRPA | `calc.wannier(...).downfold(functions, screening=None/"rpa"/"crpa", coulomb="supercell"/"isolated")`: the bare or statically screened Coulomb integrals of a fragment with the PAW compensation and one-center terms, the long-wavelength head, the double counting, and a natural-orbital hand-off to `adapt-vqe` ([Wannier downfolding](../guide/wannier_downfolding.md)) | The transition loop of the screening is not threaded; a spinor crystal raises. The maximally localized functions, the disentanglement, H(R) and the band interpolation are Rust, and so is the mesh setup: the overlaps use the exact one-center plane wave and neighbor-shell weights that satisfy the completeness relation on any mesh, and the minimizer is a conjugate gradient. A windowless band group that is not isolated, a magnetic spinor subspace with a nonzero Chern number and an unconverged SCF raise `ValueError`; a crystal loaded from a snapshot raises `NotImplementedError`. The spread is the only localization objective. The numbers the Wannier and Berry records held before the exact one-center term and the new shells are owed a physics review and are not restated here ([the Wannier guide](../guide/wannier_downfolding.md)) |
| Parallel layout | `Context` carries `kpts x bands x threads` (`Mandacaru(parallelization=...)`, `--parallelization`); a crystal SCF runs its spin channels and k-points as parallel tasks with fixed-order reductions, the exact exchange of a hybrid (`xc="hse06"`) spreads its targets over the `kpts` groups and each target's occupied states over the `bands` groups, and every periodic sum is independent of the processor count, so results are bitwise identical on every layout (the "Parallel layout" section of the [DFT guide](../guide/dft.md)) | Bitwise parity across layouts and processor counts tested (unpolarized, spin-polarized, spinor, r2SCAN, DFT+U, disk-offloaded, and the hybrid exchange on k-point and band layouts, spin-polarized and spinor included). `bands` > 1 needs `xc="hse06"` (`ValueError` otherwise, and on a structure with no periodic axis); band groups that do not fit in the memory limit raise `MemoryError` naming the largest `bands` that fits. A spin-polarized crystal uses at most `nk` k-point groups in the exchange. The forces and stress, the setup's per-k loop and post-processing still run on all processors as one task, and an automatic crystal layout is not built |
| Berry phase, curvature and polarization | `periodic::berry` on the PAW overlaps of neighboring k-points: `calc.get_berry_phase` (Berry phases, Wilson-loop Wannier charge centers, parallel-transport Berry connection), `get_berry_curvature` and `get_chern_number` (plaquette curvature, band groups), `get_polarization` (King-Smith–Vanderbilt, with its quantum and branch), `get_wannier_charge_center_flow` and `get_z2_invariant` (the Z2 indices of a time-reversal-invariant insulator, from the Wannier-center flow of its planes or, with an inversion center, the Fu–Kane parity product), and `get_anomalous_hall_conductivity` and `get_anomalous_hall` (an insulator's `C e²/h`, and a metal's intrinsic Fermi-sea term from the occupation-weighted curvature), for a `dft` crystal unpolarized, spin-polarized or spinor (the phase, curvature and polarization need an insulator), with every crystal functional, `vdw="ts"` and `hubbard_u`; `get_born_effective_charges` and `get_piezoelectric_tensor` (an insulating crystal, by finite differences over perturbed self-consistent crystals); the Python is argument validation and unit conversion ([Berry guide](../guide/berry.md)) | Tested on lattice models, gauge and rigid-translation invariance, time reversal and each functional; the physics review of the insulator quantities is done (2026-11-11: one defect, the Hall sign of a left-handed cell, fixed), a comparison with a published polarization or Hall conductivity is open. A metal's Hall conductivity (reviewed 2026-11-11; the Fermi level is re-solved on the Berry mesh, a convergence estimate needs even meshes of at least 8 points, and a warning fires above 25 % merged plaquettes) is validated on lattice models, the insulator limit and symmetry relations only (odd in the magnetization, handedness invariance, nontrivial cancellations in BeLi and a displaced BeB); it is not quantitative on affordable meshes (fcc Ni 4³: 180 of 192 plaquettes merged; bcc Fe 5³: σ_yz/σ_xy = 0.38), and a quantitative value waits on denser meshes or a Wannier-interpolation route. The orbital magnetization and the Fermi-surface Hall form are not implemented; a collinear spin-polarized crystal and a magnetic spinor one raise `NotImplementedError` for the Z2 invariant (no time reversal); a quantum method on a crystal and a crystal loaded from a snapshot raise `NotImplementedError` |
| Periodic quantum methods | `vqe`, `adapt-vqe`, `vasqa` and `valsqa` solve a crystal's Born–von Karman supercell, with the Lehmann spectral function at the mesh points and along a band path, the unfolded mean-field bands, the tetrahedron density of states, the symmetry and irreducible zone of the mesh and band paths in the conventions of the guide, the per-k register (`crystal_orbitals="k-space"`, the default: complex Bloch orbitals on the supercell register with momentum-conserving pools), the PAW-LCAO supercell and its analytic force, a spin-orbit dataset's included (its generalized Hartree-Fock bands unfolded in one channel of spinor bands, the spectral function of its spinor state at the mesh points and its Bloch spinors under `crystal_orbitals="k-space"`; [crystals with the quantum methods](../guide/bloch.md)) | The stress of a quantum method on a crystal (it raises for every basis). A UPAW-LCAO supercell, and a PAW-LCAO supercell with DFT+U or `float32`, raise by name. A PAW-LCAO supercell of a spin-orbit dataset runs (a spinor model on a generalized Hartree-Fock reference) and has its analytic force, its unfolded bands and DOS, its spectral function at the mesh points and its k-space orbitals (the full space with a dense two-body); its finite-size corrections and its k-space orbitals with an active space or a factorized two-body raise by name, and the crystal point symmetry is not attached to its spinor model, except the double-group labels of the active space at one k-point (mesh 1 x 1 x 1, dense two-body tensor), which prune the `adapt-vqe` pool. The HAO and Gaussian forces stay central finite differences: the engine reruns the full calculation at every displaced geometry from one request (`engine::session::periodic_quantum`; the scheme is recorded in `force_details`), and refuses `vasqa`, `valsqa` and their subspace forms by name, since their displaced runs would be separate searches; `transfer=True` is verified on molecules only and is declined on a crystal where the matched orbital phases are complex (the k-space Bloch orbitals); see the remaining work below |
| Persistence and providers | JSON and Parquet snapshots (Parquet container, v1 and v2 data pages, dictionary pages, UNCOMPRESSED, Snappy and ZSTD decoding, ZSTD encoding in `mandacaru-core`; no Python Parquet package), pseudopotential Parquet datasets, circuit streams, grouping and field writers | Dataset codecs other than Parquet and job lifecycle integration; the installed pseudopotential library is format 3, written by the native generator ([Parquet in Rust](#cutover-parquet)) |

## Functional implementation contract

The currently exposed XC choices are `lda`, `pbe`, `r2scan`, `hse06`,
`pbe+rvv10`, and `r2scan+rvv10`. Point evaluations must return the energy density
and derivatives with respect to spin densities, three gradient contractions
and two kinetic-energy densities. A meta-GGA cannot be enabled in an SCF by
substituting a fixed kinetic-energy density. A molecular meta-GGA also takes
its density gradient from the orbitals (`2 sum D phi grad phi`, the partial
core by the grid), the same gradients that build tau, so that a one-orbital
density is exactly iso-orbital; its Fock matrix and analytic force carry the
matching flux term and the divergence of the flux is not subtracted from the
potential. A screened hybrid also needs its
short-range exact-exchange operator.

Nonlocal correlation must use the same discrete kernel in its energy and
potential. Approximate replacements must not be labeled as the requested
functional.

Numerical implementations are written independently from scientific equations.
Scientific references and any notices required for reused material remain
part of the provenance. Existing implementations are removed after their native
replacements pass the relevant scientific and integration checks.

## Completed native XC work

The native spin point API covers LDA, PBE, r²SCAN and the HSE06 semilocal
contribution. Rust computes forward analytic partials of its own expressions.
HSE06 screening uses exact erfc quadrature. Molecular SCF includes the
short-range exact-exchange matrix and matching gradient action. r²SCAN SCF
includes kinetic densities, their matrix terms and their gradient action.

The rVV10 implementation owns its cardinal interpolation, analytic reciprocal
kernel, symmetry-averaged aliases, convolution energy and variational partials.
Both molecular pairings are integrated in SCF and stationary gradients.

The Python r²SCAN formula module has been deleted. Spin-XC, exchange-hole and
nonlocal-correlation modules are array/result adapters to Rust; their former
JAX, NumPy and SciPy numerical implementations have been removed. Canonical
XC names are required in both native and Python dispatch.

Validation includes frozen spin-point references, independent exact quadrature,
finite differences of seven partials, spin interchange, periodic/isolated
nonlocal field response, memory-budget failures and stationary molecular
forces against total-energy displacements. The original migration references
remain unchanged.

Product-ansatz energy gradients use a native adjoint sweep through the unitary
operators. Tests compare these gradients with forward derivatives and finite
differences for noncommuting generators. ADAPT retains the best parameters when
an inner optimizer fails and continues growth within the requested budget;
only its outer convergence criteria determine success. Inner failures remain
available through `result.optimizer_failures`. Checkpoint serialization
preserves small Pauli coefficients instead of applying a simplification cutoff.

Closed-shell MP2 active-space ranking now executes in Rust using rectangular
Coulomb-factor contractions. Energy selection, occupation thresholds and
explicit frozen cores construct the reduced model without a full source-MO
tensor. Rotations remain native-owned and are applied to density fields for
single-state and shared-subspace results. Local MP2 owns Boys localization,
PAO domains, PNO truncation and coupled amplitude equations. Its full-domain,
zero-cutoff limit reproduces canonical MP2 energies and densities. Molecular
symmetry selection retains whole orbital multiplets. Open-shell MP2 ranking
on a UHF reference and correlating-pair constraints are native too; the coverage
table lists what stays refused.

## Molecular geometry response

Molecular variational forces execute in Rust and are analytic (PAW-LCAO only):
the state's spin-summed reduced density matrices, relaxed for the response of the
canonical Hartree-Fock orbitals (CPHF), the MP2 natural orbitals and the MP2
amplitudes, are contracted once with the derivative integrals. The
finite-difference route they replaced (displaced SCF, selection and fixed-pivot
Hamiltonian) survives only as a test oracle, which the analytic force matches on
every component, with one open exception: a truncated unrestricted ansatz whose
active space cuts the exact zero-occupation cluster of natural orbitals (linear
H₃: 20.1 meV/Å of 15.4 eV/Å, 0.13 %; a symmetry-protected pair is exact; the
cause is open and it is not the deterministic orbital frame). The references covered are closed-shell and unrestricted
Hartree–Fock, the latter with its open-shell MP2 natural orbitals, and the spinor
Hartree–Fock reference of a spin-orbit molecule ([the spinor force](#forces-variational-spinor));
a Kohn–Sham or fractional-occupation reference and a tapered register raise, and so
does a `dlpno-mp2` active space unless its settings are force grade (`pno_cutoff`
0, full domains, `amplitude_tolerance` at most 1e-12, no frozen orbitals) and a
closed-shell MP2 active space whose cut falls inside a nearly degenerate block
of natural orbitals. A double-factorized two-body model has the derivative of
its truncated operator on the state-vector, device and subspace routes, closed
shell and unrestricted, and the force no longer builds the four-index tensor on the molecular route
([the forces guide](#forces-factorized), [Scalability](#scalability-force-memory)).
On a circuit device the force contracts the density matrices measured
on the device, measures the parameter Hessian for the residual-gradient (Z-vector)
correction, and reports a first-order statistical error that includes the noise of
the Hessian's energies; a curvature within five of its standard errors of zero raises
by name, and the measurement budget refuses the extra circuits before any job
([the forces guide](../guide/forces_relaxation.md)). A retained PAW setup rebuilds its
geometry without reloading datasets.

Stationary PAW-LCAO forces (RHF, UHF and Kohn–Sham: LDA, PBE, r²SCAN, HSE06
and the rVV10 pairings, Fermi-Dirac occupations included) are analytic in Rust,
with no displaced SCF; the terms, the stationarity check and the refusals are in
[the forces guide](../guide/forces_relaxation.md).

The force of a molecule with `hubbard_u` carries the DFT+U term, the derivative of the
+U energy through the shell projections of the moving atom (`hubbard/projection`), and
matches a central difference of the +U energy for the Dudarev and Liechtenstein forms,
restricted and spin-polarized; a Hartree-Fock gradient of such a molecule raises.

The ASE adapter supports free-molecule internal-direction projection and
records its force convention in the text output. Unprojected Cartesian
response remains available from the result. Geometry transfer matches occupied
and virtual orbital domains, carries generator signs and parameters, and
reoptimizes the seed against the new Hamiltonian before deciding whether to
retain it. Seed relaxation is reported separately from ansatz growth. A small
immutable handover owns only the source basis, active orbital
coefficients, operator labels and parameters. The previous integral cache and
quantum workspace are released before constructing the next calculation unless
the caller retains its previous result. A budget regression distinguishes these
lifetimes explicitly.

The public optimizer default is SLSQP with 2000 iterations and tolerance
`1e-12`, restoring the original calculator preset. With `shots > 0` the default is
instead the strict two-evaluation form of SPSA (`track_best=False`, maxiter 100, so
`2 * maxiter + 1` energy evaluations, each one job on a processor), and SLSQP, BFGS,
L-BFGS and CG are refused there because they difference a sampled energy at tiny
steps. Default ADAPT stopping
criteria are a maximum gradient of `1e-3` Ha and an energy change of `1e-3` eV;
an explicitly supplied criterion dictionary enables only its specified keys.
User-supplied budgets and tolerances are preserved.

The two-electron tensor of a molecular model is one native type, `TwoBody`
(`mandacaru-molecular/src/two_body.rs`), read through one accessor: real orbitals store it
packed in eight-fold form (about `n^4 / 8` real numbers), complex Bloch orbitals, spinor
models and any supplied tensor stay dense, and a reader that needs a dense slice (the Python
`two_body` and `eri_mo` arrays, MP2 natural orbitals, the factorized measurement) expands it
under the memory budget. The packed values are the transform's own, so a model changes only
at round-off (1e-17 Ha in the Pauli coefficients); the stored tensor is smaller, and no lower
peak memory of a run is claimed. Irrep blocks of the tensor are not implemented.

Molecular `precision="float32"` retains sampled orbitals in native `float32`
buffers. One-body matrices, integral accumulation and FFT workspaces remain in
`float64`. Temporary accumulation views share the calculation budget and
release their reservations on exit; displaced molecular setups retain the
selected storage precision. The PBE/DZP water comparison differs by less than
one micro-eV between the two storage choices. Periodic complex orbital samples
also support compact `complex64` storage;
Bloch matrices and SCF accumulation stay in `float64`. Input snapshots
retain the selected storage precision.

The periodic r²SCAN code takes its density gradient as the spectral derivative of
the sampled density, while the molecular code builds it from the orbitals by the
product rule (the 2026-10 repair). It was checked on 2026-11-10. The spectral
gradient keeps a one-orbital density iso-orbital to 1e-5 of τ (H₂ in a box, 8e-6
Ha of r²SCAN energy at a 0.4 Bohr grid), so the molecular defect is absent. On
water the two gradients differ by 3e-4 Ha at the default grid, a discretization
difference that neither side wins against a finer grid
([the DFT guide](../guide/dft.md)).

Periodic meta-GGA SCF computes kinetic densities from the occupied complex
Bloch orbitals and includes the matching kinetic-potential matrix. Both density
and kinetic density participate in mixing and convergence. Reciprocal symbols
average lattice-equivalent aliases, preserving the distinction between the
mean vector and mean squared wave number at grid faces. Native complex
projections preserve imaginary coherence and use bounded real matrix products.
The rVV10 energy and potential use one discrete periodic kernel. Derivative,
operator-contraction, converged r²SCAN and input-roundtrip tests cover these
paths; the original MoS₂ r²SCAN+rVV10 example completes through its band path and DOS.

Periodic LDA/PBE spinors retain charge and three magnetization components.
Rust diagonalizes the two-component generalized Bloch Hamiltonian with the
separable spin-orbit operator and uses unit band degeneracy. Exchange and
correlation take the smooth noncollinear formulation of the molecule on the four Pauli
channels, with the crystal's spectral gradients (no spin frame or axis), r2SCAN through its
extension to the kinetic densities. A crystal takes one initial moment vector
per atom: the magnetic group keeps the operations that map the moment vectors onto themselves
(an operation times time reversal reverses them), and a start with all three components nonzero
needs `symmetry=False`. A nonmagnetic spinor crystal keeps its space group and time reversal,
and its charge and scalar PAW moments use the reduced mesh while magnetization remains zero.
Silicon on a 2×2×2 Γ-centered mesh has three irreducible points (energy 3e-14 Ha from the whole mesh). Spinor bands still
have unit degeneracy and retain the complete SOC matrix. Off-mesh bands, DOS and projection weights retain both spinor blocks.
The L.S angular matrices and radial-projector contractions also execute in Rust.
Tests check exact angular spectra, all four XC derivatives, the density/operator
contraction, the scalar zero-SOC limit, and the free-energy derivative with
respect to SOC strength. The original Bi₂Te₃ example completes both its
scalar-relativistic and spinor band paths and saves their comparison plot.

Large periodic sample caches, coefficient matrices, density matrices and mixing
histories can use owned Rust scratch arrays. A read charges its accumulation
buffer to the same calculation budget and releases it after use. Scratch files
use exclusive creation, private permissions and owner-based cleanup; damaged
records surface an error. Small arrays remain resident. Tests compare streamed
and resident SCF energies and densities, verify projected-DOS state counts,
and check allocation failures and file cleanup. Ordinary ASE energy requests
transfer scalar results, spectra and fields; dense coefficient and density
matrices are copied only when explicitly requested from the native snapshot.
The crystal is built entirely by the Rust setup: Python sends one request (the
lattice, the species and the options), and the setup reduces the k mesh by the space
group, builds the basis and the PAW spheres, and writes the `setup` block that a
saved crystal carries. An option it cannot build raises by name; no other route
builds the crystal. Compensation form factors use the scratch storage and are read by
channel, keeping their cache out of the Bloch projection workspace. The dense
compensation and ion coupling sum runs over bounded reciprocal-vector blocks and
never materializes the full reciprocal lattice or channel-by-vector intermediates.
The request once sent ASE's cell rows where Rust reads columns, so the lattice
arrived transposed and every non-symmetric cell was wrong (LiH by
10.8 meV, with forces off their own energy derivative); it now sends the
transpose.

Molecular PAW spherical contractions use bounded matrix batches with the same
quadrature nodes and weights. Shared angular mathematics evaluates Cartesian
harmonics without recovering polar angles. Tests compare the Cartesian and
polar forms, exact shell normalization, direct signed quadratures and force
responses. Large real-grid projections partition their tiles among the owning
context's workers. Workspace size also limits that partition; each worker's
BLAS call remains single-threaded and partial matrices are reduced in a fixed
order. Thread, memory and independent direct-contraction checks cover this path.

(cutover-parquet)=
## Parquet in Rust

`fastparquet`, `pandas` and `pyarrow` are no longer declared or imported. The
container, the Thrift footer, PLAIN and dictionary decoding, Snappy, the CRC32
and the writer are hand-written in `mandacaru-core::parquet`; the one third-party
crate, `ruzstd` (pinned, declared once in the workspace `Cargo.toml`), is used only
in `parquet/codec/zstd.rs`. Python makes one native call per file. User-visible
behavior changes of the cutover:

- `engine=` and `codec=` are removed with no alias (`TypeError`); `compression=`
  accepts `zstd`, `uncompressed` and `none`.
- A null in a Parquet file raises `ValueError` (the old reader returned NaN). A
  NaN in a PAW table is written as a real NaN, not as a null.
- Format version 0 and a missing format, version or qubit count raise; a missing
  mapping defaults to `jordan_wigner`. The key/value JSON text is compact.
- Parquet pseudopotential saves are atomic. GZIP, Brotli and LZ4 files raise with
  a hint to re-save with zstd.
- The reader takes v1 and v2 data pages, dictionary pages and UNCOMPRESSED,
  Snappy and ZSTD. New files use REQUIRED columns, PLAIN encoding and zstd at its
  fastest level (the only one ruzstd 0.8.1 implements), so they can be larger
  than files written with libzstd at level 3.
- The installed pseudopotential library is dataset format 3, the only format the
  reader takes; a file of an older format is refused by name.

The user-facing description is in [Hamiltonian caching](../guide/hamiltonian_cache.md)
and [Parquet files](#native-parquet).

## Numerical safeguards and run control

**Eigensolvers.** The tridiagonal QR iteration in `math/linalg.rs` can return an
orthonormal but inaccurate decomposition of a degenerate or clustered spectrum; one
such result had made a PAW energy wrong by 2.2 Ha for H₂ displaced by 1e-3 Bohr. Both
the real symmetric `real_eigen` and the complex Hermitian `eigen` (every SCF Fock
matrix, periodic and spinor Hamiltonians) now check the result and fall back to cyclic
Jacobi rotations. Acceptance is relative: the residual divided by the matrix norm, and
the departure from orthogonality, must both lie below `1e-13 max(n, 10)`. The
regression is `crates/mandacaru-core/tests/linalg.rs`.

**Kohn–Sham level shift, as a retry only.** A molecular Kohn–Sham start that does
not converge with plain DIIS is rerun with a 0.5 Ha level shift, engaged at the first
rise in energy. This damps the flip of a degenerate open-shell electron (a diatomic
radical's π electron). The shift is not applied to a start that converges without
it, because an always-on shift can settle into a different stationary point than the
plain iteration.

**Run budget and shot-based runs.** SPSA has a strict form and is the default under
`shots > 0` (see the optimizer paragraph above). A pre-flight refuses an optimization
whose evaluation bound cannot fit the run budget (Nelder–Mead is left to the ledger;
COBYLA is bounded by `maxiter` unless `maxfev` is given). When the budget ends a
solve, the executor's stop message ends it at the best point reached: the result
carries `budget_stopped`, the calculator sets `run_budget_exhausted` and issues a
`RuntimeWarning`. A stop before any energy has been measured raises
`RunBudgetExceeded`. `execute_circuits` defaults to true when a non-Qiskit provider
is named.

**Validation of options.** The classical methods (`rhf`, `uhf`, `ghf`, `dft`) refuse
`shots`, `execute_circuits`, `backend_provider`, `device`, `backend_options` and
`measurement_budget`, since there is no quantum state to measure. The molecular PAW
path warns when the dataset was generated for a different functional. After
`results` is cleared, `get_forces()` reruns the calculation instead of serving a
cached result.

(cutover-open-findings)=
## Open findings

Recorded in the maintainers' session logs.

- **Mean-field energy kink at one hydrogen position (open).** On linear HCN
  (PAW-LCAO DZP, `grid_spacing` 0.25), moving the hydrogen alone along the axis, the
  mean-field energy has a derivative discontinuity between offsets of +4.0 and
  +4.2 mÅ (hydrogen at z = 2.9978 Å): the hydrogen force jumps by 73 meV/Å. The
  analytic force is the derivative on each side to 0.1 µeV. The kink is tied to the
  absolute hydrogen position, not to a bond length, and the orbital frame does not
  change it; the cause is not found. Finite differences on hydrogen should use a
  step of 0.0025 Å or less.

- **Degenerate frontier shells: fixed on 2026-11-10.** Restricted closed-shell O₂
  on its exact axis used to converge to an integer state far above the triplet. A
  molecular Kohn–Sham run now fills each spin channel with Fermi–Dirac occupations,
  one Fermi level per spin, at 1e-4 Ha (`smearing=` sets the width; Fermi–Dirac
  only), annealed from 3e-3 Ha when the direct solve stalls, and levels within 1e-6
  Ha share one occupation. Restricted O₂ is 0.778 eV above the triplet, the number
  the crystal path gives. `energy` is the energy, `free_energy` the Mermin free
  energy, and the PAW forces are the derivative of the latter. Hartree–Fock keeps
  its integer occupations. The all-electron analytic force and an active space raise
  on a fractional state, so the quantum handover never receives one.
- **`frozen=[...]` that splits a degenerate block: fixed on 2026-11-11 for
  molecular RHF and UHF references.** Which of the equal-occupation orbitals are
  frozen used to be decided by round-off, so the active-space Hamiltonian was not
  reproducible. The orbitals of every exactly degenerate cluster now sit in a
  fixed lab-frame orientation and are ordered by it, so a list that splits a
  cluster freezes the same member every time ([Degenerate
  orbitals](#degenerate-orbitals)). A reference the frame
  does not cover (a cluster of more than two degenerate spinors of a GHF
  state, spinor Kohn–Sham, a periodic grid or supercell, fractional
  occupations) keeps the old behavior, with one guard: where the frame does not
  cover a restricted or unrestricted reference, an active space that splits an
  exactly degenerate orbital group is refused for an analytic variational force
  and for the finite-difference force of a crystal quantum method
  (`NotImplementedError` naming the group), and an energy run writes a `warning` in
  its `[ACTIVE SPACE]` block (`MeanField::split_groups`). It is structural: it checks
  the partition against the degenerate groups, not the numerical invariance of the
  state, so an ansatz that breaks a group's symmetry while the active space keeps the
  group whole is not caught. (Read from the code, not rerun for this page.)
- **Run log.** The calculator writes `[PERFORMANCE]`, the thirteen-field
  `[ELECTRONS]` block, `[SCF SETUP]` and `[SCF ITERATIONS]`, the termination reason,
  the lineage of a resumed run, the resolved `[BASIS]` and the initial magnetic
  moments again, each value read from a native result and formatted in Python. What
  the code still does not write is listed in
  [the run log reference](../reference/run_log.md): the `[MEASUREMENT]` and echo
  helper blocks, the screening lines, a `time` column for the SCF
  iterations and per-stage native clocks (the native solve is one lumped stage,
  `parameter optimization`), and a crystal's `[BASIS]`, which states only the
  precision (a crystal does write `[ELECTRONS]`, `[SCF SETUP]` and `[SCF ITERATIONS]`).
  The log is written when the run ends, not while it runs.
  `ansatz="hva"` on a cached Hamiltonian is rejected only at `.run()`. (The last item
  was not rerun for this page.)
- **Tests.** One acceptance run of the whole suite with its slow tier
  (`python -m pytest -m ""` and `cargo test --profile release-test --
  --include-ignored`) is owed: each package of the migration was closed with its
  targeted tiers, and the full run was not repeated for this page. One test was known
  red: `periodic_gradient_spinor_controls::without_the_coupling_there_is_no_spin_orbit_force`
  failed its dataset check, because the library's `lda-fr/Au.parquet` was not the file
  its snapshot was built from. That test reads `periodic_gradients/auh_ldafr`, which is
  now frozen again on the installed library. So are the two snapshots that had still
  been pinned to the old Au file, `periodic_strain/au_fcc` and `periodic_strain/auh_fr`
  (their manifests are stamped 2026-11-16): each pins its datasets by content digest
  (`content_sha256`, in the `sites` block), and the Au digest of the three is the same.
  The `library` block of a frozen snapshot still lists the file's `sha256` and size
  next to it; the check reads the content digest first, so no snapshot is refused for
  the old pin. None of the three was rerun for this page, so the test that was red is
  not recorded here as green; the two strain cases are read by slow `#[ignore]`d tests
  of `periodic_stress_spinor_crystals` (the gold hydride and the gold metal).

## Remaining cutover work

The following public paths from the Python implementation are still unavailable
or disconnected from their native replacements:

| Public functionality | Remaining gap |
| --- | --- |
| Molecular PAW | Nonlinear one-center XC, Hartree–Fock frozen-core exchange for a partially filled core subshell; the spin-orbit force gates on the Au-Be dimer for PBE, rVV10 and HSE06 are at 2e-5 eV/Å, looser than the 5e-7 eV/Å of LDA and r²SCAN |
| Variational quantum forces | The analytic force of a truncated UHF ansatz whose active space cuts the exact zero-occupation cluster of natural orbitals differs from the derivative of its energy (linear H₃: 20.1 meV/Å of 15.4 eV/Å, 0.13 %); the cause is open and is not the deterministic orbital frame. A symmetry-protected pair is exact. The force of a double-factorized model on a PAW supercell that drops pairs and over complex Bloch orbitals (refused by name), the cost of a truncated device force (the crossing report and the density-independent terms of the fixed-density gradient are prepared once per model and geometry, so a single truncated force on bent H₄ takes about 2.5 s against 3.2 s, and a later call's stage 0.5 s against 1.6 s; the floor is the Poisson solves of the forms and of the pivots), and the orbital response in the reported crossing rate (the rate is the explicit derivative at fixed orbital coefficients); the streaming of the setup's compensation matrices (about 135 MB at `M = 184`, below the peak) and the Cholesky stage, which now sets the peak of a PAW molecule's run; the natural-orbital response of a `dlpno-mp2` selection (only force-grade settings have a force) |
| Advanced periodic DFT | DFT+U with a spinor hybrid crystal (the force of antiferromagnetic-II NiO on the hybrid is not differenced either: its displaced states do not converge) |
| Noncollinear exchange-correlation | The smooth formulation (no global spin axis) is in the LDA, PBE, PBE+rVV10, HSE06 and r²SCAN of molecules and crystals (the r²SCAN spinor response kernel is missing), and a crystal start with all three moment components nonzero converges 1.7e-6 eV off the unsymmetrized state under the magnetic group, so it raises unless `symmetry=False` |
| Spinor quantum models | `subspace-vqe`, `subspace-vasqa` and `subspace-valsqa` with their default `spin-orbit` pool (from the excitations of the first reference their shared ansatz stops 2.7e-3 Ha above the exact excited levels of HBr; `subspace-adapt-vqe` on the `spin-orbit-generalized` pool reaches them to 2.5e-11 Ha), the force of a truncated double-factorized spinor model (at truncation 0 it is the dense force) and its measurement plan (the dense spinor model has one), `transfer=True` and the device and subspace forces of a spinor reference; on a spin-orbit supercell the k-space orbitals with an active space or a factorized two-body, the finite-size corrections and the crystal point symmetry of the spinor model beyond the double-group labels of the active space at one k-point (mesh 1 x 1 x 1, dense two-body tensor), which prune the `adapt-vqe` pool and refuse the analytic force |
| Periodic quantum calculations | The supercell Hamiltonian, the Lehmann spectral function at the mesh points and along a band path, the crystal symmetry and irreducible zone of the mesh, the unfolded mean-field bands and the tetrahedron DOS are native, and so are the per-k register (`crystal_orbitals="k-space"`, the default), the PAW-LCAO supercell and its analytic force ([the crystal guide](../guide/bloch.md)); missing are the stress of a quantum method on a crystal (refused for every basis), a UPAW-LCAO supercell and a PAW-LCAO supercell with DFT+U or `float32` (each raises by name), the finite-size corrections of a spin-orbit supercell and its k-space orbitals with an active space or a factorized two-body (raise by name; its unfolded bands, spectral function at the mesh points and full-space k-space orbitals run), and an analytic force on the HAO and Gaussian bases (their forces are central differences that the engine runs over displaced full calculations from one request; a central-difference force is refused when the active space splits an exactly degenerate orbital group), hence quantum unit-cell relaxation |
| Wannier functions | The Wannier setup's geometry hand-off is done. Open: the physics review of the recorded Wannier and Berry numbers that moved with the exact one-center term, the localization objective other than the spread, and the Wannier-interpolation route to a quantitative metal Hall conductivity |
| Parallel layout | Forces and stress per k-point, the setup's per-k loop, post-processing and an automatic crystal layout; a parallel scatter for sparse states in the variational kernels |
| Circuit execution | Multi-reference SDK execution and continuation of device runs |
| Geometry workflows | Remaining ethanol relaxation verification |
| Monitoring and analysis | Live SCF logging while the run proceeds (the iteration history is logged when the run ends, without a clock) and migration of older standalone analysis interfaces |

Some helper modules and native primitives for these features remain in the
tree. Their presence does not make the ASE calculation path operational.
The example runner reports script completion; solver convergence must also be
checked through the result and its warnings. This inventory does not describe
the already restored paths as missing: all-electron HF/DFT, molecular PAW HF
within its supported core partitions, closed-shell MP2/FNO selection, standard
VQE/ADAPT and subspace searches, basic periodic LDA/PBE, molecular fields,
Hamiltonian/checkpoint persistence, QPE and quantum echoes have recovery checks.

The spin-orbit ADAPT pool now includes both `T - T†` and `i(T + T†)` for
spin-changing singles and doubles. It conserves total particle number and
uses an untapered register. Tests cover complex spin mixing, three fermion
encodings and checkpoint continuation. The GHF model-to-quantum handoff is
done: a spin-orbit molecule's `vqe`, `adapt-vqe`, `vasqa` and `valsqa` run on
the spinor model (default pool `spin-orbit-generalized` for `adapt-vqe`, `spin-orbit`
for the others), and `fermionic`, `singlet`, `qeb`, `ceo` and
`ceo-ovp` are refused there by name (on HBr the CEO pool stops 5.0e-4 Ha above
the exact ground state). The generalized spin-orbit pool holds the same generators
over every spinor pair and quadruple, whatever the reference fills.
`subspace-adapt-vqe` runs on a spinor model with it (its default there) and reaches
the exact ground level and excited Kramers pair of HBr to 2.5e-11 Ha; `subspace-vqe`,
`subspace-vasqa` and `subspace-valsqa` are refused with their default `spin-orbit` pool.

Molecular PAW HF and variational paths cover empty cores and single closed
1s cores. Molecular semilocal PAW Kohn–Sham uses the frozen atomic one-center
model, compensation Hartree terms, smooth-core XC and the atomic energy offset.
Its signed compensation Fock contribution and LDA/PBE/r²SCAN potentials pass
energy-derivative checks. Multi-shell core exchange for Hartree–Fock remains
incomplete. All
examples are retained; `scripts/check_examples.py` reports failures instead of
filtering them out. The full scientific test suite does not yet pass in full (see
the open findings above). Passing focused recovery tests does not establish
repository-wide parity.

Fixed VQE supports Hamiltonian-group evolution and shared-angle first/second
order product formulas. Sequential deflation includes overlap penalties and
reports bare physical energies. SLSQP (unconstrained), BFGS, L-BFGS, CG, COBYLA
(unconstrained), Nelder–Mead and seeded SPSA execute in Rust. The classical
optimizer comparison, HVA and deflation examples exercise these paths.

VASQA performs bounded insertion, deletion and replacement edits in
Rust. Proposal masses include every edit leading to the same architecture.
Native parameter relaxation, gradient softmax, geometric and logarithmic temperature schedules,
length penalties, reproducible streams and recorded insertion screens are
integrated. Tests check detailed balance, the independent ground-state limit,
the separation of best cost from best energy, and checkpoint/state consistency.
A completed chain does not certify eigenstate convergence: `result.completed`
and `result.converged` report those distinct facts.

VALSQA graph proposals train and score in Rust. The term/qubit factor graph has
two message-passing layers, a state-conditioned scoring head and a within-state
first-choice loss. A shared reverse-derivative tape reuses graph embeddings
within each minibatch; Adam and normalization statistics also run natively.
`mandacaru.analysis.proposals.fit` reads the recorded observations and writes
the native model archive and held-out assessment. No Python numerical trainer
or scorer is used. Readiness requires at least three informative held-out
groups, a mean within-state Spearman improvement of 0.05 over the gradient
baseline, and wins in a strict majority of those groups. Insufficient or
uncompetitive observations produce an explicitly unready saved model. The
search uses learned scores only when ready, mixed with a positive gradient
share to preserve reverse support. A model stays fixed throughout a chain.
`result.proposal_ready` and `result.proposal_reason` expose that decision.

Variational energy derivatives use the normalized Rayleigh residual with the
identity contribution separated before Hamiltonian action. This avoids losing
gradient accuracy when the total energy has a large constant offset. Near
stationarity, BFGS and L-BFGS use the approximate-Wolfe step test described by
[Hager and Zhang](https://www.math.lsu.edu/~hozhang/papers/cg_compare.pdf).
Step acceptance remains distinct from successful termination, which still
requires the requested maximum-gradient tolerance. Identity-shift tests cover
matrix-free, dense and sparse storage. The original ethanol TZP example now
finishes with all inner optimizations successful and outer ADAPT convergence.

Growth observers, expressibility sampling and structured iteration logs are
connected to the native solver. Circuit execution sends the native Pauli
rotation schedule to Qiskit, Braket or Cirq. Raw states or Pauli measurements
return to Rust for energy contraction, parameter-shift derivatives, ADAPT pool
screening and optimization. Shot ADAPT measures merged commutator observables;
its reference-determinant screening is analytic. Aer is required for IBM fake
devices and supplies their noise models. The state retained from a shot run
is identified as the ideal circuit state, rather than a measured device state.

By the boundary stated at the top of this page, the numerical cutover is
complete ([Where the migration stands](#cutover-state)). The zero tier of the
numerics budget described in the coverage audit above (the `pseudopotentials`,
`basis`, `integrals` and `models` packages and the PAW integrations) has no hard
counter left: its rows are option validation, array and dataset hand-off and
result views, and the public `mandacaru.basis` and `mandacaru.pseudopotentials`
exports are thin hand-offs to Rust. Outside the zero tier one row remains, the
SDK import probe of `backends/providers.py`, and exact function-level exceptions
waive the rest of what the script still measures there (cache and payload keys,
printed tables). A budget row at zero is necessary but not sufficient evidence of
a finished move, so each package is also closed by reading the code. What stays
open is the periodic quantum force and the engine work listed there. The public calculator has one Rust execution route and no
execution selector. JAX is no longer a package dependency.

No external implementation source or parameter table has been copied into
the new XC kernels. A complete independent catalog
of nonlocal density functionals also needs its own kernel definitions and
scientific validation; rVV10 coverage must not be described as that catalog.
