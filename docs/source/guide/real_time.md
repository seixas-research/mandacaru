(real-time)=
# Real-time TD-DFT of molecules

After a converged `method="dft"` run on a molecule, `calc.get_real_time(...)` kicks the
electrons with a short pulse and follows the Kohn-Sham orbitals in time. The same call on a
`method="rhf"` or `"uhf"` run propagates the Hartree-Fock orbitals (time-dependent
Hartree-Fock). The induced dipole as a function of time is the signal, and its Fourier
transform is the absorption spectrum. The numbers are computed in Rust
(`molecular::realtime`, `math::propagator` and `models::time_spectrum`); the returned
`mandacaru.analysis.real_time.RealTime` view converts units and holds no arithmetic of its
own. The references that run are `method="dft"` with `xc="lda"`, `"pbe"`, `"r2scan"` or
`"hse06"`, and `method="rhf"` or `"uhf"`, each closed shell or open shell; `hubbard_u` goes
with the first three of those functionals, and `xc="hse06"` with `hubbard_u` raises
(its SCF and forces run, its propagation does not: [DFT+U on a hybrid](#dft-u-hybrid)).
A spinor Kohn-Sham reference (a spin-orbit dataset) also propagates, with `xc="lda"`,
`"pbe"`, `"pbe+rvv10"`, `"r2scan"` or `"r2scan+rvv10"`, with or without `hubbard_u`, or with
`xc="hse06"` (without `hubbard_u`); another
functional raises, and every other check of
[what raises](#real-time-refusals) applies to it as to any reference. The spinor HSE06
run (gated on a synthetic H2 and H3 molecule without spin-orbit coupling; a spin-orbit dataset has
no dedicated test, and neither does the Python call) uses the same Fock builder as its ground state, the exchange of the four spin blocks and
the vector polarization of the PAW spheres; it is held against the restricted run of a closed
shell (dipole to 2.2e-11 of the peak), against the unrestricted run of a magnetized state
(7.2e-11) and, for a closed shell, against the spinor linear response (an error of 5.1e-4 of the
largest `alpha` at a step of 0.1 atomic units and 1.3e-4 at 0.05, second order). This guide covers molecules. The same call propagates an insulating crystal in
the velocity gauge, and `get_dielectric_function` gives its frequency-domain response; this
guide has no section on them beyond [how the two compare](#real-time-crystal-lr), and the docstrings of `Mandacaru.get_real_time` and
`Mandacaru.get_dielectric_function` ([the API reference](#options-reference)) list the
crystal keywords (`kpts=`, `kernel=`) and what a crystal refuses. Both collinear and spinor crystals propagate with `xc="lda"`, `"pbe"`, `"pbe+rvv10"`, `"r2scan"` or `"r2scan+rvv10"` (xenon with `kernel="hartree"` is held against the dielectric function without the PAW on-site remainder to within 2.1e-4 at the converged cutoff (gate 1e-3)). `get_dielectric_function` takes a collinear or spinor crystal (`lda`, `pbe`, `pbe+rvv10`, `r2scan`, `r2scan+rvv10`), carrying the exact `v_tau` velocity commutator for meta-GGAs. `get_dielectric_function` takes `kernel="hartree"` (the
default: the random-phase approximation with local fields), `"adiabatic"` (local fields and the
adiabatic ALDA/PBE exchange-correlation kernel for closed-shell LDA/GGA crystals), `"independent"`
(independent particles), `"bse"` (the Tamm-Dancoff Bethe-Salpeter equation of the singlets:
local fields and the statically screened electron-hole attraction) or `"long-range"` (local
fields and the model kernel `-alpha / |q + G|^2`, with `alpha` given or fitted as
`4.615 / eps_inf - 0.213` to the computed local-field `eps_inf`); the view's `kernel` attribute
holds the name that ran, and `kernel="adiabatic"` raises `NotImplementedError` on meta-GGAs or
spin-polarized (`spins=2`) crystals. With `bands=None`, `get_dielectric_function` keeps the smallest window of
bands that holds every transition up to the highest requested energy, `scissor` included,
and whose omitted transitions carry at most 1e-5 of the independent-particle `eps(0) - 1`
(its trace), so the view's `static_tensor` keeps its static limit. That usually comes to
every band, so `kernel="bse"` builds the full Bethe-Salpeter operator by default. When the
window does not fit the memory budget the request raises `NotImplementedError`, and the
message names the largest `bands=(valence, conduction)` that fits (or says that not even
`bands=(1, 1)` does). `bands=(valence, conduction)` fixes the window instead, and a window
cut at the requested range leaves the higher transitions out of the view's `static_tensor`. A
window whose edge falls inside a degenerate multiplet raises `ValueError`
([the rule](#real-time-band-window)).
[What raises](#real-time-refusals) lists every refused molecular request, and
[the not-yet-available table](#not-yet-available) what is planned.

This is the time-domain companion of [linear-response TD-DFT](excited_states.md). It is not
the route to the excited states of a quantum run: a calculator with a quantum method raises
`ValueError`.

## What is computed

The occupied orbitals of the converged reference, `C`, are propagated in the orthonormal
(Loewdin) frame of the basis by

$$
i\,\frac{dC}{dt} = F[D(t)]\,C, \qquad D = C C^\dagger ,
$$

where `F` is the reference's own Fock matrix, built by the same code as the SCF and the
linear response, now at a complex density matrix. The nuclei are clamped and the basis is
fixed, so the overlap is constant and no basis-derivative term exists. On a PAW-LCAO basis
the one-center terms are linearized at the reference atom, as in the ground state, and live
in a constant matrix: nothing in the spheres is recomputed per step. For `hse06` the
screened exchange is built once and applied to the whole complex density every Fock build;
with `hubbard_u` the +U potential is formed from the complex shell occupations, so the
current through a shell is part of it.

**The kick.** With `kick="density"` (the default) every orbital is multiplied at `t = 0+` by
`exp(-i kappa e.r)`, `kappa` being `strength` (1/Angstrom) and `e` the unit vector along
`direction`. This is the length gauge. The operator `e.r` is the one that gives
`get_excitations` its transition dipoles, including the PAW one-center part. For `t > 0`
there is no external term: the dynamics is the free evolution of the kicked state.

- `kick="spin"` multiplies the up orbitals by `exp(-i kappa e.r)` and the down orbitals by
  `exp(+i kappa e.r)`, and the signal is the spin dipole. A closed shell is expanded to two
  equal channels internally; the kick then excites the triplets with `M_s = 0`.
- `gauge="velocity"` leaves the orbitals alone and switches on a constant vector potential
  of strength `strength` along `e` at `t = 0+`. It has the same poles as the length gauge. It
  is a diagnostic: the `momentum` trace of the view is its velocity-form observable, and
  the spectra methods still transform the dipole trace. A spin kick is a length-gauge kick,
  so `kick="spin"` with `gauge="velocity"` raises `ValueError`. A spinor reference runs in
  the velocity gauge too; that run has no dedicated accuracy test yet.

**The signal.** `view.dipole` is the induced electronic dipole, `-tr[D r]` minus its value
before the kick (the nuclear part is constant), zero at the kick; `view.along` is its
component along the kick direction. For a spin kick the traces are those of the spin dipole.

**The spectrum.** With a damping window `w(t) = exp(-gamma t)` the view forms

$$
\alpha(\omega) = \frac{1}{\kappa}\int_0^T \delta\mu(t)\,e^{i\omega t}\,w(t)\,dt,
\qquad
S(\omega) = \frac{2\omega}{\pi}\,\mathrm{Im}\,\alpha(\omega),
$$

by the trapezoid rule, and `window="gaussian"` gives Gaussian lines of standard deviation
`damping` instead. With the exponential window `polarizability` is `alpha(omega + i gamma)`
exactly: Lorentzian lines of half width `damping`. A discrete spectrum gives
`S = sum_n f_n delta(omega - omega_n)` with `f_n = 2 omega_n |<0|e.r|n>|^2`: the lines of
`strength_function` have the areas of the oscillator strengths **along the kick direction**,
where `Excitations.oscillator_strengths` is the average over three directions. The integral
of `S` is the oscillator-strength sum of the finite basis, not the electron count
([the sum rule](#real-time-linear-response)).

Frequencies and `damping` are in eV (Hartree with `atomic_units=True`), `strength_function`
is in 1/eV and `polarizability` in Angstrom^3. The trace is finite, so a line cannot be
narrower than about `2 pi / T` for a run of duration `T`, and `damping` should be large
enough that `exp(-gamma T)` (with `gamma` converted to an inverse time) is small: the view does not report the window's weight on the
last sample, and a window that is not small leaves truncation ripples on the spectrum.
Check a spectrum by doubling `duration`.

## A first calculation

```python
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
atoms.center()
atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                       grid_spacing=0.3)

rt = atoms.calc.get_real_time(duration=6.0, time_step=0.01, direction="z")
print(rt.step_width, rt.step_width_bound)     # dt * W, and the largest value allowed
print(rt.energy_drift, rt.worst_norm_error)   # conservation checks of the run

energies = np.linspace(5.0, 40.0, 3501)       # eV
spectrum = rt.strength_function(energies, damping=0.5)   # 1/eV
print(energies[int(np.argmax(spectrum))])     # the strongest line, eV

casida = atoms.calc.get_excitations(9, approximation="casida")
bright = int(np.argmax(casida.energies * casida.transition_dipoles[:, 2] ** 2))
print(casida.energies[bright])                # the same line from linear response
atoms.calc.close()
```

If no calculation has run yet, `get_real_time` runs it first; the PAW-LCAO basis needs the
dataset library ([PAW-LCAO bases](pseudopotentials.md)). The kick along the bond excites the
`sigma_u` roots only, and the strongest line of the spectrum sits at the first bright Casida
root. The test suite checks this for this molecule, with a tolerance inside the damping. The
signature is

```python
calc.get_real_time(duration=40.0, time_step=0.005, *, direction="x", strength=0.002,
                   kick="density", gauge=None, propagator="etrs",
                   corrector_tolerance=1e-6, max_energy_drift=0.05,
                   kernel="adiabatic", kpts=None)
```

`kernel` masks the terms of the Fock matrix, for a molecule as for a crystal: `"adiabatic"`
rebuilds every term from the propagated density, `"hartree"` freezes the exchange-correlation
term at the ground state (its potential, and its energy to first order about it: TD-Hartree,
the random-phase approximation) and `"independent"` the whole Fock matrix (independent
particles). Each spectrum's bright line sits at the root of `get_excitations` with the same
`kernel`. On a molecule `"hartree"` freezes the ground-state exchange-correlation, kinetic (`v_tau`), and `+U` terms at `t = 0` while updating only the Hartree potential `Delta J[rho(t) - rho(0)]` (supported for semilocal, rVV10, meta-GGA, `hubbard_u`, and spinor Kohn-Sham references); hybrids and Hartree-Fock raise `NotImplementedError`. `kpts` is a crystal's option and raises `ValueError` on a molecule.

`duration` and `time_step` are in femtoseconds (atomic time units with
`atomic_units=True`); the number of steps is their ratio, rounded, and a duration that rounds to
zero steps raises `ValueError`. `direction` is `"x"`, `"y"`, `"z"` or a three-vector,
which is normalized before use (the run log records it as given). `strength` is in
1/Angstrom (1/Bohr with `atomic_units=True`). `gauge=None` is the length gauge. `direction="all"`
runs the three orthogonal kicks (`"x"`, `"y"`, `"z"`) and assembles the full `(nt, 3, 3)`
dipole tensor and `(n_energies, 3, 3)` polarizability tensor in one call.

## The view

| Attribute | Content |
| --- | --- |
| `times` | `(nt,)` sample times from the kick, fs |
| `dipole`, `along` | `(nt, 3)` induced dipole and its component along the kick, e Angstrom |
| `momentum` | `(nt, 3)` the electrons' kinetic momentum `sum tr[D (p + A)]`, 1/Angstrom (`hbar = 1`); the velocity-form observable |
| `energy`, `norm_error` | `(nt,)` total electronic energy of the propagated state, eV, and `max abs(C^dagger C - 1)` |
| `ground_energy`, `kick_energy`, `energy_drift` | the energy of the unkicked reference from the same builder, the energy the kick put in, and the largest deviation of the energy from its value after the kick in units of the kick energy |
| `width`, `step_width`, `step_width_bound` | the basis width `W` of the reference Fock matrix (eV), `dt W`, and the propagator's bound on it |
| `aliased_weight` | the bare Kohn-Sham oscillator weight above the Nyquist frequency, as a fraction of the total |
| `builds`, `corrector_iterations` | Fock builds of the run, and the largest corrector iteration count any step used |
| `propagator`, `kick`, `gauge`, `direction`, `strength`, `time_step`, `steps`, `functional` | the request; `functional` is `None` for Hartree-Fock |
| `corrector_tolerance`, `effective_corrector_tolerance`, `max_energy_drift` | the tolerance requested, the one applied ([below](#real-time-propagator)) and the drift limit |
| `strength_function(energies, damping=0.1, window="exponential")` | `S(E)` along the kick, 1/eV |
| `polarizability(energies, damping=0.1, window="exponential")` | complex `alpha(E)`, Angstrom^3 |

Units follow the calculator: atomic units (Hartree, Bohr, atomic time) with
`atomic_units=True`.

(real-time-propagator)=
## The propagator and its limits

`propagator` is `"etrs"` (the default), `"aetrs"` or `"midpoint"`. Every half-step is the
exact exponential of a Hermitian matrix, so the orbitals stay orthonormal to round-off at any
step and a constant `F` would be propagated exactly. That is not unconditional stability:
`F` depends on the propagated state, and the self-consistent map can amplify the error.

- **ETRS**, enforced time-reversal symmetry (`C_{n+1} = exp(-i dt F_{n+1}/2) exp(-i dt F_n/2) C_n`).
  `F_{n+1}` is built at the predicted state and rebuilt until the largest change of any
  density element falls below the corrector tolerance, in at most eight iterations. Converged,
  the step is time-reversal symmetric. It spends two or more Fock builds per step.
- **AETRS**, the same with `F_{n+1}` extrapolated from `2 F_n - F_{n-1}`: one Fock build per
  step, and the time-reversal defect is of third order in `dt` per step.
- **`"midpoint"`**, the exponential midpoint with `F_{n+1/2}` extrapolated as
  `(3 F_n - F_{n-1}) / 2`: one Fock build per step, not time-reversal symmetric.

The first step after the kick is an ETRS step with one corrector iteration for every scheme.
All three are second order in `time_step`: halve it to see the error of a run fall by about
four, as long as it stays above the error of the kick itself (second order in `strength`).

**The `dt W` limit.** `W = e_max - e_min` is the width of the reference Fock matrix in the
orthonormal frame (the largest over the spin channels), reported as `width` and logged with
`dt W` as `step_width`. A run **raises `ValueError`**, naming `time_step`, when `dt W`
exceeds the bound of its propagator: **4 for ETRS, 1 for AETRS and `"midpoint"`**. There is
no override. The bounds were measured on an interacting many-level model and on water:
beyond them the extrapolated schemes lose energy conservation and diverge, while ETRS stays
bounded to its limit. At the default step the production molecules of the
[frozen references](#real-time-frozen) are well inside the ETRS bound; at a step several
times larger they would not be, and the run says so before it starts.

**The corrector tolerance scales with the kick.** `corrector_tolerance` bounds the change of
a density element, an absolute number, while the density the kick induces scales with
`strength`. The run therefore applies

```text
effective_corrector_tolerance = corrector_tolerance * |strength| / default_strength
```

with `default_strength` the default kick, 0.002 per Angstrom. The default kick applies
`corrector_tolerance` exactly, and a weaker kick applies a proportionally tighter tolerance
and costs more corrector iterations. Only ETRS has a corrector; the applied value is
reported for every propagator (`effective_corrector_tolerance` on the view, and the same
key in the run log) but means nothing for `"aetrs"` and `"midpoint"`. An ETRS corrector that
does not reach it in eight iterations raises `RuntimeError` naming `corrector_tolerance`
and the step; the cap is not an option of `get_real_time`.

**Checks that raise.** After a kick the field is constant (none, or a constant vector
potential), so the energy is conserved. The run raises `RuntimeError` when the energy
deviates from its value after the kick by more than `max_energy_drift` kick energies
(`None` checks nothing), and when `max abs(C^dagger C - 1)` exceeds `1e-8` in any step;
orthonormality is never restored by hand. It raises `ValueError` before starting when the
reference is not a fixed point of its own Fock matrix: the occupied orbitals must be the
lowest eigenvectors of it to `1e-6`.

**Aliasing.** A transition above the Nyquist frequency `pi / dt` folds back into the window.
`aliased_weight` is the fraction of the bare Kohn-Sham oscillator weight along the kick above
it. It is a proxy, not a bound (an interacting line can lie above the bare gaps), and it is
reported, not checked.

**Cost.** The cost is the Fock builds: the Poisson solver, the grid scratch and, for
`hse06`, the screening are built once, but the grid and exchange work is redone at every
build. A `hse06` run costs much more per build than `lda` or `pbe`, because the
complex exchange is applied to the screened factors every time.

(real-time-frozen)=
## Frozen reference traces

Five short runs of one fs in steps of 0.005 fs (200 steps), ETRS with
`corrector_tolerance=1e-6`, PAW-LCAO DZP and `grid_spacing=0.25` on two threads: the
induced dipole along x after a kick of 0.002 per Angstrom (for `hse06`, 1e-4 per Bohr,
the kick of its weak-kick test). The summaries (the wall times are those of a macOS
arm64 machine):

| Case | Kick energy (eV) | Energy drift (kick energies) | Fock builds | `W` (eV) | Wall time (s) |
| --- | --- | --- | --- | --- | --- |
| water, `lda` | 1.314e-4 | 5.51e-3 | 551 | 100.4 | 36 |
| water, `pbe` | 1.314e-4 | 5.44e-3 | 550 | 100.7 | 33 |
| water, `hse06` | 1.176e-6 | 5.77e-3 | 572 | 105.5 | 342 |
| NH2 (unrestricted), `lda` | 1.116e-4 | 3.32e-3 | 454 | 83.6 | 22 |
| CuH, `lda`, `hubbard_u` Cu d U = 4 eV | 7.00e-5 | 1.70e-3 | 403 | 162.3 | 17 |

The `hse06` case was measured again once the corrector tolerance began to scale
with the kick: the weak kick it uses had carried the error of an absolute tolerance. Its
Fock builds went from 402 to 572 and its energy drift from 1.00e-2 to 5.77e-3 kick energies.
The other four did not move.

(real-time-linear-response)=
## Relation to linear response

For a weak kick the response is the linear-response one, and in the finite basis the
identity is exact: the propagated Fock matrix and the response kernel of
[`get_excitations`](excited_states.md) are the first and second derivatives of the same
energy. With `kappa` the kick,

$$
\frac{\delta\mu(t)}{\kappa} \to \sum_n 2\,|\langle 0|e\cdot r|n\rangle|^2 \sin(\omega_n t)
$$

over **all** the roots of the full equations, so the peaks of `strength_function` sit at the
roots of `approximation="casida"` (not the Tamm-Dancoff roots, which differ slightly), with
areas equal to the strengths along the kick. The Rust tests check this against the dense
response function of the Casida matrices, with the error falling as `dt^2`, for `lda`, `pbe`,
Hartree-Fock, an unrestricted reference (`lda` and `uhf`), `hse06` and, separately, `hubbard_u`
(the Dudarev and Liechtenstein forms; not combined with `hse06`); the spin kick of a closed shell is checked against the
triplet matrices (`lda`, Hartree-Fock). The response is linear in the kick up to a
quadratic remainder, which the tests verify too, so keep `strength` small; the `hse06` test
uses 1e-4 per Bohr, weaker than the default, because the model of its semilocal exchange hole
has a kink that a larger displacement reaches. The initial slope of the dipole is the
finite-basis sum `sum_n f_n` over every root: it is the sum rule of this basis, not the
electron count `N` (on a PAW-LCAO basis it can exceed `N` even in a large basis, because the
frozen core is not part of the sum).

The two routes differ in what they resolve. A real-time spectrum has the resolution
`2 pi / T` and the line shape of the window, and merges lines closer than that, where
`get_excitations` returns each root. The velocity-gauge run has the poles of the
length-gauge one; the two gauges agree in weights only as the basis is completed, as for
the oscillator strengths of `get_excitations` ([the gauge limit](#excited-states-limits)).

(real-time-crystal-lr)=
### A crystal: real time against the dielectric function

The identity above is a molecule's. For an insulating crystal the two routes are two models of one
response, and they differ in two ways:

- **The pair density.** `get_real_time` propagates the functional the SCF minimizes. The one-center
  terms of the PAW datasets are a constant matrix frozen at the reference atoms, so no one-center term
  of a dataset responds to the kick (a `hubbard_u` term does: its shell occupations follow the
  propagated density matrix); with `kernel="hartree"` the exchange-correlation potential is frozen at
  the ground state. `get_dielectric_function(kernel="hartree")` is the random-phase approximation on
  the complete PAW pair density of each transition: the smooth part, the compensation charges and the
  on-site remainder (all-electron minus smooth minus compensation).
- **The local-field sphere.** The real-time Coulomb sum is not truncated; the frequency-domain one
  stops at $|\mathbf{G}| \le$ `cutoff` (default 3 per Bohr).

The two spectra agree only when the remainder is left out and `cutoff` is converged. No option leaves
the remainder out of `get_dielectric_function`, so the difference you see is a model difference, not an
error of either. The maintainers measured it at the largest `cutoff` they ran, as the largest
relative difference over the frequencies compared (five; two for LiH). With the remainder in, the
difference still grows slowly with `cutoff` on every cell, so these are lower bounds: Zn + H$_2$ (damping 0.15 Ha, cutoff 6 per Bohr)
$6.0\times10^{-3}$ ($4.6\times10^{-3}$ with $U$ on the 3$d$ shell), xenon with spin-orbit coupling
(damping 0.1 Ha, cutoff 7) $1.1\times10^{-2}$, and LiH (damping 0.05 Ha, cutoff 6) $6.7\times10^{-4}$.
With the remainder left out in the maintainers' measurement the same cells agree to
$7.3\times10^{-5}$ ($1.0\times10^{-4}$ with $U$, where the difference stops falling at that size), $4.3\times10^{-4}$ and $1.9\times10^{-4}$. Which of the
two is closer to the all-electron response is not established by this comparison.

At the default `cutoff` the truncation and the remainder are of the same size and partly cancel, so a
close match there (xenon and LiH show one) is not evidence that the two agree. On Zn + H$_2$ without the
remainder, the difference is the truncation alone, and it falls as $3.6\times10^{-3}$,
$9.3\times10^{-4}$, $2.3\times10^{-4}$ and $7.3\times10^{-5}$ at a cutoff of 3, 4, 5 and 6 per Bohr
(6 per Bohr is about 11.3 per Angstrom). Converge `cutoff` before you compare the two.

**The k-points of a crystal run.** A kick along `e` leaves the Hamiltonian invariant under the
unitary space-group operations that keep `e` fixed, so a crystal run propagates one k-point of
each star of that little group of `e`, and completes the momentum sum by the group average. This
is on by default; time reversal is not used, because it turns the evolution backward. On silicon
with a kick along `z`, a 2 x 2 x 2 mesh goes from 8 to 4 k-points and a 3 x 3 x 3 mesh from 27 to
9, and the current and the energy equal those of the whole-mesh run to below 1e-14. A crystal
propagates the whole mesh instead (and the run log says why, [the run log](#run-log-real-time))
when its SCF used no symmetry or when `kpts` is not the SCF's mesh; nothing else keeps it whole. A spinor
crystal is reduced like a collinear one: its charge (a scalar) and, for a magnetic crystal, its
magnetization (an axial vector, mapped by `det(R) R`) are completed by the unitary operations of
the little group, and the anti-unitary operations of a magnetic group are dropped like time
reversal. A crystal of hydrogen molecules on a spin-orbit dataset, kicked along its bond,
goes from 4 to 3 k-points, and ferromagnetic hydrogen (a magnetic spinor insulator, 12 points)
from 12 to 8 for a kick across its moment, each equal to the whole-mesh run to below 1e-16 in
the current and 1e-14 in the energy. The engine's `moved` formulation (the bands moved to
`k + A e`) lists the same stars shifted by the field, because an operation that fixes `e` maps
`k + A e` to `R k + A e`; silicon goes from 8 to 4 k-points, and from 27 to 18 for a field in a
mirror plane, to the same agreement; the spinor hydrogen crystal gives the same count in this
formulation, and ferromagnetic hydrogen goes from 3 to 2 on the three points along its moment.
`hubbard_u` and a meta-GGA are reduced too, for collinear and spinor crystals and in either
formulation: the shell occupations of DFT+U (complex
Hermitian, because the kick drives a current through the shell; in spin as well for a spinor
crystal, through the SU(2) lift of each operation) are completed by the same operations, with no
time reversal. The sense of that lift against the shell's orbital table only matters where the
spin couples to the orbital, and it is gated on a crystal of hydrogen iodide on the spin-orbit
datasets with a U on the iodine 5p shell, kicked along the bond (8 operations, Gamma only): the
reduced run equals the whole-mesh run to 4e-18 in the current, 9e-15 Ha in the energy and 9e-15
in the static response `N_dia e`, and a lift of the opposite sense is refused because the SCF's
occupations are not stationary under the propagation's own completion. The same holds for the
current density that r2SCAN's gauge-invariant kinetic density reads at each point (a polar vector, and for a magnetic spinor crystal also its three spin currents,
which carry an axial and a polar index); the static response `N_dia e` that both measure at a
fixed field is then the whole mesh's. The band sum of the diamagnetic balance is taken on the
same stars, its vector completed by the group average like the momentum, and equals the whole
mesh's. The saving is a count of k-points: on the short runs of the tests the time is not
proportional to the points.

**The k-points of the dielectric function.** `get_dielectric_function` diagonalizes the crystal
at one k-point of each star of the space-group operations the SCF kept (with time reversal), sums
the transitions of those points weighted by the stars, and completes the polarizability by the
average over the operations: the head, the wings and the local-field block together, before the
local-field equation, which is not linear in it (symmetrizing the 3 x 3 tensor alone would be
right for `kernel="independent"` only). This is on by default, and `kpoints_diagonalized` of the
view counts the points. On silicon (48 operations) a 3 x 3 x 3 mesh goes from 27 to 4 k-points, and the tensor, the static
tensor, the first moment and the onset equal the whole mesh's to 1.4e-11 of the largest value (a
distorted silicon without inversion goes from 27 to 10 points, a hexagonal H$_2$ crystal from 27
to 6, both to 4e-14 or better); no wall time was measured. The whole mesh is visited instead, and the `symmetry`
line of the `[DIELECTRIC FUNCTION]` block says why, for `kernel="bse"` (the direct term of the
Bethe-Salpeter equation couples every pair of mesh points through their own states, and the
rotation of a state between the points of a star is not built), for `get_excitations`, whose
operator is always built on the whole mesh (its `[EXCITED STATES]` block says why), for a spinor
crystal, for `hubbard_u`, for a meta-GGA, and when the SCF kept no operation. A collinear magnet
uses the operations that keep every moment; the ones that exchange the two spin channels are not
used here. A run whose local-field cutoff leaves a shell of reciprocal vectors open under the
operations visits the whole mesh and says why (the cutoff takes a whole shell or none, so this
needs a lattice whose shells split by more than 1e-5 of the cutoff). The default window
(`bands=None`) is chosen on the same stars, from the totals of whole degenerate sets so that the
gauge of a diagonalization cannot move it: it is the window the whole mesh gives, with the
reduction on or off, extended outward where an edge would fall inside a degenerate multiplet.

(real-time-band-window)=
**A `bands=` window must hold whole multiplets.** Kohn-Sham levels within $10^{-6}$ Ha
(2.7e-5 eV, the tolerance that groups degenerate bands everywhere else in the crystal code) are one multiplet, and a diagonalization mixes
its states by whatever gauge rounding picked. A window whose edge falls inside a multiplet at any
k-point keeps an arbitrary vector of it: on cubic silicon (Si$_2$ DZP, $3\times3\times3$,
`bands=(4, 20)`, whose upper edge splits two bands degenerate to $8\times10^{-11}$ eV at some
points) the static tensor came out anisotropic by $1.9\times10^{-5}$ and moved by
$2.4\times10^{-7}$ between two equally valid self-consistent routes, while the windows `(4, 6)`,
`(4, 14)` and `(4, 22)`, which keep whole multiplets, agree to $10^{-14}$. So `get_dielectric_function`
and the crystal `get_excitations` refuse such a window, for every kernel, with `ValueError`
naming the edge bands (indices from 0), the k-point, the splitting in eV and the nearest windows
that keep whole multiplets at every k-point the run visits (the whole mesh, or one point of
each star). The bands of a spinor crystal with
inversion symmetry and time reversal come in pairs, so there an odd count raises.

The velocity-gauge run has a second formulation in the engine, which `get_real_time` does not expose
(the Python call runs the default, with the vector potential in the Hamiltonian at a fixed $\mathbf{k}$;
the other moves the bands into the Bloch basis at $\mathbf{k} + \mathbf{A}$). In a finite basis the two
are not one spectrum: the first moment of the second is 1.48 times the first's on Zn + H$_2$ (the same
with and without $U$) and 1.55 on LiH, a property of the basis, not of the DFT+U operator (the LiH figure is the ratio of the sums of $\mathrm{Im}\,\varepsilon$ up to 2 Ha, which is also the ratio of the peak heights).

## Limits of the method

- **Adiabatic kernels.** The kernel has no memory, so the limits of adiabatic linear
  response carry over unchanged: charge-transfer and Rydberg lines are placed poorly, and
  double excitations are absent ([the limits](#excited-states-limits)).
- **A kick, not a pulse.** The only perturbation is the delta kick. Ions stay clamped: no
  ionic motion, no field of finite duration, no restart file. A run that fails late is
  lost.
- **A finite basis and box.** The spectrum is the one of this basis, grid and box; read it as
  in [the excited-states guide](excited_states.md), and converge the basis (diffuse shells)
  before reading Rydberg or near-threshold lines.
- **Open shells.** An open-shell molecule (or `method="uhf"`, `spin=True` or
  `unrestricted=True`) propagates both spin channels; a closed shell propagates one, or two
  equal ones for a spin kick.

(real-time-refusals)=
## What raises

`get_real_time` refuses what it cannot compute and never substitutes another calculation.
Each row was read from the code, not requested on this build. An unknown option value
raises `ValueError` and names the accepted ones.

| Request | What happens |
| --- | --- |
| Any quantum method ([the methods table](#methods-table)) | `ValueError`: the propagation needs a mean-field state |
| `method="ghf"` | Runs on PAW-LCAO molecules (TDHF) with `kick="density"` or `kick="spin"` (`kernel="adiabatic"` or `"independent"`) |
| A spin-orbit (fully relativistic) dataset, whose Kohn-Sham state is a spinor | runs with `xc="lda"`, `"pbe"`, `"pbe+rvv10"`, `"r2scan"`, `"r2scan+rvv10"` (with or without `hubbard_u`), or `xc="hse06"` without `hubbard_u` on a molecule, with `kick="density"` or `kick="spin"` (length gauge). The checks of the rows below apply to a spinor reference like any other: an unconverged SCF and a periodic grid or supercell raise `ValueError`, and fractional occupations and a state that is not aufbau raise `NotImplementedError` |
| `kpts=` on a molecule | `ValueError`: `kpts=` is an option of a crystal |
| `kernel="hartree"` on a molecule with a hybrid or Hartree-Fock reference | `NotImplementedError`: hybrids and Hartree-Fock are not frozen (semilocal, rVV10, meta-GGA, `hubbard_u`, and spinor Kohn-Sham references run) |
| A crystal that is a hybrid, a metal, fractional occupations, a meta-GGA with `kernel="hartree"`, `gauge="length"`, `kick="spin"` | `NotImplementedError` (`ValueError` for the gauge and the kick): see the docstring of `Mandacaru.get_real_time` |
| An unconverged SCF | `ValueError` |
| `get_dielectric_function(bands=...)` or the crystal `get_excitations(bands=...)` whose window edge falls inside a degenerate multiplet at some k-point ([the rule](#real-time-band-window)) | `ValueError` naming the edge bands, the k-point, the splitting and the nearest windows that keep whole multiplets |
| A periodic grid or supercell on the molecular route | `ValueError`: the propagation needs an isolated molecule |
| Fractional occupations ([Occupations](#dft-degenerate-shell)), or a state that is not aufbau | `NotImplementedError`; give the spin state explicitly instead |
| `rhf` or `uhf` of a molecule whose PAW frozen core has a partially filled subshell | `ValueError`, naming the element: the Hartree-Fock exchange of that core is not available (Kohn-Sham runs on every element) |
| `hubbard_u=` with `xc="hse06"` ([DFT+U on a hybrid](#dft-u-hybrid)) | `NotImplementedError` naming real-time propagation: the hybrid's SCF and forces run, its propagation does not |
| `hubbard_u=` where the ground state refuses it (a method other than `dft`, a basis without PAW datasets, an element or shell the dataset lacks; [DFT+U on molecules](#dft-u-molecules)) | The ground state's own error |
| A reference that is not a fixed point of its Fock matrix | `ValueError` |
| `kick="spin"` with `gauge="velocity"` | `ValueError` |
| An unknown `kick`, `gauge`, `propagator` or `direction`; a zero `direction` or `strength`; a `duration` that rounds to zero steps | `ValueError` |
| `dt W` above the bound of the propagator | `ValueError` naming `time_step` |
| An ETRS corrector that misses its tolerance, a norm error above `1e-8`, an energy drift above `max_energy_drift` | `RuntimeError` naming the option and the step |
| `window` other than `"exponential"` or `"gaussian"` in a spectrum method | `ValueError` |

## The run log

Each call appends one `[REAL TIME]` block to the log (`txt=` or `trace=True`): the request,
the propagator's record and the checks. It does not repeat the ground-state energy or the
orbital energies, which `[SCF SUMMARY]` and `[SCF SETUP]` own, and the damping and window of
a spectrum belong to the view and are not logged ([the run log](#run-log-real-time)).

## Scientific references

The bibliography registers these records (`mandacaru.utils.bibliography`); each is marked
unverified there, so check one against the journal before relying on it in a manuscript.

- Yabana and Bertsch, *Physical Review B* **54**, 4484 (1996),
  [doi:10.1103/PhysRevB.54.4484](https://doi.org/10.1103/PhysRevB.54.4484)
  (`YabanaBertsch1996`): real-time TD-DFT after a delta kick and the dipole strength
  function.
- Castro, Marques and Rubio, *Journal of Chemical Physics* **121**, 3425 (2004),
  [doi:10.1063/1.1774980](https://doi.org/10.1063/1.1774980)
  (`CastroMarquesRubio2004`): the enforced time-reversal symmetry propagator and its
  approximation.
