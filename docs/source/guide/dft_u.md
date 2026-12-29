(dft-u)=
# DFT+U: the on-site Hubbard correction

Standard semilocal exchange–correlation functionals (LDA, PBE) spread the electrons of
partly filled, localized $d$ and $f$ shells over too many orbitals due to spurious
self-interaction. In transition-metal oxides, rare-earth compounds, and magnetic
insulators, this over-delocalization severely underestimates band gaps (for instance,
yielding only 0.6 eV in Rocksalt NiO compared to the experimental 4.3 eV), places localized
multiplet levels at unphysical energies, and underestimates local magnetic moments.

DFT+U remedies this by adding an on-site Coulomb penalty that discourages fractional
occupations within the correlated shell. In Mandacaru, DFT+U is implemented directly on the
native Rust engine (`mandacaru-core`), where projector projections, occupation matrices,
energy corrections, and effective Hamiltonian potential operators are evaluated
self-consistently during the SCF cycle. Python provides the user API, ASE integration, and
snapshot presentation.

The option is `hubbard_u` in `Mandacaru(method="dft", ...)`; an example is in
`examples/dft/08_dft_nio_afm_hubbard_u.py`.

## The `hubbard_u` option

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms.calc = Mandacaru(
    method="dft",
    xc="lda",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (2, 2, 2), "gamma": True},
    spin=True,
    hubbard_u={"Ni": {"l": "d", "U": 6.0, "J": 0.0, "form": "dudarev"}},
)
```

`hubbard_u` maps an element symbol to a dictionary configuring its correlated shell:
* `"l"`: the angular momentum shell: `"s"` ($l = 0$), `"p"` ($l = 1$), `"d"` ($l = 2$), or `"f"` ($l = 3$).
* `"U"`: on-site Coulomb interaction parameter in eV (finite, $\ge 0$).
* `"J"`: on-site Hund's exchange coupling parameter in eV (finite, $\ge 0$; defaults to 0.0). For `"dudarev"`, $J \le U$ is enforced ($U_\mathrm{eff} = U - J \ge 0$); for `"liechtenstein"` and `"amf"`, $J > U \ge 0$ is accepted.
* `"form"`: functional formulation:
  * `"dudarev"`: simplified rotationally invariant Dudarev functional with fully localized limit (FLL) double counting (default).
  * `"liechtenstein"`: rotationally invariant Slater integral formulation with separate $U$ and $J$ and FLL double counting.
  * `"amf"`: rotationally invariant Slater integral formulation with Around Mean Field (AMF) double counting (Czyżyk & Sawatzky, 1994).
* `"projector"`: subspace projector normalization (optional; applies uniformly to all shells in the calculation):
  * `"raw"` (default): sphere-truncated PAW partial-wave projectors ($n = W^T R W$, $n < 1$ for a filled shell).
  * `"orthonormal"`: Löwdin $S^{-1/2}$-orthonormalized shell projectors ($\tilde{q} = q (q^\dagger S^{-1} q)^{-1/2}$ at each $\mathbf{k}$-point for crystals and in the AO metric for molecules), guaranteeing $\tilde{q}^\dagger S^{-1} \tilde{q} = I$, $0 \le n \le 1$, filled-shell occupations $n \to 1$, rotational/space-group covariance, and exact analytic forces and crystal stress via the Fréchet derivative of $M^{-1/2}$.
* Optional Slater ratio parameters (`"form": "liechtenstein"` or `"amf"`): `"f4_f2"` ($F^4/F^2$, $d$ and $f$ shells) and `"f6_f2"` ($F^6/F^2$, $f$ shells only).
* Alternatively, for `"form": "liechtenstein"` or `"amf"`, explicit Slater integrals `"F0"`, `"F2"`, `"F4"`, `"F6"` in eV (finite, $\ge 0$, mutually exclusive with `"U"`/`"J"`/`"f4_f2"`/`"f6_f2"`) may be supplied directly ($s$: `"F0"`; $p$: `"F0"`, `"F2"`; $d$: `"F0"`, `"F2"`, `"F4"`; $f$: `"F0"`, `"F2"`, `"F4"`, `"F6"`). They resolve to $(U, J)$ and Slater ratios via the exact tensor-trace formulas.

Each atom of a listed element receives the correction on that shell; an element may carry
one shell. Specifying no `hubbard_u` runs plain DFT, and passing $U = 0$ reproduces plain DFT
to the precision of the SCF (`result.hubbard_energy` is then 0.0 eV).

(dft-u-shell)=
### Which shell is projected on `NAO-AE`

`"l"` names an angular momentum, not a principal quantum number. On the all-electron `NAO-AE`
basis, which holds the core shells too, the correction acts on the **valence shell of that `l`**:
the outermost shell of that angular momentum occupied in the free atom the basis is built from.
Br `"p"` is 4p (not the filled 2p and 3p cores), Si and Cl `"p"` are 3p, Li `"s"` is 2s, Cu and Fe
`"d"` are 3d, Mo `"d"` is 4d, O `"p"` is 2p. When the free atom has no occupied shell of that `l`
(H `"p"`), the first function of that `l` is used. A lanthanide or an actinide whose free atom
puts no electron in the 5d or 6d shell (the aufbau filling, La 4f 6s$^2$) still has that shell in
its basis, and `"d"` is that shell, not the filled 4d or 5d (La holds about 2 electrons there).
The same shell serves molecules and crystals, the energy, forces and
stress, spin-orbit runs, excited states and the linear-response $U$. The occupations in
`result.hubbard` show which shell was taken: the 4p shell of HBr holds about 5.2 electrons, a
filled core shell exactly 6.

`hubbard_u` requires `method="dft"`: any other method raises `ValueError`
([the methods reference](#methods-table)).

A periodic SCF that starts from the shells' moment seed and ends unconverged is repeated from the integer
diagonal occupation starts, and the lowest converged run is kept ([the retry](#dft-u-retry)).

(dft-u-molecules)=
### Molecules

A molecule (no periodic axis) takes the same option with `method="dft"` and a PAW-LCAO
basis: the Hubbard shell is built from the same PAW partial-wave projection, and the
energy and the Fock matrix of the molecular Kohn–Sham iteration carry the correction.
The analytic force of a molecule carries the +U term: the derivative of the +U energy through
the shell projections of the moving atom, with the response of the orbitals in the usual overlap
(Pulay) and stationarity terms. It follows a central difference of the +U energy on a frozen
grid for both forms and for a spin-polarized state (`result.force_details` lists the term as
`hubbard/projection`). A request the molecule cannot carry raises when the calculation starts:
an element the molecule does not contain, or a shell the dataset lacks, is an error and never
runs as plain DFT. A molecule on a fully relativistic dataset (`lda-fr`, `pbe-fr`) or with
noncollinear moments runs spinor Kohn–Sham with DFT+U (`dudarev`, `liechtenstein`, and `amf`) and
carries the spinor +U force term (with a semilocal functional: a spinor molecule on the screened
hybrid `hse06` raises, [below](#dft-u-hybrid)). The spinor SCF fills integer occupations by default; `smearing={"method": "fermi-dirac", "width": ...}`
fills the spinors with Fermi-Dirac occupations (another smearing, or a start from moment vectors,
raises `NotImplementedError`), and `calc.hubbard_response()` runs on that smeared spinor reference with one spin channel per shell (a
Fermi-Dirac filling is time-reversal symmetric). A magnetic spinor molecule, from a start with moment
vectors, has two channels (along each shell's own spin axis, with a `j_response`) and the response
re-smears it at the default width. Forces, `get_excitations` and real time need integer occupations and
raise `NotImplementedError` on a fractional spinor state. A molecule has no
stress (`get_stress()` raises `PropertyNotImplementedError`). A converged +U molecule, collinear or
spinor (`lda` or `pbe`), also takes `calc.get_excitations(...)`: the +U energy is quadratic in the
shell occupations, so its response kernel is exact ([r2SCAN and DFT+U](#excited-states-meta-u)).
An excited state (`excited_state=`) of a spinor +U reference has its analytic force too, in both
forms, wherever the same spinor reference without +U has one ([the spinor
references](#excited-states-surface)): the spinor response directions are full complex
Hermitian densities, so the imaginary +U term that the collinear gradient adds separately is
already inside their spin blocks. On CuH (Dudarev on the copper 3d shell, no spin-orbit
coupling) the force of a member of the lowest triplet equals the restricted +U triplet's to
2.7e-12 Ha/Bohr; with spin-orbit coupling it follows Richardson differences of the reconverged
`E_0 + omega` to 1.3e-9 Ha/Bohr, and on magnetized CuH+ it equals the unrestricted +U force to
2.1e-11 Ha/Bohr (the last two are one-off measurements). `calc.hubbard_response(...)` runs on a converged molecule as on a crystal
([linear response](#dft-u-response)), except that `self_consistent=True` is for crystals and
raises `NotImplementedError` on a molecule.

(dft-u-hybrid)=
### Molecules on the screened hybrid

`xc="hse06"` takes `hubbard_u` on a molecule (`method="dft"`, PAW-LCAO basis): the SCF and the
analytic forces run for a collinear state, restricted or unrestricted, in both forms (`dudarev` and
`liechtenstein`). The calculator builds as it does for a semilocal functional, and each request that
cannot run raises when it is made.

The +U energy is added to the hybrid: the energy is $E = E_\mathrm{HSE06}[D] + E_U[n(D)]$, with
$E_U$ the same fully localized limit functional as above, evaluated on the shell occupations of the
hybrid's density matrix $D$. $U$ is supplied by you: there is no linear response $U$ for a hybrid.

* $U = 0$ (and $U = J$ in the Dudarev form, $U = J = 0$ in the Liechtenstein one) is plain HSE06 to
  the last bit, in the energy and in the force.
* The analytic force carries the same `hubbard/projection` term as the semilocal one, next to the
  hybrid's own terms (`result.force_details["scheme"]` is `"analytic"`). The test suite compares it
  with central differences of reconverged energies at a tolerance of $2\times10^{-5}$ eV/Å, for
  both forms and both spin states: the worst miss is $3.1\times10^{-6}$ eV/Å (unrestricted NiH;
  CuH$_2^-$ misses by $1.0\times10^{-6}$ eV/Å in the Dudarev form and $7.2\times10^{-7}$ in the
  Liechtenstein one). Without the +U term the same forces miss by $3\times10^{-3}$ to 0.8 eV/Å.

What still raises `NotImplementedError` for a screened hybrid with `hubbard_u`, naming the request
(`hubbard_u with the hybrid functional 'hse06' is not implemented for ...`):

* a spinor molecule (a spin-orbit dataset or noncollinear moments);
* `calc.hubbard_response(...)`: the exchange kernel of a hybrid responds, so $\chi^0$ is not defined;
* excited states: `calc.get_excitations(...)` and `excited_state=`;
* real-time propagation (`calc.get_real_time(...)`);
* the crystal cases listed in the [refusal matrix](#dft-u-refusals) (for a hybrid crystal, a spinor
  crystal, [below](#dft-u-hybrid-crystals)).

(dft-u-hybrid-crystals)=
### Crystals on the screened hybrid

`xc="hse06"` takes `hubbard_u` on a crystal as well (`method="dft"`, a scalar-relativistic PAW-LCAO
dataset such as `pbe-sr`, both forms): the SCF, the analytic forces and the analytic stress run for
an unpolarized, a spin-polarized and an antiferromagnetic crystal, on the whole $k$ mesh, on its
time-reversal half and on a mesh the space group reduces ([Symmetry-reduced $k$ meshes](#dft-u-symmetry)).
The energy is the molecule's sum, $E = E_\mathrm{HSE06}[D] + E_U[n(D)]$, with the $U$ you give (there
is no linear-response $U$ for a hybrid). On a reduced mesh the occupation matrices are completed over
the kept operations, so the reduced mesh gives the whole mesh's SCF; the exact exchange rotates the
states of each listed point to the rest of its star as it does without $U$. The converged crystal also
gives its bands, Berry-phase frames and Wannier-sampling frames with the exchange and the +U operator
inside them, and a saved and reloaded crystal returns the forces and stress of the one in memory to the
bit (a snapshot saved without its +U table, handed a +U result, raises by name instead of returning a
plain hybrid force at a +U density).

* $U = 0$ (and $U = J$, or $U = J = 0$ in the Liechtenstein form) is plain HSE06 to the last bit, in the
  free energy, every level, the force and the nine stress entries.
* [The retry](#dft-u-retry) from integer occupation starts applies to a hybrid crystal too, and each
  start is a complete hybrid SCF, so an unconverged first run is costly to repeat.
* The test suite compares the reduced mesh with the whole mesh on six cells (CuH on its axis and tilted,
  a spin-polarized CuH with a $d$ hole, antiferromagnetic and ferromagnetic CuH pairs, and fcc Ni strained
  along $z$): the energy agrees to $9.1\times10^{-13}$ Ha, the levels to $3.5\times10^{-12}$ Ha, the force to
  $2.0\times10^{-12}$ Ha/Bohr and the stress to $3.8\times10^{-12}$ Ha.
* The analytic force and stress follow finite differences of the reconverged free energy. Ferromagnetic
  NiO and an antiferromagnetic CuH pair give forces within $1.5\times10^{-7}$ and $1.2\times10^{-7}$ Ha/Bohr
  (gate $10^{-6}$), and stress within $7.1\times10^{-7}$ and $4.0\times10^{-6}$ Ha; fcc Ni (stress only,
  a one-atom cell has no force) is within $1.6\times10^{-7}$ Ha and antiferromagnetic-II NiO (stress only:
  its displaced states do not converge) within $6.7\times10^{-6}$ Ha, against a gate of $2\times10^{-5}$ Ha
  ($2\times10^{-6}$ Ha for fcc Ni). Two force components pass only after a Richardson step: the central
  difference at $h = 10^{-3}$ Bohr misses by $1.2\times10^{-6}$ and $3.0\times10^{-6}$ Ha/Bohr, the miss falls by
  about 5 when $h$ is halved (the $h^2$ truncation of the difference), and the extrapolated value
  misses by $9.1\times10^{-8}$ and $1.2\times10^{-7}$ Ha/Bohr. Leaving the +U operator out of the
  projector terms makes each of these cells miss by 175 to 6900 gates.

What raises `NotImplementedError` for a hybrid crystal with `hubbard_u`: a spinor crystal (a spin-orbit
dataset), `calc.hubbard_response(...)`, excited states and real time (the same refusals as a molecule's)
and Wannier or cRPA downfolding.

## Subspace projection: what `n` is

All DFT+U variants map the Kohn–Sham single-particle density onto an on-site shell
occupation matrix $n^\sigma$. In Mandacaru, this subspace projection uses the atom's PAW
augmentation partial waves:

$$
n^\sigma_{mm'} = \sum_{ij} W_i R^\sigma_{(m i), (m' j)} W_j = \left( W^T R^\sigma W \right)_{mm'},
$$

where $R^\sigma$ is the density matrix projected onto the projectors of the shell summed over
the Brillouin zone:

$$
R^\sigma_{(m i), (m' j)} = \sum_{\mathbf{k}} w_{\mathbf{k}} \langle \tilde{p}_{mi} | \psi_{\mathbf{k}} \rangle \langle \psi_{\mathbf{k}} | \tilde{p}_{m'j} \rangle = \sum_{\mathbf{k}} w_{\mathbf{k}} \left( C_{\mathbf{k}}^\dagger D^\sigma_{\mathbf{k}} C_{\mathbf{k}} \right)_{(mi), (m'j)}.
$$

Here, $m, m' \in [-l, l]$ are orbital indices, $i, j$ index the radial projector channels of
the shell, $w_{\mathbf{k}}$ are $k$-point integration weights, and $W_i = \langle \chi | \phi_i \rangle$
are the radial overlap weights between the first bound all-electron partial wave $\chi$ and
the all-electron basis waves $\phi_i$, evaluated inside the augmentation sphere radius $r_c$.
The weights $W$ are computed once per element and projector basis in Rust (`paw/shell.rs`).

For a restricted calculation (`spin=False`, `unrestricted=False`), the density matrix $D$
represents the spin-summed density, so each spin channel is assigned half:
$n^\sigma = \frac{1}{2} W^T R W$, and $E_U$ counts both spin channels.

### Truncated partial-wave normalization: a filled shell has $n < 1$

The projector basis is non-orthonormal and strictly sphere-truncated inside $r_c$. Because a
bound all-electron wave has a small tail extending outside $r_c$, the projected occupation of
a completely filled shell evaluates to less than 1 inside the sphere:
* Ni 3d: $\approx 0.951$ (scalar-relativistic `lda-sr`, $r_c = 2.2$ Bohr)
* Fe 3d: $\approx 0.925$
* Cu 3d: $\approx 0.960$
* Mn 3d: $\approx 0.905$
* Gd 4f: $\approx 0.458$ ($r_c = 0.744$ Bohr)
* O 2p: $\approx 0.680$
* H 1s: $\approx 0.281$

In fully relativistic datasets (`lda-fr`, `pbe-fr`), the sphere cutoffs differ from the
scalar-relativistic sets (for instance, Ni 3d $r_c = 1.060$ Bohr, yielding a filled-shell
fraction of $\approx 0.638$).

Because $n < 1$ for a filled shell, $E_U$ is slightly non-zero even for an isolated atom with
a closed shell. The $U$ value that reproduces an experimental gap is calibrated to this
specific projection and is not directly transferable to codes that orthonormalize projector
spheres.

## Theoretical formulations

Mandacaru implements multiple DFT+U formalisms on the native engine:

### 1. Dudarev simplified rotationally invariant functional (FLL)

The Dudarev formulation (`form="dudarev"`) is parameterized by a single effective
interaction:

$$
U_\mathrm{eff} = U - J.
$$

The Hubbard energy and effective potential operator are:

$$
E_U = \frac{U_\mathrm{eff}}{2} \sum_\sigma \mathrm{Tr}\left[ n^\sigma \left( \mathbf{I} - n^\sigma \right) \right] = \frac{U_\mathrm{eff}}{2} \sum_\sigma \sum_{m} \left( n^\sigma_{mm} - \sum_{m'} n^\sigma_{mm'} n^\sigma_{m'm} \right),
$$

$$
V^\sigma_{mm'} = \frac{\partial E_U}{\partial n^\sigma_{m'm}} = U_\mathrm{eff} \left( \frac{1}{2} \delta_{mm'} - n^\sigma_{mm'} \right).
$$

$E_U$ splits into an on-site Coulomb term and the fully localized limit (FLL) double-counting
subtraction:

$$
E_\mathrm{dc} = \frac{U}{2} N(N - 1) - \frac{J}{2} \sum_\sigma N_\sigma(N_\sigma - 1).
$$

The operator $V^\sigma$ acts on the Kohn–Sham Hamiltonian through the shell projectors:

$$
H^\sigma \leftarrow H^\sigma + C \left( W V^\sigma W^T \right) C^\dagger.
$$

Nearly filled orbitals ($n \approx 1$) shift downward in energy by approximately $-U_\mathrm{eff}/2$,
while nearly empty orbitals ($n \approx 0$) shift upward by $+U_\mathrm{eff}/2$, opening the
band gap. The Hellmann–Feynman derivative with respect to $U_\mathrm{eff}$ is:

$$
\frac{dE_U}{dU_\mathrm{eff}} = \frac{1}{2} \sum_\sigma \mathrm{Tr}\left[ n^\sigma \left( \mathbf{I} - n^\sigma \right) \right].
$$

### 2. Liechtenstein form: rotationally invariant with Slater integrals

The Liechtenstein formulation (`form="liechtenstein"`) accounts for the full angular
structure of the screened Coulomb interaction via Slater integrals $F^k$, distinguishing the
direct Coulomb repulsion $U = F^0$ from the exchange parameter $J$:

$$
v_{abcd} = \left\langle ab \left| \frac{1}{|\mathbf{r}_1 - \mathbf{r}_2|} \right| cd \right\rangle = \sum_{k=0,2,\dots,2l} F^k a_k(a,b,c,d),
$$

$$
a_k(a,b,c,d) = \frac{4\pi}{2k+1} \sum_{q=-k}^k G(k, q; l, m_a; l, m_c) \, G(k, q; l, m_d; l, m_b),
$$

where $G$ are real/complex Gaunt coefficients computed by `math::angular::gaunt`.

The on-site interaction energy and effective potential are:

$$
E_\mathrm{Hub} = \frac{1}{2} \sum_{abcd} v_{abcd} \left( n_{ca} n_{db} - \sum_\sigma n_{da}^\sigma n_{cb}^\sigma \right), \qquad E_U = E_\mathrm{Hub} - E_\mathrm{dc},
$$

$$
V^\sigma_{ab} = \sum_{cd} \left( v_{acbd} n_{dc} - v_{acdb} n^\sigma_{dc} \right) - \delta_{ab} \left[ U\left(N - \tfrac12\right) - J\left(N_\sigma - \tfrac12\right) \right],
$$

with $N = \sum_\sigma N_\sigma$ and $N_\sigma = \mathrm{Tr}[n^\sigma]$.

The exchange coupling $J$ is consistent with the FLL double counting:

$$
J = \frac{1}{p(p - 1)} \sum_{k \ge 2} F^k S_k, \qquad S_k = \sum_{ab} a_k(a,b,b,a).
$$

For $s$ shells ($p = 1$), only $F^0 = U$ enters. For $p$ shells ($p = 3$), $J = F^2 / 5$ ($F^2 = 5J$).
For $d$ shells ($p = 5$), $J = \frac{F^2 + F^4}{14}$. The default Slater integral ratio is
$F^4/F^2 = 5/8 \approx 0.625$. For $f$ shells ($p = 7$), $J = \frac{2}{45}F^2 + \frac{1}{33}F^4 + \frac{50}{1287}F^6$,
with hydrogenic defaults $F^4/F^2 = 451/675$ and $F^6/F^2 = 1001/2025$. These ratios can be
overridden via the optional keys `"f4_f2"` and `"f6_f2"`, or all $F^k$ can be passed directly
as `"F0"`, `"F2"`, `"F4"`, `"F6"` (in eV).

### 2b. Around Mean Field (AMF) double counting

The Around Mean Field formulation (`form="amf"`) uses the same rotationally invariant
Slater-Condon on-site interaction $E_\mathrm{Hub}[n]$ as `form="liechtenstein"`, paired with
the Around Mean Field double counting of Czyżyk and Sawatzky (1994). For a shell of width
$p = 2l + 1$:

$$
E_\mathrm{dc}^\mathrm{AMF} = \frac{1}{2} U N^2 - \frac{U + 2l J}{2(2l+1)} \sum_\sigma N_\sigma^2, \qquad
V_\mathrm{dc}^{\mathrm{AMF},\sigma} = \left( U N - \frac{U + 2l J}{2l+1} N_\sigma \right) \mathbf{I}_p,
$$

and in the noncollinear spinor representation with total occupation $N = \mathrm{Tr}\,n$ and
spin vector $\mathbf{m} = \mathrm{Tr}(\boldsymbol{\sigma} n)$:

$$
E_\mathrm{dc}^\mathrm{AMF}(N, \mathbf{m}) = \frac{1}{2} U N^2 - \frac{U + 2l J}{4(2l+1)} \left( N^2 + |\mathbf{m}|^2 \right),
$$

$$
V_\mathrm{dc}^\mathrm{AMF} = \left( U - \frac{U + 2l J}{2(2l+1)} \right) N \mathbf{I}_{2p} - \frac{U + 2l J}{2(2l+1)} (\mathbf{m} \cdot \boldsymbol{\sigma}) \otimes \mathbf{I}_p.
$$

For any uniform shell occupation $n^\sigma = \bar{n}_\sigma \mathbf{I}_p$ (or
$n = (\bar{n}_0 \mathbf{I}_2 + \bar{\mathbf{m}} \cdot \boldsymbol{\sigma}) \otimes \mathbf{I}_p$),
the correction vanishes identically ($E_U^\mathrm{AMF} = 0$, $V_U^\mathrm{AMF} = 0$).

### 3. Noncollinear spinor DFT+U functional

For two-component spinors with spin-orbit coupling or noncollinear moments, the occupation matrix is a
full $2p \times 2p$ complex Hermitian matrix over spin and orbital indices:

$$
n_{(a s), (b s')} = \sum_{\mathbf{k}} f_{\mathbf{k}} \, c_{a s}^{\mathbf{k}} \left(c_{b s'}^{\mathbf{k}}\right)^*, \qquad s, s' \in \{\uparrow, \downarrow\}, \quad a, b \in [-l, l].
$$

The rotationally invariant functional evaluates the trace over the combined spin-orbital space:

$$
E_U = \frac{U_\mathrm{eff}}{2} \mathrm{Tr}_{2p}\left[ n - n^2 \right], \qquad V = U_\mathrm{eff} \left( \frac{1}{2}\mathbf{I}_{2p} - n \right).
$$

On time-reversal-invariant meshes, the time-reversal completion:

$$
\Theta |m \uparrow\rangle = (-1)^m |-m \downarrow\rangle, \qquad \Theta |m \downarrow\rangle = -(-1)^m |-m \uparrow\rangle,
$$

enforces Kramers pairing and preserves exact orbital ordering.

(dft-u-response)=
### 4. First-principles linear response: Cococcioni–de Gironcoli

Rather than empirical tuning, the Hubbard $U$ parameter can be determined from first principles
via constrained density-functional perturbation theory. A localized potential shift $\alpha_J$
perturbs shell $J$:

$$
H \leftarrow H + \alpha_J P_J, \qquad P_J = \sum_{m} |p_{Jm}\rangle \langle p_{Jm}|.
$$

The non-interacting (bare) susceptibility $\chi^0$ and interacting susceptibility $\chi$ measure
the response of the shell occupations $N_I = \mathrm{Tr}[n_I]$:

$$
\chi^0_{IJ} = \left. \frac{dN_I}{d\alpha_J} \right|_\mathrm{bare}, \qquad \chi_{IJ} = \left. \frac{dN_I}{d\alpha_J} \right|_\mathrm{scf}.
$$

The bare susceptibility $\chi^0$ is computed directly as a sum over ground-state Kohn–Sham
eigenpairs with a chemical potential shift term for metals:

$$
\chi^0_{IJ} = \sum_{\mathbf{k}} w_{\mathbf{k}} g \sum_{nm} \frac{f_n - f_m}{\varepsilon_n - \varepsilon_m} M_I(n, m) M_J(m, n) - \frac{\left(\sum f' M_I\right)\left(\sum f' M_J\right)}{\sum f'}.
$$

Inverting the full multi-site susceptibility matrices yields the screened on-site interaction:

$$
\mathbf{U} = \left(\boldsymbol{\chi}^0\right)^{-1} - \boldsymbol{\chi}^{-1}.
$$

In Mandacaru, this response can be invoked on a converged calculator via:

```python
resp = calc.hubbard_response(alphas=(0.05, 0.1))
hubbard_u_dict = resp.hubbard_u(form="dudarev")
```

The resulting parameters can then be supplied directly into subsequent SCF runs.

## Exposed properties

On the calculator result (`calc.result`):

| Property | Type | Description |
| --- | --- | --- |
| `hubbard_energy` | `float` or `None` | Total $E_U$ in eV (already included inside `get_potential_energy()`); `None` without `hubbard_u` |
| `hubbard` | `list[dict]` or `None` | List of per-shell occupation dictionaries, or `None` |

Each per-shell dictionary in `result.hubbard` contains:
* `"atom"`: integer atom index in the geometry.
* `"symbol"`: element chemical symbol.
* `"l"`: shell angular momentum (`"s"`, `"p"`, `"d"`, or `"f"`).
* `"U"`: applied on-site $U$ in eV.
* `"J"`: applied on-site $J$ in eV.
* `"energy"`: shell contribution to $E_U$ in eV.
* `"trace"`: occupation count $\mathrm{Tr}[n^\sigma]$ for each spin channel.
* `"n"`: occupation matrix array of shape `(spins, 2l+1, 2l+1)`, complex Hermitian, ordered $m = -l, \dots, +l$.
* `"sphere_fraction"`: `float` or `None` — fraction of the PAW reference partial wave's norm inside the augmentation sphere $r_c$. When an active shell has `sphere_fraction < 0.70` (for example `lda-fr` Ni $3d$ at `0.638` or `lda-sr` Gd $4f$ at `0.458`), a `RuntimeWarning` is emitted naming the element, shell, and fraction.

```python
result = atoms.calc.result
print(f"E_U = {result.hubbard_energy:.6f} eV")

for shell in result.hubbard:
    atom_idx = shell["atom"]
    sym = shell["symbol"]
    trace = shell["trace"]
    print(f"Atom {atom_idx} ({sym}): Tr(n_up) = {trace[0]:.4f}, Tr(n_dn) = {trace[1]:.4f}")
    
    # Extract eigenvalues of the occupation matrix:
    import numpy as np
    eigenvalues_up = np.linalg.eigvalsh(shell["n"][0])
    print(f"  Majority d eigenvalues: {np.round(eigenvalues_up, 4)}")
```

The local magnetic moment of the correlated shell follows directly from the occupation trace:
$m_d = \mathrm{Tr}[n^\uparrow] - \mathrm{Tr}[n^\downarrow]$.

## A saved crystal owns its correction

`save_crystal="path.json"` saves the complete DFT+U specification (form, shells, projector indices,
weights, and seed moments) inside the snapshot. When restarting with `load_crystal="path.json"`:
* Omit `hubbard_u`: the file's stored correction applies automatically.
* If passing `hubbard_u`: it must agree exactly with the file's settings; any disagreement
  raises `ValueError("disagrees with the crystal file")`.

## The run log

Calculations run with `txt=` record DFT+U details in the `[SCF SUMMARY]` block:

```text
    hubbard_energy_eV: 4.2560147802
    hubbard_Ni_d: U 6.000000 eV, J 0.000000 eV, U_eff 6.000000 eV
```

When linear response is run, response matrices and condition diagnostics are reported in
`[HUBBARD RESPONSE]`.

(dft-u-symmetry)=
## Symmetry-reduced $k$ meshes

With `symmetry=True` the Monkhorst–Pack mesh of a nonmagnetic crystal is reduced to the irreducible
wedge by the space-group operations that keep the crystal and the mesh, and by time reversal.
The wedge visits one $\mathbf{k}$-point of every star, so the sum
$R = \sum_\mathbf{k} w_\mathbf{k}\, C^\dagger D_\mathbf{k} C$ is only a part of the full-mesh one, and the density
and the channel moments are completed over the operations by the SCF. The occupation matrices are completed the
same way, so that $n$ is symmetric exactly when the density is. For an operation $g$ with the rotation $R_g$ that
sends atom $a$ to atom $g(a)$,

$$
n^{a} \leftarrow \frac{1}{|G|} \sum_{g} T_g \, n^{g(a)} \, T_g^\dagger,
\qquad Y_{lm}(R_g \mathbf{u}) = \sum_{m'} Y_{lm'}(\mathbf{u})\, T_g[m', m],
$$

per spin channel, in the complex-harmonic basis of the projectors. The rotation tables, the atom maps and the
operations are those of the space-group search; nothing is recomputed for $U$. On a mesh that is not closed
under $\mathbf{k} \to -\mathbf{k}$ (an odd mesh, or any mesh reduced by operations) time reversal is applied too,
$n_{mm'} \leftarrow \tfrac12 [\, n_{mm'} + (-1)^{m+m'} n^*_{-m,-m'}]$. The completion is applied at one place, so the SCF,
the reported occupations, the energy, the operators of the forces and the stress, and the response all see it.

Time reversal matters for crystals without an inversion center. With inversion every $n_\mathbf{k}$ is already
time-reversal invariant; a halved mesh of a crystal without it gives wrong occupations when the completion is
left out (three Ni atoms around a threefold axis, a $3\times3\times3$ mesh halved to 14 of 27 points: $|\Delta n| = 9\times10^{-3}$,
$|\Delta E| = 1.8$ meV, against $10^{-12}$ with it).

The reference of every check is the same crystal on the whole mesh, listed point by point with
no operation and no completion:

| Crystal (basis SZ, LDA, $U = 4$ to $6$ eV) | $k$-points, wedge and whole | $\max\lvert\Delta n\rvert$ | $\lvert\Delta E\rvert$ |
| --- | --- | --- | --- |
| three Ni around a threefold axis (a cyclic permutation of the Hubbard atoms), $2\times2\times2$ | 4 and 8 | $1.9\times10^{-12}$ | $5\times10^{-11}$ eV |
| the same, $3\times3\times3$ halved by time reversal only | 14 and 27 | $1.1\times10^{-12}$ | $4\times10^{-11}$ eV |
| hcp Ni (the screw axis swaps the two Hubbard atoms), $3\times3\times2$ | 6 and 18 | $2.4\times10^{-11}$ | $4\times10^{-11}$ eV |
| a cell with no symmetry, $2\times2\times2$ | 8 and 8 | $1.5\times10^{-13}$ | $3\times10^{-11}$ eV |
| fcc Ni, $3\times3\times3$ (Dudarev; spin-polarized; Liechtenstein) | 4 and 27 | $3.4\times10^{-8}$, $1.2\times10^{-8}$, $1.7\times10^{-8}$ | $5.7\times10^{-7}$ eV |
| rocksalt NiO, $3\times3\times3$ | 4 and 27 | $8.0\times10^{-7}$ | $5.4\times10^{-6}$ eV |

The cubic rows sit above $10^{-10}$ because of the discretization, not of the completion: the product quadratures of the
projector spheres and of the short-range local spheres are exactly invariant under rotations about $z$ and under mirrors
(the hexagonal and trigonal rows) but not under the cubic operations that mix the axes, so the two builds differ already
without $U$ ($5.95\times10^{-7}$ eV for fcc Ni on the same mesh). The floor is larger in the derivatives: in the
four-atom NiO cell ($2\times2\times2$) the forces differ by $8.4\times10^{-4}$ eV/Å (largest force 0.59 eV/Å) and the
stress by $1.2\times10^{-3}$ eV/Å³, with or without moments or $U$. The reduced-mesh result is the exactly symmetric
one: the threefold average of the whole-mesh force equals it to $1.3\times10^{-5}$ eV/Å.

**Magnetic crystals.** A collinear moment pattern (`set_initial_magnetic_moments`) keeps the operations that map every atom
onto an atom of the same element and the same initial moment, so the density of each spin channel is completed channel by
channel with the same operations; an operation that would send a moment to its opposite (the swap of the two Ni atoms of a
type-II antiferromagnet) would also flip the spin channels, and a +U run does not keep it, because its shell occupations are
not averaged with the exchange of the channels (a plain DFT run keeps it, with that exchange: [the `symmetry` option](../reference/options.md)).
In the four-atom NiO cell the moments reduce the
group from 24 to 12 operations (6 once an oxygen atom is moved along [111]); the 2x2x2 mesh goes from 8 to 4 points. With `symmetry=False` a magnetic crystal keeps the whole mesh.
Measured against the whole mesh: three Ni with parallel moments, plain DFT, energy
$2\times10^{-10}$ eV and magnetization $3\times10^{-10}\,\mu_B$; with one moment flipped (12 operations become 4), $+U$,
$|\Delta n| = 2\times10^{-12}$; ferromagnetic fcc Ni, $+U$, $5\times10^{-7}$ eV (the cubic floor); NiO type II,
$+U$, $3\times10^{-5}$ eV and the shell moments to $8\times10^{-8}$.

**Linear response.** The response shifts the potential of one shell. The shift of an atom that every kept operation
fixes is symmetric, so the wedge gives the response of the whole mesh (rocksalt NiO, $2\times2\times2$, 3 of 8 points: $U = 10.746474$ eV
on both). The shift of an atom an operation moves breaks the symmetry, and `hubbard_response` raises, naming
`symmetry=False`, rather than smear the shift over the star.

(dft-u-forces)=
## Forces and stresses

Crystal forces and stress are analytic for a semilocal DFT+U crystal, collinear or spinor, and for a collinear crystal on
the screened hybrid `hse06` (`get_forces()`, `get_stress()`), on the whole mesh and on a
[symmetry-reduced mesh](#dft-u-symmetry); a molecule has analytic forces
([Molecules](#dft-u-molecules), the screened hybrid included: [Molecules on the screened hybrid](#dft-u-hybrid))
and no stress. The +U energy depends on the state only
through the shell occupations, so with $O_s = W V_s W^T$ (the complete $V = V_\mathrm{Hub} - V_\mathrm{dc}$ of the
converged output density) the orbital-stationarity argument leaves one new term, the explicit dependence of the
basis–projector overlap $C(X) = \langle \chi_\mu | p_p \rangle$ at fixed density matrix:

$$
F_X^{(U)} = -\sum_{s, \mathbf{k}} w_{\mathbf{k}}\, 2 \mathrm{Re}\mathrm{Tr}\left[ D_{s\mathbf{k}} \, dC^X \, O_s \, C_{\mathbf{k}}^\dagger \right],
$$

and the strain derivative is the same contraction with $dC/d\varepsilon_{ab} = \sum_R e^{-i\mathbf{k}\cdot\mathbf{R}}\, G^a_R\, d_R^b$.
The term enters the projection terms of the engines, which the group average of a reduced mesh already symmetrizes. On three Ni atoms
around a threefold axis ($U = 3$ eV, 14 eV/Å radial forces) the reduced mesh agrees with the whole mesh to
$1.4\times10^{-10}$ eV/Å in the forces and $5\times10^{-11}$ eV/Å$^3$ in the stress. The term is the same for the
screened hybrid: the +U operator joins the projector terms, and the exchange terms are contracted independently
of it ([Crystals on the screened hybrid](#dft-u-hybrid-crystals) gives the gates). A spinor hybrid crystal has no
crystal forces or stress: the request raises `NotImplementedError` naming it, and there is no finite-difference
fallback.

(dft-u-retry)=
## An SCF that does not settle: the integer-occupation retry

A shell with a partly filled $d$ or $f$ set (an isolated Ni atom is the clear case) has a ring of nearly
degenerate orbital orderings of its holes, and the spherical start sits on a saddle between them. The
`hubbard_u` option starts each shell from that spherical seed, $n^\sigma = \mathrm{clamp}\left[(N \pm m)/(2p),\, 0,\, 1\right]
\mathbf{I}$ ($N$ the shell's reference occupation in the dataset, $m$ the atom's initial magnetic moment, $p = 2l+1$,
$N/2p$ for a restricted run), and the SCF can run to `max_iterations` without converging.

When the **periodic** SCF ends unconverged from this seed, it is repeated from every integer diagonal occupation start
that the shell's electron counts allow, and the converged run of lowest free energy is kept in place of the unconverged
one. A run that converges is returned unchanged. The molecular SCF has no such retry. For the starts, $N$ is rounded to
the nearest integer (a dataset's reference occupation may be fractional, such as 3d$^{8.375}$ for Ni); a moment that
leaves a spin channel with a fractional count gives no start.

The retry runs only when all of these hold:

* the first run ended at `max_iterations` unconverged;
* at least one shell has $U - J \ne 0$;
* every shell starts from the moment seed that `hubbard_u` builds. A shell with an explicit seed (occupation matrices
  stored in a saved crystal file) is never retried;
* the run did not start from an earlier state. The perturbed SCFs of `hubbard_response` and of the Berry-phase
  perturbation start from the ground state and are never repeated.

**The starts.** Each spin channel of a shell holds $(N \pm m)/2$ electrons ($N/2$ restricted). The retry needs this count
to be a whole number $e$ (to $10^{-9}$) between 0 and $2l+1$ for every channel; otherwise there is no retry, whatever
$N$ is (for $N = 8$ and $m = 1$ the channels hold 4.5 and 3.5). A channel with $e = 0$ or $e = 2l+1$ is empty or full and
has nothing to choose. A channel with $0 < e < 2l+1$ gets one electron in each of $e$ of the $2l+1$ orbitals of the
$m$ basis and none in the rest, with a diagonal occupation matrix of ones and zeros. Channels of one element with
the same $l$ and the same $e$ share one choice of orbitals, so the sites of an ordered crystal start alike. One start
is run for every combination of choices, so the number of starts is the product of $\binom{2l+1}{e}$ over those
classes: an isolated Ni atom with $m = 2$ (a full majority channel and three electrons in the minority one) has ten, and
so does an ordered antiferromagnetic pair of Ni sites. Two classes of ten (a shell with 3 electrons in one channel and 2 in the other,
$10 \times 10 = 100$) exceed the limit of **64** starts, and then there is no retry. A start that breaks the symmetry
of the reduced $k$ mesh is left out ([Symmetry-reduced $k$ meshes](#dft-u-symmetry)).

**The result.** Each start is a full SCF with the same options, so a retry can cost up to one more SCF per start. If a
retry cannot fit the memory budget, the loop stops and keeps what it has. The run kept is the converged one of lowest free
energy, returned as it ran. If no start converges, the first, unconverged run is returned as it ran, and nothing is
substituted.

The run kept is the lowest converged state found among these starts. It need not be the ground state: the starts are
integer and diagonal in the $m$ basis, and each keeps the electron count of its channels, so a state of another
character is never visited, and a metastable state can be the lowest of the ones that converge. For an isolated Ni atom
at $U = 3$ eV the retry settles on the pattern with the two minority holes on $m = -1$ and $+1$.

(dft-u-refusals)=
## Supported features and refusal matrix

Every unsupported combination raises an explicit error; none silently runs a different calculation.

| Configuration / Request | Status / Behavior |
| --- | --- |
| Periodic crystal, collinear spin, semilocal functional (`lda`, `pbe`, `r2scan`), float64 | **Supported** (native Rust SCF, energies, band structures, DOS/PDOS, Wannier) |
| Periodic crystal with `symmetry=True` on a reduced $k$-mesh | **Supported** ([Symmetry-reduced $k$ meshes](#dft-u-symmetry)): the occupation matrices are completed over the kept operations and time reversal. A table the operations cannot complete (an atom's image carries no shell, or a different $U$, $J$ or weight), or an explicit seed that breaks the symmetry, raises `ValueError` naming `symmetry=False`. A collinear magnetic crystal keeps the operations that preserve its moment pattern ([below](#dft-u-symmetry)). |
| `hubbard_response` on a reduced $k$-mesh | Runs when every `hubbard_u` atom is fixed by every kept operation; raises `ValueError` ("... fixed by every kept operation ... use symmetry=False") when an operation moves one. |
| Periodic crystal with `xc="hse06"` (screened hybrid) | **Supported** for a collinear scalar crystal (unpolarized, spin-polarized or antiferromagnetic) on the whole $k$-mesh, its time-reversal half or a mesh the space group reduces: SCF, analytic forces and stress, also from a saved crystal ([Crystals on the screened hybrid](#dft-u-hybrid-crystals)). The energy is the hybrid's plus the +U energy of the hybrid's own density matrices. These raise `NotImplementedError`, naming the case: a spinor crystal (a spin-orbit dataset; open), `hubbard_response`, excited states, real time and Wannier or cRPA downfolding. |
| Molecule with `xc="hse06"` (screened hybrid) | **Supported** for collinear restricted and unrestricted states, both forms: SCF and analytic forces ([Molecules on the screened hybrid](#dft-u-hybrid)). |
| Molecule with `xc="hse06"`: a spinor state, `hubbard_response`, `get_excitations`, `excited_state=`, `get_real_time` | Raises `NotImplementedError` ("hubbard_u with the hybrid functional 'hse06' is not implemented for ..."), naming the request. |
| Single precision (`precision="float32"`) | **Supported** (orbital samples in `float32`; Hubbard shell matrices stay in `float64` internally). |
| Periodic crystal on a fully relativistic / spin-orbit dataset (`lda-fr`, `pbe-fr`) | **Supported** for `dudarev`, `liechtenstein`, and `amf` forms (SCF, analytic forces, and stress across `lda`, `pbe`, `pbe+rvv10`, `r2scan`, and `r2scan+rvv10`). Collinear moments start its noncollinear magnetization, and so does one moment vector per atom ([noncollinear moments](#noncollinear-moments)); no test combines `hubbard_u` with moment vectors, so that start is not gated. |
| Isolated molecule (`pbc=False`) | **Supported** for `method="dft"` on a PAW-LCAO basis ([Molecules](#dft-u-molecules)), both collinear and spinor (a spin-orbit dataset or noncollinear moments, both forms); its analytic forces include the +U term. |
| Molecule stress with `hubbard_u` | `get_stress()` raises `PropertyNotImplementedError`: stress is only available for periodic structures. |
| Excited-state forces (`excited_state=`) of a spinor molecule with `hubbard_u` | Raises `NotImplementedError`; the forces of a collinear +U molecule run. |
| Gaussian basis (`STO-3G` and the other recipes) or a per-element mapping | Raises `ValueError` ("hubbard_u needs a PAW-LCAO basis"). |
| Element not in system, or channel absent from dataset | Raises `ValueError` naming element and shell. |
| Shell with no occupied reference wave (e.g. Ba 5d, Au 5f in `lda-sr`) | Raises `ValueError` naming the element and channel. |
| Crystal forces or stress with `hubbard_u` | **Supported** for collinear and spinor semilocal crystals ([Forces and stresses](#dft-u-forces)). A DFT+U hybrid crystal has them wherever its collinear SCF runs ([Crystals on the screened hybrid](#dft-u-hybrid-crystals)); a spinor hybrid crystal raises `NotImplementedError` naming the case. |

## Example: NiO type-II antiferromagnet

`examples/dft/08_dft_nio_afm_hubbard_u.py` calculates rocksalt NiO (4-atom AFM-II unit cell,
$a = 4.17$ Å, LDA, PAW-LCAO SZ basis, $2 \times 2 \times 2$ $k$-mesh, 0.05 eV Fermi–Dirac smearing,
initial magnetic moments $+2.0$ and $-2.0$ on the Ni atoms):

```python
from ase.build import bulk
from mandacaru import Mandacaru

# Construct rocksalt NiO AFM-II cell
# (2 Ni atoms with opposite magnetic moments, 2 O atoms)
...
atoms.calc = Mandacaru(
    method="dft",
    xc="lda",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (2, 2, 2), "gamma": True},
    symmetry=False,
    spin=True,
    hubbard_u={"Ni": {"l": "d", "U": 6.0, "J": 0.0}},
)
energy = atoms.get_potential_energy()
```

Comparison between plain DFT ($U = 0$) and DFT+U ($U = 6$ eV):

| Observable | Plain LDA ($U = 0$) | LDA+U ($U = 6$ eV) |
| --- | --- | --- |
| Total energy | -10112.3922 eV | -10107.4683 eV |
| Kohn–Sham band gap | 0.597 eV | 2.229 eV |
| Hubbard energy ($E_U$) | 0.0000 eV | 4.2560 eV (2.1280 eV per Ni) |
| Ni 3d occupation trace ($\uparrow / \downarrow$) | 4.35 / 3.82 | 4.789 / 3.382 |
| Ni local $d$ magnetic moment | $0.53 \, \mu_B$ | $1.41 \, \mu_B$ |
| $n$ eigenvalues | 0.412 to 0.910 | 0.256 to 0.959 |

The on-site potential penalty pushes the occupied majority $e_g$ states down and empty minority
states up, opening the band gap by 1.63 eV and strongly localizing the magnetic moment on the
nickel sites.

## Scientific references

- Dudarev, S. L., Botton, G. A., Savrasov, S. Y., Humphreys, C. J., and Sutton, A. P.,
  *Electron-energy-loss spectra and the structural stability of nickel oxide: an LSDA+U study*,
  *Phys. Rev. B* **57**, 1505–1509 (1998),
  [doi:10.1103/PhysRevB.57.1505](https://doi.org/10.1103/PhysRevB.57.1505).
- Liechtenstein, A. I., Anisimov, V. I., and Zaanen, J.,
  *Density-functional theory and strong interactions: Orbital ordering in Mott-Hubbard insulators*,
  *Phys. Rev. B* **52**, R5467–R5470 (1995),
  [doi:10.1103/PhysRevB.52.R5467](https://doi.org/10.1103/PhysRevB.52.R5467).
- Czyżyk, M. T. and Sawatzky, G. A.,
  *Local-density functional and on-site correlations: The electronic structure of $\mathrm{La}_2\mathrm{CuO}_4$ and $\mathrm{LaCuO}_3$*,
  *Phys. Rev. B* **49**, 14211–14228 (1994),
  [doi:10.1103/PhysRevB.49.14211](https://doi.org/10.1103/PhysRevB.49.14211).
- Cococcioni, M. and de Gironcoli, S.,
  *Linear response approach to the calculation of the effective interaction parameters in the LDA+U method*,
  *Phys. Rev. B* **71**, 035105 (2005),
  [doi:10.1103/PhysRevB.71.035105](https://doi.org/10.1103/PhysRevB.71.035105).
- Anisimov, V. I., Zaanen, J., and Andersen, O. K.,
  *Band theory and Mott insulators: Hubbard U instead of Stoner I*,
  *Phys. Rev. B* **44**, 943–954 (1991),
  [doi:10.1103/PhysRevB.44.943](https://doi.org/10.1103/PhysRevB.44.943).
- Timrov, I., Marzari, N., and Cococcioni, M.,
  *Hubbard parameters from density-functional perturbation theory*,
  *Phys. Rev. B* **98**, 085127 (2018),
  [doi:10.1103/PhysRevB.98.085127](https://doi.org/10.1103/PhysRevB.98.085127).
