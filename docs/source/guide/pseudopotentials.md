(paw-lcao-basis)=
# PAW-LCAO bases

A projector augmented-wave (PAW) dataset replaces an atom's frozen core and the
singular $-Z/r$ potential by a smooth, valence-only problem, and a PAW-LCAO
basis is the dataset's own smooth pseudo-atomic orbitals. In Mandacaru the
family is a basis name, selected exactly like `"HAO"`:

```python
from mandacaru import Mandacaru

Mandacaru(method="rhf", basis="PAW-LCAO", grid_spacing=0.25)
Mandacaru(method="dft", xc="pbe",
          basis={"name": "PAW-LCAO", "size": "DZP"}, grid_spacing=0.2)
```

Two spellings are accepted, `"PAW-LCAO"` and `"UPAW-LCAO"`, written exactly so,
as a string or as the `name` of a dictionary. A per-element mapping of PAW-LCAO
bases is not available; mix families per element only among the all-electron
bases ([Basis sets](basis_sets.md)). PAW-LCAO is the recommended family and the
one to use for [forces and geometry optimization](forces_relaxation.md), because
the smooth valence orbitals are resolved on the real-space grid and an
all-electron core is not. `"UPAW-LCAO"` is the unitary variant, with no overlap
correction; it is optional and reads its own library, which currently has no
data of a format the reader takes (3 or 4; [the dataset libraries](#paw-lcao-libraries)).

The dataset gives the basis, the local potential, the projectors and the
compensation charges. Oxygen keeps its six valence electrons. The engine builds
the basis shells from the dataset (the confined, split-valence, polarization and
diffuse shells of the options below), samples the orbitals, and builds the
integrals, the augmentation and the SCF, all in Rust; Python validates the
options and hands the dataset and the basis recipe to it.

## What is supported

| | |
| --- | --- |
| Methods | `rhf`, `uhf`, `ghf`, `dft` (`lda`, `pbe`, `r2scan` and the screened hybrid `hse06`), and the variational methods (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`) |
| Frozen-core exchange (Hartree–Fock, screened hybrids, variational) | an empty core or any core of closed subshells whose `core_states` the dataset stores (`1s 2s 2p` for Si and Cu, closed `1s` for Li/Na) |
| Forces | RHF, UHF, GHF and Kohn–Sham, `hse06` included, with or without `diffuse` shells ([Forces](forces_relaxation.md), [diffuse shells](#forces-diffuse)); the variational methods on the spinor reference of a spin-orbit dataset ([the spinor force](#forces-variational-spinor)) |
| Spin-orbit datasets | a molecule on `lda-fr` or `pbe-fr` runs spinor Kohn–Sham with `method="dft"` (supporting `lda`, `pbe`, `pbe+rvv10`, `r2scan`, `hse06`, and analytic forces), spinor Hartree–Fock with `method="ghf"` (analytic forces) or the quantum methods (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`) on the spinor model of that `ghf` reference. A crystal on a spin-orbit dataset runs the same spinor Kohn–Sham, with one initial moment vector per atom, and its quantum methods run on the PAW-LCAO supercell ([crystals](bloch.md)) |
| Geometry | molecules; a crystal reads its own datasets through the periodic setup |

The following raise, or are not yet available ([open items](#not-yet-available)):
a Hartree–Fock or screened-hybrid (`hse06`) frozen core with a partially filled
subshell or missing/inconsistent `core_states` (`ValueError`, naming the element);
`rhf` or `uhf` on a molecule with a spin-orbit dataset, and DFT+U with the hybrid `hse06` there (`NotImplementedError`);
molecular stress; `precision="float32"` forces of the quantum methods (the
Hartree–Fock and Kohn–Sham forces take `float32`, see [Forces](forces_relaxation.md)).

The two families of one-center terms differ by method (see
[the PAW-LCAO formulation note](../development/paw_formulation.md) for equations
and audits). **Kohn–Sham** uses the Blöchl frozen-augmentation scheme linearized
around the reference atom's density matrix $D^0$ (`ks_difference` plus
full nonlinear compensation multipoles) and adds the exact one-center Hartree
and (LDA and GGA) exchange–correlation remainders beyond the linear term in a
crystal (a molecule's Kohn–Sham state keeps both linear); a meta-GGA, a hybrid
or a functional with nonlocal correlation keeps the linear
exchange–correlation, and the crystal result names it (`sphere_linearization`); a magnetic spinor crystal (no
time reversal) evaluates the exact noncollinear exchange–correlation remainder on the four Pauli channels of each
sphere, while **Hartree–Fock and variational
quantum methods** evaluate the exact one-center Coulomb tensor $\Delta W$ and
exact core–valence exchange from `core_states` inside each augmentation sphere
(keeping the one-center XC offset frozen at $D^0$). When `nlcc` is active, the
grid XC terms evaluate on $\tilde{n} + \tilde{n}_c$ (`smooth_core`) to match
the one-center subtraction.

(paw-lcao-options)=
## Options

The basis dictionary accepts these keys; any other key, or an all-electron
option such as `tier`, is refused before an integral is computed.

| Key | Default | Meaning |
| --- | --- | --- |
| `size` | `"DZP"` | Multiple-zeta and polarization hierarchy, same names as [the NAO sizes](#basis-sizes) |
| `zeta_split` | `"first_zeta"` | Split-valence scheme ([owner](#basis-zeta-split)) |
| `energy_shift` | `0.02` (eV) | Confinement of the first zeta; `None`, `False` or `0` keeps the free-atom orbital |
| `confinement_potential` | `(12.0, 0.6)` | Amplitude (Hartree) and inner radius (fraction of the cutoff) of the smooth confining potential |
| `polarization_method` | `"gaussian"` when confined, else `"orbital"`; an element whose occupied valence is `s` only and whose confined `s` orbital is at most 12.6 Bohr (Li, Be, Na, Mg, Ca, Sr, Ba) also gets the `"gaussian_and_orbital"` zeta | Polarization shell: a quasi-Gaussian, the raised outermost orbital, or `"gaussian_and_orbital"` (the Gaussian shells plus one `r R_outer` zeta of the same `l`); written explicitly, it applies to every element |
| `semicore_zetas` | `2` | Zetas of each semicore state (the 3s and 3p of Cu); elements whose dataset has no semicore shell are unaffected. The second, split zeta lowers the energy most at short distances (a pressure effect in crystals of 3d, 4d and 5d metals). `semicore_zetas=1` with `energy_shift=0.1` is the earlier default (the convention of external LCAO comparisons). An integer of at least 1, or a per-element mapping |
| `diffuse` | off | [Diffuse shells](#paw-lcao-diffuse) |
| `filter_cutoff` | `"default"` | Fourier filter of the radial functions: the Nyquist cutoff of the default grid (940 eV), capped by the grid in use |
| `projector_basis` | `"raw"` | `"raw"` or `"dual"` projector set; the energies are identical, only the resolution report differs |
| `paw_dataset` | the functional's set | Dataset folder inside the library ([below](#paw-lcao-libraries)) |

**Size sets the accuracy of a structure.** A bond length or lattice constant converges slowly from above with
the basis, and `"DZP"` is not converged: at `grid_spacing=0.2` (PBE, shipped `pbe-sr` set) the CO bond is 1.1585,
1.1417 and 1.1400 Angstrom with `"DZP"`, `"TZ2P"` and `"QZ2P"` (all-electron PBE 1.136), H2 is 0.774, 0.761 and
0.752 (0.750), HF is 0.932 at `"TZ2P"` (0.932), and fcc Al is 4.081 and 4.061 Angstrom at `"DZP"` and `"TZ2P"`
(all-electron PBE 4.054). A second polarization shell and a third zeta both matter (`"TZP"` stops at 1.1513 for CO).
Use `"TZ2P"` for geometries and lattice constants; `"DZP"` is for screening. A hard bond-length limit is a basis
question before it is an engine one.

`energy_shift` is in eV, like the NAO option of the same name, but its default
differs: a plain `basis="PAW-LCAO"` is a confined basis (0.02 eV), while the NAO
default is 0.03 eV. The confined orbital is the lowest solution of the dataset's
own radial problem with a smooth confining potential added; its cutoff radius is
the one at which the eigenvalue lies `energy_shift` above the free one. The
projectors, couplings and local potential still come from the dataset. The extra
zetas and the polarization shell are split from the confined orbital, so a whole
atom shares its range.

`filter_cutoff` removes from each radial function the wave-vectors the grid
cannot represent, which would otherwise alias and make the energy depend on where
a nucleus sits between nodes. `"default"` is the Nyquist cutoff of the default
`grid_spacing` (0.2 Å, 940 eV), so a finer grid keeps the same basis and a coarser
grid caps it at its own Nyquist cutoff (the `[BASIS]` block says so, and a grid more
than 10 % coarser than the default warns); `"auto"` (or `True`) ties the cutoff to
the grid spacing of the grid in use, a positive number is a kinetic-energy cutoff in
eV, and `False` keeps the raw basis. Filtering changes the basis, so it changes the numbers; compare
against `False` when you need the unfiltered result. Keep it on for forces,
relaxations and dynamics: the unfiltered basis has a net-force egg-box about 100
times larger, and the measured size and the `grid_spacing` to use are in
[the egg-box of a PAW-LCAO force](#forces-eggbox).

**The default filter does not follow a finer grid; the automatic one does.** The default cutoff is fixed at the
Nyquist cutoff of the default grid (owner decision 2026-12-20), so at the default `grid_spacing` and finer the
basis, and with it the energy, the force and the crystal stress surface, does not change with the grid. Where the
grid is coarser, the cutoff is capped at the grid's own Nyquist cutoff and the basis follows the grid again: the
analytic crystal stress then omits that change of the basis and warns (fcc Cu on a 12^3 grid: the finite
difference of the free energy has the opposite sign). The measurements below are with `filter_cutoff="auto"`.
Its cutoff is the Nyquist wave-vector of
the grid, so refining `grid_spacing` also enlarges the basis, and the energy keeps falling with
every refinement when the dataset has partial waves with kinetic energy above that wave-vector (a
hard dataset). That is a larger basis, not a grid error: the
plane-wave route of the same dataset falls with its cutoff the same way. Measured with the shipped
N set, DZP, PBE, N2 at 1.128 Å in a 9.6 x 10.8 x 12.0 Å box, the binding energy at `grid_spacing`
0.2, 0.15 and 0.1 Å is 10.047, 10.001 and 9.926 eV with the automatic filter (cutoffs 940, 1671 and
3760 eV), 10.043 and 10.041 eV at 0.15 and 0.1 Å with the default (fixed 940 eV; same box in 8.7 Å: 10.040,
10.043, 10.041), and 10.098, 10.095 and 10.093 eV with `filter_cutoff=700` on the same three grids. To
converge the grid alone, pin `filter_cutoff` in eV (every orbital then holds the same plane waves,
and the energy is flat in the grid to a few meV); to converge the basis, refine both.

For a crystal, the automatic cutoff (and the default's cap) and the Gaussian width of the local-potential split are
taken from the grid step of the first cell a calculator sees at a given grid count, and held for
every later cell of that calculator with the same count and species. An equation-of-state scan
or a cell relaxation at a fixed number of grid nodes therefore keeps one basis along the curve,
and its energy minimum is its stress zero. Before this, the cutoff followed the step of each
cell, and the E(V) minimum of the semicore crystals Cu, GaAs and MgO came out 0.10, 0.21 and
0.07 A short at `grid_spacing=0.2` (Angstrom). A new calculator, or a new grid count, derives
its own values. A number given as `filter_cutoff` is never replaced. The cutoff still sets the
basis: at `grid_spacing=0.2`, Cu moves 0.03 A between the cutoffs of two cells of one scan, so
give the spacing the dataset's own quality report names (0.12 A for Cu) or pin the cutoff.

(paw-lcao-diffuse)=
## Diffuse functions

No `energy_shift` makes a PAW-LCAO basis diffuse: the first zeta is at most the
free atom's orbital. An anion, a weak complex or a response property needs the
density further out. `diffuse` adds quasi-Gaussian shells and leaves the ordinary
basis unchanged:

```python
basis = {"name": "PAW-LCAO", "size": "DZP", "diffuse": True}
```

`True` adds one shell for every angular momentum of the atom's ordinary basis,
up to d; an integer is that many shells per channel; a dictionary sets any of

| Key | Meaning | Default |
| --- | --- | --- |
| `shells` | `"present"`, a string of letters such as `"sp"`, or a list | `"present"` |
| `count` | shells per channel | 1 |
| `rms_ratio` | rms radius of the first shell over the free-atom valence rms radius | 2.5 |
| `ratio` | factor between successive rms radii when `count > 1` | $\sqrt{3.5}$ |
| `rms_radius` | rms radius of the first shell in Å, instead of `rms_ratio` | none |
| `cutoff_norm` | squared norm of the Gaussian tail beyond the support | $10^{-4}$ |

A `{symbol: spec}` mapping, with an optional `"*"` default, gives elements
different recipes; an element that does not write `diffuse` gets none. Each shell
is Fourier-filtered and Gram–Schmidt orthogonalized on its atom against that
atom's functions of the same angular momentum, and dropped if almost nothing
remains.

Each diffuse function is one more spatial orbital, so two more qubits for a
quantum method; the cost is paid before any active space and is not reduced by
it. The cell must hold the shells: a shell cut by the box is a different
function, and the energy is wrong rather than merely unconverged. Allow several
ångström of vacuum more than for the ordinary basis, and the most for
lithium.

The calculator checks it. After the integrals are built it samples every diffuse
function on the real-space grid, and a function that keeps less than
$1 - 10^{-4}$ of its radial norm on the grid counts as cut. Any cut function
issues a `RuntimeWarning` that begins "the cell cuts", gives how many were cut
and names the worst (the fraction of its norm that the grid keeps, its function
index and its atom); the calculation then goes on, so enlarge the vacuum until
the warning is gone. A force warns in the same words, on a first request that
builds the basis and on one made after the energy at the same geometry; the force
of a cut box is the derivative of the energy of that box, and a relaxation there
follows a quantity that depends on the cell ([forces with diffuse
shells](#forces-diffuse)). The check is also in the run log: the `[BASIS]` block of a
molecule with diffuse shells (`"PAW-LCAO"` or `"UPAW-LCAO"`) lists every shell and, for each atom, the largest
accepted cutoff radius against the distance from the atom to the nearest face of
the cell ([the diffuse tables of `[BASIS]`](#run-log-basis-diffuse)). A basis
without diffuse shells is not checked, and the check covers only the shells the
`diffuse` option adds.

Diffuse functions are among the lowest virtual orbitals, so a truncation ranked
by orbital energy would fill the register with them. An `active_space` that
ranks by `"energy"` (the default) and keeps fewer virtual orbitals than the basis
has raises `ValueError`, naming the number of diffuse functions and the virtual
orbitals kept. Rank by MP2 instead (`"method": "mp2"`, [active
spaces](active_space.md)), or keep every virtual orbital. An MP2 active space
whose cut falls inside a nearly degenerate block of natural orbitals, which a
diffuse basis makes common, runs for the energy and is refused for a force
([the cut](#forces-near-cut)). The analytic force of a molecule with diffuse
shells is documented in [forces with diffuse shells](#forces-diffuse), and
`examples/diffuse/02_hydroxide_relaxation.py` relaxes OH⁻ with it and checks
the length against an energy scan. A periodic geometry with `diffuse` is refused.

(paw-lcao-libraries)=
## The dataset libraries

The datasets live in the `mandacaru-paw` repository, one folder per set, and
`MANDACARU_PAW_PATH` names the checkout (see [Installation](../installation.md)).
An optional `mandacaru-upaw` checkout serves `"UPAW-LCAO"` through
`MANDACARU_UPAW_PATH`, set with `mandacaru-paw --set-upaw DIR`. That library
currently has no data of a format the reader takes, 3 or 4 ([below](#paw-lcao-format-versions)).
Where it has no file for an element, whether the variable is unset or its folder lacks
the file, `"UPAW-LCAO"` generates that element's dataset on demand: a `RuntimeWarning`
says so, it takes a few seconds per element, and the dataset is cached for the
process. A `paw_dataset=` folder that lacks the element raises `FileNotFoundError`
instead.

| Folder | Set |
| --- | --- |
| `lda-sr/` | scalar-relativistic LDA, the default |
| `pbe-sr/` | scalar-relativistic PBE, read by default for `method="dft"` with PBE, HSE06 or r²SCAN |
| `lda-fr/`, `pbe-fr/` | LDA and PBE with the spin-orbit term |

r²SCAN has no set of its own. It reads `pbe-sr/` (or `pbe-fr/` with the spin-orbit term),
and the engine evaluates the one-center (sphere) exchange-correlation of those PBE files with
r²SCAN: the all-electron and smooth sphere energies and potentials, the kinetic-energy-density
term of the linearized sphere operator, and the one-center constant, built from the stored
partial waves, the stored cores and `smooth_core_tau`. The grid part and the spheres are then the
same functional, in molecules and crystals, unpolarized, spin-polarized and spinor, in float64 and
float32, for energies, forces and stress. It is how an r²SCAN calculation reads a PBE file; there
is no option for it, and every other functional reads the files as they are. The change is large
for a total energy and small for a difference: carbon monoxide at `grid_spacing=0.25` lies
39 meV lower with r²SCAN spheres than with the file's PBE ones. On `pbe-fr` only the scalar
channel coupling is re-evaluated; the spin-orbit radial coupling of the file stays as stored, and
so do the one-center exchange-correlation of GW and BSE and the one-center kernel of TDDFT.

A calculation reads the set of its functional unless the calculator names another
folder with `paw_dataset=`, the name of one folder inside the checkout, not a
path:

```python
Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "DZP"},
          paw_dataset="lda-sr")
```

Running a Kohn–Sham functional on the other functional's set works but warns
about the mismatch. `paw_dataset=` with a basis that reads no
library is refused. A missing folder or an unset variable raises
`LibraryPathError`, naming the `mandacaru-paw --set` command that fixes it. The spin-orbit sets serve two-component (spinor) calculations: Kohn–Sham on a
crystal or molecule (`method="dft"`), as well as molecular `ghf`, the quantum
methods (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`) on a molecule or a crystal's supercell,
`subspace-adapt-vqe` on a molecule,
and, for a crystal, one initial moment vector per atom; `rhf` and `uhf` on a
molecule raise (above). The next section says what the quantum methods do there.

(spinor-quantum-model)=
### Quantum methods on a spin-orbit dataset

On `lda-fr` or `pbe-fr` the mean field is generalized Hartree–Fock: `2m` complex
spinors whose spin is not a good quantum number, so the model that the quantum
methods build from it conserves the electron count and not the alpha and beta counts
separately. Everything that follows is a consequence of that.

```python
Mandacaru(method="adapt-vqe",                    # also "vqe", "vasqa", "valsqa", "subspace-adapt-vqe"
          basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"},
          grid_spacing=0.35)                     # HBr: 10 qubits, 8 electrons
```

- **The pool.** Left out, `pool=` on a spinor model is `"spin-orbit-generalized"` for the
  growing ADAPT methods (`adapt-vqe`, `subspace-adapt-vqe`) and `"spin-orbit"` for every
  other quantum method, as `ceo` and `fermionic` are on a collinear model, and the run log's
  `pool:` line says so. `spin-orbit` holds the spin-orbit-mixing excitations of the reference
  (occupied to empty spinors); `spin-orbit-generalized` holds them over every spinor pair
  (singles) and every set of four spinors in its three pairings (doubles), whatever the
  reference fills. The pools that keep the spin of an excitation, `fermionic`, `singlet`,
  `qeb`, `ceo` and `ceo-ovp`, raise `NotImplementedError` naming `spin-orbit`, `spin-orbit-generalized`
  and `qubit`, because they cannot reach the ground state: on HBr the CEO pool stops 5.0e-4
  Ha above it. The sector is the total electron number unless `sector=` says otherwise.
  `pool="qubit"` and `ansatz="hva"` on a spinor model have no test.
- **What reaches the exact ground state.** On that HBr model `vqe` and `adapt-vqe` match the
  exact level of the same operator to 1e-6 Ha; `vasqa` and `valsqa` to 3e-6 Ha at
  `max_steps=600` and `max_length=24` (`valsqa` with no trained proposal model is `vasqa`).
- **Excited states.** `subspace-adapt-vqe` runs on its default `spin-orbit-generalized`
  pool, from references that are determinants of the total-number sector: on that HBr model
  it reaches the exact ground level and the exact excited Kramers pair (two degenerate
  levels) to 2.5e-11 Ha.
- **What raises.** `subspace-vqe`, `subspace-vasqa` and `subspace-valsqa` with their default
  pool raise `NotImplementedError` naming `spin-orbit-generalized`: one ansatz grows over
  several references, and the excitations of the first reference stop 2.7e-3 Ha above the
  exact excited levels; with `pool="spin-orbit-generalized"` they are allowed. Also
  `mapping="parity_reduced"` (a spinor state has no fixed alpha parity) and tapering with
  either spin-orbit pool.
- **Active space and frozen core.** The unit is a Kramers pair of consecutive spinors
  ([the spinor active space](#spinor-active-space)).
- **Two-body model.** The double-factorized `two_body` is available for the energy; its
  force is the dense force at `truncation` 0 and raises above it, and its
  `measurement_scheme="double-factorized"` measures the model's own leaves with complex
  Givens networks ([Scalability](scalability.md)).
- **Forces.** `ghf` has an analytic force and `vqe` and `adapt-vqe` have the variational
  one ([the spinor force](#forces-variational-spinor)).
- **Other routes to the same model.** A supplied, loaded or Wannier-downfolded Hamiltonian
  that mixes alpha and beta spin orbitals builds a spinor problem too, and a saved one
  carries a flag (schema version 2) so that it loads as one
  ([Hamiltonian caches](hamiltonian_cache.md), [Wannier downfolding](wannier_downfolding.md)).
  A crystal on a spin-orbit dataset runs its quantum methods on the PAW-LCAO supercell, in
  Bloch spinors (`crystal_orbitals="k-space"`, the default) or real-space spinors, with
  analytic forces, unfolded spinor bands and the spectral function at the mesh points
  ([crystals](bloch.md)).

### Dataset files

Each element is one Parquet file (`<symbol>.parquet`; a `.json` file of the same
content also loads). The radial tables are float64 columns and the scalars are one
JSON entry in the file's key/value metadata. The native engine reads and writes
the file and no Python Parquet package is involved, so `save_pseudopotential` and
`load_pseudopotential` take no `engine=` keyword (passing one raises `TypeError`)
and the compression is always zstd. The read side is the one described for
[Hamiltonian caches](hamiltonian_cache.md): a null raises `ValueError`, where the
previous Python reader read it as NaN, and a GZIP, Brotli or LZ4 file raises with
the advice to re-save it with zstd. A NaN in a table is now written as a real
NaN, not as a null. A Parquet save is atomic: it is staged beside the destination
and renamed, so a failed save leaves an existing file as it was. A JSON save is a
plain write and is not.

A library dataset is read with a context of its own, with the default thread
count and memory budget, so the `parallelization` and the `memory_limit_bytes` of a
calculator do not limit the decoding of its dataset files.

The installed library, `mandacaru-paw-v4`, is regenerated. Every file is format 4 ([below](#paw-lcao-format-versions)), and a format-3 library such as `mandacaru-paw-v3` is read as before,
written by the native generator with the core states of its element and, in `lda-fr/` and
`pbe-fr/`, with the spin-orbit coupling calibrated during generation: the generator
scales each shell's stored coupling until the engine's isolated atom reproduces the Dirac
splitting of the record, a factor derived from the atom and not tabulated. A file saved by
this build uses the native writer, whose zstd works at its fastest level, so a file can be
larger than one compressed at a higher level.

All 368 files of the library (92 elements in each of the four sets) pass the native
validator, including its gate G5 row "format version 3 or 4 with the core states". The reader
itself refuses a file of an older format than 3, of a newer one than 4, or without its core
states, by name.

(paw-lcao-format-versions)=
#### Formats 3 and 4

The reader takes formats 3 and 4. A file carries, besides the valence data, the
**core states**: the occupied core subshells of the reference atom, each as `n`, `l`, its
occupation, its eigenvalue and its radial orbital `u = r R` in a column
`core_wave_n{n}_l{l}`, one state per `(n, l)` (at most 28; a hydrogen file has an empty
core). They are the orbitals that the stored core density was summed from. A file of an
older format is refused by name, and so are a file without its states, a malformed or
duplicated state, and more core electrons than the nuclear charge.

Format 4 adds three things to format 3. The column `smooth_core_tau` is the kinetic-energy
density of the model core the exchange-correlation sees: the core's own `tau` from its stored
orbitals from the core radius outward, the von Weizsaecker density of the smooth core inside it,
joined continuously. A meta-GGA run (r2SCAN) reads it wherever it needs a core `tau`; a format-3
file has no such column and gets the von Weizsaecker density of its smooth core, exactly as
before. The key `core_hole` names the core-hole configuration the reference atom was generated
with (`"gs"`, `"hch1s"`, `"fch1s"`, `"xch2p"`, ...), so an absorption calculation compares it with
the requested hole instead of inferring the kind from the subshell occupation (`fch` and `xch`
are told apart; a mismatch still runs as the dataset's own calculation and warns). And a record
that applies the core correction stores the core radius, `nlcc.r_nlcc`. A format-3 file read is
written back as format 3.

The development tool `mandacaru-build` (`mandacaru.pseudopotentials.build_cli`, not an
installed console command; generating a dataset is otherwise outside this manual)
generates, writes, reads back and checks a dataset inside the native engine
using the **Variational** radial XC scheme (`models::spherical`).
Unitary builds fix zero norm deficit (`norm_deficit = 0 (unitary)`, which is
also the `UPAW-LCAO` convention), and in `mode="refuse"` or `"enforce"` any
search that cannot clear ghost, node, or phase gates raises `GhostStateError`
rather than emitting a defective record. Records never cross into Python on
their way to the file.

Hartree–Fock and screened hybrids (`hse06`) read the core states: the exchange
of the frozen core with the valence orbitals comes from the stored states, for
an empty core or any core of closed subshells (`1s 2s 2p` for Si and Cu). A
partially filled core subshell, or states that do not reproduce the stored core
density to `1e-7`, leave Hartree–Fock and screened hybrids without a valid core
operator and raise `ValueError` naming the element. Semilocal Kohn–Sham never
reads `core_states`.

## Why the family is the basis

A dataset fixes its own first zeta: the construction pseudizes each valence
orbital inside its cutoff and builds the projectors from those pseudo-orbitals.
Pairing the potential with an unrelated all-electron radial function would be
inconsistent, which is why the family is the basis name and cannot be combined
with an all-electron family. What you can vary is the size hierarchy, which
refines the pseudo-orbital instead of replacing it.

A calculation only reads finished datasets; how a dataset is generated is a
development topic and is not covered in this manual.
