(plane-waves)=
# Plane-wave basis

`basis={"name": "planewave", "cutoff_energy": ...}` solves the Kohn-Sham problem of a periodic
structure (or of a molecule alone in its box) in a basis of plane waves, with the PAW datasets of
the PAW-LCAO libraries. The orbitals have no atom-centered functions: at every k-point they are
expanded in the plane waves whose kinetic energy $\hbar^2|\mathbf{k}+\mathbf{G}|^2/2m$ is at most
`cutoff_energy`, so the only convergence parameter of the basis is that number. The projectors, the
band solver, the density, the self-consistency, the forces and the stress are in Rust
(`mandacaru_periodic::plane_waves`); Python validates the options and presents the result.

```python
from ase.build import bulk
from mandacaru import Mandacaru

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "planewave", "cutoff_energy": 500.0},   # eV
    kpts={"size": (4, 4, 4), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.1},
)
energy = atoms.get_potential_energy()       # eV
forces = atoms.get_forces()                 # eV/Angstrom, analytic
stress = atoms.get_stress()                 # eV/Angstrom^3, analytic
```

A numbered example, the equation of state of silicon from the energy and the pressure of the
analytic stress, is `examples/dft/10_dft_si_planewave_eos.py`.

(plane-waves-options)=
## Options

| Option | Meaning |
| --- | --- |
| `basis["cutoff_energy"]` | The kinetic-energy cutoff in eV. Required: a bare `"planewave"` raises `ValueError` naming it, and a value that is not a positive finite number raises too. |
| `basis["family"]` | `"PAW-LCAO"` (the default) or `"UPAW-LCAO"`: the family of the datasets. The unitary family (overlap the identity) is generated on demand, or read from its library (`MANDACARU_UPAW_PATH`), and needs a higher cutoff (below). Any other family raises `ValueError`. |
| `basis["paw_dataset"]` | The dataset folder of the PAW-LCAO library, as for a PAW-LCAO basis. By default the functional's set is read (`pbe-sr` for PBE, r2SCAN and HSE06, `lda-sr` otherwise; a `-fr` set runs as a spinor, see below). |
| `grid` or `grid_spacing` | The density grid. Left alone, the grid is the smallest that holds the cutoff; a grid too coarse for it raises with the spacing that fits. |
| `xc` | `"lda"`, `"pbe"`, `"r2scan"`, `"pbe+rvv10"`, `"r2scan+rvv10"`, `"hse06"` and `"hse06+rvv10"`. Any other raises `NotImplementedError` naming the functional. |
| `kpts`, `smearing`, `spin`, `precision`, `hubbard_u` | As for a crystal in [DFT](dft.md) and [DFT+U](dft_u.md). `precision="float32"` runs the whole solve in single precision. |
| `periodic_scf_options` | `max_iterations`, `tolerance`, `density_tolerance`, `smearing`, `width_ha`, `mixing`, `history` and `eigensolver`. Another key raises naming it. |
| `eigensolver` | `"davidson"`, `"rmm-diis"` or `"mixed"`. |
| `exxdiv_treatment` | For `hse06`: the treatment of the divergence of the exact exchange at $\mathbf{G}=0$ (`"none"` by default). On a band path, `"none"` gives a smooth band (the gap step at a point of the mesh is 0.026, 0.005 and 0.002 eV on 2, 4 and 6 points); `"gygi-baldereschi"` averages the divergent term over the cell at the mesh points only, so a path through a mesh point jumps there (the gap step is 0.86 eV on 2 and 0.33 eV on 4 points, falling with the mesh). |
| `save_state`, `load_state` | Write the converged coefficients, and start from a saved state. A later run converges again in two iterations (a spinor's two-component state and Pauli fields included); a state saved at another cutoff is refused. |
| `parallelization` | `{"kpts": n}` runs n k-point lanes; two lanes give the energy of one lane to the bit. Levels other than `kpts` and `threads` raise. |

The basis report of a run (`txt=`) is the `[BASIS]` block of [the run log](#run-log-reference): the cutoff,
the plane waves per k-point, the number of bands, the grid, the dataset set and the datasets read.

(plane-waves-cutoff)=
## Choosing the cutoff

The datasets carry no recommended cutoff yet: converge it. The total energy of a PAW calculation
falls monotonically with the cutoff, and what matters is the energy differences, so converge those
(the energy of a strained cell, a bond, a surface) and not the total. Silicon (diamond, $a$ = 5.43
Angstrom, a $2\times2\times2$ Gamma-centered mesh, Fermi-Dirac width 0.1 eV, `pbe-sr` and `lda-sr`
datasets), against the same run at 1200 eV:

| cutoff (eV) | plane waves | density grid | LDA error (meV) | PBE error (meV) |
| ---: | ---: | :---: | ---: | ---: |
| 150 | 169 | $21^3$ | 422.8 | 429.1 |
| 200 | 259 | $21^3$ | 83.2 | 85.5 |
| 300 | 459 | $25^3$ | 2.29 | 2.66 |
| 400 | 725 | $30^3$ | 0.47 | 0.54 |
| 500 | 965 | $33^3$ | 0.37 | 0.34 |
| 700 | 1687 | $40^3$ | 0.26 | 0.25 |
| 900 | 2445 | $42^3$ | 0.20 | 0.18 |

The plane waves of the first k-point are counted. Above 400 eV the total energy moves by tenths of a
millielectronvolt, which is the density grid growing with the cutoff, not the basis of the orbitals.
The unitary family (`"family": "UPAW-LCAO"`) has smooth waves that keep the full inner norm of the
all-electron ones, so it converges more slowly: for silicon (LDA, generated datasets, the same mesh) it
is 36 meV above its 900 eV value at 400 eV, 8 meV at 500 eV and 2 meV at 700 eV, against 0.3, 0.2 and
0.1 meV for PAW-LCAO. Take about 700 eV where PAW-LCAO needs 300 to 400 eV, and converge it per element.
Harder datasets (the transition metals, the first-row elements, a semicore shell) need more: repeat
the scan for each element of the system before trusting a number.

The forces and the stress are those of the energy at the fixed set of plane waves of the run. The
stress at a fixed set differs from the slope of the energy by the Pulay stress, which falls as the
cutoff grows: for silicon it is under 0.1 GPa from 327 eV, and a run below the cutoff that makes it
converged says so in the `[BASIS]` block as a `warning`. Raise the cutoff until the stress stops
changing before relaxing a cell.

(plane-waves-what)=
## What runs

| Quantity | Plane-wave basis |
| --- | --- |
| Total energy, collinear spin, `float32` | LDA, PBE, r2SCAN, their rVV10 pairings, HSE06 and HSE06 with rVV10 |
| Forces and stress | Analytic, at the fixed set of plane waves, for every functional above (HSE06 with its compressed exact exchange, on the whole k mesh or on the mesh reduced by time reversal or by the space group) |
| k meshes | The whole mesh, or the mesh reduced by the space group or time reversal |
| Spin-orbit | A fully relativistic (`-fr`) set runs as a spinor with the spin-orbit term and a noncollinear magnetization, with analytic forces and stress, r2SCAN and HSE06 included (HSE06 on any k listing the setup builds: the whole mesh, one halved by time reversal, or one reduced by the space group, the states of a star rotated by the SU(2) matrix of the operation and, through an antiunitary operation of a magnetic crystal, time-reversed) |
| DFT+U | `hubbard_u`, acting on the occupations of the projector space; the orthonormalized projector raises by name ([DFT+U](dft_u.md)) |
| Bands and density of states | `band_structure(path=...)` (for HSE06 from the exact exchange of the solve's occupied states, rebuilt on the path's own states until the levels stop moving; for a meta-GGA from the kinetic-energy density of the solve; for a spinor from the two-component operator with its spin-orbit term and Pauli channels), the Gaussian `dos`, and the tetrahedron `dos` and `pdos` on the whole mesh |
| Fields | `volumetric_field("density")` and `("orbital_density", i)` (a spinor state: the sum of its two components) on the grid of the solve, written with `write_cube` |
| A molecule | A structure periodic along no axis, in a cell of its own: Gamma only, the Coulomb interaction (and, for `hse06`, the screened exchange interaction) is that of open space for the charge inside the box, no stress. A box shorter than the molecule's extent (its largest interatomic distance plus 3.5 Bohr of density on each side) raises. |
| Restart | `save_state` and `load_state` |
| Lanes | k-point lanes through `parallelization` |
| Ranks (Rust API, `solve_on`) | The k-points split over the ranks of a group, scalar and spinor crystals, HSE06 included (each rank applies the exchange to its own points, the energy folds in point order; the forces, stress, state file and band path are formed from the gathered states): every rank holds the numbers of one process to the bit. A spinor's density sums fold in point order too, and its moment is formed from the gathered states. |

The density of one state written by `write_cube` is the density of that state, not the wave
function; the same holds for the density field.

Diamond silicon with HSE06 on plane waves (`pbe-sr`, 300 eV, 4 x 4 x 4 mesh, Gamma-centered; measured 2026-12-16 and
2026-12-17): the total energy changes by 1.06 meV/atom from 300 to 400 eV and by 0.10 meV/atom from 400 to 500 eV
(2 x 2 x 2 mesh), so 400 eV is the cutoff where it stays under 1 meV/atom; the indirect gap (Gamma to 0.85 of Gamma-X) is
1.18 eV against 0.57 eV for PBE on the same mesh (the PBE gap moves by +0.015 eV from the 4 x 4 x 4 to the 8 x 8 x 8 mesh),
and the lattice constant is about 5.45 Angstrom against 5.47 for PBE. The PAW-LCAO route at its largest basis (TZP) gives
a gap 0.08 eV above the plane-wave one and a lattice constant shifted by the same -0.025 Angstrom from PBE to HSE06. On the
fully relativistic set the Gamma spin-orbit splitting is 0.0497 eV on plane waves and 0.0501 eV in PAW-LCAO.


(plane-waves-not)=
## What is not available

The plane-wave basis raises, by name and before any calculation, for what it does not build. The
list is in [not yet available](#not-yet-available) and in the capability census; in short:

- a `method` other than `"dft"` (the quantum methods keep their localized-orbital models), and a
  functional beyond the six above;
- `vdw` other than `rvv10`, `solvent`, `electric_field`, a charged cell (`charge`, `n_electrons`);
- `checkpoint`, `resume`, `load_crystal`, `save_crystal` and the Hamiltonian options; use
  `save_state` and `load_state`;
- a `parallelization` over bands;
- the analyses that read an orbital crystal: Wannier functions, Berry phase and polarization,
  charges and moments by partition, the dielectric function, GW, BSE and cRPA, real time and
  excited states, the symmetry views. They raise `ValueError` with "this analysis reads an orbital
  crystal: not available for basis planewave";
- a structure periodic along some axes but not all;

## Plane waves or PAW-LCAO

The two bases solve the same PAW Hamiltonian from the same datasets (PAW-LCAO or UPAW-LCAO), so a calculation converged in
both agrees to the accuracy of the LCAO basis set. Use the plane-wave basis for a systematically
convergeable total energy and stress (equations of state, cell relaxation of a bulk crystal, a
check of an LCAO basis); use PAW-LCAO for molecules, large cells, and every analysis in the list
above.
