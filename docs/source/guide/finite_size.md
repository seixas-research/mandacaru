(finite-size)=
# Finite-size corrections for periodic supercells

A many-body method on a crystal solves a finite supercell, repeated periodically. Each electron
and its exchange-correlation hole then meet their own images, and the `k = 0` term of the Coulomb
sum is missing. `Mandacaru.finite_size_correction(scheme)` estimates what that costs from the
state the run converged: its one- and two-body density matrices, the orbitals and the lattice.

| scheme | what it evaluates |
| --- | --- |
| `"mpc"` | model periodic Coulomb: the minimum-image kernel in place of the periodic one, on the exchange-correlation hole |
| `"ccmh"` | Chiesa-Ceperley-Martin-Holzmann: the missing `k = 0` term from the small-`k` limit of the structure factor |
| `"kzk"` | Kwee-Zhang-Krakauer: a size-dependent LDA evaluated on the density of the state |

The corrections run on a `NAO` crystal (the default basis; a chain, a layer or a bulk, at
Gamma or on a Gamma-centered k mesh, with or without `active_space`) and on the real-space
supercell of the other bases (PAW-LCAO and Gaussian recipes, spin-orbit datasets included). They
are computed in the precision of the run: the cell vectors (and the positions and basis reach of
a chain or a layer) are converted once, and the reciprocal vectors, lattice sums, volume and
truncation box follow in that precision. One number is not: on the real-space supercell `v_M` is
the Madelung constant of the run's own energy, whose Ewald engine takes the cell in float64.
`method="dft"`, a molecule, a plane-wave calculation
and a `NAO` embedding raise. They are diagnostics: the run's energy is not changed.

```python
from ase import Atoms
from mandacaru import Mandacaru

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5.0, 5.0, 5.0], pbc=True)
atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO", "size": "SZ"})
atoms.get_potential_energy()

mpc = atoms.calc.finite_size_correction("mpc")
print(mpc.summary())
print(mpc.correction_per_cell, mpc.corrected_energy_per_cell)  # Hartree
ccmh = atoms.calc.finite_size_correction("ccmh", shells=3)
kzk = atoms.calc.finite_size_correction("kzk")
```

`correction` is the total of the supercell, `correction_per_cell` is that divided by the number
of primitive cells, and `corrected_energy_per_cell` adds it to the energy per cell of the run.
All records are in Hartree; `FiniteSizeCorrection.in_units("eV")` converts the MPC one.

Runnable scripts are in `examples/finite_size/`: MPC (`01_mpc_h2_cube.py`), CCMH for a bulk, a
chain and a layer (`02_ccmh_bulk_chain_layer.py`), KZK (`03_kzk_cubic_cells.py`), and a k mesh and
a real-space supercell (`04_kmesh_and_supercell.py`).

## Model periodic Coulomb (MPC)

With the hole `h_pqrs = Gamma_pqrs - D_pr D_qs` (the 2-RDM
`Gamma_pqrs = <a+_p a+_q a_s a_r>`, spin summed),

$$
\Delta E_{\text{MPC}} = \frac{1}{2} \sum_{pqrs} \left( f_{pqrs} - v_{pqrs} \right) h_{pqrs}
- \frac{1}{2} N_e v_M ,
$$

`v` the periodic Coulomb integrals, `f` those of the minimum-image kernel `1/|u_min|`, `N_e` the
electrons of the supercell and `v_M` its Madelung constant (negative). The last term removes what
the energy already carries through `N_e v_M / 2`. `shells` is the number of lattice translations
searched for the minimum image (default 2).

On the atom-centered grid the difference `f - v` is evaluated in Fourier space: the pair
densities are transformed by quadrature (wave vectors up to 10 Bohr^-1), and the minimum-image
kernel is split into `erfc(a u)/u`, analytic, and `erf(a u)/u`, sampled on a uniform grid of the
cell with a Richardson step. A chain or a layer keeps its truncated periodic kernel on the
auxiliary box of its non-periodic directions. On a real-space supercell `v` comes from FFT
convolutions on the grid and `f - v` is added in Fourier space in the same way, at the wave
vectors the grid resolves.

## Chiesa-Ceperley-Martin-Holzmann (CCMH)

$$
\Delta E_{\text{CCMH}} = N_e \frac{2\pi}{\Omega} \lim_{k \to 0} \frac{S_c(k)}{k^2},
\qquad
N_e S_c(k) = N_e + \sum M_{pq} M^*_{sr} \Gamma_{prqs}
- \Big| \sum M_{pq} D_{pq} \Big|^2 ,
$$

with `M_pq(k) = <p| exp(-i k.r) |q>` at the reciprocal vectors of the supercell. `S_c` is the
connected structure factor; the term of each electron with itself is the exact `N_e`, not its
projection on the orbitals of the basis, so `S_c(0) = 0` in any basis. The limit is a linear fit of `S_c/k^2` in `k^2` over the `shells`
smallest reciprocal shells (default 3); `reliable` is false, with a warning, when the ratio varies
by more than 50 % across them.

### Chains and layers

A `NAO` chain or layer truncates the Coulomb kernel to its periodic directions, and the
`k = 0` term it drops is the interaction of the fluctuating dipoles of the cell with their
periodic images:

$$
\Delta E_{\text{CCMH}} = \frac{N_e}{2} \sum_{\mathbf R \neq 0}
\frac{3\,\hat{\mathbf R}^T A \hat{\mathbf R} - \operatorname{tr} A}{R^3},
\qquad A_{ij} = \lim_{k\to0} \frac{S_c(k\,\hat e)}{k^2},
$$

`R` over the one- or two-dimensional periodic lattice; a chain sums to
`zeta(3) N_e (2 A_par - A_perp1 - A_perp2) / L^3`. `A` is read along the periodic directions at
the supercell's reciprocal vectors (the first two multiples; `shells` changes that) and across
them at the same wave number, so that the errors of the two fits cancel for an isotropic density.
The images fall as `1/L^3` and vanish for isotropic fluctuations; MPC, which evaluates them in
real space, applies to chains and layers unchanged.

For H2 (`NAO` SZ, level 0, VQE) with the bond along the chain or in the layer, in Hartree:

| period | chain MPC | chain CCMH | layer MPC | layer CCMH |
|---|---|---|---|---|
| 5 A | 0.000468 | 0.000595 | 0.000385 | 0.000760 |
| 7 A | 0.000130 | 0.000127 | 0.000113 | 0.000119 |

At 5 A, and for the layer at 7 A too, the fit of `A` is outside the quadratic regime
(`reliable` is false and the calculator warns). With the bond across the periodic directions MPC is negative and CCMH is less accurate:
at 7 A, -0.000070 and -0.000056 (chain), -0.000228 and -0.000193 (layer).

### The kinetic term

Chiesa et al. also correct the kinetic energy: a Jastrow factor `exp(-sum u(r_ij))` adds
`sum_k k^2 u(k)^2` over the reciprocal vectors of the supercell, and that sum too misses its
`k = 0` term. The states corrected here are determinants and configuration-interaction states on
the orbitals of the cell. They have no Jastrow factor, and their kinetic energy is the trace
`sum_pq h_pq D_pq` over those orbitals, with no lattice sum to complete, so the kinetic
correction is zero and is not evaluated.

## Kwee-Zhang-Krakauer (KZK)

$$
\Delta E_{\text{KZK}} = \int n(\mathbf r) \left[ \epsilon_{xc}^{\infty}(n)
- \epsilon_{xc}^{\text{FS}}(n, L) \right] d\mathbf r, \qquad L = \Omega^{1/3} .
$$

`n` is the density of the state, `eps_inf` Slater exchange with Perdew-Zunger correlation and
`eps_FS` the finite-size fit of Phys. Rev. Lett. 100, 126404 (equations (3) and (6) and Table I
agree with arXiv:0711.0921). The fit assumes a cubic cell (`cubic_deviation` reports how far the
supercell is from one).

On a `NAO` crystal the integral is taken on atom-centered rays: each radial ray is cut where the
density crosses the branch points of the fit (`n = 12/Omega`, `2/Omega`, `1/(2 Omega)`), with a
Gauss rule on every piece, and the angular points are turned into the frame of the cell, so that
the jump described below is integrated exactly along each ray and a rigid rotation carries the
quadrature with the crystal. A real-space supercell integrates on its uniform grid.

The exchange branch changes at `r_s = gamma = r_s(N = 2)`, where the cell holds two electrons of
the local density. The coefficient of the low-density branch makes the exchange *potential*
continuous there, so the exchange energy per electron jumps from `-2.83/L` to `-1.05/L` Ry. That
is the published functional: beyond `gamma` a region holds less than one electron of each spin,
and the branch is the self-interaction of a fractional electron. It is a functional of extended
systems. Where the low-density branch carries more than 10 % of the rest of the correction,
`reliable` is false, `KZKCorrection.warning` says so and the run warns
(`electrons_beyond_gamma`, `correction_beyond_gamma` give the numbers).

A molecule in a box is such a case. For H2 (minimal basis) the branch below `gamma` gives
+0.0186 Ha in a 5 Å cube and +0.0088 Ha in a 7 Å one (MPC: +0.0195 and +0.0070), and the tail
beyond it -0.0198 and -0.0061 Ha, so the total changes sign, -0.0012 to +0.0027 Ha. The tail
(13 % and 5 % of the electrons) shrinks as the box grows.

## Limits

MPC and CCMH remove the leading image term of a localized hole (`1/Omega` in a crystal periodic
in three directions, `1/L^3` in a chain or a layer), and agree with each other there; neither
corrects the sampling error of the one-body terms, which a larger k mesh
addresses (see [the crystal guide](bloch.md)).
