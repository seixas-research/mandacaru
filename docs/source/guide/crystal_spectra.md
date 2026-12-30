# Quasiparticles, X-ray absorption, implicit solvent and saved states

Four things a converged DFT crystal (or a molecule in a periodic box) can be asked for, each through
`Mandacaru`: the G0W0 quasiparticle energies, the X-ray absorption spectrum of one atom, the terms of
the implicit solvent, and the converged state as a file. None of them needs the compiled extension
by name: an example or a guide never imports `mandacaru._native`.

## G0W0 quasiparticle energies

```python
from ase.build import bulk
from mandacaru import Mandacaru

si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ"},
                    kpts={"size": (4, 4, 4), "gamma": True})
si.get_potential_energy()
gw = si.calc.get_gw(cutoff=2.0, bands=(4, 4))
print(gw.ks_direct_gap, gw.qp_direct_gap, gw.qp_indirect_gap)
bands = si.calc.get_gw_bands(gw, path="GXLG", npoints=60)
dos = si.calc.get_gw_dos(gw, energies, width=0.1)
```

`get_gw` runs the one-shot correction of the converged crystal with the Godby-Needs plasmon pole
(`omega_p`, `damping`) and returns `Quasiparticles`: the Kohn-Sham and quasiparticle direct and
indirect gaps, the quasiparticle energies of the mesh and the counts of the symmetry-reduced k- and
q-points (`symmetry=False` gives the same energies on the whole mesh). `get_gw_bands` Fourier-interpolates
the Kohn-Sham and quasiparticle bands along a band path (`path` and `npoints` are those of
`band_structure`), and `get_gw_dos` broadens them into a density of states with its orbital
projection. A metal, an unconverged SCF and a molecule raise; each call appends a
`[G0W0 QUASIPARTICLE ENERGIES]` block to the run log. Energies follow `atomic_units`. At
`precision="float32"` the SCF is float32 and the self-energy arithmetic is float64 (the float64
readers take the exactly widened state). The quasiparticle gaps of Si, LiF and h-BN against experiment
are gated in the Rust tests (`periodic_gw_bse.rs`).

## X-ray absorption (XAS / XANES)

```python
Mandacaru.generate_core_hole_paw("C", core_hole="hch1s", path="paw/C.json")
Mandacaru.generate_core_hole_paw("O", core_hole="gs", path="paw/O.json")
co.calc = Mandacaru(method="dft", xc="pbe",
                    basis={"name": "PAW-LCAO", "size": "DZP", "paw_dataset": "paw"},
                    kpts={"size": (1, 1, 1), "gamma": True})
co.get_potential_energy()
spectrum = co.calc.get_xas(energies, absorbing_atom=0, core_hole="hch1s", polarization=(0, 0, 1))
```

`generate_core_hole_paw(symbol, core_hole=, path=)` writes the PAW-LCAO dataset of an element with a
core hole (`"gs"`, or `"hch"`, `"fch"`, `"xch"` followed by `"1s"`, `"2s"`, `"2p"`, `"3s"` or `"3p"`);
a folder of such files is a `paw_dataset=`. `get_xas` is the transition-potential method on the
absorbing atom of the converged crystal: it returns the broadened cross-sections along x, y, z and
their average, the optional `polarization` direction, and the number of transitions. An absorbing
atom whose dataset has no core state of the shell raises. A dataset that does not hold the electrons
the requested hole leaves in its core state (the ground-state dataset asked for `"hch1s"`, say) runs
as the dataset's own calculation and warns: a `RuntimeWarning` and a `warning` line in the block. The
full (`fch`) and excited-electron (`xch`) holes leave the same occupation: a format-4 dataset records the hole it was generated with and they are told apart, a format-3 dataset cannot.
Each call appends an `[XAS / XANES]` block to the run log.

## Implicit solvent

`Mandacaru(solvent="water")` runs the SCF in the continuum solvent; `result.solvation` is the view of
its terms (`total`, `electrostatic`, `cavitation`, `ionic`, the surface of the cavity, the diffuse
charge, the bulk potential plateau, the iterations of the generalized-Poisson solver; `None` without a
solvent). `solvent_optical_mode` (`"gs_only"` or `"nonequilibrium"`) is given to `get_dielectric_function`
and to `get_gw` to say which optical response of the solvent the spectrum sees.

The excited state of a solvated NAO crystal (`excited_state=`) is formed in the reaction field of
its ground state: the excitation itself does not polarize the solvent. Its forces and stress carry
the response of that field to the relaxed density, taken along the density as a central difference
of two solves of the continuum model (float64). The net force is not exactly zero: the solvent box
is fixed in the cell, and its ripple shrinks with a finer box.

## The converged state as a file

`Mandacaru(save_state=path)` writes the converged state of the crystal's SCF; a calculator built with
`Mandacaru(load_state=path)` and the same structure and options reads it instead of running the SCF.
The band structure, the density of states, `get_gw` and the other readers then give the numbers of the
run that wrote it, bit for bit. The file is refused by name when it belongs to another crystal, PAW
dataset (the SHA-256 digests of the dataset files are in its identity), functional, precision or set of
physical options, when its checksum fails or its format version is another. See the
[options reference](#options-reference) for the two options and the SCF checkpoint (`checkpoint=`,
`resume=`), which continues an interrupted SCF.
