# Finite-size corrections

`calc.finite_size_correction(scheme)` estimates what the periodic images cost a many-body state of
a crystal supercell. It is a diagnostic: the energy of the run is not changed. The guide is
`docs/source/guide/finite_size.md`.

| Script | Contents |
| --- | --- |
| `01_mpc_h2_cube.py` | Model periodic Coulomb (MPC) of H2 in cubes of 5 and 7 Angstrom, with `shells` |
| `02_ccmh_bulk_chain_layer.py` | Chiesa-Ceperley-Martin-Holzmann (CCMH) in a bulk, a chain and a layer, beside MPC |
| `03_kzk_cubic_cells.py` | Kwee-Zhang-Krakauer (KZK) in cubic cells, and when it warns that it is out of its domain |
| `04_kmesh_and_supercell.py` | Corrections per primitive cell on a k mesh, and on a real-space supercell |

All use a minimal basis and coarse grids or meshes so that they run quickly; their numbers are not
converged. Each writes a JSON file to `data/`.
