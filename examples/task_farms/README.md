# Task farms

`mandacaru farm` runs many independent calculations as separate processes
(`docs/source/guide/task_farms.md`).

`scan.toml` is a bond scan of H2 (`h2.json`) with five points. Run it from this folder:

```bash
mandacaru farm scan.toml --workers 2 --out data/scan.farm
```

or with `01_h2_bond_scan_farm.py`, which makes the same call and prints `scan.csv`. The PAW
dataset library must be reachable.
