(polarizability)=
# Electric fields and the polarizability

`electric_field=[Ex, Ey, Ez]` (V/Å) applies a uniform static field to `method="dft"`, `"rhf"`,
`"uhf"` or `"ghf"`: a molecule, or a periodic `method="dft"` calculation on a PAW-LCAO basis
([the options](#options-reference), with `dipole_correction` and `sawtooth_center` for slabs).
A quantum method raises `ValueError` and a `NAO` crystal `NotImplementedError`.

There is no separate static-polarizability helper: the polarizability follows from the change
of the dipole moment ([the dipole moment](#charges-dipole)) between runs with and without a
field, as `examples/electric_field/02_h2o_partial_charges_and_efield.py` does. The
frequency-dependent polarizability of a molecule comes from a real-time run
([Real-time TD-DFT](real_time.md)).

A response property needs density far from the nuclei. A compact basis underestimates it, and
the `diffuse` option of the PAW-LCAO families exists for that reason
([diffuse functions](#paw-lcao-diffuse)).
