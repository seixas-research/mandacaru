"""The piezoelectric tensor of zincblende BN, clamped ions.

``get_piezoelectric_tensor`` differentiates the Berry-phase polarization of an insulating crystal
with respect to strain (``ions="relaxed"`` adds the internal relaxation). Zincblende has a single
independent component, ``e_14`` (Voigt: row ``x``, column ``yz``).

The Berry mesh matters: ``e_14`` is -0.48 C/m^2 on a mesh of 2 points per direction and -0.68 on
the mesh of 4 used here, against about -0.72 extrapolated from meshes of 4, 6 and 8. On the mesh
of 4 the entries that symmetry forbids are about 0.002 C/m^2, a known open item. The SCF mesh, the
single-zeta PAW-LCAO basis and the grid are coarse, so this is not a converged value of BN. The run
takes about six minutes on two threads.
"""
import numpy as np
from ase.build import bulk
from mandacaru import Mandacaru

bn = bulk("BN", "zincblende", a=3.615)
bn.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3,
                    kpts={"size": (2, 2, 2), "gamma": True})
bn.get_potential_energy()
piezo = bn.calc.get_piezoelectric_tensor(kpts=(4, 4, 4), ions="clamped")
print("clamped-ion piezoelectric tensor (C/m^2, rows x y z, Voigt columns):")
print(np.round(np.asarray(piezo.tensor), 4))
bn.calc.close()
