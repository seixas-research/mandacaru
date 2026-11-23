# -*- coding: utf-8 -*-
# file: src/mandacaru/utils/bibliography.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The reference database a run's ``references.bib`` is assembled from.

One :class:`Reference` per method, basis family, mapping, pool, optimizer and
code Mandacaru can use.  :func:`references_for` turns a run's configuration
into the subset that actually applies, and :func:`bibtex` renders it.  Nothing
here inspects a calculation — the mapping from a run to a set of keys lives in
:mod:`mandacaru.utils.citations`, so this file stays a data table that can be
checked against the literature line by line.

**Journal names are abbreviated** (ISO-4 style, as the journals themselves
print them: ``Nat. Commun.``, ``Phys. Rev. B``, ``J. Chem. Phys.``), which is
what most quantum-chemistry and physics styles expect.

**Provenance.** An entry is ``verified`` in one of two ways.  The ADAPT-VQE
family (Grimsley 2019, Tang 2021, Yordanov 2021, Ramoa 2025, Anastasiou 2024,
Vaquero-Sabater 2025, Van Dyke 2024, Shkolnikov 2021, Seki 2020, Singh 2025,
Li 2025) was taken from the PDF's own metadata and title page, in the owner's
``~/Dropbox/2.Library/.../ADAPT-VQE/``.  Every other entry that carries a DOI was
compared, field by field (authors, title, journal, volume, first page, year),
with the Crossref record of that DOI on 2026-11-10 (the four Berry-phase entries,
Vanderbilt 2000 and Gonze 1997 on 2026-11-22); the preprints without a journal
record (Bravyi 2017, Kitaev 1995) with their arXiv listing.
What is still ``verified=False`` (see ``UNVERIFIED``) has no DOI to compare (a
book, a proceedings volume, a paper of 1912), carries a truncated author list,
or sits under a registry record that misspells an author; **check one before
relying on it in a manuscript**.  The comment above its entry in a
``references.bib`` says ``[unverified record]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Reference:
    """One bibliography entry.

    ``key`` is the BibTeX citation key and the identifier the rest of the code
    uses.  ``entry`` is the rendered BibTeX record, already abbreviated and
    indented.  ``note`` says what in a run pulls the entry in, and is written
    into the file as a comment so a reader can tell why a paper is there.
    ``verified`` is ``False`` when the record was not read from a local PDF.
    """

    key: str
    entry: str
    note: str
    verified: bool = True
    topics: tuple = field(default_factory=tuple)


def _ref(key, entry, note, verified=True, topics=()):
    return Reference(key=key, entry=entry.strip("\n"), note=note,
                     verified=verified, topics=tuple(topics))


# --------------------------------------------------------------------------- #
# Algorithms.
# --------------------------------------------------------------------------- #

_ALGORITHMS = [
    _ref("Roothaan1951", """
@article{Roothaan1951,
  author  = {Roothaan, C. C. J.},
  title   = {New developments in molecular orbital theory},
  journal = {Rev. Mod. Phys.},
  volume  = {23},
  pages   = {69--89},
  year    = {1951},
  doi     = {10.1103/RevModPhys.23.69}
}""", "restricted Hartree-Fock molecular orbitals", verified=True,
         topics=("rhf", "scf")),
    _ref("PopleNesbet1954", """
@article{PopleNesbet1954,
  author  = {Pople, J. A. and Nesbet, R. K.},
  title   = {Self-consistent orbitals for radicals},
  journal = {J. Chem. Phys.},
  volume  = {22},
  pages   = {571--572},
  year    = {1954},
  doi     = {10.1063/1.1740120}
}""", "unrestricted Hartree-Fock for open shells", verified=True,
         topics=("uhf", "scf")),
    _ref("JimenezHoyos2011", """
@article{JimenezHoyos2011,
  author  = {Jim{\\'e}nez-Hoyos, Carlos A. and Henderson, Thomas M. and
             Scuseria, Gustavo E.},
  title   = {Generalized {Hartree-Fock} description of molecular dissociation},
  journal = {J. Chem. Theory Comput.},
  volume  = {7},
  pages   = {2667--2674},
  year    = {2011},
  doi     = {10.1021/ct200345a}
}""", "generalized (spinor) Hartree-Fock", verified=True,
         topics=("ghf", "scf")),
    _ref("HohenbergKohn1964", """
@article{HohenbergKohn1964,
  author  = {Hohenberg, P. and Kohn, W.},
  title   = {Inhomogeneous Electron Gas},
  journal = {Phys. Rev.},
  volume  = {136},
  pages   = {B864--B871},
  year    = {1964},
  doi     = {10.1103/PhysRev.136.B864}
}""", "density functional theory", verified=True,
         topics=("dft", "scf")),
    _ref("KohnSham1965", """
@article{KohnSham1965,
  author  = {Kohn, W. and Sham, L. J.},
  title   = {Self-Consistent Equations Including Exchange and Correlation
             Effects},
  journal = {Phys. Rev.},
  volume  = {140},
  pages   = {A1133--A1138},
  year    = {1965},
  doi     = {10.1103/PhysRev.140.A1133}
}""", "the Kohn-Sham self-consistent equations", verified=True,
         topics=("dft", "scf")),
    _ref("vonBarthHedin1972", """
@article{vonBarthHedin1972,
  author  = {von Barth, U. and Hedin, L.},
  title   = {A local exchange-correlation potential for the spin polarized
             case: {I}},
  journal = {J. Phys. C: Solid State Phys.},
  volume  = {5},
  pages   = {1629--1642},
  year    = {1972},
  doi     = {10.1088/0022-3719/5/13/012}
}""", "the spin interpolation of the local spin-density correlation",
         verified=True, topics=("xc", "spin")),
    _ref("Kubler1988", """
@article{Kubler1988,
  author  = {K{\\"u}bler, J. and H{\\"o}ck, K.-H. and Sticht, J. and
             Williams, A. R.},
  title   = {Density functional theory of non-collinear magnetism},
  journal = {J. Phys. F: Met. Phys.},
  volume  = {18},
  pages   = {469--483},
  year    = {1988},
  doi     = {10.1088/0305-4608/18/3/018}
}""", "noncollinear spin density functional theory: the local spin axis of "
         "two-component (spinor) Kohn-Sham", verified=True,
         topics=("xc", "spin", "dft")),
    _ref("Hobbs2000", """
@article{Hobbs2000,
  author  = {Hobbs, D. and Kresse, G. and Hafner, J.},
  title   = {Fully unconstrained noncollinear magnetism within the projector
             augmented-wave method},
  journal = {Phys. Rev. B},
  volume  = {62},
  pages   = {11556--11570},
  year    = {2000},
  doi     = {10.1103/PhysRevB.62.11556}
}""", "the gradient-corrected (PBE) noncollinear functional in the local "
         "spin axis: the gradient of the magnetization projected on that axis",
         verified=True, topics=("xc", "spin", "dft")),
    _ref("Vurgaftman2001", """
@article{Vurgaftman2001,
  author  = {Vurgaftman, I. and Meyer, J. R. and Ram-Mohan, L. R.},
  title   = {Band parameters for {III-V} compound semiconductors and their
             alloys},
  journal = {J. Appl. Phys.},
  volume  = {89},
  pages   = {5815--5875},
  year    = {2001},
  doi     = {10.1063/1.1368156}
}""", "the measured split-off gaps of III-V semiconductors (GaAs 0.341, "
         "AlAs 0.28, AlSb 0.676 eV) a two-component crystal's spin-orbit "
         "splitting at Gamma is compared with", verified=True,
         topics=("spin", "dft", "reference data")),
    _ref("PerdewZunger1981", """
@article{PerdewZunger1981,
  author  = {Perdew, J. P. and Zunger, Alex},
  title   = {Self-interaction correction to density-functional approximations
             for many-electron systems},
  journal = {Phys. Rev. B},
  volume  = {23},
  pages   = {5048--5079},
  year    = {1981},
  doi     = {10.1103/PhysRevB.23.5048}
}""", "the LDA correlation (xc='lda')", verified=True,
         topics=("xc", "lda")),
    _ref("Furness2020", """
@article{Furness2020,
  author  = {Furness, James W. and Kaplan, Aaron D. and Ning, Jinliang and
             Perdew, John P. and Sun, Jianwei},
  title   = {Accurate and Numerically Efficient {r$^2$SCAN} Meta-Generalized
             Gradient Approximation},
  journal = {J. Phys. Chem. Lett.},
  volume  = {11},
  pages   = {8208--8215},
  year    = {2020},
  doi     = {10.1021/acs.jpclett.0c02405}
}""", "the r2SCAN meta-GGA (xc='r2scan')", verified=True,
         topics=("xc", "meta-gga")),
    _ref("Vydrov2010", """
@article{Vydrov2010,
  author  = {Vydrov, Oleg A. and Van Voorhis, Troy},
  title   = {Nonlocal van der {W}aals density functional: The simpler the
             better},
  journal = {J. Chem. Phys.},
  volume  = {133},
  pages   = {244103},
  year    = {2010},
  doi     = {10.1063/1.3521275}
}""", "VV10 nonlocal correlation (xc='pbe+rvv10' / 'r2scan+rvv10')", verified=True,
         topics=("xc", "dispersion")),
    _ref("Sabatini2013", """
@article{Sabatini2013,
  author  = {Sabatini, Riccardo and Gorni, Tommaso and de Gironcoli,
             Stefano},
  title   = {Nonlocal van der {W}aals density functional made simple and
             efficient},
  journal = {Phys. Rev. B},
  volume  = {87},
  pages   = {041108},
  year    = {2013},
  doi     = {10.1103/PhysRevB.87.041108}
}""", "the rVV10 kernel (xc='pbe+rvv10' / 'r2scan+rvv10')", verified=True,
         topics=("xc", "dispersion")),
    _ref("RomanPerez2009", """
@article{RomanPerez2009,
  author  = {Rom{\'a}n-P{\'e}rez, Guillermo and Soler, Jos{\'e} M.},
  title   = {Efficient Implementation of a van der {W}aals Density Functional:
             Application to Double-Wall Carbon Nanotubes},
  journal = {Phys. Rev. Lett.},
  volume  = {103},
  pages   = {096102},
  year    = {2009},
  doi     = {10.1103/PhysRevLett.103.096102}
}""", "the q interpolation of the nonlocal kernel (xc='pbe+rvv10' / 'r2scan+rvv10')",
         verified=True, topics=("xc", "dispersion")),
    _ref("KingSmith1993", """
@article{KingSmith1993,
  author  = {King-Smith, R. D. and Vanderbilt, David},
  title   = {Theory of polarization of crystalline solids},
  journal = {Phys. Rev. B},
  volume  = {47},
  pages   = {1651--1654},
  year    = {1993},
  doi     = {10.1103/PhysRevB.47.1651}
}""", "the Berry-phase polarization (get_polarization)",
         verified=True, topics=("polarization", "berry phase")),
    _ref("Resta1994", """
@article{Resta1994,
  author  = {Resta, Raffaele},
  title   = {Macroscopic polarization in crystalline dielectrics: the
             geometric phase approach},
  journal = {Rev. Mod. Phys.},
  volume  = {66},
  pages   = {899--915},
  year    = {1994},
  doi     = {10.1103/RevModPhys.66.899}
}""", "the polarization as a geometric phase (get_polarization)",
         verified=True, topics=("polarization", "berry phase")),
    _ref("Berry1984", """
@article{Berry1984,
  author  = {Berry, Michael Victor},
  title   = {Quantal phase factors accompanying adiabatic changes},
  journal = {Proc. R. Soc. Lond. A},
  volume  = {392},
  pages   = {45--57},
  year    = {1984},
  doi     = {10.1098/rspa.1984.0023}
}""", "the geometric phase (get_berry_phase)",
         verified=True, topics=("berry phase",)),
    _ref("Yu2011", """
@article{Yu2011,
  author  = {Yu, Rui and Qi, Xiao Liang and Bernevig, Andrei and Fang, Zhong and
             Dai, Xi},
  title   = {Equivalent expression of {$\\mathbb{Z}_2$} topological invariant for
             band insulators using the non-{A}belian {B}erry connection},
  journal = {Phys. Rev. B},
  volume  = {84},
  pages   = {075119},
  year    = {2011},
  doi     = {10.1103/PhysRevB.84.075119}
}""", "the Wilson-loop Wannier charge centers (get_berry_phase) and their Z2 counting "
         "(get_z2_invariant)",
         verified=True, topics=("berry phase", "wilson loop", "z2")),
    _ref("Soluyanov2011a", """
@article{Soluyanov2011a,
  author  = {Soluyanov, Alexey A. and Vanderbilt, David},
  title   = {Computing topological invariants without inversion symmetry},
  journal = {Phys. Rev. B},
  volume  = {83},
  pages   = {235401},
  year    = {2011},
  doi     = {10.1103/PhysRevB.83.235401}
}""", "the Z2 index as the parity of the crossings of the Wannier-center flow "
         "(get_wannier_charge_center_flow, get_z2_invariant)",
         verified=True, topics=("berry phase", "wilson loop", "z2")),
    _ref("Soluyanov2011b", """
@article{Soluyanov2011b,
  author  = {Soluyanov, Alexey A. and Vanderbilt, David},
  title   = {Wannier representation of {$\\mathbb{Z}_2$} topological insulators},
  journal = {Phys. Rev. B},
  volume  = {83},
  pages   = {035108},
  year    = {2011},
  doi     = {10.1103/PhysRevB.83.035108}
}""", "why the Z2 index comes from the hybrid Wannier centers and not from maximally "
         "localized functions (get_z2_invariant)",
         verified=True, topics=("wannier", "z2")),
    _ref("Fu2007", """
@article{Fu2007,
  author  = {Fu, Liang and Kane, C. L.},
  title   = {Topological insulators with inversion symmetry},
  journal = {Phys. Rev. B},
  volume  = {76},
  pages   = {045302},
  year    = {2007},
  doi     = {10.1103/PhysRevB.76.045302}
}""", "the parity criterion for the Z2 index (get_z2_invariant(method='parity'))",
         verified=True, topics=("z2", "parity")),
    _ref("Kane2005", """
@article{Kane2005,
  author  = {Kane, C. L. and Mele, E. J.},
  title   = {{$Z_2$} Topological Order and the Quantum Spin {H}all Effect},
  journal = {Phys. Rev. Lett.},
  volume  = {95},
  pages   = {146802},
  year    = {2005},
  doi     = {10.1103/PhysRevLett.95.146802}
}""", "the Z2 invariant and the lattice model the Z2 gates are built on",
         verified=True, topics=("z2",)),
    _ref("Bernevig2006", """
@article{Bernevig2006,
  author  = {Bernevig, B. Andrei and Hughes, Taylor L. and Zhang, Shou-Cheng},
  title   = {Quantum Spin {H}all Effect and Topological Phase Transition in {HgTe}
             Quantum Wells},
  journal = {Science},
  volume  = {314},
  pages   = {1757--1761},
  year    = {2006},
  doi     = {10.1126/science.1133734}
}""", "the four-band model the Z2 gates are built on",
         verified=True, topics=("z2",)),
    _ref("Zhang2009", """
@article{Zhang2009,
  author  = {Zhang, Haijun and Liu, Chao-Xing and Qi, Xiao-Liang and Dai, Xi and
             Fang, Zhong and Zhang, Shou-Cheng},
  title   = {Topological insulators in {Bi$_2$Se$_3$}, {Bi$_2$Te$_3$} and
             {Sb$_2$Te$_3$} with a single {D}irac cone on the surface},
  journal = {Nat. Phys.},
  volume  = {5},
  pages   = {438--442},
  year    = {2009},
  doi     = {10.1038/nphys1270}
}""", "bulk Bi2Se3 as the Z2 = 1 test crystal of the spin-orbit datasets",
         verified=True, topics=("z2",)),
    _ref("Nakajima1963", """
@article{Nakajima1963,
  author  = {Nakajima, S.},
  title   = {The crystal structure of {Bi$_2$Te$_{3-x}$Se$_x$}},
  journal = {J. Phys. Chem. Solids},
  volume  = {24},
  pages   = {479--485},
  year    = {1963},
  doi     = {10.1016/0022-3697(63)90207-5}
}""", "the experimental R-3m structure of bulk Bi2Se3 (the companion cell of the Z2 test)",
         verified=True, topics=("z2",)),
    _ref("Fukui2005", """
@article{Fukui2005,
  author  = {Fukui, Takahiro and Hatsugai, Yasuhiro and Suzuki, Hiroshi},
  title   = {Chern Numbers in Discretized {B}rillouin Zone: Efficient Method of
             Computing (Spin) {H}all Conductances},
  journal = {J. Phys. Soc. Jpn.},
  volume  = {74},
  pages   = {1674--1677},
  year    = {2005},
  doi     = {10.1143/JPSJ.74.1674}
}""", "the lattice Berry curvature and Chern number (get_berry_curvature, "
         "get_chern_number)", verified=True, topics=("berry phase", "chern number")),
    _ref("Thouless1982", """
@article{Thouless1982,
  author  = {Thouless, D. J. and Kohmoto, M. and Nightingale, M. P. and
             den Nijs, M.},
  title   = {Quantized {H}all Conductance in a Two-Dimensional Periodic Potential},
  journal = {Phys. Rev. Lett.},
  volume  = {49},
  pages   = {405--408},
  year    = {1982},
  doi     = {10.1103/PhysRevLett.49.405}
}""", "the quantized Hall conductivity of an insulator "
         "(get_anomalous_hall_conductivity)",
         verified=True, topics=("berry phase", "anomalous hall")),
    _ref("Xiao2010", """
@article{Xiao2010,
  author  = {Xiao, Di and Chang, Ming-Che and Niu, Qian},
  title   = {Berry phase effects on electronic properties},
  journal = {Rev. Mod. Phys.},
  volume  = {82},
  pages   = {1959--2007},
  year    = {2010},
  doi     = {10.1103/RevModPhys.82.1959}
}""", "the Berry curvature and its Hall conductivity, the sign convention "
         "(get_berry_curvature, get_anomalous_hall_conductivity)",
         verified=True, topics=("berry phase", "anomalous hall")),
    _ref("Vanderbilt2000", """
@article{Vanderbilt2000,
  author  = {Vanderbilt, D.},
  title   = {Berry-phase theory of proper piezoelectric response},
  journal = {J. Phys. Chem. Solids},
  volume  = {61},
  pages   = {147--151},
  year    = {2000},
  doi     = {10.1016/S0022-3697(99)00273-5}
}""", "the proper piezoelectric tensor (get_piezoelectric_tensor)",
         verified=True, topics=("polarization", "piezoelectric")),
    _ref("Gonze1997", """
@article{Gonze1997,
  author  = {Gonze, Xavier and Lee, Changyol},
  title   = {Dynamical matrices, Born effective charges, dielectric permittivity tensors, and interatomic force constants from density-functional perturbation theory},
  journal = {Phys. Rev. B},
  volume  = {55},
  pages   = {10355--10368},
  year    = {1997},
  doi     = {10.1103/PhysRevB.55.10355}
}""", "Born effective charges, force constants and relaxed-ion internal-strain response (get_born_effective_charges, get_piezoelectric_tensor)",
         verified=True, topics=("polarization", "born charges")),
    _ref("Souza2002", """
@article{Souza2002,
  author  = {Souza, Ivo and {\\'I}{\\~n}iguez, Jorge and Vanderbilt, David},
  title   = {First-Principles Approach to Insulators in Finite Electric
             Fields},
  journal = {Phys. Rev. Lett.},
  volume  = {89},
  pages   = {117602},
  year    = {2002},
  doi     = {10.1103/PhysRevLett.89.117602}
}""", "the Berry-phase finite electric field (electric_field on a crystal)",
         verified=True, topics=("polarization", "electric field")),
    _ref("Umari2002", """
@article{Umari2002,
  author  = {Umari, Paolo and Pasquarello, Alfredo},
  title   = {Ab initio Molecular Dynamics in a Finite Homogeneous Electric
             Field},
  journal = {Phys. Rev. Lett.},
  volume  = {89},
  pages   = {157602},
  year    = {2002},
  doi     = {10.1103/PhysRevLett.89.157602}
}""", "the Berry-phase finite electric field (electric_field on a crystal)",
         verified=True, topics=("polarization", "electric field")),
    _ref("Marzari1997", """
@article{Marzari1997,
  author  = {Marzari, Nicola and Vanderbilt, David},
  title   = {Maximally localized generalized {W}annier functions for composite
             energy bands},
  journal = {Phys. Rev. B},
  volume  = {56},
  pages   = {12847--12865},
  year    = {1997},
  doi     = {10.1103/PhysRevB.56.12847}
}""", "maximally localized Wannier functions (wannier)",
         verified=True, topics=("wannier",)),
    _ref("Marzari2012", """
@article{Marzari2012,
  author  = {Marzari, Nicola and Mostofi, Arash A. and Yates, Jonathan R. and
             Souza, Ivo and Vanderbilt, David},
  title   = {Maximally localized {W}annier functions: {T}heory and
             applications},
  journal = {Rev. Mod. Phys.},
  volume  = {84},
  pages   = {1419--1475},
  year    = {2012},
  doi     = {10.1103/RevModPhys.84.1419}
}""", "the review of maximally localized Wannier functions (wannier)",
         verified=True, topics=("wannier",)),
    _ref("Souza2001", """
@article{Souza2001,
  author  = {Souza, Ivo and Marzari, Nicola and Vanderbilt, David},
  title   = {Maximally localized {W}annier functions for entangled energy
             bands},
  journal = {Phys. Rev. B},
  volume  = {65},
  pages   = {035109},
  year    = {2001},
  doi     = {10.1103/PhysRevB.65.035109}
}""", "the disentanglement of entangled bands (wannier with windows)",
         verified=True, topics=("wannier",)),
    _ref("Pipek1989", """
@article{Pipek1989,
  author  = {Pipek, J{\\'a}nos and Mezey, Paul G.},
  title   = {A fast intrinsic localization procedure applicable for {\\it ab initio}
             and semiempirical linear combination of atomic orbital wave functions},
  journal = {J. Chem. Phys.},
  volume  = {90},
  pages   = {4916--4926},
  year    = {1989},
  doi     = {10.1063/1.456588}
}""", "intrinsic atomic-population localization (Pipek-Mezey)",
         verified=False, topics=("wannier",)),
    _ref("Jonsson2017", """
@article{Jonsson2017,
  author  = {J{\\'o}nsson, Elvar {\\"O}. and Lehtola, Susi and Puska, Martti and
             J{\\'o}nsson, Hannes},
  title   = {Theory and application of generalized {P}ipek--{M}ezey {W}annier
             functions},
  journal = {J. Chem. Theory Comput.},
  volume  = {13},
  pages   = {460--474},
  year    = {2017},
  doi     = {10.1021/acs.jctc.6b00809}
}""", "periodic generalized Pipek-Mezey Wannier functions "
         "(wannier localization='populations')",
         verified=False, topics=("wannier",)),
    _ref("Wang2006", """
@article{Wang2006,
  author  = {Wang, Xinjie and Yates, Jonathan R. and Souza, Ivo and
             Vanderbilt, David},
  title   = {{{\\it Ab initio}} calculation of the anomalous {H}all
             conductivity by {W}annier interpolation},
  journal = {Phys. Rev. B},
  volume  = {74},
  pages   = {195118},
  year    = {2006},
  doi     = {10.1103/PhysRevB.74.195118}
}""", "Wannier-interpolated anomalous Hall conductivity and band-sum Berry curvature",
         verified=False, topics=("wannier", "topology")),
    _ref("Thouless1984", """
@article{Thouless1984,
  author  = {Thouless, D. J.},
  title   = {{W}annier functions for magnetic sub-bands},
  journal = {J. Phys. C: Solid State Phys.},
  volume  = {17},
  pages   = {L325--L327},
  year    = {1984},
  doi     = {10.1088/0022-3719/17/12/003}
}""", "topological obstruction to exponentially localized Wannier functions "
         "in Chern bands",
         verified=False, topics=("wannier", "topology")),
    _ref("Brouder2007", """
@article{Brouder2007,
  author  = {Brouder, Christian and Panati, Gianluca and Calandra, Matteo and
             Mourougane, Christophe and Marzari, Nicola},
  title   = {Exponential localization of {W}annier functions in insulators},
  journal = {Phys. Rev. Lett.},
  volume  = {98},
  pages   = {046402},
  year    = {2007},
  doi     = {10.1103/PhysRevLett.98.046402}
}""", "Chern obstruction for exponentially localized Wannier functions in 2D and 3D",
         verified=False, topics=("wannier", "topology")),
    _ref("Aryasetiawan2004", """
@article{Aryasetiawan2004,
  author  = {Aryasetiawan, F. and Imada, M. and Georges, A. and Kotliar, G.
             and Biermann, S. and Lichtenstein, A. I.},
  title   = {Frequency-dependent local interactions and low-energy effective
             models from electronic structure calculations},
  journal = {Phys. Rev. B},
  volume  = {70},
  pages   = {195104},
  year    = {2004},
  doi     = {10.1103/PhysRevB.70.195104}
}""", "the constrained random-phase approximation (downfold screening)",
         verified=True, topics=("wannier", "screening")),
    _ref("Sasioglu2011", """
@article{Sasioglu2011,
  author  = {{\\c{S}}a{\\c{s}}{\\i}o{\\u{g}}lu, E. and Friedrich, C. and
             Bl{\\"u}gel, S.},
  title   = {Effective {C}oulomb interaction in transition metals from
             constrained random-phase approximation},
  journal = {Phys. Rev. B},
  volume  = {83},
  pages   = {121101},
  year    = {2011},
  doi     = {10.1103/PhysRevB.83.121101}
}""", "the projector-weighted constrained RPA for entangled bands "
         "(downfold screening)",
         verified=True, topics=("wannier", "screening")),
    _ref("Spencer2008", """
@article{Spencer2008,
  author  = {Spencer, James and Alavi, Ali},
  title   = {Efficient calculation of the exact exchange energy in periodic
             systems using a truncated {C}oulomb potential},
  journal = {Phys. Rev. B},
  volume  = {77},
  pages   = {193110},
  year    = {2008},
  doi     = {10.1103/PhysRevB.77.193110}
}""", "the truncated Coulomb interaction of the downfolded fragment",
         verified=True, topics=("wannier",)),
    _ref("Sayfutyarova2017", """
@article{Sayfutyarova2017,
  author  = {Sayfutyarova, Elvira R. and Sun, Qiming and Chan, Garnet
             Kin-Lic and Knizia, Gerald},
  title   = {Automated Construction of Molecular Active Spaces from Atomic
             Valence Orbitals},
  journal = {J. Chem. Theory Comput.},
  volume  = {13},
  pages   = {4063--4078},
  year    = {2017},
  doi     = {10.1021/acs.jctc.7b00128}
}""", "the projection onto target atomic orbitals (projectability "
         "windows, wannier windows='auto')",
         verified=True, topics=("wannier", "selection")),
    _ref("Qiao2023", """
@article{Qiao2023,
  author  = {Qiao, Junfeng and Pizzi, Giovanni and Marzari, Nicola},
  title   = {Projectability disentanglement for accurate and automated
             electronic-structure {H}amiltonians},
  journal = {npj Comput. Mater.},
  volume  = {9},
  pages   = {208},
  year    = {2023},
  doi     = {10.1038/s41524-023-01146-w}
}""", "states chosen by projectability for the disentanglement "
         "(wannier windows='auto' or 'rpa')",
         verified=True, topics=("wannier", "selection")),
    _ref("Damle2017", """
@article{Damle2017,
  author  = {Damle, Anil and Lin, Lin and Ying, Lexing},
  title   = {{SCDM-k}: Localized orbitals for solids via selected columns of
             the density matrix},
  journal = {J. Comput. Phys.},
  volume  = {334},
  pages   = {1--15},
  year    = {2017},
  doi     = {10.1016/j.jcp.2016.12.053}
}""", "selected columns of the density matrix for crystals "
         "(wannier windows='scdm')",
         verified=True, topics=("wannier", "selection")),
    _ref("Damle2018", """
@article{Damle2018,
  author  = {Damle, Anil and Lin, Lin},
  title   = {Disentanglement via Entanglement: A Unified Method for {W}annier
             Localization},
  journal = {Multiscale Model. Simul.},
  volume  = {16},
  pages   = {1392--1410},
  year    = {2018},
  doi     = {10.1137/17M1129696}
}""", "the erfc-weighted quasi-density matrix for entangled bands "
         "(wannier windows='scdm')",
         verified=True, topics=("wannier", "selection")),
    _ref("Vitale2020", """
@article{Vitale2020,
  author  = {Vitale, Valerio and Pizzi, Giovanni and Marrazzo, Antimo and
             Yates, Jonathan R. and Marzari, Nicola and Mostofi, Arash A.},
  title   = {Automated high-throughput {W}annierisation},
  journal = {npj Comput. Mater.},
  volume  = {6},
  pages   = {66},
  year    = {2020},
  doi     = {10.1038/s41524-020-0312-y}
}""", "the SCDM erfc parameters fitted to the projectability "
         "(wannier windows='scdm' without mu and sigma)",
         verified=True, topics=("wannier", "selection")),
    _ref("Scuseria2008", """
@article{Scuseria2008,
  author  = {Scuseria, Gustavo E. and Henderson, Thomas M. and Sorensen,
             Danny C.},
  title   = {The ground state correlation energy of the random phase
             approximation from a ring coupled cluster doubles approach},
  journal = {J. Chem. Phys.},
  volume  = {129},
  pages   = {231101},
  year    = {2008},
  doi     = {10.1063/1.3043729}
}""", "direct RPA as ring coupled-cluster doubles (the amplitudes of "
         "natural_orbitals(method='rpa'))",
         verified=True, topics=("rpa", "selection")),
    _ref("Furche2008", """
@article{Furche2008,
  author  = {Furche, Filipp},
  title   = {Developing the random phase approximation into a practical
             post-{K}ohn-{S}ham correlation model},
  journal = {J. Chem. Phys.},
  volume  = {129},
  pages   = {114105},
  year    = {2008},
  doi     = {10.1063/1.2977789}
}""", "the RPA correlation energy from the excitation energies and the "
         "imaginary-frequency polarizability (natural_orbitals checks)",
         verified=True, topics=("rpa",)),
    _ref("Ning2022", """
@article{Ning2022,
  author  = {Ning, Jinliang and Kothakonda, Manish and Furness, James W. and
             Kaplan, Aaron D. and Ehlert, Sebastian and Brandenburg, Jan Gerit
             and Perdew, John P. and Sun, Jianwei},
  title   = {Workhorse minimally empirical dispersion-corrected density
             functional with tests for weakly bound systems: {r$^2$SCAN+rVV10}},
  journal = {Phys. Rev. B},
  volume  = {106},
  pages   = {075422},
  year    = {2022},
  doi     = {10.1103/PhysRevB.106.075422}
}""", "r2SCAN+rVV10, b = 11.95 (xc='r2scan+rvv10')", verified=True,
         topics=("xc", "dispersion")),
    _ref("Heyd2003", """
@article{Heyd2003,
  author  = {Heyd, Jochen and Scuseria, Gustavo E. and Ernzerhof, Matthias},
  title   = {Hybrid functionals based on a screened {Coulomb} potential},
  journal = {J. Chem. Phys.},
  volume  = {118},
  pages   = {8207--8215},
  year    = {2003},
  note    = {Erratum: J. Chem. Phys. 124, 219906 (2006)},
  doi     = {10.1063/1.1564060}
}""", "the screened hybrid and its short-range exchange hole (xc='hse06')",
         verified=True, topics=("xc", "hybrid")),
    _ref("Krukau2006", """
@article{Krukau2006,
  author  = {Krukau, Aliaksandr V. and Vydrov, Oleg A. and Izmaylov, Artur F.
             and Scuseria, Gustavo E.},
  title   = {Influence of the exchange screening parameter on the performance
             of screened hybrid functionals},
  journal = {J. Chem. Phys.},
  volume  = {125},
  pages   = {224106},
  year    = {2006},
  doi     = {10.1063/1.2404663}
}""", "the HSE06 screening parameter omega = 0.11 (xc='hse06')",
         verified=True, topics=("xc", "hybrid")),
    _ref("Paier2005", """
@article{Paier2005,
  author  = {Paier, Joachim and Hirschl, Robin and Marsman, Martijn
             and Kresse, Georg},
  title   = {The {Perdew-Burke-Ernzerhof} exchange-correlation functional
             applied to the {G2-1} test set using a plane-wave basis set},
  journal = {J. Chem. Phys.},
  volume  = {122},
  pages   = {234102},
  year    = {2005},
  doi     = {10.1063/1.1926272}
}""", "exact exchange in the projector augmented-wave method: the "
         "one-center correction of a PAW-LCAO hybrid",
         verified=True, topics=("xc", "hybrid", "paw")),
    _ref("Tkatchenko2009", """
@article{Tkatchenko2009,
  author  = {Tkatchenko, Alexandre and Scheffler, Matthias},
  title   = {Accurate Molecular Van Der Waals Interactions from Ground-State
             Electron Density and Free-Atom Reference Data},
  journal = {Phys. Rev. Lett.},
  volume  = {102},
  pages   = {073005},
  year    = {2009},
  doi     = {10.1103/PhysRevLett.102.073005}
}""", "the Tkatchenko-Scheffler dispersion method (vdw='ts')", verified=True,
         topics=("dispersion",)),
    _ref("Mermin1965", """
@article{Mermin1965,
  author  = {Mermin, N. David},
  title   = {Thermal Properties of the Inhomogeneous Electron Gas},
  journal = {Phys. Rev.},
  volume  = {137},
  pages   = {A1441--A1443},
  year    = {1965},
  doi     = {10.1103/PhysRev.137.A1441}
}""", "finite-temperature (smeared) Kohn-Sham occupations", verified=True,
         topics=("dft", "smearing")),
    _ref("MethfesselPaxton1989", """
@article{MethfesselPaxton1989,
  author  = {Methfessel, M. and Paxton, A. T.},
  title   = {High-precision sampling for {Brillouin}-zone integration in
             metals},
  journal = {Phys. Rev. B},
  volume  = {40},
  pages   = {3616--3621},
  year    = {1989},
  doi     = {10.1103/PhysRevB.40.3616}
}""", "Methfessel-Paxton smearing (smearing='methfessel-paxton')",
         verified=True, topics=("dft", "smearing")),
    _ref("Kerker1981", """
@article{Kerker1981,
  author  = {Kerker, G. P.},
  title   = {Efficient iteration scheme for self-consistent pseudopotential
             calculations},
  journal = {Phys. Rev. B},
  volume  = {23},
  pages   = {3082--3084},
  year    = {1981},
  doi     = {10.1103/PhysRevB.23.3082}
}""", "the Kerker preconditioner of the periodic density mixing",
         verified=True, topics=("dft", "mixing")),
    _ref("Wecker2015", """
@article{Wecker2015,
  author  = {Wecker, Dave and Hastings, Matthew B. and Troyer, Matthias},
  title   = {Progress towards practical quantum variational algorithms},
  journal = {Phys. Rev. A},
  volume  = {92},
  pages   = {042303},
  year    = {2015},
  doi     = {10.1103/PhysRevA.92.042303}
}""", "Hamiltonian variational ansatz", verified=True,
         topics=("hva", "vqe")),
    _ref("Grimsley2019", """
@article{Grimsley2019,
  author  = {Grimsley, Harper R. and Economou, Sophia E. and Barnes, Edwin and
             Mayhall, Nicholas J.},
  title   = {An adaptive variational algorithm for exact molecular simulations
             on a quantum computer},
  journal = {Nat. Commun.},
  volume  = {10},
  pages   = {3007},
  year    = {2019},
  doi     = {10.1038/s41467-019-10988-2}
}""", "ADAPT-VQE; also the fermionic operator pool", topics=("adapt", "pool")),
    _ref("Peruzzo2014", """
@article{Peruzzo2014,
  author  = {Peruzzo, Alberto and McClean, Jarrod and Shadbolt, Peter and
             Yung, Man-Hong and Zhou, Xiao-Qi and Love, Peter J. and
             Aspuru-Guzik, Al{\\'a}n and O'Brien, Jeremy L.},
  title   = {A variational eigenvalue solver on a photonic quantum processor},
  journal = {Nat. Commun.},
  volume  = {5},
  pages   = {4213},
  year    = {2014},
  doi     = {10.1038/ncomms5213}
}""", "the variational quantum eigensolver", verified=True, topics=("vqe",)),
    _ref("Romero2019", """
@article{Romero2019,
  author  = {Romero, Jonathan and Babbush, Ryan and McClean, Jarrod R. and
             Hempel, Cornelius and Love, Peter J. and Aspuru-Guzik, Al{\\'a}n},
  title   = {Strategies for quantum computing molecular energies using the
             unitary coupled cluster ansatz},
  journal = {Quantum Sci. Technol.},
  volume  = {4},
  pages   = {014008},
  year    = {2019},
  doi     = {10.1088/2058-9565/aad3e4}
}""", "the UCCSD ansatz", verified=True, topics=("uccsd",)),
    _ref("Higgott2019", """
@article{Higgott2019,
  author  = {Higgott, Oscar and Wang, Daochen and Brierley, Stephen},
  title   = {Variational quantum computation of excited states},
  journal = {Quantum},
  volume  = {3},
  pages   = {156},
  year    = {2019},
  doi     = {10.22331/q-2019-07-01-156}
}""", "excited states by variational quantum deflation (energy_levels)",
         verified=True, topics=("deflation",)),
    _ref("Nakanishi2019", """
@article{Nakanishi2019,
  author  = {Nakanishi, Ken M. and Mitarai, Kosuke and Fujii, Keisuke},
  title   = {Subspace-search variational quantum eigensolver for excited states},
  journal = {Phys. Rev. Res.},
  volume  = {1},
  pages   = {033062},
  year    = {2019},
  doi     = {10.1103/PhysRevResearch.1.033062}
}""", "the subspace-search solvers", verified=True, topics=("subspace",)),
    _ref("Metropolis1953", """
@article{Metropolis1953,
  author  = {Metropolis, Nicholas and Rosenbluth, Arianna W. and
             Rosenbluth, Marshall N. and Teller, Augusta H. and Teller, Edward},
  title   = {Equation of state calculations by fast computing machines},
  journal = {J. Chem. Phys.},
  volume  = {21},
  pages   = {1087},
  year    = {1953},
  doi     = {10.1063/1.1699114}
}""", "the Metropolis acceptance of the VASQA architecture chain",
         verified=True, topics=("vasqa",)),
    _ref("Hastings1970", """
@article{Hastings1970,
  author  = {Hastings, W. K.},
  title   = {Monte {C}arlo sampling methods using {M}arkov chains and their
             applications},
  journal = {Biometrika},
  volume  = {57},
  pages   = {97},
  year    = {1970},
  doi     = {10.1093/biomet/57.1.97}
}""", "the proposal-ratio correction of the VASQA architecture chain",
         verified=True, topics=("vasqa",)),
    _ref("Kirkpatrick1983", """
@article{Kirkpatrick1983,
  author  = {Kirkpatrick, S. and Gelatt, C. D. and Vecchi, M. P.},
  title   = {Optimization by simulated annealing},
  journal = {Science},
  volume  = {220},
  pages   = {671},
  year    = {1983},
  doi     = {10.1126/science.220.4598.671}
}""", "the annealed architecture temperature of VASQA", verified=True,
         topics=("vasqa",)),
    _ref("Hukushima1996", """
@article{Hukushima1996,
  author  = {Hukushima, Koji and Nemoto, Koji},
  title   = {Exchange {M}onte {C}arlo method and application to spin glass
             simulations},
  journal = {J. Phys. Soc. Jpn.},
  volume  = {65},
  pages   = {1604},
  year    = {1996},
  doi     = {10.1143/JPSJ.65.1604}
}""", "the replica exchange of the VASQA architecture chain (replicas > 1)",
         verified=False, topics=("vasqa",)),
    _ref("Gilmer2017", """
@inproceedings{Gilmer2017,
  author    = {Gilmer, Justin and Schoenholz, Samuel S. and Riley, Patrick F.
               and Vinyals, Oriol and Dahl, George E.},
  title     = {Neural message passing for quantum chemistry},
  booktitle = {Proceedings of the 34th International Conference on Machine
               Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {70},
  pages     = {1263--1272},
  year      = {2017}
}""", "the Hamiltonian message-passing network of VALSQA's proposal",
         verified=False, topics=("vasqa",)),
    _ref("Kitaev1995", """
@misc{Kitaev1995,
  author        = {Kitaev, A. Yu.},
  title         = {Quantum measurements and the {A}belian stabilizer problem},
  year          = {1995},
  eprint        = {quant-ph/9511026},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.quant-ph/9511026}
}""", "quantum phase estimation", verified=True, topics=("qpe",)),
    _ref("AspuruGuzik2005", """
@article{AspuruGuzik2005,
  author  = {Aspuru-Guzik, Al{\\'a}n and Dutoi, Anthony D. and Love, Peter J.
             and Head-Gordon, Martin},
  title   = {Simulated quantum computation of molecular energies},
  journal = {Science},
  volume  = {309},
  pages   = {1704--1707},
  year    = {2005},
  doi     = {10.1126/science.1113479}
}""", "phase estimation applied to molecular energies", verified=True,
         topics=("qpe",)),
    _ref("Sim2019", """
@article{Sim2019,
  author  = {Sim, Sukin and Johnson, Peter D. and Aspuru-Guzik, Al{\\'a}n},
  title   = {Expressibility and entangling capability of parameterized quantum
             circuits for hybrid quantum-classical algorithms},
  journal = {Adv. Quantum Technol.},
  volume  = {2},
  pages   = {1900070},
  year    = {2019},
  doi     = {10.1002/qute.201900070}
}""", "the expressibility diagnostic", verified=True,
         topics=("expressivity",)),
    _ref("BeebeLinderberg1977", """
@article{BeebeLinderberg1977,
  author  = {Beebe, Nelson H. F. and Linderberg, Jan},
  title   = {Simplifications in the generation and transformation of
             two-electron integrals in molecular calculations},
  journal = {Int. J. Quantum Chem.},
  volume  = {12},
  pages   = {683--705},
  year    = {1977},
  doi     = {10.1002/qua.560120408}
}""", "Cholesky-factored two-electron integrals (two_body cholesky)",
         verified=True, topics=("cholesky", "integrals")),
    _ref("Koch2003", """
@article{Koch2003,
  author  = {Koch, Henrik and S{\\'a}nchez de Mer{\\'a}s, Alfredo and
             Pedersen, Thomas Bondo},
  title   = {Reduced scaling in electronic structure calculations using
             {C}holesky decompositions},
  journal = {J. Chem. Phys.},
  volume  = {118},
  pages   = {9481--9484},
  year    = {2003},
  doi     = {10.1063/1.1578621}
}""", "Cholesky-factored two-electron integrals (two_body cholesky)",
         verified=True, topics=("cholesky", "integrals")),
    _ref("Folkestad2019", """
@article{Folkestad2019,
  author  = {Folkestad, Sarai D. and Kj{\\o}nstad, Eirik F. and Koch, Henrik},
  title   = {An efficient algorithm for {C}holesky decomposition of electron
             repulsion integrals},
  journal = {J. Chem. Phys.},
  volume  = {150},
  pages   = {194112},
  year    = {2019},
  doi     = {10.1063/1.5083802}
}""", "the batched two-step pivots of the Cholesky integrals (two_body "
         "cholesky)", verified=True, topics=("cholesky", "integrals")),
    _ref("Aquilante2008", """
@article{Aquilante2008,
  author  = {Aquilante, Francesco and Lindh, Roland and Pedersen, Thomas
             Bondo},
  title   = {Analytic derivatives for the {C}holesky representation of the
             two-electron integrals},
  journal = {J. Chem. Phys.},
  volume  = {129},
  pages   = {034106},
  year    = {2008},
  doi     = {10.1063/1.2955755}
}""", "fixed Cholesky pivots as a Coulomb-metric fitting basis, smooth in "
         "the nuclear positions (two_body cholesky forces)", verified=True,
         topics=("cholesky", "integrals", "forces")),
    _ref("HandySchaefer1984", """
@article{HandySchaefer1984,
  author  = {Handy, Nicholas C. and Schaefer, III, Henry F.},
  title   = {On the evaluation of analytic energy derivatives for correlated
             wave functions},
  journal = {J. Chem. Phys.},
  volume  = {81},
  pages   = {5031--5033},
  year    = {1984},
  doi     = {10.1063/1.447489}
}""", "the z-vector: one linear solve replaces a response equation per nuclear "
         "coordinate (the orbital response of active-space forces, and the "
         "parameter z-vector of the variational force's Lagrangian correction)",
         topics=("forces",)),
    _ref("Helgaker1989", """
@article{Helgaker1989,
  author  = {Helgaker, Trygve and J{\\o}rgensen, Poul},
  title   = {Configuration-interaction energy derivatives in a fully
             variational formulation},
  journal = {Theor. Chim. Acta},
  volume  = {75},
  pages   = {111--127},
  year    = {1989},
  doi     = {10.1007/BF00527713}
}""", "the Lagrangian formulation of energy derivatives: the stationarity "
         "conditions added with multipliers make the energy variational in every "
         "parameter (the residual-gradient correction of variational forces)",
         verified=True, topics=("forces",)),
    _ref("Mitarai2020", """
@article{Mitarai2020,
  author  = {Mitarai, Kosuke and Nakagawa, Yuya O. and Mizukami, Wataru},
  title   = {Theory of analytical energy derivatives for the variational
             quantum eigensolver},
  journal = {Phys. Rev. Res.},
  volume  = {2},
  pages   = {013129},
  year    = {2020},
  doi     = {10.1103/PhysRevResearch.2.013129}
}""", "analytic energy derivatives of a variational quantum state, with the "
         "response of its parameters and orbitals (variational forces)",
         verified=True, topics=("forces",)),
    _ref("Pople1979", """
@article{Pople1979,
  author  = {Pople, J. A. and Krishnan, R. and Schlegel, H. B. and Binkley, J. S.},
  title   = {Derivative studies in Hartree-Fock and M{\\o}ller-Plesset theories},
  journal = {Int. J. Quantum Chem.},
  volume  = {16},
  number  = {S13},
  pages   = {225--241},
  year    = {1979},
  doi     = {10.1002/qua.560160825}
}""", "the coupled-perturbed Hartree-Fock response and the MP2 gradient theory of the "
         "orbital response in the analytic variational forces",
         verified=True, topics=("forces",)),
    _ref("GerrattMills1968", """
@article{GerrattMills1968,
  author  = {Gerratt, J. and Mills, I. M.},
  title   = {Force constants and dipole-moment derivatives of molecules from
             perturbed {Hartree}-{Fock} calculations. {I}},
  journal = {J. Chem. Phys.},
  volume  = {49},
  number  = {4},
  pages   = {1719--1729},
  year    = {1968},
  doi     = {10.1063/1.1670299}
}""", "the coupled-perturbed Hartree-Fock equations of the orbital response in the "
         "analytic variational forces",
         verified=True, topics=("forces",)),
    _ref("Pulay1969", """
@article{Pulay1969,
  author  = {Pulay, P.},
  title   = {Ab initio calculation of force constants and equilibrium
             geometries in polyatomic molecules. {I}. {T}heory},
  journal = {Mol. Phys.},
  volume  = {17},
  pages   = {197--204},
  year    = {1969},
  doi     = {10.1080/00268976900100941}
}""", "the basis-function (Pulay) term of the nuclear gradient with "
         "atom-centered orbitals", topics=("forces",)),
    _ref("Dudarev1998", """
@article{Dudarev1998,
  author  = {Dudarev, S. L. and Botton, G. A. and Savrasov, S. Y. and
             Humphreys, C. J. and Sutton, A. P.},
  title   = {Electron-energy-loss spectra and the structural stability of
             nickel oxide: an {LSDA+U} study},
  journal = {Phys. Rev. B},
  volume  = {57},
  pages   = {1505--1509},
  year    = {1998},
  doi     = {10.1103/PhysRevB.57.1505}
}""", "the on-site Hubbard correction (hubbard_u) of a Kohn-Sham calculation",
         verified=True, topics=("dft", "hubbard")),
    _ref("Liechtenstein1995", """
@article{Liechtenstein1995,
  author  = {Liechtenstein, A. I. and Anisimov, V. I. and Zaanen, J.},
  title   = {Density-functional theory and strong interactions: Orbital ordering in {Mott-Hubbard} insulators},
  journal = {Phys. Rev. B},
  volume  = {52},
  pages   = {R5467--R5470},
  year    = {1995},
  doi     = {10.1103/PhysRevB.52.R5467}
}""", "the rotationally invariant DFT+U method with Slater integrals (Liechtenstein form)",
         verified=True, topics=("dft", "hubbard")),
    _ref("Cococcioni2005", """
@article{Cococcioni2005,
  author  = {Cococcioni, M. and de Gironcoli, S.},
  title   = {Linear response approach to the calculation of the effective interaction parameters in the {LDA+U} method},
  journal = {Phys. Rev. B},
  volume  = {71},
  pages   = {035105},
  year    = {2005},
  doi     = {10.1103/PhysRevB.71.035105}
}""", "the linear response determination of Hubbard parameters",
         verified=True, topics=("dft", "hubbard", "response")),
    _ref("Motta2021", """
@article{Motta2021,
  author  = {Motta, Mario and Ye, Erika and McClean, Jarrod R. and Li, Zhendong
             and Minnich, Austin J. and Babbush, Ryan and Chan, Garnet Kin-Lic},
  title   = {Low rank representations for quantum simulation of electronic
             structure},
  journal = {npj Quantum Inf.},
  volume  = {7},
  pages   = {83},
  year    = {2021},
  doi     = {10.1038/s41534-021-00416-z}
}""", "the double factorization of the two-body operator behind "
         "measurement_scheme='double-factorized'", verified=True,
         topics=("measurement", "double_factorization")),
    _ref("Peng2017", """
@article{Peng2017,
  author  = {Peng, Bo and Kowalski, Karol},
  title   = {Highly efficient and scalable compound decomposition of two-electron
             integral tensor and its application in coupled cluster calculations},
  journal = {J. Chem. Theory Comput.},
  volume  = {13},
  pages   = {4179--4192},
  year    = {2017},
  doi     = {10.1021/acs.jctc.7b00605}
}""", "the second (eigen) factorization of each Cholesky vector behind "
         "two_body representation 'double-factorized'", verified=False,
         topics=("double_factorization",)),
    _ref("vonBurg2021", """
@article{vonBurg2021,
  author  = {von Burg, Vera and Low, Guang Hao and H{\"a}ner, Thomas and
             Steiger, Damian S. and Reiher, Markus and Roetteler, Martin and
             Troyer, Matthias},
  title   = {Quantum computing enhanced computational catalysis},
  journal = {Phys. Rev. Res.},
  volume  = {3},
  pages   = {033055},
  year    = {2021},
  doi     = {10.1103/PhysRevResearch.3.033055}
}""", "the truncated double-factorized Hamiltonian behind two_body representation "
         "'double-factorized'", verified=False, topics=("double_factorization",)),
    _ref("Huggins2021", """
@article{Huggins2021,
  author  = {Huggins, William J. and McClean, Jarrod R. and Rubin, Nicholas C.
             and Jiang, Zhang and Wiebe, Nathan and Whaley, K. Birgitta and
             Babbush, Ryan},
  title   = {Efficient and noise resilient measurements for quantum chemistry
             on near-term quantum computers},
  journal = {npj Quantum Inf.},
  volume  = {7},
  pages   = {23},
  year    = {2021},
  doi     = {10.1038/s41534-020-00341-7}
}""", "measuring an energy in the bases of a factorized Hamiltonian "
         "(measurement_scheme='double-factorized')", verified=True,
         topics=("measurement", "double_factorization")),
    _ref("Kivlichan2018", """
@article{Kivlichan2018,
  author  = {Kivlichan, Ian D. and McClean, Jarrod and Wiebe, Nathan and
             Gidney, Craig and Aspuru-Guzik, Al{\\'a}n and Chan, Garnet Kin-Lic
             and Babbush, Ryan},
  title   = {Quantum simulation of electronic structure with linear depth and
             connectivity},
  journal = {Phys. Rev. Lett.},
  volume  = {120},
  pages   = {110501},
  year    = {2018},
  doi     = {10.1103/PhysRevLett.120.110501}
}""", "the Givens rotations on neighboring modes that change the measurement "
         "basis of measurement_scheme='double-factorized'", verified=True,
         topics=("measurement", "double_factorization", "givens")),
    # ---- numerical methods the engine rests on (added by the 2026-11 audit) ---- #
    _ref("Lanczos1950", """
@article{Lanczos1950,
  author  = {Lanczos, Cornelius},
  title   = {An iteration method for the solution of the eigenvalue problem of
             linear differential and integral operators},
  journal = {J. Res. Natl. Bur. Stand.},
  volume  = {45},
  pages   = {255--282},
  year    = {1950},
  doi     = {10.6028/jres.045.026}
}""", "the Lanczos tridiagonalization whose Ritz values and weights are the "
         "poles of the spectral function (quantum::spectral)",
         verified=True, topics=("spectral", "krylov")),
    _ref("BradleyTerry1952", """
@article{BradleyTerry1952,
  author  = {Bradley, Ralph Allan and Terry, Milton E.},
  title   = {Rank analysis of incomplete block designs: {I}. {T}he method of
             paired comparisons},
  journal = {Biometrika},
  volume  = {39},
  pages   = {324--345},
  year    = {1952},
  doi     = {10.2307/2334029}
}""", "the pairwise Bradley-Terry ranker of VALSQA's proposal "
         "(quantum::search::learning::ranker)", verified=True,
         topics=("vasqa", "ranker")),
    _ref("Kuhn1955", """
@article{Kuhn1955,
  author  = {Kuhn, Harold W.},
  title   = {The {H}ungarian method for the assignment problem},
  journal = {Naval Res. Logist. Q.},
  volume  = {2},
  pages   = {83--97},
  year    = {1955},
  doi     = {10.1002/nav.3800020109}
}""", "the minimum-cost assignment (dual potentials, augmenting paths) that "
         "follows orbitals between displaced geometries (math::assignment)",
         verified=True, topics=("assignment", "forces")),
    _ref("Munkres1957", """
@article{Munkres1957,
  author  = {Munkres, James},
  title   = {Algorithms for the assignment and transportation problems},
  journal = {J. Soc. Ind. Appl. Math.},
  volume  = {5},
  pages   = {32--38},
  year    = {1957},
  doi     = {10.1137/0105003}
}""", "the O(n^3) form of the Hungarian assignment algorithm "
         "(math::assignment)", verified=True, topics=("assignment", "forces")),
    _ref("Schoenemann1966", """
@article{Schoenemann1966,
  author  = {Sch{\\"o}nemann, Peter H.},
  title   = {A generalized solution of the orthogonal {P}rocrustes problem},
  journal = {Psychometrika},
  volume  = {31},
  pages   = {1--10},
  year    = {1966},
  doi     = {10.1007/BF02289451}
}""", "the Procrustes (polar-factor) rotation that aligns degenerate orbitals "
         "between displaced geometries and orients the spin of a spinor "
         "crystal", verified=True, topics=("forces", "spin-orbit")),
    _ref("Richardson1911", """
@article{Richardson1911,
  author  = {Richardson, Lewis Fry},
  title   = {The approximate arithmetical solution by finite differences of
             physical problems involving differential equations, with an
             application to the stresses in a masonry dam},
  journal = {Philos. Trans. R. Soc. London, Ser. A},
  volume  = {210},
  pages   = {307--357},
  year    = {1911},
  doi     = {10.1098/rsta.1911.0009}
}""", "the Richardson extrapolation of the finite-difference force response "
         "(molecular::response), of the Hubbard response and of the confined "
         "orbitals", verified=True, topics=("forces", "extrapolation")),
    _ref("SaundersHillier1973", """
@article{SaundersHillier1973,
  author  = {Saunders, V. R. and Hillier, I. H.},
  title   = {A ``level-shifting'' method for converging closed shell
             {H}artree--{F}ock wave functions},
  journal = {Int. J. Quantum Chem.},
  volume  = {7},
  pages   = {699--705},
  year    = {1973},
  doi     = {10.1002/qua.560070407}
}""", "the level shift that holds a Hartree-Fock or Kohn-Sham SCF that "
         "turned uphill on the aufbau side (molecular::scf, molecular::dft)",
         verified=True, topics=("scf",)),
    _ref("Davidson1975", """
@article{Davidson1975,
  author  = {Davidson, Ernest R.},
  title   = {The iterative calculation of a few of the lowest eigenvalues and
             corresponding eigenvectors of large real-symmetric matrices},
  journal = {J. Comput. Phys.},
  volume  = {17},
  pages   = {87--94},
  year    = {1975},
  doi     = {10.1016/0021-9991(75)90065-0}
}""", "the block Davidson eigensolver of the crystal SCF "
         "(eigensolver='davidson')", verified=True, topics=("periodic", "scf")),
    _ref("WoodZunger1985", """
@article{WoodZunger1985,
  author  = {Wood, D. M. and Zunger, A.},
  title   = {A new method for diagonalising large matrices},
  journal = {J. Phys. A: Math. Gen.},
  volume  = {18},
  pages   = {1343--1359},
  year    = {1985},
  doi     = {10.1088/0305-4470/18/9/018}
}""", "the residual-minimization (RMM-DIIS) eigensolver of the crystal SCF "
         "(eigensolver='rmm-diis' and 'mixed')", verified=True,
         topics=("periodic", "scf")),
    _ref("FuHo1983", """
@article{FuHo1983,
  author  = {Fu, C.-L. and Ho, K.-M.},
  title   = {First-principles calculation of the equilibrium ground-state
             properties of transition metals: {A}pplications to {N}b and {M}o},
  journal = {Phys. Rev. B},
  volume  = {28},
  pages   = {5480--5486},
  year    = {1983},
  doi     = {10.1103/PhysRevB.28.5480}
}""", "Gaussian smearing of the occupations (smearing='gaussian')",
         verified=True, topics=("dft", "smearing")),
    _ref("Trotter1959", """
@article{Trotter1959,
  author  = {Trotter, H. F.},
  title   = {On the product of semi-groups of operators},
  journal = {Proc. Am. Math. Soc.},
  volume  = {10},
  pages   = {545--551},
  year    = {1959},
  doi     = {10.1090/S0002-9939-1959-0108732-6}
}""", "the product of exponentials that is a Trotterized ansatz "
         "(trotter=True) and the first-order product formula of "
         "time_evolution", verified=True, topics=("trotter", "dynamics")),
    _ref("Strang1968", """
@article{Strang1968,
  author  = {Strang, Gilbert},
  title   = {On the construction and comparison of difference schemes},
  journal = {SIAM J. Numer. Anal.},
  volume  = {5},
  pages   = {506--517},
  year    = {1968},
  doi     = {10.1137/0705041}
}""", "the symmetric second-order splitting that is the default order of "
         "workflows.time_evolution", verified=True,
         topics=("trotter", "dynamics")),
    _ref("Suzuki1991", """
@article{Suzuki1991,
  author  = {Suzuki, Masuo},
  title   = {General theory of fractal path integrals with applications to
             many-body theories and statistical physics},
  journal = {J. Math. Phys.},
  volume  = {32},
  pages   = {400--407},
  year    = {1991},
  doi     = {10.1063/1.529425}
}""", "the recursive higher-order product formulas of "
         "workflows.time_evolution (order 4 and above)", verified=True,
         topics=("trotter", "dynamics")),
    _ref("GoogleQuantumAI2025", """
@article{GoogleQuantumAI2025,
  author  = {{Google Quantum AI and Collaborators}},
  title   = {Observation of constructive interference at the edge of quantum
             ergodicity},
  journal = {Nature},
  volume  = {646},
  pages   = {825--830},
  year    = {2025},
  doi     = {10.1038/s41586-025-09526-6}
}""", "the nested Pauli echoes (workflows.nested_otoc) and the dipole-kicked "
         "echo (workflows.quantum_echoes)", verified=True,
         topics=("dynamics", "echoes")),
    _ref("Mitarai2018", """
@article{Mitarai2018,
  author  = {Mitarai, K. and Negoro, M. and Kitagawa, M. and Fujii, K.},
  title   = {Quantum circuit learning},
  journal = {Phys. Rev. A},
  volume  = {98},
  pages   = {032309},
  year    = {2018},
  doi     = {10.1103/PhysRevA.98.032309}
}""", "the parameter-shift gradient of a circuit-executed energy "
         "(quantum::execution)", verified=True, topics=("gradient", "circuits")),
    _ref("Schuld2019", """
@article{Schuld2019,
  author  = {Schuld, Maria and Bergholm, Ville and Gogolin, Christian and
             Izaac, Josh and Killoran, Nathan},
  title   = {Evaluating analytic gradients on quantum hardware},
  journal = {Phys. Rev. A},
  volume  = {99},
  pages   = {032331},
  year    = {2019},
  doi     = {10.1103/PhysRevA.99.032331}
}""", "the parameter-shift rule for generators with two eigenvalues "
         "(quantum::execution)", verified=True, topics=("gradient", "circuits")),
    _ref("Feynman1939", """
@article{Feynman1939,
  author  = {Feynman, R. P.},
  title   = {Forces in molecules},
  journal = {Phys. Rev.},
  volume  = {56},
  pages   = {340--343},
  year    = {1939},
  doi     = {10.1103/PhysRev.56.340}
}""", "the Hellmann-Feynman term of the analytic forces and stresses",
         verified=True, topics=("forces",)),
    _ref("ChuDalgarno2004", """
@article{ChuDalgarno2004,
  author  = {Chu, Xi and Dalgarno, A.},
  title   = {Linear response time-dependent density functional theory for van
             der {W}aals coefficients},
  journal = {J. Chem. Phys.},
  volume  = {121},
  pages   = {4083--4088},
  year    = {2004},
  doi     = {10.1063/1.1779576}
}""", "the free-atom polarizabilities and C6 coefficients of the "
         "Tkatchenko-Scheffler correction (vdw='ts')", verified=True,
         topics=("dispersion",)),
    _ref("Ruiz2012", """
@article{Ruiz2012,
  author  = {Ruiz, Victor G. and Liu, Wei and Zojer, Egbert and Scheffler,
             Matthias and Tkatchenko, Alexandre},
  title   = {Density-functional theory with screened van der {W}aals
             interactions for the modeling of hybrid inorganic-organic
             systems},
  journal = {Phys. Rev. Lett.},
  volume  = {108},
  pages   = {146103},
  year    = {2012},
  doi     = {10.1103/PhysRevLett.108.146103}
}""", "the free-atom reference data of the Tkatchenko-Scheffler correction "
         "(vdw='ts')", verified=True, topics=("dispersion",)),
    _ref("Grimme2006", """
@article{Grimme2006,
  author  = {Grimme, Stefan},
  title   = {Semiempirical {GGA}-type density functional constructed with a
             long-range dispersion correction},
  journal = {J. Comput. Chem.},
  volume  = {27},
  pages   = {1787--1799},
  year    = {2006},
  doi     = {10.1002/jcc.20495}
}""", "the van der Waals radii of the Tkatchenko-Scheffler correction "
         "(vdw='ts')", verified=True, topics=("dispersion",)),
    _ref("Hirshfeld1977", """
@article{Hirshfeld1977,
  author  = {Hirshfeld, F. L.},
  title   = {Bonded-atom fragments for describing molecular charge densities},
  journal = {Theor. Chim. Acta},
  volume  = {44},
  pages   = {129--138},
  year    = {1977},
  doi     = {10.1007/BF00549096}
}""", "the Hirshfeld partition of the density behind the effective atomic "
         "volumes of the Tkatchenko-Scheffler correction (vdw='ts')",
         verified=True, topics=("dispersion",)),
    _ref("Cordero2008", """
@article{Cordero2008,
  author  = {Cordero, Beatriz and G{\\'o}mez, Ver{\\'o}nica and
             Platero-Prats, Ana E. and Rev{\\'e}s, Marc and
             Echeverr{\\'i}a, Jorge and Cremades, Eduard and
             Barrag{\\'a}n, Flavia and Alvarez, Santiago},
  title   = {Covalent radii revisited},
  journal = {Dalton Trans.},
  pages   = {2832--2838},
  year    = {2008},
  doi     = {10.1039/b801115j}
}""", "the covalent radii of the PAW dataset quality diagnostics "
         "(paw::diagnose::quality)", verified=True,
         topics=("paw", "diagnostics")),
    _ref("SlaterKoster1954", """
@article{SlaterKoster1954,
  author  = {Slater, J. C. and Koster, G. F.},
  title   = {Simplified {LCAO} method for the periodic potential problem},
  journal = {Phys. Rev.},
  volume  = {94},
  pages   = {1498--1524},
  year    = {1954},
  doi     = {10.1103/PhysRev.94.1498}
}""", "the Bloch sum of a localized-orbital Hamiltonian, H(k) = sum_R "
         "exp(ik.R) H_R, that unfolds the supercell mean field onto the "
         "primitive cell and interpolates its bands (molecular::periodic)",
         verified=True, topics=("periodic", "bands")),
    _ref("Kuhn1960", """
@article{Kuhn1960,
  author  = {Kuhn, Harold W.},
  title   = {Some combinatorial lemmas in topology},
  journal = {IBM J. Res. Dev.},
  volume  = {4},
  pages   = {518--524},
  year    = {1960},
  doi     = {10.1147/rd.45.0518}
}""", "the split of a grid cell into six tetrahedra along its main diagonal "
         "(math::isosurface, Viewer3D)", verified=True,
         topics=("isosurface", "viewer")),
    _ref("Doi1991", """
@article{Doi1991,
  author  = {Doi, Akio and Koide, Akio},
  title   = {An efficient method of triangulating equi-valued surfaces by
             using tetrahedral cells},
  journal = {IEICE Trans. Inf. Syst.},
  volume  = {E74},
  year    = {1991}
}""", "marching tetrahedra, the isosurface extraction of Viewer3D "
         "(math::isosurface)", verified=False, topics=("isosurface", "viewer")),
    _ref("RungeGross1984", """
@article{RungeGross1984,
  author  = {Runge, Erich and Gross, E. K. U.},
  title   = {Density-functional theory for time-dependent systems},
  journal = {Phys. Rev. Lett.},
  volume  = {52},
  pages   = {997--1000},
  year    = {1984},
  doi     = {10.1103/PhysRevLett.52.997}
}""", "the foundation of time-dependent DFT, behind get_excitations",
         verified=False, topics=("excited states",)),
    _ref("Casida1995", """
@incollection{Casida1995,
  author    = {Casida, Mark E.},
  title     = {Time-dependent density functional response theory for molecules},
  booktitle = {Recent Advances in Density Functional Methods, Part I},
  editor    = {Chong, Delano P.},
  publisher = {World Scientific},
  pages     = {155--192},
  year      = {1995}
}""", "the Casida equations of linear-response TDDFT (get_excitations, "
         "approximation='casida'; molecular::excitations)", verified=False,
         topics=("excited states",)),
    _ref("CastroMarquesRubio2004", """
@article{CastroMarquesRubio2004,
  author  = {Castro, Alberto and Marques, Miguel A. L. and Rubio, Angel},
  title   = {Propagators for the time-dependent {Kohn-Sham} equations},
  journal = {J. Chem. Phys.},
  volume  = {121},
  pages   = {3425--3433},
  year    = {2004},
  doi     = {10.1063/1.1774980}
}""", "the enforced time-reversal symmetry (ETRS) propagator and its approximation AETRS "
         "(get_real_time, propagator='etrs'; math::propagator)", verified=False,
         topics=("excited states",)),
    _ref("YabanaBertsch1996", """
@article{YabanaBertsch1996,
  author  = {Yabana, K. and Bertsch, G. F.},
  title   = {Time-dependent local-density approximation in real time},
  journal = {Phys. Rev. B},
  volume  = {54},
  pages   = {4484--4487},
  year    = {1996},
  doi     = {10.1103/PhysRevB.54.4484}
}""", "real-time TDDFT after a delta kick and the dipole strength function (get_real_time; "
         "molecular::realtime, models::time_spectrum)", verified=False,
         topics=("excited states",)),
    _ref("HirataHeadGordon1999", """
@article{HirataHeadGordon1999,
  author  = {Hirata, So and Head-Gordon, Martin},
  title   = {Time-dependent density functional theory within the
             {Tamm-Dancoff} approximation},
  journal = {Chem. Phys. Lett.},
  volume  = {314},
  pages   = {291--299},
  year    = {1999},
  doi     = {10.1016/S0009-2614(99)01149-5}
}""", "the Tamm-Dancoff approximation of linear-response TDDFT (get_excitations, "
         "approximation='tda')", verified=False, topics=("excited states",)),
    _ref("StratmannScuseriaFrisch1998", """
@article{StratmannScuseriaFrisch1998,
  author  = {Stratmann, R. Eric and Scuseria, Gustavo E. and Frisch, Michael J.},
  title   = {An efficient implementation of time-dependent density-functional
             theory for the calculation of excitation energies of large molecules},
  journal = {J. Chem. Phys.},
  volume  = {109},
  pages   = {8218--8224},
  year    = {1998},
  doi     = {10.1063/1.477483}
}""", "the paired Davidson solver of the Casida equations (math::davidson::lowest_paired)",
         verified=False, topics=("excited states",)),
    _ref("Martin2003", """
@article{Martin2003,
  author  = {Martin, Richard L.},
  title   = {Natural transition orbitals},
  journal = {J. Chem. Phys.},
  volume  = {118},
  pages   = {4775--4777},
  year    = {2003},
  doi     = {10.1063/1.1558471}
}""", "natural transition orbitals of an excitation "
         "(Excitations.natural_transition_orbitals)", verified=False,
         topics=("excited states",)),
]

# --------------------------------------------------------------------------- #
# Operator pools and growth strategies.
# --------------------------------------------------------------------------- #

_POOLS = [
    _ref("Tang2021", """
@article{Tang2021,
  author  = {Tang, Ho Lun and Shkolnikov, V. O. and Barron, George S. and
             Grimsley, Harper R. and Mayhall, Nicholas J. and Barnes, Edwin
             and Economou, Sophia E.},
  title   = {Qubit-{ADAPT}-{VQE}: An adaptive algorithm for constructing
             hardware-efficient ans{\\"a}tze on a quantum processor},
  journal = {PRX Quantum},
  volume  = {2},
  pages   = {020310},
  year    = {2021},
  doi     = {10.1103/PRXQuantum.2.020310}
}""", "the qubit operator pool", topics=("pool", "qubit")),
    _ref("Yordanov2021", """
@article{Yordanov2021,
  author  = {Yordanov, Yordan S. and Armaos, V. and Barnes, Crispin H. W. and
             Arvidsson-Shukur, David R. M.},
  title   = {Qubit-excitation-based adaptive variational quantum eigensolver},
  journal = {Commun. Phys.},
  volume  = {4},
  pages   = {228},
  year    = {2021},
  doi     = {10.1038/s42005-021-00730-0}
}""", "the qubit-excitation (QEB) pool", topics=("pool", "qeb")),
    _ref("Ramoa2025", """
@article{Ramoa2025,
  author  = {Ram{\\^o}a, Mafalda and Anastasiou, Panagiotis G. and
             Santos, Luis Paulo and Mayhall, Nicholas J. and Barnes, Edwin and
             Economou, Sophia E.},
  title   = {Reducing the resources required by {ADAPT}-{VQE} using coupled
             exchange operators and improved subroutines},
  journal = {npj Quantum Inf.},
  volume  = {11},
  pages   = {86},
  year    = {2025},
  doi     = {10.1038/s41534-025-01039-4}
}""", "the coupled-exchange-operator (CEO) pool", topics=("pool", "ceo")),
    _ref("Anastasiou2024", """
@article{Anastasiou2024,
  author  = {Anastasiou, Panagiotis G. and Chen, Yanzhu and
             Mayhall, Nicholas J. and Barnes, Edwin and Economou, Sophia E.},
  title   = {{TETRIS}-{ADAPT}-{VQE}: An adaptive algorithm that yields
             shallower, denser circuit ans{\\"a}tze},
  journal = {Phys. Rev. Res.},
  volume  = {6},
  pages   = {013254},
  year    = {2024},
  doi     = {10.1103/PhysRevResearch.6.013254}
}""", "the TETRIS growth strategy (tetris=True)", topics=("tetris",)),
    _ref("VaqueroSabater2025", """
@article{VaqueroSabater2025,
  author  = {Vaquero-Sabater, Nonia and Carreras, Abel and Casanova, David},
  title   = {Pruned-{ADAPT}-{VQE}: Compacting molecular ans{\\"a}tze by
             removing irrelevant operators},
  journal = {J. Chem. Theory Comput.},
  volume  = {21},
  pages   = {8720--8728},
  year    = {2025},
  doi     = {10.1021/acs.jctc.5c00535}
}""", "ansatz pruning (prune=True)", topics=("prune",)),
]

# --------------------------------------------------------------------------- #
# Fermion-to-qubit mappings.
# --------------------------------------------------------------------------- #

_MAPPINGS = [
    _ref("Jordan1928", """
@article{Jordan1928,
  author  = {Jordan, P. and Wigner, E.},
  title   = {{\\"U}ber das {P}aulische {\\"A}quivalenzverbot},
  journal = {Z. Phys.},
  volume  = {47},
  pages   = {631--651},
  year    = {1928},
  doi     = {10.1007/BF01331938}
}""", "the Jordan-Wigner transformation", verified=True,
         topics=("mapping", "jordan_wigner")),
    _ref("BravyiKitaev2002", """
@article{BravyiKitaev2002,
  author  = {Bravyi, Sergey B. and Kitaev, Alexei Yu.},
  title   = {Fermionic quantum computation},
  journal = {Ann. Phys.},
  volume  = {298},
  pages   = {210--226},
  year    = {2002},
  doi     = {10.1006/aphy.2002.6254}
}""", "the Bravyi-Kitaev transformation", verified=True,
         topics=("mapping", "bravyi_kitaev")),
    _ref("Seeley2012", """
@article{Seeley2012,
  author  = {Seeley, Jacob T. and Richard, Martin J. and Love, Peter J.},
  title   = {The {B}ravyi-{K}itaev transformation for quantum computation of
             electronic structure},
  journal = {J. Chem. Phys.},
  volume  = {137},
  pages   = {224109},
  year    = {2012},
  doi     = {10.1063/1.4768229}
}""", "the parity and Bravyi-Kitaev encodings of electronic structure",
         verified=True, topics=("mapping", "parity", "bravyi_kitaev")),
    _ref("Bravyi2017", """
@misc{Bravyi2017,
  author        = {Bravyi, Sergey and Gambetta, Jay M. and
                   Mezzacapo, Antonio and Temme, Kristan},
  title         = {Tapering off qubits to simulate fermionic {H}amiltonians},
  year          = {2017},
  eprint        = {1701.08213},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.1701.08213}
}""", "the two-qubit reduction of the parity mapping (parity_reduced) and "
         "Z2 symmetry tapering (the taper option)",
         verified=True, topics=("mapping", "parity_reduced", "tapering",
                                 "symmetry")),
]

# --------------------------------------------------------------------------- #
# Bases, pseudopotentials and the real-space machinery.
# --------------------------------------------------------------------------- #

_BASES = [
    _ref("Bloechl1994", """
@article{Bloechl1994,
  author  = {Bl{\\"o}chl, P. E.},
  title   = {Projector augmented-wave method},
  journal = {Phys. Rev. B},
  volume  = {50},
  pages   = {17953--17979},
  year    = {1994},
  doi     = {10.1103/PhysRevB.50.17953}
}""", "the PAW-LCAO / UPAW-LCAO basis", verified=True, topics=("paw-lcao", "upaw-lcao")),
    _ref("Ivanov2025", """
@article{Ivanov2025,
  author  = {Ivanov, Aleksei V. and Patterson, Andrew and Bothe, Marius and
             S{\\"u}nderhauf, Christoph and Berntson, Bjorn K. and
             Mortensen, Jens J{\\o}rgen and Kuisma, Mikael and
             Campbell, Earl and Izs{\\'a}k, R{\\'o}bert},
  title   = {Quantum computation of electronic structure with projector
             augmented-wave method and plane wave basis set},
  journal = {J. Chem. Theory Comput.},
  volume  = {21},
  pages   = {7360--7377},
  year    = {2025},
  doi     = {10.1021/acs.jctc.5c00551}
}""", "unitary PAW-LCAO (basis='UPAW-LCAO')", verified=True,
         topics=("upaw-lcao",)),
    _ref("Hamann2013", """
@article{Hamann2013,
  author  = {Hamann, D. R.},
  title   = {Optimized norm-conserving {V}anderbilt pseudopotentials},
  journal = {Phys. Rev. B},
  volume  = {88},
  pages   = {085117},
  year    = {2013},
  doi     = {10.1103/PhysRevB.88.085117}
}""", "the optimized smooth partial waves of PAW-LCAO and UPAW-LCAO",
         verified=True, topics=("paw-lcao", "upaw-lcao")),
    _ref("Sankey1989", """
@article{Sankey1989,
  author  = {Sankey, Otto F. and Niklewski, David J.},
  title   = {Ab initio multicenter tight-binding model for molecular-dynamics
             simulations and other applications in covalent systems},
  journal = {Phys. Rev. B},
  volume  = {40},
  pages   = {3979--3995},
  year    = {1989},
  doi     = {10.1103/PhysRevB.40.3979}
}""", "confined numerical atomic orbitals", verified=True,
         topics=("nao", "energy_shift")),
    _ref("Larsen2009", """
@article{Larsen2009,
  author  = {Larsen, Ask Hjorth and Vanin, Marco and Mortensen, Jens
             J{\\o}rgen and Thygesen, Kristian S. and Jacobsen, Karsten W.},
  title   = {Localized atomic basis set in the projector augmented wave
             method},
  journal = {Phys. Rev. B},
  volume  = {80},
  pages   = {195112},
  year    = {2009},
  doi     = {10.1103/PhysRevB.80.195112}
}""", "analytic two-center integrals of atom-centered radial functions",
         verified=True,
         topics=("two_center", "paw-lcao")),
    _ref("Junquera2001", """
@article{Junquera2001,
  author  = {Junquera, Javier and Paz, {\\'O}scar and S{\\'a}nchez-Portal,
             Daniel and Artacho, Emilio},
  title   = {Numerical atomic orbitals for linear-scaling calculations},
  journal = {Phys. Rev. B},
  volume  = {64},
  pages   = {235111},
  year    = {2001},
  doi     = {10.1103/PhysRevB.64.235111}
}""", "the smooth confining potential behind energy_shift", verified=True,
         topics=("nao", "energy_shift")),
    _ref("Artacho1999", """
@article{Artacho1999,
  author  = {Artacho, Emilio and S{\\'a}nchez-Portal, Daniel and Ordej{\\'o}n,
             Pablo and Garc{\\'i}a, Alberto and Soler, Jos{\\'e} M.},
  title   = {Linear-scaling ab-initio calculations for large and complex
             systems},
  journal = {Phys. Status Solidi B},
  volume  = {215},
  pages   = {809--817},
  year    = {1999},
  doi     = {10.1002/(SICI)1521-3951(199909)215:1<809::AID-PSSB809>3.0.CO;2-0}
}""", "the split-valence multiple-zeta construction", verified=True,
         topics=("multizeta", "zeta_split")),
    _ref("Kendall1992", """
@article{Kendall1992,
  author  = {Kendall, Rick A. and Dunning, Jr., Thom H. and Harrison,
             Robert J.},
  title   = {Electron affinities of the first-row atoms revisited.
             {S}ystematic basis sets and wave functions},
  journal = {J. Chem. Phys.},
  volume  = {96},
  pages   = {6796--6806},
  year    = {1992},
  doi     = {10.1063/1.462569}
}""", "diffuse augmentation of the basis (diffuse=)", verified=True,
         topics=("diffuse",)),
    _ref("Anglada2006", """
@article{Anglada2006,
  author  = {Anglada, Emilio and Soler, Jos{\\'e} M.},
  title   = {Filtering a distribution simultaneously in real and {F}ourier
             space},
  journal = {Phys. Rev. B},
  volume  = {73},
  pages   = {115122},
  year    = {2006},
  doi     = {10.1103/PhysRevB.73.115122}
}""", "Fourier filtering of the radial basis (filter_cutoff=)", verified=True,
         topics=("filter",)),
    _ref("Slater1930", """
@article{Slater1930,
  author  = {Slater, J. C.},
  title   = {Atomic shielding constants},
  journal = {Phys. Rev.},
  volume  = {36},
  pages   = {57--64},
  year    = {1930},
  doi     = {10.1103/PhysRev.36.57}
}""", "Slater-type orbitals and the shielding rules behind their exponents",
         verified=True, topics=("slater",)),
    _ref("Hehre1969", """
@article{Hehre1969,
  author  = {Hehre, W. J. and Stewart, R. F. and Pople, J. A.},
  title   = {Self-consistent molecular-orbital methods. {I}. {U}se of {G}aussian
             expansions of {S}later-type atomic orbitals},
  journal = {J. Chem. Phys.},
  volume  = {51},
  pages   = {2657--2664},
  year    = {1969},
  doi     = {10.1063/1.1672392}
}""", "the STO-nG contraction scheme", verified=True, topics=("gto",)),
    _ref("Hehre1972", """
@article{Hehre1972,
  author  = {Hehre, W. J. and Ditchfield, R. and Pople, J. A.},
  title   = {Self-consistent molecular orbital methods. {XII}. {F}urther
             extensions of {G}aussian-type basis sets},
  journal = {J. Chem. Phys.},
  volume  = {56},
  pages   = {2257--2261},
  year    = {1972},
  doi     = {10.1063/1.1677527}
}""", "the Pople split-valence scheme (6-31G)", verified=True,
         topics=("pople",)),
    _ref("Dunning1989", """
@article{Dunning1989,
  author  = {Dunning, Thom H.},
  title   = {Gaussian basis sets for use in correlated molecular calculations.
             {I}. {T}he atoms boron through neon and hydrogen},
  journal = {J. Chem. Phys.},
  volume  = {90},
  pages   = {1007--1023},
  year    = {1989},
  doi     = {10.1063/1.456153}
}""", "the correlation-consistent (cc-pVXZ) shell structure", verified=True,
         topics=("dunning",)),
    _ref("Weigend2005", """
@article{Weigend2005,
  author  = {Weigend, Florian and Ahlrichs, Reinhart},
  title   = {Balanced basis sets of split valence, triple zeta valence and
             quadruple zeta valence quality for {H} to {R}n},
  journal = {Phys. Chem. Chem. Phys.},
  volume  = {7},
  pages   = {3297--3305},
  year    = {2005},
  doi     = {10.1039/B508541A}
}""", "the def2 shell structure", verified=True, topics=("def2",)),
    _ref("PBE1996", """
@article{PBE1996,
  author  = {Perdew, John P. and Burke, Kieron and Ernzerhof, Matthias},
  title   = {Generalized Gradient Approximation Made Simple},
  journal = {Phys. Rev. Lett.},
  volume  = {77},
  pages   = {3865--3868},
  year    = {1996},
  doi     = {10.1103/PhysRevLett.77.3865}
}""", "the GGA reference atom (xc='pbe')", verified=True,
         topics=("xc", "gga", "pseudopotential")),
    _ref("PerdewWang1992", """
@article{PerdewWang1992,
  author  = {Perdew, John P. and Wang, Yue},
  title   = {Accurate and simple analytic representation of the
             electron-gas correlation energy},
  journal = {Phys. Rev. B},
  volume  = {45},
  pages   = {13244--13249},
  year    = {1992},
  doi     = {10.1103/PhysRevB.45.13244}
}""", "the uniform-gas correlation PBE is built on", verified=True,
         topics=("xc", "gga")),
    _ref("KoellingHarmon1977", """
@article{KoellingHarmon1977,
  author  = {Koelling, D. D. and Harmon, B. N.},
  title   = {A technique for relativistic spin-polarised calculations},
  journal = {J. Phys. C},
  volume  = {10},
  pages   = {3107--3114},
  year    = {1977},
  doi     = {10.1088/0022-3719/10/16/019}
}""", "the scalar-relativistic radial equation (relativity='scalar')",
         verified=True, topics=("relativity", "pseudopotential")),
    _ref("MacDonaldVosko1979", """
@article{MacDonaldVosko1979,
  author  = {MacDonald, A. H. and Vosko, S. H.},
  title   = {A relativistic density functional formalism},
  journal = {J. Phys. C},
  volume  = {12},
  pages   = {2977--2990},
  year    = {1979},
  doi     = {10.1088/0022-3719/12/15/007}
}""", "the relativistic correction to LDA exchange of a relativistic "
         "reference atom", verified=True,
         topics=("relativity", "xc", "pseudopotential")),
    _ref("Louie1982", """
@article{Louie1982,
  author  = {Louie, Steven G. and Froyen, Sverre and Cohen, Marvin L.},
  title   = {Nonlinear ionic pseudopotentials in spin-density-functional
             calculations},
  journal = {Phys. Rev. B},
  volume  = {26},
  pages   = {1738--1742},
  year    = {1982},
  doi     = {10.1103/PhysRevB.26.1738}
}""", "the nonlinear core correction and its partial core density",
         verified=True, topics=("pseudopotential", "nlcc")),
    _ref("Kleinman1980", """
@article{Kleinman1980,
  author  = {Kleinman, Leonard},
  title   = {Relativistic norm-conserving pseudopotential},
  journal = {Phys. Rev. B},
  volume  = {21},
  pages   = {2630--2631},
  year    = {1980},
  doi     = {10.1103/PhysRevB.21.2630}
}""", "splitting a j-resolved pseudopotential into an average and an L.S term",
         verified=True, topics=("relativity", "spin-orbit")),
    _ref("Kwee2008", """
@article{Kwee2008,
  author  = {Kwee, Hendra and Zhang, Shiwei and Krakauer, Henry},
  title   = {Finite-Size Correction in Many-Body Electronic Structure
             Calculations},
  journal = {Phys. Rev. Lett.},
  volume  = {100},
  pages   = {126404},
  year    = {2008},
  doi     = {10.1103/PhysRevLett.100.126404}
}""", "the size-dependent LDA of the KZK finite-size correction",
         topics=("periodic", "finite-size")),
    _ref("Fraser1996", """
@article{Fraser1996,
  author  = {Fraser, Louisa M. and Foulkes, W. M. C. and Rajagopal, G. and
             Needs, R. J. and Kenny, S. D. and Williamson, A. J.},
  title   = {Finite-size effects and {C}oulomb interactions in quantum {M}onte
             {C}arlo calculations for homogeneous systems with periodic
             boundary conditions},
  journal = {Phys. Rev. B},
  volume  = {53},
  pages   = {1814--1832},
  year    = {1996},
  doi     = {10.1103/PhysRevB.53.1814}
}""", "the model periodic Coulomb interaction", verified=True,
         topics=("periodic", "finite-size")),
    _ref("Williamson1997", """
@article{Williamson1997,
  author  = {Williamson, A. J. and Rajagopal, G. and Needs, R. J. and
             Fraser, L. M. and Foulkes, W. M. C. and Wang, Y. and
             Chou, M.-Y.},
  title   = {Elimination of {C}oulomb finite-size effects in quantum many-body
             simulations},
  journal = {Phys. Rev. B},
  volume  = {55},
  pages   = {R4851--R4854},
  year    = {1997},
  doi     = {10.1103/PhysRevB.55.R4851}
}""", "the MPC separation of Hartree and exchange-correlation kernels",
         verified=True, topics=("periodic", "finite-size")),
    _ref("Chiesa2006", """
@article{Chiesa2006,
  author  = {Chiesa, Simone and Ceperley, David M. and Martin, Richard M. and
             Holzmann, Markus},
  title   = {Finite-Size Error in Many-Body Simulations with Long-Range
             Interactions},
  journal = {Phys. Rev. Lett.},
  volume  = {97},
  pages   = {076404},
  year    = {2006},
  doi     = {10.1103/PhysRevLett.97.076404}
}""", "the structure-factor finite-size correction", verified=True,
         topics=("periodic", "finite-size")),
    _ref("BornKarman1912", """
@article{BornKarman1912,
  author  = {Born, Max and von K{\\'a}rm{\\'a}n, Theodore},
  title   = {{\\"U}ber {S}chwingungen in {R}aumgittern},
  journal = {Phys. Z.},
  volume  = {13},
  pages   = {297--309},
  year    = {1912}
}""", "the periodic boundary conditions a k-point mesh realizes as a supercell",
         verified=False, topics=("periodic",)),
    _ref("MonkhorstPack1976", """
@article{MonkhorstPack1976,
  author  = {Monkhorst, Hendrik J. and Pack, James D.},
  title   = {Special points for {B}rillouin-zone integrations},
  journal = {Phys. Rev. B},
  volume  = {13},
  pages   = {5188--5192},
  year    = {1976},
  doi     = {10.1103/PhysRevB.13.5188}
}""", "the Brillouin-zone sampling `kpts` resolves", verified=True,
         topics=("periodic",)),
    _ref("SetyawanCurtarolo2010", """
@article{SetyawanCurtarolo2010,
  author  = {Setyawan, Wahyu and Curtarolo, Stefano},
  title   = {High-throughput electronic band structure calculations:
             {C}hallenges and tools},
  journal = {Comput. Mater. Sci.},
  volume  = {49},
  pages   = {299--312},
  year    = {2010},
  doi     = {10.1016/j.commatsci.2010.05.010}
}""", "the high-symmetry points and default band paths of the cubic, fcc, "
         "bcc, tetragonal, orthorhombic and hexagonal lattices (`band_path`)",
         verified=True, topics=("periodic",)),
    _ref("JepsenAndersen1971", """
@article{JepsenAndersen1971,
  author  = {Jepsen, O. and Andersen, O. K.},
  title   = {The electronic structure of h.c.p. ytterbium},
  journal = {Solid State Commun.},
  volume  = {9},
  pages   = {1763--1767},
  year    = {1971},
  doi     = {10.1016/0038-1098(71)90313-9}
}""", "the linear tetrahedron method of the density of states "
         "(integration='tetrahedron')", verified=False,
         topics=("periodic",)),
    _ref("LehmannTaut1972", """
@article{LehmannTaut1972,
  author  = {Lehmann, G. and Taut, M.},
  title   = {On the numerical calculation of the density of states and
             related properties},
  journal = {Phys. Status Solidi B},
  volume  = {54},
  pages   = {469--477},
  year    = {1972},
  doi     = {10.1002/pssb.2220540211}
}""", "the closed forms of the linear tetrahedron density of states",
         verified=True, topics=("periodic",)),
    _ref("BloechlJepsenAndersen1994", """
@article{BloechlJepsenAndersen1994,
  author  = {Bl{\\"o}chl, Peter E. and Jepsen, O. and Andersen, O. K.},
  title   = {Improved tetrahedron method for {B}rillouin-zone integrations},
  journal = {Phys. Rev. B},
  volume  = {49},
  pages   = {16223--16233},
  year    = {1994},
  doi     = {10.1103/PhysRevB.49.16223}
}""", "the tetrahedron decomposition along the shortest diagonal, the "
         "corner integration weights and their curvature correction",
         verified=True, topics=("periodic",)),
    _ref("Lehmann1954", """
@article{Lehmann1954,
  author  = {Lehmann, Harry},
  title   = {{\\"U}ber {E}igenschaften von {A}usbreitungsfunktionen und
             {R}enormierungskonstanten quantisierter {F}elder},
  journal = {Nuovo Cimento},
  volume  = {11},
  pages   = {342--357},
  year    = {1954},
  doi     = {10.1007/BF02783624}
}""", "the spectral representation `get_spectral_function` evaluates",
         verified=True, topics=("periodic", "spectral")),
    _ref("GaglianoBalseiro1987", """
@article{GaglianoBalseiro1987,
  author  = {Gagliano, E. R. and Balseiro, C. A.},
  title   = {Dynamical properties of quantum many-body systems at zero
             temperature},
  journal = {Phys. Rev. Lett.},
  volume  = {59},
  pages   = {2999--3002},
  year    = {1987},
  doi     = {10.1103/PhysRevLett.59.2999}
}""", "the Lanczos recursion that resolves each part of the Lehmann sum of "
         "`get_spectral_function`", verified=True, topics=("periodic", "spectral")),
    _ref("Ewald1921", """
@article{Ewald1921,
  author  = {Ewald, P. P.},
  title   = {Die {B}erechnung optischer und elektrostatischer {G}itterpotentiale},
  journal = {Ann. Phys.},
  volume  = {369},
  pages   = {253--287},
  year    = {1921},
  doi     = {10.1002/andp.19213690304}
}""", "the Ewald sum for periodic ion-ion energies", verified=True,
         topics=("periodic",)),
    _ref("GygiBaldereschi1986", """
@article{GygiBaldereschi1986,
  author  = {Gygi, Fran{\\c{c}}ois and Baldereschi, Alfonso},
  title   = {Self-consistent {H}artree-{F}ock and screened-exchange
             calculations in solids: {A}pplication to silicon},
  journal = {Phys. Rev. B},
  volume  = {34},
  pages   = {4405--4408},
  year    = {1986},
  doi     = {10.1103/PhysRevB.34.4405}
}""", "the treatment of the divergence of the exact-exchange kernel at q = 0 "
         "(exxdiv_treatment='gygi-baldereschi')", verified=True,
         topics=("periodic", "hybrid")),
    _ref("Moller1934", """
@article{Moller1934,
  author  = {M{\\o}ller, Chr. and Plesset, Milton S.},
  title   = {Note on an Approximation Treatment for Many-Electron Systems},
  journal = {Phys. Rev.},
  volume  = {46},
  pages   = {618--622},
  year    = {1934},
  doi     = {10.1103/PhysRev.46.618}
}""", "second-order perturbation theory (the MP2 active-space selector)",
         verified=True, topics=("mp2", "active-space")),
    _ref("Loewdin1955", """
@article{Loewdin1955,
  author  = {L{\\"o}wdin, Per-Olov},
  title   = {Quantum Theory of Many-Particle Systems. I. Physical
             Interpretations by Means of Density Matrices, Natural Spin-Orbitals,
             and Convergence Problems in the Method of Configurational
             Interaction},
  journal = {Phys. Rev.},
  volume  = {97},
  pages   = {1474--1489},
  year    = {1955},
  doi     = {10.1103/PhysRev.97.1474}
}""", "natural orbitals and their occupation numbers", verified=True,
         topics=("natural-orbitals", "active-space")),
    _ref("Sosa1989", """
@article{Sosa1989,
  author  = {Sosa, Carlos and Geertsen, Jan and Trucks, Gary W. and
             Bartlett, Rodney J. and Franz, Judy A.},
  title   = {Selection of the reduced virtual space for correlated
             calculations. An application to the energy and dipole moment of
             H2O},
  journal = {Chem. Phys. Lett.},
  volume  = {159},
  pages   = {148--154},
  year    = {1989},
  doi     = {10.1016/0009-2614(89)87399-3}
}""", "the frozen natural orbital truncation of the virtual space",
         verified=True, topics=("fno", "active-space", "mp2")),
    _ref("TaubeBartlett2005", """
@article{TaubeBartlett2005,
  author  = {Taube, Andrew G. and Bartlett, Rodney J.},
  title   = {Frozen natural orbitals: Systematic basis set truncation for
             coupled-cluster theory},
  journal = {Collect. Czech. Chem. Commun.},
  volume  = {70},
  pages   = {837--850},
  year    = {2005},
  doi     = {10.1135/cccc20050837}
}""", "frozen natural orbitals as a systematic basis truncation",
         verified=True, topics=("fno", "active-space")),
    _ref("Pinski2015", """
@article{Pinski2015,
  author  = {Pinski, Peter and Riplinger, Christoph and Valeev, Edward F. and
             Neese, Frank},
  title   = {Sparse maps---{A} systematic infrastructure for reduced-scaling
             electronic structure methods. {I}. {A}n efficient and simple
             linear scaling local {MP2} method that uses an intermediate basis
             of pair natural orbitals},
  journal = {J. Chem. Phys.},
  volume  = {143},
  pages   = {034108},
  year    = {2015},
  doi     = {10.1063/1.4926879}
}""", "DLPNO-MP2, the local pair natural orbital MP2 active-space selector",
         verified=True, topics=("mp2", "active-space", "local-correlation")),
    _ref("FosterBoys1960", """
@article{FosterBoys1960,
  author  = {Foster, J. M. and Boys, S. F.},
  title   = {Canonical Configurational Interaction Procedure},
  journal = {Rev. Mod. Phys.},
  volume  = {32},
  pages   = {300--302},
  year    = {1960},
  doi     = {10.1103/RevModPhys.32.300}
}""", "Foster-Boys localized orbitals (DLPNO-MP2's occupied space)",
         verified=True, topics=("localization", "local-correlation")),
    _ref("Pulay1983", """
@article{Pulay1983,
  author  = {Pulay, Peter},
  title   = {Localizability of dynamic electron correlation},
  journal = {Chem. Phys. Lett.},
  volume  = {100},
  pages   = {151--154},
  year    = {1983},
  doi     = {10.1016/0009-2614(83)80703-9}
}""", "projected atomic orbitals and local correlation domains",
         verified=True, topics=("local-correlation",)),
    _ref("Rozzi2006", """
@article{Rozzi2006,
  author  = {Rozzi, Carlo A. and Varsano, Daniele and Marini, Andrea and
             Gross, Eberhard K. U. and Rubio, Angel},
  title   = {Exact {C}oulomb cutoff technique for supercell calculations},
  journal = {Phys. Rev. B},
  volume  = {73},
  pages   = {205119},
  year    = {2006},
  doi     = {10.1103/PhysRevB.73.205119}
}""", "the two-dimensionally truncated Coulomb kernel for slabs",
         verified=True, topics=("slab", "periodic", "coulomb-cutoff")),
    _ref("Loewdin1950", """
@article{Loewdin1950,
  author  = {L{\\"o}wdin, Per-Olov},
  title   = {On the non-orthogonality problem connected with the use of atomic
             wave functions in the theory of molecules and crystals},
  journal = {J. Chem. Phys.},
  volume  = {18},
  pages   = {365--375},
  year    = {1950},
  doi     = {10.1063/1.1747632}
}""", "symmetric orthonormalization of the basis", verified=True,
         topics=("lowdin",)),
    _ref("Pulay1980", """
@article{Pulay1980,
  author  = {Pulay, P{\\'e}ter},
  title   = {Convergence acceleration of iterative sequences. {T}he case of
             {SCF} iteration},
  journal = {Chem. Phys. Lett.},
  volume  = {73},
  pages   = {393--398},
  year    = {1980},
  doi     = {10.1016/0009-2614(80)80396-4}
}""", "DIIS convergence acceleration in the SCF", verified=True,
         topics=("scf",)),
]

# --------------------------------------------------------------------------- #
# Classical optimizers.
# --------------------------------------------------------------------------- #

_OPTIMIZERS = [
    _ref("Spall1992", """
@article{Spall1992,
  author  = {Spall, James C.},
  title   = {Multivariate stochastic approximation using a simultaneous
             perturbation gradient approximation},
  journal = {IEEE Trans. Autom. Control},
  volume  = {37},
  pages   = {332--341},
  year    = {1992},
  doi     = {10.1109/9.119632}
}""", "the SPSA optimizer", verified=True, topics=("optimizer", "spsa")),
    _ref("Powell1994", """
@incollection{Powell1994,
  author    = {Powell, M. J. D.},
  title     = {A direct search optimization method that models the objective
               and constraint functions by linear interpolation},
  booktitle = {Advances in Optimization and Numerical Analysis},
  pages     = {51--67},
  publisher = {Springer},
  year      = {1994},
  doi       = {10.1007/978-94-015-8330-5_4}
}""", "the COBYLA optimizer", verified=True,
         topics=("optimizer", "cobyla")),
    _ref("Nelder1965", """
@article{Nelder1965,
  author  = {Nelder, J. A. and Mead, R.},
  title   = {A simplex method for function minimization},
  journal = {Comput. J.},
  volume  = {7},
  pages   = {308--313},
  year    = {1965},
  doi     = {10.1093/comjnl/7.4.308}
}""", "the Nelder-Mead optimizer", verified=True,
         topics=("optimizer", "nelder-mead")),
    _ref("Byrd1995", """
@article{Byrd1995,
  author  = {Byrd, Richard H. and Lu, Peihuang and Nocedal, Jorge and
             Zhu, Ciyou},
  title   = {A limited memory algorithm for bound constrained optimization},
  journal = {SIAM J. Sci. Comput.},
  volume  = {16},
  pages   = {1190--1208},
  year    = {1995},
  doi     = {10.1137/0916069}
}""", "the limited-memory BFGS implementation behind L-BFGS",
         verified=True, topics=("optimizer", "l-bfgs")),
    _ref("Kraft1988", """
@techreport{Kraft1988,
  author      = {Kraft, Dieter},
  title       = {A software package for sequential quadratic programming},
  institution = {DFVLR, Oberpfaffenhofen},
  number      = {DFVLR-FB 88-28},
  year        = {1988}
}""", "the SLSQP optimizer", verified=False, topics=("optimizer", "slsqp")),
    # BFGS was published independently in 1970 by all four of its initials;
    # Fletcher's is the one usually cited for the update formula itself.
    _ref("Fletcher1970", """
@article{Fletcher1970,
  author  = {Fletcher, R.},
  title   = {A new approach to variable metric algorithms},
  journal = {Comput. J.},
  volume  = {13},
  pages   = {317--322},
  year    = {1970},
  doi     = {10.1093/comjnl/13.3.317}
}""", "the BFGS optimizer", verified=True, topics=("optimizer", "bfgs")),
    _ref("Liu1989", """
@article{Liu1989,
  author  = {Liu, Dong C. and Nocedal, Jorge},
  title   = {On the limited memory {BFGS} method for large scale optimization},
  journal = {Math. Program.},
  volume  = {45},
  pages   = {503--528},
  year    = {1989},
  doi     = {10.1007/BF01589116}
}""", "the L-BFGS optimizer", verified=True,
         topics=("optimizer", "l-bfgs")),
    _ref("Polak1969", """
@article{Polak1969,
  author  = {Polak, E. and Ribi{\\`e}re, G.},
  title   = {Note sur la convergence de m{\\'e}thodes de directions
             conjugu{\\'e}es},
  journal = {Rev. Fr. Inform. Rech. Oper.},
  volume  = {3},
  pages   = {35--43},
  year    = {1969},
  doi     = {10.1051/m2an/196903R100351}
}""", "the Polak-Ribiere nonlinear conjugate gradient", verified=True,
         topics=("optimizer", "cg")),
]

# --------------------------------------------------------------------------- #
# Codes.
# --------------------------------------------------------------------------- #

_CODES = [
    _ref("Mandacaru", """
@software{Mandacaru,
  author  = {Seixas, Leandro},
  title   = {Mandacaru: fermionic quantum simulation with variational quantum algorithms},
  url     = {https://github.com/seixas-research/mandacaru},
  year    = {2026}
}""", "this code", topics=("code",)),
    _ref("Larsen2017", """
@article{Larsen2017,
  author  = {Larsen, Ask Hjorth and Mortensen, Jens J{\\o}rgen and Blomqvist,
             Jakob and others},
  title   = {The atomic simulation environment---a {P}ython library for working
             with atoms},
  journal = {J. Phys.: Condens. Matter},
  volume  = {29},
  pages   = {273002},
  year    = {2017},
  doi     = {10.1088/1361-648X/aa680e}
}""", "the ASE calculator interface", verified=False, topics=("code",)),
    _ref("Harris2020", """
@article{Harris2020,
  author  = {Harris, Charles R. and Millman, K. Jarrod and van der Walt,
             St{\\'e}fan J. and others},
  title   = {Array programming with {N}um{P}y},
  journal = {Nature},
  volume  = {585},
  pages   = {357--362},
  year    = {2020},
  doi     = {10.1038/s41586-020-2649-2}
}""", "NumPy", verified=False, topics=("code",)),
    _ref("Virtanen2020", """
@article{Virtanen2020,
  author  = {Virtanen, Pauli and Gommers, Ralf and Oliphant, Travis E. and
             others},
  title   = {{S}ci{P}y 1.0: fundamental algorithms for scientific computing in
             {P}ython},
  journal = {Nat. Methods},
  volume  = {17},
  pages   = {261--272},
  year    = {2020},
  doi     = {10.1038/s41592-019-0686-2}
}""", "SciPy", verified=False, topics=("code",)),
    _ref("Qiskit2024", """
@misc{Qiskit2024,
  author        = {Javadi-Abhari, Ali and Treinish, Matthew and
                   Krsulich, Kevin and others},
  title         = {Quantum computing with {Q}iskit},
  year          = {2024},
  eprint        = {2405.08810},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2405.08810}
}""", "circuit construction, transpilation and the Estimator primitive",
         verified=False, topics=("code", "qiskit")),
    _ref("Vidal2003", """
@article{Vidal2003,
  author  = {Vidal, Guifr{\\'e}},
  title   = {Efficient classical simulation of slightly entangled quantum
             computations},
  journal = {Phys. Rev. Lett.},
  volume  = {91},
  pages   = {147902},
  year    = {2003},
  doi     = {10.1103/PhysRevLett.91.147902}
}""", "the matrix-product-state simulation of a circuit on the 'AER_mps' "
         "device (bond dimension truncation)", verified=True,
         topics=("code", "mps")),
    _ref("Schollwoeck2011", """
@article{Schollwoeck2011,
  author  = {Schollw{\\"o}ck, Ulrich},
  title   = {The density-matrix renormalization group in the age of matrix
             product states},
  journal = {Ann. Phys.},
  volume  = {326},
  pages   = {96--192},
  year    = {2011},
  doi     = {10.1016/j.aop.2010.09.012}
}""", "the matrix-product-state representation and its truncation on the "
         "'AER_mps' device (max_bond_dimension)", verified=True,
         topics=("code", "mps")),
]

#: Every reference, keyed by its BibTeX key.
REFERENCES = {r.key: r for r in
              (_ALGORITHMS + _POOLS + _MAPPINGS + _BASES + _OPTIMIZERS
               + _CODES)}

#: Entries whose record was not read from a local source; a manuscript should
#: check these against the journal.
UNVERIFIED = tuple(k for k, r in REFERENCES.items() if not r.verified)


def resolve(keys) -> list:
    """The :class:`Reference` objects for ``keys``, in database order.

    Order is the database's, not the caller's, so the same run always produces
    the same file whatever order the keys were collected in.  An unknown key
    raises rather than being dropped -- a silently missing citation is worse
    than a loud one.
    """
    wanted = set(keys)
    unknown = sorted(wanted - set(REFERENCES))
    if unknown:
        raise KeyError(f"no bibliography entry for {unknown}; known keys are "
                       f"{sorted(REFERENCES)}")
    return [r for key, r in REFERENCES.items() if key in wanted]


def bibtex(keys, header: str | None = None) -> str:
    """Render ``keys`` as a BibTeX file.

    Each entry is preceded by a comment saying what in the run pulled it in,
    and by `` % unverified`` when the record was not read from a local source.
    """
    lines = []
    if header:
        lines += [f"% {line}" if line else "%" for line in header.splitlines()]
        lines.append("")
    for reference in resolve(keys):
        lines.append(f"% {reference.note}"
                     + ("" if reference.verified else "  [unverified record]"))
        lines.append(reference.entry)
        lines.append("")
    return "\n".join(lines)
