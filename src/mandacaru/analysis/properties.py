"""Result views for crystal elastic constants, IR/Raman/NAC spectroscopy, LDOS, and STM."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .. import _native


@dataclass(frozen=True)
class ElasticConstantsResult:
    """Voigt 6x6 crystal elastic constants, compliance, VRH moduli, and Born stability."""

    stiffness_au: np.ndarray
    stiffness_gpa: np.ndarray
    compliance_inv_gpa: np.ndarray
    moduli_gpa: dict
    stability: dict
    equilibrium_stress_gpa: np.ndarray
    volume_bohr3: float
    space_group_number: int
    space_group_symbol: str
    crystal_system: str
    point_group: str
    laue_class: str
    strain_directions: np.ndarray
    deformed_runs: int
    fit_residual_gpa: float
    method: str
    convention: str
    relaxed_ions: bool

    @classmethod
    def from_native(cls, raw: dict) -> ElasticConstantsResult:
        return cls(
            stiffness_au=np.asarray(raw["stiffness_au"], dtype=float),
            stiffness_gpa=np.asarray(raw["stiffness_gpa"], dtype=float),
            compliance_inv_gpa=np.asarray(raw["compliance_inv_gpa"], dtype=float),
            moduli_gpa=dict(raw["moduli_gpa"]),
            stability=dict(raw["stability"]),
            equilibrium_stress_gpa=np.asarray(raw["equilibrium_stress_gpa"], dtype=float),
            volume_bohr3=float(raw["volume_bohr3"]),
            space_group_number=int(raw["space_group_number"]),
            space_group_symbol=str(raw["space_group_symbol"]),
            crystal_system=str(raw["crystal_system"]),
            point_group=str(raw["point_group"]),
            laue_class=str(raw["laue_class"]),
            strain_directions=np.asarray(raw["strain_directions"], dtype=float),
            deformed_runs=int(raw["deformed_runs"]),
            fit_residual_gpa=float(raw["fit_residual_gpa"]),
            method=str(raw["method"]),
            convention=str(raw["convention"]),
            relaxed_ions=bool(raw["relaxed_ions"]),
        )


@dataclass(frozen=True)
class SpectroscopyResult:
    """Vibrational modes, IR intensities, Raman activities, and optional periodic NAC."""

    force_constants: np.ndarray
    modes: dict
    born_charges: np.ndarray
    sum_rule: dict
    ir: list[dict]
    raman: list[dict] | None
    polarizability_au: np.ndarray | None = None
    dielectric_inf: np.ndarray | None = None
    dalpha_dr_au: np.ndarray | None = None
    volume_bohr3: float | None = None
    masses_amu: np.ndarray | None = None
    numbers: np.ndarray | None = None
    positions_bohr: np.ndarray | None = None
    cell_bohr: np.ndarray | None = None
    periodic: bool = False

    @classmethod
    def from_native(cls, raw: dict, *, numbers=None, positions_bohr=None, cell_bohr=None, periodic: bool = False) -> SpectroscopyResult:
        return cls(
            force_constants=np.asarray(raw["force_constants"], dtype=float),
            modes=dict(raw["modes"]),
            born_charges=np.asarray(raw["born_charges"], dtype=float),
            sum_rule=dict(raw["sum_rule"]),
            ir=list(raw["ir"]),
            raman=None if raw.get("raman") is None else list(raw["raman"]),
            polarizability_au=None if raw.get("polarizability_au") is None else np.asarray(raw["polarizability_au"], dtype=float),
            dielectric_inf=None if raw.get("dielectric_inf") is None else np.asarray(raw["dielectric_inf"], dtype=float),
            dalpha_dr_au=None if raw.get("dalpha_dr_au") is None else np.asarray(raw["dalpha_dr_au"], dtype=float),
            volume_bohr3=None if raw.get("volume_bohr3") is None else float(raw["volume_bohr3"]),
            masses_amu=None if raw.get("masses_amu") is None else np.asarray(raw["masses_amu"], dtype=float),
            numbers=None if numbers is None else np.asarray(numbers, dtype=int),
            positions_bohr=None if positions_bohr is None else np.asarray(positions_bohr, dtype=float),
            cell_bohr=None if cell_bohr is None else np.asarray(cell_bohr, dtype=float),
            periodic=bool(periodic),
        )

    def with_nac(self, q_direction=None) -> SpectroscopyResult:
        """Re-evaluate periodic phonon, IR, and Raman spectra with NAC along ``q_direction`` (or off if ``None``)."""
        if self.dielectric_inf is None or self.volume_bohr3 is None or self.masses_amu is None:
            raise ValueError("NAC requires a periodic spectroscopy result with dielectric_inf and volume_bohr3")
        raw = _native.apply_nac_spectroscopy(
            self.force_constants.tolist(),
            self.masses_amu.tolist(),
            self.born_charges.tolist(),
            self.dielectric_inf.tolist(),
            self.volume_bohr3,
            dalpha_dr_au=None if self.dalpha_dr_au is None else self.dalpha_dr_au.tolist(),
            q_direction=None if q_direction is None else [float(v) for v in q_direction],
        )
        return SpectroscopyResult(
            force_constants=self.force_constants,
            modes=dict(raw["modes"]),
            born_charges=self.born_charges,
            sum_rule=self.sum_rule,
            ir=list(raw["ir"]),
            raman=None if raw.get("raman") is None else list(raw["raman"]),
            polarizability_au=self.polarizability_au,
            dielectric_inf=self.dielectric_inf,
            dalpha_dr_au=self.dalpha_dr_au,
            volume_bohr3=self.volume_bohr3,
            masses_amu=self.masses_amu,
            numbers=self.numbers,
            positions_bohr=self.positions_bohr,
            cell_bohr=self.cell_bohr,
            periodic=self.periodic,
        )

    def ir_spectrum(self, grid_cm1, width_cm1=15.0, broadening="lorentzian", min_freq_cm1=1.0):
        """Broadened IR spectrum (km/mol * cm) on ``grid_cm1``."""
        positions = [float(m["frequency_cm1"]) for m in self.ir]
        intensities = [float(m["intensity_km_mol"]) for m in self.ir]
        return np.asarray(
            _native.broaden_vibrational_spectrum(
                positions, intensities, [float(v) for v in grid_cm1],
                width_cm1=float(width_cm1), broadening=broadening, min_freq_cm1=float(min_freq_cm1),
            ),
            dtype=float,
        )

    def export_normal_mode(
        self,
        path,
        mode_index: int,
        *,
        style: str = "trajectory",
        amplitude: float = 0.2,
        n_frames: int = 24,
        supercell=(1, 1, 1),
        phase: float = 0.0,
        vector_scale: str = "displacement",
        atoms=None,
    ):
        """Export a chosen normal mode as an animation trajectory or fixed geometry with vectors."""
        from ..units import to_bohr

        if atoms is not None:
            nums = [int(z) for z in atoms.numbers]
            pos_bohr = np.asarray(to_bohr(atoms.positions), dtype=float).tolist()
            cell_bohr = np.asarray(to_bohr(np.asarray(atoms.cell)), dtype=float).tolist()
            periodic = bool(any(atoms.pbc))
        elif self.numbers is not None and self.positions_bohr is not None:
            nums = [int(z) for z in self.numbers.tolist()]
            pos_bohr = self.positions_bohr.tolist()
            cell_bohr = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] if self.cell_bohr is None else self.cell_bohr.tolist()
            periodic = self.periodic
        else:
            raise ValueError("pass atoms=... or obtain SpectroscopyResult from a calculator to export normal modes")
        freqs = np.asarray(self.modes["frequencies_cm1"], dtype=float)
        evecs = np.asarray(self.modes["eigenvectors"], dtype=float)
        idx = int(mode_index)
        return _export_normal_mode_common(
            path=path,
            periodic=periodic,
            cell_bohr=cell_bohr,
            numbers=nums,
            positions_bohr=pos_bohr,
            masses_amu=None if self.masses_amu is None else self.masses_amu.tolist(),
            q_frac=[0.0, 0.0, 0.0],
            mode_index=idx,
            frequency_cm1=float(freqs[idx]),
            evec_re=evecs[:, idx].tolist(),
            evec_im=None,
            style=style,
            amplitude=amplitude,
            n_frames=n_frames,
            supercell=supercell,
            phase=phase,
            vector_scale=vector_scale,
        )

    def raman_spectrum(self, grid_cm1, width_cm1=15.0, broadening="lorentzian", min_freq_cm1=1.0):
        """Broadened powder-averaged Raman spectrum (Ang^4/amu * cm) on ``grid_cm1``."""
        if self.raman is None:
            raise ValueError("Raman activities were not computed")
        positions = [float(m["frequency_cm1"]) for m in self.raman]
        intensities = [float(m["activity_ang4_amu"]) for m in self.raman]
        return np.asarray(
            _native.broaden_vibrational_spectrum(
                positions, intensities, [float(v) for v in grid_cm1],
                width_cm1=float(width_cm1), broadening=broadening, min_freq_cm1=float(min_freq_cm1),
            ),
            dtype=float,
        )

    def export_normal_mode(
        self,
        path,
        mode_index: int,
        *,
        style: str = "trajectory",
        amplitude: float = 0.2,
        n_frames: int = 24,
        supercell=(1, 1, 1),
        phase: float = 0.0,
        vector_scale: str = "displacement",
        atoms=None,
    ):
        """Export a chosen normal mode as an animation trajectory or fixed geometry with vectors."""
        from ..units import to_bohr

        if atoms is not None:
            nums = [int(z) for z in atoms.numbers]
            pos_bohr = np.asarray(to_bohr(atoms.positions), dtype=float).tolist()
            cell_bohr = np.asarray(to_bohr(np.asarray(atoms.cell)), dtype=float).tolist()
            periodic = bool(any(atoms.pbc))
        elif self.numbers is not None and self.positions_bohr is not None:
            nums = [int(z) for z in self.numbers.tolist()]
            pos_bohr = self.positions_bohr.tolist()
            cell_bohr = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] if self.cell_bohr is None else self.cell_bohr.tolist()
            periodic = self.periodic
        else:
            raise ValueError("pass atoms=... or obtain SpectroscopyResult from a calculator to export normal modes")
        freqs = np.asarray(self.modes["frequencies_cm1"], dtype=float)
        evecs = np.asarray(self.modes["eigenvectors"], dtype=float)
        idx = int(mode_index)
        return _export_normal_mode_common(
            path=path,
            periodic=periodic,
            cell_bohr=cell_bohr,
            numbers=nums,
            positions_bohr=pos_bohr,
            masses_amu=None if self.masses_amu is None else self.masses_amu.tolist(),
            q_frac=[0.0, 0.0, 0.0],
            mode_index=idx,
            frequency_cm1=float(freqs[idx]),
            evec_re=evecs[:, idx].tolist(),
            evec_im=None,
            style=style,
            amplitude=amplitude,
            n_frames=n_frames,
            supercell=supercell,
            phase=phase,
            vector_scale=vector_scale,
        )


@dataclass(frozen=True)
class LdosResult:
    """3D energy-windowed real-space Local Density of States (LDOS) with volumetric export."""

    shape: tuple[int, int, int]
    origin_bohr: np.ndarray
    step_bohr: np.ndarray
    cell_bohr: np.ndarray | None
    periodic: bool
    numbers: np.ndarray
    positions_bohr: np.ndarray
    total: np.ndarray
    channels: tuple[np.ndarray, ...]
    window_ha: tuple[float, float]
    fermi_ha: float
    integrated_states: float
    context: object

    @classmethod
    def from_native(cls, raw: dict, context: object) -> LdosResult:
        return cls(
            shape=tuple(int(n) for n in raw["shape"]),
            origin_bohr=np.asarray(raw["origin_bohr"], dtype=float),
            step_bohr=np.asarray(raw["step_bohr"], dtype=float),
            cell_bohr=None if raw.get("cell_bohr") is None else np.asarray(raw["cell_bohr"], dtype=float),
            periodic=bool(raw["periodic"]),
            numbers=np.asarray(list(raw["numbers"]), dtype=int),
            positions_bohr=np.asarray(raw["positions_bohr"], dtype=float),
            total=np.asarray(raw["total"], dtype=float),
            channels=tuple(np.asarray(c, dtype=float) for c in raw["channels"]),
            window_ha=(float(raw["window_ha"][0]), float(raw["window_ha"][1])),
            fermi_ha=float(raw["fermi_ha"]),
            integrated_states=float(raw["integrated_states"]),
            context=context,
        )

    def write(self, path, format=None, spin=None, comment="Mandacaru LDOS [e/Bohr^3]"):
        """Export total (or selected spin channel) 3D LDOS grid to Gaussian ``.cube`` or ``.xsf``."""
        from ..utils.cube import detect_format

        data = self.total if spin is None else self.channels[int(spin)]
        self.context.write_field(
            str(path),
            np.ascontiguousarray(data, dtype=float),
            self.origin_bohr.tolist(),
            self.step_bohr.tolist(),
            self.numbers.tolist(),
            self.positions_bohr.tolist(),
            format=detect_format(path, format),
            charges=self.numbers.astype(float).tolist(),
            cell=None if self.cell_bohr is None else self.cell_bohr.tolist(),
            periodic=self.periodic,
            comment=str(comment),
        )
        return str(Path(path))


@dataclass(frozen=True)
class StmImage:
    """2D Tersoff-Hamann simulated STM image (constant-height LDOS or constant-current height)."""

    mode: str
    bias_v: float
    window_ha: tuple[float, float]
    fermi_ha: float
    shape: tuple[int, int]
    x_ang: np.ndarray
    y_ang: np.ndarray
    image: np.ndarray
    image_units: str
    parameter: float
    clamped_pixels: int

    @classmethod
    def from_native(cls, raw: dict) -> StmImage:
        return cls(
            mode=str(raw["mode"]),
            bias_v=float(raw["bias_v"]),
            window_ha=(float(raw["window_ha"][0]), float(raw["window_ha"][1])),
            fermi_ha=float(raw["fermi_ha"]),
            shape=(int(raw["shape"][0]), int(raw["shape"][1])),
            x_ang=np.asarray(raw["x_ang"], dtype=float),
            y_ang=np.asarray(raw["y_ang"], dtype=float),
            image=np.asarray(raw["image"], dtype=float),
            image_units=str(raw["image_units"]),
            parameter=float(raw["parameter"]),
            clamped_pixels=int(raw["clamped_pixels"]),
        )

    def save_npz(self, path):
        """Save 2D STM coordinates and image to a NumPy ``.npz`` archive."""
        out = Path(path)
        np.savez(
            out,
            x_ang=self.x_ang,
            y_ang=self.y_ang,
            image=self.image,
            bias_v=self.bias_v,
            parameter=self.parameter,
            mode=self.mode,
            image_units=self.image_units,
        )
        return str(out)

    def save_json(self, path):
        """Save 2D STM metadata and arrays to JSON."""
        out = Path(path)
        payload = {
            "mode": self.mode,
            "bias_v": self.bias_v,
            "window_ha": list(self.window_ha),
            "fermi_ha": self.fermi_ha,
            "shape": list(self.shape),
            "image_units": self.image_units,
            "parameter": self.parameter,
            "clamped_pixels": self.clamped_pixels,
            "x_ang": self.x_ang.tolist(),
            "y_ang": self.y_ang.tolist(),
            "image": self.image.tolist(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(out)

    def save_csv(self, path):
        """Save 2D STM pixels as ``x_ang,y_ang,value`` CSV rows."""
        out = Path(path)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["x_ang", "y_ang", f"value_{self.image_units}"])
            for x, y, v in zip(self.x_ang.ravel(), self.y_ang.ravel(), self.image.ravel()):
                writer.writerow([float(x), float(y), float(v)])
        return str(out)

    def plot(self, path=None, **kwargs):
        """Plot this STM image with Matplotlib (:func:`mandacaru.utils.stm_plot.plot_stm`)."""
        from ..utils.stm_plot import plot_stm

        return plot_stm(self, path=path, **kwargs)


def _export_normal_mode_common(
    *,
    path,
    periodic: bool,
    cell_bohr,
    numbers,
    positions_bohr,
    masses_amu,
    q_frac,
    mode_index: int,
    frequency_cm1: float,
    evec_re,
    evec_im,
    style: str,
    amplitude: float,
    n_frames: int,
    supercell,
    phase: float,
    vector_scale: str,
):
    """Thin I/O wrapper converting Rust-generated normal-mode frames or vectors to ASE/XSF files."""
    from ase import Atoms
    from ase.io import write as ase_write

    out_path = Path(path)
    ext = out_path.suffix.lower()
    sc = [int(n) for n in supercell]
    qf = [float(v) for v in q_frac]

    if style == "trajectory":
        raw = _native.normal_mode_trajectory(
            bool(periodic),
            cell_bohr,
            numbers,
            positions_bohr,
            int(mode_index),
            float(frequency_cm1),
            evec_re,
            eigenvector_im=evec_im,
            masses_amu=masses_amu,
            q_frac=qf,
            amplitude_angstrom=float(amplitude),
            n_frames=int(n_frames),
            supercell=sc,
            initial_phase_rad=float(phase),
        )
        if ext == ".axsf":
            out_path.write_text(str(raw["axsf"]), encoding="utf-8")
            return raw
        cell_ang = np.asarray(raw["cell_angstrom"], dtype=float)
        nums = list(raw["numbers"])
        pbc = bool(raw["periodic"])
        pos_frames = np.asarray(raw["frames_positions_ang"], dtype=float)
        vel_frames = np.asarray(raw["frames_velocities_ase"], dtype=float)
        images = []
        for pos, vel in zip(pos_frames, vel_frames):
            frame = Atoms(numbers=nums, positions=pos, cell=cell_ang, pbc=pbc)
            frame.set_velocities(vel)
            frame.info["mode_index"] = int(raw["mode_index"])
            frame.info["frequency_cm1"] = float(raw["frequency_cm1"])
            frame.info["q_frac"] = [float(v) for v in raw["q_frac"]]
            images.append(frame)
        ase_write(str(out_path), images)
        return raw

    if style == "vectors":
        raw = _native.normal_mode_static_vectors(
            bool(periodic),
            cell_bohr,
            numbers,
            positions_bohr,
            int(mode_index),
            float(frequency_cm1),
            evec_re,
            eigenvector_im=evec_im,
            masses_amu=masses_amu,
            q_frac=qf,
            amplitude_angstrom=float(amplitude),
            supercell=sc,
            phase_rad=float(phase),
            vector_scale=str(vector_scale),
        )
        if ext == ".xsf":
            out_path.write_text(str(raw["xsf"]), encoding="utf-8")
            return raw
        frame = Atoms(
            numbers=list(raw["numbers"]),
            positions=np.asarray(raw["positions_ang"], dtype=float),
            cell=np.asarray(raw["cell_angstrom"], dtype=float),
            pbc=bool(raw["periodic"]),
        )
        vecs = np.asarray(raw["vectors"], dtype=float)
        frame.set_velocities(vecs)
        frame.arrays["mode_vectors"] = vecs
        frame.info["mode_index"] = int(raw["mode_index"])
        frame.info["frequency_cm1"] = float(raw["frequency_cm1"])
        frame.info["q_frac"] = [float(v) for v in raw["q_frac"]]
        frame.info["vector_scale"] = str(raw["vector_scale"])
        ase_write(str(out_path), frame)
        return raw

    raise ValueError(f"unknown normal-mode export style {style!r}; use 'trajectory' or 'vectors'")


@dataclass(frozen=True)
class VdosResult:
    """Vibrational Density of States (VDOS), atom-projected VDOS, Debye moments, and thermodynamics."""

    method: str
    q_mesh: tuple[int, int, int]
    frequencies_cm1: np.ndarray
    frequencies_thz: np.ndarray
    frequencies_mev: np.ndarray
    total_dos: np.ndarray
    integrated_dos: np.ndarray
    projected_dos: np.ndarray
    debye_temperature_k: float
    max_frequency_cm1: float
    omega2_cm1: float
    omega_log_cm1: float
    imaginary_modes: int
    thermodynamics: list[dict]
    force_constants: dict | None = None

    @classmethod
    def from_native(cls, raw: dict) -> VdosResult:
        qm = tuple(int(n) for n in raw["q_mesh"])
        return cls(
            method=str(raw["method"]),
            q_mesh=(qm[0], qm[1], qm[2]),
            frequencies_cm1=np.asarray(raw["frequencies_cm1"], dtype=float),
            frequencies_thz=np.asarray(raw["frequencies_thz"], dtype=float),
            frequencies_mev=np.asarray(raw["frequencies_mev"], dtype=float),
            total_dos=np.asarray(raw["total_dos"], dtype=float),
            integrated_dos=np.asarray(raw["integrated_dos"], dtype=float),
            projected_dos=np.asarray(raw["projected_dos"], dtype=float),
            debye_temperature_k=float(raw["debye_temperature_k"]),
            max_frequency_cm1=float(raw["max_frequency_cm1"]),
            omega2_cm1=float(raw["omega2_cm1"]),
            omega_log_cm1=float(raw["omega_log_cm1"]),
            imaginary_modes=int(raw["imaginary_modes"]),
            thermodynamics=[dict(t) for t in raw["thermodynamics"]],
            force_constants=None if raw.get("force_constants") is None else dict(raw["force_constants"]),
        )

    def plot(self, path=None, **kwargs):
        """Plot total and atom-projected VDOS (:func:`mandacaru.utils.stm_plot.plot_vdos`)."""
        from ..utils.stm_plot import plot_vdos

        return plot_vdos(self, path=path, **kwargs)


@dataclass(frozen=True)
class DfptPhononResult:
    """All-electron NAO-AE DFPT phonon q-mesh, real-space IFCs, dispersion, VDOS, and mode export."""

    cell_bohr: np.ndarray
    numbers: np.ndarray
    positions_bohr: np.ndarray
    masses_amu: np.ndarray
    q_mesh: tuple[int, int, int]
    fermi_ha: float
    q_points: list[dict]
    dispersion_q_points: np.ndarray
    dispersion_cm1: np.ndarray
    dispersion_thz: np.ndarray
    force_constants: dict
    vdos: VdosResult | None = None

    @classmethod
    def from_native(cls, raw: dict) -> DfptPhononResult:
        qm = tuple(int(n) for n in raw["q_mesh"])
        return cls(
            cell_bohr=np.asarray(raw["cell_bohr"], dtype=float),
            numbers=np.asarray(list(raw["numbers"]), dtype=int),
            positions_bohr=np.asarray(raw["positions_bohr"], dtype=float),
            masses_amu=np.asarray(raw["masses_amu"], dtype=float),
            q_mesh=(qm[0], qm[1], qm[2]),
            fermi_ha=float(raw["fermi_ha"]),
            q_points=[dict(q) for q in raw["q_points"]],
            dispersion_q_points=np.asarray(raw["dispersion_q_points"], dtype=float),
            dispersion_cm1=np.asarray(raw["dispersion_cm1"], dtype=float),
            dispersion_thz=np.asarray(raw["dispersion_thz"], dtype=float),
            force_constants=dict(raw["force_constants"]),
            vdos=None if raw.get("vdos") is None else VdosResult.from_native(raw["vdos"]),
        )

    def modes_at(self, q_point=(0.0, 0.0, 0.0)) -> dict:
        """Evaluate DFPT-interpolated phonon frequencies and eigenvectors at any fractional ``q_point``."""
        return _native.ifc_dynamical_modes(self.force_constants, [float(v) for v in q_point])

    def vdos_on_mesh(
        self,
        *,
        q_mesh=(8, 8, 8),
        method="gaussian",
        width_cm1=10.0,
        n_points=400,
        f_min_cm1=0.0,
        f_max_cm1=0.0,
        temperatures_k=(100.0, 300.0),
    ) -> VdosResult:
        """Re-evaluate VDOS and harmonic thermodynamics on a new q-mesh from the DFPT IFCs."""
        raw = _native.vdos_from_ifc(
            self.force_constants,
            q_mesh=[int(n) for n in q_mesh],
            method=str(method),
            width_cm1=float(width_cm1),
            n_points=int(n_points),
            f_min_cm1=float(f_min_cm1),
            f_max_cm1=float(f_max_cm1),
            temperatures_k=[float(t) for t in temperatures_k],
        )
        return VdosResult.from_native(raw)

    def export_normal_mode(
        self,
        path,
        mode_index: int,
        *,
        q_point=(0.0, 0.0, 0.0),
        style: str = "trajectory",
        amplitude: float = 0.2,
        n_frames: int = 24,
        supercell=(2, 2, 2),
        phase: float = 0.0,
        vector_scale: str = "displacement",
    ):
        """Export any DFPT phonon mode at ``q_point`` as an animation trajectory or static velocity arrows."""
        modes = self.modes_at(q_point)
        idx = int(mode_index)
        freqs = np.asarray(modes["frequencies_cm1"], dtype=float)
        evecs_re = np.asarray(modes["eigenvectors_re"], dtype=float)
        evecs_im = np.asarray(modes["eigenvectors_im"], dtype=float)
        return _export_normal_mode_common(
            path=path,
            periodic=True,
            cell_bohr=self.cell_bohr.tolist(),
            numbers=[int(z) for z in self.numbers.tolist()],
            positions_bohr=self.positions_bohr.tolist(),
            masses_amu=self.masses_amu.tolist(),
            q_frac=[float(v) for v in q_point],
            mode_index=idx,
            frequency_cm1=float(freqs[idx]),
            evec_re=evecs_re[:, idx].tolist(),
            evec_im=evecs_im[:, idx].tolist(),
            style=style,
            amplitude=amplitude,
            n_frames=n_frames,
            supercell=supercell,
            phase=phase,
            vector_scale=vector_scale,
        )


@dataclass(frozen=True)
class SuperconductivityResult:
    """Migdal-Eliashberg (Matsubara & real-axis), McMillan/Allen-Dynes, and BCS superconductivity."""

    spectrum: dict
    eliashberg: dict
    bcs: dict
    phonons: DfptPhononResult | None = None

    @classmethod
    def from_native(cls, raw: dict) -> SuperconductivityResult:
        return cls(
            spectrum=dict(raw["spectrum"]),
            eliashberg=dict(raw["eliashberg"]),
            bcs=dict(raw["bcs"]),
            phonons=None if raw.get("phonons") is None else DfptPhononResult.from_native(raw["phonons"]),
        )

    @property
    def lambda_ep(self) -> float:
        return float(self.spectrum["lambda"])

    @property
    def tc_eliashberg_k(self) -> float:
        return float(self.eliashberg["tc_eliashberg_k"])

    @property
    def tc_allen_dynes_k(self) -> float:
        return float(self.eliashberg["allen_dynes"]["tc_allen_dynes_k"])

    @property
    def tc_mcmillan_k(self) -> float:
        return float(self.eliashberg["allen_dynes"]["tc_mcmillan_k"])

    @property
    def tc_bcs_k(self) -> float:
        return float(self.bcs["tc_bcs_renormalized_k"])

    @property
    def delta_0_mev(self) -> float:
        return float(self.eliashberg["delta_0_mev"])

    def plot_a2f(self, path=None, **kwargs):
        """Plot Eliashberg spectral function alpha^2 F(omega) and cumulative lambda(omega)."""
        from ..utils.stm_plot import plot_a2f

        return plot_a2f(self, path=path, **kwargs)

    def plot_gap(self, path=None, **kwargs):
        """Plot superconducting gap Delta(T) and real-axis tunneling DOS N_s(omega)/N(E_F)."""
        from ..utils.stm_plot import plot_eliashberg_gap

        return plot_eliashberg_gap(self, path=path, **kwargs)
