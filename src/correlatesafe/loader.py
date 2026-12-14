"""Unified data loader and metadata QC auditor for Challenge 1.22 (FusionScope).

Loads open-format TIFF/NPY channels and JSON sidecars across all three specimens:
  1. Brass (two-phase Cu-Zn alloy + inclusion)
  2. Polymer (PS/LDPE on Si — broad_area and fine_area)
  3. Superconducting Wire (Nb3Sn — 60 um field, nested 20 um AFM, 700 um overview)

Explicitly extracts calibration, registration, and acquisition-cost metadata so
downstream modules can enforce evidence-backed attribution and scientific refusals.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tifffile


@dataclass
class ChannelData:
    """Single microscopy channel with physical geometry and metadata."""

    name: str
    array: np.ndarray
    path: Path
    units: str = ""
    width_um: Optional[float] = None
    height_um: Optional[float] = None
    origin_x_um: Optional[float] = None
    origin_y_um: Optional[float] = None
    rotation_deg: float = 0.0
    is_correlated_flag: Optional[bool] = None
    calibrated: Optional[bool] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.array.shape

    @property
    def pixel_size_x_um(self) -> Optional[float]:
        if self.width_um is not None and self.array.ndim >= 2:
            return float(self.width_um) / float(self.array.shape[1])
        return None

    @property
    def pixel_size_y_um(self) -> Optional[float]:
        if self.height_um is not None and self.array.ndim >= 2:
            return float(self.height_um) / float(self.array.shape[0])
        return None


@dataclass
class SpectralCube:
    """Raw 2048-channel EDS spectral cube + energy axis + acquisition timing."""

    counts: np.ndarray  # (Y, X, E)
    energy_eV: np.ndarray  # (E,)
    cumulative_counts: np.ndarray  # (E,)
    real_time_s: Optional[float] = None
    live_time_s: Optional[float] = None
    real_time_map_s: Optional[np.ndarray] = None
    width_um: Optional[float] = None
    height_um: Optional[float] = None
    point_spectrum_counts: Optional[np.ndarray] = None
    point_spectrum_energy_eV: Optional[np.ndarray] = None


@dataclass
class SampleBundle:
    """Container for one specimen (or sub-region) with channels and QC flags."""

    sample_id: str
    display_name: str
    root_dir: Path
    channels: Dict[str, ChannelData] = field(default_factory=dict)
    spectral_cube: Optional[SpectralCube] = None
    qc_flags: List[str] = field(default_factory=list)
    metadata_notes: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str) -> ChannelData:
        return self.channels[key]

    def has(self, key: str) -> bool:
        return key in self.channels


def _find_nested(obj: Any, targets: set[str], out: Dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in targets and k not in out and not isinstance(v, (dict, list)):
                out[k] = v
            elif isinstance(v, dict):
                _find_nested(v, targets, out)


def _load_sidecar(path: Path) -> Dict[str, Any]:
    jpath = path.with_suffix(".json")
    if jpath.exists():
        with open(jpath, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _load_channel(name: str, path: Path) -> ChannelData:
    if path.suffix.lower() == ".npy":
        arr = np.load(path).astype(np.float32)
    else:
        arr = tifffile.imread(path).astype(np.float32)

    meta = _load_sidecar(path)
    flat: Dict[str, Any] = {}
    _find_nested(
        meta,
        {
            "scan_width_um",
            "scan_height_um",
            "regionWidth",
            "regionHeight",
            "regionXOrigin",
            "regionYOrigin",
            "region_origin_x_um",
            "region_origin_y_um",
            "rotationAngle",
            "region_rotation_angle",
            "units",
            "signal_units",
            "calibrated",
            "regionIsCorrelated",
            "region_is_correlated_flag",
        },
        flat,
    )

    width_um = flat.get("scan_width_um", flat.get("regionWidth"))
    height_um = flat.get("scan_height_um", flat.get("regionHeight"))
    origin_x = flat.get("region_origin_x_um", flat.get("regionXOrigin"))
    origin_y = flat.get("region_origin_y_um", flat.get("regionYOrigin"))
    rot = float(flat.get("region_rotation_angle", flat.get("rotationAngle", 0.0)) or 0.0)
    units = str(flat.get("signal_units", flat.get("units", "")) or "")
    is_corr = flat.get("region_is_correlated_flag", flat.get("regionIsCorrelated"))
    cal = flat.get("calibrated")

    return ChannelData(
        name=name,
        array=arr,
        path=path,
        units=units,
        width_um=float(width_um) if width_um is not None else None,
        height_um=float(height_um) if height_um is not None else None,
        origin_x_um=float(origin_x) if origin_x is not None else None,
        origin_y_um=float(origin_y) if origin_y is not None else None,
        rotation_deg=rot,
        is_correlated_flag=bool(is_corr) if is_corr is not None else None,
        calibrated=bool(cal) if cal is not None else None,
        meta=meta,
    )


def default_data_root() -> Path:
    env = os.environ.get("CORRELATESAFE_DATA_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def load_brass(data_root: Optional[Path] = None) -> SampleBundle:
    root = (data_root or default_data_root()) / "brass" / "FusionScope_Hackathon_Brass_Dataset_20261202" / "data" / "Brass"
    sba = root / "SEM_BSD_AFM"
    eds = root / "EDS"
    survey = root / "optional_survey" / "Survey"

    bundle = SampleBundle(
        sample_id="brass",
        display_name="Two-Phase Brass Alloy (Cu-Zn + Inclusion)",
        root_dir=root,
        qc_flags=[
            "shipped_afm_alignment_manual_visual_only",
            "eds_percent_uncalibrated_instrument_layer",
            "bsd_experimental_non_commercial",
        ],
    )

    ch_map = {
        "sem_se": sba / "sem_secondary_electron.tif",
        "bsd_ne": sba / "bsd_NE.tif",
        "bsd_nw": sba / "bsd_NW.tif",
        "bsd_se": sba / "bsd_SE.tif",
        "bsd_sw": sba / "bsd_SW.tif",
        "bsd_comp": sba / "composition_processed.tif",
        "bsd_height_saved": sba / "height_shape_from_shading_processed.tif",
        "afm_trace_raw": sba / "afm_height_trace_acquired.tif",
        "afm_trace_proc": sba / "afm_height_trace_processed.tif",
        "afm_retrace_proc": sba / "afm_height_retrace_processed.tif",
        "afm_trace_shipped_aligned": sba / "afm_height_trace_processed_feature_aligned_to_sem.npy",
        "afm_retrace_shipped_aligned": sba / "afm_height_retrace_processed_feature_aligned_to_sem.npy",
        "eds_cu_native": eds / "eds_Cu_element_map.tif",
        "eds_zn_native": eds / "eds_Zn_element_map.tif",
        "eds_cu_sem_grid": eds / "eds_Cu_map_on_sem_grid.npy",
        "eds_zn_sem_grid": eds / "eds_Zn_map_on_sem_grid.npy",
    }
    if (survey / "sem_secondary_electron_survey.tif").exists():
        ch_map["sem_survey_separate"] = survey / "sem_secondary_electron_survey.tif"

    for k, p in ch_map.items():
        if p.exists():
            bundle.channels[k] = _load_channel(k, p)

    # Inherit SEM grid physical dimensions for derived on_sem_grid/aligned channels
    sem = bundle.channels["sem_se"]
    for k in ("afm_trace_shipped_aligned", "afm_retrace_shipped_aligned", "eds_cu_sem_grid", "eds_zn_sem_grid"):
        if k in bundle.channels:
            bundle.channels[k].width_um = sem.width_um
            bundle.channels[k].height_um = sem.height_um
            bundle.channels[k].origin_x_um = sem.origin_x_um
            bundle.channels[k].origin_y_um = sem.origin_y_um

    # Load raw 2048-ch EDS spectral cube
    cube_path = eds / "eds_spectral_cube_counts.npy"
    if cube_path.exists():
        b_rt = None
        b_lt = None
        meta_p = eds / "eds_spectral_cube_metadata.json"
        if meta_p.exists():
            with open(meta_p, "r", encoding="utf-8") as fh:
                cmeta = json.load(fh)
            cum_m = cmeta.get("cumulative_spectrum_metadata", {})
            if cum_m.get("realTime") is not None:
                b_rt = float(cum_m["realTime"])
            if cum_m.get("liveTime") is not None:
                b_lt = float(cum_m["liveTime"])
        bundle.spectral_cube = SpectralCube(
            counts=np.load(cube_path),
            energy_eV=np.load(eds / "eds_spectral_energy_eV.npy"),
            cumulative_counts=np.load(eds / "eds_cumulative_spectrum_counts.npy"),
            real_time_s=b_rt,
            live_time_s=b_lt,
            width_um=bundle.channels["eds_cu_native"].width_um,
            height_um=bundle.channels["eds_cu_native"].height_um,
            point_spectrum_counts=np.load(eds / "eds_point_spectrum_counts.npy")
            if (eds / "eds_point_spectrum_counts.npy").exists()
            else None,
            point_spectrum_energy_eV=np.load(eds / "eds_point_spectrum_energy_eV.npy")
            if (eds / "eds_point_spectrum_energy_eV.npy").exists()
            else None,
        )

    pkg_qc = root.parents[1] / "metadata" / "package_qc.json"
    if pkg_qc.exists():
        with open(pkg_qc, "r", encoding="utf-8") as fh:
            bundle.metadata_notes["package_qc"] = json.load(fh)
    return bundle


def load_polymer(area: str = "fine", data_root: Optional[Path] = None) -> SampleBundle:
    assert area in ("fine", "broad"), f"Unknown polymer area: {area}"
    root = (data_root or default_data_root()) / "polymer" / "FusionScope_Hackathon_Polymer_Dataset_20261202" / "data" / "Polymer"
    sub = root / ("fine_area" if area == "fine" else "broad_area")
    sba = sub / "SEM_BSD_AFM"

    bundle = SampleBundle(
        sample_id=f"polymer_{area}",
        display_name=f"Phase-Separated PS/LDPE Polymer on Si ({area.title()} Field)",
        root_dir=sub,
        qc_flags=[
            "fire_deflection_sensitivity_uncalibrated_provisional_only",
            "nominal_stage_coordinates_not_software_certified_correlated",
            "bsd_experimental_non_commercial",
        ],
    )

    if area == "fine":
        ch_map = {
            "sem_se_7p5kV": sba / "sem_se_7p5kV.tif",
            "sem_se_15kV": sba / "sem_se_15kV.tif",
            "bsd_ne": sba / "bsd_ne.tif",
            "bsd_nw": sba / "bsd_nw.tif",
            "bsd_se": sba / "bsd_se.tif",
            "bsd_sw": sba / "bsd_sw.tif",
            "bsd_comp": sba / "bsd_composition.tif",
            "bsd_height_saved": sba / "bsd_height_shape_from_shading.tif",
            "afm_trace_proc": sba / "afm_topography_trace_processed.tif",
            "afm_retrace_proc": sba / "afm_topography_retrace_processed.tif",
            "fire_topo_trace_proc": sba / "fire_topography_trace_processed.tif",
            "fire_topo_retrace_proc": sba / "fire_topography_retrace_processed.tif",
            "fire_stiffness_trace": sba / "fire_stiffness_trace.tif",
            "fire_stiffness_retrace": sba / "fire_stiffness_retrace.tif",
            "fire_adhesion_trace": sba / "fire_adhesion_trace.tif",
            "fire_adhesion_retrace": sba / "fire_adhesion_retrace.tif",
            "afm_nominal_overlap_mask": sba / "afm_nominal_overlap_mask.npy",
        }
        # Load exported EDS element maps (flagged for raw-cube verification)
        eds = sub / "EDS"
        for p in sorted(eds.glob("element_map_*.tif")):
            ch_map[f"eds_{p.stem}"] = p
        for k, p in ch_map.items():
            if p.exists():
                ch = _load_channel(k, p)
                if k.startswith("fire_stiffness") or k.startswith("fire_adhesion"):
                    ch.calibrated = False
                bundle.channels[k] = ch

        # Load raw spectral cube + real-time acquisition map (4050s!)
        cube_path = eds / "eds_spectral_cube_counts.npy"
        if cube_path.exists():
            rt = np.load(eds / "eds_realTime.npy") if (eds / "eds_realTime.npy").exists() else None
            lt = np.load(eds / "eds_liveTime.npy") if (eds / "eds_liveTime.npy").exists() else None
            bundle.spectral_cube = SpectralCube(
                counts=np.load(cube_path),
                energy_eV=np.load(eds / "eds_spectral_energy_eV.npy"),
                cumulative_counts=np.load(eds / "eds_cumulative_spectrum_counts.npy"),
                real_time_s=float(rt.sum()) if rt is not None else None,
                live_time_s=float(lt.sum()) if lt is not None else None,
                real_time_map_s=rt,
                width_um=40.0,
                height_um=40.0,
            )
            bundle.qc_flags.append("polymer_eds_long_acquisition_4050s_substrate_dominated")
    else:
        ch_map = {
            "sem_se": sba / "sem_se_broad.tif",
            "bsd_ne": sba / "bsd_ne_broad.tif",
            "bsd_nw": sba / "bsd_nw_broad.tif",
            "bsd_se": sba / "bsd_se_broad.tif",
            "bsd_sw": sba / "bsd_sw_broad.tif",
            "bsd_comp": sba / "bsd_composition_broad.tif",
            "bsd_height_saved": sba / "bsd_height_broad.tif",
            "afm_trace_proc": sba / "afm_topography_trace.tif",
            "afm_retrace_proc": sba / "afm_topography_retrace.tif",
            "fire_stiffness_trace": sba / "fire_stiffness_trace.tif",
            "fire_stiffness_retrace": sba / "fire_stiffness_retrace.tif",
            "fire_adhesion_trace": sba / "fire_adhesion_trace.tif",
            "fire_adhesion_retrace": sba / "fire_adhesion_retrace.tif",
            "afm_nominal_overlap_mask": sba / "broad_area_afm_nominal_overlap_mask.npy",
        }
        for k, p in ch_map.items():
            if p.exists():
                ch = _load_channel(k, p)
                if k.startswith("fire_stiffness") or k.startswith("fire_adhesion"):
                    ch.calibrated = False
                bundle.channels[k] = ch

    reg_meta = root / "metadata" / "registration_and_limitations.json"
    if reg_meta.exists():
        with open(reg_meta, "r", encoding="utf-8") as fh:
            bundle.metadata_notes["registration_and_limitations"] = json.load(fh)
    return bundle


def load_wire(data_root: Optional[Path] = None) -> SampleBundle:
    root = (data_root or default_data_root()) / "wire" / "Wire_Dataset" / "data" / "Superconducting_Wire"
    d = root / "AFM_SEM_EDS"

    bundle = SampleBundle(
        sample_id="wire",
        display_name="Nb3Sn Superconducting Wire Cross-Section (60 / 20 / 700 um)",
        root_dir=root,
        qc_flags=[
            "no_bsd_detector_channels_in_wire_dataset",
            "eds_uncalibrated_relative_counts_not_wt_percent",
            "wire10_60um_and_wire11_700um_separate_experiments_do_not_force_register",
            "no_functional_superconducting_jc_performance_data",
        ],
    )

    ch_map = {
        "se_60um": d / "se_60um_4000px.tif",
        "afm_topo_60um": d / "afm_topography_retrace_60um_500px.tif",
        "afm_topo_20um": d / "afm_topography_retrace_20um_500px.tif",
        "afm_phase_20um": d / "afm_phase_retrace_20um_500px.tif",
        "eds_cu_60um": d / "eds_Cu_60um_1000px.tif",
        "eds_nb_60um": d / "eds_Nb_60um_1000px.tif",
        "eds_sn_60um": d / "eds_Sn_60um_1000px.tif",
        "eds_ta_60um": d / "eds_Ta_60um_1000px.tif",
        "se_700um": d / "se_700um_1000px.tif",
        "eds_cu_700um": d / "eds_Cu_700um_1000px.tif",
        "eds_nb_700um": d / "eds_Nb_700um_1000px.tif",
        "eds_sn_700um": d / "eds_Sn_700um_1000px.tif",
        "eds_al_700um": d / "eds_Al_700um_1000px.tif",
        "eds_si_700um": d / "eds_Si_700um_1000px.tif",
        "eds_o_700um": d / "eds_O_700um_1000px.tif",
        "eds_c_700um": d / "eds_C_700um_1000px.tif",
        "eds_n_700um": d / "eds_N_700um_1000px.tif",
    }
    for k, p in ch_map.items():
        if p.exists():
            bundle.channels[k] = _load_channel(k, p)

    ds_meta = root / "metadata" / "dataset_metadata.json"
    if ds_meta.exists():
        with open(ds_meta, "r", encoding="utf-8") as fh:
            bundle.metadata_notes["dataset_metadata"] = json.load(fh)
    return bundle


def load_all_samples(data_root: Optional[Path] = None) -> Dict[str, SampleBundle]:
    return {
        "brass": load_brass(data_root),
        "polymer_fine": load_polymer("fine", data_root),
        "polymer_broad": load_polymer("broad", data_root),
        "wire": load_wire(data_root),
    }
