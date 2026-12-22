"""FastAPI backend providing 1-to-1 feature parity with the SFD Desktop App (sfdversion1/app.py)."""

from __future__ import annotations

import math
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orbital_mechanics import (
    MU,
    R_E,
    REAL_SPACECRAFT_PRESETS,
    ROCKET_ENGINE_PRESETS,
    calculate_maneuver,
    coe_to_rv,
    design_orbit,
    format_coupled_comparison,
    get_orbit_points,
    gibbs_od,
    lambert_od,
    rv_to_coe,
    solve_coupled_flight_path,
    solve_sso_inclination,
    time_of_flight_kepler,
    two_body_properties,
)
from perturbations import (
    fast_analytical_ground_track,
    propagate_long_term,
    simulate_moon_flight_path,
)

# Inlined so server startup never pays Matplotlib's heavy import/font-cache cost.
TAB_REPORT_TITLES = {
    "tab1": "Flight Path & Two-Body Coupling Analysis Report",
    "tab2": "Orbit Determination & 3D Reconstruction Report",
    "tab3": "Time of Flight & Kepler Equation Analysis Report",
    "tab4": "Impulsive Orbital Maneuvers & Propellant Report",
    "tab5": "Orbital Perturbations & Long-Term Propagation Report",
    "all": "Complete Spacecraft Orbit Design & Mission Analysis Report",
}

_REPORT_MOD = None
_PLOTS_MOD = None


def _load_report_module():
    global _REPORT_MOD
    if _REPORT_MOD is None:
        import matplotlib
        matplotlib.use("Agg")
        import report_generator as rg
        _REPORT_MOD = rg
    return _REPORT_MOD


def _load_plots_module():
    global _PLOTS_MOD
    if _PLOTS_MOD is None:
        import matplotlib
        matplotlib.use("Agg")
        import plots as pl
        _PLOTS_MOD = pl
    return _PLOTS_MOD

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"

REPORT_SCOPE_OPTIONS = [
    ("tab1", "Tab 1 Only — Flight Path & Two-Body"),
    ("tab2", "Tab 2 Only — Orbit Determination"),
    ("tab3", "Tab 3 Only — Time of Flight"),
    ("tab4", "Tab 4 Only — Orbital Maneuvers"),
    ("tab5", "Tab 5 Only — Perturbations & Propagation"),
    ("all", "All Completed Tabs (Combined Report)"),
]

DEFAULT_PRESET = "ISS (International Space Station)"

app = FastAPI(title="SFD Orbit Planner Web Edition")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

_SESSIONS_LOCK = threading.Lock()
SESSIONS: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_vec3(text: str) -> list[float]:
    parts = [float(x.strip()) for x in str(text).split(",")]
    if len(parts) != 3:
        raise ValueError("Enter 3 comma-separated numbers: x, y, z")
    return parts


def _fmt_vec3(v, decimals: int = 3) -> str:
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(v[0])}, {fmt.format(v[1])}, {fmt.format(v[2])}"


def _clean_float(val: Any, fallback: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else fallback
    except Exception:
        return fallback


def _downsample_3d(pts, max_pts: int = 240) -> list[list[float]]:
    if pts is None:
        return []
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return []
    mask = np.all(np.isfinite(arr), axis=1)
    arr = arr[mask]
    if len(arr) == 0:
        return []
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts).astype(int)
        idx[-1] = len(arr) - 1
        arr = arr[idx]
    return [[round(float(x), 2), round(float(y), 2), round(float(z), 2)] for x, y, z in arr]


def _downsample_2d(pts, max_pts: int = 240) -> list[list[float]]:
    if pts is None:
        return []
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
        return []
    mask = np.all(np.isfinite(arr), axis=1)
    arr = arr[mask]
    if len(arr) == 0:
        return []
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts).astype(int)
        idx[-1] = len(arr) - 1
        arr = arr[idx]
    return [[round(float(x), 2), round(float(y), 2)] for x, y in arr]


def _downsample_1d(arr_in, max_pts: int = 320) -> list[float]:
    if arr_in is None:
        return []
    arr = np.asarray(arr_in, dtype=float).reshape(-1)
    if len(arr) == 0:
        return []
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts).astype(int)
        idx[-1] = len(arr) - 1
        arr = arr[idx]
    return [round(float(x), 5) if math.isfinite(x) else None for x in arr]


def _serialize_markers(markers: list[dict]) -> list[dict]:
    out = []
    for m in markers or []:
        pos = np.asarray(m.get("pos", [0, 0, 0]), dtype=float).reshape(-1)
        if pos.size != 3 or not np.all(np.isfinite(pos)):
            continue
        out.append(
            {
                "name": str(m.get("name", m.get("label", ""))),
                "label": str(m.get("label", m.get("name", ""))),
                "pos": [round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(pos[2]), 2)],
                "color": str(m.get("color", "#facc15")),
                "marker": str(m.get("marker", "o")),
                "kind": str(m.get("kind", "")),
            }
        )
    return out


def _prepend_impact_to_steps(steps_text: str, impact_block: str) -> str:
    if not impact_block:
        return steps_text
    lines = steps_text.splitlines()
    if len(lines) >= 2 and lines[1].startswith("="):
        return "\n".join(lines[:2]) + "\n\n" + impact_block + "\n" + "\n".join(lines[2:])
    return impact_block + "\n\n" + steps_text


def _get_calc_blocks(sess: dict, tab_key: str) -> list[dict[str, Any]]:
    """Return structured Computer Modern LaTeX solution blocks matching desktop _write_calcs."""
    try:
        rg = _load_report_module()
        blocks = rg._build_solution_blocks(sess, scope=tab_key) or []
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    skip_first_summary_table = False
    for blk in blocks:
        kind = blk.get("type")
        if kind == "section":
            skip_first_summary_table = True
            continue
        if kind == "table" and skip_first_summary_table:
            skip_first_summary_table = False
            continue
        skip_first_summary_table = False
        if kind == "subsection":
            out.append({"type": "subsection", "title": str(blk.get("title", ""))})
        elif kind == "text":
            out.append({"type": "text", "text": str(blk.get("text", ""))})
        elif kind == "eq":
            out.append({"type": "eq", "tex": str(blk.get("tex", ""))})
        elif kind == "table":
            headers = [str(h) for h in (blk.get("headers") or [])]
            rows = [[str(c) for c in r] for r in (blk.get("rows") or [])]
            out.append({"type": "table", "headers": headers, "rows": rows})
    return out


def _format_tab1_fields(orb: dict) -> dict[str, str]:
    ha_str = f"{orb['apogee_alt_km']:.2f}" if orb.get("apogee_alt_km") is not None else "Escape (Inf)"
    per_str = f"{orb['period_min']:.2f}" if orb.get("period_min") is not None else "Unbounded"
    return {
        "r_km": f"{orb['r_mag_km']:.3f}",
        "h_now_km": f"{orb['alt_now_km']:.2f}",
        "v_km_s": f"{orb['v_mag_km_s']:.4f}",
        "gamma_deg": f"{orb['flight_path_angle_deg']:.3f}",
        "a_km": f"{orb['a_km']:.3f}",
        "e": f"{orb['e']:.6f}",
        "hp_km": f"{orb['perigee_alt_km']:.2f}",
        "ha_km": ha_str,
        "period_min": per_str,
        "inc_deg": f"{orb['inc_deg']:.3f}",
        "raan_deg": f"{orb['raan_deg']:.3f}",
        "argp_deg": f"{orb['argp_deg']:.3f}",
        "nu_deg": f"{orb['nu_deg']:.3f}",
    }


def _orb_anim_meta(orb: dict) -> dict:
    return {
        "a_km": _clean_float(orb["a_km"], 6878.14),
        "e": _clean_float(orb["e"], 0.0),
        "inc_deg": _clean_float(orb["inc_deg"], 0.0),
        "raan_deg": _clean_float(orb["raan_deg"], 0.0),
        "argp_deg": _clean_float(orb["argp_deg"], 0.0),
        "nu_deg": _clean_float(orb["nu_deg"], 0.0),
        "period_s": _clean_float(orb.get("period_s"), 5400.0) if orb.get("period_s") else 5400.0,
        "r_mag_km": _clean_float(orb.get("r_mag_km"), 6878.14),
        "alt_now_km": _clean_float(orb.get("alt_now_km"), 500.0),
        "v_mag_km_s": _clean_float(orb.get("v_mag_km_s"), 7.6),
    }


def _build_preset_orbit(sess: dict, preset_name: str) -> dict:
    if "From Active Tab 1 Orbit" in preset_name:
        return dict(sess["orbit"])
    cfg = REAL_SPACECRAFT_PRESETS.get(preset_name)
    if not cfg:
        cfg = REAL_SPACECRAFT_PRESETS[DEFAULT_PRESET]
        preset_name = DEFAULT_PRESET
    if cfg.get("use_apsides"):
        orb = design_orbit(
            orbit_type=cfg["orbit_type"],
            perigee_km=float(cfg["perigee_km"]),
            apogee_km=float(cfg["apogee_km"]),
            inc_deg=float(cfg["inc_deg"]),
            raan_deg=float(cfg.get("raan_deg", 0.0)),
            argp_deg=float(cfg.get("argp_deg", 0.0)),
            nu_deg=float(cfg.get("nu_deg", 0.0)),
            preset_name=preset_name,
        )
    else:
        orb = design_orbit(
            orbit_type=cfg["orbit_type"],
            alt_km=float(cfg.get("perigee_km", 500.0)),
            e=float(cfg.get("e", 0.0)),
            inc_deg=float(cfg["inc_deg"]),
            raan_deg=float(cfg.get("raan_deg", 0.0)),
            argp_deg=float(cfg.get("argp_deg", 0.0)),
            nu_deg=float(cfg.get("nu_deg", 0.0)),
            preset_name=preset_name,
        )
    orb["orbit_type"] = preset_name.split(" (")[0]
    return orb


def _new_session() -> dict[str, Any]:
    sess: dict[str, Any] = {
        "orbit": None,
        "prev_orbit": None,
        "moon_effect": None,
        "moon_enabled": False,
        "compare_prev": True,
        "tab1_preset": DEFAULT_PRESET,
        "tab1_synced": {},
        # Tab 2 OD
        "od_preset": "Custom Radar / Tracking Vectors",
        "od_method": "State Vectors (r, v)",
        "od_prev_inputs": {},
        "od_prev_metrics": None,
        "od_inputs": {},
        "od_result": None,
        "prev_od_result": None,
        "od_markers": [],
        # Tab 3 TOF
        "tof_preset": "From Active Tab 1 Orbit",
        "tof_prev_inputs": {},
        "tof_prev_metrics": None,
        "tof_inputs": {},
        "tof_result": None,
        "prev_tof_result": None,
        # Tab 4 Maneuvers
        "man_type": "Combined Transfer",
        "man_init_preset": "Custom Parameters",
        "man_targ_preset": "GOES-16 (Geostationary Weather GEO)",
        "man_eng_preset": "R-4D Hypergolic Thruster (Isp = 311 s)",
        "man_prev_inputs": {},
        "man_prev_metrics": None,
        "man_inputs": {
            "alt1": "300.0",
            "inc1": "28.50",
            "alt2": "35786.0",
            "inc2": "0.00",
            "mass": "1200.0",
            "isp": "311.0",
            "rb": "60000.0",
            "phase": "30.0",
        },
        "maneuver_result": None,
        "prev_maneuver_result": None,
        "maneuver_orbs": None,
        # Tab 5 Propagation
        "prop_preset": "From Active Tab 1 Orbit",
        "prop_flags": {"j2": True, "drag": True, "sun": True, "moon": True, "srp": True},
        "prop_prev_inputs": {},
        "prop_prev_metrics": None,
        "prop_inputs": {
            "hp_km": "415.0",
            "ha_km": "422.0",
            "inc_deg": "51.64",
            "argp_deg": "90.00",
            "raan_deg": "295.0",
            "days": "365.0",
            "mass": "500.0",
            "cd": "2.20",
            "area": "4.00",
            "cr": "1.40",
        },
        "prop_result": None,
    }
    orb = _build_preset_orbit(sess, DEFAULT_PRESET)
    sess["orbit"] = orb
    sess["tab1_synced"] = _format_tab1_fields(orb)
    return sess


def _get_session(request: Request, sid_override: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    sid = sid_override or request.headers.get("X-Session-ID") or request.query_params.get("sid") or ""
    if not sid:
        sid = str(uuid.uuid4())
    with _SESSIONS_LOCK:
        if sid not in SESSIONS:
            if len(SESSIONS) > 100:
                oldest = next(iter(SESSIONS))
                del SESSIONS[oldest]
            SESSIONS[sid] = _new_session()
        return sid, SESSIONS[sid]


# ---------------------------------------------------------------------------
# Tab payload builders
# ---------------------------------------------------------------------------

def _build_tab1_response(
    sess: dict,
    edited_keys: Optional[set[str]] = None,
    changed_keys: Optional[set[str]] = None,
) -> dict:
    edited_keys = edited_keys or set()
    changed_keys = changed_keys or set()
    orb = sess["orbit"]
    prev_orb = sess.get("prev_orbit") if sess.get("compare_prev", True) else None
    moon_eff = sess.get("moon_effect")

    if moon_eff is not None:
        steps_text = orb.get("steps_text", "") + moon_eff.get("moon_calc_text", "")
    else:
        steps_text = orb.get("steps_text", "")

    pts = get_orbit_points(orb["a_km"], orb["e"], orb["inc_deg"], orb["raan_deg"], orb["argp_deg"], r_ref_km=orb["r_mag_km"])
    orbits = []
    max_r = float(np.max(np.abs(pts))) if len(pts) else 9000.0
    ref_pts_2d = None

    if moon_eff is not None:
        r2b = moon_eff["r_2body"]
        rmn = moon_eff["r_moon_pert"]
        orbits.append({"name": "No Moon (2-Body)", "points": _downsample_3d(r2b), "color": "#38bdf8", "dash": True, "width": 1.6})
        orbits.append({"name": "With Moon Gravity", "points": _downsample_3d(rmn), "color": "#f43f5e", "dash": False, "width": 2.3})
        max_r = max(max_r, float(np.max(np.abs(r2b))), float(np.max(np.abs(rmn))))
    else:
        if prev_orb is not None:
            ref_pts = get_orbit_points(
                prev_orb["a_km"], prev_orb["e"], prev_orb["inc_deg"], prev_orb["raan_deg"], prev_orb["argp_deg"], r_ref_km=prev_orb["r_mag_km"]
            )
            orbits.append({"name": "Previous Path", "points": _downsample_3d(ref_pts), "color": "#64748b", "dash": True, "width": 1.6})
            max_r = max(max_r, float(np.max(np.abs(ref_pts))))
            ref_pts_2d = _downsample_2d(ref_pts[:, :2])
        orbits.append({"name": "Modified Path" if prev_orb is not None else "Active Flight Path", "points": _downsample_3d(pts), "color": "#f43f5e", "dash": False, "width": 2.3})

    rp_eci, _ = coe_to_rv(orb["a_km"], orb["e"], orb["inc_deg"], orb["raan_deg"], orb["argp_deg"], 0.0)
    markers = [{"pos": rp_eci, "color": "#22c55e", "label": "P", "name": "Perigee (P)", "kind": "perigee"}]
    if orb["e"] < 1.0:
        ra_eci, _ = coe_to_rv(orb["a_km"], orb["e"], orb["inc_deg"], orb["raan_deg"], orb["argp_deg"], 180.0)
        markers.append({"pos": ra_eci, "color": "#a855f7", "label": "A", "name": "Apogee (A)", "kind": "apogee"})

    # 2D Perifocal curve (PQ)
    nu_lim = 179.5 if orb["e"] < 1.0 else min(160.0, math.degrees(math.acos(max(-0.999, -1.0 / orb["e"]))) - 2.0)
    nus = np.linspace(0.0, 360.0, 220) if orb["e"] < 1.0 else np.linspace(-nu_lim, nu_lim, 220)
    p_km = orb["p_km"]
    r_pq = p_km / np.maximum(1e-6, 1.0 + orb["e"] * np.cos(np.radians(nus)))
    pq_pts = np.column_stack([r_pq * np.cos(np.radians(nus)), r_pq * np.sin(np.radians(nus))])
    pq_data: dict[str, Any] = {
        "active": _downsample_2d(pq_pts),
        "ref": None,
        "moon_pert": None,
        "moon_pos": None,
    }
    if prev_orb is not None and moon_eff is None and prev_orb["e"] < 1.0:
        r_prev_pq = prev_orb["p_km"] / np.maximum(1e-6, 1.0 + prev_orb["e"] * np.cos(np.radians(nus)))
        pq_data["ref"] = _downsample_2d(np.column_stack([r_prev_pq * np.cos(np.radians(nus)), r_prev_pq * np.sin(np.radians(nus))]))
    elif moon_eff is not None:
        pq_data["active"] = _downsample_2d(moon_eff["pq_2body"])
        pq_data["moon_pert"] = _downsample_2d(moon_eff["pq_moon_pert"])
        if moon_eff.get("moon_pq_track") is not None and len(moon_eff["moon_pq_track"]):
            mpq = moon_eff["moon_pq_track"][0]
            pq_data["moon_pos"] = [round(float(mpq[0]), 2), round(float(mpq[1]), 2)]

    # Ground track
    lats, lons, span_lbl = fast_analytical_ground_track(orb, n_orbits=None, return_meta=True)
    ref_lats, ref_lons = (None, None)
    if prev_orb is not None and moon_eff is None:
        ref_lats, ref_lons = fast_analytical_ground_track(prev_orb, n_orbits=None)

    moon_scene = None
    if moon_eff is not None:
        m_track = moon_eff.get("moon_eci_track")
        m_pos = None
        if m_track is not None and len(m_track):
            m_pos = [round(float(m_track[0][0]), 1), round(float(m_track[0][1]), 1), round(float(m_track[0][2]), 1)]
        moon_scene = {
            "pos": m_pos,
            "gt_lat": _downsample_1d(moon_eff.get("gt_lat_moon"), 260),
            "gt_lon": _downsample_1d(moon_eff.get("gt_lon_moon"), 260),
            "sublunar_lat": _clean_float(moon_eff.get("sublunar_lat"), 0.0),
            "sublunar_lon": _clean_float(moon_eff.get("sublunar_lon"), 0.0),
            "max_deflection_km": _clean_float(moon_eff.get("max_deflection_km"), 0.0),
            "end_dv_m_s": _clean_float(moon_eff.get("end_dv_m_s"), 0.0),
        }

    formatted = _format_tab1_fields(orb)
    sess["tab1_synced"] = formatted

    preset_cfg = REAL_SPACECRAFT_PRESETS.get(sess["tab1_preset"], {})
    const_changed = ("energy" in changed_keys) or ("h_mom" in changed_keys)

    return {
        "preset": sess["tab1_preset"],
        "preset_description": preset_cfg.get("description", ""),
        "fields": formatted,
        "edited_keys": sorted(edited_keys),
        "changed_keys": sorted(changed_keys),
        "const_changed": const_changed,
        "moon_enabled": bool(sess.get("moon_enabled")),
        "compare_prev": bool(sess.get("compare_prev", True)),
        "constants": {
            "energy": round(float(orb["energy_km2_s2"]), 2),
            "h_mom": round(float(orb["h_km2_s"]), 0),
            "v_circ": round(float(orb["v_circ_km_s"]), 2),
            "v_esc": round(float(orb["v_esc_km_s"]), 2),
        },
        "regime": orb.get("regime", ""),
        "nu_deg": round(float(orb["nu_deg"]) % 360.0, 3),
        "steps_text": steps_text,
        "calc_blocks": _get_calc_blocks(sess, "tab1"),
        "scene": {
            "kind": "kepler",
            "orb": _orb_anim_meta(orb),
            "orbits": orbits,
            "markers": _serialize_markers(markers),
            "max_r_km": round(float(max_r), 2),
            "pq": pq_data,
            "gt_lats": _downsample_1d(lats, 300),
            "gt_lons": _downsample_1d(lons, 300),
            "ref_gt_lats": _downsample_1d(ref_lats, 300) if ref_lats is not None else None,
            "ref_gt_lons": _downsample_1d(ref_lons, 300) if ref_lons is not None else None,
            "gt_alt_km": _clean_float(orb["alt_now_km"], 420.0),
            "gt_title": f"2D Spacecraft Ground Track — {span_lbl}",
            "moon": moon_scene,
            "badge": orb.get("regime", ""),
        },
    }


def _compute_od_preset_inputs(sess: dict, src: str, mode: str) -> dict[str, str]:
    if "Custom Radar" in src:
        orb = design_orbit("Custom", perigee_km=800.0, apogee_km=3200.0, inc_deg=50.0, raan_deg=40.0, argp_deg=85.0, nu_deg=25.0)
    else:
        orb = _build_preset_orbit(sess, src)
        if orb["e"] >= 1.0:
            orb = design_orbit("LEO", perigee_km=415.0, apogee_km=422.0, inc_deg=51.64)
    a, e, inc, raan, argp = orb["a_km"], orb["e"], orb["inc_deg"], orb["raan_deg"], orb["argp_deg"]
    r1, v1 = coe_to_rv(a, e, inc, raan, argp, 20.0)
    r2, _ = coe_to_rv(a, e, inc, raan, argp, 75.0)
    r3, _ = coe_to_rv(a, e, inc, raan, argp, 135.0)
    if "State Vectors" in mode:
        return {"r1": _fmt_vec3(r1, 2), "v_or_r2": _fmt_vec3(v1, 4), "r3_or_dt": "0.0"}
    elif "Gibbs" in mode:
        return {"r1": _fmt_vec3(r1, 2), "v_or_r2": _fmt_vec3(r2, 2), "r3_or_dt": _fmt_vec3(r3, 2)}
    else:
        tof_12 = time_of_flight_kepler(a, e, inc, raan, argp, nu1_deg=20.0, nu2_deg=75.0)["tof_sec"]
        return {"r1": _fmt_vec3(r1, 2), "v_or_r2": _fmt_vec3(r2, 2), "r3_or_dt": f"{tof_12:.2f}"}


def _run_od_internal(sess: dict, inputs: dict[str, str], mode: str, preset: str) -> dict:
    prev_in = sess["od_prev_inputs"]
    curr_in = {k: str(inputs.get(k, "")).strip() for k in ("r1", "v_or_r2", "r3_or_dt")}
    edited_in = {k for k, v in curr_in.items() if prev_in and prev_in.get(k) != v}

    markers = []
    if "State Vectors" in mode:
        r_v = _parse_vec3(curr_in["r1"])
        v_v = _parse_vec3(curr_in["v_or_r2"])
        res = rv_to_coe(r_v, v_v)
        markers.append({"name": "Obs r", "label": "Obs r", "pos": r_v, "color": "#f59e0b"})
    elif "Gibbs" in mode:
        r1 = _parse_vec3(curr_in["r1"])
        r2 = _parse_vec3(curr_in["v_or_r2"])
        r3 = _parse_vec3(curr_in["r3_or_dt"])
        res = gibbs_od(r1, r2, r3)
        markers = [
            {"name": "r1", "label": "r1", "pos": r1, "color": "#38bdf8"},
            {"name": "r2", "label": "r2", "pos": r2, "color": "#f59e0b"},
            {"name": "r3", "label": "r3", "pos": r3, "color": "#22c55e"},
        ]
    else:
        r1 = _parse_vec3(curr_in["r1"])
        r2 = _parse_vec3(curr_in["v_or_r2"])
        dt_s = float(curr_in["r3_or_dt"])
        res = lambert_od(r1, r2, dt_s)
        markers = [
            {"name": "r1", "label": "r1", "pos": r1, "color": "#22c55e"},
            {"name": "r2", "label": "r2", "pos": r2, "color": "#f59e0b"},
        ]

    res["orbit_type"] = f"{mode} — {preset.split(' (')[0]}"
    metrics = {
        "r_mag": res["r_mag_km"],
        "v_mag": res["v_mag_km_s"],
        "a_km": res["a_km"],
        "e": res["e"],
        "hp_km": res["perigee_alt_km"],
        "ha_km": res["apogee_alt_km"],
        "period_min": res["period_min"],
        "inc_deg": res["inc_deg"],
        "raan_deg": res["raan_deg"],
        "argp_deg": res["argp_deg"],
        "nu_deg": res["nu_deg"],
        "energy": res["energy_km2_s2"],
    }
    specs = [
        ("r_mag", "Radius |r| (km)", 1e-2, "{:.3f}", False),
        ("v_mag", "Speed |v| (km/s)", 1e-4, "{:.4f}", False),
        ("a_km", "Semi-Major a (km)", 1e-2, "{:.3f}", False),
        ("e", "Eccentricity e", 1e-5, "{:.6f}", False),
        ("hp_km", "Perigee Alt h_p (km)", 1e-2, "{:.2f}", False),
        ("ha_km", "Apogee Alt h_a (km)", 1e-2, "{:.2f}", False),
        ("period_min", "Period T (min)", 1e-2, "{:.2f}", False),
        ("inc_deg", "Inclination i (deg)", 1e-3, "{:.3f}", False),
        ("raan_deg", "RAAN Omega (deg)", 1e-3, "{:.3f}", True),
        ("argp_deg", "Arg Perigee omega (deg)", 1e-2, "{:.3f}", True),
        ("nu_deg", "True Anomaly theta (deg)", 1e-2, "{:.3f}", True),
        ("energy", "Specific Energy xi", 1e-4, "{:.4f}", False),
    ]

    if sess["od_prev_metrics"] and edited_in:
        imp_txt, changed_out = format_coupled_comparison(
            sess["od_prev_metrics"], metrics, specs, ", ".join(sorted(edited_in))
        )
        res["steps_text"] = _prepend_impact_to_steps(res["steps_text"], imp_txt)
        sess["prev_od_result"] = sess.get("od_result")
    else:
        changed_out = set()
        sess["prev_od_result"] = None

    fmt_out = {
        "r_mag": f"{res['r_mag_km']:.2f}",
        "v_mag": f"{res['v_mag_km_s']:.4f}",
        "a_km": f"{res['a_km']:.2f}",
        "e": f"{res['e']:.5f}",
        "hp_km": f"{res['perigee_alt_km']:.1f}",
        "ha_km": f"{res['apogee_alt_km']:.1f}" if res.get("apogee_alt_km") is not None else "Escape",
        "period_min": f"{res['period_min']:.2f}" if res.get("period_min") is not None else "Unbounded",
        "inc_deg": f"{res['inc_deg']:.3f}",
        "raan_deg": f"{res['raan_deg']:.2f}",
        "argp_deg": f"{res['argp_deg']:.2f}",
        "nu_deg": f"{res['nu_deg']:.2f}",
        "energy": f"{res['energy_km2_s2']:.3f}",
    }

    sess["od_preset"] = preset
    sess["od_method"] = mode
    sess["od_inputs"] = curr_in
    sess["od_prev_inputs"] = curr_in
    sess["od_prev_metrics"] = metrics
    sess["od_result"] = res
    sess["od_markers"] = markers

    orbs = []
    max_r = 9000.0
    prev_od = sess.get("prev_od_result")
    if prev_od is not None:
        p_old = get_orbit_points(prev_od["a_km"], prev_od["e"], prev_od["inc_deg"], prev_od["raan_deg"], prev_od["argp_deg"], r_ref_km=prev_od["r_mag_km"])
        orbs.append({"name": "Previous Orbit", "points": _downsample_3d(p_old), "color": "#64748b", "dash": True, "width": 1.6})
        max_r = max(max_r, float(np.max(np.abs(p_old))))
    pts = get_orbit_points(res["a_km"], res["e"], res["inc_deg"], res["raan_deg"], res["argp_deg"], r_ref_km=res["r_mag_km"])
    orbs.append({"name": "Reconstructed Orbit", "points": _downsample_3d(pts), "color": "#a855f7", "dash": False, "width": 2.3})
    max_r = max(max_r, float(np.max(np.abs(pts))))

    return {
        "preset": preset,
        "method": mode,
        "inputs": curr_in,
        "outputs": fmt_out,
        "edited_in": sorted(edited_in),
        "changed_out": sorted(changed_out),
        "steps_text": res["steps_text"],
        "calc_blocks": _get_calc_blocks(sess, "tab2"),
        "scene": {
            "kind": "kepler",
            "orb": _orb_anim_meta(res),
            "orbits": orbs,
            "markers": _serialize_markers(markers),
            "max_r_km": round(float(max_r), 2),
            "badge": res.get("regime", "Orbit Determined"),
        },
    }


def _compute_tof_preset_inputs(sess: dict, src: str) -> dict[str, str]:
    if "Custom Orbit" in src:
        orb = design_orbit("Custom", perigee_km=500.0, apogee_km=8000.0, inc_deg=45.0, raan_deg=30.0, argp_deg=60.0)
    else:
        orb = _build_preset_orbit(sess, src)
        if orb["e"] >= 1.0:
            orb = design_orbit("Custom", perigee_km=500.0, apogee_km=8000.0, inc_deg=45.0)
    return {
        "a_km": f"{orb['a_km']:.3f}",
        "e": f"{orb['e']:.6f}",
        "inc_deg": f"{orb['inc_deg']:.3f}",
        "raan_deg": f"{orb['raan_deg']:.3f}",
        "argp_deg": f"{orb['argp_deg']:.3f}",
        "nu1_deg": f"{orb['nu_deg']:.3f}",
        "dt_min": f"{(orb['period_min'] * 0.35):.3f}",
        "nu2_deg": "145.00",
    }


def _run_tof_internal(sess: dict, inputs: dict[str, str], force_dt_mode: bool = False) -> dict:
    prev_in = sess["tof_prev_inputs"]
    keys = ("a_km", "e", "inc_deg", "raan_deg", "argp_deg", "nu1_deg", "dt_min", "nu2_deg")
    curr_in = {k: str(inputs.get(k, "")).strip() for k in keys}
    edited_in = {k for k, v in curr_in.items() if prev_in and prev_in.get(k) != v}

    a = float(curr_in["a_km"])
    e = float(curr_in["e"])
    inc = float(curr_in["inc_deg"])
    raan = float(curr_in["raan_deg"])
    argp = float(curr_in["argp_deg"])
    nu1 = float(curr_in["nu1_deg"])

    use_theta2_driver = ("nu2_deg" in edited_in and "dt_min" not in edited_in) and not force_dt_mode
    changed_in = set()

    if use_theta2_driver:
        nu2_in = float(curr_in["nu2_deg"])
        res = time_of_flight_kepler(a, e, inc, raan, argp, nu1_deg=nu1, nu2_deg=nu2_in)
        curr_in["dt_min"] = f"{res['tof_min']:.3f}"
        if sess["tof_prev_metrics"]:
            changed_in.add("dt_min")
    else:
        dt_m = float(curr_in["dt_min"])
        res = time_of_flight_kepler(a, e, inc, raan, argp, nu1_deg=nu1, dt_sec=dt_m * 60.0)
        curr_in["nu2_deg"] = f"{res['final']['nu_deg']:.3f}"
        if sess["tof_prev_metrics"]:
            changed_in.add("nu2_deg")

    s1, s2 = res["initial"], res["final"]
    metrics = {
        "period_min": s1["period_min"],
        "revs": float(res["revolutions"]),
        "dt_min": res["tof_min"],
        "nu2_deg": s2["nu_deg"],
        "r1_km": s1["r_mag_km"],
        "v1_km_s": s1["v_mag_km_s"],
        "r2_km": s2["r_mag_km"],
        "v2_km_s": s2["v_mag_km_s"],
        "E2_deg": res["E2_deg"],
        "M2_deg": res["M2_deg"],
        "gamma2_deg": s2["flight_path_angle_deg"],
        "energy": s1["energy_km2_s2"],
    }
    specs = [
        ("period_min", "Orbital Period T (min)", 1e-2, "{:.2f}", False),
        ("dt_min", "Time of Flight dt (min)", 1e-3, "{:.3f}", False),
        ("nu2_deg", "Final True Anom. theta2", 1e-2, "{:.3f}", True),
        ("revs", "Completed Revolutions k", 0.1, "{:.0f}", False),
        ("r1_km", "Start Radius |r1| (km)", 1e-2, "{:.2f}", False),
        ("v1_km_s", "Start Speed |v1| (km/s)", 1e-4, "{:.4f}", False),
        ("r2_km", "Final Radius |r2| (km)", 1e-2, "{:.2f}", False),
        ("v2_km_s", "Final Speed |v2| (km/s)", 1e-4, "{:.4f}", False),
        ("E2_deg", "Final Ecc. Anomaly E2", 1e-2, "{:.3f}", True),
        ("M2_deg", "Final Mean Anomaly M2", 1e-2, "{:.3f}", True),
        ("gamma2_deg", "Final Flight Angle gamma2", 1e-3, "{:.3f}", False),
        ("energy", "Specific Energy xi", 1e-4, "{:.4f}", False),
    ]

    if sess["tof_prev_metrics"] and edited_in:
        imp_txt, changed_out = format_coupled_comparison(
            sess["tof_prev_metrics"], metrics, specs, ", ".join(sorted(edited_in))
        )
        res["steps_text"] = _prepend_impact_to_steps(res["steps_text"], imp_txt)
        sess["prev_tof_result"] = sess.get("tof_result")
    else:
        changed_out = set()
        sess["prev_tof_result"] = None

    fmt_out = {
        "period_min": f"{s1['period_min']:.2f}",
        "revs": f"{res['revolutions']}",
        "r1_km": f"{s1['r_mag_km']:.2f}",
        "v1_km_s": f"{s1['v_mag_km_s']:.4f}",
        "r2_km": f"{s2['r_mag_km']:.2f}",
        "v2_km_s": f"{s2['v_mag_km_s']:.4f}",
        "E2_deg": f"{res['E2_deg']:.2f}",
        "M2_deg": f"{res['M2_deg']:.2f}",
        "gamma2_deg": f"{s2['flight_path_angle_deg']:.3f}",
        "energy": f"{s1['energy_km2_s2']:.3f}",
    }

    sess["tof_inputs"] = curr_in
    sess["tof_prev_inputs"] = curr_in
    sess["tof_prev_metrics"] = metrics
    sess["tof_result"] = res

    orbs = []
    prev_tof = sess.get("prev_tof_result")
    if prev_tof is not None:
        ps = prev_tof["initial"]
        if abs(ps["a_km"] - s1["a_km"]) > 1.0 or abs(ps["e"] - s1["e"]) > 1e-4 or abs(ps["inc_deg"] - s1["inc_deg"]) > 0.1:
            p_old = get_orbit_points(ps["a_km"], ps["e"], ps["inc_deg"], ps["raan_deg"], ps["argp_deg"])
            orbs.append({"name": "Previous Orbit", "points": _downsample_3d(p_old), "color": "#64748b", "dash": True, "width": 1.6})

    pts = get_orbit_points(s1["a_km"], s1["e"], s1["inc_deg"], s1["raan_deg"], s1["argp_deg"])
    orbs.append({"name": "Active Orbit", "points": _downsample_3d(pts), "color": "#38bdf8", "dash": False, "width": 2.2})
    marks = [
        {"name": f"Start ({s1['nu_deg']:.0f}°)", "label": f"Start ({s1['nu_deg']:.0f}°)", "pos": s1["r_vec"], "color": "#22c55e"},
        {"name": f"Final ({s2['nu_deg']:.0f}°)", "label": f"Final ({s2['nu_deg']:.0f}°)", "pos": s2["r_vec"], "color": "#f43f5e", "marker": "D"},
    ]
    return {
        "preset": sess["tof_preset"],
        "inputs": curr_in,
        "outputs": fmt_out,
        "edited_in": sorted(edited_in),
        "changed_in": sorted(changed_in),
        "changed_out": sorted(changed_out),
        "steps_text": res["steps_text"],
        "calc_blocks": _get_calc_blocks(sess, "tab3"),
        "scene": {
            "kind": "tof",
            "orb": _orb_anim_meta(s1),
            "tof_sec": _clean_float(res["tof_sec"], 1800.0),
            "nu1_deg": _clean_float(s1["nu_deg"], 0.0),
            "nu2_deg": _clean_float(s2["nu_deg"], 180.0),
            "orbits": orbs,
            "markers": _serialize_markers(marks),
            "max_r_km": round(float(np.max(np.abs(pts))), 2),
            "badge": f"Δt = {res['tof_min']:.1f} min (k = {res['revolutions']})",
        },
    }


def _run_maneuver_internal(sess: dict, inputs: dict[str, str], mtype: str) -> dict:
    prev_in = sess["man_prev_inputs"]
    keys = ("alt1", "inc1", "alt2", "inc2", "mass", "isp", "rb", "phase")
    curr_in = {k: str(inputs.get(k, sess["man_inputs"].get(k, ""))).strip() for k in keys}
    edited_in = {k for k, v in curr_in.items() if prev_in and prev_in.get(k) != v}

    orb1 = design_orbit("Custom", alt_km=float(curr_in["alt1"]), inc_deg=float(curr_in["inc1"]))
    orb2 = design_orbit("Custom", alt_km=float(curr_in["alt2"]), inc_deg=float(curr_in["inc2"]))
    res = calculate_maneuver(
        orb1,
        orb2,
        maneuver_type=mtype,
        mass_kg=float(curr_in["mass"]),
        isp_s=float(curr_in["isp"]),
        rb_alt_km=float(curr_in["rb"]),
        phase_deg=float(curr_in["phase"]),
    )

    dv1_ms = res["burns"][0]["dv_km_s"] * 1000.0
    dv2_ms = res["burns"][1]["dv_km_s"] * 1000.0 if len(res["burns"]) > 1 else 0.0
    fl = res["fuel"]
    metrics = {
        "dv1_ms": dv1_ms,
        "dv2_ms": dv2_ms,
        "dv_tot_ms": fl["total_dv_m_s"],
        "plane_deg": res["plane_change_deg"],
        "at_km": res["at_km"],
        "et": res["et"],
        "tof_min": res["tof_min"],
        "veff_ms": res["veff_m_s"],
        "fuel_kg": fl["fuel_mass_kg"],
        "mf_kg": fl["final_mass_kg"],
    }
    specs = [
        ("dv1_ms", "Burn 1 Delta_v1 (m/s)", 1e-1, "{:.1f}", False),
        ("dv2_ms", "Burn 2 Delta_v2 (m/s)", 1e-1, "{:.1f}", False),
        ("dv_tot_ms", "Total Delta_v (m/s)", 1e-1, "{:.1f}", False),
        ("plane_deg", "Plane Change Delta_i (deg)", 1e-3, "{:.3f}", False),
        ("at_km", "Transfer SMA a_t (km)", 1e-1, "{:.2f}", False),
        ("et", "Transfer Eccentricity e_t", 1e-5, "{:.5f}", False),
        ("tof_min", "Transfer TOF (min)", 1e-2, "{:.2f}", False),
        ("veff_ms", "Exhaust Vel. v_eff (m/s)", 1e-1, "{:.1f}", False),
        ("fuel_kg", "Propellant Mass m_p (kg)", 1e-2, "{:.2f}", False),
        ("mf_kg", "Final Dry Mass m_f (kg)", 1e-2, "{:.2f}", False),
    ]

    if sess["man_prev_metrics"] and (edited_in or mtype != sess["man_type"]):
        driver = ", ".join(sorted(edited_in)) if edited_in else f"Strategy={mtype}"
        imp_txt, changed_out = format_coupled_comparison(sess["man_prev_metrics"], metrics, specs, driver)
        res["steps_text"] = _prepend_impact_to_steps(res["steps_text"], imp_txt)
        sess["prev_maneuver_result"] = sess.get("maneuver_result")
    else:
        changed_out = set()
        sess["prev_maneuver_result"] = None

    fmt_out = {
        "dv1_ms": f"{dv1_ms:.1f}",
        "dv2_ms": f"{dv2_ms:.1f}",
        "dv_tot_ms": f"{fl['total_dv_m_s']:.1f}",
        "plane_deg": f"{res['plane_change_deg']:.2f}",
        "at_km": f"{res['at_km']:.1f}",
        "et": f"{res['et']:.5f}",
        "tof_min": f"{res['tof_min']:.2f}",
        "veff_ms": f"{res['veff_m_s']:.1f}",
        "fuel_kg": f"{fl['fuel_mass_kg']:.2f}",
        "mf_kg": f"{fl['final_mass_kg']:.2f}",
    }

    sess["man_type"] = mtype
    sess["man_inputs"] = curr_in
    sess["man_prev_inputs"] = curr_in
    sess["man_prev_metrics"] = metrics
    sess["maneuver_result"] = res
    sess["maneuver_orbs"] = (orb1, orb2)

    p1 = get_orbit_points(orb1["a_km"], orb1["e"], orb1["inc_deg"], orb1["raan_deg"], orb1["argp_deg"])
    p2 = get_orbit_points(orb2["a_km"], orb2["e"], orb2["inc_deg"], orb2["raan_deg"], orb2["argp_deg"])
    orbs = [{"name": "Initial Orbit", "points": _downsample_3d(p1), "color": "#38bdf8", "dash": False, "width": 2.0}]
    prev_man = sess.get("prev_maneuver_result")
    if prev_man is not None and prev_man.get("transfer_arcs"):
        orbs.append({"name": "Prev Transfer", "points": _downsample_3d(prev_man["transfer_arcs"][0]), "color": "#64748b", "dash": True, "width": 1.5})
    for idx, arc in enumerate(res["transfer_arcs"], start=1):
        orbs.append({"name": f"Transfer Arc {idx}", "points": _downsample_3d(arc), "color": "#f59e0b", "dash": True, "width": 2.3})
    orbs.append({"name": "Target Orbit", "points": _downsample_3d(p2), "color": "#22c55e", "dash": False, "width": 2.0})
    marks = [
        {"name": f"Δv{i+1} ({b['dv_km_s']*1000:.0f} m/s)", "label": f"Δv{i+1} ({b['dv_km_s']*1000:.0f} m/s)", "pos": b["pos"], "color": "#f43f5e", "marker": "D"}
        for i, b in enumerate(res["burns"])
    ]
    max_r = max(float(np.max(np.abs(p1))), float(np.max(np.abs(p2))))
    for arc in res["transfer_arcs"]:
        if len(arc):
            max_r = max(max_r, float(np.max(np.abs(arc))))

    p1_anim = get_orbit_points(orb1["a_km"], orb1["e"], orb1["inc_deg"], orb1["raan_deg"], orb1["argp_deg"], 120, 180.0, 360.0)
    p2_anim = get_orbit_points(orb2["a_km"], orb2["e"], orb2["inc_deg"], orb2["raan_deg"], orb2["argp_deg"], 120, 180.0, 540.0)
    burn0_pos = [round(float(x), 2) for x in res["burns"][0]["pos"]] if res.get("burns") else None

    return {
        "maneuver_type": mtype,
        "init_preset": sess["man_init_preset"],
        "targ_preset": sess["man_targ_preset"],
        "eng_preset": sess["man_eng_preset"],
        "inputs": curr_in,
        "outputs": fmt_out,
        "edited_in": sorted(edited_in),
        "changed_out": sorted(changed_out),
        "steps_text": res["steps_text"] + fl.get("fuel_steps_text", ""),
        "calc_blocks": _get_calc_blocks(sess, "tab4"),
        "scene": {
            "kind": "maneuver",
            "orb": _orb_anim_meta(orb1),
            "p1_anim": _downsample_3d(p1_anim, 120),
            "p2_anim": _downsample_3d(p2_anim, 120),
            "transfer_arc": _downsample_3d(res["transfer_arcs"][0]) if res["transfer_arcs"] else [],
            "transfer_arcs": [_downsample_3d(arc, 140) for arc in res["transfer_arcs"]],
            "burn0_pos": burn0_pos,
            "orbits": orbs,
            "markers": _serialize_markers(marks),
            "max_r_km": round(float(max_r), 2),
            "badge": f"{res['type']}  |  Δv = {fl['total_dv_m_s']:.1f} m/s",
        },
    }


def _run_prop_internal(sess: dict, inputs: dict[str, str], flags: dict[str, bool]) -> dict:
    prev_in = sess["prop_prev_inputs"]
    keys = ("hp_km", "ha_km", "inc_deg", "argp_deg", "raan_deg", "days", "mass", "cd", "area", "cr")
    curr_in = {k: str(inputs.get(k, sess["prop_inputs"].get(k, ""))).strip() for k in keys}
    flags_clean = {k: bool(flags.get(k, True)) for k in ("j2", "drag", "sun", "moon", "srp")}
    curr_snap = dict(curr_in)
    curr_snap["_flags"] = f"J2={flags_clean['j2']},Drag={flags_clean['drag']},Sun={flags_clean['sun']},Moon={flags_clean['moon']},SRP={flags_clean['srp']}"
    edited_in = {k for k, v in curr_snap.items() if prev_in and prev_in.get(k) != v}

    hp = float(curr_in["hp_km"])
    ha = max(hp, float(curr_in["ha_km"]))
    orb = design_orbit(
        "Custom",
        perigee_km=hp,
        apogee_km=ha,
        inc_deg=float(curr_in["inc_deg"]),
        raan_deg=float(curr_in["raan_deg"]),
        argp_deg=float(curr_in["argp_deg"]),
    )
    res = propagate_long_term(
        orb,
        duration_days=float(curr_in["days"]),
        use_j2=flags_clean["j2"],
        use_drag=flags_clean["drag"],
        use_sun=flags_clean["sun"],
        use_moon=flags_clean["moon"],
        use_srp=flags_clean["srp"],
        mass_kg=float(curr_in["mass"]),
        cd=float(curr_in["cd"]),
        area_m2=float(curr_in["area"]),
        cr=float(curr_in["cr"]),
    )

    da_val = float(res["a_km"][-1] - res["a_km"][0])
    metrics = {
        "cb": res["ballistic_cb"],
        "a_drag": res["accels_ms2"]["Drag"],
        "raan_j2": res["raan_dot_j2_deg_d"],
        "argp_j2": res["argp_dot_j2_deg_d"],
        "raan_moon": res["raan_dot_moon_deg_d"],
        "da_km": da_val,
        "hp_end": float(res["perigee_alt_km"][-1]),
        "raan_end": float(res["raan_deg"][-1]),
    }
    specs = [
        ("cb", "Ballistic C_B (kg/m^2)", 1e-2, "{:.2f}", False),
        ("a_drag", "Drag Accel |a_drag| (m/s^2)", 1e-11, "{:.3e}", False),
        ("raan_j2", "J2 Nodal Rate (deg/day)", 1e-4, "{:+.4f}", False),
        ("argp_j2", "J2 Apsidal Rate (deg/day)", 1e-4, "{:+.4f}", False),
        ("raan_moon", "Lunar Nodal Rate (deg/day)", 1e-5, "{:+.6f}", False),
        ("da_km", "SMA Decay Delta_a (km)", 1e-3, "{:+.3f}", False),
        ("hp_end", "Final Perigee h_p (km)", 1e-2, "{:.2f}", False),
        ("raan_end", "Final RAAN Omega_f (deg)", 1e-2, "{:.2f}", True),
    ]

    if sess["prop_prev_metrics"] and edited_in:
        imp_txt, changed_out = format_coupled_comparison(
            sess["prop_prev_metrics"], metrics, specs, ", ".join(sorted(edited_in))
        )
        res["steps_text"] = _prepend_impact_to_steps(res["steps_text"], imp_txt)
    else:
        changed_out = set()

    fmt_out = {
        "cb": f"{metrics['cb']:.2f} kg/m²",
        "a_drag": f"{metrics['a_drag']:.2e}",
        "raan_j2": f"{metrics['raan_j2']:+.4f}",
        "argp_j2": f"{metrics['argp_j2']:+.4f}",
        "raan_moon": f"{metrics['raan_moon']:+.6f}",
        "da_km": f"{metrics['da_km']:+.3f}",
        "hp_end": f"{metrics['hp_end']:.2f}",
        "raan_end": f"{metrics['raan_end']:.2f}",
    }

    sess["prop_inputs"] = curr_in
    sess["prop_flags"] = flags_clean
    sess["prop_prev_inputs"] = curr_snap
    sess["prop_prev_metrics"] = metrics
    sess["prop_result"] = res

    p_start = get_orbit_points(res["a_km"][0], res["e"][0], res["inc_deg"][0], res["raan_deg"][0], res["argp_deg"][0])
    p_end = get_orbit_points(res["a_km"][-1], res["e"][-1], res["inc_deg"][-1], res["raan_deg"][-1], res["argp_deg"][-1])
    max_r = max(float(np.max(np.abs(p_start))), float(np.max(np.abs(p_end))))

    return {
        "preset": sess["prop_preset"],
        "inputs": curr_in,
        "flags": flags_clean,
        "outputs": fmt_out,
        "edited_in": sorted(k for k in edited_in if k != "_flags"),
        "changed_out": sorted(changed_out),
        "steps_text": res["steps_text"],
        "calc_blocks": _get_calc_blocks(sess, "tab5"),
        "scene": {
            "kind": "prop",
            "orb": _orb_anim_meta(orb),
            "orbits": [
                {"name": "Initial (Day 0)", "points": _downsample_3d(p_start), "color": "#38bdf8", "dash": False, "width": 1.8},
                {"name": f"Final (Day {res['final_day']:.0f})", "points": _downsample_3d(p_end), "color": "#f43f5e", "dash": True, "width": 1.8},
            ],
            "markers": [],
            "max_r_km": round(float(max_r), 2),
            "gt_lats": _downsample_1d(res["ground_track_lat"], 300),
            "gt_lons": _downsample_1d(res["ground_track_lon"], 300),
            "gt_alt_km": _clean_float(res["perigee_alt_km"][0], 420.0),
            "gt_title": f"2D Spacecraft Ground Track — {res.get('ground_track_label', 'Ground Track')}",
            "elements": {
                "time_days": _downsample_1d(res["time_days"], 320),
                "a_km": _downsample_1d(res["a_km"], 320),
                "apogee_alt_km": _downsample_1d(res["apogee_alt_km"], 320),
                "perigee_alt_km": _downsample_1d(res["perigee_alt_km"], 320),
                "e": _downsample_1d(res["e"], 320),
                "inc_deg": _downsample_1d(res["inc_deg"], 320),
                "raan_deg": _downsample_1d(res["raan_deg"], 320),
                "argp_deg": _downsample_1d(res["argp_deg"], 320),
                "final_day": _clean_float(res["final_day"], 365.0),
                "deorbited": bool(res["deorbited"]),
            },
            "badge": "RE-ENTERED" if res["deorbited"] else f"{res['final_day']:.0f}-Day Stable",
        },
    }


def _ensure_scope_data_sync(sess: dict, scope: str) -> None:
    if scope in ("tab2", "all") and sess.get("od_result") is None:
        if not sess["od_inputs"]:
            sess["od_inputs"] = _compute_od_preset_inputs(sess, sess["od_preset"], sess["od_method"])
        _run_od_internal(sess, sess["od_inputs"], sess["od_method"], sess["od_preset"])
    if scope in ("tab3", "all") and sess.get("tof_result") is None:
        if not sess["tof_inputs"]:
            sess["tof_inputs"] = _compute_tof_preset_inputs(sess, sess["tof_preset"])
        _run_tof_internal(sess, sess["tof_inputs"], force_dt_mode=True)
    if scope in ("tab4", "all") and sess.get("maneuver_result") is None:
        _run_maneuver_internal(sess, sess["man_inputs"], sess["man_type"])
    if scope in ("tab5", "all") and sess.get("prop_result") is None:
        _run_prop_internal(sess, sess["prop_inputs"], sess["prop_flags"])


def _build_figure_builders(sess: dict) -> dict:
    pl = _load_plots_module()
    plot_3d_orbit = pl.plot_3d_orbit
    plot_design_3d_and_2d = pl.plot_design_3d_and_2d
    plot_element_variations = pl.plot_element_variations
    plot_ground_track = pl.plot_ground_track

    orb = sess["orbit"]
    prev_orb = sess.get("prev_orbit") if sess.get("compare_prev", True) else None
    moon_eff = sess.get("moon_effect")

    def make_des():
        pts = get_orbit_points(orb["a_km"], orb["e"], orb["inc_deg"], orb["raan_deg"], orb["argp_deg"], r_ref_km=orb["r_mag_km"])
        ref_pts = None
        if prev_orb is not None and moon_eff is None:
            ref_pts = get_orbit_points(
                prev_orb["a_km"], prev_orb["e"], prev_orb["inc_deg"], prev_orb["raan_deg"], prev_orb["argp_deg"], r_ref_km=prev_orb["r_mag_km"]
            )
        return plot_design_3d_and_2d(orb, pts, moon_effect=moon_eff, ref_pts_3d=ref_pts)

    def make_gt():
        lats, lons, span_lbl = fast_analytical_ground_track(orb, n_orbits=None, return_meta=True)
        ref_lats, ref_lons = (None, None)
        if prev_orb is not None and moon_eff is None:
            ref_lats, ref_lons = fast_analytical_ground_track(prev_orb, n_orbits=None)
        return plot_ground_track(
            lats, lons, alt_km=orb["alt_now_km"],
            title=f"2D Spacecraft Ground Track — {span_lbl}",
            moon_effect=moon_eff, ref_lats=ref_lats, ref_lons=ref_lons,
        )

    def make_od():
        res = sess["od_result"]
        prev_od = sess.get("prev_od_result")
        markers = sess.get("od_markers") or []
        orbs = []
        if prev_od is not None:
            p_old = get_orbit_points(prev_od["a_km"], prev_od["e"], prev_od["inc_deg"], prev_od["raan_deg"], prev_od["argp_deg"], r_ref_km=prev_od["r_mag_km"])
            orbs.append({"name": "Previous Orbit", "points": p_old, "color": "#64748b", "dash": True})
        pts = get_orbit_points(res["a_km"], res["e"], res["inc_deg"], res["raan_deg"], res["argp_deg"], r_ref_km=res["r_mag_km"])
        orbs.append({"name": "Reconstructed Orbit", "points": pts, "color": "#9333ea"})
        return plot_3d_orbit(orbs, markers=markers, title="Orbit Determination & 3D Reconstruction")

    def make_tof():
        res = sess["tof_result"]
        prev_tof = sess.get("prev_tof_result")
        s1, s2 = res["initial"], res["final"]
        orbs = []
        if prev_tof is not None:
            ps = prev_tof["initial"]
            if abs(ps["a_km"] - s1["a_km"]) > 1.0 or abs(ps["e"] - s1["e"]) > 1e-4 or abs(ps["inc_deg"] - s1["inc_deg"]) > 0.1:
                orbs.append({
                    "name": "Previous Orbit",
                    "points": get_orbit_points(ps["a_km"], ps["e"], ps["inc_deg"], ps["raan_deg"], ps["argp_deg"]),
                    "color": "#64748b", "dash": True,
                })
        pts = get_orbit_points(s1["a_km"], s1["e"], s1["inc_deg"], s1["raan_deg"], s1["argp_deg"])
        orbs.append({"name": "Active Orbit", "points": pts, "color": "#2563eb"})
        marks = [
            {"name": f"Start (θ₁={s1['nu_deg']:.1f}°)", "pos": s1["r_vec"], "color": "#16a34a"},
            {"name": f"Final (θ₂={s2['nu_deg']:.1f}°)", "pos": s2["r_vec"], "color": "#dc2626"},
        ]
        return plot_3d_orbit(orbs, markers=marks, title="Time of Flight — Kepler Propagation")

    def make_man():
        res = sess["maneuver_result"]
        prev_man = sess.get("prev_maneuver_result")
        orb1, orb2 = sess["maneuver_orbs"]
        p1 = get_orbit_points(orb1["a_km"], orb1["e"], orb1["inc_deg"], orb1["raan_deg"], orb1["argp_deg"])
        p2 = get_orbit_points(orb2["a_km"], orb2["e"], orb2["inc_deg"], orb2["raan_deg"], orb2["argp_deg"])
        orbs = [{"name": "Initial Orbit", "points": p1, "color": "#2563eb"}]
        if prev_man is not None and prev_man.get("transfer_arcs"):
            orbs.append({"name": "Prev Transfer", "points": prev_man["transfer_arcs"][0], "color": "#64748b", "dash": True})
        for idx, arc in enumerate(res["transfer_arcs"], start=1):
            orbs.append({"name": f"Transfer Arc {idx}", "points": arc, "color": "#f59e0b", "dash": True})
        orbs.append({"name": "Target Orbit", "points": p2, "color": "#16a34a"})
        marks = [{"name": b["name"], "pos": b["pos"], "color": "#dc2626"} for b in res.get("burns", [])]
        return plot_3d_orbit(orbs, markers=marks, title=f"Orbital Maneuver — {res.get('type', 'Transfer')}")

    def make_prop_3d():
        res = sess["prop_result"]
        p_start = get_orbit_points(res["a_km"][0], res["e"][0], res["inc_deg"][0], res["raan_deg"][0], res["argp_deg"][0])
        p_end = get_orbit_points(res["a_km"][-1], res["e"][-1], res["inc_deg"][-1], res["raan_deg"][-1], res["argp_deg"][-1])
        return plot_3d_orbit(
            [
                {"name": "Initial (Day 0)", "points": p_start, "color": "#2563eb"},
                {"name": f"Final (Day {res['final_day']:.0f})", "points": p_end, "color": "#dc2626", "dash": True},
            ],
            title="3D Orbit Evolution Over Mission Duration",
        )

    builders = {"design_fig": make_des, "ground_track_fig": make_gt}
    if sess.get("od_result"):
        builders["od_fig"] = make_od
    if sess.get("tof_result"):
        builders["tof_fig"] = make_tof
    if sess.get("maneuver_result") and sess.get("maneuver_orbs"):
        builders["maneuver_fig"] = make_man
    if sess.get("prop_result"):
        builders["prop_fig"] = lambda: plot_element_variations(sess["prop_result"])
        builders["prop_extra_fig"] = make_prop_3d
    return builders


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.api_route("/", methods=["GET", "HEAD"])
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok"}


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/init")
def api_init(request: Request):
    sid, sess = _get_session(request)
    return JSONResponse(
        {
            "sid": sid,
            "spacecraft_presets": [
                {"name": k, "description": v.get("description", "")}
                for k, v in REAL_SPACECRAFT_PRESETS.items()
            ],
            "engine_presets": ROCKET_ENGINE_PRESETS,
            "report_scopes": [{"key": k, "label": lbl} for k, lbl in REPORT_SCOPE_OPTIONS],
            "tab1": _build_tab1_response(sess),
        },
        headers={"X-Session-ID": sid},
    )


class PresetReq(BaseModel):
    preset: str
    method: Optional[str] = None
    role: Optional[str] = None


class FieldsReq(BaseModel):
    fields: dict[str, str]


class ActionReq(BaseModel):
    action: str
    value: Optional[Any] = None


class RunOdReq(BaseModel):
    inputs: dict[str, str]
    method: str
    preset: str = "Custom Radar / Tracking Vectors"


class RunTofReq(BaseModel):
    inputs: dict[str, str]
    force_dt_mode: bool = False


class RunManReq(BaseModel):
    inputs: dict[str, str]
    maneuver_type: str


class RunPropReq(BaseModel):
    inputs: dict[str, str]
    flags: dict[str, bool]


class PreviewReq(BaseModel):
    scope: str = "tab1"


# --- Tab 1 ---
@app.post("/api/tab1/preset")
def api_tab1_preset(req: PresetReq, request: Request):
    _, sess = _get_session(request)
    try:
        name = req.preset
        orb = _build_preset_orbit(sess, name)
        if "Custom Flight Path" in name:
            orb["orbit_type"] = "Custom Flight Path"
        sess["tab1_preset"] = name
        sess["prev_orbit"] = None
        sess["orbit"] = orb
        if sess.get("moon_enabled"):
            sess["moon_effect"] = simulate_moon_flight_path(orb)
        else:
            sess["moon_effect"] = None
        return _build_tab1_response(sess)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab1/apply")
def api_tab1_apply(req: FieldsReq, request: Request):
    _, sess = _get_session(request)
    try:
        raw_fields = {k: str(v).strip() for k, v in req.fields.items()}
        synced = sess["tab1_synced"]
        edited_keys = {k for k, txt in raw_fields.items() if txt != synced.get(k, "")}
        if not edited_keys:
            if sess.get("moon_enabled"):
                sess["moon_effect"] = simulate_moon_flight_path(sess["orbit"])
            return _build_tab1_response(sess)
        prev_orb = sess["orbit"]
        sel_name = sess["tab1_preset"]
        lbl = "Custom Flight Path" if "Custom Flight Path" in sel_name else f"Modified {sel_name.split(' (')[0]}"
        new_orb, impacted = solve_coupled_flight_path(prev_orb, raw_fields, edited_keys, label=lbl)
        sess["prev_orbit"] = prev_orb
        sess["orbit"] = new_orb
        if sess.get("moon_enabled"):
            sess["moon_effect"] = simulate_moon_flight_path(new_orb)
        else:
            sess["moon_effect"] = None
        return _build_tab1_response(sess, edited_keys=edited_keys, changed_keys=impacted)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab1/action")
def api_tab1_action(req: ActionReq, request: Request):
    _, sess = _get_session(request)
    try:
        act = req.action
        orb = sess["orbit"]
        if act == "circularize":
            raw = dict(sess["tab1_synced"])
            v_c = math.sqrt(MU / orb["r_mag_km"])
            raw["v_km_s"] = f"{v_c:.4f}"
            raw["gamma_deg"] = "0.000"
            edited = {"v_km_s", "gamma_deg"}
            new_orb, impacted = solve_coupled_flight_path(orb, raw, edited, label=orb.get("orbit_type", "Custom Flight Path"))
            sess["prev_orbit"] = orb
            sess["orbit"] = new_orb
            if sess.get("moon_enabled"):
                sess["moon_effect"] = simulate_moon_flight_path(new_orb)
            return _build_tab1_response(sess, edited_keys=edited, changed_keys=impacted)
        elif act == "sso":
            if orb["e"] >= 1.0:
                raise ValueError("Sun-Synchronous inclination requires a closed Earth orbit (e < 1).")
            inc_sso = solve_sso_inclination(orb["a_km"], orb["e"])
            raw = dict(sess["tab1_synced"])
            raw["inc_deg"] = f"{inc_sso:.3f}"
            edited = {"inc_deg"}
            new_orb, impacted = solve_coupled_flight_path(orb, raw, edited, label=orb.get("orbit_type", "Custom Flight Path"))
            sess["prev_orbit"] = orb
            sess["orbit"] = new_orb
            if sess.get("moon_enabled"):
                sess["moon_effect"] = simulate_moon_flight_path(new_orb)
            return _build_tab1_response(sess, edited_keys=edited, changed_keys=impacted)
        elif act == "baseline":
            fresh = two_body_properties(
                orb["a_km"], orb["e"], orb["inc_deg"], orb["raan_deg"], orb["argp_deg"], orb["nu_deg"],
                design_header=f"ORBIT DESIGN & TWO-BODY BASELINE — {orb.get('orbit_type', 'Custom Flight Path').upper()}\n" + ("=" * 64),
            )
            fresh["orbit_type"] = orb.get("orbit_type", "Custom Flight Path")
            sess["prev_orbit"] = None
            sess["orbit"] = fresh
            if sess.get("moon_enabled"):
                sess["moon_effect"] = simulate_moon_flight_path(fresh)
            return _build_tab1_response(sess)
        elif act == "moon_toggle":
            enabled = bool(req.value)
            sess["moon_enabled"] = enabled
            sess["moon_effect"] = simulate_moon_flight_path(orb) if enabled else None
            return _build_tab1_response(sess)
        elif act == "overlay_toggle":
            sess["compare_prev"] = bool(req.value)
            return _build_tab1_response(sess)
        elif act == "scrub_nu":
            deg = float(req.value) % 360.0
            raw = dict(sess["tab1_synced"])
            raw["nu_deg"] = f"{deg:.3f}"
            edited = {"nu_deg"}
            new_orb, impacted = solve_coupled_flight_path(orb, raw, edited, label=orb.get("orbit_type", "Custom Flight Path"))
            sess["prev_orbit"] = orb
            sess["orbit"] = new_orb
            if sess.get("moon_enabled"):
                sess["moon_effect"] = simulate_moon_flight_path(new_orb)
            return _build_tab1_response(sess, edited_keys=edited, changed_keys=impacted)
        else:
            raise ValueError(f"Unknown action: {act}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Tab 2 ---
@app.post("/api/tab2/preset")
def api_tab2_preset(req: PresetReq, request: Request):
    _, sess = _get_session(request)
    try:
        mode = req.method or sess["od_method"]
        inputs = _compute_od_preset_inputs(sess, req.preset, mode)
        sess["od_prev_inputs"] = {}
        sess["od_prev_metrics"] = None
        sess["prev_od_result"] = None
        return _run_od_internal(sess, inputs, mode, req.preset)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab2/run")
def api_tab2_run(req: RunOdReq, request: Request):
    _, sess = _get_session(request)
    try:
        return _run_od_internal(sess, req.inputs, req.method, req.preset)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab2/reset")
def api_tab2_reset(request: Request):
    _, sess = _get_session(request)
    try:
        sess["od_prev_inputs"] = {}
        sess["od_prev_metrics"] = None
        sess["prev_od_result"] = None
        if not sess["od_inputs"]:
            sess["od_inputs"] = _compute_od_preset_inputs(sess, sess["od_preset"], sess["od_method"])
        return _run_od_internal(sess, sess["od_inputs"], sess["od_method"], sess["od_preset"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Tab 3 ---
@app.post("/api/tab3/preset")
def api_tab3_preset(req: PresetReq, request: Request):
    _, sess = _get_session(request)
    try:
        sess["tof_preset"] = req.preset
        inputs = _compute_tof_preset_inputs(sess, req.preset)
        sess["tof_prev_inputs"] = {}
        sess["tof_prev_metrics"] = None
        sess["prev_tof_result"] = None
        return _run_tof_internal(sess, inputs, force_dt_mode=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab3/run")
def api_tab3_run(req: RunTofReq, request: Request):
    _, sess = _get_session(request)
    try:
        return _run_tof_internal(sess, req.inputs, force_dt_mode=req.force_dt_mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab3/reset")
def api_tab3_reset(request: Request):
    _, sess = _get_session(request)
    try:
        sess["tof_prev_inputs"] = {}
        sess["tof_prev_metrics"] = None
        sess["prev_tof_result"] = None
        if not sess["tof_inputs"]:
            sess["tof_inputs"] = _compute_tof_preset_inputs(sess, sess["tof_preset"])
        return _run_tof_internal(sess, sess["tof_inputs"], force_dt_mode=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Tab 4 ---
@app.post("/api/tab4/preset")
def api_tab4_preset(req: PresetReq, request: Request):
    _, sess = _get_session(request)
    try:
        role = req.role or "init"
        inputs = dict(sess["man_inputs"])
        if role == "init":
            sess["man_init_preset"] = req.preset
            if "Custom" not in req.preset:
                orb = _build_preset_orbit(sess, req.preset)
                inputs["alt1"] = f"{max(120.0, orb['perigee_alt_km']):.1f}"
                inputs["inc1"] = f"{orb['inc_deg']:.2f}"
        elif role == "targ":
            sess["man_targ_preset"] = req.preset
            if "Custom" not in req.preset:
                orb = _build_preset_orbit(sess, req.preset)
                targ_h = orb["apogee_alt_km"] if orb.get("apogee_alt_km") is not None else orb["perigee_alt_km"]
                inputs["alt2"] = f"{max(120.0, targ_h):.1f}"
                inputs["inc2"] = f"{orb['inc_deg']:.2f}"
        elif role == "engine":
            sess["man_eng_preset"] = req.preset
            isp_val = ROCKET_ENGINE_PRESETS.get(req.preset, 320.0)
            inputs["isp"] = f"{isp_val:.1f}"
        return _run_maneuver_internal(sess, inputs, sess["man_type"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab4/run")
def api_tab4_run(req: RunManReq, request: Request):
    _, sess = _get_session(request)
    try:
        return _run_maneuver_internal(sess, req.inputs, req.maneuver_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab4/reset")
def api_tab4_reset(request: Request):
    _, sess = _get_session(request)
    try:
        sess["man_prev_inputs"] = {}
        sess["man_prev_metrics"] = None
        sess["prev_maneuver_result"] = None
        return _run_maneuver_internal(sess, sess["man_inputs"], sess["man_type"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Tab 5 ---
@app.post("/api/tab5/preset")
def api_tab5_preset(req: PresetReq, request: Request):
    _, sess = _get_session(request)
    try:
        sess["prop_preset"] = req.preset
        if "Custom Orbit" in req.preset:
            orb = design_orbit("Custom", perigee_km=500.0, apogee_km=600.0, inc_deg=53.0)
        else:
            orb = _build_preset_orbit(sess, req.preset)
            if orb["e"] >= 1.0:
                orb = design_orbit("LEO", perigee_km=415.0, apogee_km=422.0, inc_deg=51.64)
        inputs = dict(sess["prop_inputs"])
        inputs["hp_km"] = f"{max(120.0, orb['perigee_alt_km']):.1f}"
        inputs["ha_km"] = f"{max(120.0, orb['apogee_alt_km']):.1f}"
        inputs["inc_deg"] = f"{orb['inc_deg']:.2f}"
        inputs["argp_deg"] = f"{orb['argp_deg']:.2f}"
        inputs["raan_deg"] = f"{orb['raan_deg']:.2f}"
        sess["prop_prev_inputs"] = {}
        sess["prop_prev_metrics"] = None
        return _run_prop_internal(sess, inputs, sess["prop_flags"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab5/run")
def api_tab5_run(req: RunPropReq, request: Request):
    _, sess = _get_session(request)
    try:
        return _run_prop_internal(sess, req.inputs, req.flags)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tab5/reset")
def api_tab5_reset(request: Request):
    _, sess = _get_session(request)
    try:
        sess["prop_prev_inputs"] = {}
        sess["prop_prev_metrics"] = None
        return _run_prop_internal(sess, sess["prop_inputs"], sess["prop_flags"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Tab 6 ---
@app.post("/api/tab6/preview")
def api_tab6_preview(req: PreviewReq, request: Request):
    _, sess = _get_session(request)
    try:
        rg = _load_report_module()
        scope = req.scope if req.scope in TAB_REPORT_TITLES else "tab1"
        _ensure_scope_data_sync(sess, scope)
        return {
            "scope": scope,
            "title": TAB_REPORT_TITLES[scope],
            "latex": rg.build_latex_report(sess, scope=scope),
            "text": rg.build_report_text(sess, scope=scope),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tab6/download/{fmt}")
def api_tab6_download(fmt: str, request: Request, scope: str = Query("tab1"), sid: Optional[str] = Query(None)):
    _, sess = _get_session(request, sid_override=sid)
    scope = scope if scope in TAB_REPORT_TITLES else "tab1"
    fmt = fmt.lower()
    if fmt not in ("pdf", "tex", "html", "txt"):
        raise HTTPException(status_code=400, detail="Format must be pdf, tex, html, or txt")
    try:
        rg = _load_report_module()
        _ensure_scope_data_sync(sess, scope)
        stem = TAB_REPORT_TITLES[scope].replace(" ", "_").replace("&", "and")
        if fmt == "tex":
            data = rg.build_latex_report(sess, scope=scope).encode("utf-8")
            return Response(
                content=data,
                media_type="application/x-tex",
                headers={"Content-Disposition": f'attachment; filename="{stem}.tex"'},
            )
        if fmt == "txt":
            data = rg.build_report_text(sess, scope=scope).encode("utf-8")
            return Response(
                content=data,
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{stem}.txt"'},
            )
        import matplotlib.pyplot as plt
        builders = _build_figure_builders(sess)
        try:
            with tempfile.TemporaryDirectory() as td:
                if fmt == "pdf":
                    out_p = Path(td) / f"{stem}.pdf"
                    rg.export_pdf_report(out_p, sess, builders, scope=scope)
                    return Response(
                        content=out_p.read_bytes(),
                        media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.pdf"'},
                    )
                else:
                    out_p = Path(td) / f"{stem}.html"
                    rg.export_html_report(out_p, sess, builders, scope=scope)
                    return Response(
                        content=out_p.read_bytes(),
                        media_type="text/html; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.html"'},
                    )
        finally:
            plt.close("all")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
