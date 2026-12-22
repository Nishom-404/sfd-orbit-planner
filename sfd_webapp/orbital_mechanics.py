import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar

# Earth physical constants (WGS-84 / Kluever Space Flight Dynamics)
MU = 398600.4418          # Earth gravitational parameter (km^3 / s^2)
R_E = 6378.137            # Earth equatorial radius (km)
J2 = 1.08262668e-3        # Earth J2 oblateness factor
OMEGA_E = 7.2921150e-5    # Earth rotation rate (rad/s)
SIDEREAL_DAY = 86164.0905 # Sidereal day (seconds)
G0 = 9.80665              # Standard sea-level gravity (m/s^2)


# Catalog of Custom Flight Path (first!) + real-life operational spacecraft orbits
REAL_SPACECRAFT_PRESETS = {
    "Custom Flight Path (Define / Modify Any Value)": {
        "orbit_type": "Custom",
        "use_apsides": True,
        "perigee_km": 500.0,
        "apogee_km": 1500.0,
        "e": 0.067768,
        "inc_deg": 35.0,
        "raan_deg": 45.0,
        "argp_deg": 30.0,
        "nu_deg": 40.0,
        "description": "Custom Flight Path: change r, altitude, speed v, flight angle γ, or any orbital element to see all coupled quantities update!",
    },
    "ISS (International Space Station)": {
        "orbit_type": "LEO",
        "use_apsides": True,
        "perigee_km": 415.0,
        "apogee_km": 422.0,
        "e": 0.000515,
        "inc_deg": 51.64,
        "raan_deg": 295.0,
        "argp_deg": 90.0,
        "nu_deg": 25.0,
        "description": "Crewed LEO laboratory (415 x 422 km, i = 51.64 deg, ~92.9 min period)",
    },
    "Hubble Space Telescope (HST)": {
        "orbit_type": "LEO",
        "use_apsides": True,
        "perigee_km": 538.0,
        "apogee_km": 542.0,
        "e": 0.000289,
        "inc_deg": 28.47,
        "raan_deg": 120.0,
        "argp_deg": 45.0,
        "nu_deg": 40.0,
        "description": "Optical/UV space observatory in LEO (538 x 542 km, i = 28.47 deg)",
    },
    "Starlink v2 Mini (SpaceX LEO)": {
        "orbit_type": "LEO",
        "use_apsides": True,
        "perigee_km": 525.0,
        "apogee_km": 530.0,
        "e": 0.000362,
        "inc_deg": 53.0,
        "raan_deg": 60.0,
        "argp_deg": 0.0,
        "nu_deg": 0.0,
        "description": "Broadband communications LEO constellation shell (525 x 530 km, i = 53.0 deg)",
    },
    "Sentinel-2A (ESA Sun-Synchronous)": {
        "orbit_type": "SSO",
        "use_apsides": False,
        "perigee_km": 786.0,
        "apogee_km": 786.0,
        "e": 0.00012,
        "inc_deg": 98.56,
        "raan_deg": 15.0,
        "argp_deg": 90.0,
        "nu_deg": 20.0,
        "description": "Multispectral Earth-observation Sun-Synchronous orbit (786 km, i = 98.56 deg)",
    },
    "Landsat-9 (NASA Earth Imaging SSO)": {
        "orbit_type": "SSO",
        "use_apsides": False,
        "perigee_km": 705.0,
        "apogee_km": 705.0,
        "e": 0.00015,
        "inc_deg": 98.22,
        "raan_deg": 40.0,
        "argp_deg": 0.0,
        "nu_deg": 60.0,
        "description": "NASA/USGS land-imaging Sun-Synchronous orbit (705 km, i = 98.22 deg)",
    },
    "GPS Block III (Navstar MEO)": {
        "orbit_type": "MEO",
        "use_apsides": False,
        "perigee_km": 20180.0,
        "apogee_km": 20180.0,
        "e": 0.001,
        "inc_deg": 55.0,
        "raan_deg": 80.0,
        "argp_deg": 0.0,
        "nu_deg": 45.0,
        "description": "12-hr semi-synchronous global navigation MEO (20,180 km, i = 55.0 deg)",
    },
    "Molniya-3 (12-hr High-Latitude HEO)": {
        "orbit_type": "Molniya",
        "use_apsides": True,
        "perigee_km": 500.0,
        "apogee_km": 39873.0,
        "e": 0.74105,
        "inc_deg": 63.43,
        "raan_deg": 100.0,
        "argp_deg": 270.0,
        "nu_deg": 135.0,
        "description": "Critical-inclination 12-hr elliptical comms orbit (500 x 39,873 km, i = 63.43 deg)",
    },
    "GOES-16 (Geostationary Weather GEO)": {
        "orbit_type": "GEO",
        "use_apsides": False,
        "perigee_km": 35786.0,
        "apogee_km": 35786.0,
        "e": 0.0,
        "inc_deg": 0.0,
        "raan_deg": 75.0,
        "argp_deg": 0.0,
        "nu_deg": 0.0,
        "description": "24-hr geostationary weather satellite over equator (35,786 km, i = 0 deg)",
    },
    "Chandra X-ray Observatory (CXO HEO)": {
        "orbit_type": "Custom",
        "use_apsides": True,
        "perigee_km": 14308.0,
        "apogee_km": 134528.0,
        "e": 0.7441,
        "inc_deg": 28.5,
        "raan_deg": 5.0,
        "argp_deg": 320.0,
        "nu_deg": 120.0,
        "description": "64-hr high-Earth X-ray telescope above radiation belts (14,308 x 134,528 km)",
    },
    "NASA TESS (Cis-Lunar 2:1 HEO)": {
        "orbit_type": "Custom",
        "use_apsides": True,
        "perigee_km": 108000.0,
        "apogee_km": 375000.0,
        "e": 0.5387,
        "inc_deg": 37.0,
        "raan_deg": 15.0,
        "argp_deg": 290.0,
        "nu_deg": 135.0,
        "description": "13.7-day 2:1 lunar-resonant exoplanet survey HEO (108,000 x 375,000 km)",
    },
    "Apollo / Artemis Trans-Lunar Path": {
        "orbit_type": "Custom",
        "use_apsides": True,
        "perigee_km": 185.0,
        "apogee_km": 360000.0,
        "e": 0.9647,
        "inc_deg": 28.5,
        "raan_deg": 5.0,
        "argp_deg": 322.0,
        "nu_deg": 20.0,
        "description": "Trans-lunar trajectory from 185 km LEO parking orbit to lunar encounter (strong Moon gravity bend!)",
    },
}


# Real rocket propulsion presets (Kluever Space Flight Dynamics Table 6.1)
ROCKET_ENGINE_PRESETS = {
    "Custom Engine Isp": 320.0,
    "R-4D Hypergolic Thruster (Isp = 311 s)": 311.0,
    "Star 48 Solid Kick Motor (Isp = 287 s)": 287.0,
    "J-2 Cryogenic Upper Stage (Isp = 421 s)": 421.0,
    "RS-25 / SSME LH2-LOX (Isp = 452 s)": 452.0,
    "Space Shuttle SRB Solid (Isp = 268 s)": 268.0,
    "Xenon Hall Effect Thruster (Isp = 1600 s)": 1600.0,
}


def format_coupled_comparison(prev_metrics, curr_metrics, specs, driver_desc):
    """Compare Before vs. After across all coupled quantities on any tab.
    specs: list of (key, label, tol, fmt_str, is_angle)
    Returns (impact_text_block, changed_keys_set).
    """
    changed_keys = set()
    if not prev_metrics:
        return "", changed_keys

    lines = [
        "[ Coupled Parameter Impact: What Changed vs. What Stayed Constant ]",
        "",
        f"  Modified Input:  {driver_desc}",
        "",
    ]

    changed_rows = []
    const_names = []

    for key, title, tol, fmt, is_angle in specs:
        old_v = prev_metrics.get(key)
        new_v = curr_metrics.get(key)
        if old_v is None and new_v is None:
            const_names.append(title.split(" (")[0])
            continue
        if (old_v is None) != (new_v is None):
            changed_keys.add(key)
            s_old = "Unbounded/Inf" if old_v is None else fmt.format(old_v)
            s_new = "Unbounded/Inf" if new_v is None else fmt.format(new_v)
            changed_rows.append(f"  * {title:<26}:  {s_old}  -->  {s_new}   [CHANGED]")
            continue

        if is_angle:
            diff = (new_v - old_v + 180.0) % 360.0 - 180.0
        else:
            diff = new_v - old_v

        if abs(diff) > tol:
            changed_keys.add(key)
            changed_rows.append(
                f"  * {title:<26}:  {fmt.format(old_v)}  -->  {fmt.format(new_v)}   (Delta = {diff:+.4g})  [CHANGED]"
            )
        else:
            const_names.append(title.split(" (")[0])

    if changed_rows:
        for r_txt in changed_rows:
            lines.append(r_txt)
            lines.append("")
    else:
        lines.append("  No coupled output changed numerically.")
        lines.append("")

    if const_names:
        lines.append(f"  Stayed Constant: {', '.join(const_names)}")
        lines.append("")

    lines.append("")
    return "\n".join(lines), changed_keys


def stumpff_C(z):
    if z > 1e-6:
        sz = math.sqrt(z)
        return (1.0 - math.cos(sz)) / z
    elif z < -1e-6:
        sz = math.sqrt(-z)
        return (math.cosh(sz) - 1.0) / (-z)
    return 0.5 - z / 24.0


def stumpff_S(z):
    if z > 1e-6:
        sz = math.sqrt(z)
        return (sz - math.sin(sz)) / (sz ** 3)
    elif z < -1e-6:
        sz = math.sqrt(-z)
        return (math.sinh(sz) - sz) / (sz ** 3)
    return 1.0 / 6.0 - z / 120.0


def pqw_to_eci_matrix(raan_rad, inc_rad, argp_rad):
    """Rotation matrix [Q]_{PQW->ECI} from perifocal frame to geocentric equatorial ECI frame."""
    cO, sO = math.cos(raan_rad), math.sin(raan_rad)
    ci, si = math.cos(inc_rad), math.sin(inc_rad)
    cw, sw = math.cos(argp_rad), math.sin(argp_rad)

    return np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci,  sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si,                 cw * si,                 ci]
    ])


def _normalize_signed_deg(deg):
    """Normalize angle to (-180, +180] degrees (useful for hyperbolic true anomaly)."""
    d = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def coe_to_rv(a, e, inc_deg, raan_deg, argp_deg, nu_deg):
    """Convert classical orbital elements (elliptical or hyperbolic) to ECI position (km) and velocity (km/s)."""
    if e >= 1.0 and a > 0:
        a = -abs(a)
    p = a * (1.0 - e ** 2)
    inc = math.radians(inc_deg)
    raan = math.radians(raan_deg)
    argp = math.radians(argp_deg)

    if e >= 1.0:
        nu_lim = math.degrees(math.acos(-1.0 / e)) - 0.5
        nu_use = max(-nu_lim, min(nu_lim, _normalize_signed_deg(nu_deg)))
    else:
        nu_use = nu_deg
    nu = math.radians(nu_use)

    r_mag = p / (1.0 + e * math.cos(nu))
    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0])
    v_pqw = math.sqrt(MU / p) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])

    Q = pqw_to_eci_matrix(raan, inc, argp)
    return Q @ r_pqw, Q @ v_pqw


def two_body_properties(a, e, inc_deg, raan_deg, argp_deg, nu_deg=0.0, design_header=""):
    """Calculate all fundamental two-body parameters (closed, suborbital, or hyperbolic escape)
    and build cleanly spaced calculation workings.
    """
    e = max(0.0, float(e))
    if abs(e - 1.0) < 1e-5:
        e = 1.00002 if a < 0 else 0.99998
    if e >= 1.0 and a > 0:
        a = -abs(a)
    elif e < 1.0 and a < 0:
        a = abs(a)

    p = a * (1.0 - e ** 2)

    if e >= 1.0:
        nu_inf_deg = math.degrees(math.acos(-1.0 / e))
        nu_signed = max(-(nu_inf_deg - 0.5), min(nu_inf_deg - 0.5, _normalize_signed_deg(nu_deg)))
        nu_display = nu_signed
    else:
        nu_inf_deg = None
        nu_display = nu_deg % 360.0

    nu_rad = math.radians(nu_display)
    r_orbit = p / (1.0 + e * math.cos(nu_rad))
    r_pqw = np.array([r_orbit * math.cos(nu_rad), r_orbit * math.sin(nu_rad), 0.0])
    v_pqw = math.sqrt(MU / p) * np.array([-math.sin(nu_rad), e + math.cos(nu_rad), 0.0])

    Q = pqw_to_eci_matrix(math.radians(raan_deg), math.radians(inc_deg), math.radians(argp_deg))
    r_vec = Q @ r_pqw
    v_vec = Q @ v_pqw

    r_mag = float(np.linalg.norm(r_vec))
    v_mag = float(np.linalg.norm(v_vec))
    alt_now_km = r_mag - R_E
    v_circ_now = math.sqrt(MU / max(100.0, r_mag))
    v_esc_now = math.sqrt(2.0 * MU / max(100.0, r_mag))

    h_vec = np.cross(r_vec, v_vec)
    h_mag = float(np.linalg.norm(h_vec))
    energy = 0.5 * v_mag ** 2 - MU / r_mag

    rp = a * (1.0 - e)
    hp = rp - R_E
    vp = math.sqrt(MU * (2.0 / rp - 1.0 / a))

    if e < 1.0:
        ra = a * (1.0 + e)
        ha = ra - R_E
        va = math.sqrt(MU * (2.0 / ra - 1.0 / a))
        n_rad_s = math.sqrt(MU / (a ** 3))
        period_s = 2.0 * math.pi / n_rad_s
        v_inf = None
    else:
        ra, ha, va, n_rad_s, period_s = None, None, None, None, None
        v_inf = math.sqrt(-MU / a)

    gamma_deg = math.degrees(math.atan2(e * math.sin(nu_rad), 1.0 + e * math.cos(nu_rad)))

    if e >= 1.0:
        regime = "Hyperbolic Escape Trajectory (Unbounded)"
    elif hp < 80.0:
        regime = "Suborbital / Atmospheric Impact Trajectory (h_p < 80 km)"
    elif e < 1e-4:
        regime = "Circular Closed Orbit"
    else:
        regime = "Elliptical Closed Orbit"

    w = []
    if design_header:
        w.append(design_header)
        w.append("")

    w.append("[ Flight Regime, Orbit Geometry & Apsides ]")
    w.append("")
    w.append(f"  Flight Path Regime:  {regime}")
    w.append("")
    w.append(f"  Earth Constants:     mu  = {MU:.4f} km^3/s^2,     R_E = {R_E:.3f} km")
    w.append("")
    w.append(f"  Orbit Shape:         a   = {a:.3f} km,            e   = {e:.6f}")
    w.append("")
    w.append(f"  Parameter (p):       p   = a * (1 - e^2)")
    w.append(f"                           = {a:.3f} * (1 - {e:.6f}^2)  =  {p:.3f} km")
    w.append("")
    w.append(f"  Perigee Radius:      r_p = a * (1 - e)  =  {rp:.3f} km     (h_p = r_p - R_E = {hp:.2f} km)")
    if ra is not None:
        w.append("")
        w.append(f"  Apogee Radius:       r_a = a * (1 + e)  =  {ra:.3f} km     (h_a = r_a - R_E = {ha:.2f} km)")
    else:
        w.append("")
        w.append(f"  Hyperbolic Asymptote: theta_inf = arccos(-1/e) = {nu_inf_deg:.2f} deg,     v_inf = sqrt(-mu/a) = {v_inf:.4f} km/s")

    w.append("")
    w.append("")
    w.append("[ Mean Motion & Orbital Period ]")
    w.append("")
    if period_s is not None:
        w.append(f"  Mean Motion (n):     n   = sqrt(mu / a^3)")
        w.append(f"                           = sqrt({MU:.2f} / {a:.2f}^3)  =  {n_rad_s:.7e} rad/s")
        w.append("")
        w.append(f"  Orbital Period (T):  T   = 2*pi / n")
        w.append(f"                           = {period_s:.2f} s   ({period_s/60.0:.2f} min  |  {period_s/3600.0:.3f} hr)")
    else:
        w.append("  Unbounded Escape Trajectory (e >= 1, xi > 0): spacecraft escapes Earth gravity (no closed period T).")

    w.append("")
    w.append("")
    w.append("[ Specific Mechanical Energy, Angular Momentum & Reference Speeds ]")
    w.append("")
    w.append(f"  Vis-Viva Energy:     xi  = v^2 / 2 - mu / r  =  -mu / (2*a)")
    w.append(f"                           = ({v_mag:.4f})^2 / 2 - {MU:.2f} / {r_mag:.2f}  =  {energy:.4f} km^2/s^2")
    w.append("")
    w.append(f"  Angular Momentum:    h   = r * v * cos(gamma)  =  sqrt(mu * p)  =  {h_mag:.2f} km^2/s")
    w.append("")
    w.append(f"  Local Circular/Esc.: v_circ(r) = sqrt(mu/r) = {v_circ_now:.4f} km/s,     v_esc(r) = sqrt(2*mu/r) = {v_esc_now:.4f} km/s")
    w.append("")
    w.append(f"  Perigee Velocity:    v_p = sqrt(mu * (2/r_p - 1/a))  =  {vp:.4f} km/s")
    if va is not None:
        w.append("")
        w.append(f"  Apogee Velocity:     v_a = sqrt(mu * (2/r_a - 1/a))  =  {va:.4f} km/s")

    w.append("")
    w.append("")
    w.append(f"[ Instantaneous Flight State at True Anomaly theta = {nu_display:.2f} deg ]")
    w.append("")
    w.append(f"  Radial Distance:     r   = p / (1 + e * cos(theta))  =  {r_mag:.3f} km   (Altitude h = {alt_now_km:.2f} km)")
    w.append("")
    w.append(f"  Speed & Angle:       v   = {v_mag:.4f} km/s,     Flight-Path Angle gamma = {gamma_deg:.4f} deg")
    w.append("")
    w.append(f"  Perifocal Vectors:   r_PQW = [{r_pqw[0]:.3f},  {r_pqw[1]:.3f},  0.000] km")
    w.append(f"                       v_PQW = [{v_pqw[0]:.4f},  {v_pqw[1]:.4f},  0.0000] km/s")
    w.append("")
    w.append(f"  ECI Frame Vectors (i = {inc_deg:.2f} deg,  Omega = {raan_deg:.2f} deg,  omega = {argp_deg:.2f} deg):")
    w.append(f"  r_ECI = [{r_vec[0]:.3f},  {r_vec[1]:.3f},  {r_vec[2]:.3f}] km")
    w.append("")
    w.append(f"  v_ECI = [{v_vec[0]:.4f},  {v_vec[1]:.4f},  {v_vec[2]:.4f}] km/s")

    return {
        "a_km": float(a),
        "e": float(e),
        "p_km": float(p),
        "inc_deg": float(inc_deg),
        "raan_deg": float(raan_deg % 360.0),
        "argp_deg": float(argp_deg % 360.0),
        "nu_deg": float(nu_display),
        "r_vec": r_vec,
        "v_vec": v_vec,
        "r_mag_km": r_mag,
        "alt_now_km": alt_now_km,
        "v_mag_km_s": v_mag,
        "v_circ_km_s": v_circ_now,
        "v_esc_km_s": v_esc_now,
        "h_km2_s": h_mag,
        "energy_km2_s2": energy,
        "perigee_alt_km": hp,
        "apogee_alt_km": ha,
        "v_perigee_km_s": vp,
        "v_apogee_km_s": va,
        "period_s": period_s,
        "period_min": period_s / 60.0 if period_s else None,
        "flight_path_angle_deg": gamma_deg,
        "regime": regime,
        "suborbital": hp < 80.0,
        "steps_text": "\n".join(w),
    }


def solve_coupled_flight_path(prev_orb, fields, changed_keys, label="Custom Flight Path"):
    """Propagate a single-parameter or multi-parameter edit through the coupled Two-Body equations.

    Supports editing:
      - Flight state: r_km, h_now_km, v_km_s, gamma_deg (recomputes energy, h, a, e, h_p, h_a, T, omega, theta)
      - Shape / size: hp_km, ha_km, a_km, e, period_min (recomputes apsides, period, and local r, v, gamma)
      - Orientation / anomaly: inc_deg, raan_deg, argp_deg, nu_deg (recomputes 3D state & local r, v, gamma)

    Uses exact 64-bit float values from `prev_orb` for any unedited field so display rounding never causes false drift.
    """
    inc = float(fields["inc_deg"]) if "inc_deg" in changed_keys or prev_orb is None else prev_orb["inc_deg"]
    raan = (float(fields["raan_deg"]) % 360.0) if "raan_deg" in changed_keys or prev_orb is None else prev_orb["raan_deg"]
    argp = (float(fields["argp_deg"]) % 360.0) if "argp_deg" in changed_keys or prev_orb is None else prev_orb["argp_deg"]
    nu = float(fields["nu_deg"]) if "nu_deg" in changed_keys or prev_orb is None else prev_orb["nu_deg"]

    state_keys = {"r_km", "h_now_km", "v_km_s", "gamma_deg"}
    apsis_keys = {"hp_km", "ha_km"}

    driver_desc = ""

    # 1. Flight-State Driven Change: (r, v, gamma) -> reshapes entire orbit in plane (i, Omega)
    if changed_keys & state_keys:
        if "r_km" in changed_keys:
            r_new = float(fields["r_km"])
        elif "h_now_km" in changed_keys:
            r_new = R_E + float(fields["h_now_km"])
        else:
            r_new = prev_orb["r_mag_km"] if prev_orb is not None else float(fields["r_km"])
        if r_new <= 200.0:
            raise ValueError("Radial distance r must be > 200 km from Earth's center.")

        v_new = float(fields["v_km_s"]) if ("v_km_s" in changed_keys or prev_orb is None) else prev_orb["v_mag_km_s"]
        if v_new <= 0.02:
            raise ValueError("Speed v must be > 0.02 km/s.")

        raw_gam = float(fields["gamma_deg"]) if ("gamma_deg" in changed_keys or prev_orb is None) else prev_orb["flight_path_angle_deg"]
        gam_deg = max(-89.95, min(89.95, raw_gam))
        gam_rad = math.radians(gam_deg)

        # Keep spacecraft at its current in-plane argument of latitude u = omega + theta
        u_rad = math.radians((prev_orb["argp_deg"] + prev_orb["nu_deg"]) % 360.0)

        xi_new = 0.5 * (v_new ** 2) - MU / r_new
        if abs(xi_new) < 1e-6:
            xi_new = -1e-6  # near-parabolic transition guard
        a_new = -MU / (2.0 * xi_new)

        h_new = r_new * v_new * math.cos(gam_rad)
        p_new = (h_new ** 2) / MU

        ecos_th = p_new / r_new - 1.0
        esin_th = (h_new * v_new * math.sin(gam_rad)) / MU
        e_new = math.hypot(ecos_th, esin_th)

        if e_new > 1e-7:
            th_rad = math.atan2(esin_th, ecos_th)
            nu = math.degrees(th_rad) if e_new >= 1.0 else (math.degrees(th_rad) % 360.0)
            argp = math.degrees(u_rad - th_rad) % 360.0
        else:
            e_new = 0.0
            argp = 0.0
            nu = math.degrees(u_rad) % 360.0

        a, e = a_new, e_new
        edited_names = ", ".join(sorted(changed_keys & state_keys))
        driver_desc = (
            f"Modified Flight-State Input ({edited_names}):  r = {r_new:.3f} km (h = {r_new - R_E:.2f} km),  "
            f"v = {v_new:.4f} km/s,  gamma = {gam_deg:.3f} deg"
        )

    # 2. Period Driven Change: T -> updates a (preserving exact e unless e was also edited)
    elif "period_min" in changed_keys and not (changed_keys & {"a_km", "hp_km", "ha_km"}):
        T_min = float(fields["period_min"])
        if T_min <= 10.0:
            raise ValueError("Orbital period T must be > 10 minutes.")
        T_sec = T_min * 60.0
        a = (MU * ((T_sec / (2.0 * math.pi)) ** 2)) ** (1.0 / 3.0)
        e = float(fields["e"]) if ("e" in changed_keys or prev_orb is None) else prev_orb["e"]
        if e >= 1.0:
            e = 0.0
        driver_desc = f"Modified Orbital Period (T = {T_min:.2f} min) -> solved Semi-Major Axis a = {a:.3f} km"

    # 3. Apsides Driven Change: h_p and/or h_a -> updates a and e
    elif (changed_keys & apsis_keys) and not (changed_keys & {"a_km", "e"}):
        hp_in = float(fields["hp_km"]) if ("hp_km" in changed_keys or prev_orb is None) else prev_orb["perigee_alt_km"]
        rp = R_E + hp_in
        if rp <= 200.0:
            raise ValueError("Perigee radius r_p must be > 200 km.")

        ha_raw = str(fields["ha_km"]).strip().lower()
        if "esc" in ha_raw or "inf" in ha_raw:
            e = max(1.01, float(fields["e"]) if "e" in changed_keys else prev_orb["e"])
            a = -rp / (e - 1.0)
            driver_desc = f"Modified Hyperbolic Perigee (h_p = {hp_in:.2f} km) with e = {e:.5f}"
        else:
            ha_in = (
                float(fields["ha_km"])
                if ("ha_km" in changed_keys or prev_orb is None or prev_orb.get("apogee_alt_km") is None)
                else prev_orb["apogee_alt_km"]
            )
            ra = R_E + ha_in
            rp_lo, ra_hi = min(rp, ra), max(rp, ra)
            a = 0.5 * (rp_lo + ra_hi)
            e = (ra_hi - rp_lo) / (ra_hi + rp_lo)
            driver_desc = f"Modified Apsides (h_p = {rp_lo - R_E:.2f} km, h_a = {ra_hi - R_E:.2f} km) -> solved a & e"

    # 4. Semi-Major Axis / Eccentricity / Orientation / True Anomaly Change
    else:
        a = float(fields["a_km"]) if ("a_km" in changed_keys or prev_orb is None) else prev_orb["a_km"]
        e = float(fields["e"]) if ("e" in changed_keys or prev_orb is None) else prev_orb["e"]
        if e < 0.0:
            raise ValueError("Eccentricity e cannot be negative.")
        if abs(a) < 200.0:
            raise ValueError("|Semi-major axis a| must be > 200 km.")
        if e >= 1.0 and a > 0:
            a = -abs(a)
        elif e < 1.0 and a < 0:
            a = abs(a)
        edited_names = ", ".join(sorted(changed_keys)) if changed_keys else "baseline"
        driver_desc = f"Modified Orbital Element Input ({edited_names})"

    header_lines = [
        f"ORBIT DESIGN & COUPLED FLIGHT-PATH ANALYSIS — {label.upper()}",
        "=" * 66,
    ]

    new_orb = two_body_properties(a, e, inc, raan, argp, nu, design_header="\n".join(header_lines))
    new_orb["orbit_type"] = label
    new_orb["note"] = driver_desc

    # Compare Before vs. After across all coupled quantities to highlight what changed vs. stayed constant
    changed_ui_keys = set()
    if prev_orb is not None and changed_keys:
        comparisons = [
            ("r_km",       "Radius r (km)",            prev_orb["r_mag_km"],              new_orb["r_mag_km"],              1e-2, "{:.3f}"),
            ("h_now_km",   "Current Alt h (km)",       prev_orb["alt_now_km"],            new_orb["alt_now_km"],            1e-2, "{:.2f}"),
            ("v_km_s",     "Speed v (km/s)",           prev_orb["v_mag_km_s"],            new_orb["v_mag_km_s"],            1e-4, "{:.4f}"),
            ("gamma_deg",  "Flight Angle gamma (deg)", prev_orb["flight_path_angle_deg"], new_orb["flight_path_angle_deg"], 1e-3, "{:.3f}"),
            ("a_km",       "Semi-Major Axis a (km)",   prev_orb["a_km"],                  new_orb["a_km"],                  1e-2, "{:.3f}"),
            ("e",          "Eccentricity e",           prev_orb["e"],                     new_orb["e"],                     1e-5, "{:.6f}"),
            ("hp_km",      "Perigee Alt h_p (km)",     prev_orb["perigee_alt_km"],        new_orb["perigee_alt_km"],        1e-2, "{:.2f}"),
            ("ha_km",      "Apogee Alt h_a (km)",      prev_orb["apogee_alt_km"],         new_orb["apogee_alt_km"],         1e-2, "{:.2f}"),
            ("period_min", "Orbital Period T (min)",   prev_orb["period_min"],            new_orb["period_min"],            1e-2, "{:.2f}"),
            ("energy",     "Specific Energy xi",       prev_orb["energy_km2_s2"],         new_orb["energy_km2_s2"],         1e-4, "{:.4f}"),
            ("h_mom",      "Ang. Momentum h (km^2/s)", prev_orb["h_km2_s"],               new_orb["h_km2_s"],               1e-1, "{:.2f}"),
            ("inc_deg",    "Inclination i (deg)",      prev_orb["inc_deg"],               new_orb["inc_deg"],               1e-3, "{:.3f}"),
            ("raan_deg",   "RAAN Omega (deg)",         prev_orb["raan_deg"],              new_orb["raan_deg"],              1e-3, "{:.3f}"),
            ("argp_deg",   "Arg. Perigee omega (deg)", prev_orb["argp_deg"],              new_orb["argp_deg"],              1e-2, "{:.3f}"),
            ("nu_deg",     "True Anomaly theta (deg)", prev_orb["nu_deg"],                new_orb["nu_deg"],                1e-2, "{:.3f}"),
        ]

        imp_lines = [
            f"ORBIT DESIGN & COUPLED FLIGHT-PATH ANALYSIS — {label.upper()}",
            "=" * 66,
            "",
            "[ Coupled Parameter Impact: What Changed vs. What Stayed Constant ]",
            "",
            f"  Driver Change:   {driver_desc}",
            "",
        ]

        changed_rows = []
        const_names = []
        for ui_key, title, old_v, new_v, tol, fmt in comparisons:
            if old_v is None and new_v is None:
                const_names.append(title.split(" (")[0])
                continue
            if (old_v is None) != (new_v is None):
                changed_ui_keys.add(ui_key)
                s_old = "Infinity (Escape)" if old_v is None else fmt.format(old_v)
                s_new = "Infinity (Escape)" if new_v is None else fmt.format(new_v)
                changed_rows.append(f"  * {title:<25}:  {s_old}  -->  {s_new}   [CHANGED]")
                continue

            diff = new_v - old_v
            if ui_key in {"raan_deg", "argp_deg", "nu_deg"}:
                # Shortest angular difference
                ang_diff = (new_v - old_v + 180.0) % 360.0 - 180.0
                is_diff = abs(ang_diff) > tol
                diff = ang_diff
            else:
                is_diff = abs(diff) > tol

            if is_diff:
                changed_ui_keys.add(ui_key)
                changed_rows.append(
                    f"  * {title:<25}:  {fmt.format(old_v)}  -->  {fmt.format(new_v)}   (Delta = {diff:+.4g})  [CHANGED]"
                )
            else:
                const_names.append(title.split(" (")[0])

        if changed_rows:
            for r_txt in changed_rows:
                imp_lines.append(r_txt)
                imp_lines.append("")
        else:
            imp_lines.append("  No numerical change from previous state.")
            imp_lines.append("")

        if const_names:
            imp_lines.append(f"  Stayed Constant: {', '.join(const_names)}")
            imp_lines.append("")

        # Replace header of steps_text with the impact breakdown + full Two-Body derivation
        body_without_hdr = "\n".join(new_orb["steps_text"].splitlines()[3:])
        new_orb["steps_text"] = "\n".join(imp_lines) + "\n" + body_without_hdr

    return new_orb, changed_ui_keys


def rv_to_coe(r_vec, v_vec):
    """Orbit Determination from state vectors (r, v) -> Classical Orbital Elements."""
    r = np.array(r_vec, dtype=float)
    v = np.array(v_vec, dtype=float)
    r_mag = float(np.linalg.norm(r))
    v_mag = float(np.linalg.norm(v))
    vr = float(np.dot(r, v) / r_mag)

    h_vec = np.cross(r, v)
    h = float(np.linalg.norm(h_vec))
    inc = math.acos(np.clip(h_vec[2] / h, -1.0, 1.0))

    n_vec = np.cross([0.0, 0.0, 1.0], h_vec)
    n = float(np.linalg.norm(n_vec))

    e_vec = ((v_mag ** 2 - MU / r_mag) * r - r_mag * vr * v) / MU
    e = float(np.linalg.norm(e_vec))

    if n > 1e-9:
        raan = math.acos(np.clip(n_vec[0] / n, -1.0, 1.0))
        if n_vec[1] < 0:
            raan = 2.0 * math.pi - raan
    else:
        raan = 0.0

    if e > 1e-8:
        if n > 1e-9:
            argp = math.acos(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0))
            if e_vec[2] < 0:
                argp = 2.0 * math.pi - argp
        else:
            argp = math.atan2(e_vec[1], e_vec[0]) % (2.0 * math.pi)

        cos_nu = float(np.clip(np.dot(e_vec, r) / (e * r_mag), -1.0, 1.0))
        nu_abs = math.acos(cos_nu)
        if e >= 1.0:
            nu = nu_abs if vr >= 0 else -nu_abs
        else:
            nu = nu_abs if vr >= 0 else 2.0 * math.pi - nu_abs
    else:
        argp = 0.0
        if n > 1e-9:
            nu = math.acos(np.clip(np.dot(n_vec, r) / (n * r_mag), -1.0, 1.0))
            if r[2] < 0:
                nu = 2.0 * math.pi - nu
        else:
            nu = math.atan2(r[1], r[0]) % (2.0 * math.pi)

    energy = 0.5 * v_mag ** 2 - MU / r_mag
    if abs(energy) < 1e-7:
        energy = -1e-7
    a = -MU / (2.0 * energy)

    props = two_body_properties(
        a, e, math.degrees(inc), math.degrees(raan), math.degrees(argp), math.degrees(nu)
    )
    props["r_vec"] = r
    props["v_vec"] = v
    props["vr_km_s"] = vr

    calcs = [
        "ORBIT DETERMINATION FROM ECI STATE VECTORS (r, v -> COE)",
        "=" * 60,
        "",
        f"  Input Position:  r = [{r[0]:.3f},  {r[1]:.3f},  {r[2]:.3f}] km",
        "",
        f"  Input Velocity:  v = [{v[0]:.4f},  {v[1]:.4f},  {v[2]:.4f}] km/s",
        "",
        "",
        "[ Distance, Speed & Radial Velocity ]",
        "",
        f"  Radius Magnitude:    |r| = sqrt(r_x^2 + r_y^2 + r_z^2)  =  {r_mag:.4f} km",
        "",
        f"  Speed Magnitude:     |v| = sqrt(v_x^2 + v_y^2 + v_z^2)  =  {v_mag:.5f} km/s",
        "",
        f"  Radial Velocity:     v_r = (r . v) / |r|                =  {vr:.5f} km/s  "
        + ("(ascending away from perigee)" if vr >= 0 else "(descending toward perigee)"),
        "",
        "",
        "[ Specific Angular Momentum & Orbital Inclination ]",
        "",
        f"  Angular Momentum:    h_vec = r x v  =  [{h_vec[0]:.2f},  {h_vec[1]:.2f},  {h_vec[2]:.2f}] km^2/s",
        "",
        f"  Magnitude:           |h|   = {h:.3f} km^2/s",
        "",
        f"  Inclination (i):     i     = arccos(h_z / |h|)  =  arccos({h_vec[2]:.2f} / {h:.2f})  =  {math.degrees(inc):.4f} deg",
        "",
        "",
        "[ Line of Nodes & Right Ascension of Ascending Node (Omega) ]",
        "",
        f"  Node Vector:         n_vec = K_hat x h_vec  =  [{n_vec[0]:.2f},  {n_vec[1]:.2f},  {n_vec[2]:.2f}]   (|n| = {n:.3f})",
        "",
        f"  RAAN (Omega):        Omega = arccos(n_x / |n|)  (quadrant via n_y)  =  {props['raan_deg']:.4f} deg",
        "",
        "",
        "[ Eccentricity Vector, Argument of Perigee & True Anomaly ]",
        "",
        "  Eccentricity Vector: e_vec = (1 / mu) * [ (|v|^2 - mu/|r|)*r  -  (r . v)*v ]",
        f"                             = [{e_vec[0]:.5f},  {e_vec[1]:.5f},  {e_vec[2]:.5f}]",
        "",
        f"  Eccentricity (e):    e     = |e_vec|  =  {e:.6f}",
        "",
        f"  Arg. of Perigee:     omega = arccos((n_vec . e_vec) / (|n| * e))  =  {props['argp_deg']:.4f} deg",
        "",
        f"  True Anomaly:        theta = arccos((e_vec . r) / (e * |r|))      =  {props['nu_deg']:.4f} deg",
        "",
        "",
        "[ Specific Mechanical Energy, Semi-Major Axis & Period ]",
        "",
        f"  Specific Energy:     xi    = |v|^2 / 2 - mu / |r|  =  {energy:.4f} km^2/s^2",
        "",
        f"  Semi-Major Axis:     a     = -mu / (2 * xi)        =  {a:.3f} km",
    ]
    if props["period_min"]:
        calcs.append("")
        calcs.append(f"  Orbital Period:      T     = 2*pi * sqrt(a^3 / mu) =  {props['period_s']:.2f} s  ({props['period_min']:.2f} min)")

    props["steps_text"] = "\n".join(calcs)
    return props


def gibbs_od(r1_vec, r2_vec, r3_vec):
    """Gibbs 3-position Orbit Determination with spaced-out calculation derivation."""
    r1 = np.array(r1_vec, dtype=float)
    r2 = np.array(r2_vec, dtype=float)
    r3 = np.array(r3_vec, dtype=float)

    r1_m = float(np.linalg.norm(r1))
    r2_m = float(np.linalg.norm(r2))
    r3_m = float(np.linalg.norm(r3))

    c12 = np.cross(r1, r2)
    c23 = np.cross(r2, r3)
    c31 = np.cross(r3, r1)

    coplanar_chk = abs(float(np.dot(r1 / r1_m, c23 / max(1e-12, float(np.linalg.norm(c23))))))

    N = r1_m * c23 + r2_m * c31 + r3_m * c12
    D = c12 + c23 + c31
    S = r1 * (r2_m - r3_m) + r2 * (r3_m - r1_m) + r3 * (r1_m - r2_m)

    N_m = float(np.linalg.norm(N))
    D_m = float(np.linalg.norm(D))
    if N_m < 1e-8 or D_m < 1e-8:
        raise ValueError("Position vectors are nearly collinear; cannot run Gibbs OD.")

    v2 = math.sqrt(MU / (N_m * D_m)) * (np.cross(D, r2) / r2_m + S)
    res = rv_to_coe(r2, v2)

    gibbs_calcs = [
        "GIBBS THREE-POSITION ORBIT DETERMINATION",
        "=" * 60,
        "",
        "[ Coplanarity & Auxiliary Vectors (N, D, S) ]",
        "",
        f"  Position Radii:      |r_1| = {r1_m:.3f} km,   |r_2| = {r2_m:.3f} km,   |r_3| = {r3_m:.3f} km",
        "",
        f"  Coplanarity Check:   |(r_1 / |r_1|) . (C_23 / |C_23|)|  =  {coplanar_chk:.6f}   (must be ~0)",
        "",
        f"  Vector N:            N = r_1*(r_2 x r_3) + r_2*(r_3 x r_1) + r_3*(r_1 x r_2),    |N| = {N_m:.4e}",
        "",
        f"  Vector D:            D = (r_1 x r_2) + (r_2 x r_3) + (r_3 x r_1),                |D| = {D_m:.4e}",
        "",
        f"  Vector S:            S = r_1*(r_2 - r_3) + r_2*(r_3 - r_1) + r_3*(r_1 - r_2)",
        f"                         = [{S[0]:.2f},  {S[1]:.2f},  {S[2]:.2f}] km",
        "",
        "",
        "[ Middle-Point Velocity Vector v_2 ]",
        "",
        "  Gibbs Formula:       v_2 = sqrt(mu / (|N| * |D|)) * [ (D x r_2) / |r_2|  +  S ]",
        "",
        f"  Solved Velocity:     v_2 = [{v2[0]:.4f},  {v2[1]:.4f},  {v2[2]:.4f}] km/s",
        "",
        "",
        res["steps_text"],
    ]
    res["steps_text"] = "\n".join(gibbs_calcs)
    return res


def solve_lambert(r1_vec, r2_vec, dt_sec, prograde=True, return_details=False):
    """Universal-variable Lambert solver for r1, r2 and time of flight dt_sec."""
    r1 = np.array(r1_vec, dtype=float)
    r2 = np.array(r2_vec, dtype=float)
    r1_m = float(np.linalg.norm(r1))
    r2_m = float(np.linalg.norm(r2))

    cos_dnu = float(np.clip(np.dot(r1, r2) / (r1_m * r2_m), -1.0, 1.0))
    cross_z = float(np.cross(r1, r2)[2])
    if prograde:
        dnu = math.acos(cos_dnu) if cross_z >= 0 else 2.0 * math.pi - math.acos(cos_dnu)
    else:
        dnu = math.acos(cos_dnu) if cross_z < 0 else 2.0 * math.pi - math.acos(cos_dnu)

    sin_dnu = math.sin(dnu)
    if abs(sin_dnu) < 1e-7:
        sin_dnu = 1e-6
    A = sin_dnu * math.sqrt(r1_m * r2_m / max(1e-12, 1.0 - math.cos(dnu)))
    sqrt_mu = math.sqrt(MU)

    def y_val(z):
        C = stumpff_C(z)
        S = stumpff_S(z)
        if C <= 0:
            return -1.0
        return r1_m + r2_m + A * (z * S - 1.0) / math.sqrt(C)

    def F(z):
        y = y_val(z)
        if y <= 0:
            return -sqrt_mu * dt_sec
        C = stumpff_C(z)
        S = stumpff_S(z)
        return ((y / C) ** 1.5) * S + A * math.sqrt(y) - sqrt_mu * dt_sec

    z_high = (2.0 * math.pi - 1e-4) ** 2
    za, zb = -4.0 * math.pi ** 2, 0.0
    for _ in range(30):
        if y_val(za) <= 0:
            break
        za *= 2.0
    if F(zb) < 0 and y_val(zb) > 0:
        z_low = zb
    else:
        for _ in range(60):
            zm = 0.5 * (za + zb)
            if y_val(zm) <= 0:
                za = zm
            else:
                zb = zm
                if F(zb) < 0:
                    break
        z_low = zb

    z_sol = float(brentq(F, z_low, z_high, xtol=1e-10))
    y = y_val(z_sol)
    f = 1.0 - y / r1_m
    g = A * math.sqrt(y / MU)
    g_dot = 1.0 - y / r2_m

    v1 = (r2 - f * r1) / g
    v2 = (g_dot * r2 - r1) / g

    if return_details:
        info = {
            "dnu_deg": math.degrees(dnu),
            "A": A,
            "z": z_sol,
            "y": y,
            "f": f,
            "g": g,
            "g_dot": g_dot,
        }
        return v1, v2, info
    return v1, v2


def lambert_od(r1_vec, r2_vec, dt_sec):
    """Run Lambert OD and return full COE dict with spaced-out calculation derivation."""
    v1, v2, info = solve_lambert(r1_vec, r2_vec, dt_sec, return_details=True)
    res = rv_to_coe(r1_vec, v1)
    lam_calcs = [
        "LAMBERT'S PROBLEM ORBIT DETERMINATION (r_1, r_2, Delta_t)",
        "=" * 60,
        "",
        "[ Transfer Geometry & Universal Variable Solution ]",
        "",
        f"  Time of Flight:      Delta_t     = {dt_sec:.2f} s   ({dt_sec/60.0:.2f} min)",
        "",
        f"  Transfer Angle:      Delta_theta = {info['dnu_deg']:.4f} deg",
        "",
        f"  Lambert Constant:    A = sin(Delta_theta) * sqrt(r_1 * r_2 / (1 - cos(Delta_theta)))  =  {info['A']:.3f} km",
        "",
        f"  Universal Variable:  z = {info['z']:.6f},     y(z) = {info['y']:.3f} km",
        "",
        "",
        "[ Lagrangian Coefficients & Terminal Velocities ]",
        "",
        f"  f     = 1 - y / r_1          =  {info['f']:.6f}",
        "",
        f"  g     = A * sqrt(y / mu)     =  {info['g']:.4f} s",
        "",
        f"  g_dot = 1 - y / r_2          =  {info['g_dot']:.6f}",
        "",
        f"  Departure Velocity:  v_1 = (r_2 - f * r_1) / g      =  [{v1[0]:.4f},  {v1[1]:.4f},  {v1[2]:.4f}] km/s",
        "",
        f"  Arrival Velocity:    v_2 = (g_dot * r_2 - r_1) / g  =  [{v2[0]:.4f},  {v2[1]:.4f},  {v2[2]:.4f}] km/s",
        "",
        "",
        res["steps_text"],
    ]
    res["steps_text"] = "\n".join(lam_calcs)
    return res


def solve_kepler_equation(M_rad, e, tol=1e-12):
    """Solve Kepler's equation M = E - e*sin(E) using Newton-Raphson and record iteration table."""
    M = M_rad % (2.0 * math.pi)
    E = M + e * math.sin(M)
    iter_log = []
    for it in range(1, 51):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        dE = f / fp
        iter_log.append((it, E, f, dE))
        E -= dE
        if abs(dE) < tol:
            break
    return E % (2.0 * math.pi), iter_log


def true_to_ecc_and_mean(nu_rad, e):
    E = 2.0 * math.atan2(
        math.sqrt(1.0 - e) * math.sin(0.5 * nu_rad),
        math.sqrt(1.0 + e) * math.cos(0.5 * nu_rad),
    ) % (2.0 * math.pi)
    M = (E - e * math.sin(E)) % (2.0 * math.pi)
    return E, M


def time_of_flight_kepler(a, e, inc_deg, raan_deg, argp_deg, nu1_deg, dt_sec=None, nu2_deg=None):
    """Calculate new position/velocity after dt_sec OR time of flight between theta_1 and theta_2,
    including Kepler Newton-Raphson table and Lagrangian (f, g, f_dot, g_dot) verification.
    """
    if e >= 1.0:
        raise ValueError("Active trajectory is hyperbolic (e >= 1). Switch to an elliptical orbit (e < 1) for closed Kepler TOF.")

    n = math.sqrt(MU / (a ** 3))
    T = 2.0 * math.pi / n
    p = a * (1.0 - e ** 2)
    E1, M1 = true_to_ecc_and_mean(math.radians(nu1_deg), e)

    calcs = [
        "TIME OF FLIGHT & KEPLER'S EQUATION",
        "=" * 58,
        "",
        "[ Orbit Mean Motion & Initial Anomalies ]",
        "",
        f"  Orbit Elements:      a = {a:.3f} km,   e = {e:.6f},   p = {p:.3f} km",
        "",
        f"  Mean Motion:         n = sqrt(mu / a^3)  =  {n:.7e} rad/s     (T = {T/60.0:.2f} min)",
        "",
        f"  Initial True Anom.:  theta_1 = {nu1_deg:.4f} deg   ({math.radians(nu1_deg):.6f} rad)",
        "",
        f"  Initial Ecc. Anom.:  tan(E_1 / 2) = sqrt((1 - e)/(1 + e)) * tan(theta_1 / 2)",
        f"                       E_1 = {E1:.6f} rad   ({math.degrees(E1):.4f} deg)",
        "",
        f"  Initial Mean Anom.:  M_1 = E_1 - e * sin(E_1)  =  {M1:.6f} rad   ({math.degrees(M1):.4f} deg)",
    ]

    if dt_sec is not None:
        M2_total = M1 + n * dt_sec
        M2 = M2_total % (2.0 * math.pi)
        revs = int(abs(n * dt_sec) // (2.0 * math.pi))
        E2, iter_log = solve_kepler_equation(M2, e)
        nu2_rad = 2.0 * math.atan2(
            math.sqrt(1.0 + e) * math.sin(0.5 * E2),
            math.sqrt(1.0 - e) * math.cos(0.5 * E2),
        )
        nu2_final = math.degrees(nu2_rad) % 360.0
        tof_s = float(dt_sec)

        calcs.extend([
            "",
            "",
            f"[ Mean Anomaly Propagation over Delta_t = {dt_sec:.2f} s ({dt_sec/60.0:.2f} min) ]",
            "",
            f"  M_2 (unwrapped)  = M_1 + n * Delta_t  =  {M1:.6f} + ({n:.5e}) * ({dt_sec:.2f})  =  {M2_total:.6f} rad",
            "",
            f"  M_2 (0 to 2*pi)  = {M2:.6f} rad   ({math.degrees(M2):.4f} deg),     Complete Revolutions k = {revs}",
            "",
            "",
            "[ Newton-Raphson Solution of Kepler's Equation:  f(E) = E - e*sin(E) - M_2 = 0 ]",
            "",
        ])
        for it, E_k, f_k, dE_k in iter_log:
            calcs.append(f"  Iter {it}:   E^({it}) = {E_k:.8f} rad,     f(E) = {f_k:+.3e},     Delta_E = {dE_k:+.3e}")
            calcs.append("")
        calcs.append(f"  Converged Eccentric Anomaly:   E_2 = {E2:.8f} rad   ({math.degrees(E2):.4f} deg)")
        calcs.append("")
        calcs.append(f"  Final True Anomaly:            tan(theta_2 / 2) = sqrt((1 + e)/(1 - e)) * tan(E_2 / 2)")
        calcs.append(f"                                 theta_2 = {nu2_final:.4f} deg")
    else:
        E2, M2 = true_to_ecc_and_mean(math.radians(nu2_deg), e)
        dM = (M2 - M1) % (2.0 * math.pi)
        tof_s = dM / n
        revs = 0
        nu2_final = float(nu2_deg % 360.0)

        calcs.extend([
            "",
            "",
            "[ Target Anomalies & Elapsed Time of Flight ]",
            "",
            f"  Target True Anom.:   theta_2 = {nu2_final:.4f} deg",
            "",
            f"  Target Ecc. Anom.:   E_2 = 2 * atan(sqrt((1 - e)/(1 + e)) * tan(theta_2 / 2))  =  {E2:.6f} rad ({math.degrees(E2):.3f} deg)",
            "",
            f"  Target Mean Anom.:   M_2 = E_2 - e * sin(E_2)  =  {M2:.6f} rad ({math.degrees(M2):.3f} deg)",
            "",
            f"  Mean Anomaly Change: Delta_M = (M_2 - M_1) mod 2*pi  =  {dM:.6f} rad",
            "",
            f"  Time of Flight:      t_2 - t_1 = Delta_M / n  =  {tof_s:.2f} s   ({tof_s/60.0:.2f} min  |  {tof_s/3600.0:.3f} hr)",
        ])

    state1 = two_body_properties(a, e, inc_deg, raan_deg, argp_deg, nu1_deg)
    state2 = two_body_properties(a, e, inc_deg, raan_deg, argp_deg, nu2_final)

    r1_m = state1["r_mag_km"]
    r2_m = state2["r_mag_km"]
    dtheta = math.radians(nu2_final - nu1_deg)
    cos_dt, sin_dt = math.cos(dtheta), math.sin(dtheta)
    f_lag = 1.0 - (r2_m / p) * (1.0 - cos_dt)
    g_lag = (r1_m * r2_m * sin_dt) / math.sqrt(MU * p)
    if abs(sin_dt) > 1e-7:
        f_dot = math.sqrt(MU / p) * ((1.0 - cos_dt) / sin_dt) * ((1.0 - cos_dt) / p - 1.0 / r1_m - 1.0 / r2_m)
    else:
        dE_lag = E2 - E1
        f_dot = -(math.sqrt(MU * a) / (r1_m * r2_m)) * math.sin(dE_lag)
    g_dot = 1.0 - (r1_m / p) * (1.0 - cos_dt)
    lag_ident = f_lag * g_dot - f_dot * g_lag

    calcs.extend([
        "",
        "",
        "[ Lagrangian Coefficients (f, g, f_dot, g_dot) & Final State Vectors ]",
        "",
        f"  f     = 1 - (r_2 / p) * (1 - cos(Delta_theta))         =  {f_lag:.6f}",
        "",
        f"  g     = r_1 * r_2 * sin(Delta_theta) / sqrt(mu * p)    =  {g_lag:.4f} s",
        "",
        f"  f_dot                                                  =  {f_dot:.6e} s^-1",
        "",
        f"  g_dot = 1 - (r_1 / p) * (1 - cos(Delta_theta))         =  {g_dot:.6f}",
        "",
        f"  Conservation Check:  f * g_dot - f_dot * g             =  {lag_ident:.6f}  (exact = 1)",
        "",
        f"  Final Position:      r_2 = f*r_1 + g*v_1         =  [{state2['r_vec'][0]:.2f},  {state2['r_vec'][1]:.2f},  {state2['r_vec'][2]:.2f}] km",
        "",
        f"  Final Velocity:      v_2 = f_dot*r_1 + g_dot*v_1 =  [{state2['v_vec'][0]:.4f},  {state2['v_vec'][1]:.4f},  {state2['v_vec'][2]:.4f}] km/s",
    ])

    return {
        "tof_sec": tof_s,
        "tof_min": tof_s / 60.0,
        "tof_hr": tof_s / 3600.0,
        "revolutions": revs,
        "E1_deg": math.degrees(E1),
        "M1_deg": math.degrees(M1),
        "E2_deg": math.degrees(E2),
        "M2_deg": math.degrees(M2),
        "initial": state1,
        "final": state2,
        "steps_text": "\n".join(calcs),
    }


def solve_sso_inclination(a_km, e_val):
    """Compute exact J2 Sun-Synchronous inclination (deg) for given semi-major axis a and eccentricity e."""
    raan_dot_sso = 2.0 * math.pi / (365.2422 * 86400.0)
    n = math.sqrt(MU / (abs(a_km) ** 3))
    p = abs(a_km) * abs(1.0 - e_val ** 2)
    cos_i = -2.0 * raan_dot_sso * ((p / R_E) ** 2) / (3.0 * J2 * n)
    if abs(cos_i) > 1.0:
        raise ValueError("Orbit altitude is too high for a J2 Sun-Synchronous inclination (|cos(i)| > 1).")
    return math.degrees(math.acos(cos_i))


def design_orbit(
    orbit_type="LEO",
    alt_km=500.0,
    perigee_km=None,
    apogee_km=None,
    e=0.0,
    inc_deg=28.5,
    raan_deg=0.0,
    argp_deg=0.0,
    nu_deg=0.0,
    preset_name="",
    allow_suborbital=False,
):
    """Design standard, real-life spacecraft, or custom orbits with spaced-out design equations."""
    kind = orbit_type.strip().upper()
    note = ""
    title_label = f"{preset_name} ({orbit_type.upper()})" if preset_name else orbit_type.upper()
    header_lines = [
        f"ORBIT DESIGN & TWO-BODY ANALYSIS — {title_label}",
        "=" * 62,
        "",
        "[ Mission Orbit Design Equations ]",
        "",
    ]

    if perigee_km is not None and apogee_km is not None:
        rp = R_E + min(perigee_km, apogee_km)
        ra = R_E + max(perigee_km, apogee_km)
        a = 0.5 * (rp + ra)
        e_val = (ra - rp) / (ra + rp)
        header_lines.append(
            f"  Apsidal Radii:       r_p = R_E + {min(perigee_km, apogee_km):.1f} = {rp:.2f} km,     "
            f"r_a = R_E + {max(perigee_km, apogee_km):.1f} = {ra:.2f} km"
        )
        header_lines.append("")
        header_lines.append(
            f"  From r_p & r_a:      a = (r_p + r_a) / 2 = {a:.3f} km,     "
            f"e = (r_a - r_p) / (r_a + r_p) = {e_val:.6f}"
        )
    else:
        e_val = float(e)
        if e_val >= 1.0:
            a = -(R_E + alt_km) / (e_val - 1.0)
            header_lines.append(
                f"  Hyperbolic Perigee:  a = -(R_E + h_p) / (e - 1)  =  {a:.3f} km"
            )
        elif e_val > 0:
            a = (R_E + alt_km) / (1.0 - e_val)
            header_lines.append(
                f"  From Perigee & e:    a = (R_E + h_p) / (1 - e)  =  ({R_E:.3f} + {alt_km:.1f}) / (1 - {e_val:.5f})  =  {a:.3f} km"
            )
        else:
            a = R_E + alt_km
            header_lines.append(
                f"  Circular Radius:     a = R_E + h  =  {R_E:.3f} + {alt_km:.1f}  =  {a:.3f} km"
            )

    inc = float(inc_deg)
    argp = float(argp_deg)

    if "SSO" in kind or "SUN" in kind:
        raan_dot_sso = 2.0 * math.pi / (365.2422 * 86400.0)
        inc = solve_sso_inclination(a, e_val)
        n = math.sqrt(MU / (a ** 3))
        p = a * (1.0 - e_val ** 2)
        cos_i = math.cos(math.radians(inc))
        note = f"Sun-Synchronous inclination solved from J2 nodal drift: i = {inc:.3f} deg"
        header_lines.append("")
        header_lines.append(f"  SSO Nodal Rate:      Omega_dot_SSO = 360 deg / 365.2422 days  =  {raan_dot_sso:.6e} rad/s  (0.9856 deg/day)")
        header_lines.append("")
        header_lines.append(f"  SSO Inclination:     cos(i) = -2 * Omega_dot_SSO * (p / R_E)^2 / (3 * J_2 * n)  =  {cos_i:.6f}")
        header_lines.append(f"                       i      = {inc:.4f} deg")

    elif kind == "GEO":
        a = (MU * (SIDEREAL_DAY / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
        e_val = 0.0
        inc = 0.0
        note = f"Geostationary orbit at {a - R_E:.1f} km altitude (T = 23h 56m 04s)"
        header_lines.append("")
        header_lines.append(f"  GEO Constraint:      T = T_sidereal = {SIDEREAL_DAY:.2f} s,   e = 0,   i = 0 deg")
        header_lines.append("")
        header_lines.append(f"  GEO Radius:          a = [ mu * (T_sid / (2*pi))^2 ]^(1/3)  =  {a:.3f} km   (h = {a - R_E:.2f} km)")

    elif kind == "GTO":
        rp = R_E + (perigee_km if perigee_km is not None else 250.0)
        ra = (MU * (SIDEREAL_DAY / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
        a = 0.5 * (rp + ra)
        e_val = (ra - rp) / (ra + rp)
        note = "Geosynchronous Transfer Orbit from LEO parking perigee to GEO altitude"
        header_lines.append("")
        header_lines.append(f"  GTO Transfer Apsides: r_p = {rp:.2f} km   ->   r_a (GEO) = {ra:.2f} km")
        header_lines.append("")
        header_lines.append(f"  GTO Shape:            a = (r_p + r_a) / 2 = {a:.3f} km,     e = {e_val:.6f}")

    elif "MOLNIYA" in kind:
        T_mol = 0.5 * SIDEREAL_DAY
        a = (MU * (T_mol / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
        rp = R_E + (perigee_km if perigee_km is not None else 500.0)
        e_val = 1.0 - rp / a
        inc = math.degrees(math.acos(1.0 / math.sqrt(5.0)))
        argp = 270.0
        note = "12-hour Molniya orbit at critical inclination 63.43 deg (zero apsidal drift)"
        header_lines.append("")
        header_lines.append(f"  Semi-Synchronous T:  T = T_sidereal / 2 = {T_mol:.2f} s   =>   a = {a:.3f} km,   e = {e_val:.6f}")
        header_lines.append("")
        header_lines.append(f"  Critical Inclination (dw/dt = 0):  4 - 5*sin^2(i) = 0   =>   i = {inc:.4f} deg,   omega = 270.0 deg")

    elif "POLAR" in kind:
        inc = 90.0
        note = "Polar orbit (i = 90 deg) for full global latitude coverage"
        header_lines.append("")
        header_lines.append("  Polar Coverage Constraint:   i = 90.0 deg")

    elif kind == "MEO":
        if alt_km < 2000.0 and perigee_km is None:
            a = R_E + 20180.0
        inc = inc_deg if inc_deg != 28.5 else 55.0
        note = "Medium Earth Orbit (navigation/GPS class)"
        header_lines.append("")
        header_lines.append(f"  MEO Navigation Class:        a = {a:.2f} km,   i = {inc:.2f} deg")

    if not allow_suborbital and a * (1.0 - e_val) <= R_E + 80.0:
        raise ValueError("Orbit perigee is below 80 km (intersects Earth/dense atmosphere).")

    res = two_body_properties(
        a, e_val, inc, raan_deg, argp, nu_deg, design_header="\n".join(header_lines)
    )
    res["orbit_type"] = preset_name if preset_name else orbit_type
    res["note"] = note
    return res


def rocket_fuel(burns_dv_km_s, mass_kg=1000.0, isp_s=320.0):
    """Tsiolkovsky Ideal Rocket Equation across sequential burns (Kluever Chapter 6 notation)."""
    ve = isp_s * G0
    m_curr = float(mass_kg)
    burn_fuel = []
    fuel_calcs = [
        "",
        "",
        "[ Propellant Budget — Ideal Rocket Equation (Tsiolkovsky) ]",
        "",
        f"  Effective Exhaust Velocity:  v_eff = g_0 * I_sp  =  {G0:.5f} * {isp_s:.1f}  =  {ve:.2f} m/s",
        "",
        f"  Initial Spacecraft Mass:     m_0   = {mass_kg:.2f} kg",
    ]

    for idx, dv in enumerate(burns_dv_km_s, start=1):
        dv_ms = abs(dv) * 1000.0
        m_next = m_curr * math.exp(-dv_ms / ve)
        dm = m_curr - m_next
        burn_fuel.append(dm)
        fuel_calcs.append("")
        fuel_calcs.append(
            f"  Burn {idx} Propellant:          m_p{idx} = m * [1 - exp(-Delta_v_{idx} / v_eff)]"
        )
        fuel_calcs.append(
            f"                                    = {m_curr:.2f} * [1 - exp(-{dv_ms:.2f} / {ve:.2f})]  =  {dm:.2f} kg   (m_after = {m_next:.2f} kg)"
        )
        m_curr = m_next

    total_dv = sum(abs(x) for x in burns_dv_km_s)
    total_fuel = float(mass_kg - m_curr)
    fuel_calcs.append("")
    fuel_calcs.append(
        f"  Total Propellant Required:   m_p_total = m_0 - m_f  =  {total_fuel:.2f} kg   ({100.0*total_fuel/mass_kg:.2f}% of initial wet mass)"
    )

    return {
        "total_dv_km_s": total_dv,
        "total_dv_m_s": total_dv * 1000.0,
        "initial_mass_kg": float(mass_kg),
        "final_mass_kg": m_curr,
        "fuel_mass_kg": total_fuel,
        "burn_fuel_kg": burn_fuel,
        "isp_s": float(isp_s),
        "fuel_steps_text": "\n".join(fuel_calcs),
    }


def calculate_maneuver(
    orb1,
    orb2,
    maneuver_type="Hohmann",
    mass_kg=1000.0,
    isp_s=320.0,
    rb_alt_km=60000.0,
    phase_deg=30.0,
):
    """Calculate Delta-V, fuel mass, transfer geometry, and spaced-out maneuver equations."""
    a1, e1, i1, o1, w1 = orb1["a_km"], orb1["e"], orb1["inc_deg"], orb1["raan_deg"], orb1["argp_deg"]
    a2, e2, i2, o2, w2 = orb2["a_km"], orb2["e"], orb2["inc_deg"], orb2["raan_deg"], orb2["argp_deg"]

    i1_r, o1_r = math.radians(i1), math.radians(o1)
    i2_r, o2_r = math.radians(i2), math.radians(o2)
    cos_di = math.cos(i1_r) * math.cos(i2_r) + math.sin(i1_r) * math.sin(i2_r) * math.cos(o2_r - o1_r)
    plane_angle = math.acos(np.clip(cos_di, -1.0, 1.0))
    plane_deg = math.degrees(plane_angle)

    mtype = maneuver_type.lower()
    r1 = a1 * (1.0 - e1)
    r2 = a2 * (1.0 + e2) if a2 >= a1 else a2 * (1.0 - e2)

    v1 = math.sqrt(MU * (2.0 / r1 - 1.0 / a1))
    v2 = math.sqrt(MU * (2.0 / r2 - 1.0 / a2))

    calcs = [
        f"IMPULSIVE ORBITAL MANEUVER ANALYSIS — {maneuver_type.upper()}",
        "=" * 62,
        "",
        "[ Initial & Target Orbit Conditions ]",
        "",
        f"  Initial Orbit (r_1): r_1 = {r1:.2f} km (h_1 = {r1 - R_E:.1f} km),     v_1 = sqrt(mu*(2/r_1 - 1/a_1)) = {v1:.4f} km/s",
        "",
        f"  Target Orbit  (r_2): r_2 = {r2:.2f} km (h_2 = {r2 - R_E:.1f} km),     v_2 = sqrt(mu*(2/r_2 - 1/a_2)) = {v2:.4f} km/s",
        "",
        f"  Plane Change Angle:  Delta_i = {plane_deg:.3f} deg",
    ]

    if "bi" in mtype:
        rb = R_E + max(rb_alt_km, (max(r1, r2) - R_E) * 1.5)
        at1 = 0.5 * (r1 + rb)
        et1 = (rb - r1) / (rb + r1)
        at2 = 0.5 * (r2 + rb)
        et2 = (rb - r2) / (rb + r2)

        vt1_p = math.sqrt(MU * (2.0 / r1 - 1.0 / at1))
        vt1_a = math.sqrt(MU * (2.0 / rb - 1.0 / at1))
        vt2_a = math.sqrt(MU * (2.0 / rb - 1.0 / at2))
        vt2_p = math.sqrt(MU * (2.0 / r2 - 1.0 / at2))

        dv1 = abs(vt1_p - v1)
        dv2 = math.sqrt(vt1_a ** 2 + vt2_a ** 2 - 2.0 * vt1_a * vt2_a * math.cos(plane_angle))
        dv3 = abs(v2 - vt2_p)
        tof = math.pi * (math.sqrt((at1 ** 3) / MU) + math.sqrt((at2 ** 3) / MU))

        b1_pos, _ = coe_to_rv(a1, e1, i1, o1, w1, 0.0)
        b2_pos, _ = coe_to_rv(at1, et1, i1, o1, w1, 180.0)
        b3_pos, _ = coe_to_rv(at2, et2, i2, o2, w1, 0.0)

        arc1 = get_orbit_points(at1, et1, i1, o1, w1, 120, 0.0, 180.0)
        arc2 = get_orbit_points(at2, et2, i2, o2, w1, 120, 180.0, 360.0)
        fuel = rocket_fuel([dv1, dv2, dv3], mass_kg, isp_s)

        calcs.extend([
            "",
            "",
            "[ Bi-Elliptic Three-Impulse Transfer Geometry & Delta-V ]",
            "",
            f"  Intermediate Apogee: r_b   = {rb:.2f} km   (h_b = {rb - R_E:.0f} km)",
            "",
            f"  Transfer Ellipse 1:  a_t1  = (r_1 + r_b) / 2 = {at1:.2f} km,     e_t1 = {et1:.5f}",
            "",
            f"  Transfer Ellipse 2:  a_t2  = (r_2 + r_b) / 2 = {at2:.2f} km,     e_t2 = {et2:.5f}",
            "",
            f"  Impulse 1 (at r_1):  Delta_v_1 = |v_t1p - v_1|  =  |{vt1_p:.4f} - {v1:.4f}|  =  {dv1:.4f} km/s  ({dv1*1000:.1f} m/s)",
            "",
            f"  Impulse 2 (at r_b):  Delta_v_2 = sqrt(v_t1a^2 + v_t2a^2 - 2*v_t1a*v_t2a*cos(Delta_i))",
            f"                                 = {dv2:.4f} km/s  ({dv2*1000:.1f} m/s)",
            "",
            f"  Impulse 3 (at r_2):  Delta_v_3 = |v_2 - v_t2p|  =  |{v2:.4f} - {vt2_p:.4f}|  =  {dv3:.4f} km/s  ({dv3*1000:.1f} m/s)",
            "",
            f"  Total Delta-V:       Delta_v_total = {(dv1+dv2+dv3):.4f} km/s  ({(dv1+dv2+dv3)*1000:.1f} m/s)",
            "",
            f"  Total Transfer Time: TOF = pi * (sqrt(a_t1^3 / mu) + sqrt(a_t2^3 / mu))  =  {tof/60.0:.2f} min  ({tof/3600.0:.2f} hr)",
            fuel["fuel_steps_text"],
        ])
        return {
            "type": "Bi-Elliptic Transfer (3-Burn)",
            "burns": [
                {"name": "Burn 1 (Perigee Departure)", "dv_km_s": dv1, "pos": b1_pos},
                {"name": "Burn 2 (High Apogee + Plane Change)", "dv_km_s": dv2, "pos": b2_pos},
                {"name": "Burn 3 (Target Insertion)", "dv_km_s": dv3, "pos": b3_pos},
            ],
            "at_km": at1,
            "et": et1,
            "tof_min": tof / 60.0,
            "plane_change_deg": plane_deg,
            "veff_m_s": isp_s * G0,
            "fuel": fuel,
            "transfer_arcs": [arc1, arc2],
            "steps_text": "\n".join(calcs),
        }

    if "phas" in mtype:
        T1 = 2.0 * math.pi * math.sqrt((a1 ** 3) / MU)
        dtheta = math.radians(phase_deg)
        T_phase = T1 - dtheta / math.sqrt(MU / (a1 ** 3))
        if T_phase <= 0:
            raise ValueError("Phase angle too large for 1 revolution.")
        a_phase = (MU * (T_phase / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
        v_phase = math.sqrt(MU * (2.0 / r1 - 1.0 / a_phase))
        dv1 = abs(v_phase - v1)
        dv2 = dv1
        e_phase = abs(r1 - a_phase) / a_phase
        w_phase = w1 if a_phase >= r1 else (w1 + 180.0) % 360.0
        b1_pos, _ = coe_to_rv(a1, e1, i1, o1, w1, 0.0)
        arc = get_orbit_points(a_phase, e_phase, i1, o1, w_phase, 180)
        fuel = rocket_fuel([dv1, dv2], mass_kg, isp_s)

        calcs.extend([
            "",
            "",
            "[ Coplanar Phasing Orbit Period & Impulse Speeds ]",
            "",
            f"  Target Period:       T_1      = {T1:.2f} s   ({T1/60.0:.2f} min),     Phase Angle = {phase_deg:.2f} deg",
            "",
            f"  Phasing Period:      T_phase  = T_1 - alpha / n_1  =  {T_phase:.2f} s   ({T_phase/60.0:.2f} min)",
            "",
            f"  Phasing Semi-Major:  a_phase  = [ mu * (T_phase / (2*pi))^2 ]^(1/3)  =  {a_phase:.3f} km   (e_phase = {e_phase:.5f})",
            "",
            f"  Phasing Burn Speed:  v_phase  = sqrt(mu * (2/r_1 - 1/a_phase))  =  {v_phase:.4f} km/s",
            "",
            f"  Impulses (1 & 2):    Delta_v_1 = Delta_v_2 = |v_phase - v_1|  =  {dv1:.4f} km/s  ({dv1*1000:.1f} m/s)",
            "",
            f"  Total Delta-V:       Delta_v_total = {(2.0*dv1):.4f} km/s  ({2000.0*dv1:.1f} m/s)",
            fuel["fuel_steps_text"],
        ])
        return {
            "type": f"Phasing Maneuver ({phase_deg:.1f} deg)",
            "burns": [
                {"name": "Burn 1 (Enter Phasing Orbit)", "dv_km_s": dv1, "pos": b1_pos},
                {"name": "Burn 2 (Return to Target Slot)", "dv_km_s": dv2, "pos": b1_pos},
            ],
            "at_km": a_phase,
            "et": e_phase,
            "tof_min": T_phase / 60.0,
            "plane_change_deg": 0.0,
            "veff_m_s": isp_s * G0,
            "fuel": fuel,
            "transfer_arcs": [arc],
            "steps_text": "\n".join(calcs),
        }

    if "plane" in mtype and abs(a1 - a2) < 1.0:
        dv1 = 2.0 * v1 * math.sin(0.5 * plane_angle)
        b1_pos, _ = coe_to_rv(a1, e1, i1, o1, w1, 0.0)
        fuel = rocket_fuel([dv1], mass_kg, isp_s)
        calcs.extend([
            "",
            "",
            "[ Pure Single-Impulse Orbital Plane Change ]",
            "",
            f"  Plane-Change Formula: Delta_v = 2 * v_1 * sin(Delta_i / 2)",
            "",
            f"  Impulse Magnitude:    Delta_v = 2 * {v1:.4f} * sin({plane_deg/2.0:.3f} deg)  =  {dv1:.4f} km/s  ({dv1*1000:.1f} m/s)",
            fuel["fuel_steps_text"],
        ])
        return {
            "type": f"Simple Plane Change ({plane_deg:.2f} deg)",
            "burns": [{"name": "Burn 1 (Nodal Plane Rotation)", "dv_km_s": dv1, "pos": b1_pos}],
            "at_km": a1,
            "et": e1,
            "tof_min": 0.0,
            "plane_change_deg": plane_deg,
            "veff_m_s": isp_s * G0,
            "fuel": fuel,
            "transfer_arcs": [],
            "steps_text": "\n".join(calcs),
        }

    # Default: Hohmann or Combined Plane-Change Transfer
    at = 0.5 * (r1 + r2)
    et = abs(r2 - r1) / (r1 + r2)
    vt1 = math.sqrt(MU * (2.0 / r1 - 1.0 / at))
    vt2 = math.sqrt(MU * (2.0 / r2 - 1.0 / at))
    tof = math.pi * math.sqrt((at ** 3) / MU)

    calcs.extend([
        "",
        "",
        "[ Transfer Ellipse & Impulse Delta-V Calculations ]",
        "",
        f"  Transfer Semi-Major: a_t   = (r_1 + r_2) / 2            =  {at:.3f} km",
        "",
        f"  Transfer Eccentr.:   e_t   = |r_2 - r_1| / (r_1 + r_2)  =  {et:.6f}",
        "",
        f"  Transfer Time:       TOF   = pi * sqrt(a_t^3 / mu)      =  {tof:.1f} s   ({tof/60.0:.2f} min)",
        "",
        f"  Transfer Velocities: v_t1  = {vt1:.4f} km/s   (at r_1),     v_t2 = {vt2:.4f} km/s   (at r_2)",
        "",
    ])

    if plane_angle > 1e-4 and ("comb" in mtype or "auto" in mtype):
        def cost(s):
            d1 = s * plane_angle
            d2 = (1.0 - s) * plane_angle
            b1 = math.sqrt(v1 ** 2 + vt1 ** 2 - 2.0 * v1 * vt1 * math.cos(d1))
            b2 = math.sqrt(vt2 ** 2 + v2 ** 2 - 2.0 * vt2 * v2 * math.cos(d2))
            return b1 + b2

        res_opt = minimize_scalar(cost, bounds=(0.0, 1.0), method="bounded")
        s = float(res_opt.x)
        di1_deg = math.degrees(s * plane_angle)
        di2_deg = math.degrees((1.0 - s) * plane_angle)
        dv1 = math.sqrt(v1 ** 2 + vt1 ** 2 - 2.0 * v1 * vt1 * math.cos(s * plane_angle))
        dv2 = math.sqrt(vt2 ** 2 + v2 ** 2 - 2.0 * vt2 * v2 * math.cos((1.0 - s) * plane_angle))
        inc_trans = i1 + s * (i2 - i1)
        label = f"Combined Transfer (Plane Split {di1_deg:.2f}° / {di2_deg:.2f}°)"

        calcs.extend([
            f"  Optimal Plane Split: Delta_i_1 = {di1_deg:.3f} deg (at Burn 1),     Delta_i_2 = {di2_deg:.3f} deg (at Burn 2)",
            "",
            f"  Impulse 1 (at r_1):  Delta_v_1 = sqrt(v_1^2 + v_t1^2 - 2*v_1*v_t1*cos(Delta_i_1))  =  {dv1:.4f} km/s  ({dv1*1000:.1f} m/s)",
            "",
            f"  Impulse 2 (at r_2):  Delta_v_2 = sqrt(v_t2^2 + v_2^2 - 2*v_t2*v_2*cos(Delta_i_2))  =  {dv2:.4f} km/s  ({dv2*1000:.1f} m/s)",
            "",
            f"  Total Delta-V:       Delta_v_total = {(dv1+dv2):.4f} km/s  ({(dv1+dv2)*1000:.1f} m/s)",
        ])
    else:
        dv1 = abs(vt1 - v1)
        dv2 = math.sqrt(vt2 ** 2 + v2 ** 2 - 2.0 * vt2 * v2 * math.cos(plane_angle))
        inc_trans = i1
        label = "Hohmann Transfer" if plane_angle < 1e-4 else "Hohmann + Apogee Plane Change"
        calcs.append(
            f"  Impulse 1 (at r_1):  Delta_v_1 = |v_t1 - v_1|  =  |{vt1:.4f} - {v1:.4f}|  =  {dv1:.4f} km/s  ({dv1*1000:.1f} m/s)"
        )
        calcs.append("")
        if plane_angle < 1e-4:
            calcs.append(
                f"  Impulse 2 (at r_2):  Delta_v_2 = |v_2 - v_t2|  =  |{v2:.4f} - {vt2:.4f}|  =  {dv2:.4f} km/s  ({dv2*1000:.1f} m/s)"
            )
        else:
            calcs.append(
                f"  Impulse 2 (at r_2):  Delta_v_2 = sqrt(v_t2^2 + v_2^2 - 2*v_t2*v_2*cos({plane_deg:.2f} deg))  =  {dv2:.4f} km/s  ({dv2*1000:.1f} m/s)"
            )
        calcs.append("")
        calcs.append(f"  Total Delta-V:       Delta_v_total = {(dv1+dv2):.4f} km/s  ({(dv1+dv2)*1000:.1f} m/s)")

    wt = w1 if r1 <= r2 else (w1 + 180.0) % 360.0
    nu_s = 0.0 if r1 <= r2 else 180.0
    b1_pos, _ = coe_to_rv(at, et, inc_trans, o1, wt, nu_s)
    b2_pos, _ = coe_to_rv(at, et, inc_trans, o1, wt, (nu_s + 180.0) % 360.0)
    arc = get_orbit_points(at, et, inc_trans, o1, wt, 140, nu_s, nu_s + 180.0)

    fuel = rocket_fuel([dv1, dv2], mass_kg, isp_s)
    calcs.append(fuel["fuel_steps_text"])

    return {
        "type": label,
        "burns": [
            {"name": "Burn 1 (Transfer Injection)", "dv_km_s": dv1, "pos": b1_pos},
            {"name": "Burn 2 (Target Circularization)", "dv_km_s": dv2, "pos": b2_pos},
        ],
        "at_km": at,
        "et": et,
        "tof_min": tof / 60.0,
        "plane_change_deg": plane_deg,
        "veff_m_s": isp_s * G0,
        "fuel": fuel,
        "transfer_arcs": [arc],
        "steps_text": "\n".join(calcs),
    }


def get_hyperbolic_nu_limit_deg(a, e, r_ref_km=None):
    """Compute a clean true-anomaly plotting bound (deg) for hyperbolic trajectories (e >= 1)
    so both Earth and the escape asymptotes remain well-proportioned.
    """
    p = abs(a * (1.0 - e ** 2))
    rp = abs(a * (1.0 - e))
    r_cap = max(4.5 * max(rp, R_E), 2.2 * (r_ref_km if r_ref_km else rp), 32000.0)
    cos_min = max(-0.94 / e, (p / r_cap - 1.0) / e)
    cos_min = max(-0.985 / e, min(0.85, cos_min))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_min))))


def get_orbit_points(a, e, inc_deg, raan_deg, argp_deg, n_points=180, nu_start=0.0, nu_end=360.0, r_ref_km=None):
    """Sample 3D ECI points (N, 3) along an elliptical or hyperbolic trajectory for plotting."""
    if e >= 1.0:
        if a > 0:
            a = -abs(a)
        limit = get_hyperbolic_nu_limit_deg(a, e, r_ref_km=r_ref_km)
        nu_start = -limit
        nu_end = limit

    p = a * (1.0 - e ** 2)
    Q = pqw_to_eci_matrix(math.radians(raan_deg), math.radians(inc_deg), math.radians(argp_deg))
    nus = np.linspace(math.radians(nu_start), math.radians(nu_end), n_points)
    r_mags = p / (1.0 + e * np.cos(nus))
    pqw = np.vstack([r_mags * np.cos(nus), r_mags * np.sin(nus), np.zeros_like(nus)])
    return (Q @ pqw).T
