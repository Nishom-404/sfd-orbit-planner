import math
import datetime
import numpy as np
from scipy.integrate import solve_ivp

from orbital_mechanics import (
    MU,
    R_E,
    J2,
    OMEGA_E,
    coe_to_rv,
    rv_to_coe,
    solve_kepler_equation,
    true_to_ecc_and_mean,
    pqw_to_eci_matrix,
)

MU_SUN = 132712440018.0   # Sun gravitational parameter (km^3 / s^2)
MU_MOON = 4902.800066     # Moon gravitational parameter (km^3 / s^2)
AU_KM = 149597870.7       # Astronomical Unit (km)
P_SRP = 4.56e-6           # Solar radiation pressure at 1 AU (N/m^2)

# Piecewise exponential atmosphere table: [base_alt_km, rho0_kg_m3, scale_height_km]
ATMOS_LAYERS = np.array([
    [0.0, 1.225, 7.249],
    [50.0, 1.057e-3, 8.382],
    [100.0, 5.297e-7, 5.877],
    [150.0, 2.070e-9, 22.523],
    [200.0, 2.789e-10, 37.105],
    [250.0, 7.248e-11, 45.546],
    [300.0, 2.418e-11, 53.628],
    [350.0, 9.518e-12, 53.298],
    [400.0, 3.725e-12, 58.515],
    [450.0, 1.585e-12, 60.828],
    [500.0, 6.967e-13, 63.822],
    [600.0, 1.454e-13, 71.835],
    [700.0, 3.614e-14, 88.667],
    [800.0, 1.170e-14, 124.64],
    [900.0, 5.245e-15, 181.05],
    [1000.0, 3.019e-15, 268.00],
])


def air_density(alt_km):
    """Exponential atmospheric density (kg/m^3) for scalar or array altitudes."""
    h = np.atleast_1d(np.asarray(alt_km, dtype=float))
    h_clip = np.maximum(0.0, h)
    idx = np.clip(np.searchsorted(ATMOS_LAYERS[:, 0], h_clip, side="right") - 1, 0, len(ATMOS_LAYERS) - 1)
    rho = ATMOS_LAYERS[idx, 1] * np.exp(-(h_clip - ATMOS_LAYERS[idx, 0]) / ATMOS_LAYERS[idx, 2])
    rho = np.where(h > 2000.0, 0.0, rho)
    return float(rho[0]) if np.ndim(alt_km) == 0 else rho


def julian_date_from_iso(epoch_str="2026-01-01T00:00:00"):
    dt = datetime.datetime.fromisoformat(epoch_str.replace("Z", ""))
    y, m, d = dt.year, dt.month, dt.day
    ut_hours = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    return (
        367 * y
        - int((7 * (y + int((m + 9) / 12))) / 4)
        + int((275 * m) / 9)
        + d
        + 1721013.5
        + ut_hours / 24.0
    )


def gmst_from_jd(jd):
    T_ut1 = (jd - 2451545.0) / 36525.0
    theta_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * (T_ut1 ** 2)
        - (T_ut1 ** 3) / 38710000.0
    )
    return math.radians(theta_deg % 360.0)


def precompute_sun_moon_tables(jd0, duration_days):
    """Vectorized precomputation of Sun and Moon ECI positions across the mission window
    for O(1) linear table lookup during ODE integration (zero online/astropy dependency).
    """
    max_d = max(float(duration_days), 1.0)
    n_grid = max(32, int(max_d * 8) + 6)  # 3-hour grid captures lunar motion smoothly
    d_grid = np.linspace(0.0, max_d + 1.0, n_grid)
    T = ((jd0 + d_grid) - 2451545.0) / 36525.0

    # Vectorized Sun ECI (Vallado Alg 29)
    lam_m = np.radians((280.460 + 36000.771 * T) % 360.0)
    M_sun = np.radians((357.5277233 + 35999.05034 * T) % 360.0)
    lam_ecl = lam_m + np.radians(1.914666471 * np.sin(M_sun) + 0.019994643 * np.sin(2.0 * M_sun))
    eps = np.radians(23.439291 - 0.0130042 * T)
    r_sun_km = (1.000140612 - 0.016708617 * np.cos(M_sun) - 0.000139589 * np.cos(2.0 * M_sun)) * AU_KM
    sun_table = np.stack([
        r_sun_km * np.cos(lam_ecl),
        r_sun_km * np.cos(eps) * np.sin(lam_ecl),
        r_sun_km * np.sin(eps) * np.sin(lam_ecl),
    ], axis=-1)

    # Vectorized Moon ECI (Vallado Alg 31)
    lam0 = 218.32 + 481267.8813 * T
    M_moon = np.radians((134.9 + 477198.85 * T) % 360.0)
    M_s2 = np.radians((357.5 + 35999.05 * T) % 360.0)
    D = np.radians((297.8 + 445267.11 * T) % 360.0)
    F = np.radians((93.3 + 483202.03 * T) % 360.0)

    ecl_lon = np.radians(
        lam0 + 6.29 * np.sin(M_moon) - 1.27 * np.sin(M_moon - 2.0 * D) + 0.66 * np.sin(2.0 * D)
        + 0.21 * np.sin(2.0 * M_moon) - 0.19 * np.sin(M_s2) - 0.11 * np.sin(2.0 * F)
    )
    ecl_lat = np.radians(
        5.13 * np.sin(F) + 0.28 * np.sin(M_moon + F) - 0.28 * np.sin(F - M_moon) - 0.17 * np.sin(F - 2.0 * D)
    )
    parallax = np.radians(
        0.9508 + 0.0518 * np.cos(M_moon) + 0.0095 * np.cos(M_moon - 2.0 * D)
        + 0.0078 * np.cos(2.0 * D) + 0.0028 * np.cos(2.0 * M_moon)
    )
    r_moon_km = R_E / np.sin(parallax)
    cb, sb = np.cos(ecl_lat), np.sin(ecl_lat)
    cl, sl = np.cos(ecl_lon), np.sin(ecl_lon)
    moon_table = r_moon_km[:, None] * np.stack([
        cb * cl,
        np.cos(eps) * cb * sl - np.sin(eps) * sb,
        np.sin(eps) * cb * sl + np.cos(eps) * sb,
    ], axis=-1)

    step_days = float(d_grid[1] - d_grid[0])
    return step_days, sun_table, moon_table


def _lookup_table(t_days, step_days, table):
    pos = max(0.0, t_days / step_days)
    idx = min(int(pos), len(table) - 2)
    frac = pos - idx
    return table[idx] * (1.0 - frac) + table[idx + 1] * frac


def _eci_series_to_latlon(r_series, t_sec, gmst0):
    """Convert an (N, 3) ECI trajectory array into sub-satellite (lat_deg, lon_deg) arrays."""
    th = gmst0 + OMEGA_E * t_sec
    ct, st = np.cos(th), np.sin(th)
    rx, ry, rz = r_series[:, 0], r_series[:, 1], r_series[:, 2]
    xe = ct * rx + st * ry
    ye = -st * rx + ct * ry
    rm = np.linalg.norm(r_series, axis=-1)
    lats = np.degrees(np.arcsin(np.clip(rz / np.maximum(1e-9, rm), -1.0, 1.0)))
    lons = np.degrees(np.arctan2(ye, xe))
    return lats, lons


def fast_analytical_ground_track(
    coe,
    n_orbits=None,
    n_points=1200,
    epoch_str="2026-01-01T00:00:00",
    return_meta=False,
):
    """High-resolution (<5 ms) J2-secular ground track generator using hybrid
    eccentric-anomaly + uniform-time sampling so both fast perigee passes (e -> 0.99)
    and slow super-synchronous apogee drifts render smoothly without jagged shortcuts
    or 30-day stripe clutter.
    """
    a, e = coe["a_km"], coe["e"]
    jd0 = julian_date_from_iso(epoch_str)
    gmst0 = gmst_from_jd(jd0)

    if e >= 1.0:
        r0, v0 = coe_to_rv(a, e, coe["inc_deg"], coe["raan_deg"], coe["argp_deg"], coe["nu_deg"])
        t_end = 6.0 * 3600.0
        t_ev = np.linspace(0.0, t_end, max(400, n_points))
        sol = solve_ivp(
            lambda _t, y: np.concatenate([y[3:], (-MU / (np.linalg.norm(y[:3]) ** 3)) * y[:3]]),
            (0.0, t_end),
            np.concatenate([r0, v0]),
            t_eval=t_ev,
            rtol=1e-8,
            atol=1e-9,
        )
        lats, lons = _eci_series_to_latlon(sol.y[:3, :].T, sol.t, gmst0)
        if return_meta:
            return lats, lons, "6.0-hr Hyperbolic Escape Track"
        return lats, lons

    inc = math.radians(coe["inc_deg"])
    raan0 = math.radians(coe["raan_deg"])
    argp0 = math.radians(coe["argp_deg"])
    E0, M0 = true_to_ecc_and_mean(math.radians(coe["nu_deg"]), e)

    n = math.sqrt(MU / (a ** 3))
    T = 2.0 * math.pi / n
    T_hr = T / 3600.0
    p = a * (1.0 - e ** 2)
    j2_fac = 1.5 * J2 * ((R_E / p) ** 2) * n
    raan_dot = -j2_fac * math.cos(inc)
    argp_dot = j2_fac * (2.0 - 2.5 * (math.sin(inc) ** 2))

    # Smart ground-track duration so multi-week cis-lunar orbits don't scribble 35 days of stripes
    if n_orbits is None:
        if T_hr <= 8.0:
            n_orbits = 2.5
            span_label = f"2.5 Orbits ({2.5 * T_hr:.1f} hr)"
        elif T_hr <= 30.0:
            n_orbits = 2.0
            span_label = f"2.0 Orbits ({2.0 * T_hr:.1f} hr)"
        elif T_hr <= 96.0:
            n_orbits = 1.0
            span_label = f"1.0 Orbit ({T_hr:.1f} hr Super-Synchronous)"
        elif e > 0.85:
            # Trans-lunar transfer ellipse: show the 0.5-orbit outbound Earth->Moon leg (~4.7 days)
            n_orbits = 0.5
            span_label = f"0.5 Orbit Outbound Transfer ({0.5 * T_hr / 24.0:.1f} days)"
        else:
            # Multi-week cis-lunar HEO (e.g. TESS 13.7 days): cap ground-track window to ~4.5 days
            n_orbits = min(1.0, (4.5 * 24.0) / T_hr)
            span_label = f"{n_orbits:.2f} Orbit ({n_orbits * T_hr / 24.0:.1f}-Day Cis-Lunar Drift)"
    else:
        span_label = f"{n_orbits:.1f} Orbits ({n_orbits * T_hr:.1f} hr)"

    t_total = n_orbits * T
    n_half = max(300, n_points // 2)

    # Combine uniform-in-E timestamps (dense at fast perigee!) + uniform-in-t timestamps (dense in Earth spin at apogee!)
    E_unwrapped = np.linspace(E0, E0 + 2.0 * math.pi * n_orbits, n_half)
    t_from_E = ((E_unwrapped - e * np.sin(E_unwrapped)) - (E0 - e * math.sin(E0))) / n
    t_from_E = np.clip(t_from_E, 0.0, t_total)
    t_uniform = np.linspace(0.0, t_total, n_half)
    ts = np.unique(np.concatenate([t_from_E, t_uniform]))

    # Vectorized Kepler solve across ts (10 Newton-Raphson vector steps -> <0.3 ms, exact even for e -> 0.995)
    M_arr = (M0 + n * ts) % (2.0 * math.pi)
    E_arr = np.where(e > 0.8, np.pi, M_arr + e * np.sin(M_arr))
    for _ in range(10):
        f_val = E_arr - e * np.sin(E_arr) - M_arr
        E_arr = E_arr - f_val / np.maximum(1e-8, 1.0 - e * np.cos(E_arr))

    nu_arr = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E_arr), np.sqrt(1.0 - e) * np.cos(0.5 * E_arr))
    r_m = p / (1.0 + e * np.cos(nu_arr))
    xp = r_m * np.cos(nu_arr)
    yp = r_m * np.sin(nu_arr)

    O_arr = raan0 + raan_dot * ts
    w_arr = argp0 + argp_dot * ts
    cO, sO = np.cos(O_arr), np.sin(O_arr)
    cw, sw = np.cos(w_arr), np.sin(w_arr)
    ci, si = math.cos(inc), math.sin(inc)

    rx = (cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp
    ry = (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp
    rz = (sw * si) * xp + (cw * si) * yp

    th = gmst0 + OMEGA_E * ts
    ct, st = np.cos(th), np.sin(th)
    xe = ct * rx + st * ry
    ye = -st * rx + ct * ry

    lats = np.degrees(np.arcsin(np.clip(rz / r_m, -1.0, 1.0)))
    lons = np.degrees(np.arctan2(ye, xe))

    if return_meta:
        return lats, lons, span_label
    return lats, lons


def simulate_moon_flight_path(coe, n_orbits=None, epoch_str="2026-01-01T00:00:00"):
    """Integrate Cowell's special perturbation ODE (d2r/dt2 = -mu*r/r^3 + a_Moon)
    to compare the spacecraft's flight path WITHOUT vs. WITH Moon's third-body gravity.
    Supports closed elliptical, suborbital, and hyperbolic escape trajectories.
    """
    a, e = coe["a_km"], coe["e"]
    inc_deg, raan_deg, argp_deg, nu_deg = coe["inc_deg"], coe["raan_deg"], coe["argp_deg"], coe["nu_deg"]
    is_hyp = e >= 1.0

    if is_hyp:
        n_orbits = 1.0
        T_orb = None
        t_end = 24.0 * 3600.0  # 24-hour escape flight window out toward cis-lunar space
    else:
        ra = a * (1.0 + e)
        if n_orbits is None:
            if ra > 180000.0:
                n_orbits = 1.0
            elif ra > 25000.0:
                n_orbits = 2.0
            else:
                n_orbits = 3.0
        n_rad_s = math.sqrt(MU / (a ** 3))
        T_orb = 2.0 * math.pi / n_rad_s
        t_end = float(n_orbits) * T_orb

    duration_days = max(1.0, t_end / 86400.0 + 1.0)

    jd0 = julian_date_from_iso(epoch_str)
    gmst0 = gmst_from_jd(jd0)
    step_days, _, moon_tbl = precompute_sun_moon_tables(jd0, duration_days)

    r0, v0 = coe_to_rv(a, e, inc_deg, raan_deg, argp_deg, nu_deg)
    y0 = np.concatenate([r0, v0])

    def cowell_rhs(t, y, include_moon=True):
        r = y[:3]
        rm = math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        acc = (-MU / (rm ** 3)) * r
        if include_moon:
            r_m = _lookup_table(t / 86400.0, step_days, moon_tbl)
            d = r_m - r
            dm = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            rm_e = math.sqrt(r_m[0] * r_m[0] + r_m[1] * r_m[1] + r_m[2] * r_m[2])
            acc = acc + MU_MOON * (d / max(1e-3, dm ** 3) - r_m / (rm_e ** 3))
        return np.array([y[3], y[4], y[5], acc[0], acc[1], acc[2]])

    def impact_event(_t, y):
        return np.linalg.norm(y[:3]) - R_E

    impact_event.terminal = True
    impact_event.direction = -1

    if is_hyp:
        t_eval = np.linspace(0.0, t_end, 420)
    else:
        E0_m, _ = true_to_ecc_and_mean(math.radians(nu_deg), e)
        E_unw = np.linspace(E0_m, E0_m + 2.0 * math.pi * n_orbits, 260)
        t_from_E = np.clip(((E_unw - e * np.sin(E_unw)) - (E0_m - e * np.sin(E0_m))) / n_rad_s, 0.0, t_end)
        t_eval = np.unique(np.concatenate([t_from_E, np.linspace(0.0, t_end, 260)]))

    sol_moon = solve_ivp(
        lambda t, y: cowell_rhs(t, y, True),
        (0.0, t_end),
        y0,
        method="DOP853",
        t_eval=t_eval,
        events=impact_event,
        rtol=1e-10,
        atol=1e-11,
    )

    t_arr = sol_moon.t
    r_moon_pert = sol_moon.y[:3, :].T
    v_moon_pert = sol_moon.y[3:, :].T

    Q = pqw_to_eci_matrix(math.radians(raan_deg), math.radians(inc_deg), math.radians(argp_deg))
    r_2body = np.zeros_like(r_moon_pert)
    v_2body = np.zeros_like(v_moon_pert)
    moon_eci_track = np.zeros_like(r_moon_pert)
    lunar_acc_mags_ms2 = np.zeros(len(t_arr))
    moon_dists_km = np.zeros(len(t_arr))

    if is_hyp:
        sol_2b = solve_ivp(
            lambda t, y: cowell_rhs(t, y, False),
            (0.0, float(t_arr[-1])),
            y0,
            method="DOP853",
            t_eval=t_arr,
            rtol=1e-10,
            atol=1e-11,
        )
        r_2body = sol_2b.y[:3, :].T
        v_2body = sol_2b.y[3:, :].T
    else:
        _, M0 = true_to_ecc_and_mean(math.radians(nu_deg), e)
        p = a * (1.0 - e ** 2)
        for k, tk_s in enumerate(t_arr):
            E_k, _ = solve_kepler_equation(M0 + n_rad_s * tk_s, e)
            nu_k = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * E_k), math.sqrt(1.0 - e) * math.cos(0.5 * E_k))
            rk = p / (1.0 + e * math.cos(nu_k))
            rpqw = np.array([rk * math.cos(nu_k), rk * math.sin(nu_k), 0.0])
            vpqw = math.sqrt(MU / p) * np.array([-math.sin(nu_k), e + math.cos(nu_k), 0.0])
            r_2body[k] = Q @ rpqw
            v_2body[k] = Q @ vpqw

    for k, tk_s in enumerate(t_arr):
        rm_vec = _lookup_table(tk_s / 86400.0, step_days, moon_tbl)
        moon_eci_track[k] = rm_vec
        d_sc = rm_vec - r_moon_pert[k]
        d_mag = float(np.linalg.norm(d_sc))
        moon_dists_km[k] = d_mag
        am_vec = MU_MOON * (d_sc / (d_mag ** 3) - rm_vec / (np.linalg.norm(rm_vec) ** 3))
        lunar_acc_mags_ms2[k] = float(np.linalg.norm(am_vec)) * 1000.0

    # Project 3D trajectories onto initial Perifocal (P, Q) basis for 2D orbital plane comparison
    pq_2body = (Q.T @ r_2body.T).T[:, :2]
    pq_moon_pert = (Q.T @ r_moon_pert.T).T[:, :2]
    moon_pq_track = (Q.T @ moon_eci_track.T).T[:, :2]

    # Deflection metrics
    pos_diff = np.linalg.norm(r_moon_pert - r_2body, axis=-1)
    max_defl_km = float(np.max(pos_diff))
    end_defl_km = float(pos_diff[-1])
    end_dv_ms = float(np.linalg.norm(v_moon_pert[-1] - v_2body[-1])) * 1000.0
    min_moon_dist_km = float(np.min(moon_dists_km))
    max_am_ms2 = float(np.max(lunar_acc_mags_ms2))

    # Osculating element change at end of flight
    end_coe = rv_to_coe(r_moon_pert[-1], v_moon_pert[-1])
    da_km = end_coe["a_km"] - a
    dhp_km = end_coe["perigee_alt_km"] - coe["perigee_alt_km"]
    dinc_deg = end_coe["inc_deg"] - inc_deg

    # Analytical lunar secular drift rates (Kluever Orbit Perturbations Slide 45, defined for closed orbits)
    if T_orb is not None:
        N_rev_day = 86400.0 / T_orb
        inc_rad = math.radians(inc_deg)
        raan_dot_m = (-0.00338 / N_rev_day) * math.cos(inc_rad)
        argp_dot_m = (0.00169 / N_rev_day) * (4.0 - 5.0 * (math.sin(inc_rad) ** 2))
    else:
        N_rev_day, raan_dot_m, argp_dot_m = 0.0, 0.0, 0.0

    # Ground tracks (unperturbed 2-body vs Moon-perturbed) + sub-lunar marker
    gt_lat_2b, gt_lon_2b = _eci_series_to_latlon(r_2body, t_arr, gmst0)
    gt_lat_mn, gt_lon_mn = _eci_series_to_latlon(r_moon_pert, t_arr, gmst0)
    sub_lat_m, sub_lon_m = _eci_series_to_latlon(moon_eci_track[:1], t_arr[:1], gmst0)

    rm0 = moon_eci_track[0]
    rm0_mag = float(np.linalg.norm(rm0))

    if max_defl_km >= 1.0:
        defl_str = f"{max_defl_km:,.3f} km   ({max_defl_km*1000.0:,.1f} m)"
    else:
        defl_str = f"{max_defl_km*1000.0:.2f} m   ({max_defl_km:.6f} km)"

    span_hdr = f"Escape Flight ({t_arr[-1]/3600.0:.1f} hr)" if is_hyp else f"{n_orbits:.1f} Revolutions | {t_arr[-1]/3600.0:.2f} hr"
    calcs = [
        "",
        "",
        f"[ Lunar Gravity Effect on Flight Path ({span_hdr}) ]",
        "",
        "  Cowell 3rd-Body ODE:       d^2r/dt^2 = -(mu / r^3) * r  +  a_Moon",
        "",
        "  Lunar Perturbation Term:   a_Moon = -mu_m * [ r_(m->sc) / r_(m->sc)^3  -  r_(m->E) / r_(m->E^3) ]",
        "",
        f"  Lunar Grav. Parameter:     mu_m   = {MU_MOON:.3f} km^3/s^2,     |r_(m->E)| = {rm0_mag:,.1f} km",
        "",
        f"  Closest Moon Distance:     min |r_(m->sc)| = {min_moon_dist_km:,.1f} km",
        "",
        f"  Peak Lunar Acceleration:   |a_Moon|_max    = {max_am_ms2:.4e} m/s^2",
    ]
    if T_orb is not None:
        calcs.extend([
            "",
            f"  Revolutions per Day:       N_rev = 86400 / T  =  {N_rev_day:.4f} rev/day",
            "",
            f"  Lunar Nodal Drift Rate:    Omega_dot_Moon = (-0.00338 / N_rev) * cos(i)          =  {raan_dot_m:+.6f} deg/day",
            "",
            f"  Lunar Apsidal Drift Rate:  omega_dot_Moon = (+0.00169 / N_rev) * (4 - 5*sin^2 i) =  {argp_dot_m:+.6f} deg/day",
        ])
    calcs.extend([
        "",
        f"  Max Flight-Path Shift:     Delta_r_max = max |r_Moon(t) - r_2Body(t)|  =  {defl_str}",
        "",
        f"  Final Velocity Perturb.:   Delta_v_end = |v_Moon(t_f) - v_2Body(t_f)|  =  {end_dv_ms:.4f} m/s",
        "",
        f"  Osculating Orbit Shift:    Delta_a = {da_km:+.4f} km,   Delta_h_p = {dhp_km:+.4f} km,   Delta_i = {dinc_deg:+.5f} deg",
    ])

    return {
        "t_sec": t_arr,
        "n_orbits": float(n_orbits),
        "r_2body": r_2body,
        "r_moon_pert": r_moon_pert,
        "pq_2body": pq_2body,
        "pq_moon_pert": pq_moon_pert,
        "moon_eci_track": moon_eci_track,
        "moon_pq_track": moon_pq_track,
        "gt_lat_2body": gt_lat_2b,
        "gt_lon_2body": gt_lon_2b,
        "gt_lat_moon": gt_lat_mn,
        "gt_lon_moon": gt_lon_mn,
        "sublunar_lat": float(sub_lat_m[0]),
        "sublunar_lon": float(sub_lon_m[0]),
        "max_deflection_km": max_defl_km,
        "end_deflection_km": end_defl_km,
        "end_dv_m_s": end_dv_ms,
        "min_moon_dist_km": min_moon_dist_km,
        "max_lunar_acc_ms2": max_am_ms2,
        "moon_calc_text": "\n".join(calcs),
    }


def perturbation_accel(r, v, t_days, step_days, sun_tbl, moon_tbl, params):
    """Calculate total perturbing acceleration (km/s^2) at position r and velocity v."""
    acc = np.zeros_like(r, dtype=float)

    if params["use_j2"]:
        x, y, z = r[..., 0], r[..., 1], r[..., 2]
        r_mag = np.linalg.norm(r, axis=-1)
        zr2 = (z / r_mag) ** 2
        f_j2 = -1.5 * J2 * MU * (R_E ** 2) / (r_mag ** 5)
        acc = acc + np.stack([
            f_j2 * x * (1.0 - 5.0 * zr2),
            f_j2 * y * (1.0 - 5.0 * zr2),
            f_j2 * z * (3.0 - 5.0 * zr2),
        ], axis=-1)

    if params["use_drag"]:
        r_mag = np.linalg.norm(r, axis=-1)
        rho = air_density(r_mag - R_E)
        v_atm = np.stack([-OMEGA_E * r[..., 1], OMEGA_E * r[..., 0], np.zeros_like(r[..., 2])], axis=-1)
        v_rel = v - v_atm
        v_rel_mag = np.linalg.norm(v_rel, axis=-1)
        b_coeff = params["cd"] * params["area_m2"] / params["mass_kg"]
        acc = acc + (-500.0 * rho * b_coeff * v_rel_mag)[..., np.newaxis] * v_rel

    if params["use_sun"] or params["use_srp"]:
        r_sun = _lookup_table(t_days, step_days, sun_tbl)
        if params["use_sun"]:
            s_sun = r_sun - r
            acc = acc + MU_SUN * (
                s_sun / (np.linalg.norm(s_sun, axis=-1, keepdims=True) ** 3)
                - r_sun / (np.linalg.norm(r_sun) ** 3)
            )
        if params["use_srp"]:
            u_sun = r_sun / np.linalg.norm(r_sun)
            proj = np.sum(r * u_sun, axis=-1)
            perp = np.linalg.norm(r - proj[..., np.newaxis] * u_sun, axis=-1)
            in_sunlight = np.where((proj < 0.0) & (perp < R_E), 0.0, 1.0)

            d_vec = r - r_sun
            d_mag = np.linalg.norm(d_vec, axis=-1, keepdims=True)
            a_srp_mag = (
                in_sunlight[..., np.newaxis]
                * (P_SRP / 1000.0)
                * ((AU_KM / d_mag) ** 2)
                * (params["cr"] * params["area_m2"] / params["mass_kg"])
            )
            acc = acc + a_srp_mag * (d_vec / d_mag)

    if params["use_moon"]:
        r_moon = _lookup_table(t_days, step_days, moon_tbl)
        s_moon = r_moon - r
        acc = acc + MU_MOON * (
            s_moon / (np.linalg.norm(s_moon, axis=-1, keepdims=True) ** 3)
            - r_moon / (np.linalg.norm(r_moon) ** 3)
        )

    return acc


def propagate_long_term(
    coe,
    duration_days=365.0,
    epoch_str="2026-01-01T00:00:00",
    use_j2=True,
    use_drag=True,
    use_sun=True,
    use_moon=True,
    use_srp=True,
    mass_kg=500.0,
    cd=2.2,
    area_m2=4.0,
    cr=1.4,
):
    """Propagate orbital evolution over long mission durations (30 days to 2 years)
    and return time-series arrays + cleanly spaced perturbation calculations.
    """
    if coe["e"] >= 1.0:
        raise ValueError(
            "Active flight path is a hyperbolic escape trajectory (e >= 1). "
            "Reduce speed v below escape speed (e < 1) to run multi-month closed-orbit propagation."
        )
    duration_s = float(duration_days) * 86400.0
    jd0 = julian_date_from_iso(epoch_str)
    step_days, sun_tbl, moon_tbl = precompute_sun_moon_tables(jd0, duration_days)

    params = {
        "use_j2": use_j2,
        "use_drag": use_drag,
        "use_sun": use_sun,
        "use_moon": use_moon,
        "use_srp": use_srp,
        "mass_kg": float(mass_kg),
        "cd": float(cd),
        "area_m2": float(area_m2),
        "cr": float(cr),
    }

    gt_lats, gt_lons, gt_span_label = fast_analytical_ground_track(
        coe, n_orbits=None, n_points=1200, epoch_str=epoch_str, return_meta=True
    )

    a0, e0 = coe["a_km"], coe["e"]
    i0 = math.radians(coe["inc_deg"])
    o0 = math.radians(coe["raan_deg"])
    w0 = math.radians(coe["argp_deg"])
    p0 = a0 * (1.0 - e0 ** 2)
    n0 = math.sqrt(MU / (a0 ** 3))

    r_ep, v_ep = coe_to_rv(a0, e0, coe["inc_deg"], coe["raan_deg"], coe["argp_deg"], coe["nu_deg"])
    rho_ep = air_density(np.linalg.norm(r_ep) - R_E)

    def single_acc(flag_key):
        p_tmp = {k: False for k in ("use_j2", "use_drag", "use_sun", "use_moon", "use_srp")}
        p_tmp.update({"mass_kg": float(mass_kg), "cd": float(cd), "area_m2": float(area_m2), "cr": float(cr)})
        p_tmp[flag_key] = True
        return float(np.linalg.norm(perturbation_accel(r_ep, v_ep, 0.0, step_days, sun_tbl, moon_tbl, p_tmp))) * 1000.0

    a_j2_ms2 = single_acc("use_j2") if use_j2 else 0.0
    a_drag_ms2 = single_acc("use_drag") if use_drag else 0.0
    a_sun_ms2 = single_acc("use_sun") if use_sun else 0.0
    a_moon_ms2 = single_acc("use_moon") if use_moon else 0.0
    a_srp_ms2 = single_acc("use_srp") if use_srp else 0.0

    y0 = np.array([
        p0,
        e0 * math.cos(o0 + w0),
        e0 * math.sin(o0 + w0),
        math.tan(0.5 * i0) * math.cos(o0),
        math.tan(0.5 * i0) * math.sin(o0),
    ])

    N_pts = 24
    L_grid = np.linspace(0.0, 2.0 * math.pi, N_pts, endpoint=False)
    cosL = np.cos(L_grid)
    sinL = np.sin(L_grid)

    def gauss_averaged_rhs(t, y):
        p, f, g, h, k = y
        if p <= R_E:
            return np.zeros(5)

        e2 = min(0.999, f * f + g * g)
        a_curr = p / (1.0 - e2)
        s2 = 1.0 + h * h + k * k
        alpha2 = h * h - k * k
        w = 1.0 + f * cosL + g * sinL
        r_mag = p / w

        rx = (r_mag / s2) * (cosL + alpha2 * cosL + 2.0 * h * k * sinL)
        ry = (r_mag / s2) * (sinL - alpha2 * sinL + 2.0 * h * k * cosL)
        rz = (2.0 * r_mag / s2) * (h * sinL - k * cosL)
        r_pts = np.stack([rx, ry, rz], axis=-1)

        v_fac = -(1.0 / s2) * math.sqrt(MU / p)
        vx = v_fac * ((sinL + g) * (1.0 + alpha2) - 2.0 * h * k * (cosL + f))
        vy = v_fac * (-(cosL + f) * (1.0 - alpha2) + 2.0 * h * k * (sinL + g))
        vz = -2.0 * v_fac * (h * (cosL + f) + k * (sinL + g))
        v_pts = np.stack([vx, vy, vz], axis=-1)

        ir = r_pts / r_mag[:, np.newaxis]
        h_vec = np.cross(r_pts, v_pts)
        ih = h_vec / np.linalg.norm(h_vec, axis=-1, keepdims=True)
        it = np.cross(ih, ir)

        a_pert = perturbation_accel(r_pts, v_pts, t / 86400.0, step_days, sun_tbl, moon_tbl, params)
        ar = np.sum(a_pert * ir, axis=-1)
        at = np.sum(a_pert * it, axis=-1)
        ah = np.sum(a_pert * ih, axis=-1)

        c = math.sqrt(p / MU)
        hk_term = h * sinL - k * cosL
        dp = c * (2.0 * p / w) * at
        df = c * (ar * sinL + (((w + 1.0) * cosL + f) / w) * at - (g * hk_term / w) * ah)
        dg = c * (-ar * cosL + (((w + 1.0) * sinL + g) / w) * at + (f * hk_term / w) * ah)
        dh = c * (s2 * cosL / (2.0 * w)) * ah
        dk = c * (s2 * sinL / (2.0 * w)) * ah

        T_orb = 2.0 * math.pi * math.sqrt((a_curr ** 3) / MU)
        weights = ((r_mag ** 2) / math.sqrt(MU * p)) * ((2.0 * math.pi / N_pts) / T_orb)
        return np.array([
            np.sum(dp * weights),
            np.sum(df * weights),
            np.sum(dg * weights),
            np.sum(dh * weights),
            np.sum(dk * weights),
        ])

    def deorbit_event(t, y):
        e_curr = min(0.999, math.hypot(y[1], y[2]))
        rp_curr = y[0] / (1.0 + e_curr)
        return rp_curr - (R_E + 100.0)

    deorbit_event.terminal = True
    deorbit_event.direction = -1

    n_out = min(260, max(80, int(duration_days) + 1))
    t_eval = np.linspace(0.0, duration_s, n_out)
    max_step = max(3600.0, min(5.0 * 86400.0, duration_s / 60.0))

    sol = solve_ivp(
        gauss_averaged_rhs,
        (0.0, duration_s),
        y0,
        t_eval=t_eval,
        events=deorbit_event,
        max_step=max_step,
        rtol=1e-6,
        atol=1e-8,
    )

    deorbited = sol.status == 1
    times_days = sol.t / 86400.0
    a_hist, e_hist, inc_hist, raan_hist, argp_hist, hp_hist, ha_hist = [], [], [], [], [], [], []

    for col in range(sol.y.shape[1]):
        p, f, g, h, k = sol.y[:, col]
        e_c = min(0.9999, math.hypot(f, g))
        a_c = p / (1.0 - e_c ** 2)
        tan_hi = math.hypot(h, k)
        inc_c = math.degrees(2.0 * math.atan(tan_hi))
        raan_c = math.degrees(math.atan2(k, h)) % 360.0 if tan_hi > 1e-9 else 0.0
        varpi_c = math.degrees(math.atan2(g, f)) % 360.0 if e_c > 1e-8 else raan_c
        argp_c = (varpi_c - raan_c) % 360.0

        a_hist.append(a_c)
        e_hist.append(e_c)
        inc_hist.append(inc_c)
        raan_hist.append(raan_c)
        argp_hist.append(argp_c)
        hp_hist.append(a_c * (1.0 - e_c) - R_E)
        ha_hist.append(a_c * (1.0 + e_c) - R_E)

    # Analytical J2 & Lunar/Solar secular drift rates (Kluever Orbit Perturbations Slides 26 & 45)
    j2_k = 1.5 * J2 * ((R_E / p0) ** 2) * n0
    raan_dot_deg_d = math.degrees(-j2_k * math.cos(i0)) * 86400.0
    argp_dot_deg_d = math.degrees(j2_k * (2.0 - 2.5 * (math.sin(i0) ** 2))) * 86400.0

    T0 = 2.0 * math.pi / n0
    N_rev = 86400.0 / T0
    raan_dot_moon = (-0.00338 / N_rev) * math.cos(i0)
    argp_dot_moon = (0.00169 / N_rev) * (4.0 - 5.0 * (math.sin(i0) ** 2))
    cb_ballistic = mass_kg / max(1e-9, cd * area_m2)

    calcs = [
        f"ORBITAL PERTURBATIONS & LONG-TERM PROPAGATION ({times_days[-1]:.1f} DAYS)",
        "=" * 64,
        "",
        "[ Analytical J2 & Lunar Third-Body Secular Drift Rates ]",
        "",
        f"  J2 Nodal Rate:         Omega_dot_J2   = -(3/2)*J2*(R_E/p)^2 * n * cos(i)         =  {raan_dot_deg_d:+.4f} deg/day",
        "",
        f"  J2 Apsidal Rate:       omega_dot_J2   = +(3/4)*J2*(R_E/p)^2 * n * (4 - 5*sin^2i) =  {argp_dot_deg_d:+.4f} deg/day",
        "",
        f"  Lunar Nodal Rate:      Omega_dot_Moon = (-0.00338 / N_rev) * cos(i)              =  {raan_dot_moon:+.6f} deg/day",
        "",
        f"  Lunar Apsidal Rate:    omega_dot_Moon = (+0.00169 / N_rev) * (4 - 5*sin^2i)      =  {argp_dot_moon:+.6f} deg/day",
        "",
        "",
        "[ Epoch Perturbing Acceleration Breakdown ]",
        "",
        f"  Atmospheric Density:   rho(h = {np.linalg.norm(r_ep)-R_E:.1f} km)  =  {rho_ep:.3e} kg/m^3",
        "",
        f"  Ballistic Coefficient: C_B = m / (S * C_D)  =  {mass_kg:.1f} / ({area_m2:.2f} * {cd:.2f})  =  {cb_ballistic:.2f} kg/m^2",
        "",
        f"  Earth Oblateness:      |a_J2|   =  {a_j2_ms2:.3e} m/s^2     [{'ACTIVE' if use_j2 else 'OFF'}]",
        "",
        f"  Atmospheric Drag:      |a_drag| =  {a_drag_ms2:.3e} m/s^2     [{'ACTIVE' if use_drag else 'OFF'}]",
        "",
        f"  Lunar 3rd-Body:        |a_Moon| =  {a_moon_ms2:.3e} m/s^2     [{'ACTIVE' if use_moon else 'OFF'}]",
        "",
        f"  Solar 3rd-Body:        |a_Sun|  =  {a_sun_ms2:.3e} m/s^2     [{'ACTIVE' if use_sun else 'OFF'}]",
        "",
        f"  Solar Radiation (SRP): |a_SRP|  =  {a_srp_ms2:.3e} m/s^2     [{'ACTIVE' if use_srp else 'OFF'}]",
        "",
        "",
        "[ Gauss Variational Propagation Summary ]",
        "",
        f"  ODE Integration:       RK45 Steps = {sol.nfev} evaluations,     Span = 0.0 -> {times_days[-1]:.2f} days",
        "",
        f"  Re-Entry Status:       {'RE-ENTERED (< 100 km altitude!)' if deorbited else 'Orbit Remains Stable (> 100 km)'}",
        "",
        f"  Semi-Major Axis (a):   {a_hist[0]:.3f}  ->  {a_hist[-1]:.3f} km     (Delta_a = {a_hist[-1]-a_hist[0]:+.3f} km)",
        "",
        f"  Perigee Altitude:      {hp_hist[0]:.2f}  ->  {hp_hist[-1]:.2f} km     (Delta_h_p = {hp_hist[-1]-hp_hist[0]:+.3f} km)",
        "",
        f"  Apogee Altitude:       {ha_hist[0]:.2f}  ->  {ha_hist[-1]:.2f} km     (Delta_h_a = {ha_hist[-1]-ha_hist[0]:+.3f} km)",
        "",
        f"  Eccentricity (e):      {e_hist[0]:.6f}  ->  {e_hist[-1]:.6f}",
        "",
        f"  Inclination (i):       {inc_hist[0]:.4f}  ->  {inc_hist[-1]:.4f} deg",
        "",
        f"  Final Node & Perigee:  Omega_f = {raan_hist[-1]:.2f} deg,     omega_f = {argp_hist[-1]:.2f} deg",
    ]

    return {
        "time_days": times_days,
        "a_km": np.array(a_hist),
        "e": np.array(e_hist),
        "inc_deg": np.array(inc_hist),
        "raan_deg": np.array(raan_hist),
        "argp_deg": np.array(argp_hist),
        "perigee_alt_km": np.array(hp_hist),
        "apogee_alt_km": np.array(ha_hist),
        "deorbited": deorbited,
        "final_day": float(times_days[-1]),
        "ground_track_lat": gt_lats,
        "ground_track_lon": gt_lons,
        "ground_track_label": gt_span_label,
        "ballistic_cb": cb_ballistic,
        "raan_dot_j2_deg_d": raan_dot_deg_d,
        "argp_dot_j2_deg_d": argp_dot_deg_d,
        "raan_dot_moon_deg_d": raan_dot_moon,
        "argp_dot_moon_deg_d": argp_dot_moon,
        "accels_ms2": {
            "J2": a_j2_ms2,
            "Drag": a_drag_ms2,
            "Moon": a_moon_ms2,
            "Sun": a_sun_ms2,
            "SRP": a_srp_ms2,
        },
        "steps_text": "\n".join(calcs),
    }
