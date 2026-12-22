import base64
import datetime
import html
import io
import math
import re
from pathlib import Path

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.mathtext import MathTextParser

from orbital_mechanics import G0, MU, R_E, pqw_to_eci_matrix, solve_kepler_equation, true_to_ecc_and_mean


TAB_REPORT_TITLES = {
    "tab1": "Flight Path & Two-Body Coupling Analysis Report",
    "tab2": "Orbit Determination & 3D Reconstruction Report",
    "tab3": "Time of Flight & Kepler Equation Analysis Report",
    "tab4": "Impulsive Orbital Maneuvers & Propellant Report",
    "tab5": "Orbital Perturbations & Long-Term Propagation Report",
    "all": "Complete Spacecraft Orbit Design & Mission Analysis Report",
}

_MATH_VALIDATOR = MathTextParser("path")


def _orbit_calc_with_moon(session):
    orb = session["orbit"]
    base_txt = orb.get("steps_text", "")
    moon_eff = session.get("moon_effect")
    if moon_eff:
        return base_txt + moon_eff.get("moon_calc_text", "")
    return base_txt


def _include_tab(scope, tab_key, has_data=True):
    if scope == tab_key:
        return has_data
    if scope == "all":
        return has_data
    return False


def _latex_escape(text):
    """Escape plain text for safe LaTeX compilation."""
    s = str(text)
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _latex_escape_preserving_math(text):
    """Escape plain prose segments for LaTeX while keeping paired $...$ inline math intact."""
    parts = re.split(r"(\$[^$]+\$)", str(text))
    out = []
    for part in parts:
        if len(part) >= 2 and part.startswith("$") and part.endswith("$"):
            out.append(part)
        elif part:
            out.append(_latex_escape(part))
    return "".join(out)


def _normalize_mathtext_tokens(text):
    s = str(text).replace(r"\text{", r"\mathrm{").replace(r"\;", r"\ ")
    s = s.replace("^\\top", "^T")
    s = re.sub(r"\\bmod(?![a-zA-Z])", r"\\ \\mathrm{mod}\\ ", s)
    s = re.sub(r"\\to(?![a-zA-Z])", r"\\rightarrow", s)
    return s


def _safe_inline_mathtext(text):
    """Validate mixed text + $...$ mathtext strings for Matplotlib PDF rendering."""
    s = str(text)
    if "$" not in s:
        return s
    s_norm = _normalize_mathtext_tokens(s)
    try:
        _MATH_VALIDATOR.parse(s_norm, dpi=72)
        return s_norm
    except Exception:
        plain = re.sub(r"\\[a-zA-Z]+", "", s_norm).replace("$", "").replace("{", "").replace("}", "")
        return plain


def _prettify_coupled_tex(raw_text):
    """Convert raw coupled-impact summary identifiers & arrows into clean LaTeX math strings."""
    s = str(raw_text)
    replacements = [
        ("Perigee Alt h_p (km)", r"Perigee Alt $h_p\ (\mathrm{km})$"),
        ("Apogee Alt h_a (km)", r"Apogee Alt $h_a\ (\mathrm{km})$"),
        ("Final Perigee h_p (km)", r"Final Perigee $h_p\ (\mathrm{km})$"),
        ("RAAN Omega (deg)", r"RAAN $\Omega\ (^\circ)$"),
        ("Final RAAN Omega_f (deg)", r"Final RAAN $\Omega_f\ (^\circ)$"),
        ("Arg Perigee omega (deg)", r"Arg. Perigee $\omega\ (^\circ)$"),
        ("True Anomaly theta (deg)", r"True Anomaly $\theta\ (^\circ)$"),
        ("True Anomaly nu (deg)", r"True Anomaly $\theta\ (^\circ)$"),
        ("Flight Angle gamma (deg)", r"Flight Angle $\gamma\ (^\circ)$"),
        ("Inclination i (deg)", r"Inclination $i\ (^\circ)$"),
        ("Eccentricity e", r"Eccentricity $e$"),
        ("Semi-Major a (km)", r"Semi-Major $a\ (\mathrm{km})$"),
        ("Period T (min)", r"Period $T\ (\mathrm{min})$"),
        ("Radius r (km)", r"Radius $r\ (\mathrm{km})$"),
        ("Current Alt h (km)", r"Altitude $h\ (\mathrm{km})$"),
        ("Speed v (km/s)", r"Speed $v\ (\mathrm{km/s})$"),
        ("Radius |r| (km)", r"Radius $|\mathbf{r}|\ (\mathrm{km})$"),
        ("Speed |v| (km/s)", r"Speed $|\mathbf{v}|\ (\mathrm{km/s})$"),
        ("Specific Energy xi", r"Specific Energy $\xi$"),
        ("Final nu2 (deg)", r"Final $\theta_2\ (^\circ)$"),
        ("Time of Flight (min)", r"Time of Flight $\Delta t\ (\mathrm{min})$"),
        ("Elapsed TOF dt (min)", r"Time of Flight $\Delta t\ (\mathrm{min})$"),
        ("Revolutions (k)", r"Revolutions $k$"),
        ("Total Delta_v (m/s)", r"Total $\Delta v\ (\mathrm{m/s})$"),
        ("Transfer TOF (min)", r"Transfer $\mathrm{TOF}\ (\mathrm{min})$"),
        ("Propellant m_p (kg)", r"Propellant $m_p\ (\mathrm{kg})$"),
        ("Plane Change (deg)", r"Plane Change $\Delta i\ (^\circ)$"),
        ("Burn 1 dv1 (m/s)", r"Burn 1 $\Delta v_1\ (\mathrm{m/s})$"),
        ("Burn 2 dv2 (m/s)", r"Burn 2 $\Delta v_2\ (\mathrm{m/s})$"),
        ("Ballistic C_B (kg/m^2)", r"Ballistic $C_B\ (\mathrm{kg/m^2})$"),
        ("Drag Accel |a_drag| (m/s^2)", r"Drag Accel $|\mathbf{a}_{\mathrm{drag}}|\ (\mathrm{m/s^2})$"),
        ("J2 Nodal Rate (deg/day)", r"$J_2$ Nodal Rate $\dot{\Omega}_{J_2}\ (^\circ/\mathrm{d})$"),
        ("J2 Apsidal Rate (deg/day)", r"$J_2$ Apsidal Rate $\dot{\omega}_{J_2}\ (^\circ/\mathrm{d})$"),
        ("Lunar Nodal Rate (deg/day)", r"Lunar Nodal $\dot{\Omega}_{\mathrm{Moon}}\ (^\circ/\mathrm{d})$"),
        ("SMA Decay Delta_a (km)", r"SMA Decay $\Delta a\ (\mathrm{km})$"),
        ("inc_deg", r"$i$"),
        ("raan_deg", r"$\Omega$"),
        ("argp_deg", r"$\omega$"),
        ("nu_deg", r"$\theta$"),
        ("perigee_alt_km", r"$h_p$"),
        ("apogee_alt_km", r"$h_a$"),
        ("flight_path_angle_deg", r"$\gamma$"),
        ("-->", r"$\rightarrow$"),
        ("Delta =", r"$\Delta =$"),
        ("Radius r", r"Radius $r$"),
        ("Current Alt h", r"Altitude $h$"),
        ("Speed v", r"Speed $v$"),
        ("Flight Angle gamma", r"Flight Angle $\gamma$"),
        ("Inclination i", r"Inclination $i$"),
        ("RAAN Omega", r"RAAN $\Omega$"),
        ("Arg Perigee omega", r"Arg. Perigee $\omega$"),
        ("True Anomaly theta", r"True Anomaly $\theta$"),
        ("Semi-Major a", r"Semi-Major $a$"),
        ("Eccentricity e", r"Eccentricity $e$"),
        ("Perigee Alt h_p", r"Perigee Alt $h_p$"),
        ("Apogee Alt h_a", r"Apogee Alt $h_a$"),
        ("Period T", r"Period $T$"),
        ("(deg)", r"$(^\circ)$"),
        ("km^2/s^2", r"$\mathrm{km^2/s^2}$"),
        ("m/s^2", r"$\mathrm{m/s^2}$"),
        ("kg/m^2", r"$\mathrm{kg/m^2}$"),
    ]
    for old, new in replacements:
        if old in s:
            s = s.replace(old, new)
    return s


def _fmt_vec_math(vec, decimals=3):
    fmt = f"{{:.{decimals}f}}"
    return f"[{fmt.format(vec[0])},\\; {fmt.format(vec[1])},\\; {fmt.format(vec[2])}]^\\top"


def _parse_coupled_impact(steps_text):
    """Extract Coupled Parameter Impact driver & changed rows from steps_text if present."""
    if "[ Coupled Parameter Impact:" not in steps_text:
        return None
    driver = ""
    rows = []
    const_line = ""
    in_block = False
    for line in steps_text.splitlines():
        st = line.strip()
        if st.startswith("[ Coupled Parameter Impact:"):
            in_block = True
            continue
        if in_block and st.startswith("[") and st.endswith("]"):
            break
        if not in_block or not st:
            continue
        if st.startswith("Driver Change:") or st.startswith("Modified Input:"):
            driver = st.split(":", 1)[1].strip()
        elif st.startswith("* ") and "[CHANGED]" in st:
            body = st[2:].replace("[CHANGED]", "").strip()
            if ":" in body:
                name_part, val_part = body.split(":", 1)
                rows.append((name_part.strip(), val_part.strip()))
        elif st.startswith("Stayed Constant:"):
            const_line = st.split(":", 1)[1].strip()
    if not driver and not rows:
        return None
    return {"driver": driver, "rows": rows, "constant": const_line}


def _append_coupled_blocks(blocks, steps_text):
    imp = _parse_coupled_impact(steps_text)
    if not imp:
        return
    blocks.append({"type": "subsection", "title": "Coupled Parameter Impact Analysis"})
    if imp["driver"]:
        blocks.append({"type": "text", "text": f"Modified Driver: {_prettify_coupled_tex(imp['driver'])}"})
    if imp["rows"]:
        pretty_rows = [(_prettify_coupled_tex(k), _prettify_coupled_tex(v)) for k, v in imp["rows"]]
        blocks.append({
            "type": "table",
            "headers": ["Coupled Quantity", "Transition & Delta"],
            "rows": pretty_rows,
        })
    if imp["constant"]:
        blocks.append({"type": "text", "text": f"Invariants (Stayed Constant): {_prettify_coupled_tex(imp['constant'])}"})


def _build_solution_blocks(session, scope="tab1"):
    """Build structured mathematical solution blocks shared by LaTeX source, PDF typesetter, and HTML report."""
    blocks = []

    # ------------------------------------------------------------------
    # TAB 1: FLIGHT PATH & TWO-BODY MECHANICS
    # ------------------------------------------------------------------
    if _include_tab(scope, "tab1", session.get("orbit") is not None):
        orb = session["orbit"]
        moon_eff = session.get("moon_effect")
        a = orb["a_km"]
        e = orb["e"]
        p = orb["p_km"]
        inc_d = orb["inc_deg"]
        raan_d = orb["raan_deg"]
        argp_d = orb["argp_deg"]
        nu_d = orb["nu_deg"]
        r_mag = orb["r_mag_km"]
        v_mag = orb["v_mag_km_s"]
        alt_now = orb.get("alt_now_km", r_mag - R_E)
        gamma_d = orb["flight_path_angle_deg"]
        rp = a * (1.0 - e)
        hp = orb["perigee_alt_km"]
        ha_tex = rf"${orb['apogee_alt_km']:.2f}\ \mathrm{{km}}$" if orb.get("apogee_alt_km") is not None else r"$\infty$ (Escape)"
        per_tex = (
            rf"${orb['period_min']:.2f}\ \mathrm{{min}}\ ({orb['period_s']:.2f}\ \mathrm{{s}})$"
            if orb.get("period_s")
            else "Unbounded"
        )
        moon_summary = rf"ON ($\Delta r_{{\max}} = {moon_eff['max_deflection_km']:.4f}\ \mathrm{{km}}$)" if moon_eff else "OFF (Two-Body)"

        blocks.append({"type": "section", "title": "Flight Path & Two-Body Mechanics", "tab_key": "tab1"})
        blocks.append({
            "type": "table",
            "headers": ["Orbital Parameter", "Computed Value", "Orbital Parameter", "Computed Value"],
            "rows": [
                ["Spacecraft / Orbit", str(orb.get("orbit_type", "Custom")), "Flight Regime", str(orb.get("regime", "Closed"))],
                [r"Radius $r$ / Altitude $h$", rf"${r_mag:.3f}\ \mathrm{{km}}$ / ${alt_now:.2f}\ \mathrm{{km}}$", r"Speed $v$ / Angle $\gamma$", rf"${v_mag:.4f}\ \mathrm{{km/s}}$ / ${gamma_d:.3f}^\circ$"],
                [r"Semi-Major Axis $a$", rf"${a:.3f}\ \mathrm{{km}}$", r"Eccentricity $e$", rf"${e:.6f}$"],
                [r"Inclination $i$", rf"${inc_d:.4f}^\circ$", r"RAAN $\Omega$", rf"${raan_d:.4f}^\circ$"],
                [r"Arg. of Perigee $\omega$", rf"${argp_d:.4f}^\circ$", r"True Anomaly $\theta$", rf"${nu_d:.4f}^\circ$"],
                [r"Apsides $h_p$ / $h_a$", rf"${hp:.2f}\ \mathrm{{km}}$ / {ha_tex}", r"Orbital Period $T$", per_tex],
                [r"Specific Energy $\xi$", rf"${orb['energy_km2_s2']:.4f}\ \mathrm{{km^2/s^2}}$", r"Lunar 3rd-Body", moon_summary],
            ],
        })

        _append_coupled_blocks(blocks, orb.get("steps_text", ""))

        blocks.append({"type": "subsection", "title": "Orbit Geometry & Apsidal Radii"})
        blocks.append({
            "type": "eq",
            "tex": rf"p = a(1 - e^2) = {a:.3f}(1 - {e:.6f}^2) = {p:.3f}\;\mathrm{{km}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"r_p = a(1 - e) = {rp:.3f}\;\mathrm{{km}}, \qquad h_p = r_p - R_E = {rp:.3f} - {R_E:.3f} = {hp:.2f}\;\mathrm{{km}}",
        })
        if e < 1.0:
            ra = a * (1.0 + e)
            ha = orb["apogee_alt_km"]
            n_rad = math.sqrt(MU / (a ** 3))
            blocks.append({
                "type": "eq",
                "tex": rf"r_a = a(1 + e) = {ra:.3f}\;\mathrm{{km}}, \qquad h_a = r_a - R_E = {ha:.2f}\;\mathrm{{km}}",
            })
            blocks.append({"type": "subsection", "title": "Mean Motion & Orbital Period"})
            blocks.append({
                "type": "eq",
                "tex": rf"n = \sqrt{{\frac{{\mu}}{{a^3}}}} = \sqrt{{\frac{{{MU:.2f}}}{{{a:.2f}^3}}}} = {n_rad:.6e}\;\mathrm{{rad/s}}, \qquad T = \frac{{2\pi}}{{n}} = {orb['period_s']:.2f}\;\mathrm{{s}} = {orb['period_min']:.2f}\;\mathrm{{min}}",
            })
        else:
            nu_inf = math.degrees(math.acos(-1.0 / e))
            v_inf = math.sqrt(-MU / a)
            blocks.append({
                "type": "eq",
                "tex": rf"\theta_\infty = \arccos\!\left(-\frac{{1}}{{e}}\right) = {nu_inf:.2f}^\circ, \qquad v_\infty = \sqrt{{-\frac{{\mu}}{{a}}}} = {v_inf:.4f}\;\mathrm{{km/s}}",
            })

        blocks.append({"type": "subsection", "title": "Vis-Viva Energy, Angular Momentum & Reference Speeds"})
        blocks.append({
            "type": "eq",
            "tex": rf"\xi = \frac{{v^2}}{{2}} - \frac{{\mu}}{{r}} = -\frac{{\mu}}{{2a}} = \frac{{{v_mag:.4f}^2}}{{2}} - \frac{{{MU:.2f}}}{{{r_mag:.2f}}} = {orb['energy_km2_s2']:.4f}\;\mathrm{{km^2/s^2}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"h = r\,v\cos\gamma = \sqrt{{\mu p}} = {orb['h_km2_s']:.2f}\;\mathrm{{km^2/s}}, \qquad v_{{\mathrm{{circ}}}} = {orb['v_circ_km_s']:.4f}\;\mathrm{{km/s}}, \qquad v_{{\mathrm{{esc}}}} = {orb['v_esc_km_s']:.4f}\;\mathrm{{km/s}}",
        })
        if orb.get("v_apogee_km_s") is not None:
            blocks.append({
                "type": "eq",
                "tex": rf"v_p = \sqrt{{\mu\!\left(\frac{{2}}{{r_p}} - \frac{{1}}{{a}}\right)}} = {orb['v_perigee_km_s']:.4f}\;\mathrm{{km/s}}, \qquad v_a = {orb['v_apogee_km_s']:.4f}\;\mathrm{{km/s}}",
            })
        else:
            blocks.append({
                "type": "eq",
                "tex": rf"v_p = \sqrt{{\mu\!\left(\frac{{2}}{{r_p}} - \frac{{1}}{{a}}\right)}} = {orb['v_perigee_km_s']:.4f}\;\mathrm{{km/s}}",
            })

        nu_r = math.radians(nu_d)
        r_pqw = [r_mag * math.cos(nu_r), r_mag * math.sin(nu_r), 0.0]
        v_pqw = [math.sqrt(MU / p) * (-math.sin(nu_r)), math.sqrt(MU / p) * (e + math.cos(nu_r)), 0.0]
        blocks.append({"type": "subsection", "title": "Instantaneous Flight State & ECI Frame Transformation"})
        blocks.append({
            "type": "eq",
            "tex": rf"r(\theta) = \frac{{p}}{{1 + e\cos\theta}} = {r_mag:.3f}\;\mathrm{{km}}, \qquad \gamma = \arctan\!\left(\frac{{e\sin\theta}}{{1 + e\cos\theta}}\right) = {gamma_d:.4f}^\circ",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\mathbf{{r}}_{{\mathrm{{PQW}}}} = {_fmt_vec_math(r_pqw, 3)}\;\mathrm{{km}}, \qquad \mathbf{{v}}_{{\mathrm{{PQW}}}} = {_fmt_vec_math(v_pqw, 4)}\;\mathrm{{km/s}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\mathbf{{r}}_{{\mathrm{{ECI}}}} = [Q]_{{\mathrm{{PQW}}\to\mathrm{{ECI}}}}\,\mathbf{{r}}_{{\mathrm{{PQW}}}} = {_fmt_vec_math(orb['r_vec'], 3)}\;\mathrm{{km}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\mathbf{{v}}_{{\mathrm{{ECI}}}} = [Q]_{{\mathrm{{PQW}}\to\mathrm{{ECI}}}}\,\mathbf{{v}}_{{\mathrm{{PQW}}}} = {_fmt_vec_math(orb['v_vec'], 4)}\;\mathrm{{km/s}}",
        })

        if moon_eff:
            blocks.append({"type": "subsection", "title": "Lunar Third-Body Perturbation (Cowell ODE)"})
            blocks.append({
                "type": "eq",
                "tex": r"\frac{d^2\mathbf{r}}{dt^2} = -\frac{\mu}{r^3}\mathbf{r} - \mu_m\!\left(\frac{\mathbf{r}_{m\to\mathrm{sc}}}{r_{m\to\mathrm{sc}}^3} - \frac{\mathbf{r}_{m\to E}}{r_{m\to E}^3}\right)",
            })
            blocks.append({
                "type": "eq",
                "tex": rf"\min|\mathbf{{r}}_{{m\to\mathrm{{sc}}}}| = {moon_eff['min_moon_dist_km']:,.1f}\;\mathrm{{km}}, \qquad |a_{{\mathrm{{Moon}}}}|_{{\max}} = {moon_eff['max_lunar_acc_ms2']:.3e}\;\mathrm{{m/s^2}}",
            })
            blocks.append({
                "type": "eq",
                "tex": rf"\Delta r_{{\max}} = {moon_eff['max_deflection_km']:,.4f}\;\mathrm{{km}}, \qquad \Delta v_{{\mathrm{{end}}}} = {moon_eff['end_dv_m_s']:.4f}\;\mathrm{{m/s}}",
            })

    # ------------------------------------------------------------------
    # TAB 2: ORBIT DETERMINATION
    # ------------------------------------------------------------------
    if _include_tab(scope, "tab2", session.get("od_result") is not None):
        od = session["od_result"]
        r_v = od["r_vec"]
        v_v = od["v_vec"]
        r_m = od["r_mag_km"]
        v_m = od["v_mag_km_s"]
        vr = od.get("vr_km_s", float((r_v[0]*v_v[0] + r_v[1]*v_v[1] + r_v[2]*v_v[2]) / r_m))
        ha_od = rf"${od['apogee_alt_km']:.2f}\ \mathrm{{km}}$" if od.get("apogee_alt_km") is not None else r"$\infty$"
        per_od = rf"${od['period_min']:.2f}\ \mathrm{{min}}$" if od.get("period_min") is not None else "Unbounded"
        st_txt = od.get("steps_text", "")

        blocks.append({"type": "section", "title": "Orbit Determination & 3D Reconstruction", "tab_key": "tab2"})
        blocks.append({
            "type": "table",
            "headers": ["Solved Element", "Value", "Solved Element", "Value"],
            "rows": [
                ["Method / Source", str(od.get("orbit_type", "Orbit Determination")), r"Specific Energy $\xi$", rf"${od['energy_km2_s2']:.4f}\ \mathrm{{km^2/s^2}}$"],
                [r"Semi-Major Axis $a$", rf"${od['a_km']:.3f}\ \mathrm{{km}}$", r"Eccentricity $e$", rf"${od['e']:.6f}$"],
                [r"Inclination $i$", rf"${od['inc_deg']:.4f}^\circ$", r"RAAN $\Omega$", rf"${od['raan_deg']:.4f}^\circ$"],
                [r"Arg. of Perigee $\omega$", rf"${od['argp_deg']:.4f}^\circ$", r"True Anomaly $\theta$", rf"${od['nu_deg']:.4f}^\circ$"],
                [r"Apsides $h_p$ / $h_a$", rf"${od['perigee_alt_km']:.2f}\ \mathrm{{km}}$ / {ha_od}", r"Orbital Period $T$", per_od],
            ],
        })

        _append_coupled_blocks(blocks, st_txt)

        if "GIBBS" in st_txt.upper():
            blocks.append({"type": "subsection", "title": "Gibbs Three-Position Velocity Solution"})
            blocks.append({
                "type": "eq",
                "tex": r"\mathbf{N} = r_1(\mathbf{r}_2\times\mathbf{r}_3) + r_2(\mathbf{r}_3\times\mathbf{r}_1) + r_3(\mathbf{r}_1\times\mathbf{r}_2), \qquad \mathbf{D} = \mathbf{r}_1\times\mathbf{r}_2 + \mathbf{r}_2\times\mathbf{r}_3 + \mathbf{r}_3\times\mathbf{r}_1",
            })
            blocks.append({
                "type": "eq",
                "tex": rf"\mathbf{{v}}_2 = \sqrt{{\frac{{\mu}}{{ND}}}}\!\left(\frac{{\mathbf{{D}}\times\mathbf{{r}}_2}}{{r_2}} + \mathbf{{S}}\right) = {_fmt_vec_math(v_v, 4)}\;\mathrm{{km/s}}",
            })
        elif "LAMBERT" in st_txt.upper():
            blocks.append({"type": "subsection", "title": "Universal-Variable Lambert Solution"})
            blocks.append({
                "type": "eq",
                "tex": r"A = \sin\Delta\theta\sqrt{\frac{r_1 r_2}{1 - \cos\Delta\theta}}, \qquad y(z) = r_1 + r_2 + A\frac{z\,S(z) - 1}{\sqrt{C(z)}}",
            })
            blocks.append({
                "type": "eq",
                "tex": rf"f = 1 - \frac{{y}}{{r_1}}, \qquad g = A\sqrt{{\frac{{y}}{{\mu}}}}, \qquad \mathbf{{v}}_1 = \frac{{\mathbf{{r}}_2 - f\mathbf{{r}}_1}}{{g}} = {_fmt_vec_math(v_v, 4)}\;\mathrm{{km/s}}",
            })

        blocks.append({"type": "subsection", "title": r"State Vectors to Classical Orbital Elements ($\mathbf{r}, \mathbf{v} \to \mathrm{COE}$)"})
        blocks.append({
            "type": "eq",
            "tex": rf"|\mathbf{{r}}| = {r_m:.4f}\;\mathrm{{km}}, \qquad |\mathbf{{v}}| = {v_m:.5f}\;\mathrm{{km/s}}, \qquad v_r = \frac{{\mathbf{{r}}\cdot\mathbf{{v}}}}{{r}} = {vr:.5f}\;\mathrm{{km/s}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\mathbf{{h}} = \mathbf{{r}}\times\mathbf{{v}}, \qquad |\mathbf{{h}}| = {od['h_km2_s']:.3f}\;\mathrm{{km^2/s}}, \qquad i = \arccos\!\left(\frac{{h_z}}{{|\mathbf{{h}}|}}\right) = {od['inc_deg']:.4f}^\circ",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\mathbf{{n}} = \hat{{\mathbf{{K}}}}\times\mathbf{{h}}, \qquad \Omega = \arccos\!\left(\frac{{n_x}}{{|\mathbf{{n}}|}}\right) = {od['raan_deg']:.4f}^\circ",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\mathbf{{e}} = \frac{{1}}{{\mu}}\!\left[\left(v^2 - \frac{{\mu}}{{r}}\right)\mathbf{{r}} - (\mathbf{{r}}\cdot\mathbf{{v}})\mathbf{{v}}\right], \qquad e = |\mathbf{{e}}| = {od['e']:.6f}, \qquad \omega = {od['argp_deg']:.4f}^\circ, \qquad \theta = {od['nu_deg']:.4f}^\circ",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\xi = \frac{{v^2}}{{2}} - \frac{{\mu}}{{r}} = {od['energy_km2_s2']:.4f}\;\mathrm{{km^2/s^2}}, \qquad a = -\frac{{\mu}}{{2\xi}} = {od['a_km']:.3f}\;\mathrm{{km}}",
        })

    # ------------------------------------------------------------------
    # TAB 3: TIME OF FLIGHT & KEPLER'S EQUATION
    # ------------------------------------------------------------------
    if _include_tab(scope, "tab3", session.get("tof_result") is not None):
        tof = session["tof_result"]
        s1, s2 = tof["initial"], tof["final"]
        a_t, e_t = s1["a_km"], s1["e"]
        p_t = a_t * (1.0 - e_t ** 2)
        n_t = math.sqrt(MU / (a_t ** 3))
        E1_r = math.radians(tof["E1_deg"])
        M1_r = math.radians(tof["M1_deg"])
        E2_r = math.radians(tof["E2_deg"])
        M2_r = math.radians(tof["M2_deg"])
        _, iter_log = solve_kepler_equation(M2_r, e_t)

        blocks.append({"type": "section", "title": "Time of Flight & Kepler's Equation", "tab_key": "tab3"})
        blocks.append({
            "type": "table",
            "headers": ["Parameter", "Value", "Parameter", "Value"],
            "rows": [
                [r"Semi-Major Axis $a$", rf"${a_t:.3f}\ \mathrm{{km}}$", r"Eccentricity $e$", rf"${e_t:.6f}$"],
                [r"Initial $\theta_1$", rf"${s1['nu_deg']:.4f}^\circ$", r"Final $\theta_2$", rf"${s2['nu_deg']:.4f}^\circ$"],
                [r"Elapsed Time $\Delta t$", rf"${tof['tof_min']:.3f}\ \mathrm{{min}}\ ({tof['tof_sec']:.2f}\ \mathrm{{s}})$", r"Completed Revs $k$", rf"${tof['revolutions']}$"],
                [r"Start $|\mathbf{r}_1|$ / $|\mathbf{v}_1|$", rf"${s1['r_mag_km']:.2f}\ \mathrm{{km}}$ / ${s1['v_mag_km_s']:.4f}\ \mathrm{{km/s}}$", r"Final $|\mathbf{r}_2|$ / $|\mathbf{v}_2|$", rf"${s2['r_mag_km']:.2f}\ \mathrm{{km}}$ / ${s2['v_mag_km_s']:.4f}\ \mathrm{{km/s}}$"],
            ],
        })

        _append_coupled_blocks(blocks, tof.get("steps_text", ""))

        blocks.append({"type": "subsection", "title": "Anomaly Transformations & Mean Motion"})
        blocks.append({
            "type": "eq",
            "tex": rf"n = \sqrt{{\frac{{\mu}}{{a^3}}}} = {n_t:.6e}\;\mathrm{{rad/s}}, \qquad E_1 = 2\arctan\!\left(\sqrt{{\frac{{1-e}}{{1+e}}}}\tan\frac{{\theta_1}}{{2}}\right) = {E1_r:.6f}\;\mathrm{{rad}}\;({tof['E1_deg']:.3f}^\circ)",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"M_1 = E_1 - e\sin E_1 = {M1_r:.6f}\;\mathrm{{rad}}, \qquad M_2 = (M_1 + n\,\Delta t)\bmod 2\pi = {M2_r:.6f}\;\mathrm{{rad}}\;({tof['M2_deg']:.3f}^\circ)",
        })

        blocks.append({"type": "subsection", "title": "Newton-Raphson Solution of Kepler's Equation"})
        blocks.append({
            "type": "eq",
            "tex": rf"E_{{k+1}} = E_k - \frac{{E_k - e\sin E_k - M_2}}{{1 - e\cos E_k}}, \qquad E_2 = {E2_r:.8f}\;\mathrm{{rad}}, \qquad \theta_2 = {s2['nu_deg']:.4f}^\circ",
        })
        if iter_log:
            blocks.append({
                "type": "table",
                "headers": [r"Iteration $k$", r"$E_k\ (\mathrm{rad})$", r"Residual $f(E_k)$", r"Update $\Delta E_k$"],
                "rows": [
                    [f"{it}", f"${Ek:.8f}$", f"${fk:+.3e}$", f"${dEk:+.3e}$"]
                    for it, Ek, fk, dEk in iter_log[:6]
                ],
            })

        r1_m, r2_m = s1["r_mag_km"], s2["r_mag_km"]
        dtheta = math.radians(s2["nu_deg"] - s1["nu_deg"])
        cos_dt, sin_dt = math.cos(dtheta), math.sin(dtheta)
        f_lag = 1.0 - (r2_m / p_t) * (1.0 - cos_dt)
        g_lag = (r1_m * r2_m * sin_dt) / math.sqrt(MU * p_t)
        f_dot = (
            math.sqrt(MU / p_t) * ((1.0 - cos_dt) / sin_dt) * ((1.0 - cos_dt) / p_t - 1.0 / r1_m - 1.0 / r2_m)
            if abs(sin_dt) > 1e-7
            else -(math.sqrt(MU * a_t) / (r1_m * r2_m)) * math.sin(E2_r - E1_r)
        )
        g_dot = 1.0 - (r1_m / p_t) * (1.0 - cos_dt)
        blocks.append({"type": "subsection", "title": "Lagrangian Coefficients & Terminal Vectors"})
        blocks.append({
            "type": "eq",
            "tex": rf"f = 1 - \frac{{r_2}}{{p}}(1 - \cos\Delta\theta) = {f_lag:.6f}, \qquad g = \frac{{r_1 r_2 \sin\Delta\theta}}{{\sqrt{{\mu p}}}} = {g_lag:.4f}\;\mathrm{{s}}, \qquad \dot{{g}} = {g_dot:.6f}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"f\dot{{g}} - \dot{{f}}g = {f_lag*g_dot - f_dot*g_lag:.6f}, \qquad \mathbf{{r}}_2 = {_fmt_vec_math(s2['r_vec'], 2)}\;\mathrm{{km}}, \qquad \mathbf{{v}}_2 = {_fmt_vec_math(s2['v_vec'], 4)}\;\mathrm{{km/s}}",
        })

    # ------------------------------------------------------------------
    # TAB 4: ORBITAL MANEUVERS & PROPELLANT BUDGET
    # ------------------------------------------------------------------
    if _include_tab(scope, "tab4", session.get("maneuver_result") is not None):
        man = session["maneuver_result"]
        fl = man["fuel"]
        veff = man["veff_m_s"]

        blocks.append({"type": "section", "title": "Orbital Maneuvers & Propellant Budget", "tab_key": "tab4"})
        blocks.append({
            "type": "table",
            "headers": ["Parameter", "Value", "Parameter", "Value"],
            "rows": [
                ["Maneuver Strategy", str(man["type"]), r"Total $\Delta v$", rf"${fl['total_dv_km_s']:.4f}\ \mathrm{{km/s}}\ ({fl['total_dv_m_s']:.1f}\ \mathrm{{m/s}})$"],
                [r"Transfer $a_t$ / $e_t$", rf"${man['at_km']:.2f}\ \mathrm{{km}}$ / ${man['et']:.5f}$", r"Transfer $\mathrm{TOF}$", rf"${man['tof_min']:.2f}\ \mathrm{{min}}$"],
                [r"Plane Change $\Delta i$", rf"${man['plane_change_deg']:.3f}^\circ$", r"Exhaust $v_{\mathrm{eff}}$ ($I_{\mathrm{sp}}$)", rf"${veff:.2f}\ \mathrm{{m/s}}\ ({fl['isp_s']:.1f}\ \mathrm{{s}})$"],
                [r"Initial Mass $m_0$", rf"${fl['initial_mass_kg']:.2f}\ \mathrm{{kg}}$", r"Propellant $m_p$ / Dry $m_f$", rf"${fl['fuel_mass_kg']:.2f}\ \mathrm{{kg}}$ / ${fl['final_mass_kg']:.2f}\ \mathrm{{kg}}$"],
            ],
        })

        _append_coupled_blocks(blocks, man.get("steps_text", ""))

        blocks.append({"type": "subsection", "title": "Transfer Geometry & Impulse Breakdown"})
        blocks.append({
            "type": "eq",
            "tex": rf"a_t = {man['at_km']:.3f}\;\mathrm{{km}}, \qquad e_t = {man['et']:.6f}, \qquad \mathrm{{TOF}} = \pi\sqrt{{\frac{{a_t^3}}{{\mu}}}} = {man['tof_min']:.2f}\;\mathrm{{min}}",
        })
        burn_rows = []
        m_curr = fl["initial_mass_kg"]
        for idx, b in enumerate(man["burns"], start=1):
            dv_km = b["dv_km_s"]
            dv_ms = dv_km * 1000.0
            dm = fl["burn_fuel_kg"][idx - 1] if idx - 1 < len(fl["burn_fuel_kg"]) else m_curr * (1.0 - math.exp(-dv_ms / veff))
            m_next = m_curr - dm
            burn_rows.append([
                b["name"],
                rf"${dv_km:.4f}\ \mathrm{{km/s}}\ ({dv_ms:.1f}\ \mathrm{{m/s}})$",
                rf"${dm:.2f}\ \mathrm{{kg}}$",
                rf"${m_next:.2f}\ \mathrm{{kg}}$",
            ])
            m_curr = m_next
        blocks.append({
            "type": "table",
            "headers": [r"Burn Event", r"Impulse $\Delta v$", r"Propellant $\Delta m_p$", r"Post-Burn Mass $m$"],
            "rows": burn_rows,
        })

        blocks.append({"type": "subsection", "title": "Tsiolkovsky Ideal Rocket Equation"})
        blocks.append({
            "type": "eq",
            "tex": rf"v_{{\mathrm{{eff}}}} = g_0 I_{{\mathrm{{sp}}}} = {G0:.5f}\times {fl['isp_s']:.1f} = {veff:.2f}\;\mathrm{{m/s}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"m_p = m_0\!\left[1 - \exp\!\left(-\frac{{\Delta v_{{\mathrm{{total}}}}}}{{v_{{\mathrm{{eff}}}}}}\right)\right] = {fl['initial_mass_kg']:.1f}\left[1 - \exp\!\left(-\frac{{{fl['total_dv_m_s']:.1f}}}{{{veff:.2f}}}\right)\right] = {fl['fuel_mass_kg']:.2f}\;\mathrm{{kg}}",
        })

    # ------------------------------------------------------------------
    # TAB 5: PERTURBATIONS & LONG-TERM PROPAGATION
    # ------------------------------------------------------------------
    if _include_tab(scope, "tab5", session.get("prop_result") is not None):
        prop = session["prop_result"]
        acc = prop["accels_ms2"]
        blocks.append({"type": "section", "title": "Orbital Perturbations & Long-Term Propagation", "tab_key": "tab5"})
        blocks.append({
            "type": "table",
            "headers": ["Parameter", "Value", "Parameter", "Value"],
            "rows": [
                ["Simulated Span", rf"$0 \to {prop['final_day']:.2f}\ \mathrm{{days}}$", "Flight Status", "RE-ENTERED (<100 km)" if prop["deorbited"] else "Orbit Stable"],
                [r"Ballistic Coeff. $C_B$", rf"${prop['ballistic_cb']:.2f}\ \mathrm{{kg/m^2}}$", r"$J_2$ Drift $\dot{\Omega}_{J_2}$ / $\dot{\omega}_{J_2}$", rf"${prop['raan_dot_j2_deg_d']:+.4f}$ / ${prop['argp_dot_j2_deg_d']:+.4f}^\circ/\mathrm{{d}}$"],
                [r"SMA $a$ (Start $\to$ End)", rf"${prop['a_km'][0]:.2f} \to {prop['a_km'][-1]:.2f}\ \mathrm{{km}}$", r"Perigee $h_p$ (Start $\to$ End)", rf"${prop['perigee_alt_km'][0]:.2f} \to {prop['perigee_alt_km'][-1]:.2f}\ \mathrm{{km}}$"],
                [r"Inclination $i$ (Start $\to$ End)", rf"${prop['inc_deg'][0]:.4f}^\circ \to {prop['inc_deg'][-1]:.4f}^\circ$", r"RAAN $\Omega$ (Start $\to$ End)", rf"${prop['raan_deg'][0]:.2f}^\circ \to {prop['raan_deg'][-1]:.2f}^\circ$"],
            ],
        })

        _append_coupled_blocks(blocks, prop.get("steps_text", ""))

        blocks.append({"type": "subsection", "title": "Secular J2 & Lunar Third-Body Drift Equations"})
        blocks.append({
            "type": "eq",
            "tex": rf"\dot{{\Omega}}_{{J_2}} = -\frac{{3}}{{2}}J_2\left(\frac{{R_E}}{{p}}\right)^2 n\cos i = {prop['raan_dot_j2_deg_d']:+.4f}\;^\circ/\mathrm{{day}}, \qquad \dot{{\omega}}_{{J_2}} = \frac{{3}}{{4}}J_2\left(\frac{{R_E}}{{p}}\right)^2 n(4 - 5\sin^2 i) = {prop['argp_dot_j2_deg_d']:+.4f}\;^\circ/\mathrm{{day}}",
        })
        blocks.append({
            "type": "eq",
            "tex": rf"\dot{{\Omega}}_{{\mathrm{{Moon}}}} = -\frac{{0.00338}}{{N_{{\mathrm{{rev}}}}}}\cos i = {prop['raan_dot_moon_deg_d']:+.6f}\;^\circ/\mathrm{{day}}, \qquad C_B = \frac{{m}}{{C_D S}} = {prop['ballistic_cb']:.2f}\;\mathrm{{kg/m^2}}",
        })
        blocks.append({"type": "subsection", "title": "Epoch Perturbing Accelerations"})
        blocks.append({
            "type": "table",
            "headers": [r"Perturbation Source", r"Epoch $|\mathbf{a}|\ (\mathrm{m/s^2})$", r"Status"],
            "rows": [
                [r"Earth $J_2$ Oblateness", rf"${acc['J2']:.3e}$", "ACTIVE" if acc["J2"] > 0 else "OFF"],
                ["Atmospheric Drag", rf"${acc['Drag']:.3e}$", "ACTIVE" if acc["Drag"] > 0 else "OFF"],
                ["Lunar Third-Body", rf"${acc['Moon']:.3e}$", "ACTIVE" if acc["Moon"] > 0 else "OFF"],
                ["Solar Third-Body", rf"${acc['Sun']:.3e}$", "ACTIVE" if acc["Sun"] > 0 else "OFF"],
                ["Solar Radiation Pressure (SRP)", rf"${acc['SRP']:.3e}$", "ACTIVE" if acc["SRP"] > 0 else "OFF"],
            ],
        })

    return blocks


def build_latex_report(session, scope="tab1"):
    """Compile the complete standalone LaTeX (.tex) mathematical solution report for the selected scope."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc_title = TAB_REPORT_TITLES.get(scope, TAB_REPORT_TITLES["tab1"])
    blocks = _build_solution_blocks(session, scope=scope)

    lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{booktabs}",
        r"\usepackage[margin=0.8in]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage[hidelinks]{hyperref}",
        "",
        rf"\title{{{_latex_escape_preserving_math(doc_title)}}}",
        r"\author{Space Flight Dynamics --- Orbit Design \& Mission Planning}",
        rf"\date{{Generated: {_latex_escape_preserving_math(now_str)}}}",
        "",
        r"\begin{document}",
        r"\maketitle",
        "",
    ]

    for blk in blocks:
        kind = blk["type"]
        if kind == "section":
            lines.append(rf"\section{{{_latex_escape_preserving_math(blk['title'])}}}")
            lines.append("")
        elif kind == "subsection":
            lines.append(rf"\subsection*{{{_latex_escape_preserving_math(blk['title'])}}}")
            lines.append("")
        elif kind == "text":
            lines.append(_latex_escape_preserving_math(blk["text"]))
            lines.append("")
        elif kind == "eq":
            lines.append(r"\begin{align*}")
            lines.append(f"  {blk['tex']}")
            lines.append(r"\end{align*}")
            lines.append("")
        elif kind == "table":
            ncols = len(blk["headers"])
            col_spec = "l" * ncols
            lines.append(r"\begin{table}[h!]")
            lines.append(r"\centering")
            lines.append(r"\small")
            lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
            lines.append(r"\toprule")
            hdr_cells = " & ".join(rf"\textbf{{{_latex_escape_preserving_math(h)}}}" for h in blk["headers"])
            lines.append(hdr_cells + r" \\")
            lines.append(r"\midrule")
            for row in blk["rows"]:
                row_cells = " & ".join(_latex_escape_preserving_math(c) for c in row)
                lines.append(row_cells + r" \\")
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}")
            lines.append(r"\end{table}")
            lines.append("")

    lines.append(r"\end{document}")
    return "\n".join(lines)


def build_report_text(session, scope="tab1"):
    """Compile an engineering report strictly for the selected working tab (or 'all' if chosen)."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_title = TAB_REPORT_TITLES.get(scope, TAB_REPORT_TITLES["tab1"]).upper()

    out = [
        "=" * 74,
        f"   {report_title}",
        f"   Generated: {now_str}",
        "=" * 74,
        "",
    ]

    if _include_tab(scope, "tab1", session.get("orbit") is not None):
        orb = session["orbit"]
        moon_eff = session.get("moon_effect")
        if moon_eff:
            moon_summary = f"ON (Max Flight-Path Shift = {moon_eff['max_deflection_km']:.4f} km)"
        else:
            moon_summary = "OFF (Two-Body Baseline)"

        ha_txt = f"{orb['apogee_alt_km']:.2f} km" if orb.get("apogee_alt_km") is not None else "Infinity (Escape)"
        per_txt = (
            f"{orb['period_min']:.2f} min ({orb['period_s']:.2f} s)"
            if orb.get("period_s")
            else "Unbounded (Hyperbolic Escape)"
        )

        out.extend([
            "FLIGHT PATH & TWO-BODY SUMMARY",
            "-" * 74,
            f"  Spacecraft / Orbit   : {orb.get('orbit_type', 'Custom')}",
            f"  Flight Regime        : {orb.get('regime', 'Closed Orbit')}",
            f"  Instantaneous r, v   : r = {orb['r_mag_km']:.3f} km (h = {orb.get('alt_now_km', orb['r_mag_km']-6378.137):.2f} km),  v = {orb['v_mag_km_s']:.4f} km/s",
            f"  Flight-Path Angle    : gamma = {orb['flight_path_angle_deg']:.4f} deg",
            f"  Semi-Major Axis (a)  : {orb['a_km']:.3f} km",
            f"  Eccentricity (e)     : {orb['e']:.6f}",
            f"  Inclination (i)      : {orb['inc_deg']:.4f} deg",
            f"  RAAN (Omega)         : {orb['raan_deg']:.4f} deg",
            f"  Arg. of Perigee (w)  : {orb['argp_deg']:.4f} deg",
            f"  True Anomaly (theta) : {orb['nu_deg']:.4f} deg",
            f"  Perigee / Apogee Alt : {orb['perigee_alt_km']:.2f} km / {ha_txt}",
            f"  Orbital Period (T)   : {per_txt}",
            f"  Specific Energy (xi) : {orb['energy_km2_s2']:.4f} km^2/s^2",
            f"  Angular Momentum (h) : {orb['h_km2_s']:.2f} km^2/s",
            f"  Moon Gravity Toggle  : {moon_summary}",
            "",
            "  --- Detailed Coupled & Two-Body Calculations ---",
            "",
            _orbit_calc_with_moon(session),
            "",
        ])

    if _include_tab(scope, "tab2", session.get("od_result") is not None):
        od = session["od_result"]
        ha_od = f"{od['apogee_alt_km']:.2f} km" if od.get("apogee_alt_km") is not None else "Infinity (Escape)"
        per_od = f"{od['period_min']:.2f} min" if od.get("period_min") is not None else "Unbounded"
        out.extend([
            "ORBIT DETERMINATION SUMMARY",
            "-" * 74,
            f"  Method / Source      : {od.get('orbit_type', 'Orbit Determination')}",
            f"  Solved Semi-Major a  : {od['a_km']:.3f} km,     Eccentricity e = {od['e']:.6f}",
            f"  Solved Angles        : i = {od['inc_deg']:.3f} deg,   Omega = {od['raan_deg']:.3f} deg,   omega = {od['argp_deg']:.3f} deg,   theta = {od['nu_deg']:.3f} deg",
            f"  Perigee / Apogee Alt : {od['perigee_alt_km']:.2f} km / {ha_od}     (Period T = {per_od})",
            f"  State Magnitudes     : |r| = {od['r_mag_km']:.3f} km,   |v| = {od['v_mag_km_s']:.4f} km/s,   |h| = {od['h_km2_s']:.2f} km^2/s",
            "",
            od.get("steps_text", ""),
            "",
        ])

    if _include_tab(scope, "tab3", session.get("tof_result") is not None):
        tof = session["tof_result"]
        s1, s2 = tof["initial"], tof["final"]
        out.extend([
            "TIME OF FLIGHT & KEPLER EQUATION SUMMARY",
            "-" * 74,
            f"  Orbit Shape          : a = {s1['a_km']:.3f} km,   e = {s1['e']:.6f},   i = {s1['inc_deg']:.3f} deg",
            f"  Anomaly Transition   : theta_1 = {s1['nu_deg']:.3f} deg   -->   theta_2 = {s2['nu_deg']:.3f} deg",
            f"  Elapsed Flight Time  : Delta_t = {tof['tof_min']:.3f} min  ({tof['tof_sec']:.2f} s  |  {tof['tof_hr']:.3f} hr),   Revs k = {tof['revolutions']}",
            f"  Start State (r1, v1) : |r_1| = {s1['r_mag_km']:.3f} km,   |v_1| = {s1['v_mag_km_s']:.4f} km/s",
            f"  Final State (r2, v2) : |r_2| = {s2['r_mag_km']:.3f} km,   |v_2| = {s2['v_mag_km_s']:.4f} km/s",
            "",
            tof.get("steps_text", ""),
            "",
        ])

    if _include_tab(scope, "tab4", session.get("maneuver_result") is not None):
        man = session["maneuver_result"]
        fl = man["fuel"]
        out.extend([
            "ORBITAL MANEUVERS & PROPELLANT BUDGET SUMMARY",
            "-" * 74,
            f"  Maneuver Strategy    : {man['type']}",
            f"  Total Delta-V        : {fl['total_dv_km_s']:.4f} km/s  ({fl['total_dv_m_s']:.1f} m/s)",
            f"  Transfer Flight Time : {man['tof_min']:.2f} min,     Plane Change = {man['plane_change_deg']:.3f} deg",
            f"  Propulsion & Mass    : m_0 = {fl['initial_mass_kg']:.1f} kg,   Isp = {fl['isp_s']:.1f} s,   Propellant m_p = {fl['fuel_mass_kg']:.2f} kg,   Final m_f = {fl['final_mass_kg']:.2f} kg",
            "",
            man.get("steps_text", ""),
            "",
        ])

    if _include_tab(scope, "tab5", session.get("prop_result") is not None):
        prop = session["prop_result"]
        out.extend([
            "ORBITAL PERTURBATIONS & LONG-TERM PROPAGATION SUMMARY",
            "-" * 74,
            f"  Simulated Span       : 0.0 -> {prop['final_day']:.2f} days   ({'RE-ENTERED (<100 km)' if prop['deorbited'] else 'Orbit Stable'})",
            f"  Ballistic Coeff C_B  : {prop.get('ballistic_cb', 0.0):.2f} kg/m^2",
            f"  J2 Drift Rates       : Omega_dot_J2 = {prop.get('raan_dot_j2_deg_d', 0.0):+.4f} deg/day,   omega_dot_J2 = {prop.get('argp_dot_j2_deg_d', 0.0):+.4f} deg/day",
            f"  Semi-Major Axis      : {prop['a_km'][0]:.3f} km  -->  {prop['a_km'][-1]:.3f} km  (Delta_a = {prop['a_km'][-1]-prop['a_km'][0]:+.3f} km)",
            f"  Perigee Altitude     : {prop['perigee_alt_km'][0]:.2f} km  -->  {prop['perigee_alt_km'][-1]:.2f} km",
            "",
            prop.get("steps_text", ""),
            "",
        ])

    out.append("=" * 74)
    out.append("END OF REPORT")
    out.append("=" * 74)
    return "\n".join(out)


def _split_long_tex_eq(tex_str):
    """Split multi-part LaTeX equations on \\qquad so each line fits cleanly inside an 8.5-in PDF page."""
    parts = [p.strip() for p in tex_str.split(r"\qquad") if p.strip()]
    out_lines = []
    buf = ""
    for p in parts:
        cand = f"{buf} \\quad {p}" if buf else p
        if len(cand) > 78 and buf:
            out_lines.append(buf)
            buf = p
        else:
            buf = cand
    if buf:
        out_lines.append(buf)
    return out_lines or [tex_str]


def _safe_mathtext_str(tex_piece):
    """Convert any non-mathtext tokens to safe Matplotlib mathtext and validate."""
    s = _normalize_mathtext_tokens(tex_piece)
    candidate = f"${s}$"
    try:
        _MATH_VALIDATOR.parse(candidate, dpi=72)
        return candidate, True
    except Exception:
        plain = re.sub(r"\\[a-zA-Z]+", "", tex_piece).replace("{", "").replace("}", "")
        return plain, False


class _LatexPdfComposer:
    """Typeset structured mathematical blocks and figures using Computer Modern serif & mathtext onto letter PDF pages."""

    AX_BOX = (0.075, 0.055, 0.85, 0.89)
    PAGE_SIZE = (8.5, 11.0)

    def __init__(self, pdf, doc_title, now_str):
        self.pdf = pdf
        self.doc_title = doc_title
        self.now_str = now_str
        self.page_num = 0
        self.fig = None
        self.ax = None
        self.y = 0.92
        self.sec_idx = 0
        self.sub_idx = 0
        self.fig_idx = 0

    def _start_page(self, is_first=False):
        if self.fig is not None:
            self._finish_page()
        self.page_num += 1
        self.fig = Figure(figsize=self.PAGE_SIZE, dpi=150, facecolor="#ffffff")
        self.ax = self.fig.add_axes(list(self.AX_BOX))
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")

        if is_first:
            self.ax.text(
                0.5, 0.985, self.doc_title,
                fontsize=14, fontweight="bold", ha="center", va="top", color="#0f172a",
            )
            self.ax.text(
                0.5, 0.955,
                f"Space Flight Dynamics — Mathematical Solution Report  |  Generated {self.now_str}",
                fontsize=8.5, ha="center", va="top", color="#475569",
            )
            self.ax.plot([0.0, 1.0], [0.935, 0.935], color="#0f172a", linewidth=1.4)
            self.ax.plot([0.0, 1.0], [0.931, 0.931], color="#1d4ed8", linewidth=0.6)
            self.y = 0.905
        else:
            self.ax.text(0.0, 0.985, self.doc_title, fontsize=8.0, style="italic", ha="left", va="top", color="#64748b")
            self.ax.plot([0.0, 1.0], [0.968, 0.968], color="#cbd5e1", linewidth=0.7)
            self.y = 0.945

    def _finish_page(self):
        if self.fig is None:
            return
        self.ax.text(0.5, 0.015, f"— {self.page_num} —", fontsize=8.5, ha="center", va="bottom", color="#64748b")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.fig = None
        self.ax = None

    def _ensure_space(self, needed):
        if self.fig is None:
            self._start_page(is_first=True)
        elif self.y - needed < 0.055:
            self._start_page(is_first=False)

    def start_new_page_if_below(self, threshold=0.52):
        if self.fig is None:
            self._start_page(is_first=True)
        elif self.y < threshold:
            self._start_page(is_first=False)

    def add_section(self, title):
        self.sec_idx += 1
        self.sub_idx = 0
        self._ensure_space(0.065)
        self.y -= 0.010
        self.ax.text(0.0, self.y, _safe_inline_mathtext(f"{self.sec_idx}.  {title}"), fontsize=11.5, fontweight="bold", ha="left", va="top", color="#0f172a")
        self.y -= 0.022
        self.ax.plot([0.0, 1.0], [self.y, self.y], color="#1e40af", linewidth=0.9)
        self.y -= 0.016

    def add_subsection(self, title):
        self.sub_idx += 1
        self._ensure_space(0.045)
        self.y -= 0.006
        self.ax.text(0.0, self.y, _safe_inline_mathtext(f"{self.sec_idx}.{self.sub_idx}  {title}"), fontsize=9.8, fontweight="bold", ha="left", va="top", color="#1e3a8a")
        self.y -= 0.023

    def add_text(self, text):
        self._ensure_space(0.03)
        self.ax.text(0.01, self.y, _safe_inline_mathtext(text), fontsize=8.5, ha="left", va="top", color="#1e293b")
        self.y -= 0.023

    def add_eq(self, tex_str):
        eq_lines = _split_long_tex_eq(tex_str)
        needed = 0.033 * len(eq_lines) + 0.01
        self._ensure_space(needed)
        for line in eq_lines:
            rendered, is_math = _safe_mathtext_str(line)
            fsize = 9.3 if is_math else 8.2
            self.ax.text(0.5, self.y, rendered, fontsize=fsize, ha="center", va="top", color="#0f172a")
            self.y -= 0.032
        self.y -= 0.004

    def add_table(self, headers, rows):
        n_rows = len(rows)
        row_h = 0.023
        needed = 0.038 + n_rows * row_h + 0.015
        self._ensure_space(needed)

        ncols = len(headers)
        if ncols == 4:
            xs = [0.01, 0.24, 0.51, 0.74]
        elif ncols == 3:
            xs = [0.01, 0.42, 0.76]
        else:
            xs = [0.01 + i * (0.96 / max(1, ncols)) for i in range(ncols)]

        # Toprule
        self.ax.plot([0.0, 1.0], [self.y, self.y], color="#0f172a", linewidth=1.1)
        self.y -= 0.007
        for x, h in zip(xs, headers):
            self.ax.text(x, self.y, _safe_inline_mathtext(h), fontsize=7.9, fontweight="bold", ha="left", va="top", color="#0f172a")
        self.y -= 0.020
        # Midrule
        self.ax.plot([0.0, 1.0], [self.y, self.y], color="#334155", linewidth=0.6)
        self.y -= 0.007

        for row in rows:
            for x, val in zip(xs, row):
                txt = str(val)
                if "$" not in txt and len(txt) > 36 and ncols >= 4:
                    txt = txt[:34] + ".."
                self.ax.text(x, self.y, _safe_inline_mathtext(txt), fontsize=7.6, ha="left", va="top", color="#1e293b")
            self.y -= row_h

        # Bottomrule
        self.ax.plot([0.0, 1.0], [self.y + 0.004, self.y + 0.004], color="#0f172a", linewidth=1.1)
        self.y -= 0.014

    def add_figure(self, mpl_fig, caption, max_height=0.39):
        """Render a Matplotlib figure cleanly inside an 8.5x11 portrait LaTeX page with caption."""
        buf = io.BytesIO()
        mpl_fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", pad_inches=0.06, facecolor="white")
        plt.close(mpl_fig)
        buf.seek(0)
        img = mpimg.imread(buf, format="png")

        px_h, px_w = img.shape[0], max(1, img.shape[1])
        aspect = px_h / px_w
        ax_w_in = self.AX_BOX[2] * self.PAGE_SIZE[0]
        ax_h_in = self.AX_BOX[3] * self.PAGE_SIZE[1]

        box_w = 0.98
        box_h = box_w * aspect * (ax_w_in / ax_h_in)
        if box_h > max_height:
            box_h = max_height
            box_w = box_h * (ax_h_in / ax_w_in) / aspect

        needed = box_h + 0.046
        self._ensure_space(needed)

        fig_left = self.AX_BOX[0] + self.AX_BOX[2] * (0.5 - 0.5 * box_w)
        fig_w = self.AX_BOX[2] * box_w
        fig_bottom = self.AX_BOX[1] + self.AX_BOX[3] * (self.y - box_h)
        fig_h = self.AX_BOX[3] * box_h

        img_ax = self.fig.add_axes([fig_left, fig_bottom, fig_w, fig_h])
        img_ax.imshow(img, interpolation="lanczos")
        img_ax.set_xticks([])
        img_ax.set_yticks([])
        for spine in img_ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(0.7)

        self.y -= box_h + 0.011
        self.fig_idx += 1
        cap_txt = _safe_inline_mathtext(f"Figure {self.fig_idx}: {caption}")
        self.ax.text(0.5, self.y, cap_txt, fontsize=8.3, ha="center", va="top", color="#1e293b")
        self.y -= 0.032

    def close(self):
        self._finish_page()


def export_pdf_report(filepath, session, figure_builders, scope="tab1"):
    """Export a LaTeX-typeset Computer Modern PDF report with equations, tables, and embedded figures."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc_title = TAB_REPORT_TITLES.get(scope, TAB_REPORT_TITLES["tab1"])
    blocks = _build_solution_blocks(session, scope=scope)

    fig_specs = [
        ("tab1", session.get("orbit") is not None, "design_fig", r"3D Inertial Trajectory ($\mathrm{ECI}$) and 2D Perifocal Orbital Plane ($P$-$Q$)"),
        ("tab1", session.get("orbit") is not None, "ground_track_fig", r"2D Sub-Satellite Ground Track and Spherical Horizon Footprint"),
        ("tab2", session.get("od_result") is not None, "od_fig", r"Orbit Determination and 3D Trajectory Reconstruction ($\mathrm{ECI}$)"),
        ("tab3", session.get("tof_result") is not None, "tof_fig", r"Keplerian Time-of-Flight Propagation ($\theta_1 \rightarrow \theta_2$)"),
        ("tab4", session.get("maneuver_result") is not None, "maneuver_fig", r"Impulsive Orbital Transfer Trajectory and $\Delta v$ Burn Geometry"),
        ("tab5", session.get("prop_result") is not None, "prop_fig", r"Long-Term Secular and Periodic Orbital Element Evolution"),
        ("tab5", session.get("prop_result") is not None, "prop_extra_fig", r"Initial vs. Final Perturbed 3D Orbit Comparison ($\mathrm{ECI}$)"),
    ]
    active_figs = [
        (figure_builders[b_key], caption)
        for tab_key, has_data, b_key, caption in fig_specs
        if _include_tab(scope, tab_key, has_data) and figure_builders.get(b_key)
    ]

    with matplotlib.rc_context({"mathtext.fontset": "cm", "font.family": "serif"}):
        with PdfPages(filepath) as pdf:
            comp = _LatexPdfComposer(pdf, doc_title, now_str)
            comp._start_page(is_first=True)
            for blk in blocks:
                kind = blk["type"]
                if kind == "section":
                    comp.add_section(blk["title"])
                elif kind == "subsection":
                    comp.add_subsection(blk["title"])
                elif kind == "text":
                    comp.add_text(blk["text"])
                elif kind == "eq":
                    comp.add_eq(blk["tex"])
                elif kind == "table":
                    comp.add_table(blk["headers"], blk["rows"])

            if active_figs:
                comp.start_new_page_if_below(0.84 if len(active_figs) >= 2 else 0.52)
                comp.add_section("Orbital Trajectory & Mission Figures")
                for builder, caption in active_figs:
                    fg = builder()
                    comp.add_figure(fg, caption, max_height=0.39)

            comp.close()


def save_solution_report_auto_pdf(chosen_path, session, figure_builders, scope="tab1", also_save_tex=True):
    """Save the solution report automatically as a LaTeX-typeset PDF (and optionally companion .tex source)."""
    chosen = Path(chosen_path)
    pdf_path = chosen.with_suffix(".pdf")
    export_pdf_report(str(pdf_path), session, figure_builders, scope=scope)

    tex_written = None
    if also_save_tex or chosen.suffix.lower() == ".tex":
        tex_path = chosen.with_suffix(".tex")
        tex_path.write_text(build_latex_report(session, scope=scope), encoding="utf-8")
        tex_written = str(tex_path)

    return {"pdf_path": str(pdf_path), "tex_path": tex_written}


def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_math_span_to_html(expr):
    """Convert an inline/display LaTeX math expression into clean offline Unicode/HTML markup."""
    s = html.escape(str(expr))
    s = s.replace(r"\!", "").replace(r"\,", " ").replace(r"\;", "&nbsp;").replace(r"\ ", "&nbsp;")
    s = s.replace(r"\qquad", "&nbsp;&nbsp;&nbsp;&nbsp;").replace(r"\quad", "&nbsp;&nbsp;")

    # Convert fractions iteratively from innermost braces out
    for _ in range(3):
        s = re.sub(
            r"\\frac\{([^{}]+)\}\{([^{}]+)\}",
            r"(\1)/(\2)",
            s,
        )
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"&radic;(\1)", s)
    s = re.sub(r"\\hat\{\\mathbf\{([^{}]+)\}\}", r"<b>\1&#770;</b>", s)
    s = re.sub(r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>", s)
    s = re.sub(r"\\mathrm\{([^{}]+)\}", r"<span class='rm'>\1</span>", s)
    s = re.sub(r"\\text\{([^{}]+)\}", r"<span class='rm'>\1</span>", s)
    s = re.sub(r"\\dot\{\\Omega\}", r"&Omega;&#775;", s)
    s = re.sub(r"\\dot\{\\omega\}", r"&omega;&#775;", s)
    s = re.sub(r"\\dot\{([A-Za-z]+)\}", r"\1&#775;", s)

    tokens = [
        (r"\rightarrow", "&rarr;"),
        (r"\to", "&rarr;"),
        (r"\times", "&times;"),
        (r"\cdot", "&middot;"),
        (r"\exp", "exp"),
        (r"\sin", "sin"),
        (r"\cos", "cos"),
        (r"\tan", "tan"),
        (r"\arccos", "arccos"),
        (r"\arctan", "arctan"),
        (r"\bmod", " mod "),
        (r"\min", "min"),
        (r"\infty", "&infin;"),
        (r"\geq", "&ge;"),
        (r"\Delta", "&Delta;"),
        (r"\Omega", "&Omega;"),
        (r"\omega", "&omega;"),
        (r"\theta", "&theta;"),
        (r"\gamma", "&gamma;"),
        (r"\xi", "&xi;"),
        (r"\mu", "&mu;"),
        (r"\pi", "&pi;"),
        (r"^\circ", "&deg;"),
        (r"^\top", "<sup>T</sup>"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left[", "["),
        (r"\right]", "]"),
        (r"\left", ""),
        (r"\right", ""),
    ]
    for old, new in tokens:
        s = s.replace(old, new)

    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = s.replace("{", "").replace("}", "")
    return f"<span class='math'>{s}</span>"


def _tex_text_to_html(text):
    parts = re.split(r"(\$[^$]+\$)", str(text))
    out = []
    for part in parts:
        if len(part) >= 2 and part.startswith("$") and part.endswith("$"):
            out.append(_render_math_span_to_html(part[1:-1]))
        elif part:
            out.append(html.escape(part))
    return "".join(out)


def export_html_report(filepath, session, figure_builders, scope="tab1"):
    """Export a single-file printable HTML report with formatted math derivations & updated figures."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc_title = TAB_REPORT_TITLES.get(scope, TAB_REPORT_TITLES["tab1"])
    blocks = _build_solution_blocks(session, scope=scope)

    fig_specs = [
        ("tab1", session.get("orbit") is not None, "design_fig", r"3D Inertial Trajectory ($\mathrm{ECI}$) and 2D Perifocal Orbital Plane ($P$-$Q$)"),
        ("tab1", session.get("orbit") is not None, "ground_track_fig", r"2D Sub-Satellite Ground Track and Spherical Horizon Footprint"),
        ("tab2", session.get("od_result") is not None, "od_fig", r"Orbit Determination and 3D Trajectory Reconstruction ($\mathrm{ECI}$)"),
        ("tab3", session.get("tof_result") is not None, "tof_fig", r"Keplerian Time-of-Flight Propagation ($\theta_1 \rightarrow \theta_2$)"),
        ("tab4", session.get("maneuver_result") is not None, "maneuver_fig", r"Impulsive Orbital Transfer Trajectory and $\Delta v$ Burn Geometry"),
        ("tab5", session.get("prop_result") is not None, "prop_fig", r"Long-Term Secular and Periodic Orbital Element Evolution"),
        ("tab5", session.get("prop_result") is not None, "prop_extra_fig", r"Initial vs. Final Perturbed 3D Orbit Comparison ($\mathrm{ECI}$)"),
    ]
    tab_figs = {}
    fig_idx = 0
    for tab_key, has_data, b_key, caption in fig_specs:
        if _include_tab(scope, tab_key, has_data) and figure_builders.get(b_key):
            fig_idx += 1
            b64 = _fig_to_base64(figure_builders[b_key]())
            tab_figs.setdefault(tab_key, []).append((fig_idx, b64, caption))

    sections_html = []
    cur_tab = None

    def flush_figs(tab_k):
        if tab_k and tab_k in tab_figs:
            sections_html.append("<h3>Orbital Trajectory &amp; Mission Figures</h3>")
            for fnum, b64, cap in tab_figs[tab_k]:
                sections_html.append(
                    f"<figure><img src=\"data:image/png;base64,{b64}\" />"
                    f"<figcaption><strong>Figure {fnum}:</strong> {_tex_text_to_html(cap)}</figcaption></figure>"
                )

    for blk in blocks:
        kind = blk["type"]
        if kind == "section":
            flush_figs(cur_tab)
            cur_tab = blk.get("tab_key")
            sections_html.append(f"<h2>{html.escape(blk['title'])}</h2>")
        elif kind == "subsection":
            sections_html.append(f"<h3>{_tex_text_to_html(blk['title'])}</h3>")
        elif kind == "text":
            sections_html.append(f"<p>{_tex_text_to_html(blk['text'])}</p>")
        elif kind == "eq":
            sections_html.append(f"<div class='eq-block'>{_render_math_span_to_html(blk['tex'])}</div>")
        elif kind == "table":
            th_cells = "".join(f"<th>{_tex_text_to_html(h)}</th>" for h in blk["headers"])
            rows_html = []
            for row in blk["rows"]:
                td_cells = "".join(f"<td>{_tex_text_to_html(c)}</td>" for c in row)
                rows_html.append(f"<tr>{td_cells}</tr>")
            sections_html.append(f"<table><thead><tr>{th_cells}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>")

    flush_figs(cur_tab)

    doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>{html.escape(doc_title)}</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 960px; margin: 28px auto; color: #0f172a; line-height: 1.55; padding: 0 22px; background: #ffffff; }}
  h1 {{ color: #0f172a; border-bottom: 3px solid #1e40af; padding-bottom: 8px; margin-bottom: 4px; font-size: 1.65rem; text-align: center; }}
  .meta {{ color: #475569; font-size: 0.9rem; margin-bottom: 22px; text-align: center; }}
  h2 {{ color: #0f172a; margin-top: 26px; border-bottom: 1.5px solid #1e40af; padding-bottom: 4px; font-size: 1.25rem; }}
  h3 {{ color: #1e3a8a; margin: 16px 0 6px 0; font-size: 1.02rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.92rem; }}
  th, td {{ border-bottom: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; }}
  thead th {{ border-top: 2px solid #0f172a; border-bottom: 1.5px solid #334155; background: #f8fafc; color: #0f172a; }}
  tbody tr:last-child td {{ border-bottom: 2px solid #0f172a; }}
  .eq-block {{ background: #f8fafc; border-left: 3px solid #2563eb; padding: 10px 14px; margin: 8px 0; text-align: center; font-size: 1.02rem; border-radius: 4px; overflow-x: auto; }}
  .math {{ font-style: italic; font-family: Georgia, "Times New Roman", serif; }}
  .math .rm, .math sup, .math sub, .math b {{ font-style: normal; }}
  figure {{ margin: 14px 0 18px 0; text-align: center; }}
  figure img {{ max-width: 100%; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; background: #ffffff; }}
  figcaption {{ font-size: 0.9rem; color: #334155; margin-top: 6px; }}
</style>
</head>
<body>
  <h1>{html.escape(doc_title)}</h1>
  <div class="meta">Space Flight Dynamics Project &bull; Mathematical Solution Report &bull; Generated {now_str}</div>
  {''.join(sections_html)}
</body>
</html>"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(doc)
