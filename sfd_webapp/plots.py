import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.image as mpimg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from orbital_mechanics import R_E, get_hyperbolic_nu_limit_deg, pqw_to_eci_matrix

_WORLD_MAP_CACHE = None

_PLOT_RC = {
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "axes.edgecolor": "#94a3b8",
    "axes.linewidth": 0.8,
    "axes.titlecolor": "#0f172a",
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
}


def _get_world_map_image():
    """Load and cache the Natural Earth world_map.png (works from source and inside PyInstaller .exe)."""
    global _WORLD_MAP_CACHE
    if _WORLD_MAP_CACHE is not None:
        return _WORLD_MAP_CACHE

    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    candidates = [
        base_dir / "assets" / "world_map.png",
        Path(__file__).resolve().parent / "assets" / "world_map.png",
    ]
    for p in candidates:
        if p.exists():
            _WORLD_MAP_CACHE = mpimg.imread(str(p))
            return _WORLD_MAP_CACHE
    return None


def _draw_earth_3d(ax):
    """Draw a smooth translucent 3D shaded blue wireframe Earth sphere of radius R_E."""
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    xe = R_E * np.outer(np.cos(u), np.sin(v))
    ye = R_E * np.outer(np.sin(u), np.sin(v))
    ze = R_E * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(
        xe,
        ye,
        ze,
        color="#60a5fa",
        alpha=0.34,
        edgecolor="#2563eb",
        linewidth=0.30,
        antialiased=True,
        shade=True,
    )
    eq_u = np.linspace(0, 2 * np.pi, 120)
    ax.plot(
        R_E * np.cos(eq_u),
        R_E * np.sin(eq_u),
        np.zeros_like(eq_u),
        color="#1d4ed8",
        linewidth=0.9,
        alpha=0.75,
    )


def _set_equal_3d_axes(ax, max_r):
    lim = max(R_E * 1.4, max_r * 1.12)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])

    pane_col = (0.96, 0.98, 1.0, 0.75)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(pane_col)
        axis.pane.set_edgecolor("#cbd5e1")
        axis.set_major_locator(MaxNLocator(nbins=5))
        axis._axinfo["grid"]["color"] = (0.75, 0.82, 0.90, 0.55)
        axis._axinfo["grid"]["linestyle"] = ":"
        axis._axinfo["grid"]["linewidth"] = 0.65

    ax.grid(True)

    # Subtle ECI triad reference axes
    triad_len = 0.92 * lim
    for vec, lbl, col in (
        ((triad_len, 0.0, 0.0), r"$X$", "#ef4444"),
        ((0.0, triad_len, 0.0), r"$Y$", "#16a34a"),
        ((0.0, 0.0, triad_len), r"$Z$", "#0284c7"),
    ):
        ax.plot([0.0, vec[0]], [0.0, vec[1]], [0.0, vec[2]], color=col, linestyle="--", linewidth=0.85, alpha=0.65)
        ax.text(vec[0] * 1.04, vec[1] * 1.04, vec[2] * 1.04, lbl, color=col, fontsize=8.0, fontweight="bold")

    ax.set_xlabel(r"$X_{\mathrm{ECI}}\ (\mathrm{km})$", fontsize=8.5, labelpad=4)
    ax.set_ylabel(r"$Y_{\mathrm{ECI}}\ (\mathrm{km})$", fontsize=8.5, labelpad=4)
    ax.set_zlabel(r"$Z_{\mathrm{ECI}}\ (\mathrm{km})$", fontsize=8.5, labelpad=4)
    ax.tick_params(labelsize=7.0, pad=1)
    ax.view_init(elev=23, azim=38)
    return lim


def _format_defl_badge(moon_effect):
    dkm = moon_effect["max_deflection_km"]
    dv = moon_effect["end_dv_m_s"]
    n_rev = moon_effect["n_orbits"]
    if dkm >= 1.0:
        d_txt = f"{dkm:,.2f}\\ \\mathrm{{km}}"
    else:
        d_txt = f"{dkm * 1000.0:.2f}\\ \\mathrm{{m}}"
    return rf"Lunar 3rd-Body ($N = {n_rev:.0f}$ rev): Max Shift $\Delta r = {d_txt}$  |  $\Delta v = {dv:.3f}\ \mathrm{{m/s}}$"


def _styled_legend(ax, loc="upper right", fontsize=7.2):
    return ax.legend(loc=loc, fontsize=fontsize, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.92)


def plot_3d_orbit(orbits, markers=None, title="3D Orbital Trajectory (ECI)"):
    """Create a 3D Matplotlib Figure with shaded blue wireframe Earth, orbits, and maneuver/state markers."""
    with matplotlib.rc_context(_PLOT_RC):
        fig = Figure(figsize=(7.6, 4.6), dpi=160, facecolor="#ffffff")
        ax = fig.add_subplot(111, projection="3d")
        _draw_earth_3d(ax)

        max_r = R_E * 1.5
        for orb in orbits:
            pts = np.asarray(orb["points"])
            max_r = max(max_r, float(np.max(np.abs(pts))))
            style = "--" if orb.get("dash") else "-"
            ax.plot(
                pts[:, 0], pts[:, 1], pts[:, 2],
                linestyle=style,
                linewidth=2.0,
                color=orb.get("color", "#dc2626"),
                label=orb["name"],
            )

        if markers:
            for m in markers:
                p = m["pos"]
                ax.scatter(
                    [p[0]], [p[1]], [p[2]],
                    color=m.get("color", "#f59e0b"),
                    edgecolors="#0f172a",
                    linewidths=0.75,
                    s=55,
                    marker=m.get("marker", "o"),
                    label=m["name"],
                    depthshade=False,
                )

        _set_equal_3d_axes(ax, max_r)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        _styled_legend(ax, loc="upper right", fontsize=7.8)
        fig.tight_layout()
        return fig


def plot_design_3d_and_2d(orb, pts_3d, moon_effect=None, ref_pts_3d=None):
    """Side-by-side 3D ECI trajectory and 2D Perifocal orbital plane plot.
    Supports hyperbolic escape, suborbital impact, Before/After path comparison, and Moon gravity comparison.
    """
    with matplotlib.rc_context(_PLOT_RC):
        fig = Figure(figsize=(9.4, 4.5), dpi=160, facecolor="#ffffff")

        a, e, nu_deg = orb["a_km"], orb["e"], orb["nu_deg"]
        p = a * (1.0 - e ** 2)
        Q_curr = pqw_to_eci_matrix(
            math.radians(orb["raan_deg"]),
            math.radians(orb["inc_deg"]),
            math.radians(orb["argp_deg"]),
        )
        rp_val = a * (1.0 - e)
        rp_3d = Q_curr @ np.array([rp_val, 0.0, 0.0])

        # Left: 3D ECI Orbit
        ax3 = fig.add_subplot(121, projection="3d")
        _draw_earth_3d(ax3)
        r_sc = orb["r_vec"]
        max_orb_r = float(np.max(np.abs(pts_3d)))

        if ref_pts_3d is not None and moon_effect is None:
            ax3.plot(
                ref_pts_3d[:, 0], ref_pts_3d[:, 1], ref_pts_3d[:, 2],
                color="#64748b", linestyle="--", linewidth=1.4, alpha=0.85, label="Previous Path",
            )
            max_orb_r = max(max_orb_r, float(np.max(np.abs(ref_pts_3d))))

        if moon_effect is not None:
            r2b = moon_effect["r_2body"]
            rmn = moon_effect["r_moon_pert"]
            ax3.plot(r2b[:, 0], r2b[:, 1], r2b[:, 2], color="#2563eb", linestyle="--", linewidth=1.6, label="No Moon (2-Body)")
            ax3.plot(rmn[:, 0], rmn[:, 1], rmn[:, 2], color="#dc2626", linewidth=2.1, label="With Moon Gravity")
            max_orb_r = max(float(np.max(np.abs(r2b))), float(np.max(np.abs(rmn))))

            moon_trk = moon_effect["moon_eci_track"]
            if float(np.max(np.linalg.norm(r2b, axis=-1))) > 110000.0:
                ax3.plot(moon_trk[:, 0], moon_trk[:, 1], moon_trk[:, 2], color="#475569", linestyle=":", linewidth=1.5, label="Moon Orbit Arc")
                ax3.scatter([moon_trk[-1, 0]], [moon_trk[-1, 1]], [moon_trk[-1, 2]], color="#64748b", edgecolors="#0f172a", s=70, label="Moon", depthshade=False)
                max_orb_r = max(max_orb_r, float(np.max(np.abs(moon_trk))))
                _set_equal_3d_axes(ax3, max_orb_r)
            else:
                lim3 = _set_equal_3d_axes(ax3, max_orb_r)
                u_m = moon_trk[0] / max(1e-9, float(np.linalg.norm(moon_trk[0])))
                tip = u_m * (0.85 * lim3)
                ax3.plot([0, tip[0]], [0, tip[1]], [0, tip[2]], color="#7c3aed", linestyle="-.", linewidth=1.4, label="To Moon Dir.")
        else:
            lbl_cur = "Modified Path" if ref_pts_3d is not None else "3D Flight Path"
            ax3.plot(pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2], color="#dc2626", linewidth=2.1, label=lbl_cur)
            _set_equal_3d_axes(ax3, max_orb_r)

        ax3.scatter([rp_3d[0]], [rp_3d[1]], [rp_3d[2]], color="#16a34a", edgecolors="#0f172a", linewidths=0.6, s=30, depthshade=False, label=r"Perigee $r_p$")
        if e < 1.0:
            ra_3d = Q_curr @ np.array([-a * (1.0 + e), 0.0, 0.0])
            ax3.scatter([ra_3d[0]], [ra_3d[1]], [ra_3d[2]], color="#9333ea", edgecolors="#0f172a", linewidths=0.6, s=30, depthshade=False, label=r"Apogee $r_a$")
        ax3.scatter([r_sc[0]], [r_sc[1]], [r_sc[2]], marker="D", color="#f59e0b", edgecolors="#0f172a", linewidths=0.8, s=48, depthshade=False, label="Spacecraft")
        ax3.set_title(r"3D Flight Path ($\mathrm{ECI}$ Frame)", fontsize=10, fontweight="bold", pad=6)
        _styled_legend(ax3, loc="upper right", fontsize=6.8)

        # Right: 2D Perifocal Plane
        ax2 = fig.add_subplot(122)
        ax2.set_facecolor("#f8fafc")

        th = np.linspace(0, 2 * np.pi, 140)
        ax2.fill(R_E * np.cos(th), R_E * np.sin(th), color="#93c5fd", alpha=0.52, label="Earth", zorder=2)
        ax2.fill(0.84 * R_E * np.cos(th), 0.84 * R_E * np.sin(th), color="#60a5fa", alpha=0.18, zorder=2)
        ax2.plot(R_E * np.cos(th), R_E * np.sin(th), color="#1d4ed8", linewidth=1.3, zorder=3)

        # Dashed line of apsides
        if e < 1.0:
            aps_lim = a * (1.0 + e) * 1.05
            ax2.plot([-aps_lim, rp_val * 1.05], [0.0, 0.0], color="#94a3b8", linestyle="--", linewidth=0.75, alpha=0.75, zorder=1)

        if ref_pts_3d is not None and moon_effect is None:
            ref_pq = (Q_curr.T @ ref_pts_3d.T).T[:, :2]
            ax2.plot(ref_pq[:, 0], ref_pq[:, 1], color="#64748b", linestyle="--", linewidth=1.4, alpha=0.85, label="Previous Path", zorder=3)

        if moon_effect is not None:
            pq2b = moon_effect["pq_2body"]
            pqmn = moon_effect["pq_moon_pert"]
            ax2.plot(pq2b[:, 0], pq2b[:, 1], color="#2563eb", linestyle="--", linewidth=1.6, label="No Moon (2-Body)", zorder=3)
            ax2.plot(pqmn[:, 0], pqmn[:, 1], color="#dc2626", linewidth=2.1, label="With Moon Gravity", zorder=4)

            mpq = moon_effect["moon_pq_track"]
            max_2d_r = max(float(np.max(np.hypot(pq2b[:, 0], pq2b[:, 1]))), float(np.max(np.hypot(pqmn[:, 0], pqmn[:, 1]))))
            if max_2d_r > 110000.0:
                ax2.plot(mpq[:, 0], mpq[:, 1], color="#475569", linestyle=":", linewidth=1.5, label="Moon Proj.", zorder=3)
                ax2.scatter([mpq[-1, 0]], [mpq[-1, 1]], color="#64748b", edgecolors="#0f172a", s=65, zorder=6, label="Moon")
            else:
                mpq_norm = math.hypot(mpq[0, 0], mpq[0, 1])
                if mpq_norm > 1.0:
                    ux, uy = mpq[0, 0] / mpq_norm, mpq[0, 1] / mpq_norm
                    arr_len = max_2d_r * 0.78
                    ax2.annotate(
                        "To Moon",
                        xy=(ux * arr_len, uy * arr_len),
                        xytext=(0.0, 0.0),
                        fontsize=7.5,
                        color="#7c3aed",
                        fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.4, ls="-."),
                    )
        else:
            if e >= 1.0:
                lim_deg = get_hyperbolic_nu_limit_deg(a, e, r_ref_km=orb.get("r_mag_km"))
                nus = np.linspace(-math.radians(lim_deg), math.radians(lim_deg), 240)
            else:
                nus = np.linspace(0, 2 * np.pi, 240)
            rs = p / (1.0 + e * np.cos(nus))
            lbl_2d = "Modified Path" if ref_pts_3d is not None else "2D Flight Path"
            ax2.plot(rs * np.cos(nus), rs * np.sin(nus), color="#dc2626", linewidth=2.1, label=lbl_2d, zorder=4)
            max_2d_r = float(np.max(rs))

        nu_r = math.radians(nu_deg)
        r_now = p / (1.0 + e * math.cos(nu_r))
        sc_p, sc_q = r_now * math.cos(nu_r), r_now * math.sin(nu_r)

        ax2.scatter([rp_val], [0], color="#16a34a", edgecolors="#0f172a", linewidths=0.6, s=36, zorder=5, label=r"Perigee $r_p$")
        if e < 1.0:
            ax2.scatter([-a * (1.0 + e)], [0], color="#9333ea", edgecolors="#0f172a", linewidths=0.6, s=36, zorder=5, label=r"Apogee $r_a$")
        ax2.scatter([sc_p], [sc_q], color="#f59e0b", edgecolors="#0f172a", linewidths=0.8, s=55, marker="D", zorder=6, label="Spacecraft")

        # Instantaneous perifocal velocity direction arrow
        vx_pq = -math.sin(nu_r)
        vy_pq = e + math.cos(nu_r)
        v_norm = math.hypot(vx_pq, vy_pq)
        if v_norm > 1e-9:
            arrow_len = max(R_E * 0.25, max_2d_r * 0.16)
            dp = (vx_pq / v_norm) * arrow_len
            dq = (vy_pq / v_norm) * arrow_len
            ax2.annotate(
                "",
                xy=(sc_p + dp, sc_q + dq),
                xytext=(sc_p, sc_q),
                arrowprops=dict(arrowstyle="-|>", color="#0284c7", lw=1.6, mutation_scale=11),
                zorder=7,
            )
            ax2.text(sc_p + dp * 1.15, sc_q + dq * 1.15, r"$\mathbf{v}$", color="#0284c7", fontsize=8.5, fontweight="bold", zorder=7)

        ax2.set_aspect("equal", adjustable="datalim")
        ax2.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax2.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax2.grid(True, linestyle=":", color="#94a3b8", alpha=0.55)
        ax2.set_xlabel(r"Perifocal $P\ (\mathrm{km})$", fontsize=8.5)
        ax2.set_ylabel(r"Perifocal $Q\ (\mathrm{km})$", fontsize=8.5)
        ax2.set_title(r"2D Orbital Plane (Perifocal $P$-$Q$)", fontsize=10, fontweight="bold")
        ax2.tick_params(labelsize=7.8)
        _styled_legend(ax2, loc="upper right", fontsize=6.8)

        banner = None
        banner_color = "#991b1b"
        if moon_effect is not None:
            banner = _format_defl_badge(moon_effect)
        elif orb.get("e", 0.0) >= 1.0:
            banner = rf"Hyperbolic Escape Trajectory ($e = {orb['e']:.4f} \geq 1$, Unbounded)"
            banner_color = "#7c3aed"
        elif orb.get("suborbital"):
            banner = rf"Suborbital / Re-Entry Trajectory (Perigee $h_p = {orb['perigee_alt_km']:.1f}\ \mathrm{{km}}$)"
            banner_color = "#b45309"

        if banner:
            fig.suptitle(banner, fontsize=9.0, fontweight="bold", color=banner_color, y=0.985)
            fig.tight_layout(rect=[0, 0, 1, 0.935])
        else:
            fig.tight_layout()
        return fig


def _split_dateline(lons, lats):
    g_lon, g_lat = [], []
    for i in range(len(lons)):
        if i > 0 and abs(lons[i] - lons[i - 1]) > 150.0:
            g_lon.append(np.nan)
            g_lat.append(np.nan)
        g_lon.append(float(lons[i]))
        g_lat.append(float(lats[i]))
    return g_lon, g_lat


def _spherical_horizon_footprint(lat0_deg, lon0_deg, alt_km, n_pts=140):
    """Exact spherical-Earth horizon visibility small circle around sub-satellite point (lat0, lon0)."""
    lam = math.acos(max(-1.0, min(1.0, R_E / (R_E + alt_km))))
    lam = min(lam, math.radians(76.0))
    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)
    az = np.linspace(0.0, 2.0 * np.pi, n_pts)

    sin_lat = math.sin(lat0) * math.cos(lam) + math.cos(lat0) * math.sin(lam) * np.cos(az)
    lat_pts = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
    dlon = np.arctan2(
        np.sin(az) * math.sin(lam) * math.cos(lat0),
        math.cos(lam) - math.sin(lat0) * sin_lat,
    )
    lon_pts = np.degrees((lon0 + dlon + np.pi) % (2.0 * np.pi) - np.pi)
    lat_deg = np.degrees(lat_pts)
    return _split_dateline(lon_pts, lat_deg)


def plot_ground_track(
    lats,
    lons,
    alt_km=None,
    title="2D Spacecraft Ground Track (Natural Earth World Map)",
    moon_effect=None,
    ref_lats=None,
    ref_lons=None,
):
    """Plot 2D ground track over high-resolution Natural Earth coastlines & country borders."""
    with matplotlib.rc_context(_PLOT_RC):
        fig = Figure(figsize=(9.4, 4.4), dpi=160, facecolor="#ffffff")
        ax = fig.add_subplot(111)

        world_img = _get_world_map_image()
        if world_img is not None:
            ax.imshow(world_img, extent=[-180, 180, -90, 90], origin="upper", aspect="auto", zorder=0)
        else:
            ax.set_facecolor("#dbeafe")

        ax.axhline(0, color="#334155", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
        ax.axhline(23.44, color="#64748b", linestyle=":", linewidth=0.6, alpha=0.55, zorder=1)
        ax.axhline(-23.44, color="#64748b", linestyle=":", linewidth=0.6, alpha=0.55, zorder=1)
        ax.axvline(0, color="#64748b", linestyle=":", linewidth=0.6, alpha=0.55, zorder=1)

        if ref_lons is not None and len(ref_lons) > 0 and moon_effect is None:
            rlon, rlat = _split_dateline(ref_lons, ref_lats)
            ax.plot(rlon, rlat, color="#475569", linestyle="--", linewidth=1.4, alpha=0.85, zorder=2, label="Previous Ground Track")

        if moon_effect is not None:
            lon_2b, lat_2b = _split_dateline(moon_effect["gt_lon_2body"], moon_effect["gt_lat_2body"])
            lon_mn, lat_mn = _split_dateline(moon_effect["gt_lon_moon"], moon_effect["gt_lat_moon"])
            ax.plot(lon_2b, lat_2b, color="#2563eb", linestyle="--", linewidth=1.6, zorder=3, label="Ground Track (No Moon)")
            ax.plot(lon_mn, lat_mn, color="#dc2626", linewidth=2.0, zorder=4, label="Ground Track (With Moon Gravity)")
            ax.scatter(
                [moon_effect["sublunar_lon"]], [moon_effect["sublunar_lat"]],
                color="#e2e8f0", edgecolors="#1e293b", linewidths=1.2, s=85, zorder=6, label="Moon Sub-Earth Point",
            )
            track_lons = moon_effect["gt_lon_moon"]
            track_lats = moon_effect["gt_lat_moon"]
            title = f"{title} — {_format_defl_badge(moon_effect)}"
        else:
            track_lons = lons
            track_lats = lats
            if len(track_lons) > 0:
                g_lon, g_lat = _split_dateline(track_lons, track_lats)
                lbl_gt = "Modified Ground Track" if (ref_lons is not None and len(ref_lons) > 0) else "Sub-Satellite Ground Track"
                ax.plot(g_lon, g_lat, color="#dc2626", linewidth=1.9, zorder=4, label=lbl_gt)

        if len(track_lons) > 0:
            step_arrow = max(12, len(track_lons) // 8)
            for idx in range(step_arrow, len(track_lons) - 1, step_arrow):
                dlon = float(track_lons[idx] - track_lons[idx - 1])
                if abs(dlon) < 40.0:
                    ax.annotate(
                        "",
                        xy=(track_lons[idx], track_lats[idx]),
                        xytext=(track_lons[idx - 1], track_lats[idx - 1]),
                        arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.4),
                        zorder=5,
                    )

            if alt_km is not None and alt_km > 50.0:
                fp_lon, fp_lat = _spherical_horizon_footprint(float(track_lats[0]), float(track_lons[0]), float(alt_km))
                ax.plot(fp_lon, fp_lat, color="#d97706", linestyle="--", linewidth=1.35, zorder=3, label="Horizon Footprint")

            is_geo_dot = (np.ptp(track_lons) < 1.2) and (np.ptp(track_lats) < 1.2)
            start_lbl = "Stationary GEO Point" if is_geo_dot else r"Start ($t = 0$)"
            ax.scatter([track_lons[0]], [track_lats[0]], color="#16a34a", edgecolors="#1e293b", linewidths=0.8, s=65, zorder=6, label=start_lbl)
            if not is_geo_dot:
                ax.scatter([track_lons[-1]], [track_lats[-1]], color="#f59e0b", edgecolors="#1e293b", linewidths=0.8, marker="D", s=55, zorder=6, label="End")

        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xticks(range(-180, 181, 30))
        ax.set_yticks(range(-90, 91, 30))
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=":", color="#475569", alpha=0.45, zorder=1)
        ax.set_xlabel(r"Longitude $\lambda\ (^\circ)$", fontsize=9)
        ax.set_ylabel(r"Latitude $\phi\ (^\circ)$", fontsize=9)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        _styled_legend(ax, loc="upper right", fontsize=7.6)
        fig.tight_layout()
        return fig


def plot_element_variations(prop):
    """Plot 2x2 orbital element evolution subplots over the simulated mission duration."""
    with matplotlib.rc_context(_PLOT_RC):
        fig = Figure(figsize=(9.4, 5.4), dpi=160, facecolor="#ffffff")
        t = prop["time_days"]

        ax1 = fig.add_subplot(221)
        ax1.set_facecolor("#f8fafc")
        ax1.plot(t, prop["apogee_alt_km"], color="#2563eb", linewidth=1.7, label=r"Apogee $h_a$")
        ax1.plot(t, prop["perigee_alt_km"], color="#dc2626", linewidth=1.7, label=r"Perigee $h_p$")
        ax1.set_title(r"Apsidal Altitude Evolution ($h_a,\, h_p$)", fontsize=9.2, fontweight="bold")
        ax1.set_xlabel(r"Elapsed Time ($\mathrm{days}$)", fontsize=8.2)
        ax1.set_ylabel(r"Altitude ($\mathrm{km}$)", fontsize=8.2)
        ax1.tick_params(labelsize=7.5)
        ax1.grid(True, linestyle=":", color="#94a3b8", alpha=0.6)
        _styled_legend(ax1, loc="best", fontsize=7.2)

        ax2 = fig.add_subplot(222)
        ax2.set_facecolor("#f8fafc")
        ax2.plot(t, prop["e"], color="#16a34a", linewidth=1.7)
        ax2.set_title(r"Eccentricity Evolution $e(t)$", fontsize=9.2, fontweight="bold")
        ax2.set_xlabel(r"Elapsed Time ($\mathrm{days}$)", fontsize=8.2)
        ax2.set_ylabel(r"Eccentricity $e$", fontsize=8.2)
        ax2.tick_params(labelsize=7.5)
        ax2.grid(True, linestyle=":", color="#94a3b8", alpha=0.6)

        ax3 = fig.add_subplot(223)
        ax3.set_facecolor("#f8fafc")
        ax3.plot(t, prop["inc_deg"], color="#9333ea", linewidth=1.7)
        ax3.set_title(r"Inclination Evolution $i(t)$", fontsize=9.2, fontweight="bold")
        ax3.set_xlabel(r"Elapsed Time ($\mathrm{days}$)", fontsize=8.2)
        ax3.set_ylabel(r"Inclination $i\ (^\circ)$", fontsize=8.2)
        ax3.tick_params(labelsize=7.5)
        ax3.grid(True, linestyle=":", color="#94a3b8", alpha=0.6)

        ax4 = fig.add_subplot(224)
        ax4.set_facecolor("#f8fafc")
        ax4.plot(t, prop["raan_deg"], color="#ea580c", linewidth=1.7, label=r"RAAN $\Omega$")
        ax4.plot(t, prop["argp_deg"], color="#0891b2", linewidth=1.5, linestyle="--", label=r"Arg. Perigee $\omega$")
        ax4.set_title(r"Nodal & Apsidal Drift ($\Omega,\, \omega$)", fontsize=9.2, fontweight="bold")
        ax4.set_xlabel(r"Elapsed Time ($\mathrm{days}$)", fontsize=8.2)
        ax4.set_ylabel(r"Angle $(^\circ)$", fontsize=8.2)
        ax4.tick_params(labelsize=7.5)
        ax4.grid(True, linestyle=":", color="#94a3b8", alpha=0.6)
        _styled_legend(ax4, loc="best", fontsize=7.2)

        fig.tight_layout()
        return fig
