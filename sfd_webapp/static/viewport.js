/* 60-FPS Interactive Orbital Viewport — Carbon Copy of sfdversion1/viewport_3d.py */
(function () {
  "use strict";

  const R_E = 6378.137;
  const MU = 398600.4418;
  const OMEGA_E = 7.2921159e-5;

  const WARP_OPTIONS = [
    "Auto (~12s/orb)",
    "1x (Real Time)",
    "60x (1m/s)",
    "300x (5m/s)",
    "1800x (30m/s)",
    "7200x (2h/s)",
  ];

  // Shared world map image cache
  const worldMapImg = new Image();
  let worldMapLoaded = false;
  worldMapImg.onload = () => {
    worldMapLoaded = true;
    document.dispatchEvent(new CustomEvent("sfd-worldmap-loaded"));
  };
  worldMapImg.src = "/assets/world_map.png";

  // Kepler helpers matching orbital_mechanics.py
  function trueToEccAndMean(nuRad, e) {
    if (e < 1.0) {
      const s = Math.sqrt(Math.max(0, (1 - e) / (1 + e))) * Math.tan(nuRad * 0.5);
      let E = 2 * Math.atan(s);
      let M = E - e * Math.sin(E);
      M = ((M % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
      return [E, M];
    }
    const H = 2 * Math.atanh(Math.max(-0.999999, Math.min(0.999999, Math.sqrt((e - 1) / (e + 1)) * Math.tan(nuRad * 0.5))));
    const M = e * Math.sinh(H) - H;
    return [H, M];
  }

  function solveKepler(M, e) {
    if (e < 1.0) {
      const Mn = ((M % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
      let E = e < 0.8 ? Mn : Math.PI;
      for (let i = 0; i < 20; i++) {
        const f = E - e * Math.sin(E) - Mn;
        const fp = 1 - e * Math.cos(E);
        const d = f / Math.max(1e-12, fp);
        E -= d;
        if (Math.abs(d) < 1e-9) break;
      }
      return E;
    }
    let H = Math.asinh(M / Math.max(1e-6, e));
    for (let i = 0; i < 25; i++) {
      const f = e * Math.sinh(H) - H - M;
      const fp = e * Math.cosh(H) - 1;
      const d = f / Math.max(1e-12, fp);
      H -= d;
      if (Math.abs(d) < 1e-9) break;
    }
    return H;
  }

  function pqwToEci(raanDeg, incDeg, argpDeg, px, py) {
    const o = (raanDeg * Math.PI) / 180;
    const i = (incDeg * Math.PI) / 180;
    const w = (argpDeg * Math.PI) / 180;
    const co = Math.cos(o), so = Math.sin(o);
    const ci = Math.cos(i), si = Math.sin(i);
    const cw = Math.cos(w), sw = Math.sin(w);
    const r11 = co * cw - so * sw * ci;
    const r12 = -co * sw - so * cw * ci;
    const r21 = so * cw + co * sw * ci;
    const r22 = -so * sw + co * cw * ci;
    const r31 = sw * si;
    const r32 = cw * si;
    return [r11 * px + r12 * py, r21 * px + r22 * py, r31 * px + r32 * py];
  }

  function fmtHMS(sec) {
    const s = Math.max(0, Math.floor(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function isDark() {
    return document.documentElement.dataset.theme !== "light";
  }

  function buildWireframe() {
    const rings = [];
    for (const latDeg of [-60, -30, 0, 30, 60]) {
      const lat = (latDeg * Math.PI) / 180;
      const rc = R_E * Math.cos(lat);
      const z = R_E * Math.sin(lat);
      const pts = [];
      for (let k = 0; k <= 64; k++) {
        const lon = (k / 64) * Math.PI * 2;
        pts.push([rc * Math.cos(lon), rc * Math.sin(lon), z]);
      }
      rings.push({ pts, kind: latDeg === 0 ? "eq" : "lat", lon0: 0 });
    }
    for (let lonDeg = 0; lonDeg < 180; lonDeg += 30) {
      const lon = (lonDeg * Math.PI) / 180;
      const pts = [];
      for (let k = 0; k <= 64; k++) {
        const a = (k / 64) * Math.PI * 2;
        pts.push([R_E * Math.cos(a) * Math.cos(lon), R_E * Math.cos(a) * Math.sin(lon), R_E * Math.sin(a)]);
      }
      rings.push({ pts, kind: lonDeg === 0 ? "prime" : "lon", lon0: lon });
    }
    return rings;
  }

  const GRAT_RINGS = buildWireframe();

  // Deterministic starfield
  const STARS = [];
  let _seed = 4219;
  function _rand() {
    _seed = (_seed * 16807) % 2147483647;
    return (_seed - 1) / 2147483646;
  }
  for (let i = 0; i < 85; i++) {
    STARS.push({ x: _rand(), y: _rand(), r: 0.6 + _rand() * 1.1, a: 0.16 + _rand() * 0.42 });
  }

  class InteractiveOrbitViewport {
    constructor(container, opts = {}) {
      this.container = container;
      this.mode = opts.defaultMode || "3d";
      this.buttons = opts.buttons || [["3D View", "3d"]];
      this.enableScrub = Boolean(opts.enableScrub);
      this.onLiveScrub = opts.onLiveScrub || null;
      this.onDragCommit = opts.onDragCommit || null;

      this.scene = null;
      this.active = false;
      this.playing = false;
      this.animTSim = 0.0;
      this.animPhase = 0.0;
      this.gmstRad = 0.0;
      this.spinEarth = true;
      this.warpStr = WARP_OPTIONS[0];
      this._elemHoverX = null;

      // Camera
      this.yaw = 0.65;
      this.pitch = 0.42;
      this.zoom = 1.0;
      this.panX = 0.0;
      this.panY = 0.0;

      // Pointer drag state
      this.dragMode = null; // "orbit" | "pan" | "scrub"
      this.lastX = 0;
      this.lastY = 0;
      this.lastScPos = null; // screen [x, y] of spacecraft for hit testing

      // FPS tracking
      this._lastFrame = performance.now();
      this._fpsAcc = 0;
      this._fpsCnt = 0;
      this._fpsVal = 60;

      this._buildUI();
      this._bindEvents();
      this._layoutCanvases();
    }

    _buildUI() {
      this.container.classList.add("vp-root");
      this.container.innerHTML = "";

      // Top HUD toolbar
      this.hudBar = document.createElement("div");
      this.hudBar.className = "vp-hud";

      this.viewBtnGroup = document.createElement("div");
      this.viewBtnGroup.className = "vp-btn-group";
      this.viewBtnEls = {};
      this.buttons.forEach(([label, mode]) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "vp-btn" + (mode === this.mode ? " active" : "");
        b.textContent = label;
        b.addEventListener("click", () => this.setMode(mode));
        this.viewBtnGroup.appendChild(b);
        this.viewBtnEls[mode] = b;
      });
      this.hudBar.appendChild(this.viewBtnGroup);

      const rightHud = document.createElement("div");
      rightHud.className = "vp-right-hud";

      this.badgeEl = document.createElement("span");
      this.badgeEl.className = "vp-badge";
      rightHud.appendChild(this.badgeEl);

      for (const [lbl, snap] of [["3D Iso", "iso"], ["North", "north"], ["Equator", "eq"], ["Reset", "reset"]]) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "vp-btn vp-cam-btn";
        b.textContent = lbl;
        b.addEventListener("click", () => this.snapCamera(snap));
        rightHud.appendChild(b);
      }

      this.fpsEl = document.createElement("span");
      this.fpsEl.className = "vp-fps";
      this.fpsEl.textContent = "60 FPS";
      rightHud.appendChild(this.fpsEl);
      this.hudBar.appendChild(rightHud);
      this.container.appendChild(this.hudBar);

      // Canvas host
      this.host = document.createElement("div");
      this.host.className = "vp-canvas-host";

      this.c3d = document.createElement("canvas");
      this.c3d.className = "vp-canvas";
      this.ctx3d = this.c3d.getContext("2d");

      this.c2d = document.createElement("canvas");
      this.c2d.className = "vp-canvas";
      this.ctx2d = this.c2d.getContext("2d");

      this.host.appendChild(this.c3d);
      this.host.appendChild(this.c2d);
      this.container.appendChild(this.host);

      // Bottom Animation Transport Bar
      this.animBar = document.createElement("div");
      this.animBar.className = "vp-anim-bar";

      const leftAnim = document.createElement("div");
      leftAnim.className = "vp-btn-group";

      this.playBtn = document.createElement("button");
      this.playBtn.type = "button";
      this.playBtn.className = "vp-btn vp-play-btn";
      this.playBtn.textContent = "▶ Play Orbit";
      this.playBtn.addEventListener("click", () => this.togglePlay());
      leftAnim.appendChild(this.playBtn);

      const resetAnimBtn = document.createElement("button");
      resetAnimBtn.type = "button";
      resetAnimBtn.className = "vp-btn";
      resetAnimBtn.textContent = "⟲ Reset";
      resetAnimBtn.addEventListener("click", () => this.resetAnimation());
      leftAnim.appendChild(resetAnimBtn);

      this.warpSel = document.createElement("select");
      this.warpSel.className = "vp-select";
      WARP_OPTIONS.forEach((w) => {
        const opt = document.createElement("option");
        opt.value = w;
        opt.textContent = w;
        this.warpSel.appendChild(opt);
      });
      this.warpSel.addEventListener("change", () => (this.warpStr = this.warpSel.value));
      leftAnim.appendChild(this.warpSel);

      const spinLbl = document.createElement("label");
      spinLbl.className = "vp-spin-toggle";
      this.spinChk = document.createElement("input");
      this.spinChk.type = "checkbox";
      this.spinChk.checked = true;
      this.spinChk.addEventListener("change", () => (this.spinEarth = this.spinChk.checked));
      spinLbl.appendChild(this.spinChk);
      const spinSpan = document.createElement("span");
      spinSpan.textContent = "Spin Earth";
      spinLbl.appendChild(spinSpan);
      leftAnim.appendChild(spinLbl);

      this.animBar.appendChild(leftAnim);

      this.telemEl = document.createElement("div");
      this.telemEl.className = "vp-telem";
      this.telemEl.textContent = "t = +00:00:00";
      this.animBar.appendChild(this.telemEl);

      this.container.appendChild(this.animBar);
    }

    _bindEvents() {
      // 3D pointer interaction
      this.c3d.addEventListener("contextmenu", (e) => e.preventDefault());
      this.c3d.addEventListener("pointerdown", (e) => {
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        const rect = this.c3d.getBoundingClientRect();
        const lx = e.clientX - rect.left;
        const ly = e.clientY - rect.top;

        if (e.button === 2) {
          this.dragMode = "pan";
        } else if (
          this.enableScrub &&
          this.lastScPos &&
          Math.hypot(lx - this.lastScPos[0], ly - this.lastScPos[1]) < 16
        ) {
          this.dragMode = "scrub";
          this.pauseAnimation();
        } else {
          this.dragMode = "orbit";
        }
        this.c3d.setPointerCapture(e.pointerId);
      });

      this.c3d.addEventListener("pointermove", (e) => {
        const rect = this.c3d.getBoundingClientRect();
        const lx = e.clientX - rect.left;
        const ly = e.clientY - rect.top;
        if (!this.dragMode) {
          if (
            this.enableScrub &&
            this.lastScPos &&
            Math.hypot(lx - this.lastScPos[0], ly - this.lastScPos[1]) < 16
          ) {
            this.c3d.style.cursor = "pointer";
          } else {
            this.c3d.style.cursor = "grab";
          }
          return;
        }
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        if (this.dragMode === "orbit") {
          this.yaw -= dx * 0.008;
          this.pitch = Math.max(-1.48, Math.min(1.48, this.pitch + dy * 0.008));
        } else if (this.dragMode === "pan") {
          this.panX += dx;
          this.panY += dy;
        } else if (this.dragMode === "scrub" && this.scene && this.scene.orb) {
          this._scrubFromScreen(lx, ly);
        }
        this.redraw();
      });

      const endDrag = (e) => {
        if (this.dragMode === "scrub" && this.onDragCommit && this.scene && this.scene.orb) {
          this.onDragCommit(this.scene.orb.nu_deg);
        }
        this.dragMode = null;
        try {
          this.c3d.releasePointerCapture(e.pointerId);
        } catch (_) {}
      };
      this.c3d.addEventListener("pointerup", endDrag);
      this.c3d.addEventListener("pointercancel", endDrag);

      this.c3d.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          this.zoom = Math.max(0.3, Math.min(6.0, this.zoom * (e.deltaY < 0 ? 1.12 : 0.89)));
          this.redraw();
        },
        { passive: false }
      );

      this.c2d.addEventListener("pointermove", (e) => {
        if (this.mode !== "elements") return;
        const rect = this.c2d.getBoundingClientRect();
        this._elemHoverX = e.clientX - rect.left;
        this.redraw();
      });
      this.c2d.addEventListener("pointerleave", () => {
        if (this._elemHoverX !== null) {
          this._elemHoverX = null;
          this.redraw();
        }
      });

      document.addEventListener("sfd-worldmap-loaded", () => {
        if (this.active) this.redraw();
      });
      window.addEventListener("resize", () => {
        if (this.active) this.redraw();
      });
    }

    _scrubFromScreen(sx, sy) {
      const orb = this.scene.orb;
      if (!orb || orb.e >= 1.0) return;
      const w = this.c3d.clientWidth;
      const h = this.c3d.clientHeight;
      const cx = w * 0.5 + this.panX;
      const cy = h * 0.5 + this.panY;
      const scale = this._computeScale(w, h);
      let bestNu = orb.nu_deg;
      let bestD = 1e9;
      for (let nu = 0; nu < 360; nu += 2) {
        const rad = (nu * Math.PI) / 180;
        const p = (orb.a_km * (1 - orb.e * orb.e)) / Math.max(1e-6, 1 + orb.e * Math.cos(rad));
        const eci = pqwToEci(orb.raan_deg, orb.inc_deg, orb.argp_deg, p * Math.cos(rad), p * Math.sin(rad));
        const pr = this._project(eci, cx, cy, scale);
        const d = Math.hypot(pr[0] - sx, pr[1] - sy);
        if (d < bestD) {
          bestD = d;
          bestNu = nu;
        }
      }
      orb.nu_deg = bestNu;
      this.animTSim = 0;
      if (this.onLiveScrub) this.onLiveScrub(bestNu);
    }

    setMode(mode) {
      this.mode = mode;
      Object.entries(this.viewBtnEls).forEach(([m, el]) => {
        el.classList.toggle("active", m === mode);
      });
      this._layoutCanvases();
      this.redraw();
    }

    _layoutCanvases() {
      if (this.mode === "split") {
        this.host.classList.add("split");
        this.c3d.style.display = "block";
        this.c2d.style.display = "block";
      } else if (this.mode === "3d") {
        this.host.classList.remove("split");
        this.c3d.style.display = "block";
        this.c2d.style.display = "none";
      } else {
        this.host.classList.remove("split");
        this.c3d.style.display = "none";
        this.c2d.style.display = "block";
      }
    }

    setActive(active) {
      this.active = Boolean(active);
      if (this.active) {
        requestAnimationFrame(() => {
          this.redraw();
        });
      }
    }

    setScene(scene, resetAnim = false) {
      this.scene = scene;
      if (resetAnim) {
        this.animTSim = 0;
        this.animPhase = 0;
        this.gmstRad = 0;
      }
      if (scene && scene.badge !== undefined) {
        this.badgeEl.textContent = scene.badge;
      }
      this.redraw();
    }

    snapCamera(snap) {
      if (snap === "iso" || snap === "reset") {
        this.yaw = 0.65;
        this.pitch = 0.42;
        this.zoom = 1.0;
        this.panX = 0;
        this.panY = 0;
      } else if (snap === "north") {
        this.yaw = 0.0;
        this.pitch = 1.46;
      } else if (snap === "eq") {
        this.yaw = 0.0;
        this.pitch = 0.0;
      }
      this.redraw();
    }

    togglePlay() {
      if (this.playing) this.pauseAnimation();
      else this.playAnimation();
    }

    playAnimation() {
      this.playing = true;
      this.playBtn.textContent = "⏸ Pause";
      this.playBtn.classList.add("playing");
      this._lastFrame = performance.now();
    }

    pauseAnimation() {
      this.playing = false;
      this.playBtn.textContent = "▶ Play Orbit";
      this.playBtn.classList.remove("playing");
    }

    resetAnimation() {
      this.animTSim = 0;
      this.animPhase = 0;
      this.gmstRad = 0;
      this.redraw();
    }

    _getWarpFactor(refPeriodS) {
      const w = this.warpStr;
      if (w.startsWith("Auto")) return Math.max(1, refPeriodS / 12.0);
      if (w.startsWith("1x")) return 1;
      if (w.startsWith("60x")) return 60;
      if (w.startsWith("300x")) return 300;
      if (w.startsWith("1800x")) return 1800;
      if (w.startsWith("7200x")) return 7200;
      return Math.max(1, refPeriodS / 12.0);
    }

    tick(now) {
      if (!this.active) return;
      const dtWall = Math.min(0.06, Math.max(0.001, (now - this._lastFrame) / 1000));
      this._lastFrame = now;

      this._fpsAcc += 1 / dtWall;
      this._fpsCnt += 1;
      if (this._fpsCnt >= 18) {
        this._fpsVal = Math.round(this._fpsAcc / this._fpsCnt);
        this.fpsEl.textContent = `${Math.min(120, this._fpsVal)} FPS`;
        this._fpsAcc = 0;
        this._fpsCnt = 0;
      }

      if (this.playing && this.scene) {
        const refP = (this.scene.orb && this.scene.orb.period_s) || 5400;
        const warp = this._getWarpFactor(refP);
        const dtSim = dtWall * warp;
        this.animTSim += dtSim;
        if (this.scene.kind === "maneuver" || this.scene.kind === "prop") {
          this.animPhase = (this.animPhase + dtSim / Math.max(120, refP)) % 1.0;
        } else {
          this.animPhase = (this.animTSim / Math.max(1, refP)) % 1.0;
        }
        if (this.spinEarth) {
          this.gmstRad += dtSim * OMEGA_E;
        }
        this.redraw();
      }
    }

    _computeScale(w, h) {
      const maxR = (this.scene && this.scene.max_r_km) || R_E * 1.6;
      return (Math.min(w, h) * 0.41 * this.zoom) / Math.max(R_E * 1.2, maxR);
    }

    _project(p, cx, cy, scale) {
      const cyw = Math.cos(this.yaw), syw = Math.sin(this.yaw);
      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const x1 = p[0] * cyw - p[1] * syw;
      const y1 = p[0] * syw + p[1] * cyw;
      const z1 = p[2];
      const u = x1;
      const v = z1 * cp - y1 * sp;
      const d = y1 * cp + z1 * sp;
      const maxR = Math.max(R_E * 1.2, (this.scene && this.scene.max_r_km) || R_E * 2);
      const persp = 1 / Math.max(0.25, 1 - d / (maxR * 7.0));
      return [cx + u * scale * persp, cy - v * scale * persp, d];
    }

    _resolveAnimState() {
      const sc = this.scene;
      if (!sc || !sc.orb) return null;
      const orb = sc.orb;
      const a = orb.a_km;
      const e = orb.e;
      let nuRad = (orb.nu_deg * Math.PI) / 180;
      if (this.animTSim !== 0 && Number.isFinite(a) && Math.abs(a) > 10) {
        const n = Math.sqrt(MU / Math.pow(Math.abs(a), 3));
        const [, M0] = trueToEccAndMean(nuRad, e);
        const M = M0 + n * this.animTSim;
        if (e < 1.0) {
          const E = solveKepler(M, e);
          const sv = (Math.sqrt(1 - e * e) * Math.sin(E)) / (1 - e * Math.cos(E));
          const cv = (Math.cos(E) - e) / (1 - e * Math.cos(E));
          nuRad = Math.atan2(sv, cv);
        } else {
          const H = solveKepler(M, e);
          const sv = (Math.sqrt(e * e - 1) * Math.sinh(H)) / (e * Math.cosh(H) - 1);
          const cv = (e - Math.cosh(H)) / (e * Math.cosh(H) - 1);
          nuRad = Math.atan2(sv, cv);
        }
      }
      const pKm = e < 1 ? a * (1 - e * e) : Math.abs(a) * (e * e - 1);
      const rKm = pKm / Math.max(1e-6, 1 + e * Math.cos(nuRad));
      const px = rKm * Math.cos(nuRad);
      const py = rKm * Math.sin(nuRad);
      const eci = pqwToEci(orb.raan_deg, orb.inc_deg, orb.argp_deg, px, py);
      const vKmS = Math.sqrt(Math.max(0, MU * (2 / rKm - 1 / a)));
      const nuDeg = ((nuRad * 180) / Math.PI + 360) % 360;
      return {
        eci,
        pq: [px, py],
        rKm,
        altKm: rKm - R_E,
        vKmS,
        nuDeg,
        periodS: orb.period_s || 5400,
      };
    }

    _syncCanvasSize(canvas, ctx) {
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(120, Math.floor(rect.width));
      const h = Math.max(120, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return [w, h];
    }

    _buildOscPts(a, e, incDeg, raanDeg, argpDeg, nPts = 96) {
      if (!Number.isFinite(a) || a <= 0 || !Number.isFinite(e) || e >= 1.0) return [];
      const p = a * (1 - e * e);
      const pts = [];
      for (let k = 0; k <= nPts; k++) {
        const nu = (k / nPts) * Math.PI * 2;
        const r = p / Math.max(1e-6, 1 + e * Math.cos(nu));
        pts.push(pqwToEci(raanDeg, incDeg, argpDeg, r * Math.cos(nu), r * Math.sin(nu)));
      }
      return pts;
    }

    _resolveDynamicScene(animState) {
      const sc = this.scene;
      const orbits = (sc.orbits || []).slice();
      let scPos = animState ? animState.eci : null;
      let wakePts = null;
      let burnFlash = false;
      let telemText = animState
        ? `t = +${fmtHMS(this.animTSim)}  |  θ = ${animState.nuDeg.toFixed(1)}°  |  r = ${animState.rKm.toFixed(0)} km  |  h = ${animState.altKm.toFixed(0)} km  |  v = ${animState.vKmS.toFixed(2)} km/s`
        : `t = +${fmtHMS(this.animTSim)}`;

      if (sc.kind === "maneuver") {
        const p1 = sc.p1_anim || [];
        const p2 = sc.p2_anim || [];
        const arcs = sc.transfer_arcs && sc.transfer_arcs.length ? sc.transfer_arcs : (sc.transfer_arc && sc.transfer_arc.length ? [sc.transfer_arc] : []);
        const ph = this.animPhase;
        let phaseLbl = "Burn 1 Ready";
        if (!this.playing && ph === 0 && sc.burn0_pos) {
          scPos = sc.burn0_pos;
        } else if (ph < 0.25 && p1.length) {
          const f = ph / 0.25;
          const idx = Math.min(p1.length - 1, Math.floor(f * (p1.length - 1)));
          scPos = p1[idx];
          burnFlash = f > 0.9;
          phaseLbl = burnFlash ? "🔥 BURN 1 (Injection)" : "Initial Orbit";
        } else if (ph < 0.75 && arcs.length) {
          const f = (ph - 0.25) / 0.5;
          if (arcs.length === 1) {
            const arc = arcs[0];
            const idx = Math.min(arc.length - 1, Math.floor(f * (arc.length - 1)));
            scPos = arc[idx];
            wakePts = arc.slice(Math.max(0, idx - 18), idx + 1);
            burnFlash = f < 0.08 || f > 0.92;
            phaseLbl = burnFlash ? (f < 0.08 ? "🔥 BURN 1 (Injection)" : "🔥 BURN 2 (Circularize)") : "Transfer Arc";
          } else {
            if (f < 0.5) {
              const arc = arcs[0];
              const idx = Math.min(arc.length - 1, Math.floor((f / 0.5) * (arc.length - 1)));
              scPos = arc[idx];
              wakePts = arc.slice(Math.max(0, idx - 18), idx + 1);
              burnFlash = f < 0.08 || f > 0.45;
              phaseLbl = burnFlash ? (f < 0.08 ? "🔥 BURN 1" : "🔥 BURN 2 (Apoapsis)") : "Transfer Arc 1";
            } else {
              const arc = arcs[1];
              const idx = Math.min(arc.length - 1, Math.floor(((f - 0.5) / 0.5) * (arc.length - 1)));
              scPos = arc[idx];
              wakePts = arc.slice(Math.max(0, idx - 18), idx + 1);
              burnFlash = f < 0.55 || f > 0.92;
              phaseLbl = burnFlash ? (f < 0.55 ? "🔥 BURN 2 (Apoapsis)" : "🔥 BURN 3 (Insert)") : "Transfer Arc 2";
            }
          }
        } else if (p2.length) {
          const f = Math.min(1, Math.max(0, (ph - 0.75) / 0.25));
          const idx = Math.min(p2.length - 1, Math.floor(f * (p2.length - 1)));
          scPos = p2[idx];
          burnFlash = f < 0.08;
          phaseLbl = burnFlash ? "🔥 FINAL BURN" : "Target Orbit";
        }
        telemText = `Phase: ${phaseLbl}  |  Progress: ${(ph * 100).toFixed(0)}%  |  t = +${fmtHMS(this.animTSim)}`;
      } else if (sc.kind === "prop" && sc.elements && sc.elements.time_days && sc.elements.time_days.length) {
        const el = sc.elements;
        const n = el.time_days.length;
        const idx = Math.min(n - 1, Math.max(0, Math.round(this.animPhase * (n - 1))));
        const day = el.time_days[idx] ?? 0;
        const a = el.a_km[idx];
        const e = el.e[idx];
        const inc = el.inc_deg[idx];
        const raan = el.raan_deg[idx];
        const argp = el.argp_deg[idx];
        const hp = el.perigee_alt_km[idx];
        const oscPts = this._buildOscPts(a, e, inc, raan, argp, 96);
        if (oscPts.length) {
          orbits.push({ name: `Osculating (Day ${day.toFixed(0)})`, points: oscPts, color: "#f59e0b", dash: false, width: 2.3 });
          scPos = oscPts[(idx * 7) % oscPts.length];
        }
        telemText = `Day ${day.toFixed(1)} / ${(el.final_day || el.time_days[n - 1] || 0).toFixed(0)}  |  hₚ = ${(hp ?? 0).toFixed(1)} km  |  e = ${(e ?? 0).toFixed(5)}  |  Ω = ${(raan ?? 0).toFixed(1)}°`;
      }

      return { orbits, scPos, wakePts, burnFlash, telemText };
    }

    redraw() {
      if (!this.scene) return;
      const st = this._resolveAnimState();
      const dyn = this._resolveDynamicScene(st);
      this.telemEl.textContent = dyn.telemText;
      if (this.mode === "split" || this.mode === "3d") {
        this._draw3D(st, dyn);
      }
      if (this.mode === "split" || this.mode === "gt" || this.mode === "elements") {
        this._draw2D(st);
      }
    }

    _draw3D(animState, dyn) {
      const ctx = this.ctx3d;
      const [w, h] = this._syncCanvasSize(this.c3d, ctx);
      const dark = isDark();
      const activeOrbits = (dyn && dyn.orbits) || this.scene.orbits || [];

      ctx.fillStyle = dark ? "#070b14" : "#f8fafc";
      ctx.fillRect(0, 0, w, h);

      if (dark) {
        const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
        bg.addColorStop(0, "#101b33");
        bg.addColorStop(1, "#070b14");
        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, w, h);
        STARS.forEach((s) => {
          ctx.fillStyle = `rgba(226,232,240,${s.a})`;
          ctx.fillRect(s.x * w, s.y * h, s.r, s.r);
        });
      }

      const cx = w * 0.5 + this.panX;
      const cy = h * 0.5 + this.panY;
      const scale = this._computeScale(w, h);
      const earthPx = Math.max(4, R_E * scale);

      // Back orbit pass
      this._drawOrbitsPass(ctx, cx, cy, scale, false, activeOrbits);

      // Atmospheric glow + Shaded blue Earth sphere
      const glow = ctx.createRadialGradient(cx, cy, earthPx * 0.85, cx, cy, earthPx * 1.25);
      glow.addColorStop(0, dark ? "rgba(56,189,248,0.28)" : "rgba(59,130,246,0.22)");
      glow.addColorStop(1, "rgba(15,23,42,0)");
      ctx.beginPath();
      ctx.arc(cx, cy, earthPx * 1.25, 0, Math.PI * 2);
      ctx.fillStyle = glow;
      ctx.fill();

      const sphere = ctx.createRadialGradient(cx - earthPx * 0.35, cy - earthPx * 0.35, earthPx * 0.08, cx, cy, earthPx);
      if (dark) {
        sphere.addColorStop(0.0, "#60a5fa");
        sphere.addColorStop(0.45, "#2563eb");
        sphere.addColorStop(0.88, "#172554");
        sphere.addColorStop(1.0, "#0f172a");
      } else {
        sphere.addColorStop(0.0, "#dbeafe");
        sphere.addColorStop(0.5, "#93c5fd");
        sphere.addColorStop(1.0, "#3b82f6");
      }
      ctx.beginPath();
      ctx.arc(cx, cy, earthPx, 0, Math.PI * 2);
      ctx.fillStyle = sphere;
      ctx.fill();

      // Wireframe graticule (rotates with GMST when Spin Earth is active)
      const cg = Math.cos(this.gmstRad);
      const sg = Math.sin(this.gmstRad);
      GRAT_RINGS.forEach((ring) => {
        ctx.beginPath();
        let draw = false;
        for (let i = 0; i < ring.pts.length; i++) {
          const p = ring.pts[i];
          const rp = ring.kind === "lat" || ring.kind === "eq" ? p : [p[0] * cg - p[1] * sg, p[0] * sg + p[1] * cg, p[2]];
          const q = this._project(rp, cx, cy, scale);
          if (q[2] >= 0) {
            if (!draw) {
              ctx.moveTo(q[0], q[1]);
              draw = true;
            } else {
              ctx.lineTo(q[0], q[1]);
            }
          } else {
            draw = false;
          }
        }
        if (ring.kind === "eq") {
          ctx.strokeStyle = dark ? "rgba(191,219,254,0.62)" : "rgba(30,64,175,0.5)";
          ctx.lineWidth = 1.2;
        } else if (ring.kind === "prime") {
          ctx.strokeStyle = dark ? "rgba(250,204,21,0.45)" : "rgba(217,119,6,0.45)";
          ctx.lineWidth = 1.0;
        } else {
          ctx.strokeStyle = dark ? "rgba(147,197,253,0.22)" : "rgba(30,64,175,0.2)";
          ctx.lineWidth = 0.7;
        }
        ctx.stroke();
      });

      // ECI Axes
      const aLen = R_E * 1.55;
      const o = this._project([0, 0, 0], cx, cy, scale);
      ctx.font = "600 10.5px Segoe UI, sans-serif";
      for (const [vec, lbl, col] of [
        [[aLen, 0, 0], "X (ECI)", "#f87171"],
        [[0, aLen, 0], "Y (ECI)", "#4ade80"],
        [[0, 0, aLen], "Z (N)", "#60a5fa"],
      ]) {
        const e = this._project(vec, cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(o[0], o[1]);
        ctx.lineTo(e[0], e[1]);
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1.15;
        ctx.stroke();
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = col;
        ctx.fillText(lbl, e[0] + 4, e[1] + 3);
        ctx.globalAlpha = 1.0;
      }

      // Front orbit pass
      this._drawOrbitsPass(ctx, cx, cy, scale, true, activeOrbits);

      // Optional 3D Moon marker
      if (this.scene.moon && this.scene.moon.pos) {
        const mp = this._project(this.scene.moon.pos, cx, cy, scale);
        ctx.save();
        ctx.beginPath();
        ctx.arc(mp[0], mp[1], 7, 0, Math.PI * 2);
        ctx.fillStyle = "#cbd5e1";
        ctx.fill();
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = dark ? "#f8fafc" : "#0f172a";
        ctx.font = "bold 11px Segoe UI, sans-serif";
        ctx.fillText("Moon", mp[0] + 10, mp[1] + 4);
        ctx.restore();
      }

      // Markers (P, A, burns, obs)
      (this.scene.markers || []).forEach((m) => {
        const q = this._project(m.pos, cx, cy, scale);
        ctx.save();
        ctx.beginPath();
        if (m.marker === "D") {
          ctx.moveTo(q[0], q[1] - 6);
          ctx.lineTo(q[0] + 6, q[1]);
          ctx.lineTo(q[0], q[1] + 6);
          ctx.lineTo(q[0] - 6, q[1]);
          ctx.closePath();
        } else {
          ctx.arc(q[0], q[1], 5, 0, Math.PI * 2);
        }
        ctx.fillStyle = m.color || "#22c55e";
        ctx.fill();
        ctx.strokeStyle = dark ? "#0b1120" : "#ffffff";
        ctx.lineWidth = 1.3;
        ctx.stroke();
        ctx.font = "bold 11px Segoe UI, sans-serif";
        ctx.fillStyle = dark ? "#f8fafc" : "#0f172a";
        ctx.fillText(m.label || m.name || "", q[0] + 8, q[1] - 4);
        ctx.restore();
      });

      // Wake trail behind spacecraft during maneuver transfers
      if (dyn && dyn.wakePts && dyn.wakePts.length > 1) {
        ctx.save();
        ctx.beginPath();
        dyn.wakePts.forEach((p, idx) => {
          const q = this._project(p, cx, cy, scale);
          if (idx === 0) ctx.moveTo(q[0], q[1]);
          else ctx.lineTo(q[0], q[1]);
        });
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 3.2;
        ctx.globalAlpha = 0.72;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.stroke();
        ctx.restore();
      }

      // Live animated spacecraft
      const scPos = dyn ? dyn.scPos : animState ? animState.eci : null;
      if (scPos) {
        const sq = this._project(scPos, cx, cy, scale);
        this.lastScPos = [sq[0], sq[1]];
        ctx.save();
        if (dyn && dyn.burnFlash) {
          // Impulsive burn burst flash
          ctx.beginPath();
          ctx.arc(sq[0], sq[1], 19, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(249, 115, 22, 0.36)";
          ctx.fill();
          ctx.beginPath();
          ctx.arc(sq[0], sq[1], 12, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(sq[0], sq[1], 11, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(250, 204, 21, 0.30)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(sq[0], sq[1], 5.2, 0, Math.PI * 2);
        ctx.fillStyle = dyn && dyn.burnFlash ? "#fb923c" : "#facc15";
        ctx.fill();
        ctx.strokeStyle = "#0b1120";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      } else {
        this.lastScPos = null;
      }

      // Legend overlay
      const orbs = activeOrbits;
      if (orbs.length) {
        const lh = 16 * orbs.length + 12;
        ctx.fillStyle = dark ? "rgba(15,23,42,0.78)" : "rgba(255,255,255,0.86)";
        ctx.strokeStyle = dark ? "rgba(51,65,85,0.8)" : "rgba(203,213,225,0.9)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(10, 10, 195, lh, 7);
        ctx.fill();
        ctx.stroke();
        ctx.font = "600 10.5px Segoe UI, sans-serif";
        orbs.forEach((o, i) => {
          const y = 24 + i * 16;
          ctx.save();
          ctx.strokeStyle = o.color;
          ctx.lineWidth = o.width || 2;
          if (o.dash) ctx.setLineDash([5, 3]);
          ctx.beginPath();
          ctx.moveTo(18, y - 3);
          ctx.lineTo(36, y - 3);
          ctx.stroke();
          ctx.restore();
          ctx.fillStyle = dark ? "#e2e8f0" : "#0f172a";
          ctx.fillText(o.name, 42, y);
        });
      }

      // Controls hint
      ctx.font = "500 10.5px Segoe UI, sans-serif";
      ctx.fillStyle = dark ? "rgba(148,163,184,0.85)" : "rgba(71,85,105,0.9)";
      const hint = this.enableScrub
        ? "Left-drag rotate · Drag yellow dot to scrub θ · Right-drag pan · Scroll zoom"
        : "Left-drag rotate · Right-drag pan · Scroll zoom";
      ctx.fillText(hint, 12, h - 10);
    }

    _drawOrbitsPass(ctx, cx, cy, scale, frontPass, orbitList) {
      (orbitList || this.scene.orbits || []).forEach((orb) => {
        const pts = orb.points;
        if (!pts || pts.length < 2) return;
        ctx.save();
        ctx.strokeStyle = orb.color || "#38bdf8";
        ctx.lineWidth = orb.width || 2.2;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (orb.dash) ctx.setLineDash([7, 5]);
        ctx.globalAlpha = frontPass ? 0.96 : 0.3;
        let prev = this._project(pts[0], cx, cy, scale);
        for (let i = 1; i < pts.length; i++) {
          const cur = this._project(pts[i], cx, cy, scale);
          const isFront = (prev[2] + cur[2]) * 0.5 >= 0;
          if (isFront === frontPass) {
            ctx.beginPath();
            ctx.moveTo(prev[0], prev[1]);
            ctx.lineTo(cur[0], cur[1]);
            ctx.stroke();
          }
          prev = cur;
        }
        ctx.restore();
      });
    }

    _draw2D(animState) {
      const ctx = this.ctx2d;
      const [w, h] = this._syncCanvasSize(this.c2d, ctx);
      const dark = isDark();

      if (this.mode === "gt") {
        this._drawGroundTrack(ctx, w, h, dark, animState);
      } else if (this.mode === "elements") {
        this._drawElements(ctx, w, h, dark);
      } else {
        this._drawPerifocal(ctx, w, h, dark, animState);
      }
    }

    _drawPerifocal(ctx, w, h, dark, animState) {
      ctx.fillStyle = dark ? "#0b1120" : "#f8fafc";
      ctx.fillRect(0, 0, w, h);

      const pq = this.scene.pq;
      if (!pq || !pq.active || !pq.active.length) return;

      let maxR = R_E * 1.4;
      const scan = (arr) => {
        if (!arr) return;
        for (const pt of arr) {
          maxR = Math.max(maxR, Math.abs(pt[0]), Math.abs(pt[1]));
        }
      };
      scan(pq.active);
      scan(pq.ref);
      scan(pq.moon_pert);
      maxR *= 1.15;

      const cx = w * 0.5;
      const cy = h * 0.52;
      const sc = (Math.min(w, h) * 0.42) / maxR;

      // Grid crosshairs
      ctx.strokeStyle = dark ? "#1e293b" : "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(20, cy);
      ctx.lineTo(w - 20, cy);
      ctx.moveTo(cx, 32);
      ctx.lineTo(cx, h - 20);
      ctx.stroke();

      ctx.font = "bold 11.5px Segoe UI, sans-serif";
      ctx.fillStyle = dark ? "#93c5fd" : "#1e3a8a";
      ctx.fillText("2D Perifocal Plane (P, Q)", 12, 20);
      ctx.font = "10.5px Consolas, monospace";
      ctx.fillStyle = dark ? "#64748b" : "#475569";
      ctx.fillText("+P (Perigee)", w - 82, cy - 6);
      ctx.fillText("+Q", cx + 6, 44);

      const drawCurve = (arr, color, dash, lw) => {
        if (!arr || arr.length < 2) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        arr.forEach((p, idx) => {
          const sx = cx + p[0] * sc;
          const sy = cy - p[1] * sc;
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
        ctx.restore();
      };

      // Earth circle
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(3, R_E * sc), 0, Math.PI * 2);
      ctx.fillStyle = dark ? "#1d4ed8" : "#60a5fa";
      ctx.fill();
      ctx.strokeStyle = dark ? "#93c5fd" : "#1e40af";
      ctx.lineWidth = 1;
      ctx.stroke();

      if (pq.ref) drawCurve(pq.ref, "#64748b", true, 1.5);
      drawCurve(pq.active, pq.moon_pert ? "#38bdf8" : "#f43f5e", Boolean(pq.moon_pert), pq.moon_pert ? 1.6 : 2.2);
      if (pq.moon_pert) drawCurve(pq.moon_pert, "#f43f5e", false, 2.2);

      // Animated spacecraft dot
      if (animState) {
        const sx = cx + animState.pq[0] * sc;
        const sy = cy - animState.pq[1] * sc;
        ctx.beginPath();
        ctx.arc(sx, sy, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#facc15";
        ctx.fill();
        ctx.strokeStyle = "#0b1120";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    }

    _drawGroundTrack(ctx, w, h, dark, animState) {
      ctx.fillStyle = dark ? "#0b1120" : "#f8fafc";
      ctx.fillRect(0, 0, w, h);

      const padL = 42, padR = 16, padT = 30, padB = 26;
      const mw = Math.max(100, w - padL - padR);
      const mh = Math.max(80, h - padT - padB);
      const toX = (lon) => padL + ((lon + 180) / 360) * mw;
      const toY = (lat) => padT + ((90 - lat) / 180) * mh;

      // Natural Earth background
      if (worldMapLoaded) {
        ctx.save();
        ctx.globalAlpha = dark ? 0.85 : 0.96;
        ctx.drawImage(worldMapImg, padL, padT, mw, mh);
        ctx.restore();
      } else {
        ctx.fillStyle = dark ? "#10203a" : "#dbeafe";
        ctx.fillRect(padL, padT, mw, mh);
      }

      // Lat/Lon grid
      ctx.strokeStyle = dark ? "rgba(148,163,184,0.22)" : "rgba(51,65,85,0.22)";
      ctx.lineWidth = 0.8;
      ctx.font = "10px Consolas, monospace";
      ctx.fillStyle = dark ? "#94a3b8" : "#334155";
      for (let lon = -180; lon <= 180; lon += 60) {
        const x = toX(lon);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + mh);
        ctx.stroke();
        ctx.fillText(`${lon}°`, x - 12, padT + mh + 14);
      }
      for (let lat = -90; lat <= 90; lat += 30) {
        const y = toY(lat);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + mw, y);
        ctx.stroke();
        ctx.fillText(`${lat}°`, 6, y + 3);
      }

      const drawTrack = (lats, lons, color, dash, lw) => {
        if (!lats || !lons || lats.length < 2) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        let moved = false;
        for (let i = 0; i < Math.min(lats.length, lons.length); i++) {
          if (lats[i] == null || lons[i] == null) {
            moved = false;
            continue;
          }
          if (i > 0 && lons[i - 1] != null && Math.abs(lons[i] - lons[i - 1]) > 180) {
            moved = false;
          }
          const x = toX(lons[i]);
          const y = toY(lats[i]);
          if (!moved) {
            ctx.moveTo(x, y);
            moved = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
        ctx.restore();
      };

      if (this.scene.ref_gt_lats && this.scene.ref_gt_lons) {
        drawTrack(this.scene.ref_gt_lats, this.scene.ref_gt_lons, "#94a3b8", true, 1.5);
      }
      drawTrack(this.scene.gt_lats, this.scene.gt_lons, "#38bdf8", false, 2.0);
      if (this.scene.moon && this.scene.moon.gt_lat) {
        drawTrack(this.scene.moon.gt_lat, this.scene.moon.gt_lon, "#f43f5e", false, 2.0);
        // Sublunar point
        const mx = toX(this.scene.moon.sublunar_lon);
        const my = toY(this.scene.moon.sublunar_lat);
        ctx.beginPath();
        ctx.arc(mx, my, 6, 0, Math.PI * 2);
        ctx.fillStyle = "#e2e8f0";
        ctx.fill();
        ctx.strokeStyle = "#0f172a";
        ctx.stroke();
        ctx.fillStyle = "#facc15";
        ctx.font = "bold 10.5px Segoe UI, sans-serif";
        ctx.fillText("Sublunar", mx + 8, my + 3);
      }

      // Live spacecraft marker + visibility footprint
      if (this.scene.gt_lats && this.scene.gt_lats.length) {
        const periodS = (animState && animState.periodS) || 5400;
        const frac = this.animTSim === 0 ? 0 : ((this.animTSim / (periodS * 3)) % 1.0 + 1.0) % 1.0;
        const idx = Math.min(this.scene.gt_lats.length - 1, Math.floor(frac * (this.scene.gt_lats.length - 1)));
        const lat = this.scene.gt_lats[idx];
        const lon = this.scene.gt_lons[idx];
        if (lat != null && lon != null) {
          const sx = toX(lon);
          const sy = toY(lat);
          const alt = (animState && animState.altKm) || this.scene.gt_alt_km || 420;
          const rhoDeg = (Math.acos(Math.max(-1, Math.min(1, R_E / (R_E + Math.max(0, alt))))) * 180) / Math.PI;
          const rPx = (rhoDeg / 360) * mw;
          ctx.beginPath();
          ctx.arc(sx, sy, Math.max(6, rPx), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(250,204,21,0.16)";
          ctx.fill();
          ctx.strokeStyle = "rgba(250,204,21,0.6)";
          ctx.lineWidth = 1.2;
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(sx, sy, 4.8, 0, Math.PI * 2);
          ctx.fillStyle = "#facc15";
          ctx.fill();
          ctx.strokeStyle = "#0b1120";
          ctx.stroke();
        }
      }

      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillStyle = dark ? "#e2e8f0" : "#0f172a";
      ctx.fillText(this.scene.gt_title || "2D Spacecraft Ground Track", padL, 19);
    }

    _drawElements(ctx, w, h, dark) {
      ctx.fillStyle = dark ? "#070b14" : "#f8fafc";
      ctx.fillRect(0, 0, w, h);

      const el = this.scene.elements;
      if (!el || !el.time_days || !el.time_days.length) {
        ctx.fillStyle = dark ? "#94a3b8" : "#475569";
        ctx.font = "13px Segoe UI, sans-serif";
        ctx.fillText("Click Simulate Evolution to view orbital element history.", 24, 42);
        return;
      }

      const t = el.time_days;
      const tMax = Math.max(1e-6, t[t.length - 1]);
      const bgCard = dark ? "#111827" : "#ffffff";
      const fgTxt = dark ? "#e2e8f0" : "#0f172a";
      const gridCol = dark ? "#1e293b" : "#e2e8f0";
      const borderCol = dark ? "#334155" : "#cbd5e1";
      const tickCol = dark ? "#94a3b8" : "#475569";

      const specs = [
        {
          title: "Altitude Evolution (km)",
          series: [
            ["Apogee", el.apogee_alt_km || el.a_km, "#38bdf8"],
            ["Perigee", el.perigee_alt_km, "#f43f5e"],
          ],
        },
        { title: "Eccentricity (e)", series: [["e", el.e, "#22c55e"]] },
        { title: "Inclination (deg)", series: [["i", el.inc_deg, "#a855f7"]] },
        {
          title: "RAAN & Arg. Perigee (deg)",
          series: [
            ["RAAN", el.raan_deg, "#f97316"],
            ["ArgP", el.argp_deg, "#06b6d4"],
          ],
        },
      ];

      const pw = (w - 30) / 2.0;
      const ph = (h - 30) / 2.0;
      const playFrac = this.playing || this.animPhase > 0.0 ? this.animPhase : null;

      specs.forEach((sp, idx) => {
        const col = idx % 2;
        const row = Math.floor(idx / 2);
        const x0 = 10 + col * (pw + 10);
        const y0 = 10 + row * (ph + 10);

        ctx.fillStyle = bgCard;
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(x0, y0, pw, ph, 7);
        ctx.fill();
        ctx.stroke();

        ctx.font = "bold 11.5px Segoe UI, sans-serif";
        ctx.fillStyle = fgTxt;
        ctx.fillText(sp.title, x0 + 10, y0 + 17);

        const gx0 = x0 + 52, gy0 = y0 + 28, gx1 = x0 + pw - 12, gy1 = y0 + ph - 22;
        if (gx1 <= gx0 + 20 || gy1 <= gy0 + 20) return;

        const allY = [];
        sp.series.forEach(([, arr]) => {
          if (!arr) return;
          for (const v of arr) {
            if (v != null && Number.isFinite(v)) allY.push(v);
          }
        });
        if (!allY.length) return;
        let ymin = Math.min(...allY);
        let ymax = Math.max(...allY);
        if (Math.abs(ymax - ymin) < 1e-9) {
          ymin -= 0.5;
          ymax += 0.5;
        } else {
          const padY = 0.08 * (ymax - ymin);
          ymin -= padY;
          ymax += padY;
        }

        // 5 horizontal gridlines + y tick labels
        ctx.font = "9.5px Consolas, monospace";
        for (let g = 0; g < 5; g++) {
          const frac = g / 4.0;
          const gy = gy1 - frac * (gy1 - gy0);
          ctx.beginPath();
          ctx.moveTo(gx0, gy);
          ctx.lineTo(gx1, gy);
          ctx.strokeStyle = gridCol;
          ctx.lineWidth = 0.9;
          ctx.stroke();
          const yv = ymin + frac * (ymax - ymin);
          ctx.fillStyle = tickCol;
          ctx.textAlign = "right";
          ctx.fillText(yv.toPrecision(3), gx0 - 5, gy + 3);
        }
        ctx.textAlign = "left";

        // Series lines + top-right legend labels
        let lx = x0 + pw - 12;
        sp.series.forEach(([sName, arr, scol]) => {
          if (!arr) return;
          ctx.beginPath();
          let started = false;
          for (let i = 0; i < Math.min(t.length, arr.length); i++) {
            if (arr[i] == null || !Number.isFinite(arr[i])) continue;
            const px = gx0 + (t[i] / tMax) * (gx1 - gx0);
            const py = gy1 - ((arr[i] - ymin) / (ymax - ymin)) * (gy1 - gy0);
            if (!started) {
              ctx.moveTo(px, py);
              started = true;
            } else {
              ctx.lineTo(px, py);
            }
          }
          ctx.strokeStyle = scol;
          ctx.lineWidth = 1.9;
          ctx.stroke();

          ctx.font = "bold 10.5px Segoe UI, sans-serif";
          ctx.fillStyle = scol;
          ctx.textAlign = "right";
          ctx.fillText(sName, lx, y0 + 17);
          lx -= 54;
        });
        ctx.textAlign = "left";

        // Playhead / hover vertical cursor
        let hxFrac = null;
        if (this._elemHoverX !== null && this._elemHoverX >= gx0 && this._elemHoverX <= gx1) {
          hxFrac = (this._elemHoverX - gx0) / (gx1 - gx0);
        } else if (playFrac !== null) {
          hxFrac = playFrac;
        }
        if (hxFrac !== null) {
          hxFrac = Math.max(0, Math.min(1, hxFrac));
          const cxLine = gx0 + hxFrac * (gx1 - gx0);
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(cxLine, gy0);
          ctx.lineTo(cxLine, gy1);
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 1.3;
          ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.restore();
          const sIdx = Math.min(t.length - 1, Math.max(0, Math.round(hxFrac * (t.length - 1))));
          const valTxt =
            `Day ${t[sIdx].toFixed(1)}: ` +
            sp.series.map(([sn, arr]) => `${sn}=${(arr && arr[sIdx] != null ? arr[sIdx] : 0).toPrecision(3)}`).join(", ");
          ctx.font = "bold 9.5px Consolas, monospace";
          ctx.fillStyle = dark ? "#fbbf24" : "#b45309";
          ctx.fillText(valTxt, gx0 + 4, gy1 + 14);
        } else {
          ctx.font = "9.5px Consolas, monospace";
          ctx.fillStyle = tickCol;
          ctx.fillText(`${t[0].toFixed(0)} d`, gx0, gy1 + 14);
          ctx.textAlign = "right";
          ctx.fillText(`${tMax.toFixed(0)} d`, gx1, gy1 + 14);
          ctx.textAlign = "left";
        }
      });
    }
  }

  window.InteractiveOrbitViewport = InteractiveOrbitViewport;
})();
