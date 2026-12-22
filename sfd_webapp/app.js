/* Frontend Controller — Complete 1-to-1 Carbon Copy of sfdversion1/app.py */
(function () {
  "use strict";

  const SID_KEY = "sfd_orbit_planner_sid";
  let SID = localStorage.getItem(SID_KEY) || "";
  let currentTab = "tab1";
  let activeWorkTab = "tab1";
  let calcZoom = 1.0;
  let reportView = "latex";
  let cachedReport = { latex: "", text: "" };
  let tab6LoadedOnce = false;
  let tabLoaded = { tab1: false, tab2: false, tab3: false, tab4: false, tab5: false };

  const TAB_LABELS = {
    tab1: "Working Tab: 1. Flight Path & Two-Body",
    tab2: "Working Tab: 2. Orbit Determination",
    tab3: "Working Tab: 3. Time of Flight",
    tab4: "Working Tab: 4. Orbital Maneuvers",
    tab5: "Working Tab: 5. Perturbations & Propagation",
  };

  const T1_FIELDS = [
    "r_km", "h_now_km", "v_km_s", "gamma_deg",
    "a_km", "e", "hp_km", "ha_km", "period_min",
    "inc_deg", "raan_deg", "argp_deg", "nu_deg",
  ];
  const T2_OUTS = ["r_mag", "v_mag", "a_km", "e", "hp_km", "ha_km", "period_min", "inc_deg", "raan_deg", "argp_deg", "nu_deg", "energy"];
  const T3_IN = ["a_km", "e", "inc_deg", "raan_deg", "argp_deg", "nu1_deg", "dt_min", "nu2_deg"];
  const T3_OUTS = ["period_min", "revs", "r1_km", "v1_km_s", "r2_km", "v2_km_s", "E2_deg", "M2_deg", "gamma2_deg", "energy"];
  const T4_IN = ["alt1", "inc1", "alt2", "inc2", "mass", "isp", "rb", "phase"];
  const T4_OUTS = ["dv1_ms", "dv2_ms", "dv_tot_ms", "plane_deg", "at_km", "et", "tof_min", "veff_ms", "fuel_kg", "mf_kg"];
  const T5_IN = ["hp_km", "ha_km", "inc_deg", "argp_deg", "raan_deg", "days", "mass", "cd", "area", "cr"];
  const T5_OUTS = ["cb", "a_drag", "raan_j2", "argp_j2", "raan_moon", "da_km", "hp_end", "raan_end"];

  const viewports = {};

  function toast(msg, isError = false) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.className = "toast show" + (isError ? " error" : "");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("show"), isError ? 4200 : 2200);
  }

  async function api(path, opts = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
    if (SID) headers["X-Session-ID"] = SID;
    let res = await fetch(path, Object.assign({}, opts, { headers }));
    // Retry once on transient Render free-tier cold-wake 502/503 responses.
    if (res.status === 502 || res.status === 503) {
      await new Promise((r) => setTimeout(r, 2500));
      res = await fetch(path, Object.assign({}, opts, { headers }));
    }
    const newSid = res.headers.get("X-Session-ID");
    if (newSid) {
      SID = newSid;
      localStorage.setItem(SID_KEY, SID);
    }
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (j.detail) detail = j.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function hasKatex() {
    return typeof window.katex !== "undefined" && typeof window.katex.renderToString === "function";
  }

  function katexSafe(tex, displayMode = false) {
    let clean = String(tex || "").trim();
    if (!clean) return "";
    // Fix bare superscripts right after TeX spacing commands (e.g. \;^\circ -> \;{}^\circ)
    clean = clean.replace(/(\\[;,! ]|\\quad|\\qquad)\s*\^/g, "$1{}^");
    clean = clean.replace(/^\^/, "{}^");
    if (!hasKatex()) return escapeHtml(clean);
    try {
      return window.katex.renderToString(clean, {
        displayMode,
        throwOnError: false,
        strict: false,
        trust: false,
      });
    } catch (_) {
      return escapeHtml(clean);
    }
  }

  function renderInlineMathHtml(raw) {
    const s = String(raw || "");
    if (!s.includes("$")) return escapeHtml(s);
    // Split preserving $...$ inline math tokens
    return s
      .split(/(\$[^$]+\$)/g)
      .map((part) => {
        if (part.length >= 2 && part.startsWith("$") && part.endsWith("$")) {
          return katexSafe(part.slice(1, -1), false);
        }
        return escapeHtml(part);
      })
      .join("");
  }

  function renderStaticTexLabels() {
    if (!hasKatex()) return;
    document.querySelectorAll("[data-tex]").forEach((el) => {
      const tex = el.getAttribute("data-tex");
      if (tex) {
        el.innerHTML = katexSafe(tex, false);
      }
    });
  }

  function renderCalcBox(elId, blocks, fallbackText) {
    const el = document.getElementById(elId);
    if (!el) return;
    if (Array.isArray(blocks) && blocks.length > 0) {
      el.innerHTML = "";
      blocks.forEach((blk) => {
        if (blk.type === "subsection") {
          const hdr = document.createElement("div");
          hdr.className = "calc-subhdr";
          hdr.innerHTML = `<span>${renderInlineMathHtml(blk.title)}</span>`;
          el.appendChild(hdr);
        } else if (blk.type === "text") {
          const p = document.createElement("div");
          p.className = "calc-text";
          p.innerHTML = renderInlineMathHtml(blk.text);
          el.appendChild(p);
        } else if (blk.type === "eq") {
          const card = document.createElement("div");
          card.className = "calc-eq-card";
          const parts = String(blk.tex || "")
            .split("\\qquad")
            .map((p) => p.trim().replace(/,+$/, ""))
            .filter(Boolean);
          parts.forEach((pTex) => {
            const line = document.createElement("div");
            line.className = "calc-eq-line";
            line.innerHTML = katexSafe(pTex, true);
            card.appendChild(line);
          });
          el.appendChild(card);
        } else if (blk.type === "table") {
          const wrap = document.createElement("div");
          wrap.className = "calc-table-card";
          const headers = blk.headers || [];
          const isCoupled = headers.length === 2 && headers[0] === "Coupled Quantity" && headers[1] === "Transition & Delta";
          const tbl = document.createElement("table");
          const thead = document.createElement("thead");
          const htr = document.createElement("tr");
          headers.forEach((h) => {
            const th = document.createElement("th");
            th.innerHTML = renderInlineMathHtml(h);
            htr.appendChild(th);
          });
          thead.appendChild(htr);
          tbl.appendChild(thead);
          const tbody = document.createElement("tbody");
          (blk.rows || []).forEach((row) => {
            const tr = document.createElement("tr");
            row.forEach((cell, cIdx) => {
              const td = document.createElement("td");
              if (isCoupled && cIdx > 0) td.className = "changed-cell";
              td.innerHTML = renderInlineMathHtml(cell);
              tr.appendChild(td);
            });
            tbody.appendChild(tr);
          });
          tbl.appendChild(tbody);
          wrap.appendChild(tbl);
          el.appendChild(wrap);
        }
      });
      return;
    }

    const lines = String(fallbackText || "").split("\n");
    el.innerHTML = `<div class="calc-fallback">${lines
      .map((line) => {
        const esc = escapeHtml(line);
        const st = line.trim();
        if (st.includes("COUPLED PARAMETER IMPACT") || st.includes("->")) {
          return `<span class="imp-hdr">${esc}</span>`;
        }
        if (st.startsWith("[") && st.endsWith("]")) {
          return `<span class="sec-hdr">${esc}</span>`;
        }
        return esc;
      })
      .join("\n")}</div>`;
  }

  function renderLatexPreview() {
    const el = document.getElementById("t6Preview");
    if (reportView === "text") {
      el.textContent = cachedReport.text || "";
      return;
    }
    const lines = String(cachedReport.latex || "").split("\n");
    el.innerHTML = lines
      .map((line) => {
        const st = line.trim();
        const esc = escapeHtml(line);
        if (st.startsWith("\\section") || st.startsWith("\\subsection")) {
          return `<span class="tex-hdr">${esc}</span>`;
        }
        if (st.startsWith("\\begin") || st.startsWith("\\end")) {
          return `<span class="tex-env">${esc}</span>`;
        }
        if (st.startsWith("\\")) {
          return `<span class="tex-cmd">${esc}</span>`;
        }
        return `<span class="tex-math">${esc}</span>`;
      })
      .join("\n");
  }

  function applyFieldHighlights(prefix, keys, edited, changed) {
    const ed = new Set(edited || []);
    const ch = new Set(changed || []);
    keys.forEach((k) => {
      const el = document.getElementById(prefix + k);
      if (!el) return;
      el.classList.remove("edited", "changed");
      if (ed.has(k)) el.classList.add("edited");
      else if (ch.has(k)) el.classList.add("changed");
    });
  }

  function fillSelect(selId, items, defaultVal) {
    const sel = document.getElementById(selId);
    sel.innerHTML = "";
    items.forEach((item) => {
      const opt = document.createElement("option");
      if (typeof item === "string") {
        opt.value = item;
        opt.textContent = item;
      } else {
        opt.value = item.value;
        opt.textContent = item.label;
      }
      sel.appendChild(opt);
    });
    if (defaultVal !== undefined) sel.value = defaultVal;
  }

  // --- Update UI from Backend Payloads ---
  function applyTab1(data) {
    document.getElementById("t1Preset").value = data.preset;
    document.getElementById("t1PresetDesc").textContent = data.preset_description || "";
    T1_FIELDS.forEach((k) => {
      const el = document.getElementById("t1-" + k);
      if (el && data.fields[k] !== undefined) el.value = data.fields[k];
    });
    applyFieldHighlights("t1-", T1_FIELDS, data.edited_keys, data.changed_keys);
    const c = data.constants;
    const bar = document.getElementById("t1ConstantsBar");
    const constTex = `\\xi = ${c.energy.toFixed(2)}\\ \\mathrm{km^2/s^2} \\quad h = ${c.h_mom.toFixed(0)} \\quad v_{\\mathrm{circ}} = ${c.v_circ.toFixed(2)} \\quad v_{\\mathrm{esc}} = ${c.v_esc.toFixed(2)}\\ \\mathrm{km/s}`;
    bar.innerHTML = hasKatex()
      ? katexSafe(constTex, false)
      : `&xi; = ${c.energy.toFixed(2)} km&sup2;/s&sup2; &nbsp; h = ${c.h_mom.toFixed(0)} &nbsp; v<sub>circ</sub> = ${c.v_circ.toFixed(2)} &nbsp; v<sub>esc</sub> = ${c.v_esc.toFixed(2)} km/s`;
    bar.classList.toggle("changed", Boolean(data.const_changed));
    document.getElementById("t1NuSlider").value = Math.round(data.nu_deg);
    document.getElementById("t1NuSliderVal").textContent = `${Math.round(data.nu_deg)}°`;
    document.getElementById("t1MoonToggle").checked = Boolean(data.moon_enabled);
    document.getElementById("t1OverlayPrev").checked = Boolean(data.compare_prev);
    renderCalcBox("calc-body-tab1", data.calc_blocks, data.steps_text);
    viewports.tab1.setScene(data.scene, false);
    tabLoaded.tab1 = true;
  }

  function applyTab2(data) {
    document.getElementById("t2Preset").value = data.preset;
    document.getElementById("t2Method").value = data.method;
    ["r1", "v_or_r2", "r3_or_dt"].forEach((k) => {
      document.getElementById("t2-" + k).value = data.inputs[k] ?? "";
    });
    applyFieldHighlights("t2-", ["r1", "v_or_r2", "r3_or_dt"], data.edited_in, []);
    T2_OUTS.forEach((k) => {
      const el = document.getElementById("t2o-" + k);
      if (el) el.textContent = data.outputs[k] ?? "—";
    });
    applyFieldHighlights("t2o-", T2_OUTS, [], data.changed_out);
    renderCalcBox("calc-body-tab2", data.calc_blocks, data.steps_text);
    viewports.tab2.setScene(data.scene, false);
    tabLoaded.tab2 = true;
  }

  function applyTab3(data) {
    document.getElementById("t3Preset").value = data.preset;
    T3_IN.forEach((k) => {
      document.getElementById("t3-" + k).value = data.inputs[k] ?? "";
    });
    applyFieldHighlights("t3-", T3_IN, data.edited_in, data.changed_in);
    T3_OUTS.forEach((k) => {
      const el = document.getElementById("t3o-" + k);
      if (el) el.textContent = data.outputs[k] ?? "—";
    });
    applyFieldHighlights("t3o-", T3_OUTS, [], data.changed_out);
    renderCalcBox("calc-body-tab3", data.calc_blocks, data.steps_text);
    viewports.tab3.setScene(data.scene, true);
    tabLoaded.tab3 = true;
  }

  function applyTab4(data) {
    document.getElementById("t4Type").value = data.maneuver_type;
    document.getElementById("t4InitPreset").value = data.init_preset;
    document.getElementById("t4TargPreset").value = data.targ_preset;
    document.getElementById("t4EngPreset").value = data.eng_preset;
    T4_IN.forEach((k) => {
      document.getElementById("t4-" + k).value = data.inputs[k] ?? "";
    });
    applyFieldHighlights("t4-", T4_IN, data.edited_in, []);
    T4_OUTS.forEach((k) => {
      const el = document.getElementById("t4o-" + k);
      if (el) el.textContent = data.outputs[k] ?? "—";
    });
    applyFieldHighlights("t4o-", T4_OUTS, [], data.changed_out);
    renderCalcBox("calc-body-tab4", data.calc_blocks, data.steps_text);
    viewports.tab4.setScene(data.scene, true);
    tabLoaded.tab4 = true;
  }

  function applyTab5(data) {
    document.getElementById("t5Preset").value = data.preset;
    T5_IN.forEach((k) => {
      document.getElementById("t5-" + k).value = data.inputs[k] ?? "";
    });
    applyFieldHighlights("t5-", T5_IN, data.edited_in, []);
    ["j2", "drag", "sun", "moon", "srp"].forEach((f) => {
      document.getElementById("t5-f-" + f).checked = Boolean(data.flags[f]);
    });
    T5_OUTS.forEach((k) => {
      const el = document.getElementById("t5o-" + k);
      if (el) el.textContent = data.outputs[k] ?? "—";
    });
    applyFieldHighlights("t5o-", T5_OUTS, [], data.changed_out);
    renderCalcBox("calc-body-tab5", data.calc_blocks, data.steps_text);
    viewports.tab5.setScene(data.scene, true);
    tabLoaded.tab5 = true;
  }

  // --- Actions ---
  async function runTab1Apply() {
    const fields = {};
    T1_FIELDS.forEach((k) => (fields[k] = document.getElementById("t1-" + k).value));
    try {
      applyTab1(await api("/api/tab1/apply", { method: "POST", body: JSON.stringify({ fields }) }));
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function runTab2() {
    const inputs = {
      r1: document.getElementById("t2-r1").value,
      v_or_r2: document.getElementById("t2-v_or_r2").value,
      r3_or_dt: document.getElementById("t2-r3_or_dt").value,
    };
    const method = document.getElementById("t2Method").value;
    const preset = document.getElementById("t2Preset").value;
    try {
      applyTab2(await api("/api/tab2/run", { method: "POST", body: JSON.stringify({ inputs, method, preset }) }));
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function runTab3(forceDt = false) {
    const inputs = {};
    T3_IN.forEach((k) => (inputs[k] = document.getElementById("t3-" + k).value));
    try {
      applyTab3(await api("/api/tab3/run", { method: "POST", body: JSON.stringify({ inputs, force_dt_mode: forceDt }) }));
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function runTab4() {
    const inputs = {};
    T4_IN.forEach((k) => (inputs[k] = document.getElementById("t4-" + k).value));
    const maneuver_type = document.getElementById("t4Type").value;
    try {
      applyTab4(await api("/api/tab4/run", { method: "POST", body: JSON.stringify({ inputs, maneuver_type }) }));
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function runTab5() {
    const inputs = {};
    T5_IN.forEach((k) => (inputs[k] = document.getElementById("t5-" + k).value));
    const flags = {};
    ["j2", "drag", "sun", "moon", "srp"].forEach((f) => (flags[f] = document.getElementById("t5-f-" + f).checked));
    toast("Simulating orbital evolution...");
    try {
      applyTab5(await api("/api/tab5/run", { method: "POST", body: JSON.stringify({ inputs, flags }) }));
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function loadTab6Preview(scope) {
    document.getElementById("t6Preview").textContent = "Computing required modules and generating LaTeX report...";
    try {
      const data = await api("/api/tab6/preview", { method: "POST", body: JSON.stringify({ scope }) });
      cachedReport = data;
      tab6LoadedOnce = true;
      renderLatexPreview();
    } catch (e) {
      toast(e.message, true);
    }
  }

  function downloadReport(fmt, scopeOverride) {
    const scope = scopeOverride || document.getElementById("t6Scope").value || activeWorkTab;
    const url = `/api/tab6/download/${fmt}?scope=${encodeURIComponent(scope)}&sid=${encodeURIComponent(SID)}`;
    toast(`Preparing ${fmt.toUpperCase()} report...`);
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  async function selectTab(tabKey) {
    currentTab = tabKey;
    document.querySelectorAll(".nav-pill").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabKey));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === "pane-" + tabKey));
    Object.entries(viewports).forEach(([k, vp]) => vp.setActive(k === tabKey));

    if (TAB_LABELS[tabKey]) {
      activeWorkTab = tabKey;
      document.getElementById("workingTabLbl").textContent = TAB_LABELS[tabKey];
    }

    if (tabKey === "tab2" && !tabLoaded.tab2) {
      try {
        applyTab2(await api("/api/tab2/preset", { method: "POST", body: JSON.stringify({ preset: document.getElementById("t2Preset").value, method: document.getElementById("t2Method").value }) }));
      } catch (e) { toast(e.message, true); }
    } else if (tabKey === "tab3" && !tabLoaded.tab3) {
      try {
        applyTab3(await api("/api/tab3/preset", { method: "POST", body: JSON.stringify({ preset: document.getElementById("t3Preset").value }) }));
      } catch (e) { toast(e.message, true); }
    } else if (tabKey === "tab4" && !tabLoaded.tab4) {
      await runTab4();
    } else if (tabKey === "tab5" && !tabLoaded.tab5) {
      await runTab5();
    } else if (tabKey === "tab6") {
      const sel = document.getElementById("t6Scope");
      sel.value = activeWorkTab;
      await loadTab6Preview(activeWorkTab);
    }
  }

  // Global 60-FPS animation loop
  function rafLoop(now) {
    if (viewports[currentTab]) {
      viewports[currentTab].tick(now);
    }
    requestAnimationFrame(rafLoop);
  }

  // --- Bootstrap ---
  async function boot() {
    // Initialize 5 interactive viewports matching desktop modes & buttons
    viewports.tab1 = new InteractiveOrbitViewport(document.getElementById("vp-tab1"), {
      defaultMode: "split",
      buttons: [["3D + 2D Split", "split"], ["3D ECI Full", "3d"], ["2D World Map", "gt"]],
      enableScrub: true,
      onLiveScrub: (deg) => {
        document.getElementById("t1-nu_deg").value = deg.toFixed(3);
        document.getElementById("t1NuSlider").value = Math.round(deg);
        document.getElementById("t1NuSliderVal").textContent = `${Math.round(deg)}°`;
      },
      onDragCommit: async (deg) => {
        try {
          applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "scrub_nu", value: deg }) }));
        } catch (e) { toast(e.message, true); }
      },
    });
    viewports.tab2 = new InteractiveOrbitViewport(document.getElementById("vp-tab2"), {
      defaultMode: "3d",
      buttons: [["3D Reconstruction", "3d"]],
    });
    viewports.tab3 = new InteractiveOrbitViewport(document.getElementById("vp-tab3"), {
      defaultMode: "3d",
      buttons: [["3D Kepler TOF", "3d"]],
    });
    viewports.tab4 = new InteractiveOrbitViewport(document.getElementById("vp-tab4"), {
      defaultMode: "3d",
      buttons: [["3D Transfer & Burns", "3d"]],
    });
    viewports.tab5 = new InteractiveOrbitViewport(document.getElementById("vp-tab5"), {
      defaultMode: "elements",
      buttons: [["Element Variations", "elements"], ["2D World Map", "gt"], ["3D Evolution", "3d"]],
    });

    const init = await api("/api/init");
    const scNames = init.spacecraft_presets.map((p) => p.name);
    const scNoCustom = scNames.filter((n) => !n.includes("Custom Flight Path"));

    fillSelect("t1Preset", scNames, init.tab1.preset);
    fillSelect("t2Preset", ["Custom Radar / Tracking Vectors", "From Active Tab 1 Orbit", ...scNoCustom], "Custom Radar / Tracking Vectors");
    fillSelect("t3Preset", ["From Active Tab 1 Orbit", "Custom Orbit Parameters", ...scNoCustom], "From Active Tab 1 Orbit");
    fillSelect("t4InitPreset", ["Custom Parameters", "From Active Tab 1 Orbit", ...scNoCustom], "Custom Parameters");
    fillSelect("t4TargPreset", ["Custom Parameters", "From Active Tab 1 Orbit", ...scNoCustom], "GOES-16 (Geostationary Weather GEO)");
    fillSelect("t4EngPreset", Object.keys(init.engine_presets), "R-4D Hypergolic Thruster (Isp = 311 s)");
    fillSelect("t5Preset", ["From Active Tab 1 Orbit", "Custom Orbit Parameters", ...scNoCustom], "From Active Tab 1 Orbit");
    fillSelect("t6Scope", init.report_scopes.map((s) => ({ value: s.key, label: s.label })), "tab1");

    applyTab1(init.tab1);
    renderStaticTexLabels();
    viewports.tab1.setActive(true);
    requestAnimationFrame(rafLoop);

    // Re-render KaTeX once deferred katex.min.js finishes loading (if slower network)
    if (!hasKatex()) {
      const kTimer = setInterval(() => {
        if (hasKatex()) {
          clearInterval(kTimer);
          renderStaticTexLabels();
          if (init.tab1) applyTab1(init.tab1);
        }
      }, 120);
      setTimeout(() => clearInterval(kTimer), 8000);
    }

    // Header events
    document.getElementById("themeToggle").addEventListener("change", (e) => {
      const dark = e.target.checked;
      document.documentElement.dataset.theme = dark ? "dark" : "light";
      document.getElementById("themeToggleLbl").textContent = dark ? "Dark Mode" : "Light Mode";
      Object.values(viewports).forEach((vp) => vp.redraw());
    });
    document.getElementById("btnQuickPdf").addEventListener("click", () => {
      const scope = currentTab === "tab6" ? document.getElementById("t6Scope").value : activeWorkTab;
      downloadReport("pdf", scope);
    });
    document.getElementById("btnViewLatex").addEventListener("click", () => selectTab("tab6"));

    // Nav pills
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.addEventListener("click", () => selectTab(btn.dataset.tab));
    });

    // Enter key submits active tab's solver
    document.querySelectorAll("input[data-tab]").forEach((inp) => {
      inp.addEventListener("keydown", (e) => {
        if (e.key !== "Enter") return;
        const t = inp.dataset.tab;
        if (t === "tab1") runTab1Apply();
        else if (t === "tab2") runTab2();
        else if (t === "tab3") runTab3(false);
        else if (t === "tab4") runTab4();
        else if (t === "tab5") runTab5();
      });
    });

    // Calc zoom & expand
    document.querySelectorAll("[data-zoom]").forEach((b) => {
      b.addEventListener("click", () => {
        calcZoom = Math.max(0.75, Math.min(1.65, calcZoom + Number(b.dataset.zoom) * 0.1));
        document.querySelectorAll(".calc-body").forEach((el) => el.style.setProperty("--calc-zoom", calcZoom.toFixed(2)));
      });
    });
    document.querySelectorAll("[data-expand]").forEach((b) => {
      b.addEventListener("click", () => {
        const card = document.getElementById(b.dataset.expand);
        const expanded = card.classList.toggle("expanded");
        b.textContent = expanded ? "Close" : "Expand";
      });
    });

    // Tab 1 events
    document.getElementById("t1Preset").addEventListener("change", async (e) => {
      try {
        applyTab1(await api("/api/tab1/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value }) }));
      } catch (err) { toast(err.message, true); }
    });
    document.getElementById("t1CustomBtn").addEventListener("click", async () => {
      const first = scNames[0];
      try {
        applyTab1(await api("/api/tab1/preset", { method: "POST", body: JSON.stringify({ preset: first }) }));
      } catch (err) { toast(err.message, true); }
    });
    document.getElementById("t1ApplyBtn").addEventListener("click", runTab1Apply);
    document.getElementById("t1BaselineBtn").addEventListener("click", async () => {
      try { applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "baseline" }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t1Circularize").addEventListener("click", async () => {
      try { applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "circularize" }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t1SolveSso").addEventListener("click", async () => {
      try { applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "sso" }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t1MoonToggle").addEventListener("change", async (e) => {
      try {
        if (e.target.checked) toast("Computing lunar 3rd-body comparison...");
        applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "moon_toggle", value: e.target.checked }) }));
      } catch (err) { toast(err.message, true); }
    });
    document.getElementById("t1OverlayPrev").addEventListener("change", async (e) => {
      try { applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "overlay_toggle", value: e.target.checked }) })); }
      catch (err) { toast(err.message, true); }
    });
    const nuSlider = document.getElementById("t1NuSlider");
    nuSlider.addEventListener("input", () => {
      const deg = Number(nuSlider.value);
      document.getElementById("t1-nu_deg").value = deg.toFixed(3);
      document.getElementById("t1NuSliderVal").textContent = `${deg}°`;
      if (viewports.tab1.scene && viewports.tab1.scene.orb && viewports.tab1.scene.orb.e < 1) {
        viewports.tab1.scene.orb.nu_deg = deg;
        viewports.tab1.animTSim = 0;
        viewports.tab1.redraw();
      }
    });
    nuSlider.addEventListener("change", async () => {
      try { applyTab1(await api("/api/tab1/action", { method: "POST", body: JSON.stringify({ action: "scrub_nu", value: Number(nuSlider.value) }) })); }
      catch (err) { toast(err.message, true); }
    });

    // Tab 2 events
    document.getElementById("t2Preset").addEventListener("change", async () => {
      try {
        applyTab2(await api("/api/tab2/preset", { method: "POST", body: JSON.stringify({ preset: document.getElementById("t2Preset").value, method: document.getElementById("t2Method").value }) }));
      } catch (err) { toast(err.message, true); }
    });
    document.getElementById("t2Method").addEventListener("change", async () => {
      try {
        applyTab2(await api("/api/tab2/preset", { method: "POST", body: JSON.stringify({ preset: document.getElementById("t2Preset").value, method: document.getElementById("t2Method").value }) }));
      } catch (err) { toast(err.message, true); }
    });
    document.getElementById("t2RunBtn").addEventListener("click", runTab2);
    document.getElementById("t2ResetBtn").addEventListener("click", async () => {
      try { applyTab2(await api("/api/tab2/reset", { method: "POST" })); }
      catch (err) { toast(err.message, true); }
    });

    // Tab 3 events
    document.getElementById("t3Preset").addEventListener("change", async (e) => {
      try { applyTab3(await api("/api/tab3/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t3RunBtn").addEventListener("click", () => runTab3(false));
    document.getElementById("t3ResetBtn").addEventListener("click", async () => {
      try { applyTab3(await api("/api/tab3/reset", { method: "POST" })); }
      catch (err) { toast(err.message, true); }
    });

    // Tab 4 events
    document.getElementById("t4Type").addEventListener("change", runTab4);
    document.getElementById("t4InitPreset").addEventListener("change", async (e) => {
      try { applyTab4(await api("/api/tab4/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value, role: "init" }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t4TargPreset").addEventListener("change", async (e) => {
      try { applyTab4(await api("/api/tab4/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value, role: "targ" }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t4EngPreset").addEventListener("change", async (e) => {
      try { applyTab4(await api("/api/tab4/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value, role: "engine" }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t4RunBtn").addEventListener("click", runTab4);
    document.getElementById("t4ResetBtn").addEventListener("click", async () => {
      try { applyTab4(await api("/api/tab4/reset", { method: "POST" })); }
      catch (err) { toast(err.message, true); }
    });

    // Tab 5 events
    document.getElementById("t5Preset").addEventListener("change", async (e) => {
      toast("Simulating orbital evolution...");
      try { applyTab5(await api("/api/tab5/preset", { method: "POST", body: JSON.stringify({ preset: e.target.value }) })); }
      catch (err) { toast(err.message, true); }
    });
    document.getElementById("t5RunBtn").addEventListener("click", runTab5);
    document.getElementById("t5ResetBtn").addEventListener("click", async () => {
      try { applyTab5(await api("/api/tab5/reset", { method: "POST" })); }
      catch (err) { toast(err.message, true); }
    });

    // Tab 6 events
    document.getElementById("t6Scope").addEventListener("change", (e) => loadTab6Preview(e.target.value));
    document.querySelectorAll("#t6ViewToggle button").forEach((btn) => {
      btn.addEventListener("click", () => {
        reportView = btn.dataset.view;
        document.querySelectorAll("#t6ViewToggle button").forEach((b) => b.classList.toggle("active", b === btn));
        renderLatexPreview();
      });
    });
    document.getElementById("t6CopyBtn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(cachedReport.latex || "");
        toast("LaTeX code copied to clipboard!");
      } catch (_) {
        toast("Could not copy automatically — select text and press Ctrl+C", true);
      }
    });
    document.getElementById("t6PdfBtn").addEventListener("click", () => downloadReport("pdf"));
    document.getElementById("t6HtmlBtn").addEventListener("click", () => downloadReport("html"));
    document.getElementById("t6TexBtn").addEventListener("click", () => downloadReport("tex"));
  }

  document.addEventListener("DOMContentLoaded", () => {
    boot().catch((err) => {
      toast("Startup error: " + err.message, true);
      console.error(err);
    });
  });
})();
