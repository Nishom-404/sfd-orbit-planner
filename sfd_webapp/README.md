---
title: SFD Orbit Planner
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Spacecraft Orbit Design, Analysis & Mission Planning — Web Edition (`sfd_webapp`)

A **1-to-1 browser-based carbon copy** of the desktop SFD Orbit Planner (`sfdversion1`), powered by **FastAPI + HTML5 60-FPS Canvas**.  
Anyone on **Windows, Mac, Linux, or Mobile** can open it from a single link on WhatsApp — **zero downloads, zero SmartScreen/antivirus warnings, and no Python required for viewers**.

## 1. Share Online for Free (Zero Warnings on WhatsApp)

Deploy it in ~3 minutes using **Hugging Face Spaces** (Docker) or **Render**:

### Option A — Hugging Face Spaces (Free, Easy)
1. Create a free account at [huggingface.co](https://huggingface.co) and click **New Space**.
2. Choose **Gradio** → **Blank** (Free), set visibility to **Public**, and create the Space.
3. Upload the contents of this `sfd_webapp` folder (`app.py`, `server.py`, `requirements.txt`, `README.md`, `orbital_mechanics.py`, `perturbations.py`, `plots.py`, `report_generator.py`, `static/`, and `assets/`).
4. Once built, copy your Space's public URL (`https://...hf.space`) and share it on WhatsApp!

### Option B — Render (Free)
1. Push the contents of `sfd_webapp` to a GitHub repository.
2. Go to [render.com](https://render.com) → **New Web Service** → connect your repo → choose **Docker** runtime → Deploy.
3. Copy your `https://...onrender.com` link and share it on WhatsApp!

## 2. Run Locally on Your PC

Double-click **`run_webapp.bat`** (Windows), or run:

```bash
pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`.

## Full Desktop Feature Parity

- **Header Chrome**: Dark/Light Mode switch, `Quick Save PDF (This Tab)`, `View LaTeX Report →`, and live Working Tab indicator.
- **Tab 1 (`Flight Path`)**: All real spacecraft presets, 13-field coupled orbital state solver with **Blue (Edited)** & **Amber (Coupled Auto-Updated)** highlights, live constants bar (`ξ, h, v_circ, v_esc`), `Circularize`, `Solve SSO`, live `θ` slider & 3D spacecraft drag scrubbing, `Overlay Previous`, `Moon Gravity (3rd-Body)`, `Set Baseline`, plus **3D + 2D Split**, **3D ECI Full**, and **2D World Map** views.
- **Tab 2 (`Orbit Det.`)**: State Vectors (`r, v`), Gibbs 3-Position (`r₁, r₂, r₃`), and Lambert (`r₁, r₂, Δt`) with presets, 12 coupled output quantities, previous orbit overlay, and 3D Reconstruction.
- **Tab 3 (`Time of Flight`)**: Bidirectional Kepler solver (`Δt ↔ θ₂`), 10 coupled anomalies/states, presets, Start/Final markers, and 3D Kepler TOF view.
- **Tab 4 (`Maneuvers`)**: Combined, Hohmann, Bi-Elliptic, Phasing, and Simple Plane Change transfers, Initial/Target/Rocket Engine presets, 10 coupled Δv & Rocket Equation outputs, and 3D Transfer & Burns view.
- **Tab 5 (`Perturbations`)**: `J₂`, Drag, Sun, Moon, and SRP force toggles, 8 coupled secular drift outputs, **Element Variations** (4-panel plot), **2D World Map**, and **3D Evolution** views.
- **Tab 6 (`LaTeX & PDF`)**: Report scope selector, syntax-highlighted LaTeX (`.tex`) & Engineering Text toggle, Copy to Clipboard, and instant `.pdf`, `.html`, and `.tex` downloads.
- **60-FPS Interactive Viewport**: `3D Iso`, `North`, `Equator`, `Reset` camera snaps, live `FPS` indicator, `▶ Play Orbit` / `⏸ Pause`, warp selector (`Auto` to `7200x`), `Spin Earth` toggle, and live telemetry readout (`t, θ, r, h, v`).
