"""Export standalone static ``p``-class Polyhedral Neural Amoeba previews into ``.inv/demo``.

Builds the split multi-paradigm Mod3D ``.inv`` static demo site (works over both ``file://``
and GitHub Pages):
  * ``index.html``      — Scientific landing page comparing ``v``-class (Swin-3D Voxel) and
                          ``p``-class (Polyhedral Neural Amoeba) paradigms with 1-click routing
                          and deep-linked model cards.
  * ``voxel.html``      — Existing ``v``-class Swin-3D Voxel viewer (reading ``demo_models.js``)
                          with shared top navigation.
  * ``polyhedral.html`` — Native WebGL2 3D Polyhedral Neural Amoeba viewer (reading
                          ``demo_p_models.js``) with interactive ``Polyhedra | Voxels``,
                          ``Facets``, ``Sections``, ``3D Geometry Overlay``, and
                          ``Amoeba Step (t=0 Seed .. Final | Polish | Play Grow)``.
  * ``demo_<id>.js``    — Self-contained per-model bundles (exact 3D polyhedral meshes +
                          rasterized 3D voxels + 2D profiles + 64x64 surface gravity maps).

Runs strictly on CPU by default so active MPS training jobs are never disturbed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INV_DIR = os.path.dirname(_THIS_DIR)
_INV_PY_DIR = os.path.join(_INV_DIR, "python")
for _p in (_INV_DIR, _INV_PY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dashboard as _voxel_dashboard
from vol3d_io import (
    _atomic_write,
    encode_field2d_i16_b64,
    encode_terrain_u16_b64,
    encode_vol3d_rle_b64,
)

from polyhedral.amoeba import (
    AmoebaConfig,
    amoeba_batch_forward_gz,
    build_stacked_prism_faces,
    rasterize_decoded_amoeba,
)
from polyhedral.dashboard_p1 import (
    CELL_M,
    NX,
    NY,
    NZ,
    _describe_gt_scene,
    _encode_step_bundle,
    _extract_bodies_summary,
    _extract_meshes_for_sample,
    _safe_json_dumps,
    _upsample_2d_to_64,
    build_p1_dashboard_html,
)
from polyhedral.dataset_p1 import PolyhedralSceneDataset, synthesize_p1_batch
from polyhedral.losses_p1 import hungarian_match_amoebas
from polyhedral.model_p1 import PolyhedralAmoebaNet, polish_amoeba_state
from polyhedral.model_p2 import PolyhedralAmoebaNetV2
from polyhedral.train_p1 import _compute_voxel_iou


def _nav_html(active: str) -> str:
    """Shared top navigation pill matching Mod3D dashboard's Light/Dark theme switch."""
    items = (
        ("overview", "index.html", "Overview"),
        ("voxel", "voxel.html", "v-class Voxel"),
        ("polyhedral", "polyhedral.html", "p-class Polyhedral"),
    )
    links = []
    for key, href, label in items:
        cls = "theme-opt active" if key == active else "theme-opt"
        aria = ' aria-current="page"' if key == active else ""
        links.append(f'<a class="{cls}" href="{href}"{aria} style="text-decoration:none;">{label}</a>')
    return '<nav class="theme-switch" aria-label="Inversion paradigm">' + "".join(links) + "</nav>"


def _load_manifest(manifest_path: str) -> list[dict]:
    if not os.path.exists(manifest_path):
        return []
    try:
        raw = open(manifest_path, "r", encoding="utf-8").read().strip()
        eq = raw.find("=")
        if eq < 0:
            return []
        payload = raw[eq + 1:].strip().rstrip(";").strip()
        data = json.loads(payload)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def build_demo_landing_html() -> str:
    """Build the Mod3D ``.inv`` landing page (``index.html``) routing to ``v``-class and ``p``-class."""
    nav = _nav_html("overview")
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Mod3D .inv &mdash; 3D Potential-Field Neural Inversion Demos</title>
<script>
  try {{
    const savedTheme = localStorage.getItem('mod3d_dashboard_theme');
    if (savedTheme === 'dark' || savedTheme === 'light') {{
      document.documentElement.setAttribute('data-theme', savedTheme);
    }}
  }} catch (_) {{}}
</script>
<style>
  :root,
  [data-theme="light"] {{
    color-scheme: light;
    --bg-page: #f1f5f9;
    --card-bg: #ffffff;
    --surface-inset: #f8fafc;
    --border: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --accent: #0284c7;
    --accent-soft: #e0f2fe;
    --accent-border: #bae6fd;
    --accent-p: #7c3aed;
    --accent-p-soft: #f3e8ff;
    --accent-p-border: #d8b4fe;
    --green: #059669;
    --green-soft: #ecfdf5;
    --btn-active-bg: #0284c7;
    --btn-active-fg: #ffffff;
    --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
  }}
  [data-theme="dark"] {{
    color-scheme: dark;
    --bg-page: #0b1120;
    --card-bg: #111827;
    --surface-inset: #1e293b;
    --border: #334155;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --accent-border: rgba(56, 189, 248, 0.35);
    --accent-p: #a78bfa;
    --accent-p-soft: rgba(167, 139, 250, 0.15);
    --accent-p-border: rgba(167, 139, 250, 0.38);
    --green: #34d399;
    --green-soft: rgba(52, 211, 153, 0.14);
    --btn-active-bg: #0284c7;
    --btn-active-fg: #ffffff;
    --shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg-page);
    color: var(--text-primary);
    line-height: 1.5;
    padding: 12px 18px 36px;
  }}
  .page {{ max-width: 1260px; margin: 0 auto; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 10px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }}
  h1 {{
    font-size: 1.12rem;
    font-weight: 750;
    color: var(--accent);
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  h1 .tag {{
    font-size: 0.66rem;
    padding: 2px 7px;
    border-radius: 4px;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid var(--accent-border);
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .header-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .theme-switch {{
    display: inline-flex;
    align-items: center;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px;
    gap: 2px;
  }}
  .theme-opt {{
    background: transparent;
    color: var(--text-secondary);
    border: none;
    border-radius: 4px;
    padding: 3px 9px;
    font-size: 0.74rem;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 0.15s, color 0.15s;
    line-height: 1.4;
  }}
  .theme-opt:hover {{ color: var(--text-primary); }}
  .theme-opt.active {{ background: var(--btn-active-bg); color: var(--btn-active-fg); }}

  .hero {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 18px;
    box-shadow: var(--shadow);
  }}
  .hero h2 {{
    font-size: 1.38rem;
    font-weight: 750;
    margin-bottom: 6px;
    letter-spacing: -0.01em;
  }}
  .hero p {{
    color: var(--text-secondary);
    font-size: 0.92rem;
    max-width: 920px;
  }}

  .class-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 16px;
    margin-bottom: 18px;
  }}
  .class-card {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    box-shadow: var(--shadow);
    position: relative;
    overflow: hidden;
  }}
  .class-card.v-class {{ border-top: 3px solid var(--accent); }}
  .class-card.p-class {{ border-top: 3px solid var(--accent-p); }}
  .class-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
  }}
  .class-pill {{
    display: inline-block;
    font-size: 0.70rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 2px 8px;
    border-radius: 999px;
    margin-bottom: 4px;
  }}
  .v-class .class-pill {{ background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); }}
  .p-class .class-pill {{ background: var(--accent-p-soft); color: var(--accent-p); border: 1px solid var(--accent-p-border); }}
  .class-card h3 {{ font-size: 1.12rem; font-weight: 750; }}
  .class-desc {{ font-size: 0.87rem; color: var(--text-secondary); }}
  .diagram-box {{
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }}
  .diagram-box svg {{ width: 100%; height: auto; display: block; }}
  .highlights {{
    list-style: none;
    display: grid;
    gap: 5px;
    font-size: 0.83rem;
    color: var(--text-secondary);
  }}
  .highlights li {{ padding-left: 16px; position: relative; }}
  .highlights li::before {{
    content: "\\2022";
    position: absolute;
    left: 4px;
    font-weight: 700;
    color: var(--accent);
  }}
  .p-class .highlights li::before {{ color: var(--accent-p); }}
  .highlights strong {{ color: var(--text-primary); }}

  .models-section-title {{
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-secondary);
    margin-top: 2px;
  }}
  .model-chips {{
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .model-chip {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 8px 11px;
    border-radius: 7px;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    text-decoration: none;
    color: var(--text-primary);
    font-size: 0.81rem;
    transition: border-color 0.15s, transform 0.12s;
  }}
  .model-chip:hover {{
    border-color: var(--accent);
    transform: translateY(-1px);
  }}
  .p-class .model-chip:hover {{ border-color: var(--accent-p); }}
  .model-chip .m-name {{ font-weight: 650; }}
  .model-chip .m-meta {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    color: var(--text-secondary);
    white-space: nowrap;
  }}
  .cta-row {{ margin-top: auto; padding-top: 6px; display: flex; gap: 8px; flex-wrap: wrap; }}
  .cta-btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 9px 15px;
    border-radius: 8px;
    font-size: 0.86rem;
    font-weight: 650;
    text-decoration: none;
    color: #ffffff;
    background: var(--accent);
    transition: filter 0.15s, transform 0.12s;
  }}
  .p-class .cta-btn {{ background: var(--accent-p); }}
  .cta-btn:hover {{ filter: brightness(1.08); transform: translateY(-1px); }}

  .compare-card {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: var(--shadow);
    overflow-x: auto;
  }}
  .compare-card h3 {{ font-size: 1.0rem; font-weight: 750; margin-bottom: 10px; }}
  table.compare {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }}
  table.compare th, table.compare td {{
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  table.compare th {{
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-secondary);
    background: var(--surface-inset);
  }}
  table.compare tr:last-child td {{ border-bottom: none; }}
  table.compare td:first-child {{ font-weight: 650; white-space: nowrap; width: 170px; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78em;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 4px;
  }}
  .footer-note {{
    margin-top: 16px;
    text-align: center;
    font-size: 0.75rem;
    color: var(--text-secondary);
  }}
  @media (max-width: 520px) {{
    .class-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="page">
  <header>
    <h1>Mod3D .inv &mdash; 3D Gravity Neural Inversion <span class="tag">Interactive WebGL2 Showcase</span></h1>
    <div class="header-actions">
      {nav}
      <div class="theme-switch" role="group" aria-label="Color theme">
        <button id="btnThemeLight" type="button" class="theme-opt active" data-theme-val="light" aria-pressed="true">&#9728; Light</button>
        <button id="btnThemeDark" type="button" class="theme-opt" data-theme-val="dark" aria-pressed="false">&#9790; Dark</button>
      </div>
    </div>
  </header>

  <section class="hero">
    <h2>Two Paradigms for Real-Time 3D Potential-Field Inversion</h2>
    <p>
      Mod3D <code>.inv</code> combines exact analytical geophysical forward physics with deep neural priors to recover
      3D subsurface density structures from surface Bouguer gravity anomalies <code>g<sub>z</sub></code> and topography.
      Explore both active model classes below: dense <strong><code>v</code>-class voxel transformers</strong> and
      analytical <strong><code>p</code>-class Polyhedral Neural Amoebas</strong>.
    </p>
  </section>

  <div class="class-grid">
    <!-- v-class Voxel Card -->
    <article class="class-card v-class">
      <div class="class-head">
        <div>
          <span class="class-pill">v-class &bull; Dense 3D Voxel Grid</span>
          <h3>Swin-3D Voxel Inversion</h3>
        </div>
      </div>
      <p class="class-desc">
        Predicts a continuous 3D density contrast volume on Mod3D&rsquo;s <code>64&times;64&times;32</code> (50 m) grid
        via 2D-to-3D Swin-UNet attention, Nagy FFT forward physics, geological prior conditioning, and
        Functional Generative Network (FGN2) posterior uncertainty.
      </p>
      <div class="diagram-box" aria-label="v-class Swin-3D pipeline diagram">
        <svg viewBox="0 0 540 72" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker id="arrV" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="currentColor"/>
            </marker>
          </defs>
          <g fill="none" stroke="currentColor" stroke-width="1.4" style="color:var(--text-secondary);">
            <rect x="4" y="14" width="106" height="44" rx="7" fill="var(--card-bg)" stroke="var(--accent)"/>
            <rect x="134" y="14" width="124" height="44" rx="7" fill="var(--card-bg)" stroke="var(--accent)"/>
            <rect x="282" y="14" width="116" height="44" rx="7" fill="var(--card-bg)" stroke="var(--accent)"/>
            <rect x="422" y="14" width="114" height="44" rx="7" fill="var(--card-bg)" stroke="var(--accent)"/>
            <line x1="110" y1="36" x2="132" y2="36" marker-end="url(#arrV)"/>
            <line x1="258" y1="36" x2="280" y2="36" marker-end="url(#arrV)"/>
            <line x1="398" y1="36" x2="420" y2="36" marker-end="url(#arrV)"/>
          </g>
          <g font-family="-apple-system,sans-serif" text-anchor="middle" fill="var(--text-primary)">
            <text x="57" y="33" font-size="10.5" font-weight="700">Surface g&#x2082;</text>
            <text x="57" y="47" font-size="9" fill="var(--text-secondary)">Terrain + Prior</text>
            <text x="196" y="33" font-size="10.5" font-weight="700">2D&rarr;3D Swin-UNet</text>
            <text x="196" y="47" font-size="9" fill="var(--text-secondary)">FGN2 Posterior</text>
            <text x="340" y="33" font-size="10.5" font-weight="700">64&times;64&times;32 Grid</text>
            <text x="340" y="47" font-size="9" fill="var(--text-secondary)">131,072 Voxels</text>
            <text x="479" y="33" font-size="10.5" font-weight="700">Nagy FFT g&#x2082;</text>
            <text x="479" y="47" font-size="9" fill="var(--text-secondary)">3D Volume Render</text>
          </g>
        </svg>
      </div>
      <ul class="highlights">
        <li><strong>Arbitrary topology:</strong> naturally represents complex heterogeneous volumes, faults, cavities, and halos without fixing body count.</li>
        <li><strong>Interactive 3D Raycaster:</strong> WebGL2 Iso/MIP rendering, linked 2D+3D E&ndash;W/S&ndash;N profile slicing, Physics &amp; Lithology palettes, and 4-panel residual view.</li>
        <li><strong>Multi-generation benchmarks:</strong> inspect 64 unseen scenes per generation (<code>v14</code>, <code>v11.1</code>, <code>v9.1</code>).</li>
      </ul>
      <div class="models-section-title">Bundled v-class Models</div>
      <div class="model-chips" id="vModelList"></div>
      <div class="cta-row">
        <a class="cta-btn" href="voxel.html">Launch v-class Voxel Demo &rarr;</a>
      </div>
    </article>

    <!-- p-class Polyhedral Amoeba Card -->
    <article class="class-card p-class">
      <div class="class-head">
        <div>
          <span class="class-pill">p-class &bull; Analytical Pohanka Polyhedra</span>
          <h3>Closed-Loop Polyhedral Neural Amoeba</h3>
        </div>
      </div>
      <p class="class-desc">
        Drops compact ellipsoidal seeds at anomaly anchors and iteratively <strong>grows or shrinks</strong> watertight
        Mod3D stacked-section polyhedra directly against the live analytical Pohanka (1988) gravity residual, followed by
        optional exact autograd vertex polish.
      </p>
      <div class="diagram-box" aria-label="p-class Polyhedral Neural Amoeba pipeline diagram">
        <svg viewBox="0 0 540 72" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker id="arrP" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="currentColor"/>
            </marker>
          </defs>
          <g fill="none" stroke="currentColor" stroke-width="1.4" style="color:var(--text-secondary);">
            <rect x="4" y="10" width="104" height="40" rx="7" fill="var(--card-bg)" stroke="var(--accent-p)"/>
            <rect x="132" y="10" width="118" height="40" rx="7" fill="var(--card-bg)" stroke="var(--accent-p)"/>
            <rect x="274" y="10" width="124" height="40" rx="7" fill="var(--card-bg)" stroke="var(--accent-p)"/>
            <rect x="422" y="10" width="114" height="40" rx="7" fill="var(--card-bg)" stroke="var(--accent-p)"/>
            <line x1="108" y1="30" x2="130" y2="30" marker-end="url(#arrP)"/>
            <line x1="250" y1="30" x2="272" y2="30" marker-end="url(#arrP)"/>
            <line x1="398" y1="30" x2="420" y2="30" marker-end="url(#arrP)"/>
            <path d="M 336 50 L 336 64 L 191 64 L 191 52" stroke="var(--accent-p)" stroke-dasharray="4 3" marker-end="url(#arrP)"/>
          </g>
          <g font-family="-apple-system,sans-serif" text-anchor="middle" fill="var(--text-primary)">
            <text x="56" y="28" font-size="10.5" font-weight="700">Salience-NMS</text>
            <text x="56" y="41" font-size="9" fill="var(--text-secondary)">t=0 Compact Seeds</text>
            <text x="191" y="28" font-size="10.5" font-weight="700">Pohanka Facets</text>
            <text x="191" y="41" font-size="9" fill="var(--text-secondary)">Exact Live Residual</text>
            <text x="336" y="28" font-size="10.5" font-weight="700">Amoeba Evolver</text>
            <text x="336" y="41" font-size="9" fill="var(--text-secondary)">Grow/Shrink t=1..4</text>
            <text x="479" y="28" font-size="10.5" font-weight="700">3D Polyhedra</text>
            <text x="479" y="41" font-size="9" fill="var(--text-secondary)">+ Analytical Polish</text>
            <text x="263" y="61" font-size="8.5" font-weight="650" fill="var(--accent-p)">Closed-Loop Residual Feedback</text>
          </g>
        </svg>
      </div>
      <ul class="highlights">
        <li><strong>Mod3D-native geometry:</strong> crisp analytical facets, constant <code>&Delta;&rho;<sub>k</sub></code> per body, strictly below terrain, zero fuzzy halos by construction.</li>
        <li><strong>Native WebGL2 Polyhedra Viewer:</strong> inspect true 3D facets, Mod3D horizontal sections, <strong>3D Geometry Overlay</strong> (Pred Solid + GT Wireframe Cage), and toggle to Voxels anytime.</li>
        <li><strong>Live Growth Player:</strong> step or animate <code>t=0 Seed &rarr; t=1..3 &rarr; Final &rarr; Polish</code> (<code>&#9654; Grow</code>) on every scene.</li>
      </ul>
      <div class="models-section-title">Bundled p-class Models</div>
      <div class="model-chips" id="pModelList"></div>
      <div class="cta-row">
        <a class="cta-btn" href="polyhedral.html">Launch p-class Polyhedral Demo &rarr;</a>
      </div>
    </article>
  </div>

  <section class="compare-card">
    <h3>Method Comparison: v-class Voxels vs. p-class Polyhedral Amoeba</h3>
    <table class="compare">
      <thead>
        <tr>
          <th>Property</th>
          <th>v-class (Swin-3D Voxel Grid)</th>
          <th>p-class (Polyhedral Neural Amoeba)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Representation</td>
          <td><code>64&times;64&times;32</code> dense voxel grid (<code>131,072</code> DOFs)</td>
          <td><code>K &le; 4&ndash;5</code> watertight stacked-section polyhedra (<code>144</code> tris / body, ~<code>70</code> DOFs)</td>
        </tr>
        <tr>
          <td>Boundaries &amp; Density</td>
          <td>Continuous voxel densities; requires focusing losses &amp; iso-surfacing</td>
          <td>Sharp analytical planar facets, exact constant <code>&Delta;&rho;<sub>k</sub></code> per body, zero halos</td>
        </tr>
        <tr>
          <td>Forward Physics</td>
          <td>Regular-grid Nagy FFT rectangular prisms (50 m cells)</td>
          <td>Exact differentiable Pohanka (1988) polygonal facets at arbitrary <code>(x,y,z)</code> stations</td>
        </tr>
        <tr>
          <td>Inference Loop</td>
          <td>Single-pass Swin-3D + FGN2 ensemble sampling (uncertainty maps)</td>
          <td>Closed-loop residual feedback (<code>t=0..4</code> grow/shrink) + optional 15-step Pohanka Adam polish</td>
        </tr>
        <tr>
          <td>3D Visualization</td>
          <td>WebGL2 3D volume raycasting (Iso/MIP) + draped relief + linked 2D profile</td>
          <td>Native WebGL2 3D faceted polyhedra + Mod3D sections + GT wireframe overlay (or Voxel toggle)</td>
        </tr>
        <tr>
          <td>Mod3D Workflow</td>
          <td>3D volumetric density prior / marching-cubes mesh extraction</td>
          <td>Directly editable Mod3D horizontal sections + instant C++ <code>pfld</code> interactive refinement</td>
        </tr>
      </tbody>
    </table>
  </section>

  <p class="footer-note">
    Mod3D &bull; Works offline over <code>file://</code> and on static web hosting &bull; Theme preference syncs across Overview, v-class, and p-class pages.
  </p>
</div>

<script src="demo_models.js"></script>
<script src="demo_p_models.js"></script>
<script>
(function() {{
  const root = document.documentElement;
  const btnL = document.getElementById('btnThemeLight');
  const btnD = document.getElementById('btnThemeDark');
  function applyTheme(t, persist) {{
    const val = (t === 'dark') ? 'dark' : 'light';
    root.setAttribute('data-theme', val);
    if (btnL) {{ btnL.classList.toggle('active', val === 'light'); btnL.setAttribute('aria-pressed', String(val === 'light')); }}
    if (btnD) {{ btnD.classList.toggle('active', val === 'dark'); btnD.setAttribute('aria-pressed', String(val === 'dark')); }}
    if (persist) {{ try {{ localStorage.setItem('mod3d_dashboard_theme', val); }} catch (_) {{}} }}
  }}
  applyTheme(root.getAttribute('data-theme') || 'light', false);
  if (btnL) btnL.addEventListener('click', () => applyTheme('light', true));
  if (btnD) btnD.addEventListener('click', () => applyTheme('dark', true));

  function esc(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}
  function renderModels(elId, list, page) {{
    const el = document.getElementById(elId);
    if (!el) return;
    if (!Array.isArray(list) || !list.length) {{
      el.innerHTML = '<div style="font-size:0.8rem;color:var(--text-secondary);">No models bundled yet.</div>';
      return;
    }}
    el.innerHTML = list.map(m => {{
      const bits = [];
      if (m.best_epoch != null) bits.push('Ep ' + m.best_epoch);
      if (m.n_samples != null) bits.push(m.n_samples + ' scenes');
      if (m.metrics && m.metrics.iou_3d != null) bits.push('IoU ' + (m.metrics.iou_3d * 100).toFixed(1) + '%');
      if (m.metrics && m.metrics.misfit_hard != null) bits.push('Mis ' + (m.metrics.misfit_hard * 100).toFixed(1) + '%');
      const href = page + '?model=' + encodeURIComponent(m.id);
      return `<a class="model-chip" href="${{href}}"><span class="m-name">${{esc(m.label || m.id)}}</span><span class="m-meta">${{esc(bits.join(' \\u00b7 '))}}</span></a>`;
    }}).join('');
  }}
  renderModels('vModelList', window.DEMO_MODELS || [], 'voxel.html');
  renderModels('pModelList', window.DEMO_P_MODELS || [], 'polyhedral.html');
}})();
</script>
</body>
</html>
"""


@torch.no_grad()
def evaluate_p1_checkpoint_to_bundle(
    checkpoint_path: str,
    model_id: str,
    label: str,
    n_samples: int = 32,
    polish_steps: int = 15,
    seed: int = 500021,
    batch_size: int = 8,
    device: torch.device | None = None,
    adaptive_stop: bool = False,
) -> tuple[dict, dict]:
    """Evaluate a ``p1`` checkpoint (default CPU, zero MPS impact) into a static demo bundle."""
    dev = device if device is not None else torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = AmoebaConfig(**ckpt["cfg"]) if isinstance(ckpt.get("cfg"), dict) else AmoebaConfig()
    mk = dict(ckpt.get("model_kwargs", {}))
    dk = dict(ckpt.get("data_kwargs", {})) if isinstance(ckpt.get("data_kwargs"), dict) else {}
    best_epoch = int(ckpt.get("epoch", 1))
    max_slots = int(mk.get("max_slots", 4))
    grid_n = int(dk.get("grid_n", 24))
    min_bodies = int(dk.get("min_bodies", 1))
    max_bodies = int(dk.get("max_bodies", min(3, max_slots)))
    hard_prob = float(dk.get("hard_prob", 0.0))
    clutter_prob = float(dk.get("clutter_prob", 0.0))
    prior_dropout = float(dk.get("prior_dropout", 0.35))
    rugged_prob = float(dk.get("rugged_prob", 0.0))

    is_p2 = ckpt.get("arch") == "p2"
    p2_eval_steps = int(ckpt.get("eval_max_steps", mk.get("n_evo_steps", 9)))
    if is_p2:
        model = PolyhedralAmoebaNetV2(cfg=cfg, **mk).to(dev).eval()
    else:
        model = PolyhedralAmoebaNet(cfg=cfg, **mk).to(dev).eval()
    model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
    del ckpt

    ds = PolyhedralSceneDataset(
        n_samples=n_samples,
        cfg=cfg,
        grid_n=grid_n,
        min_bodies=min_bodies,
        max_bodies=min(max_bodies, max_slots),
        max_slots=max_slots,
        hard_prob=hard_prob,
        clutter_prob=clutter_prob,
        prior_dropout=prior_dropout,
        rugged_prob=rugged_prob,
        seed=seed,
    )
    loader = DataLoader(ds, batch_size=min(batch_size, n_samples), shuffle=False, num_workers=0)

    syn_list = []
    out_list = []
    pol_list = []
    for raw in loader:
        syn = synthesize_p1_batch(raw, cfg, dev, station_chunk=576)
        if is_p2:
            out = model(
                syn["obs_gz"], syn["terrain"], syn["stations"],
                prior_vec=syn["prior_vec"], n_evo_steps=p2_eval_steps, adaptive_stop=adaptive_stop,
            )
        else:
            out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"])
        syn_list.append(syn)
        out_list.append(out)
        if polish_steps > 0:
            with torch.enable_grad():
                pol = polish_amoeba_state(
                    out["final"]["state"],
                    syn["obs_gz"],
                    syn["terrain"],
                    syn["stations"],
                    cfg,
                    prior_vec=syn["prior_vec"],
                    steps=polish_steps,
                    station_chunk=576,
                )
            pol_list.append(pol)

    def _cat_dec(dlist: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {k: torch.cat([d[k].detach().cpu() for d in dlist], dim=0)[:n_samples] for k in dlist[0].keys()}

    vis_syn = {
        "obs_gz": torch.cat([s["obs_gz"].detach().cpu() for s in syn_list], dim=0)[:n_samples],
        "clean_gz": torch.cat([s["clean_gz"].detach().cpu() for s in syn_list], dim=0)[:n_samples],
        "terrain": torch.cat([s["terrain"].detach().cpu() for s in syn_list], dim=0)[:n_samples],
        "stations": torch.cat([s["stations"].detach().cpu() for s in syn_list], dim=0)[:n_samples],
        "prior_vec": torch.cat([s["prior_vec"].detach().cpu() for s in syn_list], dim=0)[:n_samples],
        "gt_mask": torch.cat([s["gt_mask"].detach().cpu() for s in syn_list], dim=0)[:n_samples],
        "gt_dec": _cat_dec([s["gt_dec"] for s in syn_list]),
    }
    if all("scene_type_id" in s for s in syn_list):
        vis_syn["scene_type_id"] = torch.cat([s["scene_type_id"].detach().cpu() for s in syn_list], dim=0)[:n_samples]
    if all("terrain_type_id" in s for s in syn_list):
        vis_syn["terrain_type_id"] = torch.cat([s["terrain_type_id"].detach().cpu() for s in syn_list], dim=0)[:n_samples]

    n_steps = len(out_list[0]["trajectory"])
    traj = []
    for t in range(n_steps):
        traj.append({
            "step": t,
            "decoded": _cat_dec([o["trajectory"][t]["decoded"] for o in out_list]),
            "gz_pred": torch.cat([o["trajectory"][t]["gz_pred"].detach().cpu() for o in out_list], dim=0)[:n_samples],
        })
    vis_pol = None
    if pol_list:
        vis_pol = {
            "decoded": _cat_dec([p["decoded"] for p in pol_list]),
            "gz_pred": torch.cat([p["gz_pred"].detach().cpu() for p in pol_list], dim=0)[:n_samples],
        }

    # Compute summary benchmark metrics on these unseen demo scenes
    final_dec = traj[-1]["decoded"]
    faces_cpu = build_stacked_prism_faces(cfg.n_slices, cfg.n_angles)
    hard_dec = dict(final_dec)
    hard_dec["exist_prob"] = (final_dec["exist_prob"] >= 0.5).to(final_dec["exist_prob"].dtype)
    gz_hard, _ = amoeba_batch_forward_gz(hard_dec, faces_cpu, vis_syn["stations"], station_chunk=576, use_exist_gate=True)
    clean_f = vis_syn["clean_gz"].reshape(n_samples, -1)
    rms = torch.sqrt(clean_f.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
    mis_hard_per = torch.sqrt((gz_hard - clean_f).pow(2).mean(dim=1) + 1e-12) / rms

    matches = hungarian_match_amoebas(final_dec, vis_syn["gt_dec"], vis_syn["gt_mask"], cfg)
    iou_sum, pol_iou_sum, cnt_ok, rho_abs_sum, n_matched = 0.0, 0.0, 0, 0.0, 0
    vtrue_vols = []
    vpred_vols = []
    for bi in range(n_samples):
        tv = rasterize_decoded_amoeba(
            vis_syn["gt_dec"], batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M,
            terrain_hw=vis_syn["terrain"],
        )
        pv = rasterize_decoded_amoeba(
            final_dec, batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M,
            terrain_hw=vis_syn["terrain"],
        )
        vtrue_vols.append(tv.numpy())
        vpred_vols.append(pv.numpy())
        iou_sum += _compute_voxel_iou(pv, tv)
        if vis_pol is not None:
            pol_v = rasterize_decoded_amoeba(
                vis_pol["decoded"], batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M,
                terrain_hw=vis_syn["terrain"],
            )
            pol_iou_sum += _compute_voxel_iou(pol_v, tv)
        n_gt = int((vis_syn["gt_mask"][bi] > 0.5).sum().item())
        n_pr = int((final_dec["exist_prob"][bi] >= 0.5).sum().item())
        if n_gt == n_pr:
            cnt_ok += 1
        p_idx, g_idx = matches[bi]
        for pk, gm in zip(p_idx, g_idx):
            n_matched += 1
            rho_abs_sum += float((final_dec["rho"][bi, pk] - vis_syn["gt_dec"]["rho"][bi, gm]).abs().item())

    metrics = {
        "iou_3d": round(iou_sum / max(1, n_samples), 4),
        "cnt_acc": round(cnt_ok / max(1, n_samples), 4),
        "misfit_hard": round(float(mis_hard_per.mean().item()), 4),
        "rho_mae": round(rho_abs_sum / max(1, n_matched), 4),
    }
    if vis_pol is not None:
        pol_mis = torch.sqrt((vis_pol["gz_pred"] - clean_f).pow(2).mean(dim=1) + 1e-12) / rms
        metrics["polish_iou"] = round(pol_iou_sum / max(1, n_samples), 4)
        metrics["polish_misfit"] = round(float(pol_mis.mean().item()), 4)

    # Assemble preview_2d, vol3d_meta, and vol3d_best (with exact analytical 3D meshes + p1_steps)
    obs_64 = _upsample_2d_to_64(vis_syn["obs_gz"])
    terr_64 = _upsample_2d_to_64(vis_syn["terrain"])
    final_gz_64 = _upsample_2d_to_64(traj[-1]["gz_pred"].reshape(n_samples, 1, grid_n, grid_n))
    y_km = np.arange(NY) * CELL_M / 1000.0
    scene_type_ids = vis_syn.get("scene_type_id")
    terrain_type_ids = vis_syn.get("terrain_type_id")

    preview_samples = []
    meta_samples = []
    pred_b64_list = []
    vmax_preds = []
    pred_field_b64_list = []
    pred_field_vmax_list = []
    for bi in range(n_samples):
        tv = vtrue_vols[bi]
        pv = vpred_vols[bi]
        _, _, iy_pk = np.unravel_index(np.argmax(np.abs(tv)), tv.shape)
        iy_pk = int(iy_pk)
        vmax_s = round(max(0.1, float(np.abs(tv).max())), 3)
        stid = int(scene_type_ids[bi].item()) if scene_type_ids is not None else None
        ttid = int(terrain_type_ids[bi].item()) if terrain_type_ids is not None else None
        rel_m = float(terr_64[bi].max() - terr_64[bi].min())
        tag = _describe_gt_scene(
            vis_syn["gt_dec"], vis_syn["gt_mask"], bi,
            scene_type_id=stid, terrain_type_id=ttid, relief_m=rel_m,
        )

        preview_samples.append({
            "id": bi,
            "iy": iy_pk,
            "y_km": round(float(y_km[iy_pk]), 2),
            "vmax": vmax_s,
            "tag": tag,
            "truth_slice": np.round(tv[:, :, iy_pk], 3).tolist(),
            "pred_slice": np.round(pv[:, :, iy_pk], 3).tolist(),
            "terrain": np.round(terr_64[bi, :, iy_pk], 1).tolist(),
            "obs_profile": np.round(obs_64[bi, :, iy_pk], 3).tolist(),
            "pred_profile": np.round(final_gz_64[bi, :, iy_pk], 3).tolist(),
        })

        t_b64, t_vmax = encode_vol3d_rle_b64(tv, vmax=vmax_s)
        terr_b64 = encode_terrain_u16_b64(terr_64[bi], depth_total_m=NZ * CELL_M)
        obs_b64, obs_vmax = encode_field2d_i16_b64(obs_64[bi])
        meta_samples.append({
            "id": bi,
            "iy": iy_pk,
            "y_km": round(float(y_km[iy_pk]), 2),
            "vmax": t_vmax,
            "tag": tag,
            "truth_b64": t_b64,
            "terrain_b64": terr_b64,
            "obs_field_b64": obs_b64,
            "obs_field_vmax": obs_vmax,
            "gt_meshes": _extract_meshes_for_sample(vis_syn["gt_dec"], bi, exist_thresh=0.5),
        })

        vmax_p_in = max(0.1, vmax_s, float(np.abs(pv).max()))
        p_b64, p_vmax = encode_vol3d_rle_b64(pv, vmax=vmax_p_in)
        pred_b64_list.append(p_b64)
        vmax_preds.append(p_vmax)
        pf_b64, pf_vmax = encode_field2d_i16_b64(final_gz_64[bi])
        pred_field_b64_list.append(pf_b64)
        pred_field_vmax_list.append(pf_vmax)

    p1_steps = {}
    for t_idx in range(n_steps - 1):
        p1_steps[f"t{t_idx}"] = _encode_step_bundle(
            traj[t_idx]["decoded"],
            traj[t_idx]["gz_pred"],
            vis_syn["clean_gz"],
            grid_n,
            grid_n,
            n_samples,
            preview_samples,
            exist_thresh=0.5,
            terrain_b1hw=vis_syn["terrain"],
        )
    if vis_pol is not None:
        p1_steps["polish"] = _encode_step_bundle(
            vis_pol["decoded"],
            vis_pol["gz_pred"],
            vis_syn["clean_gz"],
            grid_n,
            grid_n,
            n_samples,
            preview_samples,
            exist_thresh=0.5,
            terrain_b1hw=vis_syn["terrain"],
        )

    final_bodies = [_extract_bodies_summary(final_dec, bi, exist_thresh=0.5) for bi in range(n_samples)]
    final_meshes = [_extract_meshes_for_sample(final_dec, bi, exist_thresh=0.5) for bi in range(n_samples)]
    final_misfits = [round(float(v), 4) for v in mis_hard_per.tolist()]

    vol3d_meta = {
        "nx": NX,
        "ny": NY,
        "nz": NZ,
        "cell": CELL_M,
        "p1_faces": faces_cpu.reshape(-1).tolist(),
        "p1_n_slices": int(cfg.n_slices),
        "p1_n_angles": int(cfg.n_angles),
        "p1_domain": [float(cfg.domain_x_m), float(cfg.domain_y_m), float(cfg.z_floor_m)],
        "samples": meta_samples,
    }
    vol3d_best = {
        "epoch": best_epoch,
        "vmax_preds": vmax_preds,
        "pred_b64": pred_b64_list,
        "pred_field_b64": pred_field_b64_list,
        "pred_field_vmax": pred_field_vmax_list,
        "p1_bodies": final_bodies,
        "pred_meshes": final_meshes,
        "p1_misfits": final_misfits,
        "p1_steps": p1_steps,
    }
    preview_2d = {
        "best_epoch": best_epoch,
        "meta": {
            "nx": NX,
            "ny": NY,
            "nz": NZ,
            "cell": CELL_M,
            "iy": preview_samples[0]["iy"],
            "y_km": preview_samples[0]["y_km"],
            "vmax": preview_samples[0]["vmax"],
            "truth_slice": preview_samples[0]["truth_slice"],
            "terrain": preview_samples[0]["terrain"],
            "obs_profile": preview_samples[0]["obs_profile"],
            "samples": preview_samples,
        },
        "pred_slice": preview_samples[0]["pred_slice"],
    }
    bundle = {
        "id": model_id,
        "label": label,
        "best_epoch": best_epoch,
        "n_samples": n_samples,
        "metrics": metrics,
        "preview_2d": preview_2d,
        "vol3d_meta": vol3d_meta,
        "vol3d_best": vol3d_best,
    }
    return bundle, metrics


def export_p_demo(
    model_specs: list[dict],
    out_dir: str,
    n_samples: int = 32,
    polish_steps: int = 15,
    seed: int = 500021,
    append: bool = False,
    prepend: bool = False,
    adaptive_stop: bool = False,
) -> dict:
    """Export ``p``-class models and refresh ``polyhedral.html``, ``voxel.html``, and ``index.html``."""
    os.makedirs(out_dir, exist_ok=True)
    p_manifest_path = os.path.join(out_dir, "demo_p_models.js")
    p_manifest = _load_manifest(p_manifest_path) if (append or prepend) else []
    by_id = {m["id"]: i for i, m in enumerate(p_manifest)}
    prepended = []
    written = []

    for idx, spec in enumerate(model_specs):
        mid = spec["id"]
        lbl = spec.get("label") or mid
        ckpt = spec["checkpoint"]
        s_n = int(spec.get("n_samples", n_samples))
        t0 = time.perf_counter()
        bundle, metrics = evaluate_p1_checkpoint_to_bundle(
            checkpoint_path=ckpt,
            model_id=mid,
            label=lbl,
            n_samples=s_n,
            polish_steps=polish_steps,
            seed=seed + idx * 1000,
            device=torch.device("cpu"),
            adaptive_stop=adaptive_stop,
        )
        dt = time.perf_counter() - t0
        fname = f"demo_{mid}.js"
        bundle_js = (
            "window.DEMO_P_BUNDLES = window.DEMO_P_BUNDLES || {};\n"
            f"window.DEMO_P_BUNDLES[{json.dumps(mid)}] = {_safe_json_dumps(bundle)};\n"
        )
        _atomic_write(os.path.join(out_dir, fname), bundle_js)
        written.append(fname)
        print(
            f"[export_demo_p] {mid} (Ep {bundle['best_epoch']}, {s_n} scenes, {dt:.1f}s CPU) -> {fname} "
            f"({len(bundle_js) / (1024 * 1024):.2f} MB) | IoU={metrics['iou_3d']:.3f} "
            f"polIoU={metrics.get('polish_iou', 0.0):.3f} cnt={metrics['cnt_acc']:.2f} "
            f"mis={metrics['misfit_hard']:.3f} polMis={metrics.get('polish_misfit', 0.0):.3f}",
            flush=True,
        )
        entry = {
            "id": mid,
            "label": lbl,
            "file": fname,
            "best_epoch": bundle["best_epoch"],
            "n_samples": s_n,
            "metrics": metrics,
        }
        if prepend:
            if mid in by_id:
                p_manifest = [m for m in p_manifest if m["id"] != mid]
                by_id = {m["id"]: i for i, m in enumerate(p_manifest)}
            prepended.append(entry)
        elif mid in by_id:
            p_manifest[by_id[mid]] = entry
        else:
            by_id[mid] = len(p_manifest)
            p_manifest.append(entry)

    if prepend and prepended:
        p_manifest = prepended + p_manifest

    _atomic_write(
        p_manifest_path,
        f"window.DEMO_P_MODELS = {json.dumps(p_manifest, indent=2)};\n",
    )

    # 1. Dedicated p-class Polyhedral viewer
    poly_html = build_p1_dashboard_html(
        demo_mode=True,
        demo_models=p_manifest,
        demo_nav_html=_nav_html("polyhedral"),
    )
    _atomic_write(os.path.join(out_dir, "polyhedral.html"), poly_html)

    # 2. Dedicated v-class Voxel viewer (preserving existing demo_models.js)
    v_manifest = _load_manifest(os.path.join(out_dir, "demo_models.js"))
    if v_manifest:
        voxel_html = _voxel_dashboard.build_dashboard_html(
            demo_mode=True,
            demo_models=v_manifest,
            demo_nav_html=_nav_html("voxel"),
        )
        _atomic_write(os.path.join(out_dir, "voxel.html"), voxel_html)

    # 3. Root landing page with method overview & routing
    _atomic_write(os.path.join(out_dir, "index.html"), build_demo_landing_html())
    return {
        "out_dir": out_dir,
        "p_models": p_manifest,
        "v_models": v_manifest,
        "written": written,
    }


def _parse_model_arg(spec_str: str) -> dict:
    """Parse ``id:checkpoint_path[:label]`` CLI specification."""
    parts = spec_str.split(":", 2)
    if len(parts) < 2:
        raise argparse.ArgumentTypeError(f"Expected id:checkpoint[:label], got '{spec_str}'")
    return {
        "id": parts[0].strip(),
        "checkpoint": parts[1].strip(),
        "label": parts[2].strip() if len(parts) >= 3 and parts[2].strip() else parts[0].strip(),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export p-class Polyhedral Neural Amoeba models to .inv/demo (CPU-only)")
    p.add_argument("--model", action="append", default=[], help="Spec 'id:checkpoint_path[:label]' (repeatable)")
    p.add_argument("--out-dir", type=str, default=os.path.normpath(os.path.join(_INV_DIR, "demo")))
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--polish-steps", type=int, default=15)
    p.add_argument("--seed", type=int, default=500000)
    p.add_argument("--threads", type=int, default=2, help="CPU threads (keeps active MPS training unaffected)")
    p.add_argument("--append", action="store_true")
    p.add_argument("--prepend", action="store_true")
    p.add_argument("--adaptive-stop", action="store_true", help="Enable p2 adaptive LW-residual early stopping (default: fixed full T)")
    args = p.parse_args(argv)

    torch.set_num_threads(max(1, int(args.threads)))
    specs = [_parse_model_arg(s) for s in args.model]
    res = export_p_demo(
        specs,
        out_dir=args.out_dir,
        n_samples=args.n_samples,
        polish_steps=args.polish_steps,
        seed=args.seed,
        append=args.append,
        prepend=args.prepend,
        adaptive_stop=args.adaptive_stop,
    )
    print(
        f"Demo updated in {res['out_dir']} | index.html + voxel.html ({len(res['v_models'])} v-class) + "
        f"polyhedral.html ({len(res['p_models'])} p-class)",
        flush=True,
    )


if __name__ == "__main__":
    main()
