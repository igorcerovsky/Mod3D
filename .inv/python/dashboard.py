"""Interactive HTML5/WebGL2 dashboard builder and live/static training monitor.

Separated from ``train.py`` so training orchestration remains focused solely on model training.
Provides ``build_dashboard_html`` (for both live training monitoring and ``export_demo.py``)
and ``TrainingMonitor`` (6-panel matplotlib monitor, history JSON/JS, and 3D volume sidecars).
"""

import html as _html
import json
import os

import numpy as np
import torch

from dataset import CELL, NX, NY, NZ, align_pred_field_to_obs_detrend
from vol3d_io import write_vol3d_sidecars


def build_dashboard_html(demo_mode=False, refresh_sec=60, version_tag="v6.1", demo_models=None, demo_nav_html=""):
    default_refresh = max(0, int(refresh_sec))
    page_title = (
        "Mod3D .inv \u2014 Swin-3D Virtual Inversion Preview"
        if demo_mode else
        "Mod3D .inv \u2014 Interactive Voxel Training Monitor"
    )
    nav_block = f"\n    {demo_nav_html}" if (demo_mode and demo_nav_html) else ""
    header_html = (
        f"""<header>
  <h1>Mod3D .inv &mdash; Swin-3D Virtual Inversion Preview <span class="tag">v-class Voxel &bull; 3D &amp; 2D Results</span></h1>
  <div class="header-actions">{nav_block}
    <div class="theme-switch" role="group" aria-label="Color theme">
      <button id="btnThemeLight" type="button" class="theme-opt active" data-theme-val="light" aria-pressed="true" title="Light theme">&#9728; Light</button>
      <button id="btnThemeDark" type="button" class="theme-opt" data-theme-val="dark" aria-pressed="false" title="Dark theme">&#9790; Dark</button>
    </div>
    <div class="status-badge" style="cursor:default;"><span class="status-dot"></span> <span id="statusText">BEST RESULT PREVIEW</span></div>
  </div>
</header>"""
        if demo_mode else
        """<header>
  <h1>Mod3D .inv &mdash; Swin 3D Voxel Inversion Monitor <span class="tag">Direct Numerical Voxel Rendering</span></h1>
  <div class="header-actions">
    <div class="theme-switch" role="group" aria-label="Color theme">
      <button id="btnThemeLight" type="button" class="theme-opt active" data-theme-val="light" aria-pressed="true" title="Light theme">&#9728; Light</button>
      <button id="btnThemeDark" type="button" class="theme-opt" data-theme-val="dark" aria-pressed="false" title="Dark theme">&#9790; Dark</button>
    </div>
    <button type="button" class="status-badge" id="statusBadge" title="Live data stream &bull; Click to toggle auto-refresh"><span class="status-dot"></span> <span id="statusText">LIVE DATA STREAM</span></button>
  </div>
</header>"""
    )
    playback_controls_html = (
        """  <div class="slider-group" id="demoModelGroup" style="display:none;flex:0 0 auto;min-width:0;">
    <label for="demoModelSelect" style="font-size:0.85rem;color:var(--text-secondary);font-weight:600;">Model</label>
    <select id="demoModelSelect" title="Select inversion model dataset" style="max-width:250px;"></select>
  </div>

  <div class="btn-group">
    <button id="btnSamplePrev" type="button" class="playback-btn" title="Previous Sample (&larr;)">&lsaquo; Prev</button>
    <button id="btnSampleNext" type="button" class="playback-btn" title="Next Sample (&rarr;)">Next &rsaquo;</button>
  </div>

  <div class="slider-group" id="sampleSliderGroup">
    <label for="sampleSlider" style="font-size:0.85rem;color:var(--text-secondary);font-weight:600;">Scene</label>
    <input type="range" id="sampleSlider" min="0" max="15" value="0" aria-label="Scene index">
    <select id="sampleSelect" aria-label="Select benchmark scene" title="Select benchmark scene" style="max-width:170px;"></select>
    <span class="epoch-label" id="sampleDisplay" style="color:var(--accent);display:none;">Sample #0</span>
  </div>"""
        if demo_mode else
        """  <div class="btn-group">
    <button id="btnFirst" type="button" class="playback-btn" title="First Epoch (Home)">&laquo; First</button>
    <button id="btnPrev" type="button" class="playback-btn" title="Previous Epoch (&larr;)">&lsaquo; Prev</button>
    <button id="btnPlay" type="button" class="playback-btn" title="Play/Pause Timelapse (Space)">&#9654; Play</button>
    <button id="btnNext" type="button" class="playback-btn" title="Next Epoch (&rarr;)">Next &rsaquo;</button>
    <button id="btnLatest" type="button" class="playback-btn" title="Latest Epoch (End)">Latest &raquo;</button>
  </div>

  <div class="slider-group">
    <label for="epochSlider" style="font-size:0.85rem;color:var(--text-secondary);font-weight:600;">Epoch</label>
    <input type="range" id="epochSlider" min="1" max="1" value="1" aria-label="Training epoch">
    <span class="epoch-label" id="epochDisplay">Epoch --/--</span>
  </div>

  <div class="slider-group" id="sampleSliderGroup">
    <label for="sampleSlider" style="font-size:0.85rem;color:var(--text-secondary);font-weight:600;">Val Sample</label>
    <input type="range" id="sampleSlider" min="0" max="15" value="0" aria-label="Validation sample">
    <span class="epoch-label" id="sampleDisplay" style="color:var(--accent);">Sample #0</span>
  </div>

  <select id="speedSelect" aria-label="Playback speed" title="Playback speed">
    <option value="1">1 fps (slow)</option>
    <option value="2" selected>2 fps (normal)</option>
    <option value="4">4 fps (fast)</option>
    <option value="8">8 fps (turbo)</option>
  </select>"""
    )
    follow_live_html = (
        "" if demo_mode else
        """    <label title="Automatically advance to new epochs during training">
      <input type="checkbox" id="chkFollowLive" checked> Follow Live
    </label>
    <select id="refreshIntervalSelect" aria-label="Auto-refresh interval" title="Auto-refresh interval for live training data">
      <option value="0">Refresh: Off</option>
      <option value="15">Refresh: 15s</option>
      <option value="30">Refresh: 30s</option>
      <option value="60">Refresh: 1m</option>
      <option value="120">Refresh: 2m</option>
      <option value="300">Refresh: 5m</option>
    </select>
    <button id="btnRefreshNow" type="button" class="playback-btn" aria-label="Poll latest training data now" title="Poll latest training data now" style="padding:2px 7px;">&#8635;</button>"""
    )
    metrics_html = (
        "" if demo_mode else
        """<div class="metrics-grid">
  <div class="metric-card" title="Total weighted training objective (lower is better).&#10;Minimizes the combined 3D density residual, surface gravity misfit, boundaries, and regularization."><div class="metric-name">Train Loss <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mTrainLoss">--</div></div>
  <div class="metric-card" title="Total weighted validation objective across stratified buckets (lower is better).&#10;Tracks overall generalization of 3D residual error and surface data fit."><div class="metric-name">Val Loss <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mValLoss">--</div></div>
  <div class="metric-card" style="display:none;" title="Composite checkpoint selection score balancing 3D IoU, depth accuracy, amplitude, and calibration (higher is better)."><div class="metric-name">Selection Score <span class="metric-dir">&uarr;</span></div><div class="metric-value" id="mSelScore" style="color:var(--green);">--</div></div>
  <div class="metric-card" title="Relative L2 surface gravity misfit: ||Pred gz - Obs gz|| / ||Obs gz|| (lower is better).&#10;Tracks the 2D Surface Gravity Residual map (not 3D voxels directly)."><div class="metric-name">Data Misfit <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mDataMisfit" style="color:var(--purple);">--</div></div>
  <div class="metric-card" title="3D Intersection-over-Union of |Pred| > 0.04 vs |Truth| > 0.04 g/cm^3 (higher is better).&#10;Tracks spatial support error in the residual map: misplaced edges, missing bottoms, and extra lobes."><div class="metric-name">3D IoU (50%) <span class="metric-dir">&uarr;</span></div><div class="metric-value" id="mIoU" style="color:var(--green);">--</div></div>
  <div class="metric-card" title="Absolute vertical centroid offset |z_pred - z_true| in meters (lower is better).&#10;Tracks vertical dipoles in the residual map (Teal above + Amber below, or vice versa)."><div class="metric-name">Centroid |dz| <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mCentroidDz" style="color:var(--red);">--</div></div>
  <div class="metric-card" title="Predicted vs. true signed mass ratio inside bodies (target -> 1.0).&#10;Tracks under- or over-estimated density amplitude lighting up body cores in the residual map."><div class="metric-name">Amp Ratio <span class="metric-dir">&rarr;1</span></div><div class="metric-value" id="mAmpRatio" style="color:var(--accent);">--</div></div>
  <div class="metric-card" title="Opposite-sign halo mass outside true bodies relative to true mass (lower is better).&#10;Tracks ghost rings and opposite-sign ringing halos in the residual map."><div class="metric-name">Opp Halo <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mHaloOpp" style="color:var(--amber);">--</div></div>
</div>"""
    )
    vol3d_ep_html = (
        "" if demo_mode else
        """      <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
      <span style="font-weight:600;" title="Choose which epoch 3D prediction snapshot is displayed">3D Ep:</span>
      <button type="button" class="vol3d-btn active" data-vol3d-ep="match" title="Show the latest 3D snapshot at or before the selected Epoch slider">Match</button>
      <button type="button" class="vol3d-btn" data-vol3d-ep="best" title="Always show the best checkpoint 3D volume (falls back to latest)">Best</button>
      <button type="button" class="vol3d-btn" data-vol3d-ep="latest" title="Always show the latest recorded 3D volume">Latest</button>"""
    )
    charts_html = (
        "" if demo_mode else
        """<div class="charts-grid">
  <div id="cardLoss" class="chart-card" data-chart-id="Loss">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Loss" title="Double-click to toggle full-size view">Train &amp; Validation Loss</span>
      <span class="chart-compact-actions">
        <span class="seg-switch" role="group" aria-label="Loss Y-axis scale">
          <button type="button" id="btnLossLog" class="seg-opt active" aria-pressed="true" title="Logarithmic Y axis">Log</button>
          <button type="button" id="btnLossLin" class="seg-opt" aria-pressed="false" title="Linear Y axis">Lin</button>
        </span>
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Loss" aria-expanded="false" aria-label="Expand Train &amp; Validation Loss chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbLoss" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legLoss" class="chart-legend"></div>
    <svg id="svgLoss" class="chart-svg"></svg>
  </div>
  <div id="cardMisfit" class="chart-card" data-chart-id="Misfit">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Misfit" title="Double-click to toggle full-size view">Data Misfit &amp; Relative Errors [0..max]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Misfit" aria-expanded="false" aria-label="Expand Data Misfit chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbMisfit" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legMisfit" class="chart-legend"></div>
    <svg id="svgMisfit" class="chart-svg"></svg>
  </div>
  <div id="cardIoU" class="chart-card" data-chart-id="IoU">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="IoU" title="Double-click to toggle full-size view">3D IoU &amp; Amplitude Recovery [0..1]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="IoU" aria-expanded="false" aria-label="Expand 3D IoU chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbIoU" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legIoU" class="chart-legend"></div>
    <svg id="svgIoU" class="chart-svg"></svg>
  </div>
  <div id="cardLithoUnc" class="chart-card" data-chart-id="LithoUnc">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="LithoUnc" title="Double-click to toggle full-size view">Lithology Recall &amp; Uncertainty Calibration [0..1]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="LithoUnc" aria-expanded="false" aria-label="Expand Lithology Recall chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbLithoUnc" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legLithoUnc" class="chart-legend"></div>
    <svg id="svgLithoUnc" class="chart-svg"></svg>
  </div>
  <div id="cardDz" class="chart-card" data-chart-id="Dz">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Dz" title="Double-click to toggle full-size view">Centroid Depth Error |dz| [m]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Dz" aria-expanded="false" aria-label="Expand Centroid Depth Error chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbDz" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legDz" class="chart-legend"></div>
    <svg id="svgDz" class="chart-svg"></svg>
  </div>
  <div id="cardRatio" class="chart-card" data-chart-id="Ratio">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Ratio" title="Double-click to toggle full-size view">Boundary Uncertainty Ratio &amp; AURC [log]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Ratio" aria-expanded="false" aria-label="Expand Boundary Uncertainty Ratio chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbRatio" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legRatio" class="chart-legend"></div>
    <svg id="svgRatio" class="chart-svg"></svg>
  </div>
  <div id="cardFgn" class="chart-card" data-chart-id="Fgn" style="display:none;">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Fgn" title="Double-click to toggle full-size view">FGN Ensemble (CRPS, Spread &amp; Member Halo)</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Fgn" aria-expanded="false" aria-label="Expand FGN Ensemble chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbFgn" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legFgn" class="chart-legend"></div>
    <svg id="svgFgn" class="chart-svg"></svg>
  </div>
  <div id="cardLossComp" class="chart-card chart-card-wide" style="display:none;">
    <h4>
      <span>Final Loss Components (Weighted Sum = Total Loss)</span>
      <span style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <span style="display:inline-flex;align-items:center;gap:4px;background:var(--surface-inset);border:1px solid var(--border);border-radius:4px;padding:1px 6px;font-size:0.68rem;" title="Slide to zoom into the last N epochs (rightmost = All)">
          <label for="compLastSlider" style="color:var(--text-secondary);">Window:</label>
          <input type="range" id="compLastSlider" min="5" max="100" value="100" aria-label="Loss components epoch window" style="width:92px;height:14px;margin:0;cursor:pointer;">
          <span id="compLastVal" style="min-width:48px;text-align:right;font-family:ui-monospace,monospace;font-weight:600;">All</span>
        </span>
        <span style="display:inline-flex;align-items:center;gap:2px;">
          <button type="button" class="playback-btn comp-win-btn" data-comp-last="0" style="padding:1px 5px;font-size:0.66rem;" title="Show all epochs">All</button>
          <button type="button" class="playback-btn comp-win-btn" data-comp-last="100" style="padding:1px 5px;font-size:0.66rem;" title="Show last 100 epochs">100</button>
          <button type="button" class="playback-btn comp-win-btn" data-comp-last="50" style="padding:1px 5px;font-size:0.66rem;" title="Show last 50 epochs">50</button>
          <button type="button" class="playback-btn comp-win-btn" data-comp-last="25" style="padding:1px 5px;font-size:0.66rem;" title="Show last 25 epochs">25</button>
        </span>
        <span style="display:inline-flex;align-items:center;gap:2px;">
          <button type="button" id="btnCompAll" class="playback-btn" style="padding:1px 5px;font-size:0.66rem;" title="Show all loss curves">Show All</button>
          <button type="button" id="btnCompNoTotal" class="playback-btn" style="padding:1px 5px;font-size:0.66rem;" title="Hide Total curve to zoom into components">No Total</button>
          <button type="button" id="btnCompNone" class="playback-btn" style="padding:1px 5px;font-size:0.66rem;" title="Hide all loss curves">None</button>
        </span>
        <span class="seg-switch" role="group" aria-label="Loss components split">
          <button type="button" id="btnCompVal" class="seg-opt active" aria-pressed="true" title="Validation weighted loss components">Val</button>
          <button type="button" id="btnCompTrain" class="seg-opt" aria-pressed="false" title="Training weighted loss components">Train</button>
        </span>
        <span class="seg-switch" role="group" aria-label="Loss components Y-axis scale">
          <button type="button" id="btnCompLog" class="seg-opt active" aria-pressed="true" title="Logarithmic Y axis">Log</button>
          <button type="button" id="btnCompLin" class="seg-opt" aria-pressed="false" title="Linear Y axis">Lin</button>
        </span>
        <span style="font-size:0.68rem;color:var(--text-secondary);">Click legend to toggle &bull; Shift/Dbl-click to solo</span>
      </span>
    </h4>
    <div id="legLossComp" class="chart-legend"></div>
    <svg id="svgLossComp" class="chart-svg chart-svg-tall"></svg>
  </div>
</div>"""
    )
    shortcut_html = (
        """<div class="shortcut-footer">
  Keyboard shortcuts: <kbd>&larr;</kbd> / <kbd>&rarr;</kbd> switch scenes &bull; <kbd>Home</kbd> / <kbd>End</kbd> first/last scene &bull; 2D: hover voxels &bull; 3D: drag to orbit, scroll to zoom, double-click to reset
</div>"""
        if demo_mode else
        """<div class="shortcut-footer">
  Keyboard shortcuts: <kbd>&larr;</kbd> / <kbd>&rarr;</kbd> step epochs &bull; <kbd>Space</kbd> play/pause &bull; <kbd>Home</kbd> / <kbd>End</kbd> first/latest &bull; Dbl-click graph to expand (<kbd>Esc</kbd> to collapse) &bull; 2D: hover voxels &bull; 3D: drag to orbit, scroll to zoom, double-click to reset
</div>"""
    )
    meta_name = _html.escape(f"vol3d_{version_tag}_meta.js" if (demo_mode and version_tag) else "vol3d_meta.js", quote=True)
    best_name = _html.escape(f"vol3d_{version_tag}_best.js" if (demo_mode and version_tag) else "vol3d_best.js", quote=True)
    if demo_mode and demo_models:
        default_bundle_file = _html.escape(str(demo_models[0]["file"]), quote=True)
        data_scripts_html = (
            '<script src="demo_models.js"></script>\n'
            f'<script src="{default_bundle_file}"></script>'
        )
    elif demo_mode:
        data_scripts_html = (
            f"""<script src="preview_2d.js"></script>
<script src="{meta_name}"></script>
<script src="{best_name}"></script>"""
        )
    else:
        data_scripts_html = """<script src="training_history.js"></script>
<script src="vol3d_meta.js"></script>
<script src="vol3d_index.js"></script>
<script src="vol3d_latest.js"></script>
<script src="vol3d_best.js"></script>"""

    html = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>__PAGE_TITLE__</title>
<script>
  try {
    const savedTheme = localStorage.getItem('mod3d_dashboard_theme');
    if (savedTheme === 'dark' || savedTheme === 'light') {
      document.documentElement.setAttribute('data-theme', savedTheme);
    }
  } catch (_) {}
</script>
<style>
  :root,
  [data-theme="light"] {
    color-scheme: light;
    --bg-page: #f1f5f9;
    --card-bg: #ffffff;
    --control-bg: #ffffff;
    --surface-inset: #f8fafc;
    --border: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --accent: #0284c7;
    --accent-soft: rgba(2, 132, 199, 0.10);
    --accent-border: rgba(2, 132, 199, 0.28);
    --accent-glow: rgba(2, 132, 199, 0.28);
    --accent-thumb-hover: #0369a1;
    --green: #15803d;
    --amber: #b45309;
    --red: #dc2626;
    --purple: #7c3aed;
    --status-bg: #dcfce7;
    --status-border: #86efac;
    --btn-hover-bg: #e2e8f0;
    --btn-active-bg: #0369a1;
    --btn-active-fg: #ffffff;
    --btn-active-border: #075985;
    --slider-track: #cbd5e1;
    --hover-pill-bg: #e2e8f0;
    --kbd-bg: #e2e8f0;
    --shadow-panel: 0 2px 10px rgba(15, 23, 42, 0.06);
    --shadow-card: 0 2px 8px rgba(15, 23, 42, 0.05);
  }
  [data-theme="dark"] {
    color-scheme: dark;
    --bg-page: #0b0f19;
    --card-bg: #131c2e;
    --control-bg: #1a2538;
    --surface-inset: #0f172a;
    --border: #24324d;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.15);
    --accent-border: rgba(56, 189, 248, 0.30);
    --accent-glow: rgba(56, 189, 248, 0.40);
    --accent-thumb-hover: #7dd3fc;
    --green: #4ade80;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #c084fc;
    --status-bg: #022c22;
    --status-border: #065f46;
    --btn-hover-bg: #24324d;
    --btn-active-bg: #0284c7;
    --btn-active-fg: #ffffff;
    --btn-active-border: #38bdf8;
    --slider-track: #24324d;
    --hover-pill-bg: #1e293b;
    --kbd-bg: #1e293b;
    --shadow-panel: 0 4px 12px rgba(0, 0, 0, 0.35);
    --shadow-card: 0 4px 14px rgba(0, 0, 0, 0.30);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background-color: var(--bg-page);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    padding: 8px 14px;
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 100vh;
  }
  input[type="radio"],
  input[type="checkbox"] {
    accent-color: var(--btn-active-bg);
  }
  button:focus-visible,
  select:focus-visible,
  input:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  header {
    width: 100%;
    max-width: 1360px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
  }
  h1 { font-size: 1.05rem; font-weight: 700; color: var(--accent); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  h1 span.tag { font-size: 0.65rem; padding: 2px 6px; border-radius: 4px; background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); font-weight: 600; text-transform: uppercase; }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .theme-switch {
    display: inline-flex;
    align-items: center;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px;
    gap: 2px;
  }
  .theme-opt {
    background: transparent;
    color: var(--text-secondary);
    border: none;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.72rem;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 0.15s, color 0.15s;
    line-height: 1.4;
  }
  .theme-opt:hover { color: var(--text-primary); }
  .theme-opt.active {
    background: var(--btn-active-bg);
    color: var(--btn-active-fg);
  }
  .status-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--status-bg);
    color: var(--green);
    border: 1px solid var(--status-border);
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 600;
    font-family: inherit;
    line-height: inherit;
    cursor: pointer;
    transition: background-color 0.15s, color 0.15s, border-color 0.15s;
  }
  .status-badge:hover {
    filter: brightness(0.95);
  }
  .status-badge.inactive {
    background: var(--surface-inset);
    color: var(--text-secondary);
    border-color: var(--border);
  }
  .status-dot {
    width: 6px;
    height: 6px;
    background: var(--green);
    border-radius: 50%;
    box-shadow: 0 0 6px var(--green);
    animation: pulse 1.8s infinite;
  }
  .status-badge.inactive .status-dot {
    background: var(--text-secondary);
    box-shadow: none;
    animation: none;
  }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.8); } }

  /* Toolbar */
  .controls-panel {
    width: 100%;
    max-width: 1360px;
    background: var(--control-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
    margin-bottom: 8px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    box-shadow: var(--shadow-panel);
    position: sticky;
    top: 6px;
    z-index: 100;
  }
  .btn-group { display: flex; align-items: center; gap: 3px; flex-wrap: wrap; flex-shrink: 0; }
  .playback-btn {
    background: var(--card-bg);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 4px 9px;
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
    min-height: 26px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .playback-btn:hover { background: var(--btn-hover-bg); border-color: var(--accent); }
  .playback-btn:active { transform: translateY(1px); }
  .playback-btn.active { background: var(--btn-active-bg); color: var(--btn-active-fg); border-color: var(--btn-active-border); }
  .slider-group {
    display: flex;
    align-items: center;
    gap: 8px;
    flex: 1 1 260px;
    min-width: min(260px, 100%);
  }
  .slider-group > span:first-child { white-space: nowrap; flex-shrink: 0; }
  input[type="range"] {
    flex: 1;
    min-width: 48px;
    -webkit-appearance: none;
    appearance: none;
    background: var(--slider-track);
    height: 6px;
    border-radius: 3px;
    outline: none;
    cursor: pointer;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--accent);
    cursor: pointer;
    box-shadow: 0 0 6px var(--accent-glow);
    transition: transform 0.1s, background 0.1s;
  }
  input[type="range"]::-webkit-slider-thumb:hover { transform: scale(1.2); background: var(--accent-thumb-hover); }
  input[type="range"]::-moz-range-thumb {
    width: 14px;
    height: 14px;
    border: none;
    border-radius: 50%;
    background: var(--accent);
    cursor: pointer;
    box-shadow: 0 0 6px var(--accent-glow);
  }
  .epoch-label {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--accent);
    background: var(--surface-inset);
    border: 1px solid var(--border);
    padding: 2px 8px;
    border-radius: 5px;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .toggle-group {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.78rem;
    color: var(--text-secondary);
    user-select: none;
  }
  .toggle-group label { display: flex; align-items: center; gap: 4px; cursor: pointer; }
  select {
    background: var(--card-bg);
    color: var(--text-primary);
    border: 1px solid var(--border);
    padding: 3px 6px;
    border-radius: 5px;
    font-size: 0.76rem;
    cursor: pointer;
    outline: none;
    flex-shrink: 0;
  }

  /* Metrics Grid */
  .metrics-grid {
    width: 100%;
    max-width: 1360px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
    gap: 6px;
    margin-bottom: 8px;
  }
  .metric-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    text-align: center;
  }
  .metric-name {
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 2px;
    font-weight: 600;
  }
  .metric-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-primary);
  }

  /* Voxel Canvas Display */
  .canvas-container {
    width: 100%;
    max-width: 1360px;
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 8px;
    box-shadow: var(--shadow-card);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .profile-bar-card {
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
  }
  .section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: nowrap;
    gap: 8px;
    min-height: 22px;
    margin-bottom: 3px;
  }
  .section-title {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-secondary);
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .section-title span.val { color: var(--accent); font-family: ui-monospace, monospace; }
  .hover-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    padding: 2px 8px;
    background: var(--hover-pill-bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--accent);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
    line-height: 1.35;
  }
  canvas.profile-canvas {
    width: 100%;
    height: 38px;
    display: block;
    background: var(--surface-inset);
    border-radius: 4px;
  }
  .voxel-grid-card {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    width: 100%;
  }
  @media (max-width: 900px) { .voxel-grid-card { grid-template-columns: 1fr; } }
  .overview-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    width: 100%;
  }
  .overview-grid.grid-dense { gap: 6px; }
  .overview-grid.grid-dense .sample-card-item { padding: 5px; gap: 3px; }
  .overview-grid.grid-dense .sample-card-header { font-size: 0.68rem; }
  .overview-grid.grid-dense .sample-card-header span.tag-pill { font-size: 0.64rem; }
  .layout-picker {
    display: inline-flex;
    align-items: center;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 4px;
    gap: 2px;
  }
  .layout-btn {
    background: transparent;
    color: var(--text-primary);
    border: none;
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 0.78rem;
    font-weight: 500;
    cursor: pointer;
    line-height: 1.3;
  }
  .layout-btn:hover { background: var(--btn-hover-bg); }
  .layout-btn.active {
    background: var(--btn-active-bg);
    color: var(--btn-active-fg);
    font-weight: 600;
  }
  .layout-sep {
    width: 1px;
    height: 14px;
    background: var(--border);
    margin: 0 3px;
  }
  .layout-dim-inp {
    width: 34px;
    padding: 1px 2px;
    font-size: 0.74rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    text-align: center;
    background: var(--control-bg);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-radius: 4px;
  }
  .layout-x {
    font-size: 0.72rem;
    color: var(--text-secondary);
    user-select: none;
  }
  .sample-card-item {
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    cursor: pointer;
    transition: border-color 0.15s, transform 0.1s;
  }
  .sample-card-item:hover { border-color: var(--accent); transform: translateY(-1px); }
  .sample-card-item.selected { border-color: var(--accent); box-shadow: 0 0 8px var(--accent-glow); }
  .sample-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text-secondary);
  }
  .sample-card-header span.tag-pill {
    color: var(--accent);
    font-family: ui-monospace, monospace;
    font-size: 0.68rem;
  }
  .sample-subpair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px;
  }
  .sample-subcol {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .sample-subcol-title {
    font-size: 0.62rem;
    color: var(--text-secondary);
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  canvas.sample-mini-canvas {
    width: 100%;
    aspect-ratio: 2 / 1;
    image-rendering: pixelated;
    border-radius: 3px;
    background: var(--surface-inset);
  }
  .canvas-panel {
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  .canvas-panel h3 {
    font-size: 0.76rem;
    font-weight: 600;
    margin-bottom: 4px;
    color: var(--text-secondary);
    width: 100%;
    text-align: left;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }
  .canvas-panel h3 span.badge {
    color: var(--accent);
    font-family: ui-monospace, monospace;
    font-weight: 700;
  }
  .field2d-controls {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .field2d-mode-group {
    display: inline-flex;
    align-items: center;
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px;
    gap: 1px;
  }
  .field2d-btn {
    background: transparent;
    color: var(--text-secondary);
    border: none;
    border-radius: 3px;
    padding: 0 5px;
    font-size: 0.65rem;
    font-weight: 600;
    line-height: 1.45;
    cursor: pointer;
  }
  .field2d-btn:hover { background: var(--btn-hover-bg); color: var(--text-primary); }
  .field2d-btn.active {
    background: var(--btn-active-bg);
    color: var(--btn-active-fg);
  }
  canvas.voxel-canvas {
    width: 100%;
    max-height: 175px;
    aspect-ratio: 2 / 1;
    image-rendering: pixelated;
    border-radius: 4px;
    background: var(--surface-inset);
    cursor: crosshair;
  }
  .mode-3d canvas.voxel-canvas {
    max-height: 255px;
    aspect-ratio: 16 / 9;
    image-rendering: auto;
    cursor: grab;
    touch-action: none;
  }
  .mode-3d canvas.voxel-canvas:active { cursor: grabbing; }
  .mode-3d canvas#cvsField2d,
  .mode-3d canvas#cvsField2d:active {
    cursor: crosshair;
    touch-action: auto;
  }
  .mode-3d canvas.voxel-canvas-2d,
  .mode-3d canvas.voxel-canvas-2d:active {
    max-height: 175px;
    aspect-ratio: 2 / 1;
    image-rendering: pixelated;
    cursor: crosshair;
    touch-action: auto;
  }
  .mode-3d canvas.sample-mini-canvas-2d,
  .mode-3d canvas.sample-mini-canvas-2d:active {
    aspect-ratio: 2 / 1;
    image-rendering: pixelated;
    cursor: crosshair;
    touch-action: auto;
  }
  .mode-3d canvas.sample-mini-canvas {
    aspect-ratio: 16 / 10;
    image-rendering: auto;
    cursor: grab;
    touch-action: none;
  }
  .mode-3d canvas.sample-mini-canvas:active { cursor: grabbing; }
  .vol3d-toolbar {
    display: none;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 5px 8px;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 0.72rem;
    color: var(--text-secondary);
  }
  .vol3d-toolbar.visible { display: flex; }
  .vol3d-group {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
  }
  .vol3d-btn {
    background: var(--card-bg);
    color: var(--text-primary);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 0.7rem;
    font-weight: 500;
    cursor: pointer;
    transition: background-color 0.12s, border-color 0.12s, color 0.12s;
  }
  .vol3d-btn:hover { background: var(--btn-hover-bg); border-color: var(--accent); }
  .vol3d-btn.active {
    background: var(--btn-active-bg);
    border-color: var(--btn-active-border);
    color: var(--btn-active-fg);
  }
  .seg-switch {
    display: inline-flex;
    align-items: center;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 2px;
    gap: 2px;
    font-size: 0.68rem;
  }
  .seg-opt {
    background: transparent;
    color: var(--text-secondary);
    border: none;
    border-radius: 3px;
    padding: 1px 6px;
    font-size: inherit;
    font-weight: 600;
    cursor: pointer;
    line-height: 1.35;
    transition: background-color 0.12s, color 0.12s;
  }
  .seg-opt:hover { color: var(--text-primary); background: var(--btn-hover-bg); }
  .seg-opt.active,
  .seg-active {
    background: var(--btn-active-bg);
    color: var(--btn-active-fg);
  }
  .vol3d-slider {
    width: 78px;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .vol3d-val {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--accent);
    min-width: 28px;
    font-size: 0.7rem;
  }
  .colorbar-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.7rem;
    color: var(--text-secondary);
    margin-top: 2px;
  }
  canvas#cvsColorbar { border-radius: 3px; border: 1px solid var(--border); }

  /* Charts */
  .charts-grid {
    width: 100%;
    max-width: 1360px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(360px, 100%), 1fr));
    gap: 8px;
    margin-bottom: 6px;
  }
  .chart-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
  }
  .chart-card-wide {
    grid-column: 1 / -1;
  }
  .chart-card-expanded {
    grid-column: 1 / -1;
    border-color: var(--accent);
    box-shadow: 0 2px 10px var(--accent-soft);
  }
  .chart-card h4 {
    font-size: 0.72rem;
    color: var(--text-secondary);
    font-weight: 600;
    margin-bottom: 3px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px 8px;
  }
  .chart-title-dbl {
    cursor: pointer;
    user-select: none;
  }
  .chart-title-dbl:hover {
    color: var(--text-primary);
  }
  .chart-compact-actions {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .chart-hint {
    font-size: 0.68rem;
    color: var(--text-secondary);
    font-weight: 400;
  }
  .chart-expand-btn {
    padding: 1px 5px;
    font-size: 0.68rem;
    line-height: 1.1;
  }
  .chart-exp-toolbar {
    display: none;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .chart-card-expanded .chart-exp-toolbar {
    display: flex;
  }
  .chart-card-expanded .chart-compact-actions {
    display: none;
  }
  .chart-card-expanded svg.chart-svg {
    height: 220px;
  }
  .chart-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 10px;
    margin-bottom: 4px;
    font-size: 0.65rem;
    color: var(--text-secondary);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .chart-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    cursor: help;
    border-bottom: 1px dotted transparent;
  }
  .chart-legend-item[title]:hover {
    border-bottom-color: var(--text-secondary);
  }
  .metric-dir {
    opacity: 0.78;
    font-weight: 700;
    font-size: 0.92em;
    margin-left: 1px;
  }
  .metric-card[title] { cursor: help; }
  .chart-legend-item.interactive {
    cursor: pointer;
    user-select: none;
    padding: 1px 4px;
    border-radius: 3px;
    border-bottom: none;
  }
  .chart-legend-item.interactive:hover {
    background: var(--surface-inset);
  }
  .chart-legend-item.muted {
    opacity: 0.35;
    text-decoration: line-through;
  }
  .chart-legend-swatch {
    width: 10px;
    height: 2.5px;
    border-radius: 1px;
    display: inline-block;
  }
  svg.chart-svg {
    width: 100%;
    height: 92px;
    display: block;
    cursor: pointer;
    user-select: none;
  }
  svg.chart-svg-tall {
    height: 220px;
  }

  .shortcut-footer {
    font-size: 0.68rem;
    color: var(--text-secondary);
    margin-top: 2px;
    margin-bottom: 8px;
    text-align: center;
  }
  kbd {
    background: var(--kbd-bg);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 1px 4px;
    font-size: 0.65rem;
    font-family: inherit;
  }

  /* Left Tabbed Settings Sidebar Layout */
  .app-shell {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    width: 100%;
    min-width: 0;
  }
  .settings-sidebar {
    flex: 0 0 288px;
    width: 288px;
    position: sticky;
    top: 10px;
    max-height: calc(100vh - 20px);
    overflow-y: auto;
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: var(--shadow-sm, 0 1px 4px rgba(0, 0, 0, 0.06));
    display: flex;
    flex-direction: column;
    transition: width 0.16s ease, flex-basis 0.16s ease;
  }
  .app-shell.sidebar-collapsed .settings-sidebar {
    flex: 0 0 38px;
    width: 38px;
    overflow: hidden;
  }
  .settings-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-inset);
    border-radius: 10px 10px 0 0;
    gap: 6px;
  }
  .settings-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--accent);
    white-space: nowrap;
  }
  .app-shell.sidebar-collapsed .settings-title,
  .app-shell.sidebar-collapsed .settings-tabs,
  .app-shell.sidebar-collapsed .settings-body {
    display: none;
  }
  .settings-collapse-btn {
    background: var(--control-bg);
    color: var(--text-secondary);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 0.74rem;
    font-weight: 700;
    cursor: pointer;
    line-height: 1.3;
  }
  .settings-collapse-btn:hover { color: var(--text-primary); border-color: var(--accent); }
  .settings-tabs {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 2px;
    padding: 5px 6px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-inset);
  }
  .settings-tab {
    background: transparent;
    color: var(--text-secondary);
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 0.72rem;
    font-weight: 650;
    cursor: pointer;
    text-align: center;
    transition: background-color 0.14s, color 0.14s, border-color 0.14s;
  }
  .settings-tab:hover { color: var(--text-primary); background: var(--card-bg); }
  .settings-tab.active {
    background: var(--btn-active-bg);
    color: var(--btn-active-fg);
    border-color: var(--btn-active-bg);
  }
  .settings-body {
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .settings-pane {
    display: none;
    flex-direction: column;
    gap: 10px;
  }
  .settings-pane.active { display: flex; }
  .dashboard-main {
    flex: 1 1 auto;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  /* Restyle existing toolbars cleanly inside the vertical left settings pane */
  .settings-pane .controls-panel {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 10px;
    padding: 0;
    margin: 0;
    background: transparent;
    border: none;
    box-shadow: none;
  }
  .settings-pane .btn-group {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .settings-pane .btn-group .playback-btn { flex: 1 1 auto; text-align: center; }
  .settings-pane .slider-group {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 4px;
    width: 100%;
    min-width: 0;
    flex: none !important;
  }
  .settings-pane .slider-group input[type="range"] { width: 100%; }
  .settings-pane .slider-group select { width: 100%; max-width: none !important; }
  .settings-pane .toggle-group {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 8px;
    margin-left: 0;
    border-top: 1px solid var(--border);
    padding-top: 9px;
  }
  .settings-pane .layout-picker {
    flex-wrap: wrap;
    justify-content: flex-start;
  }
  .settings-pane .vol3d-toolbar {
    display: flex !important;
    flex-direction: column;
    align-items: stretch;
    gap: 8px;
    margin: 0;
    padding: 0;
    border: none;
    background: transparent;
    box-shadow: none;
  }
  .settings-pane .vol3d-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px 6px;
    width: 100%;
  }
  .settings-pane .vol3d-group > span[style*="width:1px"] {
    width: 100% !important;
    height: 1px !important;
    margin: 4px 0 2px !important;
  }
  .settings-pane .vol3d-slider {
    flex: 1 1 120px;
    width: auto !important;
    min-width: 100px;
  }
  .settings-pane .vol3d-val { min-width: 42px; text-align: right; }
  .settings-pane #slice2dCoordVal { flex: 1 1 100%; min-width: 0 !important; text-align: left; }
  .settings-pane #vol3dFieldScale { flex: 1 1 100%; text-align: left; }
  .settings-pane select#speedSelect,
  .settings-pane select#refreshIntervalSelect { width: 100%; }
  .settings-pane #lblDiffToggle {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 8px;
    border-radius: 6px;
    background: var(--surface-inset);
    border: 1px solid var(--border);
    font-weight: 600;
  }
  @media (max-width: 960px) {
    .app-shell { flex-direction: column; }
    .settings-sidebar, .app-shell.sidebar-collapsed .settings-sidebar {
      flex: none;
      width: 100%;
      position: static;
      max-height: none;
    }
  }
</style>
</head>
<body>

__HEADER_HTML__

<div class="app-shell" id="appShell">
  <aside class="settings-sidebar" id="settingsSidebar" aria-label="Dashboard settings">
    <div class="settings-head">
      <span class="settings-title">&#9881; Settings</span>
      <button type="button" class="settings-collapse-btn" id="btnToggleSettings" title="Collapse or expand settings pane">&laquo;</button>
    </div>
    <div class="settings-tabs" role="tablist" aria-label="Settings groups">
      <button type="button" class="settings-tab active" role="tab" aria-selected="true" data-settings-tab="scene" title="Model, epoch/scene playback, mode, palette, layout">Scene</button>
      <button type="button" class="settings-tab" role="tab" aria-selected="false" data-settings-tab="profile" title="Interactive E-W / S-N 2D cross-section profile controls">Profile</button>
      <button type="button" class="settings-tab" role="tab" aria-selected="false" data-settings-tab="view3d" title="3D camera presets, threshold, opacity, terrain, relief &amp; diff options">3D View</button>
    </div>
    <div class="settings-body">
      <section class="settings-pane active" id="paneScene" data-settings-pane="scene" role="tabpanel">
        <div class="controls-panel">
__PLAYBACK_CONTROLS_HTML__

          <div class="toggle-group">
            <div style="display:flex;align-items:center;justify-content:space-between;background:var(--surface-inset);border:1px solid var(--border);border-radius:6px;padding:2px 4px;gap:2px;" title="Cross-section 2D X-Z, synchronized 3D WebGL2 volume raycasting, or linked 2D+3D interactive profile view">
              <label style="cursor:pointer;padding:2px 7px;border-radius:4px;flex:1;text-align:center;" id="lblRender2D" title="2D vertical density cross-section">
                <input type="radio" name="renderMode" value="2d" id="radRender2D" checked style="cursor:pointer;"> 2D
              </label>
              <label style="cursor:pointer;padding:2px 7px;border-radius:4px;flex:1;text-align:center;" id="lblRender3D" title="Interactive 3D volume raycasting with live moving profile plane (synchronized equal transform for Truth &amp; Predicted)">
                <input type="radio" name="renderMode" value="3d" id="radRender3D" style="cursor:pointer;"> 3D
              </label>
              <label style="cursor:pointer;padding:2px 7px;border-radius:4px;flex:1;text-align:center;" id="lblRender2D3D" title="Linked interactive 3D volume + live 2D cross-section profile sliced along the active E-W / S-N plane">
                <input type="radio" name="renderMode" value="2d3d" id="radRender2D3D" style="cursor:pointer;"> 2D+3D
              </label>
            </div>
            <div style="display:flex;align-items:center;background:var(--surface-inset);border:1px solid var(--border);border-radius:6px;padding:2px 4px;gap:2px;" title="Palette mode for 2D cross-sections and 3D volumes">
              <button type="button" class="layout-btn active" style="flex:1;" id="btnTopColormapPhysics" title="Continuous coolwarm relative density contrast (&plusmn;&Delta;&rho;)">Physics</button>
              <button type="button" class="layout-btn" style="flex:1;" id="btnTopColormapLitho" title="Discrete geological rock &amp; cavity classes">Lithology</button>
            </div>
            <div class="layout-picker" id="layoutPicker" title="Configurable grid layout (Rows &times; Columns) &mdash; presets or custom dimensions">
              <button type="button" class="layout-btn active" data-layout-preset="1x1" title="Single 1&times;1 view (Truth, Prediction, and optional Difference)">1</button>
              <button type="button" class="layout-btn" data-layout-preset="2x2" title="2 rows &times; 2 columns (4 scenes)">2&times;2</button>
              <button type="button" class="layout-btn" data-layout-preset="3x3" title="3 rows &times; 3 columns (9 scenes)">3&times;3</button>
              <button type="button" class="layout-btn" data-layout-preset="4x4" title="4 rows &times; 4 columns (16 scenes)">4&times;4</button>
              <button type="button" class="layout-btn" data-layout-preset="2x3" title="2 rows &times; 3 columns (6 scenes)">2&times;3</button>
              <button type="button" class="layout-btn" data-layout-preset="3x2" title="3 rows &times; 2 columns (6 scenes)">3&times;2</button>
              <span class="layout-sep" aria-hidden="true"></span>
              <input type="number" id="inpLayoutRows" class="layout-dim-inp" min="1" max="8" value="1" aria-label="Grid rows" title="Grid rows (1-8)">
              <span class="layout-x">&times;</span>
              <input type="number" id="inpLayoutCols" class="layout-dim-inp" min="1" max="8" value="1" aria-label="Grid columns" title="Grid columns (1-8)">
            </div>
__FOLLOW_LIVE_HTML__
            <label title="Toggle residual difference map (Predicted - Ground Truth)" id="lblDiffToggle">
              <input type="checkbox" id="chkShowDiff"> Difference Map
            </label>
          </div>
        </div>
      </section>

      <section class="settings-pane" id="paneProfile" data-settings-pane="profile" role="tabpanel">
        <div class="vol3d-toolbar" id="slice2dToolbar">
          <div class="vol3d-group">
            <span style="font-weight:600;" title="2D cross-section orientation for the active sample">Profile:</span>
            <button type="button" class="vol3d-btn active" id="btnSliceEW" title="East-West cross-section (X-Z at fixed Y)">E&ndash;W (X-Z)</button>
            <button type="button" class="vol3d-btn" id="btnSliceSN" title="South-North cross-section (Y-Z at fixed X)">S&ndash;N (Y-Z)</button>
            <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
            <button type="button" class="vol3d-btn" id="btnSlicePrev" title="Previous profile (&minus;1 cell)">&lsaquo;</button>
            <input type="range" id="slice2dSlider" class="vol3d-slider" min="0" max="63" value="32" aria-label="2D cross-section profile index" style="width:160px;" title="Scroll across all profiles for this sample">
            <button type="button" class="vol3d-btn" id="btnSliceNext" title="Next profile (+1 cell)">&rsaquo;</button>
            <span class="vol3d-val" id="slice2dCoordVal" style="min-width:118px;text-align:left;">Y = -- km</span>
            <button type="button" class="vol3d-btn" id="btnSliceReset" title="Reset this sample's profile to peak anomaly">Peak</button>
          </div>
          <div class="vol3d-group">
            <span id="slice2dHint" style="font-size:0.68rem;color:var(--text-secondary);">Synced 2D&ndash;3D profile &bull; Drag slider or scroll over 2D section to sweep</span>
          </div>
        </div>
      </section>

      <section class="settings-pane" id="paneView3d" data-settings-pane="view3d" role="tabpanel">
        <div class="vol3d-toolbar" id="vol3dToolbar">
          <div class="vol3d-group">
            <span style="font-weight:600;">View:</span>
            <button type="button" class="vol3d-btn active" data-cam-preset="iso" title="Isometric 3D view">Iso</button>
            <button type="button" class="vol3d-btn" data-cam-preset="front" title="Front X-Z view (aligned with 2D section)">Front X-Z</button>
            <button type="button" class="vol3d-btn" data-cam-preset="top" title="Top-down X-Y view">Top X-Y</button>
            <button type="button" class="vol3d-btn" data-cam-preset="side" title="Side Y-Z view">Side Y-Z</button>
            <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
            <button type="button" class="vol3d-btn active" id="btnRayComposite" title="Shaded 3D density compositing">Volume</button>
            <button type="button" class="vol3d-btn" id="btnRayMip" title="Maximum |density| intensity projection (reveals weak halos)">MIP</button>
            <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
            <span style="font-weight:600;" title="Color palette for 2D cross-sections and 3D volumes">Color:</span>
            <button type="button" class="vol3d-btn active" id="btnColormapCoolwarm" title="Continuous coolwarm relative density contrast (&plusmn;&Delta;&rho;)">Physics</button>
            <button type="button" class="vol3d-btn" id="btnColormapLitho" title="Discrete geological rock &amp; cavity classes">Lithology</button>
__VOL3D_EP_HTML__
          </div>
          <div class="vol3d-group">
            <label for="vol3dThreshSlider" style="font-weight:600;" title="Hide weak voxels below this fraction of vmax (50% matches IoU)">|&rho;| Thresh</label>
            <input type="range" id="vol3dThreshSlider" class="vol3d-slider" min="0" max="65" value="14">
            <span class="vol3d-val" id="vol3dThreshVal">14%</span>
            <label for="vol3dOpacitySlider" style="font-weight:600;" title="Ray opacity density gain">Opacity</label>
            <input type="range" id="vol3dOpacitySlider" class="vol3d-slider" min="2" max="30" value="12">
            <span class="vol3d-val" id="vol3dOpacityVal">1.2x</span>
            <label title="Clip air voxels above ground surface and draw terrain contour cap" style="display:inline-flex;align-items:center;gap:3px;cursor:pointer;">
              <input type="checkbox" id="chkVol3dTerrain" checked> Terrain
            </label>
            <label title="Render 3D terrain relief opaque (unchecked: transparent see-through)" style="display:inline-flex;align-items:center;gap:3px;cursor:pointer;">
              <input type="checkbox" id="chkVol3dTerrainOpaque"> Opaque
            </label>
            <label title="Show active interactive 2D profile plane inside 3D volume (E-W or S-N)" style="display:inline-flex;align-items:center;gap:3px;cursor:pointer;">
              <input type="checkbox" id="chkVol3dSlice" checked> Profile Plane
            </label>
            <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
            <span style="font-weight:600;" title="Ground Truth relief surface: show topography elevation or draped observed gravity field">Truth Relief:</span>
            <button type="button" class="vol3d-btn active" data-truth-relief-mode="topo" title="Show hypsometric topography elevation on Truth relief">Topography</button>
            <button type="button" class="vol3d-btn" data-truth-relief-mode="field" title="Drape observed Bouguer gravity anomaly gz on Truth relief">Field</button>
            <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
            <span style="font-weight:600;" title="Predicted relief surface: show predicted forward gravity field or difference (residual error)">Pred Relief:</span>
            <button type="button" class="vol3d-btn active" data-pred-relief-mode="inv" data-field-mode="inv" title="Drape Forward Inversion Bouguer anomaly on Predicted relief">Predicted</button>
            <button type="button" class="vol3d-btn" data-pred-relief-mode="diff" data-field-mode="diff" title="Drape Gravity Residual (Inversion minus Truth) on Predicted relief">Difference</button>
            <span style="width:1px;height:14px;background:var(--border);margin:0 2px;"></span>
            <span style="font-weight:600;" title="Predicted 3D volume: show predicted density contrast or signed difference voxels (Pred minus Truth)">Pred Vol:</span>
            <button type="button" class="vol3d-btn active" data-pred-vol-mode="pred" title="Render Predicted 3D density contrast volume">Predicted</button>
            <button type="button" class="vol3d-btn" data-pred-vol-mode="diff" title="Render 3D Difference voxels (Pred minus Truth) in a distinct Teal/Cyan to Amber/Magenta min-to-max scale">Difference</button>
            <span class="vol3d-val" id="vol3dFieldScale" style="min-width:68px;" title="Active surface relief color scale"></span>
            <span id="vol3dStatusPill" class="hover-pill" style="display:none;cursor:pointer;" title="Click to jump to nearest available 3D snapshot"></span>
          </div>
        </div>
      </section>
    </div>
  </aside>

  <main class="dashboard-main">
__METRICS_HTML__

<div class="canvas-container" id="canvasContainer">
  <div class="profile-bar-card">
    <div class="section-header">
      <div class="section-title">Surface Gravity Anomaly gz [mGal] along Profile <span class="val" id="profileYVal">Y = -- km</span></div>
      <div id="profileHoverVal" class="hover-pill">Move mouse over cross-section to inspect coordinates</div>
    </div>
    <canvas id="cvsProfile" class="profile-canvas" width="1280" height="70"></canvas>
  </div>

  <div class="section-header">
    <div class="section-title"><span id="sectionMainTitle">Subsurface Density Contrast Cross-Sections</span> <span class="val" id="gridDimVal">64 &times; 32 Voxels</span></div>
    <div id="voxelHoverPill" class="hover-pill">Hover over any voxel cell to inspect numerical values</div>
  </div>

  <div class="voxel-grid-card" id="voxelCardGrid">
    <div class="canvas-panel">
      <h3>Ground Truth Density Contrast <span class="badge">&plusmn;True</span></h3>
      <canvas id="cvsTruth" class="voxel-canvas" width="640" height="320"></canvas>
    </div>
    <div class="canvas-panel">
      <h3>Swin-3D Inversion Prediction <span class="badge" id="predEpochBadge">Epoch --</span></h3>
      <canvas id="cvsPred" class="voxel-canvas" width="640" height="320"></canvas>
    </div>
    <div class="canvas-panel" id="profile2dTruthPanel" style="display:none;">
      <h3>Ground Truth 2D Profile <span class="badge" id="profile2dTruthBadge">E&ndash;W</span></h3>
      <canvas id="cvsTruth2d" class="voxel-canvas voxel-canvas-2d" width="640" height="320"></canvas>
    </div>
    <div class="canvas-panel" id="profile2dPredPanel" style="display:none;">
      <h3>Predicted 2D Profile <span class="badge" id="profile2dPredBadge">E&ndash;W</span></h3>
      <canvas id="cvsPred2d" class="voxel-canvas voxel-canvas-2d" width="640" height="320"></canvas>
    </div>
    <div class="canvas-panel" id="diffPanel" style="display:none;">
      <h3>Inversion Residual Error (Predicted &minus; Ground Truth) <span class="badge">&Delta;&rho; Error</span></h3>
      <canvas id="cvsDiff" class="voxel-canvas" width="640" height="320"></canvas>
    </div>
    <div class="canvas-panel" id="field2dPanel" style="display:none;">
      <h3>
        <span id="field2dTitle">2D Surface Gravity Field (g<sub>z</sub>)</span>
        <span class="field2d-controls">
          <span class="field2d-mode-group" role="group" aria-label="2D gravity field mode">
            <button type="button" class="field2d-btn active" data-field2d-mode="obs" title="Observed 2D surface gravity anomaly">Obs</button>
            <button type="button" class="field2d-btn" data-field2d-mode="pred" title="Predicted forward 2D surface gravity anomaly">Pred</button>
            <button type="button" class="field2d-btn" data-field2d-mode="diff" title="2D surface gravity residual (Predicted minus Observed)">Diff</button>
          </span>
          <span class="badge" id="field2dRangeBadge">mGal</span>
        </span>
      </h3>
      <canvas id="cvsField2d" class="voxel-canvas" width="640" height="320"></canvas>
    </div>
  </div>

  <div class="overview-grid" id="overviewGrid" style="display:none;"></div>

  <div class="colorbar-row" id="colorBarRow">
    <span id="cbarMin">-0.50</span>
    <canvas id="cvsColorbar" width="260" height="12"></canvas>
    <span id="cbarMax">+0.50</span>
    <span id="cbarCaption" style="margin-left:6px;color:var(--text-secondary);">g/cm&sup3; (Indigo / Blue / Cyan: Cavity &amp; Negative &bull; White: 0 &bull; Yellow / Orange / Red / Maroon: Dense rock)</span>
  </div>
  <div class="colorbar-row" id="lithoLegendRow" style="display:none;flex-wrap:wrap;gap:8px 12px;font-size:11px;align-items:center;">
    <span style="font-weight:600;color:var(--text-primary);">Lithology:</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#1a237e;border:1px solid rgba(255,255,255,0.2);"></span> Air Cavity (&minus;2.67)</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#0288d1;"></span> Water Void (&minus;1.67)</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#8d6e63;"></span> Coal / Soft Clay</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#e0c29f;"></span> Sediment / Waste</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#455a64;opacity:0.35;border:1px solid var(--border);"></span> Host (0.0)</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#2e7d32;"></span> Mafic / Intrusion</span>
    <span style="display:inline-flex;align-items:center;gap:4px;"><span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:#d84315;"></span> High-Grade Ore</span>
  </div>
  <div class="colorbar-row" id="bouguerBarRow" style="display:none;">
    <span id="bbarMin">Min</span>
    <canvas id="cvsBouguerBar" width="260" height="10" style="border-radius:3px;border:1px solid var(--border);"></canvas>
    <span id="bbarMax">Max</span>
    <span style="margin-left:6px;color:var(--text-secondary);">mGal (Mod3D Bouguer g<sub>z</sub> draped on Predicted relief)</span>
  </div>
  <div class="colorbar-row" id="diffVolBarRow" style="display:none;">
    <span id="dbarMin">-0.50</span>
    <canvas id="cvsDiffVolBar" width="260" height="10" style="border-radius:3px;border:1px solid var(--border);"></canvas>
    <span id="dbarMax">+0.50</span>
    <span id="dbarCaption" style="margin-left:6px;color:var(--text-secondary);">g/cm&sup3; (Pred &minus; Truth 3D Difference: Teal/Cyan = Min [&minus;] &bull; Neutral = 0 &bull; Amber/Magenta = Max [+])</span>
  </div>
</div>

__CHARTS_HTML__

__SHORTCUT_HTML__
  </main>
</div>

__DATA_SCRIPTS_HTML__
<script>
(function() {
  const IS_DEMO_MODE = __IS_DEMO_MODE__;
  const DEFAULT_REFRESH_SEC = __DEFAULT_REFRESH_SEC__;
  function normalizeTrainingData(raw) {
    if (!raw) return { meta: null, epochs: [] };
    if (!Array.isArray(raw)) {
      if (raw.meta && Array.isArray(raw.meta.samples) && !raw.epochs) {
        return {
          meta: raw.meta,
          epochs: [{
            epoch: raw.best_epoch || 1,
            pred_slices: raw.meta.samples.map(s => s.pred_slice || [])
          }]
        };
      }
      if (raw.epochs && Array.isArray(raw.epochs)) return raw;
      return { meta: null, epochs: [] };
    }
    const epochs = raw;
    let sliceEntry = null;
    for (let i = epochs.length - 1; i >= 0; --i) {
      if (epochs[i].slice) { sliceEntry = epochs[i].slice; break; }
    }
    const truthMatrix = sliceEntry ? (sliceEntry.truth || sliceEntry.truth_slice || []) : [];
    const meta = {
      nx: (truthMatrix.length && truthMatrix[0]) ? truthMatrix[0].length : 64,
      ny: 64,
      nz: truthMatrix.length ? truthMatrix.length : 32,
      cell: 50.0,
      iy: sliceEntry ? (sliceEntry.iy != null ? sliceEntry.iy : 30) : 30,
      y_km: sliceEntry ? (sliceEntry.y_km != null ? sliceEntry.y_km : 1.5) : 1.5,
      vmax: sliceEntry ? (sliceEntry.vmax != null ? sliceEntry.vmax : 0.6) : 0.6,
      truth_slice: truthMatrix,
      terrain: sliceEntry ? (sliceEntry.terrain || []) : [],
      obs_profile: []
    };
    epochs.forEach(ep => {
      if (ep.slice && ep.slice.pred && !ep.pred_slice) {
        ep.pred_slice = ep.slice.pred;
      }
    });
    return { meta, epochs };
  }

  let trainingData = normalizeTrainingData(IS_DEMO_MODE ? window.PREVIEW_2D : (window.TRAINING_DATA || window.TRAINING_HISTORY || null));
  let currentIndex = -1;
  let currentSampleIndex = IS_DEMO_MODE ? 5 : 0;
  let gridStartIndex = IS_DEMO_MODE ? 5 : 0;
  let layoutRows = IS_DEMO_MODE ? 2 : 1;
  let layoutCols = IS_DEMO_MODE ? 2 : 1;
  let renderMode = IS_DEMO_MODE ? '2d3d' : '2d'; // '2d', '3d', or '2d3d'
  let desiredRenderMode = renderMode;
  let applyRenderModeFn = null;
  let lossLogScale = true;
  let compSplit = 'val';
  let compLogScale = true;
  let compLastN = 0; // 0 = show all epochs; >0 = show last N epochs
  const compHiddenKeys = new Set();
  try {
    const savedHidden = JSON.parse(localStorage.getItem('mod3d_comp_hidden') || '[]');
    if (Array.isArray(savedHidden)) savedHidden.forEach(k => compHiddenKeys.add(String(k)));
    const savedLast = parseInt(localStorage.getItem('mod3d_comp_last_n') || '0', 10);
    if (isFinite(savedLast) && savedLast >= 0) compLastN = savedLast;
  } catch (_) {}
  let isPlaying = false;
  let playTimer = null;
  let pollTimer = null;
  let hoverCell = null;
  let crosshairLocked = false;

  // Shared 3D camera & transfer-function state (guarantees identical transforms for Truth, Pred, Diff)
  const cam3d = { yaw: -0.62, pitch: -0.22, dist: 4.0 };
  const vol3dOpts = { thresh: 0.14, opacity: 1.2, style: 'composite', showTerrain: true, terrainOpaque: false, showSlice: true, truthReliefMode: 'topo', predReliefMode: 'inv', predVolMode: 'pred', fieldMode: 'inv', epMode: IS_DEMO_MODE ? 'best' : 'match' };
  const vol3dDiffRangeCache = new Map();
  let slice2dSource = '3d';
  const vol3dCache = new Map();
  const terr3dCache = new Map();
  const terrDepthCache = new Map();
  const terr3dRanges = new WeakMap();
  const field3dCache = new Map();
  const field3dTexCache = new Map();
  const slice2dStateBySample = new Map();
  const vol3dFetching = new Set();
  let vol3dRafId = 0;
  let suppressCardClickUntil = 0;

  const slider = document.getElementById('epochSlider');
  const epochDisplay = document.getElementById('epochDisplay');
  const sampleSlider = document.getElementById('sampleSlider');
  const sampleDisplay = document.getElementById('sampleDisplay');
  const sampleSelect = document.getElementById('sampleSelect');
  const demoModelGroup = document.getElementById('demoModelGroup');
  const demoModelSelect = document.getElementById('demoModelSelect');
  const btnSamplePrev = document.getElementById('btnSamplePrev');
  const btnSampleNext = document.getElementById('btnSampleNext');
  const sampleSliderGroup = document.getElementById('sampleSliderGroup');
  const canvasContainer = document.getElementById('canvasContainer');
  const sectionMainTitle = document.getElementById('sectionMainTitle');
  const slice2dToolbar = document.getElementById('slice2dToolbar');
  const btnSliceEW = document.getElementById('btnSliceEW');
  const btnSliceSN = document.getElementById('btnSliceSN');
  const btnSlicePrev = document.getElementById('btnSlicePrev');
  const btnSliceNext = document.getElementById('btnSliceNext');
  const btnSliceReset = document.getElementById('btnSliceReset');
  const slice2dSlider = document.getElementById('slice2dSlider');
  const slice2dCoordVal = document.getElementById('slice2dCoordVal');
  const vol3dToolbar = document.getElementById('vol3dToolbar');
  const vol3dStatusPill = document.getElementById('vol3dStatusPill');
  const radRender2D = document.getElementById('radRender2D');
  const radRender3D = document.getElementById('radRender3D');
  const radRender2D3D = document.getElementById('radRender2D3D');
  const lblRender2D = document.getElementById('lblRender2D');
  const lblRender3D = document.getElementById('lblRender3D');
  const lblRender2D3D = document.getElementById('lblRender2D3D');
  const slice2dSourceGroup = document.getElementById('slice2dSourceGroup');
  const radSlice2dFixed = document.getElementById('radSlice2dFixed');
  const radSlice2d3D = document.getElementById('radSlice2d3D');
  const lblSlice2dFixed = document.getElementById('lblSlice2dFixed');
  const lblSlice2d3D = document.getElementById('lblSlice2d3D');
  const btnRayComposite = document.getElementById('btnRayComposite');
  const btnRayMip = document.getElementById('btnRayMip');
  const vol3dThreshSlider = document.getElementById('vol3dThreshSlider');
  const vol3dThreshVal = document.getElementById('vol3dThreshVal');
  const vol3dOpacitySlider = document.getElementById('vol3dOpacitySlider');
  const vol3dOpacityVal = document.getElementById('vol3dOpacityVal');
  const chkVol3dTerrain = document.getElementById('chkVol3dTerrain');
  const chkVol3dTerrainOpaque = document.getElementById('chkVol3dTerrainOpaque');
  const chkVol3dSlice = document.getElementById('chkVol3dSlice');
  const vol3dFieldScale = document.getElementById('vol3dFieldScale');
  const inpLayoutRows = document.getElementById('inpLayoutRows');
  const inpLayoutCols = document.getElementById('inpLayoutCols');
  const lblDiffToggle = document.getElementById('lblDiffToggle');
  const voxelCardGrid = document.getElementById('voxelCardGrid');
  const overviewGrid = document.getElementById('overviewGrid');
  const btnFirst = document.getElementById('btnFirst');
  const btnPrev = document.getElementById('btnPrev');
  const btnPlay = document.getElementById('btnPlay');
  const btnNext = document.getElementById('btnNext');
  const btnLatest = document.getElementById('btnLatest');
  const btnThemeLight = document.getElementById('btnThemeLight');
  const btnThemeDark = document.getElementById('btnThemeDark');
  const statusBadge = document.getElementById('statusBadge');
  const statusText = document.getElementById('statusText');
  const speedSelect = document.getElementById('speedSelect');
  const chkFollowLive = document.getElementById('chkFollowLive');
  const refreshIntervalSelect = document.getElementById('refreshIntervalSelect');
  const btnRefreshNow = document.getElementById('btnRefreshNow');
  const chkShowDiff = document.getElementById('chkShowDiff');
  const profile2dTruthPanel = document.getElementById('profile2dTruthPanel');
  const profile2dPredPanel = document.getElementById('profile2dPredPanel');
  const profile2dTruthBadge = document.getElementById('profile2dTruthBadge');
  const profile2dPredBadge = document.getElementById('profile2dPredBadge');
  const diffPanel = document.getElementById('diffPanel');
  const field2dPanel = document.getElementById('field2dPanel');
  const field2dTitle = document.getElementById('field2dTitle');
  const field2dRangeBadge = document.getElementById('field2dRangeBadge');
  const predEpochBadge = document.getElementById('predEpochBadge');
  const voxelHoverPill = document.getElementById('voxelHoverPill');
  const profileHoverVal = document.getElementById('profileHoverVal');
  const profileYVal = document.getElementById('profileYVal');
  const gridDimVal = document.getElementById('gridDimVal');
  const cbarMin = document.getElementById('cbarMin');
  const cbarMax = document.getElementById('cbarMax');

  // Canvases
  const cvsProfile = document.getElementById('cvsProfile');
  const cvsTruth = document.getElementById('cvsTruth');
  const cvsPred = document.getElementById('cvsPred');
  const cvsTruth2d = document.getElementById('cvsTruth2d');
  const cvsPred2d = document.getElementById('cvsPred2d');
  const cvsDiff = document.getElementById('cvsDiff');
  const cvsField2d = document.getElementById('cvsField2d');
  let field2dMode = 'obs'; // 'obs' | 'pred' | 'diff'
  let field2dHover = null; // { ix, iy }
  let field2dLayout = null;
  let field2dLastRenderKey = '';

  function is3dMode() {
    return renderMode === '3d' || renderMode === '2d3d';
  }
  function is2dInteractiveProfileActive() {
    return hasVol3dSamples() && (is3dMode() || IS_DEMO_MODE || slice2dSource === '3d');
  }
  const cvsColorbar = document.getElementById('cvsColorbar');
  const colorBarRow = document.getElementById('colorBarRow');
  const lithoLegendRow = document.getElementById('lithoLegendRow');
  const cbarCaption = document.getElementById('cbarCaption');
  const btnColormapCoolwarm = document.getElementById('btnColormapCoolwarm');
  const btnColormapLitho = document.getElementById('btnColormapLitho');
  const btnTopColormapPhysics = document.getElementById('btnTopColormapPhysics');
  const btnTopColormapLitho = document.getElementById('btnTopColormapLitho');
  let colormapMode = 'coolwarm'; // 'coolwarm' | 'lithology'
  const bouguerBarRow = document.getElementById('bouguerBarRow');
  const cvsBouguerBar = document.getElementById('cvsBouguerBar');
  const bbarMin = document.getElementById('bbarMin');
  const bbarMax = document.getElementById('bbarMax');
  const diffVolBarRow = document.getElementById('diffVolBarRow');
  const cvsDiffVolBar = document.getElementById('cvsDiffVolBar');
  const dbarMin = document.getElementById('dbarMin');
  const dbarMax = document.getElementById('dbarMax');
  const dbarCaption = document.getElementById('dbarCaption');

  function isDarkTheme() {
    return document.documentElement.getAttribute('data-theme') === 'dark';
  }

  function getThemePalette() {
    if (isDarkTheme()) {
      return {
        surfaceBg: '#0f172a',
        placeholderBg: '#1e293b',
        placeholderBorder: 'rgba(255,255,255,0.08)',
        textMuted: '#94a3b8',
        axisText: '#94a3b8',
        axisLine: '#334155',
        gridLine: '#1e293b',
        scrubber: '#f8fafc',
        voxelBorder: 'rgba(255,255,255,0.10)',
        zeroLine: 'rgba(255,255,255,0.15)',
        hoverGuide: 'rgba(255,255,255,0.70)',
        profileFill: 'rgba(56,189,248,0.15)',
        accent: '#38bdf8',
        terrainLine: '#0f172a',
        airFill: 'rgba(100,116,139,0.85)',
        lossColor: '#38bdf8',
        valColor: '#4ade80',
        misfitColor: '#c084fc',
        dzColor: '#f87171',
      };
    }
    return {
      surfaceBg: '#f8fafc',
      placeholderBg: '#f1f5f9',
      placeholderBorder: 'rgba(15,23,42,0.14)',
      textMuted: '#475569',
      axisText: '#475569',
      axisLine: '#94a3b8',
      gridLine: '#e2e8f0',
      scrubber: '#0f172a',
      voxelBorder: 'rgba(15,23,42,0.16)',
      zeroLine: 'rgba(15,23,42,0.20)',
      hoverGuide: 'rgba(15,23,42,0.65)',
      profileFill: 'rgba(2,132,199,0.14)',
      accent: '#0284c7',
      terrainLine: '#0f172a',
      airFill: 'rgba(148,163,184,0.72)',
      lossColor: '#0284c7',
      valColor: '#15803d',
      misfitColor: '#7c3aed',
      dzColor: '#dc2626',
    };
  }

  function applyTheme(theme, redraw) {
    const t = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', t);
    try { localStorage.setItem('mod3d_dashboard_theme', t); } catch (_) {}
    if (btnThemeLight) {
      btnThemeLight.classList.toggle('active', t === 'light');
      btnThemeLight.setAttribute('aria-pressed', String(t === 'light'));
    }
    if (btnThemeDark) {
      btnThemeDark.classList.toggle('active', t === 'dark');
      btnThemeDark.setAttribute('aria-pressed', String(t === 'dark'));
    }
    if (redraw) {
      drawColorbar();
      if (!IS_DEMO_MODE) renderAllCharts();
      renderCurrentVoxelData();
      renderProfileCanvas();
      if (!IS_DEMO_MODE && currentIndex >= 0) updateChartScrubbers(currentIndex);
    }
  }

  let currentRefreshSec = DEFAULT_REFRESH_SEC;

  function updateLiveStatusBadge() {
    if (IS_DEMO_MODE || !statusBadge) return;
    const isRefreshOn = currentRefreshSec > 0;
    const isFollowLive = chkFollowLive ? chkFollowLive.checked : true;
    const isLive = isRefreshOn && isFollowLive;

    statusBadge.classList.toggle('inactive', !isLive);
    if (!isRefreshOn) {
      if (statusText) statusText.textContent = 'LIVE DATA STREAM (OFF)';
      statusBadge.title = 'Live auto-refresh is OFF \u2022 Click to enable';
    } else if (!isFollowLive) {
      if (statusText) statusText.textContent = 'LIVE DATA STREAM (PAUSED)';
      statusBadge.title = 'Follow Live is unchecked \u2022 Click to follow live';
    } else {
      if (statusText) statusText.textContent = 'LIVE DATA STREAM';
      const intervalDesc = currentRefreshSec >= 60 ? (currentRefreshSec / 60) + 'm' : currentRefreshSec + 's';
      statusBadge.title = `Live auto-refresh is ON (${intervalDesc}) \u2022 Click to turn off`;
    }
  }

  function getInitialRefreshSec() {
    if (IS_DEMO_MODE) return 0;
    try {
      const saved = localStorage.getItem('mod3d_dashboard_refresh_sec');
      if (saved !== null) {
        const parsed = parseInt(saved, 10);
        if (!isNaN(parsed) && parsed >= 0) return parsed;
      }
    } catch (_) {}
    return DEFAULT_REFRESH_SEC;
  }

  function setRefreshInterval(sec, persist) {
    const parsed = parseInt(sec, 10);
    const s = Math.max(0, isNaN(parsed) ? 0 : parsed);
    currentRefreshSec = s;
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (refreshIntervalSelect) {
      const valStr = String(s);
      if (!Array.from(refreshIntervalSelect.options).some(o => o.value === valStr)) {
        const opt = document.createElement('option');
        opt.value = valStr;
        opt.textContent = s >= 60 && s % 60 === 0 ? `Refresh: ${s / 60}m` : `Refresh: ${s}s`;
        refreshIntervalSelect.appendChild(opt);
      }
      refreshIntervalSelect.value = valStr;
    }
    if (persist) {
      try { localStorage.setItem('mod3d_dashboard_refresh_sec', String(s)); } catch (_) {}
    }
    if (!IS_DEMO_MODE && s > 0) {
      pollTimer = setInterval(pollData, s * 1000);
    }
    updateLiveStatusBadge();
  }

  function activateDemoBundle(entry, bundle) {
    if (!bundle) return;
    window.PREVIEW_2D = bundle.preview_2d;
    window.VOL3D_META = bundle.vol3d_meta;
    window.VOL3D_EPOCHS = {};
    if (bundle.vol3d_best) {
      const ep = bundle.best_epoch || bundle.vol3d_best.epoch || 1;
      window.VOL3D_EPOCHS[ep] = bundle.vol3d_best;
      window.VOL3D_BEST_EPOCH = ep;
    } else {
      delete window.VOL3D_BEST_EPOCH;
    }
    vol3dCache.clear();
    vol3dDiffRangeCache.clear();
    terr3dCache.clear();
    terrDepthCache.clear();
    field3dCache.clear();
    field3dTexCache.clear();
    slice2dStateBySample.clear();
    lastSyncedSig = '';
    hoverCell = null;
    crosshairLocked = false;
    if (overviewGrid && overviewGrid.dataset) overviewGrid.dataset.rangeKey = '';
    if (sampleSelect) sampleSelect.innerHTML = '';
    if (statusText && entry) {
      const epTag = bundle.best_epoch ? ` \u00b7 Ep ${bundle.best_epoch}` : '';
      statusText.textContent = `${entry.label || entry.id}${epTag}`;
    }
    currentIndex = -1;
    syncData(window.PREVIEW_2D);
  }

  function loadAndSelectDemoModel(modelId) {
    const models = Array.isArray(window.DEMO_MODELS) ? window.DEMO_MODELS : [];
    if (!models.length) return;
    const entry = models.find(m => m.id === modelId) || models[0];
    if (demoModelSelect) demoModelSelect.value = entry.id;
    try { localStorage.setItem('mod3d_demo_model_id', entry.id); } catch (_) {}
    const bundles = window.DEMO_BUNDLES || {};
    if (bundles[entry.id]) {
      activateDemoBundle(entry, bundles[entry.id]);
      return;
    }
    if (statusText) statusText.textContent = `LOADING ${entry.label || entry.id}...`;
    if (demoModelSelect) demoModelSelect.disabled = true;
    const s = document.createElement('script');
    s.src = entry.file;
    s.onload = () => {
      s.remove();
      if (demoModelSelect) demoModelSelect.disabled = false;
      const b = (window.DEMO_BUNDLES || {})[entry.id];
      if (b) activateDemoBundle(entry, b);
      else if (statusText) statusText.textContent = `FAILED TO LOAD ${entry.id}`;
    };
    s.onerror = () => {
      s.remove();
      if (demoModelSelect) demoModelSelect.disabled = false;
      if (statusText) statusText.textContent = `FAILED TO LOAD ${entry.file}`;
    };
    document.head.appendChild(s);
  }

  function initDemoModels() {
    const models = Array.isArray(window.DEMO_MODELS) ? window.DEMO_MODELS : [];
    if (!models.length) {
      syncData(trainingData);
      return;
    }
    if (demoModelSelect && demoModelGroup) {
      demoModelSelect.innerHTML = '';
      models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.label || m.id;
        demoModelSelect.appendChild(opt);
      });
      demoModelGroup.style.display = 'flex';
      demoModelSelect.addEventListener('change', () => {
        loadAndSelectDemoModel(demoModelSelect.value);
      });
    }
    let initialId = models[0].id;
    try {
      const urlModel = new URLSearchParams(window.location.search).get('model');
      const saved = localStorage.getItem('mod3d_demo_model_id');
      if (urlModel && models.some(m => m.id === urlModel)) initialId = urlModel;
      else if (saved && models.some(m => m.id === saved)) initialId = saved;
    } catch (_) {}
    loadAndSelectDemoModel(initialId);
  }

  function initSettingsSidebar() {
    const shell = document.getElementById('appShell');
    const btnToggle = document.getElementById('btnToggleSettings');
    const tabs = Array.from(document.querySelectorAll('[data-settings-tab]'));
    const panes = Array.from(document.querySelectorAll('[data-settings-pane]'));
    if (!shell || !tabs.length) return;

    const activateTab = (key, persist) => {
      const target = tabs.some(t => t.dataset.settingsTab === key) ? key : 'scene';
      tabs.forEach(t => {
        const on = t.dataset.settingsTab === target;
        t.classList.toggle('active', on);
        t.setAttribute('aria-selected', String(on));
      });
      panes.forEach(p => {
        p.classList.toggle('active', p.dataset.settingsPane === target);
      });
      if (persist) {
        try { localStorage.setItem('mod3d_settings_tab', target); } catch (_) {}
      }
    };

    tabs.forEach(t => {
      t.addEventListener('click', () => activateTab(t.dataset.settingsTab, true));
    });
    let savedTab = 'scene';
    try { savedTab = localStorage.getItem('mod3d_settings_tab') || 'scene'; } catch (_) {}
    activateTab(savedTab, false);

    const setCollapsed = (col, persist) => {
      shell.classList.toggle('sidebar-collapsed', col);
      if (btnToggle) {
        btnToggle.innerHTML = col ? '&raquo;' : '&laquo;';
        btnToggle.title = col ? 'Expand settings pane' : 'Collapse settings pane';
      }
      if (persist) {
        try { localStorage.setItem('mod3d_settings_collapsed', col ? '1' : '0'); } catch (_) {}
      }
    };
    let savedCol = false;
    try { savedCol = localStorage.getItem('mod3d_settings_collapsed') === '1'; } catch (_) {}
    setCollapsed(savedCol, false);
    if (btnToggle) {
      btnToggle.addEventListener('click', () => setCollapsed(!shell.classList.contains('sidebar-collapsed'), true));
    }
  }

  function init() {
    initSettingsSidebar();
    setupControls();
    drawColorbar();
    if (IS_DEMO_MODE && Array.isArray(window.DEMO_MODELS) && window.DEMO_MODELS.length) {
      initDemoModels();
    } else {
      syncData(trainingData);
    }
    if (!IS_DEMO_MODE) {
      setRefreshInterval(getInitialRefreshSec(), false);
      document.addEventListener('visibilitychange', () => {
        if (!document.hidden && currentRefreshSec > 0) pollData();
      });
    }
  }

  function setupControls() {
    applyTheme(isDarkTheme() ? 'dark' : 'light', false);
    if (btnThemeLight) btnThemeLight.addEventListener('click', () => applyTheme('light', true));
    if (btnThemeDark) btnThemeDark.addEventListener('click', () => applyTheme('dark', true));
    if (!IS_DEMO_MODE) {
      if (refreshIntervalSelect) {
        refreshIntervalSelect.addEventListener('change', e => setRefreshInterval(e.target.value, true));
      }
      if (btnRefreshNow) {
        btnRefreshNow.addEventListener('click', () => pollData());
      }
      if (chkFollowLive) {
        chkFollowLive.addEventListener('change', () => {
          updateLiveStatusBadge();
          if (chkFollowLive.checked) {
            const epList = getEpochs();
            if (epList.length > 0) showEpoch(epList.length - 1);
          }
        });
      }
      if (statusBadge) {
        statusBadge.addEventListener('click', () => {
          const isRefreshOn = currentRefreshSec > 0;
          const isFollowLive = chkFollowLive ? chkFollowLive.checked : true;
          if (isRefreshOn && isFollowLive) {
            setRefreshInterval(0, true);
          } else {
            if (chkFollowLive) chkFollowLive.checked = true;
            const targetSec = currentRefreshSec > 0 ? currentRefreshSec : (DEFAULT_REFRESH_SEC || 60);
            setRefreshInterval(targetSec, true);
            pollData();
          }
        });
      }
    }

    if (slider) {
      slider.addEventListener('input', e => {
        stopPlayback();
        showEpoch(parseInt(e.target.value, 10) - 1);
      });
    }

    if (sampleSlider) {
      sampleSlider.addEventListener('input', e => {
        showSample(parseInt(e.target.value, 10));
      });
    }
    if (sampleSelect) {
      sampleSelect.addEventListener('change', e => {
        showSample(parseInt(e.target.value, 10), { selectOnly: true });
      });
    }
    if (btnSamplePrev) {
      btnSamplePrev.addEventListener('click', () => showSample(gridStartIndex - 1));
    }
    if (btnSampleNext) {
      btnSampleNext.addEventListener('click', () => showSample(gridStartIndex + 1));
    }

    function updateCanvasDimensionsForRenderMode() {
      const m3d = is3dMode();
      const w1 = 640, h1 = m3d ? 360 : 320;
      [cvsTruth, cvsPred, cvsDiff, cvsField2d].forEach(c => {
        if (c && (c.width !== w1 || c.height !== h1)) {
          c.width = w1;
          c.height = h1;
        }
      });
      [cvsTruth2d, cvsPred2d].forEach(c => {
        if (c && (c.width !== 640 || c.height !== 320)) {
          c.width = 640;
          c.height = 320;
        }
      });
      const showLinked2d = (renderMode === '2d3d');
      if (profile2dTruthPanel) profile2dTruthPanel.style.display = showLinked2d ? 'flex' : 'none';
      if (profile2dPredPanel) profile2dPredPanel.style.display = showLinked2d ? 'flex' : 'none';
      field2dLastRenderKey = '';
      if (canvasContainer) canvasContainer.classList.toggle('mode-3d', m3d);
      if (vol3dToolbar) vol3dToolbar.classList.toggle('visible', m3d);
      syncSlice2dToolbar();
      if (overviewGrid && overviewGrid.dataset) overviewGrid.dataset.rangeKey = '';
    }

    function setRenderMode(mode) {
      renderMode = (mode === '3d' || mode === '2d3d') ? mode : '2d';
      desiredRenderMode = renderMode;
      try {
        localStorage.setItem(IS_DEMO_MODE ? 'mod3d_demo_render_mode' : 'mod3d_dashboard_render_mode', renderMode);
      } catch (_) {}
      updateCanvasDimensionsForRenderMode();
      for (const [m, rad, lbl] of [['2d', radRender2D, lblRender2D], ['3d', radRender3D, lblRender3D], ['2d3d', radRender2D3D, lblRender2D3D]]) {
        const active = renderMode === m;
        if (rad) rad.checked = active;
        if (lbl) lbl.classList.toggle('seg-active', active);
      }
      if (sectionMainTitle) {
        sectionMainTitle.textContent = renderMode === '2d3d'
          ? 'Linked 3D Volume & Interactive 2D Cross-Section Profile'
          : (renderMode === '3d'
            ? 'Subsurface Density Contrast 3D Volume Raycast'
            : 'Subsurface Density Contrast Cross-Sections');
      }
      if (voxelHoverPill) {
        voxelHoverPill.textContent = renderMode === '2d3d'
          ? 'Drag 3D to orbit \u2022 Sweep Profile slider or hover/scroll 2D profile'
          : (renderMode === '3d'
            ? 'Drag any 3D view to orbit (equal Truth/Pred transform) \u2022 Scroll to zoom'
            : 'Hover over any voxel cell to inspect numerical values');
      }
      updateMetaDisplay();
      if (!IS_DEMO_MODE && hasVol3dSamples()) ensureVol3dForCurrentEpoch();
      renderCurrentVoxelData();
      renderProfileCanvas();
    }
    applyRenderModeFn = setRenderMode;

    function setSlice2dSource(_src) {
      // Fixed 2D toggle removed: always use arbitrary 3D profile slicing (falls back automatically if no 3D sidecars exist)
      slice2dSource = '3d';
      syncSlice2dToolbar();
      if (overviewGrid && overviewGrid.dataset) overviewGrid.dataset.rangeKey = '';
      if (!IS_DEMO_MODE) ensureVol3dForCurrentEpoch();
      if (renderMode === '2d') {
        updateMetaDisplay();
        renderCurrentVoxelData();
        renderProfileCanvas();
      }
    }

    if (radRender2D) radRender2D.addEventListener('change', () => setRenderMode('2d'));
    if (radRender3D) radRender3D.addEventListener('change', () => setRenderMode('3d'));
    if (radRender2D3D) radRender2D3D.addEventListener('change', () => setRenderMode('2d3d'));

    try {
      const rKey = IS_DEMO_MODE ? 'mod3d_demo_render_mode' : 'mod3d_dashboard_render_mode';
      const savedRenderMode = localStorage.getItem(rKey);
      if (savedRenderMode === '2d' || savedRenderMode === '3d' || savedRenderMode === '2d3d') {
        desiredRenderMode = savedRenderMode;
        if (savedRenderMode === '2d' || window.VOL3D_META || (window.VOL3D_INDEX && window.VOL3D_INDEX.latest != null)) {
          renderMode = savedRenderMode;
        }
      }
    } catch (_) {}

    function setCamPreset(preset) {
      if (preset === 'front') { cam3d.yaw = 0.0; cam3d.pitch = 0.0; cam3d.dist = 2.95; }
      else if (preset === 'top') { cam3d.yaw = 0.0; cam3d.pitch = 1.53; cam3d.dist = 3.20; }
      else if (preset === 'side') { cam3d.yaw = Math.PI * 0.5; cam3d.pitch = 0.0; cam3d.dist = 2.95; }
      else { cam3d.yaw = -0.62; cam3d.pitch = -0.22; cam3d.dist = 4.0; preset = 'iso'; }
      document.querySelectorAll('[data-cam-preset]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.camPreset === preset);
      });
      scheduleVol3dRender();
    }

    document.querySelectorAll('[data-cam-preset]').forEach(btn => {
      btn.addEventListener('click', () => setCamPreset(btn.dataset.camPreset));
    });

    if (btnRayComposite) {
      btnRayComposite.addEventListener('click', () => {
        vol3dOpts.style = 'composite';
        btnRayComposite.classList.add('active');
        if (btnRayMip) btnRayMip.classList.remove('active');
        scheduleVol3dRender();
      });
    }
    if (btnRayMip) {
      btnRayMip.addEventListener('click', () => {
        vol3dOpts.style = 'mip';
        btnRayMip.classList.add('active');
        if (btnRayComposite) btnRayComposite.classList.remove('active');
        scheduleVol3dRender();
      });
    }
    if (vol3dThreshSlider) {
      vol3dThreshSlider.addEventListener('input', e => {
        const parsed = parseInt(e.target.value, 10);
        const pct = Number.isFinite(parsed) ? parsed : 14;
        vol3dOpts.thresh = pct / 100.0;
        if (vol3dThreshVal) vol3dThreshVal.textContent = pct + '%';
        scheduleVol3dRender();
      });
    }
    if (vol3dOpacitySlider) {
      vol3dOpacitySlider.addEventListener('input', e => {
        const val = (parseInt(e.target.value, 10) || 12) / 10.0;
        vol3dOpts.opacity = val;
        if (vol3dOpacityVal) vol3dOpacityVal.textContent = val.toFixed(1) + 'x';
        scheduleVol3dRender();
      });
    }
    if (chkVol3dTerrain) {
      chkVol3dTerrain.addEventListener('change', () => {
        vol3dOpts.showTerrain = chkVol3dTerrain.checked;
        if (chkVol3dTerrainOpaque) chkVol3dTerrainOpaque.disabled = !chkVol3dTerrain.checked;
        scheduleVol3dRender();
      });
    }
    if (chkVol3dTerrainOpaque) {
      chkVol3dTerrainOpaque.addEventListener('change', () => {
        vol3dOpts.terrainOpaque = chkVol3dTerrainOpaque.checked;
        scheduleVol3dRender();
      });
    }
    if (chkVol3dSlice) {
      chkVol3dSlice.addEventListener('change', () => {
        vol3dOpts.showSlice = chkVol3dSlice.checked;
        scheduleVol3dRender();
      });
    }
    function setColormapMode(mode) {
      colormapMode = mode === 'lithology' ? 'lithology' : 'coolwarm';
      try { localStorage.setItem('mod3d_dashboard_colormap_mode', colormapMode); } catch (_) {}
      if (btnColormapCoolwarm) btnColormapCoolwarm.classList.toggle('active', colormapMode === 'coolwarm');
      if (btnColormapLitho) btnColormapLitho.classList.toggle('active', colormapMode === 'lithology');
      if (btnTopColormapPhysics) btnTopColormapPhysics.classList.toggle('active', colormapMode === 'coolwarm');
      if (btnTopColormapLitho) btnTopColormapLitho.classList.toggle('active', colormapMode === 'lithology');
      if (colorBarRow) colorBarRow.style.display = colormapMode === 'lithology' ? 'none' : 'flex';
      if (lithoLegendRow) lithoLegendRow.style.display = colormapMode === 'lithology' ? 'flex' : 'none';
      renderCurrentVoxelData();
      if (is3dMode()) scheduleVol3dRender();
    }
    if (btnColormapCoolwarm) btnColormapCoolwarm.addEventListener('click', () => setColormapMode('coolwarm'));
    if (btnColormapLitho) btnColormapLitho.addEventListener('click', () => setColormapMode('lithology'));
    if (btnTopColormapPhysics) btnTopColormapPhysics.addEventListener('click', () => setColormapMode('coolwarm'));
    if (btnTopColormapLitho) btnTopColormapLitho.addEventListener('click', () => setColormapMode('lithology'));
    try {
      const savedCm = localStorage.getItem('mod3d_dashboard_colormap_mode');
      if (savedCm === 'lithology' || savedCm === 'coolwarm') setColormapMode(savedCm);
    } catch (_) {}

    document.querySelectorAll('[data-truth-relief-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.truthReliefMode === 'field' ? 'field' : 'topo';
        vol3dOpts.truthReliefMode = mode;
        try { localStorage.setItem('mod3d_dashboard_truth_relief_mode', mode); } catch (_) {}
        document.querySelectorAll('[data-truth-relief-mode]').forEach(b => {
          b.classList.toggle('active', b.dataset.truthReliefMode === mode);
        });
        scheduleVol3dRender();
      });
    });

    document.querySelectorAll('[data-pred-relief-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.predReliefMode === 'diff' ? 'diff' : 'inv';
        vol3dOpts.predReliefMode = mode;
        vol3dOpts.fieldMode = mode;
        try { localStorage.setItem('mod3d_dashboard_pred_relief_mode', mode); } catch (_) {}
        document.querySelectorAll('[data-pred-relief-mode]').forEach(b => {
          b.classList.toggle('active', b.dataset.predReliefMode === mode);
        });
        scheduleVol3dRender();
      });
    });

    document.querySelectorAll('[data-pred-vol-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.predVolMode === 'diff' ? 'diff' : 'pred';
        vol3dOpts.predVolMode = mode;
        try { localStorage.setItem('mod3d_dashboard_pred_vol_mode', mode); } catch (_) {}
        document.querySelectorAll('[data-pred-vol-mode]').forEach(b => {
          b.classList.toggle('active', b.dataset.predVolMode === mode);
        });
        scheduleVol3dRender();
      });
    });

    try {
      const savedTruthMode = localStorage.getItem('mod3d_dashboard_truth_relief_mode');
      if (savedTruthMode === 'field' || savedTruthMode === 'topo') {
        vol3dOpts.truthReliefMode = savedTruthMode;
        document.querySelectorAll('[data-truth-relief-mode]').forEach(b => {
          b.classList.toggle('active', b.dataset.truthReliefMode === savedTruthMode);
        });
      }
      const savedPredMode = localStorage.getItem('mod3d_dashboard_pred_relief_mode');
      if (savedPredMode === 'inv' || savedPredMode === 'diff') {
        vol3dOpts.predReliefMode = savedPredMode;
        vol3dOpts.fieldMode = savedPredMode;
        document.querySelectorAll('[data-pred-relief-mode]').forEach(b => {
          b.classList.toggle('active', b.dataset.predReliefMode === savedPredMode);
        });
      }
      const savedPredVolMode = localStorage.getItem('mod3d_dashboard_pred_vol_mode');
      if (savedPredVolMode === 'pred' || savedPredVolMode === 'diff') {
        vol3dOpts.predVolMode = savedPredVolMode;
        document.querySelectorAll('[data-pred-vol-mode]').forEach(b => {
          b.classList.toggle('active', b.dataset.predVolMode === savedPredVolMode);
        });
      }
    } catch (_) {}

    // Legacy data-field-mode buttons also carry data-pred-relief-mode above; avoid duplicate listeners.

    function setVol3dEpMode(mode) {
      vol3dOpts.epMode = (mode === 'latest' || mode === 'match') ? mode : 'best';
      try { localStorage.setItem('mod3d_dashboard_vol3d_ep_mode_v2', vol3dOpts.epMode); } catch (_) {}
      document.querySelectorAll('[data-vol3d-ep]').forEach(b => {
        b.classList.toggle('active', b.dataset.vol3dEp === vol3dOpts.epMode);
      });
      if (is3dMode() || (renderMode === '2d' && slice2dSource === '3d')) {
        ensureVol3dForCurrentEpoch();
        if (is3dMode()) scheduleVol3dRender();
        else { renderCurrentVoxelData(); renderProfileCanvas(); }
      }
    }
    if (!IS_DEMO_MODE) {
      try {
        const savedEpMode = localStorage.getItem('mod3d_dashboard_vol3d_ep_mode_v2');
        if (savedEpMode === 'best' || savedEpMode === 'latest' || savedEpMode === 'match') {
          vol3dOpts.epMode = savedEpMode;
        }
      } catch (_) {}
      document.querySelectorAll('[data-vol3d-ep]').forEach(b => {
        b.classList.toggle('active', b.dataset.vol3dEp === vol3dOpts.epMode);
        b.addEventListener('click', () => setVol3dEpMode(b.dataset.vol3dEp));
      });
    } else {
      vol3dOpts.epMode = 'best';
    }

    [cvsTruth, cvsPred, cvsDiff].forEach(bind3dPointerEvents);
    setSlice2dSource(slice2dSource);
    setRenderMode(renderMode);

    function setLayout(rows, cols, opts) {
      const r = parseInt(rows, 10);
      const c = parseInt(cols, 10);
      layoutRows = Math.max(1, Math.min(8, isNaN(r) ? 1 : r));
      layoutCols = Math.max(1, Math.min(8, isNaN(c) ? 1 : c));
      const key = `${layoutRows}x${layoutCols}`;
      if (opts && opts.persist) {
        try {
          localStorage.setItem(IS_DEMO_MODE ? 'mod3d_demo_layout_v2' : 'mod3d_dashboard_layout', key);
        } catch (_) {}
      }

      const cap = getLayoutCapacity();
      const isGrid = cap > 1;
      if (voxelCardGrid) voxelCardGrid.style.display = isGrid ? 'none' : 'grid';
      if (overviewGrid) {
        overviewGrid.style.display = isGrid ? 'grid' : 'none';
        overviewGrid.style.gridTemplateColumns = `repeat(${layoutCols}, minmax(0, 1fr))`;
        overviewGrid.classList.toggle('grid-dense', layoutCols >= 4 || cap >= 12);
        overviewGrid.dataset.rangeKey = '';
      }

      if (inpLayoutRows && document.activeElement !== inpLayoutRows) inpLayoutRows.value = String(layoutRows);
      if (inpLayoutCols && document.activeElement !== inpLayoutCols) inpLayoutCols.value = String(layoutCols);
      document.querySelectorAll('[data-layout-preset]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.layoutPreset === key);
      });
      if (lblDiffToggle) lblDiffToggle.style.opacity = isGrid ? '0.35' : '1';

      const metaNow = getMeta();
      const count = getSampleCount(metaNow);
      const maxStart = Math.max(0, count - cap);
      if (metaNow) {
        if (!isGrid) {
          // Collapsing to 1x1 preserves the user's selected sample card
          gridStartIndex = Math.max(0, Math.min(currentSampleIndex, maxStart));
          currentSampleIndex = gridStartIndex;
        } else {
          gridStartIndex = Math.max(0, Math.min(gridStartIndex, maxStart));
          if (currentSampleIndex < gridStartIndex || currentSampleIndex >= Math.min(count, gridStartIndex + cap)) {
            currentSampleIndex = gridStartIndex;
          }
        }
        updateSampleSliderVisibility(count);
        syncSampleSelectorUI(count, cap, maxStart);
      }
      updateMetaDisplay();
      renderCurrentVoxelData();
      renderProfileCanvas();
    }

    document.querySelectorAll('[data-layout-preset]').forEach(btn => {
      btn.addEventListener('click', () => {
        const parts = (btn.dataset.layoutPreset || '1x1').split('x');
        setLayout(parts[0], parts[1], { persist: true });
      });
    });
    const applyLayoutInputs = (commit) => {
      const r = parseInt(inpLayoutRows ? inpLayoutRows.value : layoutRows, 10);
      const c = parseInt(inpLayoutCols ? inpLayoutCols.value : layoutCols, 10);
      if (!commit && (isNaN(r) || r < 1 || r > 8 || isNaN(c) || c < 1 || c > 8)) return;
      setLayout(isNaN(r) ? layoutRows : r, isNaN(c) ? layoutCols : c, { persist: true });
    };
    if (inpLayoutRows) {
      inpLayoutRows.addEventListener('input', () => applyLayoutInputs(false));
      inpLayoutRows.addEventListener('change', () => applyLayoutInputs(true));
    }
    if (inpLayoutCols) {
      inpLayoutCols.addEventListener('input', () => applyLayoutInputs(false));
      inpLayoutCols.addEventListener('change', () => applyLayoutInputs(true));
    }

    try {
      const savedLayout = localStorage.getItem(IS_DEMO_MODE ? 'mod3d_demo_layout_v2' : 'mod3d_dashboard_layout');
      const m = savedLayout && savedLayout.match(/^(\\d+)x(\\d+)$/);
      if (m) {
        layoutRows = Math.max(1, Math.min(8, parseInt(m[1], 10) || 1));
        layoutCols = Math.max(1, Math.min(8, parseInt(m[2], 10) || 1));
      }
    } catch (_) {}
    setLayout(layoutRows, layoutCols);

    const btnLossLog = document.getElementById('btnLossLog');
    const btnLossLin = document.getElementById('btnLossLin');
    function setLossScale(useLog) {
      lossLogScale = useLog;
      if (chartStates.Loss) chartStates.Loss.logScale = useLog;
      if (btnLossLog) { btnLossLog.classList.toggle('active', useLog); btnLossLog.setAttribute('aria-pressed', String(useLog)); }
      if (btnLossLin) { btnLossLin.classList.toggle('active', !useLog); btnLossLin.setAttribute('aria-pressed', String(!useLog)); }
      renderChartById('Loss');
    }
    if (btnLossLog) btnLossLog.addEventListener('click', () => setLossScale(true));
    if (btnLossLin) btnLossLin.addEventListener('click', () => setLossScale(false));
    setupExpandableCharts(setLossScale);

    const btnCompVal = document.getElementById('btnCompVal');
    const btnCompTrain = document.getElementById('btnCompTrain');
    function setCompSplit(split) {
      compSplit = split;
      const isVal = (split === 'val');
      if (btnCompVal) { btnCompVal.classList.toggle('active', isVal); btnCompVal.setAttribute('aria-pressed', String(isVal)); }
      if (btnCompTrain) { btnCompTrain.classList.toggle('active', !isVal); btnCompTrain.setAttribute('aria-pressed', String(!isVal)); }
      renderLossCompChart();
    }
    if (btnCompVal) btnCompVal.addEventListener('click', () => setCompSplit('val'));
    if (btnCompTrain) btnCompTrain.addEventListener('click', () => setCompSplit('train'));

    const btnCompLog = document.getElementById('btnCompLog');
    const btnCompLin = document.getElementById('btnCompLin');
    function setCompScale(useLog) {
      compLogScale = useLog;
      if (btnCompLog) { btnCompLog.classList.toggle('active', useLog); btnCompLog.setAttribute('aria-pressed', String(useLog)); }
      if (btnCompLin) { btnCompLin.classList.toggle('active', !useLog); btnCompLin.setAttribute('aria-pressed', String(!useLog)); }
      renderLossCompChart();
    }
    if (btnCompLog) btnCompLog.addEventListener('click', () => setCompScale(true));
    if (btnCompLin) btnCompLin.addEventListener('click', () => setCompScale(false));

    const compLastSlider = document.getElementById('compLastSlider');
    const btnCompAll = document.getElementById('btnCompAll');
    const btnCompNoTotal = document.getElementById('btnCompNoTotal');
    const btnCompNone = document.getElementById('btnCompNone');
    function persistCompPrefs() {
      try {
        localStorage.setItem('mod3d_comp_hidden', JSON.stringify(Array.from(compHiddenKeys)));
        localStorage.setItem('mod3d_comp_last_n', String(compLastN));
      } catch (_) {}
    }
    function setCompLastN(nVal) {
      const totalN = getEpochs().length;
      const n = parseInt(nVal, 10) || 0;
      compLastN = (n <= 0 || (totalN > 0 && n >= totalN)) ? 0 : Math.max(2, n);
      persistCompPrefs();
      renderLossCompChart();
    }
    if (compLastSlider) {
      compLastSlider.addEventListener('input', () => {
        const maxV = parseInt(compLastSlider.max, 10) || 100;
        const v = parseInt(compLastSlider.value, 10) || maxV;
        setCompLastN(v >= maxV ? 0 : v);
      });
    }
    document.querySelectorAll('.comp-win-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        setCompLastN(parseInt(btn.getAttribute('data-comp-last') || '0', 10));
      });
    });
    if (btnCompAll) btnCompAll.addEventListener('click', () => {
      compHiddenKeys.clear();
      persistCompPrefs();
      renderLossCompChart();
    });
    if (btnCompNoTotal) btnCompNoTotal.addEventListener('click', () => {
      compHiddenKeys.clear();
      compHiddenKeys.add('total');
      persistCompPrefs();
      renderLossCompChart();
    });
    if (btnCompNone) btnCompNone.addEventListener('click', () => {
      getLossCompSeriesDefs().forEach(s => compHiddenKeys.add(s.id));
      persistCompPrefs();
      renderLossCompChart();
    });

    if (btnFirst) btnFirst.addEventListener('click', () => { stopPlayback(); showEpoch(0); });
    if (btnPrev) btnPrev.addEventListener('click', () => { stopPlayback(); if (currentIndex > 0) showEpoch(currentIndex - 1); });
    if (btnNext) btnNext.addEventListener('click', () => { stopPlayback(); if (currentIndex < getEpochs().length - 1) showEpoch(currentIndex + 1); });
    if (btnLatest) btnLatest.addEventListener('click', () => { stopPlayback(); showEpoch(getEpochs().length - 1); });
    if (btnPlay) btnPlay.addEventListener('click', togglePlay);

    function syncDiffPanelsVisibility() {
      const show = Boolean(chkShowDiff && chkShowDiff.checked);
      if (diffPanel) diffPanel.style.display = show ? 'flex' : 'none';
      if (field2dPanel) field2dPanel.style.display = show ? 'flex' : 'none';
    }

    chkShowDiff.addEventListener('change', () => {
      syncDiffPanelsVisibility();
      field2dLastRenderKey = '';
      if (chkShowDiff.checked && !IS_DEMO_MODE && hasVol3dSamples()) ensureVol3dForCurrentEpoch();
      if (currentIndex >= 0) renderCurrentVoxelData();
    });
    if (IS_DEMO_MODE && chkShowDiff) chkShowDiff.checked = true;
    syncDiffPanelsVisibility();

    function setField2dMode(mode, persist) {
      field2dMode = (mode === 'pred' || mode === 'diff') ? mode : 'obs';
      if (persist) {
        try {
          localStorage.setItem(IS_DEMO_MODE ? 'mod3d_demo_field2d_mode' : 'mod3d_dashboard_field2d_mode', field2dMode);
        } catch (_) {}
      }
      document.querySelectorAll('[data-field2d-mode]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.field2dMode === field2dMode);
      });
      field2dLastRenderKey = '';
      if (field2dMode !== 'obs' && !IS_DEMO_MODE && hasVol3dSamples()) ensureVol3dForCurrentEpoch();
      if (currentIndex >= 0 && chkShowDiff && chkShowDiff.checked) renderCurrentVoxelData();
    }
    try {
      const savedF2d = localStorage.getItem(IS_DEMO_MODE ? 'mod3d_demo_field2d_mode' : 'mod3d_dashboard_field2d_mode');
      if (savedF2d === 'obs' || savedF2d === 'pred' || savedF2d === 'diff') field2dMode = savedF2d;
    } catch (_) {}
    document.querySelectorAll('[data-field2d-mode]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.field2dMode === field2dMode);
      btn.addEventListener('click', () => setField2dMode(btn.dataset.field2dMode, true));
    });

    if (cvsField2d) {
      const hitTestField2d = (e) => {
        if (!field2dLayout) return null;
        const rect = cvsField2d.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return null;
        const px = (e.clientX - rect.left) * (cvsField2d.width / rect.width);
        const py = (e.clientY - rect.top) * (cvsField2d.height / rect.height);
        const { mapX, mapY, mapW, mapH, nx, ny } = field2dLayout;
        if (px < mapX || px >= mapX + mapW || py < mapY || py >= mapY + mapH) return null;
        const ix = Math.max(0, Math.min(nx - 1, Math.floor(((px - mapX) / mapW) * nx)));
        const iyFromTop = Math.max(0, Math.min(ny - 1, Math.floor(((py - mapY) / mapH) * ny)));
        const iy = ny - 1 - iyFromTop;
        return { ix, iy };
      };
      cvsField2d.addEventListener('mousemove', e => {
        const hit = hitTestField2d(e);
        if (!hit) {
          if (field2dHover) {
            field2dHover = null;
            field2dLastRenderKey = '';
            if (currentIndex >= 0 && chkShowDiff && chkShowDiff.checked) renderCurrentVoxelData();
          }
          return;
        }
        const changed = !field2dHover || field2dHover.ix !== hit.ix || field2dHover.iy !== hit.iy;
        field2dHover = hit;
        const lay = field2dLayout;
        if (lay && voxelHoverPill) {
          const xKm = ((hit.ix + 0.5) * lay.cellM / 1000.0).toFixed(2);
          const yKm = ((hit.iy + 0.5) * lay.cellM / 1000.0).toFixed(2);
          const idx = hit.iy * lay.nx + hit.ix;
          const parts = [`2D Field (X=${xKm} km, Y=${yKm} km)`];
          if (lay.obsObj && lay.obsObj.data) parts.push(`Obs: ${lay.obsObj.data[idx].toFixed(2)} mGal`);
          if (lay.predObj && lay.predObj.data) parts.push(`Pred: ${lay.predObj.data[idx].toFixed(2)} mGal`);
          if (lay.obsObj && lay.obsObj.data && lay.predObj && lay.predObj.data) {
            const d = lay.predObj.data[idx] - lay.obsObj.data[idx];
            parts.push(`Diff: ${d >= 0 ? '+' : ''}${d.toFixed(2)} mGal`);
          }
          voxelHoverPill.textContent = parts.join(' | ');
        }
        if (changed && currentIndex >= 0 && chkShowDiff && chkShowDiff.checked) {
          field2dLastRenderKey = '';
          renderCurrentVoxelData();
        }
      });
      cvsField2d.addEventListener('mouseleave', () => {
        if (!field2dHover) return;
        field2dHover = null;
        field2dLastRenderKey = '';
        if (voxelHoverPill) {
          voxelHoverPill.textContent = renderMode === '2d3d'
            ? 'Drag 3D to orbit \u2022 Sweep Profile slider or hover/scroll 2D profile'
            : (renderMode === '3d'
              ? 'Drag any 3D view to orbit (equal Truth/Pred transform) \u2022 Scroll to zoom'
              : 'Hover over any voxel cell to inspect numerical values');
        }
        if (currentIndex >= 0 && chkShowDiff && chkShowDiff.checked) renderCurrentVoxelData();
      });
      cvsField2d.addEventListener('click', e => {
        if (!is2dInteractiveProfileActive()) return;
        const hit = hitTestField2d(e);
        if (!hit) return;
        const st = getSampleSlice2dState(currentSampleIndex);
        // Align both the profile slice index AND the locked crosshair horizontal coordinate to the clicked (X, Y)
        const alignedHoriz = (st.axis === 'sn') ? hit.iy : hit.ix;
        const keepIz = hoverCell ? hoverCell.iz : 0;
        hoverCell = { ix: alignedHoriz, iz: keepIz };
        crosshairLocked = true;
        field2dLastRenderKey = '';
        setSampleSlice2dIndex(currentSampleIndex, st.axis === 'sn' ? hit.ix : hit.iy);
      });
    }

    [cvsTruth, cvsPred, cvsDiff, cvsTruth2d, cvsPred2d, cvsProfile].forEach(cvs => {
      if (!cvs) return;
      cvs.addEventListener('mousemove', onCanvasHover);
      cvs.addEventListener('click', e => {
        const isLinked2dCanvas = (e.target === cvsTruth2d || e.target === cvsPred2d);
        if (renderMode === '3d' && e.target !== cvsProfile) return;
        if (renderMode === '2d3d' && !isLinked2dCanvas && e.target !== cvsProfile) return;
        if (!crosshairLocked) {
          onCanvasHover(e, true);
          if (hoverCell) crosshairLocked = true;
        } else {
          crosshairLocked = false;
          onCanvasHover(e, true);
        }
        if (voxelHoverPill) {
          const cur = voxelHoverPill.textContent.replace(/\\s*\\[LOCKED\\]$/, '');
          voxelHoverPill.textContent = crosshairLocked ? `${cur} [LOCKED]` : cur;
        }
        if (profileHoverVal) {
          const curP = profileHoverVal.textContent.replace(/\\s*\\[LOCKED\\]$/, '');
          profileHoverVal.textContent = crosshairLocked ? `${curP} [LOCKED]` : curP;
        }
        if (renderMode === '2d') renderCurrentVoxelData();
        else if (renderMode === '2d3d') {
          renderLinked2dProfileCanvases();
          scheduleVol3dRender();
        } else if (renderMode === '3d') {
          scheduleVol3dRender();
        }
        renderProfileCanvas();
      });
      cvs.addEventListener('mouseleave', () => {
        if (crosshairLocked) return;
        hoverCell = null;
        voxelHoverPill.textContent = renderMode === '2d3d'
          ? 'Drag 3D to orbit \u2022 Sweep Profile slider or hover/click 2D profile to lock crosshair'
          : (renderMode === '3d'
            ? 'Drag any 3D view to orbit (equal Truth/Pred transform) \u2022 Scroll to zoom'
            : 'Hover over any voxel cell (click to lock crosshair)');
        profileHoverVal.textContent = "Move mouse over cross-section to inspect coordinates (click to lock)";
        if (renderMode === '2d') renderCurrentVoxelData();
        else if (renderMode === '2d3d') {
          renderLinked2dProfileCanvases();
          scheduleVol3dRender();
        } else if (renderMode === '3d') {
          scheduleVol3dRender();
        }
        renderProfileCanvas();
      });
    });

    [cvsTruth, cvsPred, cvsDiff].forEach(cvs => {
      if (!cvs) return;
      cvs.addEventListener('wheel', e => {
        if (renderMode !== '2d' || !hasVol3dSamples() || (!IS_DEMO_MODE && slice2dSource !== '3d')) return;
        e.preventDefault();
        stepSampleSlice2d(currentSampleIndex, e.deltaY > 0 ? 1 : -1);
      }, { passive: false });
    });

    [cvsTruth2d, cvsPred2d].forEach(cvs => {
      if (!cvs) return;
      cvs.addEventListener('wheel', e => {
        if (renderMode !== '2d3d' || !hasVol3dSamples()) return;
        e.preventDefault();
        stepSampleSlice2d(currentSampleIndex, e.deltaY > 0 ? 1 : -1);
      }, { passive: false });
    });

    if (btnSliceEW) btnSliceEW.addEventListener('click', () => setSampleSlice2dAxis(currentSampleIndex, 'ew'));
    if (btnSliceSN) btnSliceSN.addEventListener('click', () => setSampleSlice2dAxis(currentSampleIndex, 'sn'));
    if (btnSlicePrev) btnSlicePrev.addEventListener('click', () => stepSampleSlice2d(currentSampleIndex, -1));
    if (btnSliceNext) btnSliceNext.addEventListener('click', () => stepSampleSlice2d(currentSampleIndex, 1));
    if (btnSliceReset) btnSliceReset.addEventListener('click', () => resetSampleSlice2d(currentSampleIndex));
    if (slice2dSlider) {
      slice2dSlider.addEventListener('input', () => {
        setSampleSlice2dIndex(currentSampleIndex, parseInt(slice2dSlider.value, 10) || 0);
      });
    }

    window.addEventListener('keydown', e => {
      const tgt = e.target;
      if (tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'TEXTAREA' || tgt.tagName === 'SELECT' || tgt.isContentEditable)) return;
      if (IS_DEMO_MODE) {
        const cap = getLayoutCapacity();
        const count = getSampleCount();
        const maxStart = Math.max(0, count - cap);
        if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
          e.preventDefault(); showSample(gridStartIndex - 1);
        } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
          e.preventDefault(); showSample(gridStartIndex + 1);
        } else if (e.key === 'Home') {
          e.preventDefault(); showSample(0);
        } else if (e.key === 'End') {
          e.preventDefault(); showSample(maxStart);
        }
        return;
      }
      if (e.key === 'Escape') {
        if (collapseAllExpandedCharts()) e.preventDefault();
        return;
      }
      if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
        e.preventDefault(); stopPlayback();
        if (currentIndex > 0) showEpoch(currentIndex - 1);
      } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
        e.preventDefault(); stopPlayback();
        if (currentIndex < getEpochs().length - 1) showEpoch(currentIndex + 1);
      } else if (e.key === ' ') {
        if (tgt && tgt.closest && tgt.closest('button, a[href], [role="button"], summary')) return;
        e.preventDefault(); togglePlay();
      } else if (e.key === 'Home') {
        e.preventDefault(); stopPlayback(); showEpoch(0);
      } else if (e.key === 'End') {
        e.preventDefault(); stopPlayback(); showEpoch(getEpochs().length - 1);
      }
    });
  }

  function getEpochs() {
    if (!trainingData) return [];
    return trainingData.epochs || [];
  }

  function getMeta() {
    if (!trainingData) return null;
    return trainingData.meta || null;
  }

  function getActiveSampleMeta() {
    const meta = getMeta();
    if (!meta) return null;
    if (meta.samples && Array.isArray(meta.samples) && meta.samples.length > 0) {
      const idx = Math.max(0, Math.min(currentSampleIndex, meta.samples.length - 1));
      return meta.samples[idx];
    }
    return meta;
  }

  function formatSampleLabel(idx, sampleMeta) {
    return (sampleMeta && sampleMeta.tag) ? `#${idx} \u00b7 ${sampleMeta.tag}` : `Sample #${idx}`;
  }

  function getLayoutCapacity() {
    return Math.max(1, layoutRows * layoutCols);
  }

  function getSampleCount(meta) {
    const m = meta || getMeta();
    return (m && Array.isArray(m.samples) && m.samples.length) ? m.samples.length : 1;
  }

  function updateSampleSliderVisibility(sampleCount) {
    if (!sampleSliderGroup) return;
    const maxStart = Math.max(0, sampleCount - getLayoutCapacity());
    if (IS_DEMO_MODE) {
      sampleSliderGroup.style.display = 'flex';
      if (sampleSlider) {
        sampleSlider.disabled = maxStart <= 0;
        sampleSlider.style.opacity = maxStart <= 0 ? '0.45' : '1';
      }
      return;
    }
    sampleSliderGroup.style.display = maxStart > 0 ? 'flex' : 'none';
  }

  function syncSampleSelectorUI(count, cap, maxStart) {
    if (sampleSlider) {
      sampleSlider.min = 0;
      sampleSlider.max = maxStart;
      sampleSlider.value = gridStartIndex;
    }
    if (sampleSelect) sampleSelect.value = String(currentSampleIndex);
    if (btnSamplePrev) btnSamplePrev.disabled = gridStartIndex <= 0;
    if (btnSampleNext) btnSampleNext.disabled = gridStartIndex >= maxStart;
    if (sampleDisplay) {
      const meta = getMeta();
      const samples = (meta && meta.samples && meta.samples.length) ? meta.samples : null;
      if (cap > 1) {
        const endIdx = Math.min(count - 1, gridStartIndex + cap - 1);
        sampleDisplay.style.display = 'inline-block';
        sampleDisplay.textContent = `#${gridStartIndex}\u2013#${endIdx} / ${count}`;
      } else {
        sampleDisplay.style.display = sampleSelect ? 'none' : 'inline-block';
        const activeSm = samples ? samples[gridStartIndex] : meta;
        sampleDisplay.textContent = formatSampleLabel(gridStartIndex, activeSm);
      }
    }
  }

  function showSample(idx, opts) {
    const meta = getMeta();
    const samples = (meta && meta.samples && meta.samples.length) ? meta.samples : null;
    const count = samples ? samples.length : 1;
    const cap = getLayoutCapacity();
    const maxStart = Math.max(0, count - cap);
    const clampedIdx = Math.max(0, Math.min(idx, count - 1));
    if (opts && opts.selectOnly && cap > 1) {
      // Selecting a specific scene from dropdown: keep it inside visible window, clamping start at maxStart
      if (clampedIdx < gridStartIndex) {
        gridStartIndex = Math.min(clampedIdx, maxStart);
      } else if (clampedIdx >= gridStartIndex + cap) {
        gridStartIndex = Math.min(clampedIdx, maxStart);
      }
      currentSampleIndex = clampedIdx;
    } else {
      gridStartIndex = Math.max(0, Math.min(idx, maxStart));
      currentSampleIndex = gridStartIndex;
    }
    hoverCell = null;
    syncSampleSelectorUI(count, cap, maxStart);
    updateMetaDisplay();
    renderCurrentVoxelData();
    renderProfileCanvas();
  }

  function updateMetaDisplay() {
    const meta = getMeta();
    const sm = getActiveSampleMeta();
    if (sm) {
      const epochs = getEpochs();
      const entry = (currentIndex >= 0 && epochs[currentIndex]) ? epochs[currentIndex] : null;
      const sd = (renderMode === '2d' || is2dInteractiveProfileActive()) ? getSample2DSliceData(currentSampleIndex, entry) : null;
      const vMeta = window.VOL3D_META;
      const vs = (vMeta && Array.isArray(vMeta.samples) && vMeta.samples[currentSampleIndex]) || null;
      const modTag = (sm.modality === 'ftg_only' || (vs && vs.modality === 'ftg_only')) ? ' [FTG-only: gz=0]' : '';
      if (profileYVal) {
        if (sd && sd.coordLabel) {
          profileYVal.textContent = (sm.tag ? `${sd.coordLabel} (${sm.tag})` : sd.coordLabel) + modTag;
        } else {
          profileYVal.textContent = (sm.tag ? `Y = ${sm.y_km} km (${sm.tag})` : `Y = ${sm.y_km} km`) + modTag;
        }
      }
      if (gridDimVal) {
        const nx = meta ? meta.nx : 64, ny = meta ? meta.ny : 64, nz = meta ? meta.nz : 32;
        const cell = meta ? meta.cell : 50;
        if (renderMode === '2d3d') {
          const axLbl = (sd && sd.axis === 'sn') ? 'S\u2013N' : 'E\u2013W';
          gridDimVal.textContent = `${nx} \u00d7 ${ny} \u00d7 ${nz} Voxels (${cell} m) + Live ${axLbl} Profile`;
        } else if (renderMode === '3d') {
          gridDimVal.textContent = `${nx} \u00d7 ${ny} \u00d7 ${nz} Voxels (${cell} m cube)`;
        } else if (sd && sd.axis === 'sn') {
          gridDimVal.textContent = `${ny} \u00d7 ${nz} Voxels S\u2013N (dy = ${cell} m, dz = ${cell} m)`;
        } else {
          gridDimVal.textContent = `${nx} \u00d7 ${nz} Voxels E\u2013W (dx = ${cell} m, dz = ${cell} m)`;
        }
      }
      const vm = ((is3dMode() || (sd && sd.from3d)) && vs && vs.vmax) ? vs.vmax : (sm.vmax || 0.6);
      if (cbarMin) cbarMin.textContent = `-${vm.toFixed(2)}`;
      if (cbarMax) cbarMax.textContent = `+${vm.toFixed(2)}`;
    }
    syncSlice2dToolbar();
  }

  let lastSyncedSig = '';

  function syncData(data) {
    if (!data) return;
    const norm = normalizeTrainingData(data);
    const epochs = (norm && Array.isArray(norm.epochs)) ? norm.epochs : [];
    const meta = (norm && norm.meta) ? norm.meta : null;
    if (!epochs || epochs.length === 0) return;

    const lastEp = epochs[epochs.length - 1] || {};
    const sig = `${epochs.length}:${lastEp.epoch || ''}:${lastEp.val_loss || ''}:${lastEp.train_loss || ''}:${lastEp.pred_slices ? 1 : 0}`;
    if (sig === lastSyncedSig && trainingData && trainingData.epochs && trainingData.epochs.length === epochs.length) {
      if (window.TRAINING_DATA === data) window.TRAINING_DATA = null;
      return;
    }
    lastSyncedSig = sig;
    trainingData = norm;
    if (window.TRAINING_DATA === data) window.TRAINING_DATA = null;

    if (slider) {
      slider.min = 1;
      slider.max = epochs.length;
    }

    const samples = (meta && meta.samples && meta.samples.length) ? meta.samples : null;
    if (sampleSelect && samples && sampleSelect.options.length !== samples.length) {
      sampleSelect.innerHTML = '';
      for (let i = 0; i < samples.length; ++i) {
        const opt = document.createElement('option');
        opt.value = String(i);
        opt.textContent = formatSampleLabel(i, samples[i]);
        sampleSelect.appendChild(opt);
      }
    }

    const cap = getLayoutCapacity();
    if (sampleSlider && sampleSliderGroup) {
      if (samples && samples.length > 1) {
        const maxStart = Math.max(0, samples.length - cap);
        if (gridStartIndex > maxStart) gridStartIndex = maxStart;
        if (currentSampleIndex >= samples.length) currentSampleIndex = gridStartIndex;
        syncSampleSelectorUI(samples.length, cap, maxStart);
        updateSampleSliderVisibility(samples.length);
      } else {
        gridStartIndex = 0;
        currentSampleIndex = 0;
        syncSampleSelectorUI(1, cap, 0);
        updateSampleSliderVisibility(1);
      }
    }

    updateMetaDisplay();

    if (!IS_DEMO_MODE) renderAllCharts();

    if (currentIndex === -1 || (chkFollowLive && chkFollowLive.checked)) {
      showEpoch(epochs.length - 1);
    } else {
      showEpoch(currentIndex);
    }
  }

  let histPollSeq = 0;

  function pruneVol3dEpochsStore(maxKeep = 12) {
    const store = window.VOL3D_EPOCHS;
    if (!store) return;
    const keys = Object.keys(store);
    if (keys.length <= maxKeep) return;
    const idxInfo = window.VOL3D_INDEX || {};
    const epochs = getEpochs();
    const curEntry = (currentIndex >= 0 && epochs[currentIndex]) ? epochs[currentIndex] : null;
    const curEp = curEntry ? (curEntry.epoch != null ? curEntry.epoch : (currentIndex + 1)) : null;
    const keep = new Set(
      [idxInfo.best, idxInfo.latest, window.VOL3D_BEST_EPOCH, window.VOL3D_LATEST_EPOCH, curEp]
        .filter(v => v != null)
        .map(v => String(v))
    );
    for (const k of keys) {
      if (Object.keys(store).length <= maxKeep) break;
      if (!keep.has(k)) delete store[k];
    }
  }

  function pollData() {
    if (typeof document !== 'undefined' && document.hidden) return;
    const seq = ++histPollSeq;
    if (location.protocol.startsWith('http')) {
      fetch('training_history.json?t=' + Date.now())
        .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(d => { if (seq === histPollSeq) syncData(d); })
        .catch(() => { if (seq === histPollSeq) reloadScript(seq); });
    } else {
      reloadScript(seq);
    }
    if (renderMode === '3d' || slice2dSource === '3d' || !window.VOL3D_META) {
      pollVol3dLatest();
    }
  }

  function reloadScript(seq) {
    const mySeq = seq != null ? seq : ++histPollSeq;
    const old = document.getElementById('histDynScript');
    if (old) old.remove();
    window.TRAINING_DATA = null;
    window.TRAINING_HISTORY = null;
    const s = document.createElement('script');
    s.id = 'histDynScript';
    s.src = 'training_history.js?t=' + Date.now();
    s.onload = () => {
      const d = window.TRAINING_DATA || window.TRAINING_HISTORY;
      s.remove();
      if (mySeq === histPollSeq && d) syncData(d);
    };
    s.onerror = () => {
      s.remove();
    };
    document.head.appendChild(s);
  }

  function loadJsonOrScript(jsonFile, jsFile, idKey, onDone) {
    if (location.protocol.startsWith('http')) {
      fetch(jsonFile + '?t=' + Date.now())
        .then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then(d => onDone(d, false, true))
        .catch(() => injectSidecarScript(jsFile, idKey, (ok) => onDone(null, true, ok)));
    } else {
      injectSidecarScript(jsFile, idKey, (ok) => onDone(null, true, ok));
    }
  }

  function injectSidecarScript(src, idKey, cb) {
    const old = document.getElementById(idKey);
    if (old) old.remove();
    const s = document.createElement('script');
    s.id = idKey;
    s.src = src + '?t=' + Date.now();
    s.onload = () => { s.remove(); if (cb) cb(true); };
    s.onerror = () => { s.remove(); if (cb) cb(false); };
    document.head.appendChild(s);
  }

  function pollVol3dLatest() {
    if (!window.VOL3D_META) {
      loadJsonOrScript('vol3d_meta.json', 'vol3d_meta.js', 'vol3dDynMetaScript', (d, _isJs, ok) => {
        if (d) window.VOL3D_META = d;
        if (ok && window.VOL3D_META) {
          if (desiredRenderMode === '3d' && renderMode !== '3d' && applyRenderModeFn) {
            applyRenderModeFn('3d');
          } else {
            syncSlice2dToolbar();
            if (renderMode === '3d' || slice2dSource === '3d') renderCurrentVoxelData();
          }
        }
      });
    }
    loadJsonOrScript('vol3d_index.json', 'vol3d_index.js', 'vol3dDynIdxScript', (d, _isJs, ok) => {
      if (!ok) return;
      if (d) window.VOL3D_INDEX = d;
      const idx = window.VOL3D_INDEX || {};
      const store = window.VOL3D_EPOCHS || {};
      const bestEp = idx.best != null ? idx.best : null;
      const latestEp = idx.latest != null ? idx.latest : null;

      const onSidecarLoaded = () => {
        pruneVol3dEpochsStore();
        if (renderMode === '3d' || (renderMode === '2d' && slice2dSource === '3d')) {
          renderCurrentVoxelData();
        }
        renderProfileCanvas();
      };

      const needLatest = (latestEp != null && !store[latestEp]) || (latestEp == null && window.VOL3D_LATEST_EPOCH == null);
      if (needLatest && !vol3dFetching.has('vol3d_latest:' + latestEp)) {
        const fk = 'vol3d_latest:' + latestEp;
        vol3dFetching.add(fk);
        loadJsonOrScript('vol3d_latest.json', 'vol3d_latest.js', 'vol3dDynLatestScript', (ld, _isJs2, ok2) => {
          vol3dFetching.delete(fk);
          if (!ok2) return;
          if (ld && ld.epoch != null) {
            window.VOL3D_EPOCHS = window.VOL3D_EPOCHS || {};
            window.VOL3D_EPOCHS[ld.epoch] = ld;
            window.VOL3D_LATEST_EPOCH = ld.epoch;
            if (bestEp != null && ld.epoch === bestEp) window.VOL3D_BEST_EPOCH = ld.epoch;
          }
          onSidecarLoaded();
        });
      }

      const needBest = bestEp != null && !store[bestEp] && bestEp !== latestEp;
      if (needBest && !vol3dFetching.has('vol3d_best:' + bestEp)) {
        const fk = 'vol3d_best:' + bestEp;
        vol3dFetching.add(fk);
        loadJsonOrScript('vol3d_best.json', 'vol3d_best.js', 'vol3dDynBestScript', (bd, _isJs3, ok3) => {
          vol3dFetching.delete(fk);
          if (!ok3) return;
          if (bd && bd.epoch != null) {
            window.VOL3D_EPOCHS = window.VOL3D_EPOCHS || {};
            window.VOL3D_EPOCHS[bd.epoch] = bd;
            window.VOL3D_BEST_EPOCH = bd.epoch;
          }
          onSidecarLoaded();
        });
      } else if (bestEp != null && store[bestEp] && window.VOL3D_BEST_EPOCH !== bestEp) {
        window.VOL3D_BEST_EPOCH = bestEp;
        onSidecarLoaded();
      }
    });
  }

  function resolveVol3dEpoch(sliderEp, preferTarget = false) {
    const idxInfo = window.VOL3D_INDEX || {};
    const store = window.VOL3D_EPOCHS || {};
    const pickLoadedOrId = (cands) => {
      if (preferTarget) {
        for (const c of cands) {
          if (c != null) return c;
        }
      } else {
        for (const c of cands) {
          if (c != null && store[c]) return c;
        }
        for (const c of cands) {
          if (c != null) return c;
        }
      }
      const keys = Object.keys(store).map(k => parseInt(k, 10)).filter(n => !isNaN(n));
      if (keys.length) return Math.max(...keys);
      return sliderEp;
    };
    if (vol3dOpts.epMode === 'best') {
      return pickLoadedOrId([idxInfo.best, window.VOL3D_BEST_EPOCH, idxInfo.latest, window.VOL3D_LATEST_EPOCH, sliderEp]);
    }
    if (vol3dOpts.epMode === 'latest') {
      return pickLoadedOrId([idxInfo.latest, window.VOL3D_LATEST_EPOCH, idxInfo.best, window.VOL3D_BEST_EPOCH, sliderEp]);
    }
    // 'match': pick the latest available 3D checkpoint at or before sliderEp (e.g. ep 50 for slider ep 56)
    const epSet = new Set();
    if (Array.isArray(idxInfo.epochs)) {
      for (const e of idxInfo.epochs) { if (e != null && !isNaN(e)) epSet.add(Number(e)); }
    }
    for (const c of [idxInfo.best, idxInfo.latest, window.VOL3D_BEST_EPOCH, window.VOL3D_LATEST_EPOCH]) {
      if (c != null && !isNaN(c)) epSet.add(Number(c));
    }
    for (const k of Object.keys(store)) {
      const n = parseInt(k, 10);
      if (!isNaN(n)) epSet.add(n);
    }
    const avail = Array.from(epSet).sort((a, b) => a - b);
    if (!avail.length) return sliderEp;
    let bestBefore = null;
    for (const e of avail) {
      if (e <= sliderEp) bestBefore = e;
      else break;
    }
    return bestBefore != null ? bestBefore : avail[0];
  }

  function ensureVol3dForCurrentEpoch() {
    const epochs = getEpochs();
    if (!epochs.length || currentIndex < 0 || !epochs[currentIndex]) return;
    const entry = epochs[currentIndex];
    const sliderEp = entry.epoch != null ? entry.epoch : (currentIndex + 1);
    const ep = resolveVol3dEpoch(sliderEp, true);
    const store = window.VOL3D_EPOCHS || {};
    if (store[ep]) return;
    const idxInfo = window.VOL3D_INDEX || {};
    let fileBase = null;
    if (vol3dOpts.epMode === 'best' && idxInfo.best != null) fileBase = 'vol3d_best';
    else if (vol3dOpts.epMode === 'latest' && idxInfo.latest != null) fileBase = 'vol3d_latest';
    else if (idxInfo.latest === ep) fileBase = 'vol3d_latest';
    else if (idxInfo.best === ep) fileBase = 'vol3d_best';
    else if (Array.isArray(idxInfo.epochs) && idxInfo.epochs.indexOf(ep) !== -1) {
      fileBase = 'vol3d_ep_' + String(ep).padStart(4, '0');
    }
    if (!fileBase || vol3dFetching.has(fileBase + ':' + ep)) return;
    const fetchKey = fileBase + ':' + ep;
    vol3dFetching.add(fetchKey);
    loadJsonOrScript(fileBase + '.json', fileBase + '.js', 'vol3dEpScript_' + ep, (d, _isJs, ok) => {
      vol3dFetching.delete(fetchKey);
      if (!ok) return;
      if (d && d.epoch != null) {
        window.VOL3D_EPOCHS = window.VOL3D_EPOCHS || {};
        window.VOL3D_EPOCHS[d.epoch] = d;
        if (fileBase === 'vol3d_best') window.VOL3D_BEST_EPOCH = d.epoch;
        if (fileBase === 'vol3d_latest') window.VOL3D_LATEST_EPOCH = d.epoch;
      }
      pruneVol3dEpochsStore();
      if (renderMode === '3d' || (renderMode === '2d' && slice2dSource === '3d')) {
        renderCurrentVoxelData();
      }
      renderProfileCanvas();
    });
  }

  function showEpoch(idx) {
    const epochs = getEpochs();
    if (!epochs || epochs.length === 0) {
      if (epochDisplay) epochDisplay.textContent = 'Epoch --/--';
      return;
    }
    idx = Math.max(0, Math.min(idx, epochs.length - 1));
    currentIndex = idx;
    hoverCell = null;
    if (slider) slider.value = idx + 1;
    const entry = epochs[idx];
    const ep = entry.epoch != null ? entry.epoch : (idx + 1);
    const lastRec = epochs[epochs.length - 1];
    const lastEpNum = lastRec.epoch != null ? lastRec.epoch : epochs.length;
    if (epochDisplay) epochDisplay.textContent = `Epoch ${ep}/${lastEpNum}`;
    if (predEpochBadge) predEpochBadge.textContent = IS_DEMO_MODE ? `Best Ep ${ep}` : `Epoch ${ep}`;

    if (!IS_DEMO_MODE) {
      const mTrainLoss = document.getElementById('mTrainLoss');
      const mValLoss = document.getElementById('mValLoss');
      const mSelScore = document.getElementById('mSelScore');
      const mDataMisfit = document.getElementById('mDataMisfit');
      const mIoU = document.getElementById('mIoU');
      const mCentroidDz = document.getElementById('mCentroidDz');
      const mAmpRatio = document.getElementById('mAmpRatio');
      const mHaloOpp = document.getElementById('mHaloOpp');
      if (mTrainLoss) mTrainLoss.textContent = entry.train_loss != null ? entry.train_loss.toFixed(3) : '--';
      if (mValLoss) mValLoss.textContent = entry.val_loss != null ? entry.val_loss.toFixed(3) : '--';
      if (mSelScore) {
        const selCard = mSelScore.closest('.metric-card');
        const hasSel = epochs.some(r => r.selection_score != null && isFinite(r.selection_score));
        if (selCard) selCard.style.display = hasSel ? '' : 'none';
        mSelScore.textContent = (entry.selection_score != null && isFinite(entry.selection_score)) ? entry.selection_score.toFixed(4) : '--';
      }
      if (mDataMisfit) mDataMisfit.textContent = entry.data_rel_misfit != null ? (entry.data_rel_misfit * 100).toFixed(1) + '%' : '--';
      if (mIoU) mIoU.textContent = entry.iou != null ? (entry.iou * 100).toFixed(1) + '%' : '--';
      if (mCentroidDz) mCentroidDz.textContent = entry.centroid_dz != null ? Math.round(entry.centroid_dz) + ' m' : '--';
      if (mAmpRatio) mAmpRatio.textContent = entry.amp_ratio != null ? entry.amp_ratio.toFixed(2) : '--';
      if (mHaloOpp) mHaloOpp.textContent = entry.halo_opp != null ? entry.halo_opp.toFixed(3) : '--';
    }

    if (!IS_DEMO_MODE && hasVol3dSamples() && (is3dMode() || slice2dSource === '3d' || (chkShowDiff && chkShowDiff.checked))) {
      ensureVol3dForCurrentEpoch();
    }
    renderCurrentVoxelData();
    renderProfileCanvas();
    if (!IS_DEMO_MODE) updateChartScrubbers(currentIndex);
  }

  function togglePlay() {
    if (!btnPlay) return;
    if (isPlaying) {
      stopPlayback();
      return;
    }
    const epochs = getEpochs();
    if (!epochs.length) return;
    if (chkFollowLive && chkFollowLive.checked) {
      chkFollowLive.checked = false;
      updateLiveStatusBadge();
    }
    isPlaying = true;
    btnPlay.innerHTML = '&#10074;&#10074; Pause';
    btnPlay.classList.add('active');
    if (currentIndex >= epochs.length - 1) currentIndex = -1;
    const fps = (speedSelect && parseFloat(speedSelect.value)) || 2;
    if (playTimer) clearInterval(playTimer);
    playTimer = setInterval(() => {
      const epList = getEpochs();
      if (currentIndex < epList.length - 1) {
        showEpoch(currentIndex + 1);
      } else {
        stopPlayback();
      }
    }, 1000 / fps);
  }

  function stopPlayback() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
    if (isPlaying) {
      isPlaying = false;
      if (btnPlay) {
        btnPlay.innerHTML = '&#9654; Play';
        btnPlay.classList.remove('active');
      }
    }
  }

  if (speedSelect) {
    speedSelect.addEventListener('change', () => {
      if (isPlaying) { togglePlay(); togglePlay(); }
    });
  }

  // --- Scientific Colormap & Canvas Drawing ---
  function getCoolwarmColor(val, vmax) {
    // Multi-hue diverging Physics palette (matches WebGL2 coolwarmColor):
    // Deep Indigo (-1) -> Royal Blue (-0.75) -> Azure (-0.5) -> Cyan (-0.25)
    // -> Neutral (0) -> Warm Yellow (+0.25) -> Vivid Orange (+0.5) -> Crimson (+0.75) -> Dark Maroon (+1)
    const u = Math.max(-1.0, Math.min(1.0, vmax > 0 ? val / vmax : 0.0));
    const stops = (u < 0.0)
      ? [[245, 245, 245], [140, 224, 242], [46, 154, 232], [34, 72, 184], [24, 20, 108]]
      : [[245, 245, 245], [252, 232, 128], [247, 146, 38], [214, 38, 34], [116, 0, 32]];
    const t = Math.abs(u) * 4.0;
    const i = Math.min(3, Math.floor(t));
    const f = t - i;
    const c0 = stops[i], c1 = stops[i + 1];
    const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
    const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
    const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
    return `rgb(${r},${g},${b})`;
  }

  function getDiffVolColor(val, vmax) {
    // Matches WebGL2 diffVolColor() & cvsDiffVolBar:
    // Deep Teal (-1) -> Bright Cyan (-0.5) -> Neutral (0) -> Warm Amber (+0.5) -> Vivid Magenta (+1)
    const u = Math.max(-1.0, Math.min(1.0, vmax > 0 ? val / vmax : 0.0));
    const zero = [242, 242, 242];
    let c0, c1, s;
    if (u < 0.0) {
      const t = -u;
      const mid = [13, 204, 209];
      const max = [0, 92, 122];
      if (t < 0.5) { c0 = zero; c1 = mid; s = t * 2.0; }
      else { c0 = mid; c1 = max; s = (t - 0.5) * 2.0; }
    } else {
      const t = u;
      const mid = [250, 166, 26];
      const max = [217, 20, 158];
      if (t < 0.5) { c0 = zero; c1 = mid; s = t * 2.0; }
      else { c0 = mid; c1 = max; s = (t - 0.5) * 2.0; }
    }
    const r = Math.round(c0[0] + (c1[0] - c0[0]) * s);
    const g = Math.round(c0[1] + (c1[1] - c0[1]) * s);
    const b = Math.round(c0[2] + (c1[2] - c0[2]) * s);
    return `rgb(${r},${g},${b})`;
  }

  function getLithologyColor(val) {
    // 7 Physical Lithology Classes aligned with losses.py (is_v6) & dataset.py:
    // 1: Air Cavity: <= -2.17 (nominal -2.67) -> Deep Navy
    // 2: Water Cavity: (-2.17, -1.635] (nominal -1.67) -> Bright Cyan / Deep Sky
    // 3: Light Rock / Coal / Porous Clay: (-1.635, -0.855] -> Warm Charcoal / Amber Brown
    // 4: Sediments / Waste: (-0.855, -0.04] -> Warm Buff / Khaki Sandstone
    // 0: Host Rock Background: (-0.04, +0.04) -> Light Translucent Slate / Off-white
    // 5: Mafic / Intrusions / Skarn: [+0.04, +0.775] -> Forest / Olive Green
    // 6: High-Grade Mineral Ore: > +0.775 -> Vivid Crimson / Ore Red
    if (val <= -2.17) return 'rgb(26,35,126)';     // Air Void (nominal -2.67)
    if (val <= -1.635) return 'rgb(2,136,209)';    // Water Void (nominal -1.67)
    if (val <= -0.855) return 'rgb(141,110,99)';   // Coal / Soft Clay
    if (val <= -0.04) return 'rgb(224,194,159)';   // Sediments / Waste
    if (val < 0.04) {
      return isDarkTheme() ? 'rgb(30,41,59)' : 'rgb(241,245,249)'; // Neutral Host Background
    }
    if (val <= 0.775) return 'rgb(46,125,50)';     // Mafic / Ultramafic
    return 'rgb(216,67,21)';                       // High-Grade Ore
  }

  function bouguerMod3dColorJs(tNorm) {
    const pegs = [
      [0.0, 0.0, 153.0 / 255.0],
      [0.0, 204.0 / 255.0, 1.0],
      [0.0, 1.0, 0.0],
      [1.0, 1.0, 0.0],
      [1.0, 0.0, 0.0],
      [1.0, 0.0, 1.0],
      [1.0, 200.0 / 255.0, 1.0],
    ];
    const t = Math.max(0.0, Math.min(1.0, tNorm)) * 6.0;
    const i = Math.min(5, Math.floor(t));
    const f = t - i;
    const a = pegs[i], b = pegs[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  function diffMod3dColorJs(u) {
    const c = Math.max(-1.0, Math.min(1.0, u));
    if (c < 0.0) {
      const f = -c;
      return [1.0 - f, 1.0 - f, 1.0 + (160.0 / 255.0 - 1.0) * f];
    }
    return [1.0 + (160.0 / 255.0 - 1.0) * c, 1.0 - c, 1.0 - c];
  }

  function drawBouguerBar(mode) {
    if (!cvsBouguerBar) return;
    const ctx = cvsBouguerBar.getContext('2d');
    const w = cvsBouguerBar.width, h = cvsBouguerBar.height;
    for (let x = 0; x < w; ++x) {
      const t = x / (w - 1);
      const [r, g, b] = mode === 2 ? diffMod3dColorJs(t * 2 - 1) : bouguerMod3dColorJs(t);
      ctx.fillStyle = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
      ctx.fillRect(x, 0, 1, h);
    }
  }

  function drawColorbar() {
    const ctx = cvsColorbar.getContext('2d');
    const w = cvsColorbar.width, h = cvsColorbar.height;
    for (let x = 0; x < w; ++x) {
      const u = (x / (w - 1)) * 2 - 1; // -1 to +1
      ctx.fillStyle = getCoolwarmColor(u, 1.0);
      ctx.fillRect(x, 0, 1, h);
    }
    drawBouguerBar(1);
  }

  function drawPlaceholder(canvas, msg) {
    const pal = getThemePalette();
    const ctx = canvas.getContext('2d');
    const cw = canvas.width, ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = pal.placeholderBg;
    ctx.fillRect(0, 0, cw, ch);
    ctx.strokeStyle = pal.placeholderBorder;
    ctx.strokeRect(0, 0, cw, ch);
    ctx.fillStyle = pal.textMuted;
    ctx.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(msg, cw / 2, ch / 2);
  }

  // --- Shared WebGL2 3D Volume Raycaster (equal synchronized transform for Truth, Pred, Diff) ---
  let gl3d = null;
  let isDragging3d = false;
  function escapeHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function parseHexRgb(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(hex || '');
    if (!m) return [0.97, 0.98, 0.99];
    const v = parseInt(m[1], 16);
    return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
  }

  function decodeBase64ToBytes(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; ++i) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  function decodeVol3dRleCached(key, b64, nx, ny, nz) {
    if (!b64) return null;
    if (vol3dCache.has(key)) {
      const hit = vol3dCache.get(key);
      vol3dCache.delete(key);
      vol3dCache.set(key, hit);
      return hit;
    }
    const total = nx * ny * nz;
    const raw = decodeBase64ToBytes(b64);
    const out = new Uint8Array(total);
    let p = 0, idx = 0;
    while (p < raw.length && idx < total) {
      const v = raw[p++];
      if (v === 0) {
        if (p >= raw.length) break;
        const run = raw[p++];
        const end = Math.min(total, idx + run);
        out.fill(128, idx, end);
        idx = end;
      } else {
        out[idx++] = v;
      }
    }
    if (idx < total) out.fill(128, idx, total);
    if (vol3dCache.size > 96) {
      const bestEp = (window.VOL3D_INDEX && window.VOL3D_INDEX.best != null) ? window.VOL3D_INDEX.best : window.VOL3D_BEST_EPOCH;
      const bestPfx = bestEp != null ? `pred:${bestEp}:` : null;
      for (const k of vol3dCache.keys()) {
        if (!k.startsWith('truth:') && (!bestPfx || !k.startsWith(bestPfx))) {
          vol3dCache.delete(k);
          if (vol3dCache.size <= 72) break;
        }
      }
    }
    vol3dCache.set(key, out);
    return out;
  }

  function decodeTerrainDepthMCached(sampleIdx, b64, nx, ny, depthTotalM) {
    if (!b64) return null;
    const key = `${sampleIdx}:${nx}x${ny}:${depthTotalM}`;
    if (terrDepthCache.has(key)) return terrDepthCache.get(key);
    const raw = decodeBase64ToBytes(b64);
    const n = nx * ny;
    const out = new Float32Array(n);
    const scale = depthTotalM / 65535.0;
    for (let i = 0; i < n && (i * 2 + 1) < raw.length; ++i) {
      const u16 = raw[i * 2] | (raw[i * 2 + 1] << 8);
      out[i] = u16 * scale;
    }
    terrDepthCache.set(key, out);
    return out;
  }

  function hasVol3dSamples() {
    const vMeta = window.VOL3D_META;
    return Boolean(vMeta && Array.isArray(vMeta.samples) && vMeta.samples.length > 0);
  }

  function findPeakSliceIndices(tBytes, nx, ny, nz, defaultIy) {
    let bestIy = defaultIy;
    let bestIx = Math.floor(nx / 2);
    if (!tBytes || tBytes.length < nx * ny * nz) {
      return { ew: Math.max(0, Math.min(ny - 1, bestIy)), sn: Math.max(0, Math.min(nx - 1, bestIx)) };
    }
    let maxScoreX = -1;
    for (let ix = 0; ix < nx; ++ix) {
      let s = 0;
      for (let iz = 0; iz < nz; ++iz) {
        const zOff = iz * ny * nx + ix;
        for (let iy = 0; iy < ny; ++iy) {
          s += Math.abs(tBytes[zOff + iy * nx] - 128);
        }
      }
      if (s > maxScoreX) { maxScoreX = s; bestIx = ix; }
    }
    return { ew: Math.max(0, Math.min(ny - 1, bestIy)), sn: Math.max(0, Math.min(nx - 1, bestIx)) };
  }

  function getSampleSlice2dState(sampleIdx) {
    const meta = getMeta() || {};
    const vMeta = window.VOL3D_META;
    const nx = (vMeta && vMeta.nx) || meta.nx || 64;
    const ny = (vMeta && vMeta.ny) || meta.ny || 64;
    const nz = (vMeta && vMeta.nz) || meta.nz || 32;
    const existing = slice2dStateBySample.get(sampleIdx);
    if (existing) {
      existing.ew = Math.max(0, Math.min(ny - 1, existing.ew));
      existing.sn = Math.max(0, Math.min(nx - 1, existing.sn));
      return existing;
    }
    const sm = (meta.samples && meta.samples[sampleIdx]) || meta;
    const vs = (vMeta && Array.isArray(vMeta.samples) && vMeta.samples[sampleIdx]) || null;
    const defIy = (vs && vs.iy != null) ? vs.iy : ((sm && sm.iy != null) ? sm.iy : Math.floor(ny / 2));
    const tBytes = (vs && vs.truth_b64) ? decodeVol3dRleCached(`truth:${sampleIdx}`, vs.truth_b64, nx, ny, nz) : null;
    const peaks = findPeakSliceIndices(tBytes, nx, ny, nz, defIy);
    const st = { axis: 'ew', ew: peaks.ew, sn: peaks.sn, defaultEw: peaks.ew, defaultSn: peaks.sn };
    slice2dStateBySample.set(sampleIdx, st);
    return st;
  }

  function syncSlice2dToolbar() {
    const has3d = hasVol3dSamples();
    if (slice2dSourceGroup) {
      slice2dSourceGroup.style.display = (!IS_DEMO_MODE && renderMode === '2d' && has3d) ? 'flex' : 'none';
    }
    if (!slice2dToolbar) return;
    const show = has3d && (is3dMode() || IS_DEMO_MODE || slice2dSource === '3d');
    slice2dToolbar.classList.toggle('visible', show);
    if (!show) return;
    const meta = getMeta() || {};
    const vMeta = window.VOL3D_META;
    const nx = (vMeta && vMeta.nx) || meta.nx || 64;
    const ny = (vMeta && vMeta.ny) || meta.ny || 64;
    const cell = (vMeta && vMeta.cell) || meta.cell || 50.0;
    const st = getSampleSlice2dState(currentSampleIndex);
    const isEW = (st.axis !== 'sn');
    const maxIdx = (isEW ? ny : nx) - 1;
    const curIdx = isEW ? st.ew : st.sn;
    if (btnSliceEW) btnSliceEW.classList.toggle('active', isEW);
    if (btnSliceSN) btnSliceSN.classList.toggle('active', !isEW);
    if (slice2dSlider) {
      slice2dSlider.min = 0;
      slice2dSlider.max = maxIdx;
      slice2dSlider.value = curIdx;
    }
    if (btnSlicePrev) btnSlicePrev.disabled = curIdx <= 0;
    if (btnSliceNext) btnSliceNext.disabled = curIdx >= maxIdx;
    if (slice2dCoordVal) {
      const km = ((curIdx + 0.5) * cell / 1000.0).toFixed(2);
      slice2dCoordVal.textContent = `${isEW ? 'Y' : 'X'} = ${km} km (${curIdx}/${maxIdx})`;
    }
  }

  function setSampleSlice2dAxis(sampleIdx, axis) {
    const meta = getMeta() || {};
    const vMeta = window.VOL3D_META;
    const nx = (vMeta && vMeta.nx) || meta.nx || 64;
    const ny = (vMeta && vMeta.ny) || meta.ny || 64;
    const st = getSampleSlice2dState(sampleIdx);
    st.axis = (axis === 'sn') ? 'sn' : 'ew';
    // Keep 2D screen (ix, iz) coordinates pinned across E-W / S-N switch
    if (hoverCell) {
      const nHoriz = (st.axis === 'sn' ? ny : nx);
      hoverCell.ix = Math.max(0, Math.min(nHoriz - 1, hoverCell.ix));
    }
    updateMetaDisplay();
    renderCurrentVoxelData();
    renderProfileCanvas();
  }

  function setSampleSlice2dIndex(sampleIdx, idx) {
    const meta = getMeta() || {};
    const vMeta = window.VOL3D_META;
    const nx = (vMeta && vMeta.nx) || meta.nx || 64;
    const ny = (vMeta && vMeta.ny) || meta.ny || 64;
    const st = getSampleSlice2dState(sampleIdx);
    const maxIdx = (st.axis === 'sn' ? nx : ny) - 1;
    const clamped = Math.max(0, Math.min(maxIdx, idx));
    if (st.axis === 'sn') st.sn = clamped;
    else st.ew = clamped;
    // Keep 2D screen (ix, iz) coordinates pinned while sweeping the profile plane
    if (hoverCell) {
      const nHoriz = (st.axis === 'sn' ? ny : nx);
      hoverCell.ix = Math.max(0, Math.min(nHoriz - 1, hoverCell.ix));
    }
    updateMetaDisplay();
    renderCurrentVoxelData();
    renderProfileCanvas();
  }

  function stepSampleSlice2d(sampleIdx, delta) {
    const st = getSampleSlice2dState(sampleIdx);
    const cur = (st.axis === 'sn') ? st.sn : st.ew;
    setSampleSlice2dIndex(sampleIdx, cur + delta);
  }

  function resetSampleSlice2d(sampleIdx) {
    const st = getSampleSlice2dState(sampleIdx);
    if (st.axis === 'sn') st.sn = st.defaultSn;
    else st.ew = st.defaultEw;
    updateMetaDisplay();
    renderCurrentVoxelData();
    renderProfileCanvas();
  }

  function extractVol3dSlice2d(bytes, nx, ny, nz, vmax, axis, sliceIdx) {
    if (!bytes || bytes.length < nx * ny * nz) return [];
    const scale = vmax / 127.0;
    const out = new Array(nz);
    if (axis === 'sn') {
      const ix = Math.max(0, Math.min(nx - 1, sliceIdx));
      for (let iz = 0; iz < nz; ++iz) {
        const row = new Array(ny);
        const zBase = iz * ny * nx + ix;
        for (let iy = 0; iy < ny; ++iy) {
          row[iy] = (bytes[zBase + iy * nx] - 128) * scale;
        }
        out[iz] = row;
      }
    } else {
      const iy = Math.max(0, Math.min(ny - 1, sliceIdx));
      for (let iz = 0; iz < nz; ++iz) {
        const row = new Array(nx);
        const base = (iz * ny + iy) * nx;
        for (let ix = 0; ix < nx; ++ix) {
          row[ix] = (bytes[base + ix] - 128) * scale;
        }
        out[iz] = row;
      }
    }
    return out;
  }

  function extractMap1dProfile(arr2d, nx, ny, axis, sliceIdx) {
    if (!arr2d || arr2d.length < nx * ny) return [];
    if (axis === 'sn') {
      const ix = Math.max(0, Math.min(nx - 1, sliceIdx));
      const out = new Array(ny);
      for (let iy = 0; iy < ny; ++iy) out[iy] = arr2d[iy * nx + ix];
      return out;
    }
    const iy = Math.max(0, Math.min(ny - 1, sliceIdx));
    const out = new Array(nx);
    const base = iy * nx;
    for (let ix = 0; ix < nx; ++ix) out[ix] = arr2d[base + ix];
    return out;
  }

  function getEntrySliceDirect(e, sampleIdx) {
    if (!e) return null;
    if (e.pred_slices && Array.isArray(e.pred_slices) && e.pred_slices[sampleIdx] && e.pred_slices[sampleIdx].length) {
      return e.pred_slices[sampleIdx];
    }
    if (sampleIdx === 0) {
      const s0 = e.pred_slice || (e.slice && e.slice.pred);
      if (s0 && s0.length) return s0;
    }
    return null;
  }

  function findPredSliceForEntry(entry, sampleIdx) {
    const direct = getEntrySliceDirect(entry, sampleIdx);
    if (direct) return direct;
    const epochs = getEpochs();
    if (!epochs || !epochs.length) return [];
    let idx = epochs.indexOf(entry);
    if (idx < 0) idx = Math.max(0, Math.min(epochs.length - 1, currentIndex));
    for (let d = 1; d < epochs.length; ++d) {
      if (idx - d >= 0) {
        const sPrev = getEntrySliceDirect(epochs[idx - d], sampleIdx);
        if (sPrev) return sPrev;
      }
      if (idx + d < epochs.length) {
        const sNext = getEntrySliceDirect(epochs[idx + d], sampleIdx);
        if (sNext) return sNext;
      }
    }
    return [];
  }

  function getSample2DSliceData(sampleIdx, entry) {
    const meta = getMeta() || {};
    const sm = (meta.samples && meta.samples[sampleIdx]) || meta;
    const vMeta = window.VOL3D_META;
    const vs = (vMeta && Array.isArray(vMeta.samples) && vMeta.samples[sampleIdx]) || null;
    const nx = (vMeta && vMeta.nx) || meta.nx || 64;
    const ny = (vMeta && vMeta.ny) || meta.ny || 64;
    const nz = (vMeta && vMeta.nz) || meta.nz || 32;
    const cell = (vMeta && vMeta.cell) || meta.cell || 50.0;
    const vmax = (vs && vs.vmax) || (sm && sm.vmax) || (entry && entry.slice && entry.slice.vmax) || meta.vmax || 0.6;

    const use3dProfiles = (IS_DEMO_MODE || is3dMode() || slice2dSource === '3d');
    if (use3dProfiles && vs && vs.truth_b64) {
      const st = getSampleSlice2dState(sampleIdx);
      const axis = st.axis;
      const sliceIdx = (axis === 'sn') ? st.sn : st.ew;
      const tBytes = decodeVol3dRleCached(`truth:${sampleIdx}`, vs.truth_b64, nx, ny, nz);
      const truthSlice = extractVol3dSlice2d(tBytes, nx, ny, nz, vmax, axis, sliceIdx);

      const ep = (entry && entry.epoch != null) ? entry.epoch : (currentIndex + 1);
      const ep3dKey = resolveVol3dEpoch(ep);
      const ep3d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey]) || null;
      const pB64 = (ep3d && Array.isArray(ep3d.pred_b64)) ? ep3d.pred_b64[sampleIdx] : null;
      const vmaxP = (ep3d && Array.isArray(ep3d.vmax_preds) && ep3d.vmax_preds[sampleIdx]) || vmax;
      let predSlice = [];
      let diffRange = null;
      if (pB64) {
        const pBytes = decodeVol3dRleCached(`pred:${ep3dKey}:${sampleIdx}`, pB64, nx, ny, nz);
        predSlice = extractVol3dSlice2d(pBytes, nx, ny, nz, vmaxP, axis, sliceIdx);
        diffRange = computeVolDiffRangeCached(`vdiff:${ep3dKey}:${sampleIdx}`, pBytes, tBytes, vmaxP, vmax);
      } else if (axis === 'ew' && sliceIdx === st.defaultEw && entry) {
        predSlice = findPredSliceForEntry(entry, sampleIdx);
      }

      const terr2d = vs.terrain_b64 ? decodeTerrainDepthMCached(sampleIdx, vs.terrain_b64, nx, ny, nz * cell) : null;
      const terrain = terr2d ? extractMap1dProfile(terr2d, nx, ny, axis, sliceIdx) : ((sm && sm.terrain) || meta.terrain || []);

      const obsObj = vs.obs_field_b64 ? decodeFieldI16Cached(`obs:${sampleIdx}`, vs.obs_field_b64, nx, ny, vs.obs_field_vmax || 1.0) : null;
      const obsProfile = obsObj ? extractMap1dProfile(obsObj.data, nx, ny, axis, sliceIdx) : ((sm && sm.obs_profile) || meta.obs_profile || []);

      const pfB64 = (ep3d && Array.isArray(ep3d.pred_field_b64)) ? ep3d.pred_field_b64[sampleIdx] : null;
      const pfVmax = (ep3d && Array.isArray(ep3d.pred_field_vmax) && ep3d.pred_field_vmax[sampleIdx]) || (obsObj ? obsObj.vmax : 1.0);
      const predObj = pfB64 ? decodeFieldI16Cached(`inv:${ep3dKey}:${sampleIdx}`, pfB64, nx, ny, pfVmax) : null;
      const predProfile = predObj
        ? extractMap1dProfile(predObj.data, nx, ny, axis, sliceIdx)
        : ((axis === 'ew' && sliceIdx === st.defaultEw && sm && Array.isArray(sm.pred_profile)) ? sm.pred_profile : []);

      const coordKm = ((sliceIdx + 0.5) * cell / 1000.0).toFixed(2);
      return {
        from3d: true,
        ep3dKey,
        hasPred3d: Boolean(pB64),
        axis,
        sliceIdx,
        nHoriz: axis === 'sn' ? ny : nx,
        nz,
        cell,
        vmax,
        diffRange,
        truthSlice,
        predSlice,
        terrain,
        obsProfile,
        predProfile,
        horizAxisChar: axis === 'sn' ? 'Y' : 'X',
        coordLabel: axis === 'sn' ? `X = ${coordKm} km (S\u2013N)` : `Y = ${coordKm} km (E\u2013W)`,
        shortCoord: axis === 'sn' ? `X=${coordKm}km` : `Y=${coordKm}km`,
      };
    }

    // Fixed 2D per-epoch cross-section (falls back to nearest compacted keyframe slice)
    const truthSlice = (sm && sm.truth_slice) || (entry && entry.slice && entry.slice.truth) || meta.truth_slice || [];
    const predSlice = entry ? findPredSliceForEntry(entry, sampleIdx) : [];
    const iyFixed = (sm && sm.iy != null) ? sm.iy : Math.floor(ny / 2);
    let predProfile = (sm && Array.isArray(sm.pred_profile)) ? sm.pred_profile : [];
    if (!predProfile.length && vs) {
      const ep = (entry && entry.epoch != null) ? entry.epoch : (currentIndex + 1);
      const ep3dKey = resolveVol3dEpoch(ep);
      const ep3d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey]) || null;
      const pfB64 = (ep3d && Array.isArray(ep3d.pred_field_b64)) ? ep3d.pred_field_b64[sampleIdx] : null;
      if (pfB64) {
        const pfVmax = (ep3d && Array.isArray(ep3d.pred_field_vmax) && ep3d.pred_field_vmax[sampleIdx]) || (vs.obs_field_vmax || 1.0);
        const predObj = decodeFieldI16Cached(`inv:${ep3dKey}:${sampleIdx}`, pfB64, nx, ny, pfVmax);
        if (predObj) predProfile = extractMap1dProfile(predObj.data, nx, ny, 'ew', iyFixed);
      }
    }
    const yKm = (sm && sm.y_km != null) ? sm.y_km : '--';
    return {
      from3d: false,
      axis: 'ew',
      sliceIdx: iyFixed,
      nHoriz: nx,
      nz,
      cell,
      vmax,
      truthSlice,
      predSlice,
      terrain: (sm && sm.terrain) || (entry && entry.slice && entry.slice.terrain) || meta.terrain || [],
      obsProfile: (sm && sm.obs_profile) || meta.obs_profile || [],
      predProfile,
      horizAxisChar: 'X',
      coordLabel: `Y = ${yKm} km`,
      shortCoord: `Y=${yKm}km`,
    };
  }

  function decodeTerrainU16ToF32Cached(sampleIdx, b64, nx, ny) {
    if (!b64) return null;
    const key = `${sampleIdx}:${nx}x${ny}`;
    if (terr3dCache.has(key)) return terr3dCache.get(key);
    const raw = decodeBase64ToBytes(b64);
    const n = nx * ny;
    const out = new Float32Array(n);
    let minB = 65535, maxB = 0;
    for (let i = 0; i < n && (i * 2 + 1) < raw.length; ++i) {
      const u16 = raw[i * 2] | (raw[i * 2 + 1] << 8);
      out[i] = u16 / 65535.0;
      if (u16 < minB) minB = u16;
      if (u16 > maxB) maxB = u16;
    }
    terr3dRanges.set(out, [minB / 65535.0, maxB / 65535.0]);
    terr3dCache.set(key, out);
    return out;
  }

  function decodeFieldI16Cached(key, b64, nx, ny, vmax) {
    if (!b64) return null;
    const scale = Math.max(1e-6, Number(vmax) || 1.0);
    const cacheKey = `${key}:${nx}x${ny}:${scale}`;
    if (field3dCache.has(cacheKey)) {
      const hit = field3dCache.get(cacheKey);
      field3dCache.delete(cacheKey);
      field3dCache.set(cacheKey, hit);
      return hit;
    }
    const raw = decodeBase64ToBytes(b64);
    const n = nx * ny;
    const arr = new Float32Array(n);
    let minV = Infinity, maxV = -Infinity, absMax = 0.0;
    for (let i = 0; i < n && (i * 2 + 1) < raw.length; ++i) {
      const u16 = raw[i * 2] | (raw[i * 2 + 1] << 8);
      const i16 = (u16 & 0x8000) ? (u16 - 0x10000) : u16;
      const val = (i16 / 32767.0) * scale;
      arr[i] = val;
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
      const av = Math.abs(val);
      if (av > absMax) absMax = av;
    }
    if (!isFinite(minV)) { minV = 0.0; maxV = 0.0; }
    const obj = { data: arr, min: minV, max: maxV, vmax: Math.max(1e-4, absMax || scale) };
    if (field3dCache.size > 96) {
      for (const k of field3dCache.keys()) {
        if (!k.startsWith('obs:')) {
          field3dCache.delete(k);
          if (field3dCache.size <= 72) break;
        }
      }
    }
    field3dCache.set(cacheKey, obj);
    return obj;
  }

  function prepareFieldSurface(texKey, obsObj, invObj, mode, nx, ny) {
    let srcObj = null;
    if (mode === 'obs') {
      if (!obsObj) return null;
      srcObj = obsObj;
    } else if (mode === 'inv') {
      if (!invObj) return null;
      srcObj = invObj;
    } else if (mode === 'diff') {
      if (!obsObj || !invObj) return null;
    } else {
      return null;
    }
    const minRef = (mode !== 'diff' && obsObj && invObj) ? Math.min(obsObj.min, invObj.min) : (srcObj ? srcObj.min : 0);
    const maxRef = (mode !== 'diff' && obsObj && invObj) ? Math.max(obsObj.max, invObj.max) : (srcObj ? srcObj.max : 0);
    const fullKey = mode === 'diff'
      ? `${texKey}:${nx}x${ny}:${obsObj.vmax}:${invObj.vmax}`
      : `${texKey}:${nx}x${ny}:${minRef.toFixed(4)}:${maxRef.toFixed(4)}`;
    if (field3dTexCache.has(fullKey)) {
      const hit = field3dTexCache.get(fullKey);
      field3dTexCache.delete(fullKey);
      field3dTexCache.set(fullKey, hit);
      return hit;
    }
    const n = nx * ny;
    const out = new Uint8Array(n);
    let res;
    if (mode === 'diff') {
      let maxAbs = 0.0;
      const diffArr = new Float32Array(n);
      for (let i = 0; i < n; ++i) {
        const d = invObj.data[i] - obsObj.data[i];
        diffArr[i] = d;
        const av = Math.abs(d);
        if (av > maxAbs) maxAbs = av;
      }
      const scale = Math.max(1e-4, maxAbs);
      for (let i = 0; i < n; ++i) {
        const q = Math.round((diffArr[i] / scale) * 127.0) + 128;
        out[i] = Math.max(1, Math.min(255, q));
      }
      res = { bytes: out, min: -scale, max: scale, vmax: scale, mode: 2 };
    } else {
      const srcA = srcObj.data;
      const minV = minRef;
      const maxV = maxRef;
      const span = maxV - minV;
      for (let i = 0; i < n; ++i) {
        const t = span > 1e-6 ? Math.max(0.0, Math.min(1.0, (srcA[i] - minV) / span)) : 0.5;
        out[i] = Math.max(0, Math.min(255, Math.round(t * 255.0)));
      }
      res = { bytes: out, min: minV, max: maxV, vmax: Math.max(1e-4, Math.abs(minV), Math.abs(maxV)), mode: 1 };
    }
    if (field3dTexCache.size > 96) {
      const firstKey = field3dTexCache.keys().next().value;
      if (firstKey !== undefined) field3dTexCache.delete(firstKey);
    }
    field3dTexCache.set(fullKey, res);
    return res;
  }

  function getCamBasis() {
    const cy = Math.cos(cam3d.yaw), sy = Math.sin(cam3d.yaw);
    const cp = Math.cos(cam3d.pitch), sp = Math.sin(cam3d.pitch);
    const dir = [cp * sy, -cp * cy, sp];
    const camPos = [dir[0] * cam3d.dist, dir[1] * cam3d.dist, dir[2] * cam3d.dist];
    const camFwd = [-dir[0], -dir[1], -dir[2]];
    let rx = camFwd[1], ry = -camFwd[0];
    const rLen = Math.hypot(rx, ry) || 1e-6;
    rx /= rLen; ry /= rLen;
    const camRight = [rx, ry, 0.0];
    const camUp = [
      camRight[1] * camFwd[2] - camRight[2] * camFwd[1],
      camRight[2] * camFwd[0] - camRight[0] * camFwd[2],
      camRight[0] * camFwd[1] - camRight[1] * camFwd[0],
    ];
    return { camPos, camRight, camUp, camFwd };
  }

  function initWebGL3D() {
    if (gl3d) {
      if (gl3d.unavailable) return gl3d;
      if (gl3d.gl && !gl3d.gl.isContextLost()) return gl3d;
      gl3d = null;
    }
    const offCanvas = document.createElement('canvas');
    offCanvas.width = 640;
    offCanvas.height = 360;
    const gl = offCanvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
    if (!gl) {
      gl3d = { unavailable: true };
      return gl3d;
    }
    offCanvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      gl3d = null;
    }, false);
    offCanvas.addEventListener('webglcontextrestored', () => {
      gl3d = null;
      if (renderMode === '3d') scheduleVol3dRender();
    }, false);

    const vsSrc = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

    const fsSrc = `#version 300 es
precision highp float;
precision highp sampler3D;
precision highp sampler2D;

in vec2 vUv;
out vec4 fragColor;

uniform sampler3D uVol;
uniform sampler3D uVolRef;
uniform sampler2D uTerrain;
uniform sampler2D uField;

uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;

uniform vec3 uBgColor;
uniform vec3 uBoxColor;
uniform vec3 uAccentColor;
uniform vec2 uTerrRange;
uniform vec3 uTexelStep;

uniform float uVmaxA;
uniform float uVmaxB;
uniform float uVmaxDisplay;
uniform float uThresh;
uniform float uOpacity;
uniform float uSliceY;
uniform int uSliceAxis;
uniform int uIsDiff;
uniform int uIsMip;
uniform int uShowTerrain;
uniform int uTerrainOpaque;
uniform int uShowSlice;
uniform int uSurfaceMode;
uniform int uColormapMode;
uniform int uSteps;
uniform int uHasCross;
uniform vec3 uCrossPos;
uniform vec3 uCrossColor;

// Exact ray-to-segment distance for depth-tested 3D crosshair axes inside the volume raymarcher.
// Returns (tHit, lineAlpha); tHit < 0 if miss.
vec2 intersectCrossAxis(vec3 ro, vec3 rd, vec3 cPos, vec3 axisDir, float halfMin, float halfMax, float tStart, float tEnd) {
  vec3 w0 = ro - cPos;
  float b = dot(rd, axisDir);
  float denom = 1.0 - b * b;
  if (denom < 1e-5) return vec2(-1.0, 0.0);
  float d = dot(rd, w0);
  float e = dot(axisDir, w0);
  float t = (b * e - d) / denom;
  float s = (e - b * d) / denom;
  if (t < tStart || t > tEnd || s < halfMin || s > halfMax) return vec2(-1.0, 0.0);
  vec3 pRay = ro + rd * t;
  vec3 pAx = cPos + axisDir * s;
  float dist = length(pRay - pAx);
  float halfW = max(0.0055, 0.0038 * t);
  if (dist > halfW) return vec2(-1.0, 0.0);
  float aa = 1.0 - smoothstep(halfW * 0.35, halfW, dist);
  return vec2(t, aa * 0.92);
}

vec3 worldToTex(vec3 p) {
  return vec3(p.x * 0.5 + 0.5, p.y * 0.5 + 0.5, 0.5 - p.z);
}

float readVal(vec3 uvw) {
  float a = (texture(uVol, uvw).r * 255.0 - 128.0) / 127.0;
  if (uIsDiff >= 1) {
    float b = (texture(uVolRef, uvw).r * 255.0 - 128.0) / 127.0;
    return clamp((a * uVmaxA - b * uVmaxB) / max(1e-4, uVmaxDisplay), -1.0, 1.0);
  }
  return clamp(a * (uVmaxA / max(1e-4, uVmaxDisplay)), -1.0, 1.0);
}

float readPhys(vec3 uvw) {
  float a = (texture(uVol, uvw).r * 255.0 - 128.0) / 127.0;
  return a * uVmaxA;
}

vec3 coolwarmColor(float u) {
  // Multi-hue diverging Physics palette (matches JS getCoolwarmColor):
  // Deep Indigo (-1) -> Royal Blue (-0.75) -> Azure (-0.5) -> Cyan (-0.25)
  // -> Neutral (0) -> Warm Yellow (+0.25) -> Vivid Orange (+0.5) -> Crimson (+0.75) -> Dark Maroon (+1)
  vec3 c0 = vec3(245.0 / 255.0);
  if (u < 0.0) {
    float t = clamp(-u, 0.0, 1.0) * 4.0;
    vec3 c1 = vec3(140.0 / 255.0, 224.0 / 255.0, 242.0 / 255.0);
    vec3 c2 = vec3(46.0 / 255.0, 154.0 / 255.0, 232.0 / 255.0);
    vec3 c3 = vec3(34.0 / 255.0, 72.0 / 255.0, 184.0 / 255.0);
    vec3 c4 = vec3(24.0 / 255.0, 20.0 / 255.0, 108.0 / 255.0);
    if (t < 1.0) return mix(c0, c1, t);
    if (t < 2.0) return mix(c1, c2, t - 1.0);
    if (t < 3.0) return mix(c2, c3, t - 2.0);
    return mix(c3, c4, t - 3.0);
  }
  float t = clamp(u, 0.0, 1.0) * 4.0;
  vec3 c1 = vec3(252.0 / 255.0, 232.0 / 255.0, 128.0 / 255.0);
  vec3 c2 = vec3(247.0 / 255.0, 146.0 / 255.0, 38.0 / 255.0);
  vec3 c3 = vec3(214.0 / 255.0, 38.0 / 255.0, 34.0 / 255.0);
  vec3 c4 = vec3(116.0 / 255.0, 0.0, 32.0 / 255.0);
  if (t < 1.0) return mix(c0, c1, t);
  if (t < 2.0) return mix(c1, c2, t - 1.0);
  if (t < 3.0) return mix(c2, c3, t - 2.0);
  return mix(c3, c4, t - 3.0);
}

// Distinct min-to-max diverging palette for 3D Predicted-minus-Truth difference voxels:
// Deep Teal (-1) -> Bright Cyan (-0.5) -> Neutral (0) -> Warm Amber (+0.5) -> Vivid Magenta (+1)
vec3 diffVolColor(float u) {
  vec3 zeroC = vec3(0.95, 0.95, 0.95);
  if (u < 0.0) {
    float t = clamp(-u, 0.0, 1.0);
    vec3 midNeg = vec3(0.05, 0.80, 0.82);
    vec3 maxNeg = vec3(0.00, 0.36, 0.48);
    return (t < 0.5) ? mix(zeroC, midNeg, t * 2.0) : mix(midNeg, maxNeg, (t - 0.5) * 2.0);
  }
  float t = clamp(u, 0.0, 1.0);
  vec3 midPos = vec3(0.98, 0.65, 0.10);
  vec3 maxPos = vec3(0.85, 0.08, 0.62);
  return (t < 0.5) ? mix(zeroC, midPos, t * 2.0) : mix(midPos, maxPos, (t - 0.5) * 2.0);
}

vec3 lithologyColor(float valPhys) {
  if (valPhys <= -2.17) return vec3(26.0 / 255.0, 35.0 / 255.0, 126.0 / 255.0);   // Air Void (Navy)
  if (valPhys <= -1.635) return vec3(2.0 / 255.0, 136.0 / 255.0, 209.0 / 255.0);  // Water Void (Cyan)
  if (valPhys <= -0.855) return vec3(141.0 / 255.0, 110.0 / 255.0, 99.0 / 255.0); // Coal / Soft Clay
  if (valPhys <= -0.04) return vec3(224.0 / 255.0, 194.0 / 255.0, 159.0 / 255.0); // Sediments / Waste
  if (valPhys < 0.04) return vec3(241.0 / 255.0, 245.0 / 255.0, 249.0 / 255.0);   // Host Background
  if (valPhys <= 0.775) return vec3(46.0 / 255.0, 125.0 / 255.0, 50.0 / 255.0);   // Mafic Intrusion
  return vec3(216.0 / 255.0, 67.0 / 255.0, 21.0 / 255.0);                          // High-Grade Ore
}

// Mod3D Bouguer gravity color table (CTBL_FLD / gravPegs):
// Dark Blue -> Cyan -> Green -> Yellow -> Red -> Magenta -> Light Pink
vec3 bouguerMod3dColor(float tNorm) {
  float t = clamp(tNorm, 0.0, 1.0) * 6.0;
  vec3 c0 = vec3(0.0, 0.0, 153.0 / 255.0);
  vec3 c1 = vec3(0.0, 204.0 / 255.0, 1.0);
  vec3 c2 = vec3(0.0, 1.0, 0.0);
  vec3 c3 = vec3(1.0, 1.0, 0.0);
  vec3 c4 = vec3(1.0, 0.0, 0.0);
  vec3 c5 = vec3(1.0, 0.0, 1.0);
  vec3 c6 = vec3(1.0, 200.0 / 255.0, 1.0);
  if (t < 1.0) return mix(c0, c1, t);
  if (t < 2.0) return mix(c1, c2, t - 1.0);
  if (t < 3.0) return mix(c2, c3, t - 2.0);
  if (t < 4.0) return mix(c3, c4, t - 3.0);
  if (t < 5.0) return mix(c4, c5, t - 4.0);
  return mix(c5, c6, t - 5.0);
}

// Mod3D difference color table (diffPegs): Blue -> White -> Red
vec3 diffMod3dColor(float u) {
  vec3 zeroC = vec3(1.0);
  if (u < 0.0) {
    vec3 negC = vec3(0.0, 0.0, 160.0 / 255.0);
    return mix(zeroC, negC, clamp(-u, 0.0, 1.0));
  }
  vec3 posC = vec3(160.0 / 255.0, 0.0, 0.0);
  return mix(zeroC, posC, clamp(u, 0.0, 1.0));
}

// Classic cartographic hypsometric topographic ramp (valley green -> buff -> earth brown -> alpine crest)
vec3 topoColor(float elev) {
  float t = clamp(elev, 0.0, 1.0);
  vec3 c0 = vec3(0.22, 0.56, 0.31);
  vec3 c1 = vec3(0.56, 0.74, 0.40);
  vec3 c2 = vec3(0.87, 0.81, 0.53);
  vec3 c3 = vec3(0.71, 0.47, 0.31);
  vec3 c4 = vec3(0.60, 0.54, 0.50);
  vec3 c5 = vec3(0.90, 0.89, 0.87);
  if (t < 0.25) return mix(c0, c1, t / 0.25);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) / 0.25);
  if (t < 0.74) return mix(c2, c3, (t - 0.50) / 0.24);
  if (t < 0.90) return mix(c3, c4, (t - 0.74) / 0.16);
  return mix(c4, c5, (t - 0.90) / 0.10);
}

vec4 shadeTerrainHit(vec3 ro, vec3 rd, float tHit) {
  vec3 ph = ro + rd * tHit;
  vec3 uvw = worldToTex(ph);
  float terrW = texture(uTerrain, uvw.xy).r;

  vec2 hs = uTexelStep.xy * 1.5;
  float tL = texture(uTerrain, clamp(uvw.xy - vec2(hs.x, 0.0), 0.0, 1.0)).r;
  float tR = texture(uTerrain, clamp(uvw.xy + vec2(hs.x, 0.0), 0.0, 1.0)).r;
  float tD = texture(uTerrain, clamp(uvw.xy - vec2(0.0, hs.y), 0.0, 1.0)).r;
  float tU = texture(uTerrain, clamp(uvw.xy + vec2(0.0, hs.y), 0.0, 1.0)).r;
  float dzdx = -(tR - tL) / (4.0 * hs.x);
  float dzdy = -(tU - tD) / (4.0 * hs.y);
  vec3 nTerr = normalize(vec3(-dzdx, -dzdy, 1.0));

  vec3 sunDir = normalize(vec3(-0.55, 0.55, 0.72));
  float diff = mix(abs(dot(nTerr, sunDir)), max(0.0, dot(nTerr, sunDir)), 0.72);
  vec3 halfV = normalize(sunDir - rd);
  float spec = pow(max(0.0, dot(nTerr, halfV)), 24.0) * 0.12;
  float rim = pow(1.0 - max(0.0, abs(dot(nTerr, -rd))), 2.0);

  if (uSurfaceMode == 1) {
    float gNorm = texture(uField, uvw.xy).r;
    vec3 fCol = bouguerMod3dColor(gNorm);
    vec3 litF = fCol * (0.68 + 0.36 * diff) + vec3(spec * 0.8);
    float alphaF = (uTerrainOpaque == 1) ? 1.0 : clamp(0.42 + 0.14 * rim, 0.38, 0.58);
    return vec4(clamp(litF, 0.0, 1.0), alphaF);
  }
  if (uSurfaceMode == 2) {
    float dVal = (texture(uField, uvw.xy).r * 255.0 - 128.0) / 127.0;
    vec3 dCol = diffMod3dColor(clamp(dVal, -1.0, 1.0));
    vec3 litD = dCol * (0.65 + 0.40 * diff) + vec3(spec * 0.8);
    float alphaD = (uTerrainOpaque == 1) ? 1.0 : clamp(0.40 + 0.16 * rim + 0.12 * abs(dVal), 0.36, 0.62);
    return vec4(clamp(litD, 0.0, 1.0), alphaD);
  }

  float span = max(0.0, uTerrRange.y - uTerrRange.x);
  float elev = (span > 0.005) ? clamp((uTerrRange.y - terrW) / span, 0.0, 1.0) : 0.35;

  vec3 baseCol = topoColor(elev);
  vec3 litCol = baseCol * (0.50 + 0.60 * diff) + vec3(spec);
  float alphaT = (uTerrainOpaque == 1) ? 1.0 : clamp(0.32 + 0.14 * rim, 0.30, 0.50);
  // Depth-occluded analytical elevation isolines (0.2, 0.4, 0.6, 0.8) without non-uniform fwidth()
  if (span > 0.005 && elev > 0.06 && elev < 0.94) {
    float cPhase = elev * 5.0;
    float cDist = abs(fract(cPhase + 0.5) - 0.5);
    float slopeXy = length(vec2(dzdx, dzdy));
    float pxWorld = (tHit * uTanHalfFov * 2.0 / 360.0) / max(0.20, abs(dot(nTerr, rd)));
    float dc = max(0.014, 5.0 * (slopeXy / span) * pxWorld);
    float cMask = 1.0 - smoothstep(dc * 0.45, dc * 1.15, cDist);
    litCol = mix(litCol, vec3(0.07, 0.10, 0.16), cMask * 0.44);
    alphaT = min(0.62, alphaT + cMask * 0.10);
  }
  return vec4(clamp(litCol, 0.0, 1.0), alphaT);
}

float boxEdgeFactor(vec3 p) {
  vec3 gap = abs(vec3(1.0, 1.0, 0.5) - abs(p));
  float mn = min(min(gap.x, gap.y), gap.z);
  float mx = max(max(gap.x, gap.y), gap.z);
  float mid = gap.x + gap.y + gap.z - mn - mx;
  return 1.0 - smoothstep(0.008, 0.024, mid);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 ro = uCamPos;
  vec3 rd = normalize(uCamFwd + ndc.x * uAspect * uTanHalfFov * uCamRight + ndc.y * uTanHalfFov * uCamUp);

  vec3 boxMin = vec3(-1.0, -1.0, -0.5);
  vec3 boxMax = vec3(1.0, 1.0, 0.5);
  vec3 safeRd = vec3(
    abs(rd.x) < 1e-6 ? (rd.x < 0.0 ? -1e-6 : 1e-6) : rd.x,
    abs(rd.y) < 1e-6 ? (rd.y < 0.0 ? -1e-6 : 1e-6) : rd.y,
    abs(rd.z) < 1e-6 ? (rd.z < 0.0 ? -1e-6 : 1e-6) : rd.z
  );
  vec3 invRd = 1.0 / safeRd;
  vec3 t1 = (boxMin - ro) * invRd;
  vec3 t2 = (boxMax - ro) * invRd;
  vec3 tMin = min(t1, t2);
  vec3 tMax = max(t1, t2);
  float tNear = max(max(tMin.x, tMin.y), tMin.z);
  float tFar = min(min(tMax.x, tMax.y), tMax.z);

  if (tNear >= tFar || tFar <= 0.0) {
    fragColor = vec4(uBgColor, 1.0);
    return;
  }

  float tStart = max(0.0, tNear);
  float tEnd = tFar;
  vec3 backP = ro + rd * tEnd;
  float backEdge = boxEdgeFactor(backP) * 0.45;
  vec3 bgBase = mix(uBgColor, uBoxColor, backEdge);
  vec3 accumCol = vec3(0.0);
  float accumAlpha = 0.0;

  // Front box edge factor (composited after volume)
  vec3 frontP = ro + rd * tStart;
  float frontEdge = (tNear > 0.0) ? boxEdgeFactor(frontP) * 0.65 : 0.0;

  // Optional active E-W (Y) or S-N (X) profile plane intersection (clipped against air above terrain)
  float tSlice = -1.0;
  float sliceEdgeAlpha = 0.0;
  if (uShowSlice == 1) {
    float rdA = (uSliceAxis == 1) ? rd.x : rd.y;
    float roA = (uSliceAxis == 1) ? ro.x : ro.y;
    if (abs(rdA) > 1e-5) {
      float ts = (uSliceY - roA) / rdA;
      if (ts >= tStart && ts <= tEnd) {
        vec3 ps = ro + rd * ts;
        float horizAbs = (uSliceAxis == 1) ? abs(ps.y) : abs(ps.x);
        if (horizAbs <= 1.001 && abs(ps.z) <= 0.501) {
          vec3 uvwS = worldToTex(ps);
          float terrS = (uShowTerrain == 1) ? texture(uTerrain, uvwS.xy).r : 0.0;
          if (uShowTerrain == 0 || uvwS.z >= terrS - 0.004) {
            float b = min(1.0 - horizAbs, (0.5 - abs(ps.z)) * 2.0);
            float bTerr = (uShowTerrain == 1) ? abs(uvwS.z - terrS) : 1.0;
            float edgeFrame = (b < 0.042) ? (1.0 - smoothstep(0.014, 0.042, b)) * 0.92 : 0.0;
            float edgeTerr = (uShowTerrain == 1 && bTerr < 0.032) ? (1.0 - smoothstep(0.008, 0.032, bTerr)) * 0.95 : 0.0;
            // Subtle translucent tinted plane fill so the active 2D profile plane is clearly readable in 3D
            float fillPlane = 0.09;
            float aBest = max(fillPlane, max(edgeFrame, edgeTerr));
            if (aBest > 0.005) {
              tSlice = ts;
              sliceEdgeAlpha = aBest;
            }
          }
        }
      }
    }
  }
  bool sliceDrawn = false;

  int nSteps = clamp(uSteps, 32, 160);
  float dt = (tEnd - tStart) / float(nSteps);
  float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 0.85;
  float tPrev = tStart;
  vec3 uvwStart = worldToTex(frontP);
  float prevAirDiff = uvwStart.z - texture(uTerrain, uvwStart.xy).r;
  int terrainHits = 0;
  float lastTerrHitT = -1e9;
  float tTerrFirst = -1.0;
  vec4 terrSurfFirst = vec4(0.0);
  if (uShowTerrain == 1 && tNear > 0.0 && rd.z < 0.0 && abs(frontP.z - 0.5) < 0.002 && prevAirDiff >= -0.001) {
    terrainHits = 1;
    lastTerrHitT = tStart;
    prevAirDiff = max(prevAirDiff, 0.0);
    vec4 tSurf = shadeTerrainHit(ro, rd, tStart);
    if (uIsMip == 1) {
      tTerrFirst = tStart;
      terrSurfFirst = tSurf;
    } else {
      float aT = tSurf.a * (1.0 - accumAlpha);
      accumCol += tSurf.rgb * aT;
      accumAlpha += aT;
    }
  }
  vec3 lightDir = normalize(uCamFwd * -0.65 + uCamUp * 0.55 + uCamRight * 0.35);

  float mipMaxAbs = 0.0;
  float mipVal = 0.0;
  float mipPhys = 0.0;
  float tMip = -1.0;

  float tCross = -1.0;
  float crossAlpha = 0.0;
  if (uHasCross == 1) {
    // 1. Central 3D intersection marker sphere at uCrossPos
    vec3 oc = uCrossPos - ro;
    float tc = dot(oc, rd);
    if (tc > tStart && tc < tEnd) {
      float d2 = max(0.0, dot(oc, oc) - tc * tc);
      float rDot = max(0.018, 0.0095 * tc);
      if (d2 < rDot * rDot) {
        tCross = tc;
        crossAlpha = (1.0 - smoothstep(rDot * 0.45, rDot, sqrt(d2))) * 0.98;
      }
    }
    // 2. Three orthogonal 3D crosshair rays spanning the domain box through uCrossPos
    vec2 hx = intersectCrossAxis(ro, rd, uCrossPos, vec3(1.0, 0.0, 0.0), -1.0 - uCrossPos.x, 1.0 - uCrossPos.x, tStart, tEnd);
    vec2 hy = intersectCrossAxis(ro, rd, uCrossPos, vec3(0.0, 1.0, 0.0), -1.0 - uCrossPos.y, 1.0 - uCrossPos.y, tStart, tEnd);
    vec2 hz = intersectCrossAxis(ro, rd, uCrossPos, vec3(0.0, 0.0, 1.0), -0.5 - uCrossPos.z, 0.5 - uCrossPos.z, tStart, tEnd);
    if (hx.x >= 0.0 && (tCross < 0.0 || hx.x < tCross)) { tCross = hx.x; crossAlpha = max(crossAlpha, hx.y); }
    if (hy.x >= 0.0 && (tCross < 0.0 || hy.x < tCross)) { tCross = hy.x; crossAlpha = max(crossAlpha, hy.y); }
    if (hz.x >= 0.0 && (tCross < 0.0 || hz.x < tCross)) { tCross = hz.x; crossAlpha = max(crossAlpha, hz.y); }
  }
  bool crossDrawn = false;

  for (int i = 0; i < 160; ++i) {
    if (i >= nSteps) break;
    float t = tStart + (float(i) + jitter) * dt;

    if (uIsMip == 0 && !crossDrawn && tCross >= 0.0 && t >= tCross) {
      // Exact volumetric depth occlusion: attenuated naturally by voxels IN FRONT of tCross!
      float aC = crossAlpha * (1.0 - accumAlpha);
      accumCol += uCrossColor * aC;
      accumAlpha += aC;
      crossDrawn = true;
    }

    if (uIsMip == 0 && !sliceDrawn && tSlice >= 0.0 && t >= tSlice) {
      float aS = sliceEdgeAlpha * (1.0 - accumAlpha);
      accumCol += uAccentColor * aS;
      accumAlpha += aS;
      sliceDrawn = true;
    }

    vec3 p = ro + rd * t;
    vec3 uvw = worldToTex(p);
    float terrW = texture(uTerrain, uvw.xy).r;
    float airDiff = uvw.z - terrW;

    if (uShowTerrain == 1 && terrainHits < 2) {
      bool airToGround = (prevAirDiff < 0.0 && airDiff >= 0.0);
      bool groundToAir = (terrainHits == 0 && prevAirDiff > 0.0 && airDiff <= 0.0);
      if (airToGround || groundToAir) {
        float lo = tPrev, hi = t;
        float fLo = prevAirDiff;
        for (int b = 0; b < 4; ++b) {
          float mid = 0.5 * (lo + hi);
          vec3 uvwM = worldToTex(ro + rd * mid);
          float fM = uvwM.z - texture(uTerrain, uvwM.xy).r;
          if ((fLo < 0.0 && fM < 0.0) || (fLo > 0.0 && fM > 0.0)) {
            lo = mid;
            fLo = fM;
          } else {
            hi = mid;
          }
        }
        float tHit = 0.5 * (lo + hi);
        if (terrainHits == 0 || (tHit - lastTerrHitT) > dt * 1.5) {
          terrainHits += 1;
          lastTerrHitT = tHit;
          vec4 tSurf = shadeTerrainHit(ro, rd, tHit);
          if (uIsMip == 1) {
            if (tTerrFirst < 0.0) {
              tTerrFirst = tHit;
              terrSurfFirst = tSurf;
            }
          } else {
            float aT = tSurf.a * (1.0 - accumAlpha);
            accumCol += tSurf.rgb * aT;
            accumAlpha += aT;
          }
        }
      }
    }
    tPrev = t;
    prevAirDiff = airDiff;

    if (uShowTerrain == 1 && airDiff < -0.002) {
      continue;
    }

    float val = readVal(uvw);
    float av = abs(val);

    if (uIsMip == 1) {
      if (av > mipMaxAbs) {
        mipMaxAbs = av;
        mipVal = val;
        mipPhys = (uColormapMode == 1 && uIsDiff == 0) ? readPhys(uvw) : (val * uVmaxDisplay);
        tMip = t;
      }
      continue;
    }

    if (av <= uThresh) continue;
    float valPhys = (uColormapMode == 1 && uIsDiff == 0) ? readPhys(uvw) : (val * uVmaxDisplay);
    if (uColormapMode == 1 && uIsDiff == 0 && abs(valPhys) < 0.04) continue;
    float normS = clamp((av - uThresh) / max(0.05, 1.0 - uThresh), 0.0, 1.0);
    float baseA = clamp(pow(normS, 1.15) * uOpacity * 0.48, 0.0, 0.96);
    float stepA = 1.0 - pow(1.0 - baseA, dt * 34.0);

    vec3 col = (uIsDiff == 2)
      ? diffVolColor(val)
      : ((uColormapMode == 1 && uIsDiff == 0)
        ? lithologyColor(valPhys)
        : coolwarmColor(val));
    // Gradient shading along |val|
    float gx = abs(readVal(uvw + vec3(uTexelStep.x, 0.0, 0.0))) - abs(readVal(uvw - vec3(uTexelStep.x, 0.0, 0.0)));
    float gy = abs(readVal(uvw + vec3(0.0, uTexelStep.y, 0.0))) - abs(readVal(uvw - vec3(0.0, uTexelStep.y, 0.0)));
    float gz = abs(readVal(uvw + vec3(0.0, 0.0, uTexelStep.z))) - abs(readVal(uvw - vec3(0.0, 0.0, uTexelStep.z)));
    vec3 grad = vec3(gx, gy, -gz);
    float gLen = length(grad);
    if (gLen > 1e-4) {
      vec3 n = grad / gLen;
      float ndl = abs(dot(n, lightDir));
      float shade = 0.72 + 0.34 * ndl;
      col *= shade;
    }

    float w = stepA * (1.0 - accumAlpha);
    accumCol += col * w;
    accumAlpha += w;
    if (accumAlpha > 0.985) break;
  }

  if (uShowTerrain == 1 && terrainHits == 0 && accumAlpha <= 0.985) {
    vec3 pEnd = ro + rd * tEnd;
    vec3 uvwEnd = worldToTex(pEnd);
    float endDiff = uvwEnd.z - texture(uTerrain, uvwEnd.xy).r;
    if (abs(pEnd.z - 0.5) < 0.015 && endDiff <= 0.015 && prevAirDiff >= -0.005) {
      float tHit = tEnd;
      if (prevAirDiff > 0.0 && endDiff < 0.0) {
        float lo = tPrev, hi = tEnd;
        float fLo = prevAirDiff;
        for (int b = 0; b < 4; ++b) {
          float mid = 0.5 * (lo + hi);
          vec3 uvwM = worldToTex(ro + rd * mid);
          float fM = uvwM.z - texture(uTerrain, uvwM.xy).r;
          if (fLo > 0.0 && fM > 0.0) {
            lo = mid;
            fLo = fM;
          } else {
            hi = mid;
          }
        }
        tHit = 0.5 * (lo + hi);
      }
      terrainHits = 1;
      vec4 tSurf = shadeTerrainHit(ro, rd, tHit);
      if (uIsMip == 1) {
        tTerrFirst = tHit;
        terrSurfFirst = tSurf;
      } else {
        float aT = tSurf.a * (1.0 - accumAlpha);
        accumCol += tSurf.rgb * aT;
        accumAlpha += aT;
      }
    }
  }

  if (uIsMip == 1) {
    // Depth-ordered front-to-back compositing of MIP peak, terrain surface, and Y-slice frame
    float t0 = (mipMaxAbs > uThresh && !(uColormapMode == 1 && uIsDiff == 0 && abs(mipPhys) < 0.04)) ? tMip : 1e9;
    float sM = clamp((mipMaxAbs - uThresh) / max(0.05, 1.0 - uThresh), 0.0, 1.0);
    float aM = clamp(pow(sM, 0.85) * min(1.0, uOpacity * 0.85), 0.0, 0.98);
    vec3 cM = (uIsDiff == 2)
      ? diffVolColor(mipVal)
      : ((uColormapMode == 1 && uIsDiff == 0)
        ? lithologyColor(mipPhys)
        : coolwarmColor(mipVal));
    vec4 lay0 = vec4(cM, t0 < 1e8 ? aM : 0.0);

    float t1 = (tTerrFirst >= 0.0) ? tTerrFirst : 1e9;
    vec4 lay1 = (t1 < 1e8) ? terrSurfFirst : vec4(0.0);

    float t2 = (tSlice >= 0.0) ? tSlice : 1e9;
    vec4 lay2 = (t2 < 1e8) ? vec4(uAccentColor, sliceEdgeAlpha) : vec4(0.0);

    // 3-element sorting network by front-to-back ray distance
    if (t0 > t1) { float tt = t0; t0 = t1; t1 = tt; vec4 tl = lay0; lay0 = lay1; lay1 = tl; }
    if (t1 > t2) { float tt = t1; t1 = t2; t2 = tt; vec4 tl = lay1; lay1 = lay2; lay2 = tl; }
    if (t0 > t1) { float tt = t0; t0 = t1; t1 = tt; vec4 tl = lay0; lay0 = lay1; lay1 = tl; }

    if (lay0.a > 0.0) { float w0 = lay0.a * (1.0 - accumAlpha); accumCol += lay0.rgb * w0; accumAlpha += w0; }
    if (lay1.a > 0.0) { float w1 = lay1.a * (1.0 - accumAlpha); accumCol += lay1.rgb * w1; accumAlpha += w1; }
    if (lay2.a > 0.0) { float w2 = lay2.a * (1.0 - accumAlpha); accumCol += lay2.rgb * w2; accumAlpha += w2; }
    // Subtle x-ray hint if crosshair is behind MIP peak, crisp if in front
    if (tCross >= 0.0 && crossAlpha > 0.0) {
      float mipFront = (t0 < tCross && lay0.a > 0.0) ? lay0.a : 0.0;
      float wC = crossAlpha * mix(0.95, 0.24, mipFront) * (1.0 - accumAlpha * 0.5);
      accumCol = mix(accumCol, uCrossColor, clamp(wC, 0.0, 0.95));
      accumAlpha = max(accumAlpha, wC);
    }
  } else {
    if (!sliceDrawn && tSlice >= 0.0) {
      float aS = sliceEdgeAlpha * (1.0 - accumAlpha);
      accumCol += uAccentColor * aS;
      accumAlpha += aS;
    }
    if (!crossDrawn && tCross >= 0.0) {
      float aC = crossAlpha * (1.0 - accumAlpha);
      accumCol += uCrossColor * aC;
      accumAlpha += aC;
    }
  }
  // Very faint x-ray cue only when crosshair is occluded inside dense voxels (never pops on top!)
  if (uIsMip == 0 && tCross >= 0.0 && crossAlpha > 0.0 && accumAlpha > 0.72) {
    accumCol = mix(accumCol, uCrossColor, crossAlpha * 0.16);
  }

  vec3 finalRgb = accumCol + bgBase * max(0.0, 1.0 - accumAlpha);
  finalRgb = mix(finalRgb, uBoxColor, frontEdge);
  fragColor = vec4(clamp(finalRgb, 0.0, 1.0), 1.0);
}`;

    function compileShader(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        console.error('WebGL2 shader error:', gl.getShaderInfoLog(sh));
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    }

    const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs);
      if (fs) gl.deleteShader(fs);
      gl3d = { unavailable: true };
      return gl3d;
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error('WebGL2 link error:', gl.getProgramInfoLog(prog));
      gl.deleteProgram(prog);
      gl3d = { unavailable: true };
      return gl3d;
    }

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    function makeTex3D() {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, t);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      return t;
    }

    function makeTex2D() {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }

    // 1x1 dummy textures so unused samplers remain texture-complete
    const dummy3D = makeTex3D();
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, 1, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([128]));
    const dummy2DR8 = makeTex2D();
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([0]));
    const dummy2DF16 = makeTex2D();
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, 1, 1, 0, gl.RED, gl.FLOAT, new Float32Array([0]));

    const locs = {};
    [
      'uVol', 'uVolRef', 'uTerrain', 'uField', 'uCamPos', 'uCamRight', 'uCamUp', 'uCamFwd',
      'uTanHalfFov', 'uAspect', 'uBgColor', 'uBoxColor', 'uAccentColor', 'uTerrRange',
      'uTexelStep', 'uVmaxA', 'uVmaxB', 'uVmaxDisplay', 'uThresh', 'uOpacity',
      'uSliceY', 'uSliceAxis', 'uIsDiff', 'uIsMip', 'uShowTerrain', 'uTerrainOpaque', 'uShowSlice', 'uSurfaceMode', 'uColormapMode', 'uSteps',
      'uHasCross', 'uCrossPos', 'uCrossColor'
    ].forEach(name => { locs[name] = gl.getUniformLocation(prog, name); });

    gl3d = {
      canvas: offCanvas,
      gl,
      prog,
      vao,
      locs,
      makeTex3D,
      makeTex2D,
      dummy3D,
      dummy2DR8,
      dummy2DF16,
      volTexPool: new Map(),
      terrTexPool: new Map(),
      fieldTexPool: new Map(),
      unavailable: false,
    };
    return gl3d;
  }

  function projectWorldToCanvas2D(p, basis, w, h) {
    const dx = p[0] - basis.camPos[0];
    const dy = p[1] - basis.camPos[1];
    const dz = p[2] - basis.camPos[2];
    const cx = dx * basis.camRight[0] + dy * basis.camRight[1] + dz * basis.camRight[2];
    const cy = dx * basis.camUp[0] + dy * basis.camUp[1] + dz * basis.camUp[2];
    const cz = dx * basis.camFwd[0] + dy * basis.camFwd[1] + dz * basis.camFwd[2];
    if (cz <= 0.05) return null;
    const tanHalfFov = Math.tan((36.0 * Math.PI / 180.0) * 0.5);
    const aspect = w / Math.max(1, h);
    const ndcX = cx / (cz * tanHalfFov * aspect);
    const ndcY = cy / (cz * tanHalfFov);
    return [(ndcX * 0.5 + 0.5) * w, (0.5 - ndcY * 0.5) * h];
  }

  function draw3dCrosshairOverlay(ctx, w, h, basis, nx, ny, nz, iySlice, sliceAxis, pal) {
    if (!hoverCell || isDragging3d) return;
    const sAxis = (sliceAxis === 1 || sliceAxis === 'sn') ? 1 : 0;
    const nHoriz = Math.max(1, sAxis === 1 ? ny : nx);
    const nSlice = Math.max(1, sAxis === 1 ? nx : ny);
    const nZ = Math.max(1, nz || 32);
    const hx = Math.max(0, Math.min(nHoriz - 1, hoverCell.ix || 0));
    const hs = Math.max(0, Math.min(nSlice - 1, iySlice || 0));
    const hz = Math.max(0, Math.min(nZ - 1, hoverCell.iz || 0));

    const uHoriz = ((hx + 0.5) / nHoriz) * 2.0 - 1.0;
    const uSlice = ((hs + 0.5) / nSlice) * 2.0 - 1.0;
    const xw = sAxis === 1 ? uSlice : uHoriz;
    const yw = sAxis === 1 ? uHoriz : uSlice;
    const zw = 0.5 - ((hz + 0.5) / nZ);

    const pt = projectWorldToCanvas2D([xw, yw, zw], basis, w, h);
    if (!pt) return;

    const segs = [
      { a: [-1.0, yw, zw], b: [1.0, yw, zw] },
      { a: [xw, -1.0, zw], b: [xw, 1.0, zw] },
      { a: [xw, yw, 0.5], b: [xw, yw, -0.5] },
    ];
    const strokeMain = isDarkTheme() ? 'rgba(255, 232, 102, 0.92)' : 'rgba(220, 38, 38, 0.88)';
    const strokeHalo = isDarkTheme() ? 'rgba(15, 23, 42, 0.72)' : 'rgba(255, 255, 255, 0.85)';

    ctx.save();
    // Subtle dark/light halo behind dashed crosshair so it reads cleanly over any body or field color
    ctx.setLineDash([4, 3]);
    ctx.lineCap = 'round';
    for (const s of segs) {
      const pa = projectWorldToCanvas2D(s.a, basis, w, h);
      const pb = projectWorldToCanvas2D(s.b, basis, w, h);
      if (!pa || !pb) continue;
      ctx.strokeStyle = strokeHalo;
      ctx.lineWidth = 3.0;
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
      ctx.strokeStyle = strokeMain;
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }
    ctx.setLineDash([]);
    // Surface footprint tick mark
    const pTop = projectWorldToCanvas2D([xw, yw, 0.5], basis, w, h);
    if (pTop) {
      ctx.fillStyle = strokeMain;
      ctx.strokeStyle = strokeHalo;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(pTop[0], pTop[1], 3.0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    // 3D target intersection ring
    ctx.strokeStyle = strokeHalo;
    ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.arc(pt[0], pt[1], 5.5, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = strokeMain;
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(pt[0], pt[1], 5.5, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();
  }

  function drawAxisTriadOverlay(ctx, w, h, camRight, camUp, pal) {
    const cx = 28, cy = h - 24, len = 15;
    const axes = [
      { label: 'X', vec: [1, 0, 0], color: '#ef4444' },
      { label: 'Y', vec: [0, 1, 0], color: '#16a34a' },
      { label: 'Z', vec: [0, 0, -1], color: pal.accent },
    ];
    ctx.save();
    ctx.font = '600 9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    axes.forEach(a => {
      const sx = a.vec[0] * camRight[0] + a.vec[1] * camRight[1] + a.vec[2] * camRight[2];
      const sy = -(a.vec[0] * camUp[0] + a.vec[1] * camUp[1] + a.vec[2] * camUp[2]);
      const ex = cx + sx * len;
      const ey = cy + sy * len;
      ctx.strokeStyle = a.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.fillStyle = a.color;
      ctx.fillText(a.label, cx + sx * (len + 7), cy + sy * (len + 7));
    });
    ctx.restore();
  }

  function bindPooledTex3D(r, unit, bytes, nx, ny, nz) {
    const gl = r.gl;
    gl.activeTexture(unit);
    if (!bytes) {
      gl.bindTexture(gl.TEXTURE_3D, r.dummy3D);
      return;
    }
    const dims = `${nx}x${ny}x${nz}`;
    const pool = r.volTexPool;
    const hit = pool.get(bytes);
    if (hit && hit.dims === dims) {
      pool.delete(bytes);
      pool.set(bytes, hit);
      gl.bindTexture(gl.TEXTURE_3D, hit.tex);
      return;
    }
    if (hit) gl.deleteTexture(hit.tex);
    const tex = r.makeTex3D();
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, nx, ny, nz, 0, gl.RED, gl.UNSIGNED_BYTE, bytes);
    pool.set(bytes, { tex, dims });
    while (pool.size > 40) {
      const oldestKey = pool.keys().next().value;
      const old = pool.get(oldestKey);
      if (old) gl.deleteTexture(old.tex);
      pool.delete(oldestKey);
    }
  }

  function bindPooledTex2D(r, pool, maxSize, unit, data, nx, ny, isFloat16) {
    const gl = r.gl;
    gl.activeTexture(unit);
    if (!data) {
      gl.bindTexture(gl.TEXTURE_2D, isFloat16 ? r.dummy2DF16 : r.dummy2DR8);
      return;
    }
    const dims = `${nx}x${ny}`;
    const hit = pool.get(data);
    if (hit && hit.dims === dims) {
      pool.delete(data);
      pool.set(data, hit);
      gl.bindTexture(gl.TEXTURE_2D, hit.tex);
      return;
    }
    if (hit) gl.deleteTexture(hit.tex);
    const tex = r.makeTex2D();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (isFloat16) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, nx, ny, 0, gl.RED, gl.FLOAT, data);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, nx, ny, 0, gl.RED, gl.UNSIGNED_BYTE, data);
    }
    pool.set(data, { tex, dims });
    while (pool.size > maxSize) {
      const oldestKey = pool.keys().next().value;
      const old = pool.get(oldestKey);
      if (old) gl.deleteTexture(old.tex);
      pool.delete(oldestKey);
    }
  }

  function drawVolume3D(targetCanvas, volABytes, volBBytes, terrData, nx, ny, nz, vmaxA, vmaxB, vmaxDisp, iySlice, isDiff, steps, showTriad, fieldSurf, sliceAxis) {
    const fieldBytes = fieldSurf ? (fieldSurf.bytes || fieldSurf) : null;
    const surfaceMode = fieldBytes ? ((fieldSurf && fieldSurf.mode) || 1) : 0;
    const r = initWebGL3D();
    if (!r || r.unavailable) {
      drawPlaceholder(targetCanvas, "WebGL2 unavailable in this browser");
      return;
    }
    const gl = r.gl;
    const w = targetCanvas.width, h = targetCanvas.height;
    if (r.canvas.width !== w || r.canvas.height !== h) {
      r.canvas.width = w;
      r.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(r.prog);
    gl.bindVertexArray(r.vao);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    const diffMode = (typeof isDiff === 'number') ? isDiff : (isDiff ? 1 : 0);
    bindPooledTex3D(r, gl.TEXTURE0, volABytes, nx, ny, nz);
    bindPooledTex3D(r, gl.TEXTURE1, diffMode >= 1 ? volBBytes : null, nx, ny, nz);
    bindPooledTex2D(r, r.terrTexPool, 24, gl.TEXTURE2, terrData, nx, ny, true);
    bindPooledTex2D(r, r.fieldTexPool, 36, gl.TEXTURE3, fieldBytes, nx, ny, false);

    const basis = getCamBasis();
    const pal = getThemePalette();
    const bgRgb = parseHexRgb(pal.surfaceBg);
    const boxRgb = isDarkTheme() ? [0.58, 0.64, 0.74] : [0.28, 0.34, 0.44];
    const accRgb = parseHexRgb(pal.accent);
    const terrRange = (terrData && terr3dRanges.get(terrData)) || [0.0, 0.25];

    const L = r.locs;
    gl.uniform1i(L.uVol, 0);
    gl.uniform1i(L.uVolRef, 1);
    gl.uniform1i(L.uTerrain, 2);
    gl.uniform1i(L.uField, 3);
    gl.uniform3fv(L.uCamPos, basis.camPos);
    gl.uniform3fv(L.uCamRight, basis.camRight);
    gl.uniform3fv(L.uCamUp, basis.camUp);
    gl.uniform3fv(L.uCamFwd, basis.camFwd);
    gl.uniform1f(L.uTanHalfFov, Math.tan((36.0 * Math.PI / 180.0) * 0.5));
    gl.uniform1f(L.uAspect, w / Math.max(1, h));
    gl.uniform3fv(L.uBgColor, bgRgb);
    gl.uniform3fv(L.uBoxColor, boxRgb);
    gl.uniform3fv(L.uAccentColor, accRgb);
    gl.uniform2f(L.uTerrRange, terrRange[0], terrRange[1]);
    gl.uniform3f(L.uTexelStep, 1.0 / nx, 1.0 / ny, 1.0 / nz);
    gl.uniform1f(L.uVmaxA, vmaxA);
    gl.uniform1f(L.uVmaxB, vmaxB || vmaxA);
    gl.uniform1f(L.uVmaxDisplay, vmaxDisp);
    gl.uniform1f(L.uThresh, vol3dOpts.thresh);
    gl.uniform1f(L.uOpacity, vol3dOpts.opacity);
    const sAxis = (sliceAxis === 1 || sliceAxis === 'sn') ? 1 : 0;
    const sN = Math.max(1, sAxis === 1 ? nx : ny);
    gl.uniform1f(L.uSliceY, (((iySlice || 0) + 0.5) / sN) * 2.0 - 1.0);
    gl.uniform1i(L.uSliceAxis, sAxis);
    gl.uniform1i(L.uIsDiff, diffMode);
    gl.uniform1i(L.uIsMip, vol3dOpts.style === 'mip' ? 1 : 0);
    gl.uniform1i(L.uShowTerrain, (vol3dOpts.showTerrain && terrData) ? 1 : 0);
    gl.uniform1i(L.uTerrainOpaque, vol3dOpts.terrainOpaque ? 1 : 0);
    gl.uniform1i(L.uShowSlice, vol3dOpts.showSlice ? 1 : 0);
    gl.uniform1i(L.uSurfaceMode, surfaceMode);
    gl.uniform1i(L.uColormapMode, colormapMode === 'lithology' ? 1 : 0);
    gl.uniform1i(L.uSteps, steps || 112);
    const hasCross = Boolean(showTriad && hoverCell);
    gl.uniform1i(L.uHasCross, hasCross ? 1 : 0);
    if (hasCross) {
      const nH = Math.max(1, sAxis === 1 ? ny : nx);
      const nS = Math.max(1, sAxis === 1 ? nx : ny);
      const nZ = Math.max(1, nz || 32);
      const uH = ((Math.max(0, Math.min(nH - 1, hoverCell.ix || 0)) + 0.5) / nH) * 2.0 - 1.0;
      const uS = ((Math.max(0, Math.min(nS - 1, iySlice || 0)) + 0.5) / nS) * 2.0 - 1.0;
      const xW = sAxis === 1 ? uS : uH;
      const yW = sAxis === 1 ? uH : uS;
      const zW = 0.5 - ((Math.max(0, Math.min(nZ - 1, hoverCell.iz || 0)) + 0.5) / nZ);
      gl.uniform3f(L.uCrossPos, xW, yW, zW);
      if (isDarkTheme()) gl.uniform3f(L.uCrossColor, 1.0, 0.91, 0.40);
      else gl.uniform3f(L.uCrossColor, 0.86, 0.15, 0.15);
    } else {
      gl.uniform3f(L.uCrossPos, 0.0, 0.0, 0.0);
      gl.uniform3f(L.uCrossColor, 1.0, 0.91, 0.40);
    }

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    const ctx = targetCanvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(r.canvas, 0, 0, w, h);
    if (showTriad) {
      drawAxisTriadOverlay(ctx, w, h, basis.camRight, basis.camUp, pal);
    }
  }

  function scheduleVol3dRender() {
    if (!is3dMode() || vol3dRafId) return;
    vol3dRafId = requestAnimationFrame(() => {
      vol3dRafId = 0;
      renderCurrentVoxelData();
    });
  }

  function bind3dPointerEvents(canvas) {
    if (!canvas || canvas.dataset.bound3d === '1') return;
    canvas.dataset.bound3d = '1';
    let dragging = false;
    let movedDist = 0;
    let lastX = 0, lastY = 0;

    canvas.addEventListener('pointerdown', e => {
      if (!is3dMode() || e.button !== 0) return;
      dragging = true;
      isDragging3d = true;
      movedDist = 0;
      lastX = e.clientX;
      lastY = e.clientY;
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    });

    canvas.addEventListener('pointermove', e => {
      if (!dragging || !is3dMode()) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      movedDist += Math.hypot(dx, dy);
      cam3d.yaw -= dx * 0.0085;
      cam3d.pitch = Math.max(-1.53, Math.min(1.53, cam3d.pitch + dy * 0.0085));
      document.querySelectorAll('[data-cam-preset]').forEach(b => b.classList.remove('active'));
      scheduleVol3dRender();
    });

    const endDrag = e => {
      if (!dragging) return;
      dragging = false;
      isDragging3d = false;
      if (movedDist > 4) suppressCardClickUntil = performance.now() + 180;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
      if (getLayoutCapacity() > 1) scheduleVol3dRender();
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);

    canvas.addEventListener('wheel', e => {
      if (!is3dMode()) return;
      e.preventDefault();
      cam3d.dist = Math.max(1.55, Math.min(6.5, cam3d.dist * (1.0 + e.deltaY * 0.0012)));
      scheduleVol3dRender();
    }, { passive: false });

    canvas.addEventListener('dblclick', () => {
      if (!is3dMode()) return;
      cam3d.yaw = -0.62;
      cam3d.pitch = -0.22;
      cam3d.dist = 4.0;
      document.querySelectorAll('[data-cam-preset]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.camPreset === 'iso');
      });
      scheduleVol3dRender();
    });
  }

  function updatePredEpochBadge(sliderEp, ep3dKey, hasPred) {
    if (!predEpochBadge) return;
    const uses3d = is3dMode() || (renderMode === '2d' && (IS_DEMO_MODE || slice2dSource === '3d'));
    if (!uses3d) {
      predEpochBadge.textContent = `Epoch ${sliderEp}`;
      return;
    }
    if (vol3dOpts.epMode === 'best' && hasPred && ep3dKey != null) {
      predEpochBadge.textContent = `Best Ep ${ep3dKey}`;
    } else if (vol3dOpts.epMode === 'latest' && hasPred && ep3dKey != null) {
      predEpochBadge.textContent = `Latest Ep ${ep3dKey}`;
    } else if (hasPred && ep3dKey != null && ep3dKey !== sliderEp) {
      predEpochBadge.textContent = `Ep ${sliderEp} (3D Ep ${ep3dKey})`;
    } else {
      predEpochBadge.textContent = `Epoch ${sliderEp}`;
    }
  }

  function updateVol3dStatusPill(sliderEp, ep3dKey, hasPred) {
    if (!vol3dStatusPill) return;
    const uses3d = is3dMode() || (renderMode === '2d' && slice2dSource === '3d');
    if (!uses3d || (IS_DEMO_MODE && hasPred)) {
      vol3dStatusPill.style.display = 'none';
      vol3dStatusPill.onclick = null;
      return;
    }
    const idxInfo = window.VOL3D_INDEX || {};
    if (hasPred) {
      if (ep3dKey != null && ep3dKey !== sliderEp) {
        const label = vol3dOpts.epMode === 'best' ? 'Best' : (vol3dOpts.epMode === 'latest' ? 'Latest' : '\u2264 ' + sliderEp);
        vol3dStatusPill.style.display = 'inline-block';
        vol3dStatusPill.textContent = vol3dOpts.epMode === 'match' ? `3D: Ep ${ep3dKey} (${label})` : `3D: ${label} Ep ${ep3dKey}`;
        vol3dStatusPill.onclick = () => {
          const epochs = getEpochs();
          const found = epochs.findIndex(e => (e.epoch || 0) === ep3dKey);
          if (found >= 0) { stopPlayback(); showEpoch(found); }
        };
      } else {
        vol3dStatusPill.style.display = 'none';
        vol3dStatusPill.onclick = null;
      }
      return;
    }
    const targetEp = (idxInfo.best != null) ? idxInfo.best : idxInfo.latest;
    if (targetEp != null) {
      vol3dStatusPill.style.display = 'inline-block';
      vol3dStatusPill.textContent = `No 3D at Ep ${sliderEp} \u2022 Jump to Ep ${targetEp}`;
      vol3dStatusPill.onclick = () => {
        const epochs = getEpochs();
        const found = epochs.findIndex(e => (e.epoch || 0) === targetEp);
        if (found >= 0) { stopPlayback(); showEpoch(found); }
      };
    } else {
      vol3dStatusPill.style.display = 'none';
      vol3dStatusPill.onclick = null;
    }
  }

  function getSampleFieldSurface(vs, ep3d, ep, sampleIdx, nx, ny, mode) {
    const obsB64 = vs && vs.obs_field_b64;
    const obsVmax = (vs && vs.obs_field_vmax) || 1.0;
    const obsObj = obsB64 ? decodeFieldI16Cached(`obs:${sampleIdx}`, obsB64, nx, ny, obsVmax) : null;
    const predB64 = (ep3d && Array.isArray(ep3d.pred_field_b64)) ? ep3d.pred_field_b64[sampleIdx] : null;
    const predVmax = (ep3d && Array.isArray(ep3d.pred_field_vmax) && ep3d.pred_field_vmax[sampleIdx]) || 1.0;
    const invObj = predB64 ? decodeFieldI16Cached(`inv:${ep}:${sampleIdx}`, predB64, nx, ny, predVmax) : null;
    const texKey = (mode === 'obs') ? `obs:${sampleIdx}:obs` : `${ep}:${sampleIdx}:${mode}`;
    return prepareFieldSurface(texKey, obsObj, invObj, mode, nx, ny);
  }

  function computeVolDiffRangeCached(cacheKey, pBytes, tBytes, vmaxP, vmaxT) {
    if (!pBytes || !tBytes) return null;
    if (vol3dDiffRangeCache.has(cacheKey)) return vol3dDiffRangeCache.get(cacheKey);
    const n = Math.min(pBytes.length, tBytes.length);
    const sP = (vmaxP || 1.0) / 127.0;
    const sT = (vmaxT || 1.0) / 127.0;
    let mn = 0.0, mx = 0.0;
    for (let i = 0; i < n; ++i) {
      const d = (pBytes[i] - 128) * sP - (tBytes[i] - 128) * sT;
      if (d < mn) mn = d;
      if (d > mx) mx = d;
    }
    const vmax = Math.max(0.05, Math.abs(mn), Math.abs(mx));
    const res = { min: mn, max: mx, vmax };
    if (vol3dDiffRangeCache.size > 256) vol3dDiffRangeCache.clear();
    vol3dDiffRangeCache.set(cacheKey, res);
    return res;
  }

  function drawDiffVolBar() {
    if (!cvsDiffVolBar) return;
    const ctx = cvsDiffVolBar.getContext('2d');
    const w = cvsDiffVolBar.width, h = cvsDiffVolBar.height;
    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0.00, 'rgb(0, 92, 122)');     // Deep Teal (-1.0)
    grad.addColorStop(0.25, 'rgb(13, 204, 209)');   // Vivid Cyan (-0.5)
    grad.addColorStop(0.50, 'rgb(242, 242, 242)');  // Neutral (0.0)
    grad.addColorStop(0.75, 'rgb(250, 166, 26)');   // Warm Amber (+0.5)
    grad.addColorStop(1.00, 'rgb(217, 20, 158)');   // Vivid Magenta (+1.0)
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
  }

  function updateDiffVolBar(diffRange, forceShow = false) {
    if (!diffVolBarRow) return;
    const show = (((is3dMode() && (vol3dOpts.predVolMode === 'diff' || forceShow)) || (renderMode === '2d' && forceShow)) && Boolean(diffRange));
    diffVolBarRow.style.display = show ? 'flex' : 'none';
    if (!show) return;
    drawDiffVolBar();
    if (dbarMin) dbarMin.textContent = (-diffRange.vmax).toFixed(2);
    if (dbarMax) dbarMax.textContent = `+${diffRange.vmax.toFixed(2)}`;
    if (dbarCaption) {
      const sMin = diffRange.min.toFixed(2);
      const sMax = `${diffRange.max >= 0 ? '+' : ''}${diffRange.max.toFixed(2)}`;
      const modeLabel = is3dMode() ? '3D Difference' : 'Difference';
      dbarCaption.innerHTML = `g/cm&sup3; (Pred &minus; Truth ${modeLabel}, range [${sMin}, ${sMax}]: Teal/Cyan = Min [&minus;] &bull; Neutral = 0 &bull; Amber/Magenta = Max [+])`;
    }
  }

  function updateFieldScaleBadge(surf, altSurf = null) {
    const primary = surf || altSurf;
    if (bouguerBarRow) {
      const showBouguerBar = (is3dMode() && vol3dOpts.showTerrain && primary && (primary.mode === 1 || primary.mode === 2));
      bouguerBarRow.style.display = showBouguerBar ? 'flex' : 'none';
      if (showBouguerBar) {
        drawBouguerBar(primary.mode);
        if (bbarMin) bbarMin.textContent = primary.mode === 2 ? (-primary.vmax).toFixed(2) : primary.min.toFixed(2);
        if (bbarMax) bbarMax.textContent = primary.mode === 2 ? `+${primary.vmax.toFixed(2)} mGal` : `${primary.max.toFixed(2)} mGal`;
      }
    }
    if (!vol3dFieldScale) return;
    if (!is3dMode() || !vol3dOpts.showTerrain) {
      vol3dFieldScale.textContent = '';
      return;
    }
    if (!primary) {
      vol3dFieldScale.textContent = 'topo';
    } else if (surf && altSurf && surf.mode !== altSurf.mode) {
      const fmtS = (s) => s.mode === 2 ? `\u0394 \u00b1${s.vmax.toFixed(2)}` : `${s.min.toFixed(2)}..${s.max.toFixed(2)}`;
      vol3dFieldScale.textContent = `${fmtS(altSurf)} | ${fmtS(surf)} mGal`;
    } else if (primary.mode === 2) {
      vol3dFieldScale.textContent = `\u00b1${primary.vmax.toFixed(2)} mGal`;
    } else {
      vol3dFieldScale.textContent = `${primary.min.toFixed(2)}..${primary.max.toFixed(2)} mGal`;
    }
  }

  function drawField2DMap(canvas, obsObj, predObj, mode, nx, ny, cellM, sliceInfo, hoverPt, profileHoverIx) {
    if (!canvas) return;
    const pal = getThemePalette();
    const ctx = canvas.getContext('2d');
    const cw = canvas.width, ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = pal.surfaceBg;
    ctx.fillRect(0, 0, cw, ch);

    const useMode = (mode === 'pred' || mode === 'diff') ? mode : 'obs';
    if (useMode === 'obs' && !obsObj) {
      field2dLayout = null;
      drawPlaceholder(canvas, "No 2D observed surface gravity field recorded (vol3d_meta.js)");
      if (field2dRangeBadge) field2dRangeBadge.textContent = '--';
      return;
    }
    if (useMode === 'pred' && !predObj) {
      field2dLayout = null;
      drawPlaceholder(canvas, "No predicted 2D gravity field recorded for this epoch");
      if (field2dRangeBadge) field2dRangeBadge.textContent = '--';
      return;
    }
    if (useMode === 'diff' && (!obsObj || !predObj)) {
      field2dLayout = null;
      drawPlaceholder(canvas, "Observed & predicted 2D gravity fields required for residual map");
      if (field2dRangeBadge) field2dRangeBadge.textContent = '--';
      return;
    }

    const n = nx * ny;
    let minV = 0.0, maxV = 0.0, vmaxSym = 1e-4, rms = 0.0;
    const vals = new Float32Array(n);
    if (useMode === 'diff') {
      let maxAbs = 0.0, sumSq = 0.0;
      for (let i = 0; i < n; ++i) {
        const d = predObj.data[i] - obsObj.data[i];
        vals[i] = d;
        const av = Math.abs(d);
        if (av > maxAbs) maxAbs = av;
        sumSq += d * d;
      }
      vmaxSym = Math.max(1e-4, maxAbs);
      minV = -vmaxSym;
      maxV = vmaxSym;
      rms = Math.sqrt(sumSq / Math.max(1, n));
    } else {
      const src = (useMode === 'pred') ? predObj : obsObj;
      vals.set(src.data);
      minV = (obsObj && predObj) ? Math.min(obsObj.min, predObj.min) : src.min;
      maxV = (obsObj && predObj) ? Math.max(obsObj.max, predObj.max) : src.max;
    }

    if (field2dTitle) {
      field2dTitle.innerHTML = useMode === 'diff'
        ? '2D Surface Gravity Residual (Pred &minus; Obs g<sub>z</sub>)'
        : (useMode === 'pred'
          ? '2D Predicted Surface Gravity Field (g<sub>z</sub>)'
          : '2D Observed Surface Gravity Field (g<sub>z</sub>)');
    }
    if (field2dRangeBadge) {
      field2dRangeBadge.textContent = useMode === 'diff'
        ? `\u00b1${vmaxSym.toFixed(2)} mGal (RMS ${rms.toFixed(2)})`
        : `${minV.toFixed(2)}..${maxV.toFixed(2)} mGal`;
    }

    const padT = 14, padB = 26, axisL = 48, cbarGap = 14, cbarW = 12, cbarLblW = 68;
    const availH = Math.max(80, ch - padT - padB);
    const maxMapW = Math.max(80, cw - axisL - cbarGap - cbarW - cbarLblW - 16);
    const aspect = nx / Math.max(1, ny);
    let mapH = availH;
    let mapW = Math.round(mapH * aspect);
    if (mapW > maxMapW) {
      mapW = maxMapW;
      mapH = Math.round(mapW / aspect);
    }
    const groupW = axisL + mapW + cbarGap + cbarW + cbarLblW;
    const startX = Math.max(8, Math.round((cw - groupW) * 0.5));
    const mapX = startX + axisL;
    const mapY = padT + Math.round((availH - mapH) * 0.5);

    field2dLayout = { mapX, mapY, mapW, mapH, nx, ny, cellM, obsObj, predObj, mode: useMode };

    // Rasterize 2D map into offscreen nx x ny ImageData (iy=0 South at bottom, iy=ny-1 North at top)
    if (!drawField2DMap._off) drawField2DMap._off = document.createElement('canvas');
    const off = drawField2DMap._off;
    if (off.width !== nx || off.height !== ny) {
      off.width = nx;
      off.height = ny;
    }
    const octx = off.getContext('2d');
    const img = octx.createImageData(nx, ny);
    const d = img.data;
    const span = Math.max(1e-6, maxV - minV);
    for (let iy = 0; iy < ny; ++iy) {
      const rowOff = (ny - 1 - iy) * nx;
      const srcRow = iy * nx;
      for (let ix = 0; ix < nx; ++ix) {
        const v = vals[srcRow + ix];
        const rgb = useMode === 'diff'
          ? diffMod3dColorJs(v / vmaxSym)
          : bouguerMod3dColorJs((v - minV) / span);
        const p = (rowOff + ix) * 4;
        d[p] = Math.round(rgb[0] * 255);
        d[p + 1] = Math.round(rgb[1] * 255);
        d[p + 2] = Math.round(rgb[2] * 255);
        d[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, mapX, mapY, mapW, mapH);
    ctx.restore();

    // Map border
    ctx.strokeStyle = pal.axisLine;
    ctx.lineWidth = 1.0;
    ctx.strokeRect(mapX + 0.5, mapY + 0.5, mapW - 1, mapH - 1);

    // Active cross-section profile line overlay
    if (sliceInfo && sliceInfo.sliceIdx != null) {
      const isSN = sliceInfo.axis === 'sn';
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = isDarkTheme() ? 'rgba(15,23,42,0.85)' : 'rgba(255,255,255,0.85)';
      ctx.beginPath();
      if (isSN) {
        const lx = mapX + ((sliceInfo.sliceIdx + 0.5) / nx) * mapW;
        ctx.moveTo(lx, mapY);
        ctx.lineTo(lx, mapY + mapH);
      } else {
        const ly = mapY + ((ny - 1 - sliceInfo.sliceIdx + 0.5) / ny) * mapH;
        ctx.moveTo(mapX, ly);
        ctx.lineTo(mapX + mapW, ly);
      }
      ctx.stroke();

      ctx.lineWidth = 1.1;
      ctx.strokeStyle = isDarkTheme() ? '#f8fafc' : '#0f172a';
      ctx.lineDashOffset = 4;
      ctx.stroke();
      ctx.setLineDash([]);

      // Small profile badge on map edge
      ctx.font = "bold 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      const lbl = isSN ? 'S\u2013N' : 'E\u2013W';
      const tw = ctx.measureText(lbl).width + 6;
      let bx, by;
      if (isSN) {
        const lx = mapX + ((sliceInfo.sliceIdx + 0.5) / nx) * mapW;
        bx = Math.max(mapX + 2, Math.min(mapX + mapW - tw - 2, lx - tw * 0.5));
        by = mapY + 3;
      } else {
        const ly = mapY + ((ny - 1 - sliceInfo.sliceIdx + 0.5) / ny) * mapH;
        bx = mapX + 3;
        by = Math.max(mapY + 2, Math.min(mapY + mapH - 14, ly - 6));
      }
      ctx.fillStyle = isDarkTheme() ? 'rgba(15,23,42,0.80)' : 'rgba(255,255,255,0.85)';
      ctx.fillRect(bx, by, tw, 12);
      ctx.fillStyle = isDarkTheme() ? '#f8fafc' : '#0f172a';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(lbl, bx + 3, by + 2);

      // Highlight station along profile when hovering cross-section in 2D mode
      if (profileHoverIx != null) {
        const hx = isSN
          ? mapX + ((sliceInfo.sliceIdx + 0.5) / nx) * mapW
          : mapX + ((profileHoverIx + 0.5) / nx) * mapW;
        const hy = isSN
          ? mapY + ((ny - 1 - profileHoverIx + 0.5) / ny) * mapH
          : mapY + ((ny - 1 - sliceInfo.sliceIdx + 0.5) / ny) * mapH;
        ctx.beginPath();
        ctx.arc(hx, hy, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = pal.accent;
        ctx.fill();
        ctx.strokeStyle = isDarkTheme() ? '#0f172a' : '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
      ctx.restore();
    }

    // Hover crosshair on 2D field map
    if (hoverPt) {
      const hx = mapX + ((hoverPt.ix + 0.5) / nx) * mapW;
      const hy = mapY + ((ny - 1 - hoverPt.iy + 0.5) / ny) * mapH;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = isDarkTheme() ? 'rgba(248,250,252,0.85)' : 'rgba(15,23,42,0.80)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(hx, mapY); ctx.lineTo(hx, mapY + mapH);
      ctx.moveTo(mapX, hy); ctx.lineTo(mapX + mapW, hy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 1.5;
      const cwCell = mapW / nx, chCell = mapH / ny;
      ctx.strokeRect(mapX + hoverPt.ix * cwCell, mapY + (ny - 1 - hoverPt.iy) * chCell, Math.max(3, cwCell), Math.max(3, chCell));
      ctx.restore();
    }

    // X and Y physical axis ticks & labels
    const lenXKm = (nx * cellM) / 1000.0;
    const lenYKm = (ny * cellM) / 1000.0;
    ctx.fillStyle = pal.axisText;
    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText('0', mapX, mapY + mapH + 4);
    ctx.textAlign = 'center';
    ctx.fillText(`${(lenXKm * 0.5).toFixed(1)}`, mapX + mapW * 0.5, mapY + mapH + 4);
    ctx.textAlign = 'right';
    ctx.fillText(`${lenXKm.toFixed(1)}`, mapX + mapW, mapY + mapH + 4);
    ctx.font = "bold 9.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.textAlign = 'center';
    ctx.fillText('X [km]', mapX + mapW * 0.5, mapY + mapH + 14);

    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(`${lenYKm.toFixed(1)}`, mapX - 5, mapY);
    ctx.textBaseline = 'middle';
    ctx.fillText(`${(lenYKm * 0.5).toFixed(1)}`, mapX - 5, mapY + mapH * 0.5);
    ctx.textBaseline = 'bottom';
    ctx.fillText('0', mapX - 5, mapY + mapH);
    ctx.save();
    ctx.translate(mapX - 34, mapY + mapH * 0.5);
    ctx.rotate(-Math.PI * 0.5);
    ctx.font = "bold 9.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Y [km]', 0, 0);
    ctx.restore();

    // Vertical colorbar on the right of the map
    const cbX = mapX + mapW + cbarGap;
    const cbY = mapY;
    const cbH = mapH;
    for (let y = 0; y < cbH; ++y) {
      const t = 1.0 - (y / Math.max(1, cbH - 1));
      const rgb = useMode === 'diff' ? diffMod3dColorJs(t * 2.0 - 1.0) : bouguerMod3dColorJs(t);
      ctx.fillStyle = `rgb(${Math.round(rgb[0] * 255)},${Math.round(rgb[1] * 255)},${Math.round(rgb[2] * 255)})`;
      ctx.fillRect(cbX, cbY + y, cbarW, 1);
    }
    ctx.strokeStyle = pal.axisLine;
    ctx.lineWidth = 1.0;
    ctx.strokeRect(cbX + 0.5, cbY + 0.5, cbarW - 1, cbH - 1);

    const midV = useMode === 'diff' ? 0.0 : (minV + maxV) * 0.5;
    const fmtTick = (val) => (useMode === 'diff' && val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2));
    ctx.fillStyle = pal.axisText;
    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(fmtTick(maxV), cbX + cbarW + 5, cbY);
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtTick(midV), cbX + cbarW + 5, cbY + cbH * 0.5);
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmtTick(minV), cbX + cbarW + 5, cbY + cbH);
    ctx.font = "bold 9px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.textBaseline = 'bottom';
    ctx.fillText('mGal', cbX, cbY - 3);
  }

  function renderField2DCanvas(vs, ep3d, ep3dKey, sampleIdx, nx, ny, cellM, sliceInfo, profileHoverIx) {
    if (!cvsField2d || !chkShowDiff || !chkShowDiff.checked) return;
    const themeKey = isDarkTheme() ? 'dark' : 'light';
    const slKey = sliceInfo ? `${sliceInfo.axis}:${sliceInfo.sliceIdx}` : 'none';
    const hvKey = field2dHover ? `${field2dHover.ix},${field2dHover.iy}` : '-';
    const phKey = (profileHoverIx != null) ? String(profileHoverIx) : '-';
    const renderKey = `${renderMode}|${themeKey}|${field2dMode}|${sampleIdx}|${ep3dKey}|${slKey}|${hvKey}|${phKey}|${cvsField2d.width}x${cvsField2d.height}`;
    if (isDragging3d && field2dLastRenderKey === renderKey) return;
    const obsB64 = vs && vs.obs_field_b64;
    const obsVmax = (vs && vs.obs_field_vmax) || 1.0;
    const obsObj = obsB64 ? decodeFieldI16Cached(`obs:${sampleIdx}`, obsB64, nx, ny, obsVmax) : null;
    const predB64 = (ep3d && Array.isArray(ep3d.pred_field_b64)) ? ep3d.pred_field_b64[sampleIdx] : null;
    const predVmax = (ep3d && Array.isArray(ep3d.pred_field_vmax) && ep3d.pred_field_vmax[sampleIdx]) || (obsObj ? obsObj.vmax : 1.0);
    const predObj = predB64 ? decodeFieldI16Cached(`inv:${ep3dKey}:${sampleIdx}`, predB64, nx, ny, predVmax) : null;
    drawField2DMap(cvsField2d, obsObj, predObj, field2dMode, nx, ny, cellM, sliceInfo, field2dHover, profileHoverIx);
    field2dLastRenderKey = renderKey;
  }

  function buildPoly2dOpts(entry, sampleIdx, sd, isPredPanel) {
    const vMeta = window.VOL3D_META;
    if (!vMeta || !Array.isArray(vMeta.p1_faces) || vMeta.p1_faces.length < 3) return null;
    const vs = (Array.isArray(vMeta.samples) && vMeta.samples[sampleIdx]) || null;
    const epCur = (entry && entry.epoch != null) ? entry.epoch : (currentIndex + 1);
    const ep3dKey = sd.from3d ? sd.ep3dKey : resolveVol3dEpoch(epCur);
    const ep3d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey]) || null;
    const gtMeshes = (vs && Array.isArray(vs.gt_meshes)) ? vs.gt_meshes : null;
    const predMeshes = (ep3d && Array.isArray(ep3d.pred_meshes) && Array.isArray(ep3d.pred_meshes[sampleIdx])) ? ep3d.pred_meshes[sampleIdx] : null;
    const faces = vMeta.p1_faces;
    const domain = (Array.isArray(vMeta.p1_domain) && vMeta.p1_domain.length >= 3) ? vMeta.p1_domain : [3200, 3200, 1600];
    const solidOnly = (typeof p1RenderStyle !== 'undefined' && p1RenderStyle === 'mesh');
    return {
      faces,
      domain,
      axis: sd.axis || 'ew',
      sliceIdx: sd.sliceIdx != null ? sd.sliceIdx : ((vs && vs.iy) || 0),
      bodies: isPredPanel ? predMeshes : gtMeshes,
      gtContourBodies: isPredPanel ? gtMeshes : null,
      solidOnly,
    };
  }

  function renderLinked2dProfileCanvases(entryOpt) {
    if (renderMode !== '2d3d' || getLayoutCapacity() > 1) return;
    const epochs = getEpochs();
    const entry = entryOpt || ((currentIndex >= 0 && epochs[currentIndex]) ? epochs[currentIndex] : null);
    if (!entry) return;
    const sd = getSample2DSliceData(currentSampleIndex, entry);
    const cellM = sd.cell || 50.0;
    const badgeTxt = sd.coordLabel || (sd.axis === 'sn' ? 'S\u2013N' : 'E\u2013W');
    if (profile2dTruthBadge) profile2dTruthBadge.textContent = badgeTxt;
    if (profile2dPredBadge) profile2dPredBadge.textContent = badgeTxt;
    const polyTruth = buildPoly2dOpts(entry, currentSampleIndex, sd, false);
    const polyPred = buildPoly2dOpts(entry, currentSampleIndex, sd, true);
    if (cvsTruth2d) {
      if (sd.truthSlice.length) drawVoxelSection(cvsTruth2d, sd.truthSlice, sd.terrain, sd.vmax, hoverCell, false, cellM, null, polyTruth);
      else drawPlaceholder(cvsTruth2d, "No 2D profile slice available");
    }
    if (cvsPred2d) {
      if (sd.predSlice.length) drawVoxelSection(cvsPred2d, sd.predSlice, sd.terrain, sd.vmax, hoverCell, false, cellM, sd.truthSlice, polyPred);
      else drawPlaceholder(cvsPred2d, "No predicted 2D profile slice");
    }
    if (chkShowDiff && chkShowDiff.checked) {
      const meta = getMeta() || {};
      const vMeta = window.VOL3D_META;
      const vs = (vMeta && Array.isArray(vMeta.samples) && vMeta.samples[currentSampleIndex]) || null;
      const epCur = entry.epoch != null ? entry.epoch : (currentIndex + 1);
      const ep3dKey = sd.from3d ? sd.ep3dKey : resolveVol3dEpoch(epCur);
      const ep3d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey]) || null;
      const nx = (vMeta && vMeta.nx) || meta.nx || 64;
      const ny = (vMeta && vMeta.ny) || meta.ny || 64;
      renderField2DCanvas(vs, ep3d, ep3dKey, currentSampleIndex, nx, ny, cellM, { axis: sd.axis || 'ew', sliceIdx: sd.sliceIdx }, hoverCell ? hoverCell.ix : null);
    }
  }

  function renderCurrentVoxelData() {
    const meta = getMeta();
    const sm = getActiveSampleMeta();
    const epochs = getEpochs();
    if (!meta || !epochs.length || currentIndex < 0 || !epochs[currentIndex]) return;
    const entry = epochs[currentIndex];

    if (getLayoutCapacity() > 1) {
      updateFieldScaleBadge(null);
      renderOverviewGrid(meta, entry);
      return;
    }

    if (is3dMode()) {
      const vMeta = window.VOL3D_META;
      const ep = entry.epoch != null ? entry.epoch : (currentIndex + 1);
      const ep3dKey = resolveVol3dEpoch(ep);
      const ep3d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey]) || null;
      const nx = (vMeta && vMeta.nx) || meta.nx || 64;
      const ny = (vMeta && vMeta.ny) || meta.ny || 64;
      const nz = (vMeta && vMeta.nz) || meta.nz || 32;
      const vs = (vMeta && Array.isArray(vMeta.samples) && vMeta.samples[currentSampleIndex]) || null;
      const vmaxT = (vs && vs.vmax) || (sm && sm.vmax) || 0.6;
      const st3d = getSampleSlice2dState(currentSampleIndex);
      const sliceAxisStr = (st3d && st3d.axis === 'sn') ? 'sn' : 'ew';
      const sliceAxisInt = sliceAxisStr === 'sn' ? 1 : 0;
      const sliceIdx3d = st3d
        ? (sliceAxisStr === 'sn' ? st3d.sn : st3d.ew)
        : ((vs && vs.iy != null) ? vs.iy : ((sm && sm.iy != null) ? sm.iy : 30));

      const tBytes = (vs && vs.truth_b64) ? decodeVol3dRleCached(`truth:${currentSampleIndex}`, vs.truth_b64, nx, ny, nz) : null;
      const terrData = (vs && vs.terrain_b64) ? decodeTerrainU16ToF32Cached(currentSampleIndex, vs.terrain_b64, nx, ny) : null;
      const pB64 = (ep3d && Array.isArray(ep3d.pred_b64)) ? ep3d.pred_b64[currentSampleIndex] : null;
      const vmaxP = (ep3d && Array.isArray(ep3d.vmax_preds) && ep3d.vmax_preds[currentSampleIndex]) || vmaxT;
      const pBytes = pB64 ? decodeVol3dRleCached(`pred:${ep3dKey}:${currentSampleIndex}`, pB64, nx, ny, nz) : null;
      const truthSurf = (vol3dOpts.truthReliefMode === 'field')
        ? getSampleFieldSurface(vs, ep3d, ep3dKey, currentSampleIndex, nx, ny, 'obs')
        : null;
      const predSurf = getSampleFieldSurface(vs, ep3d, ep3dKey, currentSampleIndex, nx, ny, vol3dOpts.predReliefMode || 'inv');
      const diffSurf = getSampleFieldSurface(vs, ep3d, ep3dKey, currentSampleIndex, nx, ny, 'diff');

      updatePredEpochBadge(ep, ep3dKey, Boolean(pBytes));
      updateVol3dStatusPill(ep, ep3dKey, Boolean(pBytes));
      updateFieldScaleBadge(predSurf, truthSurf);

      if (tBytes) {
        drawVolume3D(cvsTruth, tBytes, null, terrData, nx, ny, nz, vmaxT, vmaxT, vmaxT, sliceIdx3d, false, 112, true, truthSurf, sliceAxisInt);
      } else {
        drawPlaceholder(cvsTruth, "No 3D truth volume loaded (vol3d_meta.js)");
      }

      if (pBytes) {
        const usePredDiff = (vol3dOpts.predVolMode === 'diff' && Boolean(tBytes));
        const showDiffPanel = Boolean(chkShowDiff && chkShowDiff.checked && tBytes);
        const diffRange = (usePredDiff || showDiffPanel)
          ? computeVolDiffRangeCached(`vdiff:${ep3dKey}:${currentSampleIndex}`, pBytes, tBytes, vmaxP, vmaxT)
          : null;
        updateDiffVolBar(diffRange, showDiffPanel);
        if (usePredDiff && diffRange) {
          drawVolume3D(cvsPred, pBytes, tBytes, terrData, nx, ny, nz, vmaxP, vmaxT, diffRange.vmax, sliceIdx3d, 2, 112, true, predSurf, sliceAxisInt);
        } else {
          drawVolume3D(cvsPred, pBytes, null, terrData, nx, ny, nz, vmaxP, vmaxP, vmaxT, sliceIdx3d, false, 112, true, predSurf, sliceAxisInt);
        }
        if (showDiffPanel && diffRange) {
          drawVolume3D(cvsDiff, pBytes, tBytes, terrData, nx, ny, nz, vmaxP, vmaxT, diffRange.vmax, sliceIdx3d, 2, 112, true, diffSurf, sliceAxisInt);
        }
      } else {
        updateDiffVolBar(null);
        const msg3d = !vMeta
          ? "No 3D volume sidecars (vol3d_meta.js) found for this run"
          : `No 3D snapshot recorded for Epoch ${ep}`;
        drawPlaceholder(cvsPred, msg3d);
        if (chkShowDiff.checked) drawPlaceholder(cvsDiff, msg3d);
      }
      if (renderMode === '2d3d' && !isDragging3d) {
        renderLinked2dProfileCanvases(entry);
      } else if (chkShowDiff && chkShowDiff.checked) {
        const cellM3d = (vMeta && vMeta.cell) || meta.cell || 50.0;
        renderField2DCanvas(vs, ep3d, ep3dKey, currentSampleIndex, nx, ny, cellM3d, { axis: sliceAxisStr, sliceIdx: sliceIdx3d }, hoverCell ? hoverCell.ix : null);
      }
      return;
    }

    const epCur = entry.epoch != null ? entry.epoch : (currentIndex + 1);
    updateFieldScaleBadge(null);
    updateDiffVolBar(null);
    const sd = getSample2DSliceData(currentSampleIndex, entry);
    updatePredEpochBadge(epCur, sd.from3d ? sd.ep3dKey : null, sd.from3d ? sd.hasPred3d : true);
    updateVol3dStatusPill(epCur, sd.from3d ? sd.ep3dKey : null, sd.from3d ? sd.hasPred3d : true);
    const vmax = sd.vmax;
    const terrain = sd.terrain;
    const truthSlice = sd.truthSlice;
    const predSlice = sd.predSlice;
    const cellM = sd.cell || 50.0;

    const polyTruth2d = buildPoly2dOpts(entry, currentSampleIndex, sd, false);
    const polyPred2d = buildPoly2dOpts(entry, currentSampleIndex, sd, true);
    if (truthSlice.length) {
      drawVoxelSection(cvsTruth, truthSlice, terrain, vmax, hoverCell, false, cellM, null, polyTruth2d);
    } else {
      drawPlaceholder(cvsTruth, "No ground truth cross-section available");
    }

    if (predSlice.length) {
      drawVoxelSection(cvsPred, predSlice, terrain, vmax, hoverCell, false, cellM, truthSlice, polyPred2d);
      if (chkShowDiff.checked && truthSlice.length) {
        const diffSlice = [];
        let mn = 0.0, mx = 0.0;
        for (let iz = 0; iz < truthSlice.length; ++iz) {
          const row = [];
          for (let ix = 0; ix < truthSlice[0].length; ++ix) {
            const d = (predSlice[iz] ? predSlice[iz][ix] : 0) - truthSlice[iz][ix];
            row.push(d);
            if (d < mn) mn = d;
            if (d > mx) mx = d;
          }
          diffSlice.push(row);
        }
        const diffRange = (sd.from3d && sd.diffRange)
          ? sd.diffRange
          : { min: mn, max: mx, vmax: Math.max(0.05, Math.abs(mn), Math.abs(mx)) };
        drawVoxelSection(cvsDiff, diffSlice, terrain, diffRange.vmax, hoverCell, true, cellM);
        updateDiffVolBar(diffRange, true);
      }
    } else {
      const msg = (currentSampleIndex > 0)
        ? `No multi-sample predictions recorded for Sample #${currentSampleIndex} in Epoch ${epCur}`
        : `No slice recorded for Epoch ${epCur} (slices recorded from Epoch 61)`;
      drawPlaceholder(cvsPred, msg);
      if (chkShowDiff.checked) {
        drawPlaceholder(cvsDiff, `No slice data for Epoch ${epCur}`);
      }
    }
    if (chkShowDiff && chkShowDiff.checked) {
      const vMeta2d = window.VOL3D_META;
      const vs2d = (vMeta2d && Array.isArray(vMeta2d.samples) && vMeta2d.samples[currentSampleIndex]) || null;
      const ep3dKey2d = sd.from3d ? sd.ep3dKey : resolveVol3dEpoch(epCur);
      const ep3d2d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey2d]) || null;
      const nx2d = (vMeta2d && vMeta2d.nx) || meta.nx || 64;
      const ny2d = (vMeta2d && vMeta2d.ny) || meta.ny || 64;
      renderField2DCanvas(
        vs2d,
        ep3d2d,
        ep3dKey2d,
        currentSampleIndex,
        nx2d,
        ny2d,
        cellM,
        { axis: sd.axis || 'ew', sliceIdx: sd.sliceIdx },
        hoverCell ? hoverCell.ix : null
      );
    }
  }

  function renderOverviewGrid(meta, entry) {
    if (!overviewGrid) return;
    const samples = (meta && meta.samples && meta.samples.length) ? meta.samples : [meta];
    const pageSize = getLayoutCapacity();
    const maxStart = Math.max(0, samples.length - pageSize);
    const start = Math.max(0, Math.min(gridStartIndex, maxStart));
    const end = Math.min(samples.length, start + pageSize);
    const m3d = is3dMode();
    const isLinked2d3d = (renderMode === '2d3d');
    const showSliceCtrl = hasVol3dSamples() && (m3d || IS_DEMO_MODE || slice2dSource === '3d');
    const rangeKey = `${start}:${end}:${layoutRows}x${layoutCols}:${renderMode}:${showSliceCtrl ? 1 : 0}:${samples.length}`;
    const miniW = layoutCols <= 2 ? 420 : 320;
    const miniH = m3d ? Math.round(miniW * 10 / 16) : Math.round(miniW / 2);
    const miniH2d = Math.round(miniW / 2);

    // Build or reuse mini card elements for the visible range
    if (overviewGrid.dataset.rangeKey !== rangeKey) {
      overviewGrid.innerHTML = '';
      overviewGrid.dataset.rangeKey = rangeKey;
      for (let i = start; i < end; ++i) {
        const s = samples[i];
        const card = document.createElement('div');
        card.className = 'sample-card-item' + (i === currentSampleIndex ? ' selected' : '');
        card.dataset.index = i;
        const cardTitle = escapeHtml(s.tag ? `#${i} \u00b7 ${s.tag}` : `Sample #${i}`);
        const cardSliceHtml = showSliceCtrl
          ? `<span style="display:inline-flex;align-items:center;gap:3px;flex-shrink:0;" onclick="event.stopPropagation();">
               <button type="button" class="vol3d-btn" id="cardAxis_${i}" style="padding:0 4px;font-size:0.60rem;line-height:1.35;" title="Toggle E-W / S-N profile for Sample #${i}">E-W</button>
               <input type="range" id="cardSlice_${i}" min="0" max="63" value="32" aria-label="Profile slice index for Sample ${i}" style="width:52px;height:12px;margin:0;cursor:pointer;" title="Sweep 2D/3D profile for Sample #${i}">
               <span class="tag-pill" id="cardY_${i}">Y=-- km</span>
             </span>`
          : `<span class="tag-pill" id="cardY_${i}">Y=-- km</span>`;
        const linked2dPairHtml = isLinked2d3d
          ? `<div class="sample-subpair" style="margin-top:2px;">
               <div class="sample-subcol">
                 <span class="sample-subcol-title">Truth 2D Profile</span>
                 <canvas class="sample-mini-canvas sample-mini-canvas-2d" id="miniTruth2d_${i}" width="${miniW}" height="${miniH2d}"></canvas>
               </div>
               <div class="sample-subcol">
                 <span class="sample-subcol-title">Pred 2D Profile</span>
                 <canvas class="sample-mini-canvas sample-mini-canvas-2d" id="miniPred2d_${i}" width="${miniW}" height="${miniH2d}"></canvas>
               </div>
             </div>`
          : '';
        card.innerHTML = `
          <div class="sample-card-header">
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${cardTitle}</span>
            ${cardSliceHtml}
          </div>
          <div class="sample-subpair">
            <div class="sample-subcol">
              <span class="sample-subcol-title">${isLinked2d3d ? 'Truth 3D' : 'Truth'}</span>
              <canvas class="sample-mini-canvas" id="miniTruth_${i}" width="${miniW}" height="${miniH}"></canvas>
            </div>
            <div class="sample-subcol">
              <span class="sample-subcol-title">${isLinked2d3d ? 'Predicted 3D' : 'Predicted'}</span>
              <canvas class="sample-mini-canvas" id="miniPred_${i}" width="${miniW}" height="${miniH}"></canvas>
            </div>
          </div>
          ${linked2dPairHtml}
        `;
        card.addEventListener('click', () => {
          if (performance.now() < suppressCardClickUntil) return;
          currentSampleIndex = i;
          if (sampleSelect) sampleSelect.value = String(i);
          updateMetaDisplay();
          renderProfileCanvas();
          overviewGrid.querySelectorAll('.sample-card-item').forEach(c => {
            c.classList.toggle('selected', Number(c.dataset.index) === i);
          });
        });
        overviewGrid.appendChild(card);
        if (m3d) {
          bind3dPointerEvents(document.getElementById(`miniTruth_${i}`));
          bind3dPointerEvents(document.getElementById(`miniPred_${i}`));
        }
        if (showSliceCtrl) {
          const btnAx = document.getElementById(`cardAxis_${i}`);
          const slC = document.getElementById(`cardSlice_${i}`);
          if (btnAx) {
            btnAx.addEventListener('click', (ev) => {
              ev.stopPropagation();
              currentSampleIndex = i;
              if (sampleSelect) sampleSelect.value = String(i);
              const st = getSampleSlice2dState(i);
              setSampleSlice2dAxis(i, st.axis === 'sn' ? 'ew' : 'sn');
            });
          }
          if (slC) {
            slC.addEventListener('input', (ev) => {
              ev.stopPropagation();
              currentSampleIndex = i;
              if (sampleSelect) sampleSelect.value = String(i);
              setSampleSlice2dIndex(i, parseInt(slC.value, 10) || 0);
            });
          }
          const wheelTargets = m3d
            ? (isLinked2d3d ? [document.getElementById(`miniTruth2d_${i}`), document.getElementById(`miniPred2d_${i}`)] : [])
            : [document.getElementById(`miniTruth_${i}`), document.getElementById(`miniPred_${i}`)];
          wheelTargets.forEach(mc => {
            if (!mc) return;
            mc.addEventListener('wheel', (ev) => {
              ev.preventDefault();
              ev.stopPropagation();
              currentSampleIndex = i;
              if (sampleSelect) sampleSelect.value = String(i);
              stepSampleSlice2d(i, ev.deltaY > 0 ? 1 : -1);
            }, { passive: false });
          });
        }
      }
    } else {
      overviewGrid.querySelectorAll('.sample-card-item').forEach(c => {
        c.classList.toggle('selected', Number(c.dataset.index) === currentSampleIndex);
      });
    }

    if (m3d) {
      const vMeta = window.VOL3D_META;
      const ep = entry.epoch != null ? entry.epoch : (currentIndex + 1);
      const ep3dKey = resolveVol3dEpoch(ep);
      const ep3d = (window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3dKey]) || null;
      const nx = (vMeta && vMeta.nx) || meta.nx || 64;
      const ny = (vMeta && vMeta.ny) || meta.ny || 64;
      const nz = (vMeta && vMeta.nz) || meta.nz || 32;
      const cellM = (vMeta && vMeta.cell) || meta.cell || 50.0;
      const baseStepsMini = pageSize >= 12 ? 64 : (pageSize >= 6 ? 76 : 92);
      const stepsMini = isDragging3d ? Math.min(48, baseStepsMini) : baseStepsMini;
      let anyPred = false;
      for (let i = start; i < end; ++i) {
        const s = samples[i];
        const stI = getSampleSlice2dState(i);
        const axStr = (stI && stI.axis === 'sn') ? 'sn' : 'ew';
        const axInt = axStr === 'sn' ? 1 : 0;
        const slIdx = stI ? (axStr === 'sn' ? stI.sn : stI.ew) : ((s.iy != null) ? s.iy : 30);
        const maxSl = (axStr === 'sn' ? nx : ny) - 1;
        const kmStr = ((slIdx + 0.5) * cellM / 1000.0).toFixed(2);
        if (!isDragging3d) {
          const yTag = document.getElementById(`cardY_${i}`);
          if (yTag) yTag.textContent = `${axStr === 'sn' ? 'X' : 'Y'}=${kmStr}km`;
          const btnAx = document.getElementById(`cardAxis_${i}`);
          if (btnAx) {
            btnAx.textContent = axStr === 'sn' ? 'S-N' : 'E-W';
            btnAx.classList.toggle('active', axStr === 'sn');
          }
          const slC = document.getElementById(`cardSlice_${i}`);
          if (slC) {
            slC.max = Math.max(0, maxSl);
            slC.value = slIdx;
          }
        }
        const cvsT = document.getElementById(`miniTruth_${i}`);
        const cvsP = document.getElementById(`miniPred_${i}`);
        const vs = (vMeta && Array.isArray(vMeta.samples) && vMeta.samples[i]) || null;
        const vmaxT = (vs && vs.vmax) || s.vmax || 0.6;
        const tBytes = (vs && vs.truth_b64) ? decodeVol3dRleCached(`truth:${i}`, vs.truth_b64, nx, ny, nz) : null;
        const terrData = (vs && vs.terrain_b64) ? decodeTerrainU16ToF32Cached(i, vs.terrain_b64, nx, ny) : null;
        const pB64 = (ep3d && Array.isArray(ep3d.pred_b64)) ? ep3d.pred_b64[i] : null;
        const vmaxP = (ep3d && Array.isArray(ep3d.vmax_preds) && ep3d.vmax_preds[i]) || vmaxT;
        const pBytes = pB64 ? decodeVol3dRleCached(`pred:${ep3dKey}:${i}`, pB64, nx, ny, nz) : null;
        const truthSurf = (vol3dOpts.truthReliefMode === 'field')
          ? getSampleFieldSurface(vs, ep3d, ep3dKey, i, nx, ny, 'obs')
          : null;
        const predSurf = getSampleFieldSurface(vs, ep3d, ep3dKey, i, nx, ny, vol3dOpts.predReliefMode || 'inv');
        if (i === currentSampleIndex) updateFieldScaleBadge(predSurf, truthSurf);
        if (pBytes) anyPred = true;

        if (cvsT) {
          if (tBytes) drawVolume3D(cvsT, tBytes, null, terrData, nx, ny, nz, vmaxT, vmaxT, vmaxT, slIdx, false, stepsMini, false, truthSurf, axInt);
          else drawPlaceholder(cvsT, "No 3D");
        }
        if (cvsP) {
          if (pBytes) {
            const usePredDiff = (vol3dOpts.predVolMode === 'diff' && Boolean(tBytes));
            const diffRange = usePredDiff
              ? computeVolDiffRangeCached(`vdiff:${ep3dKey}:${i}`, pBytes, tBytes, vmaxP, vmaxT)
              : null;
            if (i === currentSampleIndex) updateDiffVolBar(diffRange);
            if (usePredDiff && diffRange) {
              drawVolume3D(cvsP, pBytes, tBytes, terrData, nx, ny, nz, vmaxP, vmaxT, diffRange.vmax, slIdx, 2, stepsMini, false, predSurf, axInt);
            } else {
              drawVolume3D(cvsP, pBytes, null, terrData, nx, ny, nz, vmaxP, vmaxP, vmaxT, slIdx, false, stepsMini, false, predSurf, axInt);
            }
          } else {
            if (i === currentSampleIndex) updateDiffVolBar(null);
            drawPlaceholder(cvsP, "No 3D");
          }
        }
        if (isLinked2d3d && !isDragging3d) {
          const sd2 = getSample2DSliceData(i, entry);
          const cvsT2 = document.getElementById(`miniTruth2d_${i}`);
          const cvsP2 = document.getElementById(`miniPred2d_${i}`);
          if (cvsT2) {
            if (sd2.truthSlice.length) drawVoxelSection(cvsT2, sd2.truthSlice, sd2.terrain, sd2.vmax, null, false, sd2.cell || cellM);
            else drawPlaceholder(cvsT2, "No 2D");
          }
          if (cvsP2) {
            if (sd2.predSlice.length) drawVoxelSection(cvsP2, sd2.predSlice, sd2.terrain, sd2.vmax, null, false, sd2.cell || cellM, sd2.truthSlice);
            else drawPlaceholder(cvsP2, "No pred");
          }
        }
      }
      if (vol3dOpts.predVolMode !== 'diff') updateDiffVolBar(null);
      updatePredEpochBadge(ep, ep3dKey, anyPred);
      updateVol3dStatusPill(ep, ep3dKey, anyPred);
      return;
    }

    const epCur = entry.epoch != null ? entry.epoch : (currentIndex + 1);
    const ep3d2d = (IS_DEMO_MODE || slice2dSource === '3d') ? resolveVol3dEpoch(epCur) : null;
    const has3d2d = ep3d2d != null && Boolean(window.VOL3D_EPOCHS && window.VOL3D_EPOCHS[ep3d2d]);
    updatePredEpochBadge(epCur, ep3d2d, ep3d2d != null ? has3d2d : true);
    updateVol3dStatusPill(epCur, ep3d2d, ep3d2d != null ? has3d2d : true);
    updateFieldScaleBadge(null);
    updateDiffVolBar(null);
    // Paint each visible sample's truth and predicted cross-sections
    for (let i = start; i < end; ++i) {
      const sd = getSample2DSliceData(i, entry);
      const yTag = document.getElementById(`cardY_${i}`);
      if (yTag) yTag.textContent = sd.shortCoord;
      const btnAx = document.getElementById(`cardAxis_${i}`);
      if (btnAx) {
        btnAx.textContent = sd.axis === 'sn' ? 'S-N' : 'E-W';
        btnAx.classList.toggle('active', sd.axis === 'sn');
      }
      const slC = document.getElementById(`cardSlice_${i}`);
      if (slC) {
        slC.max = Math.max(0, sd.nHoriz - 1);
        slC.value = sd.sliceIdx;
      }

      const cvsT = document.getElementById(`miniTruth_${i}`);
      const cvsP = document.getElementById(`miniPred_${i}`);
      const vmax = sd.vmax;
      const terrain = sd.terrain;
      const tSlice = sd.truthSlice;
      const pSlice = sd.predSlice;
      const cellM = sd.cell || 50.0;

      if (cvsT && tSlice.length) {
        drawVoxelSection(cvsT, tSlice, terrain, vmax, null, false, cellM);
      }
      if (cvsP) {
        if (pSlice.length) {
          drawVoxelSection(cvsP, pSlice, terrain, vmax, null, false, cellM, tSlice);
        } else {
          drawPlaceholder(cvsP, "No pred");
        }
      }
    }
  }

  function slicePolyMeshPlane(body, faces, axis, planeM) {
    // Returns array of segments [u0, z0, u1, z1] where triangle intersects plane (exact analytical cross-section)
    const verts = body && body.verts;
    if (!verts || verts.length < 9 || !faces || faces.length < 3) return [];
    const isSN = (axis === 'sn' || axis === 1);
    const cIdx = isSN ? 0 : 1; // constant plane axis: x for S-N, y for E-W
    const uIdx = isSN ? 1 : 0; // horizontal profile axis: y for S-N, x for E-W
    const segs = [];
    const eps = 1e-4;
    const nF = Math.floor(faces.length / 3);
    for (let fi = 0; fi < nF; ++fi) {
      const i0 = faces[fi * 3] * 3;
      const i1 = faces[fi * 3 + 1] * 3;
      const i2 = faces[fi * 3 + 2] * 3;
      let d0 = verts[i0 + cIdx] - planeM;
      let d1 = verts[i1 + cIdx] - planeM;
      let d2 = verts[i2 + cIdx] - planeM;
      if (Math.abs(d0) < eps) d0 = (d0 >= 0 ? eps : -eps);
      if (Math.abs(d1) < eps) d1 = (d1 >= 0 ? eps : -eps);
      if (Math.abs(d2) < eps) d2 = (d2 >= 0 ? eps : -eps);
      const s0 = d0 > 0, s1 = d1 > 0, s2 = d2 > 0;
      if (s0 === s1 && s1 === s2) continue;
      const pts = [];
      if (s0 !== s1) {
        const t = d0 / (d0 - d1);
        pts.push(verts[i0 + uIdx] + t * (verts[i1 + uIdx] - verts[i0 + uIdx]), verts[i0 + 2] + t * (verts[i1 + 2] - verts[i0 + 2]));
      }
      if (s1 !== s2) {
        const t = d1 / (d1 - d2);
        pts.push(verts[i1 + uIdx] + t * (verts[i2 + uIdx] - verts[i1 + uIdx]), verts[i1 + 2] + t * (verts[i2 + 2] - verts[i1 + 2]));
      }
      if (s2 !== s0) {
        const t = d2 / (d2 - d0);
        pts.push(verts[i2 + uIdx] + t * (verts[i0 + uIdx] - verts[i2 + uIdx]), verts[i2 + 2] + t * (verts[i0 + 2] - verts[i2 + 2]));
      }
      if (pts.length >= 4) segs.push([pts[0], pts[1], pts[2], pts[3]]);
    }
    return segs;
  }

  function chainSegmentsToLoops(segs, tolM) {
    if (!segs.length) return { loops: [], open: [] };
    const used = new Uint8Array(segs.length);
    const loops = [];
    const open = [];
    const near = (ax, ay, bx, by) => Math.hypot(ax - bx, ay - by) <= tolM;
    for (let s = 0; s < segs.length; ++s) {
      if (used[s]) continue;
      used[s] = 1;
      const poly = [[segs[s][0], segs[s][1]], [segs[s][2], segs[s][3]]];
      let closed = false;
      for (let guard = 0; guard < segs.length + 2; ++guard) {
        const tail = poly[poly.length - 1];
        const head = poly[0];
        if (poly.length >= 3 && near(tail[0], tail[1], head[0], head[1])) { closed = true; break; }
        let found = -1, flip = false;
        for (let j = 0; j < segs.length; ++j) {
          if (used[j]) continue;
          const sg = segs[j];
          if (near(tail[0], tail[1], sg[0], sg[1])) { found = j; flip = false; break; }
          if (near(tail[0], tail[1], sg[2], sg[3])) { found = j; flip = true; break; }
        }
        if (found < 0) break;
        used[found] = 1;
        const sg = segs[found];
        poly.push(flip ? [sg[0], sg[1]] : [sg[2], sg[3]]);
      }
      if (closed && poly.length >= 3) loops.push(poly);
      else open.push(poly);
    }
    return { loops, open };
  }

  function drawExactPolySlice(ctx, cw, ch, bodies, faces, domain, axis, sliceIdx, cellM, totalDepth, vmax, opts) {
    if (!Array.isArray(bodies) || !bodies.length || !Array.isArray(faces) || faces.length < 3) return;
    const isSN = (axis === 'sn' || axis === 1);
    const domainU = isSN ? (domain[1] || 3200.0) : (domain[0] || 3200.0);
    const planeM = (sliceIdx + 0.5) * cellM;
    const dark = isDarkTheme();
    const sorted = bodies.slice().sort((a, b) => (Number(b.vol) || 0) - (Number(a.vol) || 0)); // outer host first, nested core on top

    const px = (u) => (u / Math.max(1.0, domainU)) * cw;
    const py = (z) => (z / Math.max(1.0, totalDepth)) * ch;

    for (const body of sorted) {
      const segs = slicePolyMeshPlane(body, faces, axis, planeM);
      if (!segs.length) continue;
      const rho = Number(body.rho) || 0.0;
      const { loops, open } = chainSegmentsToLoops(segs, 0.75);

      ctx.save();
      if (opts && opts.isGtContour) {
        const fg = (rho >= 0)
          ? (dark ? 'rgba(255, 214, 61, 0.96)' : 'rgba(217, 31, 117, 0.96)')
          : (dark ? 'rgba(46, 242, 224, 0.96)' : 'rgba(0, 143, 158, 0.96)');
        ctx.beginPath();
        for (const sg of segs) { ctx.moveTo(px(sg[0]), py(sg[1])); ctx.lineTo(px(sg[2]), py(sg[3])); }
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = dark ? 'rgba(0,0,0,0.80)' : 'rgba(255,255,255,0.90)';
        ctx.lineWidth = 3.4;
        ctx.setLineDash([]);
        ctx.stroke();
        ctx.strokeStyle = fg;
        ctx.lineWidth = 2.0;
        ctx.setLineDash([6, 3]);
        ctx.stroke();
      } else {
        const fillCol = (colormapMode === 'lithology') ? getLithologyColor(rho) : getCoolwarmColor(rho, vmax);
        const fillAlpha = (opts && opts.fillAlpha != null) ? opts.fillAlpha : 0.88;
        if (fillAlpha > 0 && loops.length) {
          ctx.beginPath();
          for (const lp of loops) {
            ctx.moveTo(px(lp[0][0]), py(lp[0][1]));
            for (let i = 1; i < lp.length; ++i) ctx.lineTo(px(lp[i][0]), py(lp[i][1]));
            ctx.closePath();
          }
          ctx.globalAlpha = fillAlpha;
          ctx.fillStyle = fillCol;
          ctx.fill('evenodd');
          ctx.globalAlpha = 1.0;
        }
        ctx.beginPath();
        for (const lp of loops) {
          ctx.moveTo(px(lp[0][0]), py(lp[0][1]));
          for (let i = 1; i < lp.length; ++i) ctx.lineTo(px(lp[i][0]), py(lp[i][1]));
          ctx.closePath();
        }
        for (const op of open) {
          if (op.length < 2) continue;
          ctx.moveTo(px(op[0][0]), py(op[0][1]));
          for (let i = 1; i < op.length; ++i) ctx.lineTo(px(op[i][0]), py(op[i][1]));
        }
        ctx.lineJoin = 'round';
        ctx.strokeStyle = dark ? 'rgba(241,245,249,0.88)' : 'rgba(15,23,42,0.82)';
        ctx.lineWidth = (opts && opts.strokeWidth) || 1.6;
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function drawVoxelSection(canvas, matrix, terrain, vmax, hCell, isDiff, cellMParam, gtOverlayMatrix, polyOpts) {
    const pal = getThemePalette();
    const ctx = canvas.getContext('2d');
    const cw = canvas.width, ch = canvas.height;
    const nz = matrix.length, nx = matrix[0].length;
    const cellW = cw / nx, cellH = ch / nz;
    const meta = getMeta();
    const cellM = cellMParam || (meta && meta.cell) || 50.0;
    const totalDepth = nz * cellM;

    ctx.clearRect(0, 0, cw, ch);

    const hasPolySolid = Boolean(polyOpts && polyOpts.solidOnly && !isDiff && Array.isArray(polyOpts.faces));
    if (hasPolySolid) {
      // Clean analytical background (no stair-stepped voxels in Polyhedra mode)
      ctx.fillStyle = isDarkTheme() ? '#111827' : '#f8fafc';
      ctx.fillRect(0, 0, cw, ch);
      ctx.strokeStyle = isDarkTheme() ? 'rgba(148,163,184,0.12)' : 'rgba(100,116,139,0.14)';
      ctx.lineWidth = 1.0;
      for (let g = 1; g < 4; ++g) {
        const y = (g / 4) * ch;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cw, y); ctx.stroke();
      }
      drawExactPolySlice(ctx, cw, ch, polyOpts.bodies, polyOpts.faces, polyOpts.domain, polyOpts.axis, polyOpts.sliceIdx, cellM, totalDepth, vmax, { fillAlpha: 0.90, strokeWidth: 1.7 });
    } else {
      // 1. Draw raw numerical voxel cells
      const useLitho = (colormapMode === 'lithology' && !isDiff);
      for (let iz = 0; iz < nz; ++iz) {
        for (let ix = 0; ix < nx; ++ix) {
          const v = matrix[iz][ix];
          ctx.fillStyle = isDiff
            ? getDiffVolColor(v, vmax)
            : (useLitho ? getLithologyColor(v) : getCoolwarmColor(v, vmax));
          ctx.fillRect(ix * cellW, iz * cellH, cellW + 0.5, cellH + 0.5);
        }
      }
      // Optional crisp analytical polygon outline overlay in Voxel mode
      if (polyOpts && !isDiff && Array.isArray(polyOpts.bodies) && Array.isArray(polyOpts.faces)) {
        drawExactPolySlice(ctx, cw, ch, polyOpts.bodies, polyOpts.faces, polyOpts.domain, polyOpts.axis, polyOpts.sliceIdx, cellM, totalDepth, vmax, { fillAlpha: 0.0, strokeWidth: 1.4 });
      }
    }

    // 2. Air above terrain relief (shaded overlay, edge-aligned across [0, cw])
    if (terrain && terrain.length >= nx) {
      const ty0 = ((terrain[0] || 0.0) / totalDepth) * ch;
      const tyLast = ((terrain[nx - 1] || 0.0) / totalDepth) * ch;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(0, ty0);
      for (let ix = 0; ix < nx; ++ix) {
        const tDepth = terrain[ix] || 0.0;
        const ty = (tDepth / totalDepth) * ch;
        ctx.lineTo((ix + 0.5) * cellW, ty);
      }
      ctx.lineTo(cw, tyLast);
      ctx.lineTo(cw, 0);
      ctx.closePath();
      ctx.fillStyle = pal.airFill;
      ctx.fill();

      // Terrain surface line
      ctx.beginPath();
      ctx.moveTo(0, ty0);
      for (let ix = 0; ix < nx; ++ix) {
        const tDepth = terrain[ix] || 0.0;
        const ty = (tDepth / totalDepth) * ch;
        ctx.lineTo((ix + 0.5) * cellW, ty);
      }
      ctx.lineTo(cw, tyLast);
      ctx.strokeStyle = pal.terrainLine;
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }

    // 2b. Ground-Truth contour overlay: use EXACT analytical polyhedron-plane intersection when
    // available (p-class), otherwise fall back to voxel boundary contour (v-class).
    if (polyOpts && !isDiff && Array.isArray(polyOpts.gtContourBodies) && Array.isArray(polyOpts.faces)) {
      drawExactPolySlice(ctx, cw, ch, polyOpts.gtContourBodies, polyOpts.faces, polyOpts.domain, polyOpts.axis, polyOpts.sliceIdx, cellM, totalDepth, vmax, { isGtContour: true });
    } else if (gtOverlayMatrix && gtOverlayMatrix.length === nz && gtOverlayMatrix[0] && gtOverlayMatrix[0].length === nx) {
      const dark = isDarkTheme();
      const gtThresh = Math.max(0.05, 0.08 * (vmax || 1.0));
      const gtSign = (iz, ix) => {
        if (iz < 0 || iz >= nz || ix < 0 || ix >= nx) return 0;
        const val = gtOverlayMatrix[iz][ix];
        if (val >= gtThresh) return 1;
        if (val <= -gtThresh) return -1;
        return 0;
      };
      const posPath = [];
      const negPath = [];
      for (let iz = 0; iz < nz; ++iz) {
        const y0 = iz * cellH, y1 = (iz + 1) * cellH;
        for (let ix = 0; ix < nx; ++ix) {
          const s = gtSign(iz, ix);
          if (s === 0) continue;
          const x0 = ix * cellW, x1 = (ix + 1) * cellW;
          const dst = s > 0 ? posPath : negPath;
          if (gtSign(iz, ix - 1) !== s) dst.push(x0, y0, x0, y1);
          if (gtSign(iz, ix + 1) !== s) dst.push(x1, y0, x1, y1);
          if (gtSign(iz - 1, ix) !== s) dst.push(x0, y0, x1, y0);
          if (gtSign(iz + 1, ix) !== s) dst.push(x0, y1, x1, y1);
        }
      }
      const strokeEdges = (segs, fgColor) => {
        if (!segs.length) return;
        ctx.save();
        ctx.lineCap = 'square';
        ctx.beginPath();
        for (let i = 0; i < segs.length; i += 4) {
          ctx.moveTo(segs[i], segs[i + 1]);
          ctx.lineTo(segs[i + 2], segs[i + 3]);
        }
        // High-contrast backing halo so contour stays crisp over any colormap
        ctx.strokeStyle = dark ? 'rgba(0,0,0,0.78)' : 'rgba(255,255,255,0.88)';
        ctx.lineWidth = 3.2;
        ctx.setLineDash([]);
        ctx.stroke();
        ctx.strokeStyle = fgColor;
        ctx.lineWidth = 1.8;
        ctx.setLineDash([5, 3]);
        ctx.stroke();
        ctx.restore();
      };
      strokeEdges(posPath, dark ? 'rgba(255, 214, 61, 0.96)' : 'rgba(217, 31, 117, 0.96)');
      strokeEdges(negPath, dark ? 'rgba(46, 242, 224, 0.96)' : 'rgba(0, 143, 158, 0.96)');
    }

    // 3. Grid line indicators & depth marks
    ctx.strokeStyle = pal.voxelBorder;
    ctx.lineWidth = 1.0;
    ctx.strokeRect(0, 0, cw, ch);

    // 4. Hover crosshair & cell highlight
    if (hCell) {
      const { ix, iz } = hCell;
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ix * cellW, iz * cellH, cellW, cellH);

      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo((ix + 0.5) * cellW, 0);
      ctx.lineTo((ix + 0.5) * cellW, ch);
      ctx.moveTo(0, (iz + 0.5) * cellH);
      ctx.lineTo(cw, (iz + 0.5) * cellH);
      ctx.strokeStyle = pal.accent;
      ctx.globalAlpha = 0.6;
      ctx.stroke();
      ctx.globalAlpha = 1.0;
      ctx.setLineDash([]);
    }
  }

  function renderProfileCanvas() {
    const pal = getThemePalette();
    const meta = getMeta();
    const sm = getActiveSampleMeta();
    const epochs = getEpochs();
    const entry = (currentIndex >= 0 && epochs[currentIndex]) ? epochs[currentIndex] : null;
    const sd = (renderMode === '2d' || is2dInteractiveProfileActive()) ? getSample2DSliceData(currentSampleIndex, entry) : null;
    const ctx = cvsProfile.getContext('2d');
    const w = cvsProfile.width, h = cvsProfile.height;
    const prof = (sd && sd.obsProfile && sd.obsProfile.length) ? sd.obsProfile : ((sm && sm.obs_profile) || (meta && meta.obs_profile) || []);
    const predProf = (sd && sd.predProfile && sd.predProfile.length) ? sd.predProfile : ((sm && Array.isArray(sm.pred_profile)) ? sm.pred_profile : []);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pal.surfaceBg;
    ctx.fillRect(0, 0, w, h);
    if (!prof.length) {
      ctx.fillStyle = pal.textMuted;
      ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Gravity traverse profile available on new training runs", w / 2, h / 2 + 4);
      return;
    }
    const N = prof.length;
    const padL = 40, padR = 20, padT = 8, padB = 18;
    const pw = w - padL - padR, ph = h - padT - padB;

    let pMin = Math.min(0, Math.min(...prof));
    let pMax = Math.max(0, Math.max(...prof));
    if (predProf.length === N) {
      pMin = Math.min(pMin, ...predProf);
      pMax = Math.max(pMax, ...predProf);
    }
    const span = Math.max(1e-3, pMax - pMin);
    pMin -= span * 0.1; pMax += span * 0.1;

    const xCoord = (ix) => padL + (ix / (N - 1)) * pw;
    const yCoord = (val) => padT + ph - ((val - pMin) / (pMax - pMin)) * ph;

    // Zero line
    const yZero = yCoord(0);
    ctx.strokeStyle = pal.zeroLine;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, yZero);
    ctx.lineTo(padL + pw, yZero);
    ctx.stroke();

    // Shaded fill under observed curve
    ctx.beginPath();
    ctx.moveTo(xCoord(0), yZero);
    for (let i = 0; i < N; ++i) ctx.lineTo(xCoord(i), yCoord(prof[i]));
    ctx.lineTo(xCoord(N - 1), yZero);
    ctx.closePath();
    ctx.fillStyle = pal.profileFill;
    ctx.fill();

    // Observed curve
    ctx.beginPath();
    for (let i = 0; i < N; ++i) {
      const cx = xCoord(i), cy = yCoord(prof[i]);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    }
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.0;
    ctx.stroke();

    // Predicted forward gravity curve (when available from vol3d / demo bundle)
    if (predProf.length === N) {
      const predColor = isDarkTheme() ? '#fbbf24' : '#d97706';
      ctx.save();
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      for (let i = 0; i < N; ++i) {
        const cx = xCoord(i), cy = yCoord(predProf[i]);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      ctx.strokeStyle = predColor;
      ctx.lineWidth = 1.9;
      ctx.stroke();
      ctx.setLineDash([]);

      // Compact top-right legend
      ctx.font = "9px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      ctx.textAlign = "left";
      const predLbl = IS_DEMO_MODE
        ? "Pred (Best)"
        : (vol3dOpts.epMode === 'best' ? "Pred (Best)" : (vol3dOpts.epMode === 'latest' ? "Pred (Latest)" : "Pred (3D)"));
      const lx = w - padR - 124, ly = padT + 7;
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(lx, ly - 3); ctx.lineTo(lx + 14, ly - 3); ctx.stroke();
      ctx.fillStyle = pal.axisText;
      ctx.fillText("Obs", lx + 18, ly);
      ctx.setLineDash([4, 2]);
      ctx.strokeStyle = predColor;
      ctx.beginPath(); ctx.moveTo(lx + 48, ly - 3); ctx.lineTo(lx + 62, ly - 3); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillText(predLbl, lx + 66, ly);
      ctx.restore();
    }

    // Axis labels
    ctx.fillStyle = pal.axisText;
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    ctx.fillText(pMax.toFixed(1) + " mGal", padL - 4, padT + 8);
    ctx.fillText(pMin.toFixed(1) + " mGal", padL - 4, padT + ph);

    // Hover indicator line
    if (hoverCell) {
      const hx = xCoord(hoverCell.ix);
      ctx.strokeStyle = pal.hoverGuide;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function onCanvasHover(e, forceUpdate = false) {
    if (crosshairLocked && !forceUpdate) return;
    const isLinked2dCanvas = (e.target === cvsTruth2d || e.target === cvsPred2d);
    if (renderMode === '3d' && e.target !== cvsProfile) return;
    if (renderMode === '2d3d' && !isLinked2dCanvas && e.target !== cvsProfile) return;
    const meta = getMeta();
    const sm = getActiveSampleMeta();
    const epochs = getEpochs();
    if (!meta || !epochs.length || currentIndex < 0 || !epochs[currentIndex]) return;
    const entry = epochs[currentIndex];
    const is3dProfileHover = (is3dMode() && e.target === cvsProfile);
    const sd = (is3dProfileHover && !is2dInteractiveProfileActive()) ? null : getSample2DSliceData(currentSampleIndex, entry);
    const rect = e.target.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const obsProf = (sd && sd.obsProfile && sd.obsProfile.length) ? sd.obsProfile : ((sm && sm.obs_profile) || (meta && meta.obs_profile) || []);
    const predProf = (sd && sd.predProfile && sd.predProfile.length) ? sd.predProfile : ((sm && Array.isArray(sm.pred_profile)) ? sm.pred_profile : null);
    const nx = (sd && sd.nHoriz) ? sd.nHoriz : (obsProf.length || meta.nx || 64);
    const nz = (sd && sd.nz) ? sd.nz : (meta.nz || 32);
    const cellM = (sd && sd.cell) || meta.cell || 50.0;

    let ix = Math.min(nx - 1, Math.max(0, Math.floor((x / rect.width) * nx)));
    let iz = Math.min(nz - 1, Math.max(0, Math.floor((y / rect.height) * nz)));

    if (e.target === cvsProfile) {
      const padL = 40, padR = 20;
      const frac = (x - (padL / cvsProfile.width * rect.width)) / ((rect.width * (cvsProfile.width - padL - padR)) / cvsProfile.width);
      ix = Math.min(nx - 1, Math.max(0, Math.round(frac * (nx - 1))));
      iz = 0;
    }

    hoverCell = { ix, iz };
    const hAxis = (sd && sd.horizAxisChar) || 'X';
    const xKm = ((ix + 0.5) * cellM / 1000.0).toFixed(2);
    const terr = (sd && sd.terrain) || (sm && sm.terrain) || meta.terrain;
    const terrM = (terr && terr[ix] != null) ? Math.round(terr[ix]) : 0;

    if (!is3dProfileHover && sd) {
      const tSlice = sd.truthSlice || [];
      const pSlice = sd.predSlice || [];
      const tVal = (tSlice[iz] && tSlice[iz][ix] != null) ? tSlice[iz][ix] : 0.0;
      const pVal = (pSlice[iz] && pSlice[iz][ix] != null) ? pSlice[iz][ix] : 0.0;
      const diffVal = pVal - tVal;
      const zM = Math.round((iz + 0.5) * cellM);
      const isAir = (iz * cellM) < terrM;

      function getLithologyName(val) {
        if (val <= -2.17) return 'Air Void (-2.67)';
        if (val <= -1.635) return 'Water Void (-1.67)';
        if (val <= -0.855) return 'Coal / Soft Clay';
        if (val <= -0.04) return 'Sediment / Waste';
        if (val < 0.04) return 'Host Rock (0.0)';
        if (val <= 0.775) return 'Mafic / Intrusion';
        return 'High-Grade Ore';
      }

      if (isAir) {
        voxelHoverPill.textContent = `${hAxis} = ${xKm} km | Depth = ${zM} m (AIR above relief: surface at ${terrM} m)${crosshairLocked ? ' [LOCKED]' : ''}`;
      } else if (!pSlice.length) {
        const lithoTag = (colormapMode === 'lithology') ? ` [${getLithologyName(tVal)}]` : '';
        voxelHoverPill.textContent = `${hAxis} = ${xKm} km, Depth = ${zM} m | Truth: ${tVal > 0 ? '+' : ''}${tVal.toFixed(3)} g/cm\u00b3${lithoTag}${crosshairLocked ? ' [LOCKED]' : ''}`;
      } else {
        const pLitho = (colormapMode === 'lithology') ? ` [${getLithologyName(pVal)}]` : '';
        const tLitho = (colormapMode === 'lithology') ? ` [${getLithologyName(tVal)}]` : '';
        voxelHoverPill.textContent = `${hAxis} = ${xKm} km, Depth = ${zM} m | Pred: ${pVal > 0 ? '+' : ''}${pVal.toFixed(3)} g/cm\u00b3${pLitho} | Truth: ${tVal > 0 ? '+' : ''}${tVal.toFixed(3)} g/cm\u00b3${tLitho} | Diff: ${diffVal > 0 ? '+' : ''}${diffVal.toFixed(3)}${crosshairLocked ? ' [LOCKED]' : ''}`;
      }
    }

    if (obsProf && obsProf.length) {
      const gzVal = obsProf[ix] != null ? obsProf[ix].toFixed(2) : '--';
      const predTxt = (predProf && predProf.length && predProf[ix] != null) ? ` | Inv gz = ${predProf[ix].toFixed(2)} mGal` : '';
      profileHoverVal.textContent = `Profile ${hAxis} = ${xKm} km | Obs gz = ${gzVal} mGal${predTxt} | Relief Depth = ${terrM} m${crosshairLocked ? ' [LOCKED]' : ''}`;
    }

    if (renderMode === '2d') renderCurrentVoxelData();
    else if (renderMode === '2d3d') {
      renderLinked2dProfileCanvases(entry);
      scheduleVol3dRender();
    } else if (renderMode === '3d') {
      scheduleVol3dRender();
    }
    renderProfileCanvas();
  }

  function isGroundReliefVoidsRun() {
    const meta = getMeta();
    if (meta && (meta.b3_label === 'GRV' || meta.ground_only)) return true;
    const epochs = getEpochs();
    return epochs.some(r => r && (r.b3_label === 'GRV' || r.ground_only));
  }

  // --- SVG Convergence Charts (grouped by metric range) ---
  const METRIC_META = {
    // Loss chart
    train_loss: { dir: '\u2193', tip: 'Total weighted training loss (lower is better).\\nMinimizes combined 3D voxel residual, gravity misfit, boundaries, and regularization.' },
    val_loss: { dir: '\u2193', tip: 'Total weighted validation loss across stratified buckets (lower is better).\\nTracks overall generalization of 3D residual error and surface data fit.' },
    val_gc_loss: { dir: '\u2193', tip: 'Validation loss on Ground Clean scenes (lower is better).\\nTracks residual accuracy on clean ground-survey targets.' },
    val_hl_loss: { dir: '\u2193', tip: 'Validation loss on Hard Large Detrended scenes (lower is better).\\nTracks residual accuracy on complex large bodies under regional detrending.' },
    val_air_loss: { dir: '\u2193', tip: 'Validation loss on Relief-Drape / Ground Relief Voids bucket (lower is better).\\nTracks residual error under strong topography or airborne clearance.' },
    val_ma_loss: { dir: '\u2193', tip: 'Validation loss on Multi-Aspect non-cubic voxel scenes (lower is better).\\nTracks residual accuracy across varying dz/dx aspect ratios.' },
    val_blind_loss: { dir: '\u2193', tip: 'v14 validation loss with auto/zero prior (lower is better).\\nTracks blind inversion residual accuracy without geological priors.' },
    val_prior_loss: { dir: '\u2193', tip: 'v14 validation loss with preset geological prior (lower is better).\\nTracks residual error reduction when density/style prior is provided.' },

    // Misfit & Relative Errors chart
    data_rel_misfit: { dir: '\u2193', tip: 'Formula: ||Pred gz - Obs gz|| / ||Obs gz|| (lower is better).\\nResidual map: Tracks the 2D surface gravity residual (not 3D voxels directly).' },
    data_misfit_detrend: { dir: '\u2193', tip: 'Formula: Detrended ||Pred gz - Obs gz|| / ||Obs gz|| (lower is better).\\nResidual map: Tracks 2D surface gravity residual after removing linear regional trend.' },
    body_l1_rel: { dir: '\u2193', tip: 'Formula: mean(|Pred - Truth| / |Truth|) inside true bodies (lower is better).\\nResidual map: Tracks interior density amplitude & shape error inside real geological bodies.' },
    l1_rel: { dir: '\u2193', tip: 'Formula: mean(|Pred - Truth|) / mean(|Truth|) over full 3D volume (lower is better).\\nResidual map: Tracks overall 3D residual energy (both body errors and host-rock false positives).' },
    halo_opp: { dir: '\u2193', tip: 'Formula: Opposite-sign halo mass outside bodies / true mass (lower is better).\\nResidual map: Tracks ghost rings and opposite-sign ringing halos around bodies.' },
    gap_leak: { dir: '\u2193', tip: 'Formula: Spurious density mass leaked into gaps between separate bodies (lower is better).\\nResidual map: Tracks smearing/bridging artifacts connecting nearby bodies.' },
    far_fp_frac: { dir: '\u2193', tip: 'Formula: False-positive mass >7 cells away from any true body (lower is better).\\nResidual map: Tracks far-field background leakage and spurious lobes.' },
    val_coherence: { dir: '\u2193', tip: 'Validation lithology-boundary coherence penalty (lower is better).\\nResidual map: Tracks smeared class transitions and noisy body interiors.' },
    train_coherence: { dir: '\u2193', tip: 'Training lithology-boundary coherence penalty (lower is better).\\nResidual map: Minimizes noisy class transitions inside and around bodies.' },

    // 3D IoU & Amplitude Recovery chart
    iou: { dir: '\u2191', tip: 'Formula: 3D overlap of |Pred| > 0.04 vs |Truth| > 0.04 g/cm^3 (higher is better).\\nResidual map: Tracks spatial support error (misplaced edges, missing bottoms, extra lobes).' },
    selection_score: { dir: '\u2191', tip: 'Composite model selection score combining IoU, misfit, depth, and calibration (higher is better).\\nResidual map: Balances geometric support, amplitude, and depth accuracy.' },
    amp_ratio: { dir: '\u21921', tip: 'Formula: sum(Pred * sign(Truth)) / sum(|Truth|) inside true bodies (target -> 1.0).\\nResidual map: Tracks under-/over-estimated amplitude lighting up body cores.' },
    keel_mass_ratio: { dir: '\u2191', tip: 'Formula: Recovered mass fraction in the deep bottom/keel of bodies (higher is better).\\nResidual map: Tracks deep bottom under-prediction (root fadeout).' },
    val_gc_iou: { dir: '\u2191', tip: '3D IoU on Ground Clean scenes (higher is better).\\nResidual map: Spatial support overlap on clean ground-survey targets.' },
    val_hl_iou: { dir: '\u2191', tip: '3D IoU on Hard Large Detrended scenes (higher is better).\\nResidual map: Spatial support overlap on large/complex bodies.' },
    val_air_iou: { dir: '\u2191', tip: '3D IoU on Relief-Drape / GRV bucket (higher is better).\\nResidual map: Spatial support overlap under strong relief or voids.' },
    val_ma_iou: { dir: '\u2191', tip: '3D IoU on Multi-Aspect scenes (higher is better).\\nResidual map: Spatial support overlap across non-cubic cell ratios.' },
    val_prior_iou: { dir: '\u2191', tip: 'v14 3D IoU with preset geological prior (higher is better).\\nResidual map: Spatial support improvement when density/style prior is active.' },

    // Lithology Recall & Uncertainty Calibration chart
    sediment_recall: { dir: '\u2191', tip: 'Recall of negative-contrast sediment/cavity voxels (higher is better).\\nResidual map: Tracks missed negative-contrast bodies.' },
    mafic_recall: { dir: '\u2191', tip: 'Recall of positive-contrast mafic/ore voxels (higher is better).\\nResidual map: Tracks missed dense positive-contrast intrusions.' },
    fg_1sig_cov: { dir: '\u21920.68', tip: 'Fraction of foreground voxels with |Pred - Truth| <= 1 sigma (Gaussian target -> 0.68).\\nResidual map: Checks whether predicted uncertainty bars match actual voxel residuals.' },
    unc_spearman: { dir: '\u2191', tip: 'Spearman rank correlation between predicted sigma and |Pred - Truth| (higher is better).\\nResidual map: High values mean high uncertainty reliably pinpoints largest residual errors.' },
    unc_spearman_d3: { dir: '\u2191', tip: 'Spearman rank correlation of uncertainty vs |Pred - Truth| in deep zone d3 (higher is better).\\nResidual map: Checks if deep residual errors are properly flagged as uncertain.' },

    // Centroid Depth Error chart
    centroid_dz: { dir: '\u2193', tip: 'Formula: |z_pred - z_true| vertical centroid offset in meters (lower is better).\\nResidual map: Tracks vertical dipoles (Teal above + Amber below, or vice versa).' },
    val_prior_dz: { dir: '\u2193', tip: 'v14 vertical centroid error |dz| with preset geological prior [m] (lower is better).\\nResidual map: Tracks vertical dipole reduction when geological prior is provided.' },
    hard_dz: { dir: '\u2193', tip: 'Absolute vertical centroid error |dz| on hard large scenes [m] (lower is better).\\nResidual map: Tracks vertical depth shift dipoles on complex large bodies.' },
    signed_centroid_dz: { dir: '\u21920', tip: 'Formula: mean(z_pred - z_true) [m] (+ too deep, - too shallow; target -> 0).\\nResidual map: Reveals systematic downward/upward depth bias.' },
    pos_centroid_dz: { dir: '\u21920', tip: 'Signed centroid depth bias for positive-contrast bodies [m] (target -> 0).\\nResidual map: Tracks whether dense intrusions droop too deep (+dz) or float shallow (-dz).' },
    neg_centroid_dz: { dir: '\u21920', tip: 'Signed centroid depth bias for negative-contrast bodies [m] (target -> 0).\\nResidual map: Tracks vertical bias on cavities, salt domes, and sediments.' },

    // Ratio & AURC chart
    bd_sig_err_ratio: { dir: '\u21921', tip: 'Formula: mean(sigma / |Pred - Truth|) near body boundaries (target -> 1.0).\\nResidual map: Checks whether boundary uncertainty matches true edge residual magnitude.' },
    aurc: { dir: '\u2193', tip: 'Area Under Risk-Coverage curve (lower is better).\\nResidual map: Measures remaining residual error when filtering out high-uncertainty voxels.' },

    // FGN Ensemble chart
    val_crps: { dir: '\u2193', tip: 'Formula: E|member - truth| - 0.5*E|member_i - member_j| (lower is better).\\nResidual map: Directly minimizes expected voxel residual while calibrating ensemble spread.' },
    ens_spread: { dir: '\u2192', tip: 'Mean pairwise spread across K ensemble draws (target: calibrated to true residual error).\\nResidual map: Too low = overconfident collapse; too high = noisy members.' },
    member_halo_opp: { dir: '\u2193', tip: 'Mean opposite-sign halo mass per individual FGN ensemble member (lower is better).\\nResidual map: Tracks ringing halos inside individual stochastic realizations.' },

    // Weighted Loss Components (Final Loss Components chart, keyed by comp id)
    total: { dir: '\u2193', tip: 'Sum of all active weighted loss components (lower is better).\\nMinimizes total training/validation inversion objective.' },
    sup: { dir: '\u2193', tip: 'Weighted voxel-wise Huber/L1 + depth-boosted |Pred - Truth| + IoU/grad term (lower is better).\\nMinimizes: Primary 3D residual error (amplitude + edges + support).' },
    data: { dir: '\u2193', tip: 'Weighted forward-modeled surface gravity misfit ||Fwd(Pred) - Obs gz|| (lower is better).\\nMinimizes: 2D surface gravity residual (Pred gz - Obs gz).' },
    cls: { dir: '\u2193', tip: 'Weighted 7-class lithology cross-entropy / focal loss (lower is better).\\nMinimizes: Wrong density-class assignments and host/body confusion in residual map.' },
    coherence: { dir: '\u2193', tip: 'Weighted intra-body density smoothness & boundary sharpness loss (lower is better).\\nMinimizes: Smeared edges and blotchy interior residuals.' },
    edt: { dir: '\u2193', tip: 'Weighted Euclidean Distance Transform boundary loss (lower is better).\\nMinimizes: Geometric shape distortion and boundary placement error.' },
    coarse: { dir: '\u2193', tip: 'Weighted Stage-0/Stage-1 coarse 3D volume supervision loss (lower is better).\\nMinimizes: Low-frequency macro positioning and depth-centroid residual error.' },
    rho_init: { dir: '\u2193', tip: 'Weighted physics-backprojection initial density supervision (lower is better).\\nMinimizes: Initial depth/amplitude bias before Swin-3D refinement.' },
    nll: { dir: '\u2193', tip: 'Weighted heteroscedastic Gaussian NLL for predicted log-variance (lower is better).\\nMinimizes: Miscalibrated voxel uncertainty relative to |Pred - Truth|.' },
    tier: { dir: '\u2193', tip: 'Weighted multi-tier density contrast stratification loss (lower is better).\\nMinimizes: Amplitude compression across weak vs extreme contrast bodies.' },
    peak_amp: { dir: '\u2193', tip: 'Weighted body-core peak amplitude loss (lower is better).\\nMinimizes: Under-predicted peak density cores in the residual map.' },
    focus: { dir: '\u2193', tip: 'Weighted foreground/hard-voxel focus loss (lower is better).\\nMinimizes: High-error residual hotspots near steep boundaries.' },
    iter_data: { dir: '\u2193', tip: 'Weighted iterative primal-dual gravity data consistency loss (lower is better).\\nMinimizes: Intermediate forward-data mismatch inside refinement stages.' },
    keel: { dir: '\u2193', tip: 'Weighted deep-keel / bottom-edge recovery loss (lower is better).\\nMinimizes: Deep bottom under-prediction (fadeout) in the residual map.' },
    supp: { dir: '\u2193', tip: 'Weighted support FP/FN mask loss (lower is better).\\nMinimizes: False-positive lobes and missed foreground voxels.' },
    occ: { dir: '\u2193', tip: 'Weighted occupancy gate loss (lower is better).\\nMinimizes: Background leakage outside occupied body support.' },
    ftg_data: { dir: '\u2193', tip: 'Weighted Pohanka 6-component FTG tensor misfit (v13, lower is better).\\nMinimizes: Gravity-gradient tensor residual for shallow/edge resolution.' },
    ftg: { dir: '\u2193', tip: 'Weighted auxiliary FTG multi-task prediction loss (lower is better).\\nMinimizes: Surface curvature/gradient mismatch.' },
    normal: { dir: '\u2193', tip: 'Weighted surface-normal / boundary orientation loss (lower is better).\\nMinimizes: Tilted or jagged body-edge residuals.' },
    denoise: { dir: '\u2193', tip: 'Weighted EqLayer pre-denoiser residual loss against clean gravity (lower is better).\\nMinimizes: Noise/drift/nuisance leakage from 2D field into 3D residual.' },
    crps: { dir: '\u2193', tip: 'Weighted FGN ensemble CRPS loss (|member - truth| - 0.5|m_i - m_j|, lower is better).\\nMinimizes: Expected voxel residual error while calibrating ensemble spread.' },
    prior_bounds: { dir: '\u2193', tip: 'Weighted v14 out-of-bounds penalty outside user [rho_min, rho_max] prior (lower is better).\\nMinimizes: Wrong-sign halos and out-of-range density leaks in residual map.' },
    clean_cons: { dir: '\u2193', tip: 'Weighted clean-vs-noisy twin consistency loss (lower is better).\\nMinimizes: Noise-induced drift between noisy and clean 3D reconstructions.' },
    flow: { dir: '\u2193', tip: 'Weighted conditional flow-matching velocity loss (lower is better).\\nMinimizes: Generative trajectory error toward ground-truth density.' }
  };

  function getMetricMeta(keyOrId) {
    return METRIC_META[keyOrId] || null;
  }

  function formatMetricLabelHtml(label, metaObj) {
    const dir = (metaObj && metaObj.dir) ? ` <span class="metric-dir">${escapeHtml(metaObj.dir)}</span>` : '';
    return `${escapeHtml(label)}${dir}`;
  }

  function renderChartLegend(legendId, activeSeries) {
    const el = document.getElementById(legendId);
    if (!el) return;
    el.innerHTML = activeSeries.map(s => {
      const dash = s.dash ? 'background:repeating-linear-gradient(90deg,' + s.color + ' 0 3px,transparent 3px 5px);' : 'background:' + s.color + ';';
      const mm = getMetricMeta(s.key);
      const tipAttr = (mm && mm.tip) ? ` title="${escapeHtml(mm.tip)}"` : '';
      return `<span class="chart-legend-item"${tipAttr}><span class="chart-legend-swatch" style="${dash}"></span>${formatMetricLabelHtml(s.label, mm)}</span>`;
    }).join('');
  }

  const CHART_DEFS = [
    {
      id: 'Loss', cardId: 'cardLoss', svgId: 'svgLoss', legId: 'legLoss', tbId: 'tbLoss',
      defaultLog: true, compactMin: null, compactMax: null, fmt: 'num',
      getSeries: (pal) => {
        const b3 = isGroundReliefVoidsRun() ? 'GRV' : 'Air';
        return [
          { key: 'train_loss', color: pal.lossColor, label: 'Train Loss' },
          { key: 'val_loss', color: pal.valColor, label: 'Val Loss' },
          { key: 'val_prior_loss', color: '#22d3ee', label: 'Prior Loss', dash: true },
          { key: 'val_gc_loss', color: '#059669', label: 'GC Loss', dash: true },
          { key: 'val_hl_loss', color: '#8b5cf6', label: 'HL Loss', dash: true },
          { key: 'val_air_loss', color: '#06b6d4', label: `${b3} Loss`, dash: true },
          { key: 'val_ma_loss', color: '#f59e0b', label: 'MA Loss', dash: true }
        ];
      }
    },
    {
      id: 'Misfit', cardId: 'cardMisfit', svgId: 'svgMisfit', legId: 'legMisfit', tbId: 'tbMisfit',
      defaultLog: false, compactMin: 0.0, compactMax: null, fmt: 'num',
      getSeries: (pal) => [
        { key: 'data_rel_misfit', color: pal.misfitColor, label: 'Data Misfit' },
        { key: 'data_misfit_detrend', color: '#818cf8', label: 'Misfit (Detrend)', dash: true },
        { key: 'body_l1_rel', color: '#f59e0b', label: 'Body Rel L1' },
        { key: 'l1_rel', color: pal.lossColor, label: 'Full Rel L1' },
        { key: 'halo_opp', color: pal.dzColor, label: 'Opp Halo', dash: true },
        { key: 'gap_leak', color: '#a855f7', label: 'Gap Fusion', dash: true },
        { key: 'far_fp_frac', color: '#06b6d4', label: 'Far FP >7', dash: true },
        { key: 'val_coherence', color: '#ec4899', label: 'Val Coherence' },
        { key: 'train_coherence', color: '#ec4899', label: 'Train Coherence', dash: true }
      ]
    },
    {
      id: 'IoU', cardId: 'cardIoU', svgId: 'svgIoU', legId: 'legIoU', tbId: 'tbIoU',
      defaultLog: false, compactMin: 0.0, compactMax: 1.0, softBounds: true, fmt: 'num3',
      getSeries: (pal) => {
        const b3 = isGroundReliefVoidsRun() ? 'GRV' : 'Air';
        return [
          { key: 'iou', color: pal.valColor, label: '3D IoU' },
          { key: 'val_prior_iou', color: '#22d3ee', label: 'Prior IoU', dash: true },
          { key: 'selection_score', color: '#14b8a6', label: 'Sel Score' },
          { key: 'amp_ratio', color: pal.lossColor, label: 'Amp Ratio' },
          { key: 'keel_mass_ratio', color: '#ec4899', label: 'Keel Ratio' },
          { key: 'val_gc_iou', color: '#059669', label: 'GC IoU', dash: true },
          { key: 'val_hl_iou', color: '#8b5cf6', label: 'HL IoU', dash: true },
          { key: 'val_air_iou', color: '#06b6d4', label: `${b3} IoU`, dash: true },
          { key: 'val_ma_iou', color: '#f59e0b', label: 'MA IoU', dash: true }
        ];
      }
    },
    {
      id: 'LithoUnc', cardId: 'cardLithoUnc', svgId: 'svgLithoUnc', legId: 'legLithoUnc', tbId: 'tbLithoUnc',
      defaultLog: false, compactMin: 0.0, compactMax: 1.0, softBounds: true, fmt: 'num3',
      getSeries: (pal) => [
        { key: 'sediment_recall', color: '#38bdf8', label: 'Sed Recall' },
        { key: 'mafic_recall', color: '#fb923c', label: 'Mafic Recall' },
        { key: 'fg_1sig_cov', color: pal.valColor, label: 'FG 1\u03c3 Cov' },
        { key: 'unc_spearman', color: pal.misfitColor, label: 'Unc Spearman' },
        { key: 'unc_spearman_d3', color: '#c084fc', label: 'Spearman d3', dash: true }
      ]
    },
    {
      id: 'Dz', cardId: 'cardDz', svgId: 'svgDz', legId: 'legDz', tbId: 'tbDz',
      defaultLog: false, compactMin: null, compactMax: null, fmt: 'm',
      getSeries: (pal) => [
        { key: 'centroid_dz', color: pal.dzColor, label: '|dz| All [m]' },
        { key: 'val_prior_dz', color: '#22d3ee', label: '|dz| Prior [m]', dash: true },
        { key: 'hard_dz', color: '#f59e0b', label: '|dz| Hard [m]', dash: true },
        { key: 'signed_centroid_dz', color: '#38bdf8', label: 'Signed dz [m]', dash: true, signed: true },
        { key: 'pos_centroid_dz', color: '#fb7185', label: 'Signed +dz [m]', dash: true, signed: true },
        { key: 'neg_centroid_dz', color: '#60a5fa', label: 'Signed -dz [m]', dash: true, signed: true }
      ]
    },
    {
      id: 'Ratio', cardId: 'cardRatio', svgId: 'svgRatio', legId: 'legRatio', tbId: 'tbRatio',
      defaultLog: true, compactMin: null, compactMax: null, fmt: 'num',
      getSeries: (pal) => [
        { key: 'bd_sig_err_ratio', color: pal.lossColor, label: 'Bd \u03c3/|err|' },
        { key: 'aurc', color: pal.misfitColor, label: 'AURC', dash: true }
      ]
    },
    {
      id: 'Fgn', cardId: 'cardFgn', svgId: 'svgFgn', legId: 'legFgn', tbId: 'tbFgn',
      optional: true, defaultLog: true, compactMin: null, compactMax: null, fmt: 'num',
      getSeries: (pal) => [
        { key: 'val_crps', color: '#2dd4bf', label: 'Val CRPS' },
        { key: 'ens_spread', color: pal.lossColor, label: 'Ens Spread', dash: true },
        { key: 'member_halo_opp', color: pal.dzColor, label: 'Member Halo', dash: true }
      ]
    }
  ];

  const CHART_DEF_MAP = Object.fromEntries(CHART_DEFS.map(d => [d.id, d]));
  const chartStates = Object.fromEntries(CHART_DEFS.map(d => [d.id, {
    expanded: false,
    logScale: d.defaultLog,
    lastN: 0,
    hiddenKeys: new Set()
  }]));
  let syncCompactLossScaleFn = null;

  function getWindowStartIdx(totalN, lastN) {
    if (!lastN || lastN <= 0 || lastN >= totalN) return 0;
    return Math.max(0, totalN - lastN);
  }

  function formatChartLegendVal(v, fmt, signed) {
    if (v == null || !isFinite(v)) return '';
    if (fmt === 'm') {
      const sgn = signed && v >= 0 ? '+' : '';
      return `${sgn}${v.toFixed(1)}m`;
    }
    if (fmt === 'num3') return v.toFixed(3);
    const av = Math.abs(v);
    if (av >= 10) return v.toFixed(1);
    return av >= 0.1 ? v.toFixed(3) : v.toFixed(4);
  }

  function setupExpandableCharts(setLossScaleFn) {
    syncCompactLossScaleFn = setLossScaleFn || null;
    CHART_DEFS.forEach(def => {
      const tb = document.getElementById(def.tbId);
      if (tb) {
        const sid = def.id;
        tb.innerHTML = `
          <span style="display:inline-flex;align-items:center;gap:4px;background:var(--surface-inset);border:1px solid var(--border);border-radius:4px;padding:1px 6px;font-size:0.68rem;" title="Slide to zoom into the last N epochs (rightmost = All)">
            <label for="chartWinSlider_${sid}" style="color:var(--text-secondary);">Window:</label>
            <input type="range" id="chartWinSlider_${sid}" min="5" max="100" value="100" aria-label="${sid} chart epoch window" style="width:92px;height:14px;margin:0;cursor:pointer;">
            <span id="chartWinVal_${sid}" style="min-width:48px;text-align:right;font-family:ui-monospace,monospace;font-weight:600;">All</span>
          </span>
          <span style="display:inline-flex;align-items:center;gap:2px;">
            <button type="button" class="playback-btn chart-win-btn" data-chart-win-id="${sid}" data-win-last="0" style="padding:1px 5px;font-size:0.66rem;" title="Show all epochs">All</button>
            <button type="button" class="playback-btn chart-win-btn" data-chart-win-id="${sid}" data-win-last="100" style="padding:1px 5px;font-size:0.66rem;" title="Show last 100 epochs">100</button>
            <button type="button" class="playback-btn chart-win-btn" data-chart-win-id="${sid}" data-win-last="50" style="padding:1px 5px;font-size:0.66rem;" title="Show last 50 epochs">50</button>
            <button type="button" class="playback-btn chart-win-btn" data-chart-win-id="${sid}" data-win-last="25" style="padding:1px 5px;font-size:0.66rem;" title="Show last 25 epochs">25</button>
          </span>
          <span style="display:inline-flex;align-items:center;gap:2px;">
            <button type="button" id="btnChartAll_${sid}" class="playback-btn" style="padding:1px 5px;font-size:0.66rem;" title="Show all curves">Show All</button>
            <button type="button" id="btnChartNone_${sid}" class="playback-btn" style="padding:1px 5px;font-size:0.66rem;" title="Hide all curves">None</button>
          </span>
          <span class="seg-switch" role="group" aria-label="${sid} Y-axis scale">
            <button type="button" id="btnChartLog_${sid}" class="seg-opt" aria-pressed="false" title="Logarithmic Y axis">Log</button>
            <button type="button" id="btnChartLin_${sid}" class="seg-opt" aria-pressed="false" title="Linear Y axis">Lin</button>
          </span>
          <span style="font-size:0.68rem;color:var(--text-secondary);font-weight:400;">Click legend to toggle &bull; Shift/Dbl-click to solo</span>
          <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="${sid}" aria-expanded="true" title="Collapse back to grid (or double-click chart / press Esc)">&#x2921; Collapse</button>
        `;

        const sl = document.getElementById(`chartWinSlider_${sid}`);
        const setChartLastN = (nVal) => {
          const totalN = getEpochs().length;
          const n = parseInt(nVal, 10) || 0;
          chartStates[sid].lastN = (n <= 0 || (totalN > 0 && n >= totalN)) ? 0 : Math.max(2, n);
          renderChartById(sid);
        };
        if (sl) {
          sl.addEventListener('input', () => {
            const maxV = parseInt(sl.max, 10) || 100;
            const v = parseInt(sl.value, 10) || maxV;
            setChartLastN(v >= maxV ? 0 : v);
          });
        }
        tb.querySelectorAll('.chart-win-btn').forEach(btn => {
          btn.addEventListener('click', () => setChartLastN(parseInt(btn.getAttribute('data-win-last') || '0', 10)));
        });
        const btnAll = document.getElementById(`btnChartAll_${sid}`);
        if (btnAll) btnAll.addEventListener('click', () => { chartStates[sid].hiddenKeys.clear(); renderChartById(sid); });
        const btnNone = document.getElementById(`btnChartNone_${sid}`);
        if (btnNone) btnNone.addEventListener('click', () => {
          def.getSeries(getThemePalette()).forEach(s => chartStates[sid].hiddenKeys.add(s.key));
          renderChartById(sid);
        });
        const btnLog = document.getElementById(`btnChartLog_${sid}`);
        const btnLin = document.getElementById(`btnChartLin_${sid}`);
        const applyScale = (useLog) => {
          chartStates[sid].logScale = useLog;
          if (sid === 'Loss' && syncCompactLossScaleFn) {
            syncCompactLossScaleFn(useLog);
          } else {
            renderChartById(sid);
          }
        };
        if (btnLog) btnLog.addEventListener('click', () => applyScale(true));
        if (btnLin) btnLin.addEventListener('click', () => applyScale(false));
      }

      const card = document.getElementById(def.cardId);
      if (card) {
        card.querySelectorAll(`[data-expand-chart="${def.id}"]`).forEach(el => {
          if (el.tagName === 'BUTTON') {
            el.addEventListener('click', (e) => {
              e.stopPropagation();
              toggleChartExpand(def.id);
            });
          } else {
            el.addEventListener('dblclick', (e) => {
              e.preventDefault();
              toggleChartExpand(def.id);
            });
          }
        });
      }
      const svg = document.getElementById(def.svgId);
      if (svg) {
        svg.addEventListener('dblclick', (e) => {
          e.preventDefault();
          if (svg._seekTimer) { clearTimeout(svg._seekTimer); svg._seekTimer = null; }
          toggleChartExpand(def.id);
        });
      }
    });
  }

  function syncExpandedChartToolbar(def, totalN) {
    const sid = def.id;
    const st = chartStates[sid];
    const sl = document.getElementById(`chartWinSlider_${sid}`);
    const lbl = document.getElementById(`chartWinVal_${sid}`);
    const maxN = Math.max(5, totalN);
    const effN = (st.lastN > 0 && st.lastN < totalN) ? st.lastN : maxN;
    if (sl) {
      sl.min = Math.min(5, maxN);
      sl.max = maxN;
      sl.value = effN;
      sl.disabled = totalN <= 5;
    }
    if (lbl) {
      lbl.textContent = (st.lastN > 0 && st.lastN < totalN) ? `Last ${st.lastN}` : `All (${totalN})`;
    }
    const tb = document.getElementById(def.tbId);
    if (tb) {
      tb.querySelectorAll('.chart-win-btn').forEach(btn => {
        const target = parseInt(btn.getAttribute('data-win-last') || '0', 10);
        const isAct = (target === 0 && (st.lastN <= 0 || st.lastN >= totalN)) || (target > 0 && st.lastN === target && target < totalN);
        btn.classList.toggle('active', isAct);
      });
    }
    const btnLog = document.getElementById(`btnChartLog_${sid}`);
    const btnLin = document.getElementById(`btnChartLin_${sid}`);
    if (btnLog) { btnLog.classList.toggle('active', st.logScale); btnLog.setAttribute('aria-pressed', String(st.logScale)); }
    if (btnLin) { btnLin.classList.toggle('active', !st.logScale); btnLin.setAttribute('aria-pressed', String(!st.logScale)); }
  }

  function renderInteractiveChartLegend(def, activeSeries, epIdx) {
    const el = document.getElementById(def.legId);
    if (!el) return;
    const st = chartStates[def.id];
    const epochs = getEpochs();
    const rec = (epIdx >= 0 && epIdx < epochs.length) ? epochs[epIdx] : (epochs.length ? epochs[epochs.length - 1] : null);
    el.innerHTML = activeSeries.map(s => {
      const hidden = st.hiddenKeys.has(s.key);
      const dash = s.dash ? 'background:repeating-linear-gradient(90deg,' + s.color + ' 0 3px,transparent 3px 5px);' : 'background:' + s.color + ';';
      let valTxt = '';
      if (rec && rec[s.key] != null && isFinite(rec[s.key])) {
        valTxt = ` <span style="opacity:0.85;">${formatChartLegendVal(rec[s.key], def.fmt, !!s.signed)}</span>`;
      }
      const cls = 'chart-legend-item interactive' + (hidden ? ' muted' : '');
      const chk = hidden ? '\u2610' : '\u2611';
      const mm = getMetricMeta(s.key);
      const tipTxt = (mm && mm.tip ? `${mm.tip}\\n\\n` : '') + `Click to toggle ${s.label} \u2022 Shift-click or double-click to solo`;
      return `<span class="${cls}" data-series-key="${s.key}" title="${escapeHtml(tipTxt)}"><span style="font-size:0.72rem;line-height:1;">${chk}</span><span class="chart-legend-swatch" style="${dash}"></span>${formatMetricLabelHtml(s.label, mm)}${valTxt}</span>`;
    }).join('');
    el.querySelectorAll('[data-series-key]').forEach(node => {
      const soloSeries = (skey) => {
        const visibleKeys = activeSeries.filter(s => !st.hiddenKeys.has(s.key)).map(s => s.key);
        if (visibleKeys.length === 1 && visibleKeys[0] === skey) {
          st.hiddenKeys.clear();
        } else {
          activeSeries.forEach(s => {
            if (s.key === skey) st.hiddenKeys.delete(s.key);
            else st.hiddenKeys.add(s.key);
          });
        }
        renderChartById(def.id);
      };
      node.onclick = (e) => {
        e.stopPropagation();
        const skey = node.getAttribute('data-series-key');
        if (e.shiftKey) { soloSeries(skey); return; }
        if (st.hiddenKeys.has(skey)) st.hiddenKeys.delete(skey);
        else st.hiddenKeys.add(skey);
        renderChartById(def.id);
      };
      node.ondblclick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        soloSeries(node.getAttribute('data-series-key'));
      };
    });
  }

  function toggleChartExpand(chartId, forceState = null) {
    const def = CHART_DEF_MAP[chartId];
    const st = chartStates[chartId];
    if (!def || !st) return;
    st.expanded = (forceState != null) ? !!forceState : !st.expanded;
    const card = document.getElementById(def.cardId);
    if (card) {
      card.classList.toggle('chart-card-expanded', st.expanded);
      const compactBtn = card.querySelector('.chart-compact-actions .chart-expand-btn');
      if (compactBtn) compactBtn.setAttribute('aria-expanded', st.expanded ? 'true' : 'false');
    }
    renderChartById(chartId);
    if (st.expanded && card && typeof card.scrollIntoView === 'function') {
      const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      card.scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth', block: 'nearest' });
    }
  }

  function collapseAllExpandedCharts() {
    let changed = false;
    CHART_DEFS.forEach(def => {
      if (chartStates[def.id].expanded) {
        toggleChartExpand(def.id, false);
        changed = true;
      }
    });
    return changed;
  }

  function renderChartById(chartId) {
    const def = CHART_DEF_MAP[chartId];
    const st = chartStates[chartId];
    if (!def || !st) return;
    const pal = getThemePalette();
    const epochs = getEpochs();
    const allSeries = def.getSeries(pal);
    const activeSeries = allSeries.filter(s => epochs.some(r => r[s.key] != null && isFinite(r[s.key])));
    if (def.optional) {
      const card = document.getElementById(def.cardId);
      if (card) card.style.display = activeSeries.length ? '' : 'none';
      if (!activeSeries.length) return;
    }
    if (st.expanded) {
      syncExpandedChartToolbar(def, epochs.length);
      renderInteractiveChartLegend(def, activeSeries, currentIndex);
      const visibleSeries = activeSeries.filter(s => !st.hiddenKeys.has(s.key));
      const startIdx = getWindowStartIdx(epochs.length, st.lastN);
      renderSvgChart(def.svgId, null, visibleSeries, null, null, st.logScale, 860, 220, true, startIdx, false);
    } else {
      renderSvgChart(def.svgId, def.legId, allSeries, def.compactMin, def.compactMax, st.logScale, 420, 125, false, 0, Boolean(def.softBounds));
    }
  }

  function renderAllCharts() {
    CHART_DEFS.forEach(def => renderChartById(def.id));
    // Full-width Final Loss Components (exact weighted terms summing to Total Loss)
    renderLossCompChart();
  }

  function getLossCompSeriesDefs() {
    const pfx = (compSplit === 'train') ? 'train_wloss_' : 'val_wloss_';
    const totKey = (compSplit === 'train') ? 'train_loss' : 'val_loss';
    return [
      { key: totKey, id: 'total', color: '#94a3b8', label: (compSplit === 'train') ? 'Train Total' : 'Val Total', dash: true, isTotal: true },
      { key: pfx + 'sup', id: 'sup', color: '#3b82f6', label: 'Sup (rho/IoU/grad)' },
      { key: pfx + 'data', id: 'data', color: '#ef4444', label: 'Data (gravity)' },
      { key: pfx + 'cls', id: 'cls', color: '#10b981', label: 'Litho Cls' },
      { key: pfx + 'coherence', id: 'coherence', color: '#ec4899', label: 'Coherence' },
      { key: pfx + 'edt', id: 'edt', color: '#f59e0b', label: 'EDT' },
      { key: pfx + 'coarse', id: 'coarse', color: '#8b5cf6', label: 'Coarse' },
      { key: pfx + 'rho_init', id: 'rho_init', color: '#06b6d4', label: 'RhoInit' },
      { key: pfx + 'nll', id: 'nll', color: '#f97316', label: 'Unc NLL' },
      { key: pfx + 'tier', id: 'tier', color: '#84cc16', label: 'Tier' },
      { key: pfx + 'peak_amp', id: 'peak_amp', color: '#a855f7', label: 'PeakAmp' },
      { key: pfx + 'focus', id: 'focus', color: '#14b8a6', label: 'Focus' },
      { key: pfx + 'iter_data', id: 'iter_data', color: '#e11d48', label: 'IterData' },
      { key: pfx + 'keel', id: 'keel', color: '#0ea5e9', label: 'Keel' },
      { key: pfx + 'supp', id: 'supp', color: '#d946ef', label: 'Supp FP/FN' },
      { key: pfx + 'occ', id: 'occ', color: '#f472b6', label: 'Occ Gate' },
      { key: pfx + 'ftg_data', id: 'ftg_data', color: '#16a34a', label: 'FTG Data (v13)' },
      { key: pfx + 'ftg', id: 'ftg', color: '#22c55e', label: 'FTG (MTP)' },
      { key: pfx + 'normal', id: 'normal', color: '#eab308', label: 'Normal (MTP)' },
      { key: pfx + 'denoise', id: 'denoise', color: '#6366f1', label: 'Denoise' },
      { key: pfx + 'prior_bounds', id: 'prior_bounds', color: '#facc15', label: 'PriorBounds' },
      { key: pfx + 'clean_cons', id: 'clean_cons', color: '#38bdf8', label: 'CleanCons' },
      { key: pfx + 'crps', id: 'crps', color: '#2dd4bf', label: 'CRPS (FGN)' },
      { key: pfx + 'flow', id: 'flow', color: '#f43f5e', label: 'Flow (CFM)' }
    ];
  }

  function renderLossCompLegend(activeSeries, epIdx) {
    const el = document.getElementById('legLossComp');
    if (!el) return;
    const epochs = getEpochs();
    const rec = (epIdx >= 0 && epIdx < epochs.length) ? epochs[epIdx] : (epochs.length ? epochs[epochs.length - 1] : null);
    const totKey = (compSplit === 'train') ? 'train_loss' : 'val_loss';
    const totVal = (rec && rec[totKey] != null && isFinite(rec[totKey]) && rec[totKey] > 0) ? rec[totKey] : null;
    el.innerHTML = activeSeries.map(s => {
      const hidden = compHiddenKeys.has(s.id);
      const dash = s.dash ? 'background:repeating-linear-gradient(90deg,' + s.color + ' 0 3px,transparent 3px 5px);' : 'background:' + s.color + ';';
      let valTxt = '';
      if (rec && rec[s.key] != null && isFinite(rec[s.key])) {
        const v = rec[s.key];
        const vStr = v >= 0.1 ? v.toFixed(3) : v.toFixed(4);
        if (!s.isTotal && totVal) {
          const pct = Math.round((v / totVal) * 100);
          valTxt = ` <span style="opacity:0.85;">${vStr} (${pct}%)</span>`;
        } else {
          valTxt = ` <span style="opacity:0.85;">${vStr}</span>`;
        }
      }
      const cls = 'chart-legend-item interactive' + (hidden ? ' muted' : '');
      const chk = hidden ? '\u2610' : '\u2611';
      const mm = getMetricMeta(s.id);
      const tipTxt = (mm && mm.tip ? `${mm.tip}\\n\\n` : '') + `Click to toggle ${s.label} \u2022 Shift-click or double-click to solo`;
      return `<span class="${cls}" data-comp-id="${s.id}" title="${escapeHtml(tipTxt)}"><span style="font-size:0.72rem;line-height:1;">${chk}</span><span class="chart-legend-swatch" style="${dash}"></span>${formatMetricLabelHtml(s.label, mm)}${valTxt}</span>`;
    }).join('');
    el.querySelectorAll('[data-comp-id]').forEach(node => {
      const soloComp = (cid) => {
        const visibleIds = activeSeries.filter(s => !compHiddenKeys.has(s.id)).map(s => s.id);
        if (visibleIds.length === 1 && visibleIds[0] === cid) {
          compHiddenKeys.clear();
        } else {
          activeSeries.forEach(s => {
            if (s.id === cid) compHiddenKeys.delete(s.id);
            else compHiddenKeys.add(s.id);
          });
        }
        try { localStorage.setItem('mod3d_comp_hidden', JSON.stringify(Array.from(compHiddenKeys))); } catch (_) {}
        renderLossCompChart();
      };
      node.onclick = (e) => {
        const cid = node.getAttribute('data-comp-id');
        if (e.shiftKey) { soloComp(cid); return; }
        if (compHiddenKeys.has(cid)) compHiddenKeys.delete(cid);
        else compHiddenKeys.add(cid);
        try { localStorage.setItem('mod3d_comp_hidden', JSON.stringify(Array.from(compHiddenKeys))); } catch (_) {}
        renderLossCompChart();
      };
      node.ondblclick = (e) => {
        e.preventDefault();
        soloComp(node.getAttribute('data-comp-id'));
      };
    });
  }

  function getCompStartIdx(totalN) {
    if (!compLastN || compLastN <= 0 || compLastN >= totalN) return 0;
    return Math.max(0, totalN - compLastN);
  }

  function syncCompWindowControls(totalN) {
    const sl = document.getElementById('compLastSlider');
    const lbl = document.getElementById('compLastVal');
    const maxN = Math.max(5, totalN);
    const effN = (compLastN > 0 && compLastN < totalN) ? compLastN : maxN;
    if (sl) {
      sl.min = Math.min(5, maxN);
      sl.max = maxN;
      sl.value = effN;
      sl.disabled = totalN <= 5;
    }
    if (lbl) {
      lbl.textContent = (compLastN > 0 && compLastN < totalN) ? `Last ${compLastN}` : `All (${totalN})`;
    }
    document.querySelectorAll('.comp-win-btn').forEach(btn => {
      const target = parseInt(btn.getAttribute('data-comp-last') || '0', 10);
      const isAct = (target === 0 && (compLastN <= 0 || compLastN >= totalN)) || (target > 0 && compLastN === target && target < totalN);
      btn.classList.toggle('active', isAct);
    });
  }

  function renderLossCompChart() {
    const card = document.getElementById('cardLossComp');
    const epochs = getEpochs();
    if (!card) return;
    const hasAnyComp = epochs.some(r => Object.keys(r).some(k => k.startsWith('val_wloss_') || k.startsWith('train_wloss_')));
    if (!hasAnyComp) {
      card.style.display = 'none';
      return;
    }
    card.style.display = 'block';
    syncCompWindowControls(epochs.length);
    const startIdx = getCompStartIdx(epochs.length);
    const allDefs = getLossCompSeriesDefs();
    const activeSeries = allDefs.filter(s => epochs.some(r => r[s.key] != null && isFinite(r[s.key])));
    renderLossCompLegend(activeSeries, currentIndex);
    const visibleSeries = activeSeries.filter(s => !compHiddenKeys.has(s.id));
    renderSvgChart('svgLossComp', null, visibleSeries, null, null, compLogScale, 860, 220, true, startIdx);
  }

  function formatChartTick(val, useLog) {
    const av = Math.abs(val);
    if (useLog) {
      if (av >= 10) return val.toFixed(0);
      if (av >= 1) return val.toFixed(1);
      if (av >= 0.05) return val.toFixed(2);
      return val.toFixed(3);
    }
    if (av === 0) return '0';
    if (av < 0.01) return val.toFixed(4);
    if (av < 0.1) return val.toFixed(3);
    if (av < 10) return val.toFixed(2);
    return val.toFixed(0);
  }

  function renderSvgChart(svgId, legendId, series, fixedMin = null, fixedMax = null, useLog = false, w = 420, h = 125, showGrid = false, startIdx = 0, softBounds = false) {
    const svg = document.getElementById(svgId);
    const allEpochs = getEpochs();
    if (!svg || !allEpochs.length) return;
    const sIdx = Math.max(0, Math.min(startIdx || 0, Math.max(0, allEpochs.length - 1)));
    const epochs = sIdx > 0 ? allEpochs.slice(sIdx) : allEpochs;
    const activeSeries = series.filter(s => epochs.some(r => r[s.key] != null && isFinite(r[s.key])));
    if (legendId) renderChartLegend(legendId, activeSeries);
    const N = epochs.length;
    const padL = 42, padR = 14, padT = 10, padB = 22;
    const pw = w - padL - padR, ph = h - padT - padB;

    let yMin = (fixedMin != null && !softBounds) ? fixedMin : Infinity;
    let yMax = (fixedMax != null && !softBounds) ? fixedMax : -Infinity;
    const LOG_FLOOR = 1e-4;

    if (fixedMin == null || fixedMax == null || softBounds) {
      activeSeries.forEach(s => {
        epochs.forEach(r => {
          const v = r[s.key];
          if (v != null && isFinite(v)) {
            const tv = useLog ? Math.max(v, LOG_FLOOR) : v;
            if ((fixedMin == null || softBounds) && (!useLog || v > 0) && tv < yMin) yMin = tv;
            if ((fixedMax == null || softBounds) && tv > yMax) yMax = tv;
          }
        });
      });
      if (!isFinite(yMin) || !isFinite(yMax)) {
        yMin = useLog ? 1e-2 : (fixedMin != null ? fixedMin : 0);
        yMax = fixedMax != null ? fixedMax : 1;
      }
      if (softBounds && !useLog) {
        if (fixedMin != null) yMin = Math.min(fixedMin, yMin);
        if (fixedMax != null) yMax = Math.max(fixedMax, yMax);
        const span = yMax - yMin;
        if (fixedMin != null && yMin < fixedMin) yMin -= span * 0.06;
        if (fixedMax != null && yMax > fixedMax) yMax += span * 0.06;
      } else if (useLog) {
        let lMin = Math.log10(Math.max(yMin, LOG_FLOOR));
        let lMax = Math.log10(Math.max(yMax, LOG_FLOOR * 10));
        if (lMax <= lMin) { lMin -= 0.5; lMax += 0.5; }
        const pad = (lMax - lMin) * 0.08;
        yMin = Math.pow(10, lMin - pad);
        yMax = Math.pow(10, lMax + pad);
      } else {
        if (yMin === yMax) { yMin = yMin < 0 ? yMin - 1 : 0; yMax = yMax > 0 ? yMax + 1 : 1; }
        const margin = (yMax - yMin) * 0.08;
        yMin = (yMin < 0) ? (yMin - margin) : Math.max(0, yMin - margin);
        yMax += margin;
      }
    }

    const lMin = useLog ? Math.log10(Math.max(yMin, LOG_FLOOR)) : 0;
    const lMax = useLog ? Math.log10(Math.max(yMax, LOG_FLOOR * 10)) : 1;
    const xCoord = (idx) => padL + (N > 1 ? (idx / (N - 1)) * pw : pw * 0.5);
    const yCoord = (val) => {
      if (!useLog) return padT + ph - ((val - yMin) / Math.max(1e-9, yMax - yMin)) * ph;
      const lv = Math.log10(Math.max(val, yMin));
      return padT + ph - ((lv - lMin) / Math.max(1e-9, lMax - lMin)) * ph;
    };

    const pal = getThemePalette();
    let gridSvg = '';
    if (!useLog && yMin < 0 && yMax > 0) {
      const zy = yCoord(0).toFixed(1);
      gridSvg += `<line x1="${padL}" y1="${zy}" x2="${w - padR}" y2="${zy}" stroke="${pal.axisText}" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3,3"/>`;
    }
    if (useLog) {
      const k0 = Math.ceil(lMin + 1e-6), k1 = Math.floor(lMax - 1e-6);
      for (let k = k0; k <= k1; ++k) {
        const tick = Math.pow(10, k);
        const gyNum = yCoord(tick);
        const gy = gyNum.toFixed(1);
        gridSvg += `<line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="${pal.gridLine}" stroke-width="1" stroke-dasharray="2,2"/>`;
        if (gyNum > padT + 14 && gyNum < padT + ph - 10) {
          gridSvg += `<text x="${padL - 4}" y="${(gyNum + 3).toFixed(1)}" fill="${pal.axisText}" font-size="8" text-anchor="end" font-family="monospace">${formatChartTick(tick, true)}</text>`;
        }
      }
      if (showGrid) {
        for (let k = Math.floor(lMin) - 1; k <= Math.ceil(lMax); ++k) {
          [2, 5].forEach(m => {
            const sub = m * Math.pow(10, k);
            if (sub > yMin * 1.05 && sub < yMax * 0.95) {
              const gy = yCoord(sub).toFixed(1);
              gridSvg += `<line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="${pal.gridLine}" stroke-width="0.6" stroke-opacity="0.45" stroke-dasharray="2,3"/>`;
            }
          });
        }
      }
    } else if (showGrid) {
      const nTicks = 5;
      for (let t = 1; t < nTicks; ++t) {
        const tick = yMin + (yMax - yMin) * (t / nTicks);
        const gyNum = yCoord(tick);
        const gy = gyNum.toFixed(1);
        gridSvg += `<line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="${pal.gridLine}" stroke-width="1" stroke-dasharray="2,2"/>`;
        if (gyNum > padT + 12 && gyNum < padT + ph - 10) {
          gridSvg += `<text x="${padL - 4}" y="${(gyNum + 3).toFixed(1)}" fill="${pal.axisText}" font-size="8" text-anchor="end" font-family="monospace">${formatChartTick(tick, false)}</text>`;
        }
      }
    }
    if (showGrid && N > 1) {
      const step = Math.max(1, Math.ceil((N - 1) / 10));
      for (let i = 0; i < N; i += step) {
        const gx = xCoord(i).toFixed(1);
        if (i > 0 && i < N - 1) {
          gridSvg += `<line x1="${gx}" y1="${padT}" x2="${gx}" y2="${padT + ph}" stroke="${pal.gridLine}" stroke-width="0.8" stroke-opacity="0.6" stroke-dasharray="2,3"/>`;
        }
        const epNum = epochs[i].epoch != null ? epochs[i].epoch : (sIdx + i + 1);
        gridSvg += `<text x="${gx}" y="${padT + ph + 13}" fill="${pal.axisText}" font-size="8" text-anchor="middle" font-family="monospace">${epNum}</text>`;
      }
    }

    const clipId = `${svgId}_clip`;
    let content = `
      <defs><clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${pw}" height="${ph}"/></clipPath></defs>
      <rect width="${w}" height="${h}" fill="${pal.surfaceBg}" stroke="${pal.gridLine}" stroke-width="1" rx="4"/>
      ${gridSvg}
      <line x1="${padL}" y1="${padT + ph}" x2="${w - padR}" y2="${padT + ph}" stroke="${pal.axisLine}" stroke-width="1"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ph}" stroke="${pal.axisLine}" stroke-width="1"/>
      <text x="${padL - 4}" y="${padT + 9}" fill="${pal.axisText}" font-size="9" text-anchor="end" font-family="monospace">${formatChartTick(yMax, useLog)}</text>
      <text x="${padL - 4}" y="${padT + ph}" fill="${pal.axisText}" font-size="9" text-anchor="end" font-family="monospace">${formatChartTick(yMin, useLog)}</text>
    `;

    // Polylines & isolated points (clipped strictly to plot area)
    let plotShapes = '';
    activeSeries.forEach(s => {
      const dashAttr = s.dash ? ' stroke-dasharray="4,3"' : '';
      const sw = s.dash ? '1.3' : '1.8';
      let seg = [];
      const flushSeg = () => {
        if (seg.length === 1) {
          const [cx, cy] = seg[0].split(',');
          plotShapes += `<circle cx="${cx}" cy="${cy}" r="2.6" fill="${s.color}"/>`;
          seg = [];
        } else if (seg.length > 1) {
          plotShapes += `<polyline fill="none" stroke="${s.color}" stroke-width="${sw}"${dashAttr} points="${seg.join(' ')}"/>`;
          seg = [];
        }
      };
      epochs.forEach((r, idx) => {
        const v = r[s.key];
        if (v != null && isFinite(v) && (!useLog || v > 0)) {
          seg.push(`${xCoord(idx).toFixed(1)},${yCoord(v).toFixed(1)}`);
        } else {
          flushSeg();
        }
      });
      flushSeg();
    });
    content += `<g clip-path="url(#${clipId})">${plotShapes}</g>`;

    // Vertical Scrubber Line
    const localCur = currentIndex - sIdx;
    const showCur = (localCur >= 0 && localCur < N);
    const curX = xCoord(Math.max(0, Math.min(N - 1, localCur)));
    content += `<line id="${svgId}_scrubber" x1="${curX}" y1="${padT}" x2="${curX}" y2="${padT + ph}" stroke="${pal.scrubber}" stroke-width="1.5" stroke-dasharray="3,3"${showCur ? '' : ' visibility="hidden"'}/>`;

    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.innerHTML = content;

    svg.onclick = (e) => {
      if (e.detail > 1 || epochs.length <= 1) return;
      let svgX = padL;
      const ctm = typeof svg.getScreenCTM === 'function' ? svg.getScreenCTM() : null;
      if (ctm && typeof svg.createSVGPoint === 'function') {
        const pt = svg.createSVGPoint();
        pt.x = e.clientX;
        pt.y = e.clientY;
        svgX = pt.matrixTransform(ctm.inverse()).x;
      } else {
        const rect = svg.getBoundingClientRect();
        if (!rect.width) return;
        svgX = ((e.clientX - rect.left) / rect.width) * w;
      }
      const frac = Math.max(0, Math.min(1, (svgX - padL) / Math.max(1, pw)));
      const targetIdx = sIdx + Math.round(frac * (epochs.length - 1));
      if (svg._seekTimer) clearTimeout(svg._seekTimer);
      svg._seekTimer = setTimeout(() => {
        svg._seekTimer = null;
        stopPlayback();
        showEpoch(targetIdx);
      }, 170);
    };
  }

  function updateChartScrubbers(idx) {
    const epochs = getEpochs();
    if (!epochs.length) return;
    const N = epochs.length;
    const padL = 42, padR = 14;
    const pal = getThemePalette();

    CHART_DEFS.forEach(def => {
      const st = chartStates[def.id];
      const scrub = document.getElementById(`${def.svgId}_scrubber`);
      if (scrub) {
        if (st.expanded) {
          const sIdx = getWindowStartIdx(N, st.lastN);
          const winN = Math.max(1, N - sIdx);
          const localIdx = idx - sIdx;
          if (localIdx < 0 || localIdx >= winN) {
            scrub.setAttribute('visibility', 'hidden');
          } else {
            const pwWide = 860 - padL - padR;
            const xWide = padL + (winN > 1 ? (localIdx / (winN - 1)) * pwWide : pwWide * 0.5);
            scrub.setAttribute('x1', xWide);
            scrub.setAttribute('x2', xWide);
            scrub.setAttribute('visibility', 'visible');
          }
        } else {
          const pw = 420 - padL - padR;
          const x = padL + (N > 1 ? (idx / (N - 1)) * pw : pw * 0.5);
          scrub.setAttribute('x1', x);
          scrub.setAttribute('x2', x);
          scrub.setAttribute('visibility', 'visible');
        }
      }
      if (st.expanded) {
        const activeSeries = def.getSeries(pal).filter(s => epochs.some(r => r[s.key] != null && isFinite(r[s.key])));
        renderInteractiveChartLegend(def, activeSeries, idx);
      }
    });
    const compScrub = document.getElementById('svgLossComp_scrubber');
    if (compScrub) {
      const sIdx = getCompStartIdx(N);
      const winN = Math.max(1, N - sIdx);
      const localIdx = idx - sIdx;
      if (localIdx < 0 || localIdx >= winN) {
        compScrub.setAttribute('visibility', 'hidden');
      } else {
        const pwWide = 860 - padL - padR;
        const xWide = padL + (winN > 1 ? (localIdx / (winN - 1)) * pwWide : pwWide * 0.5);
        compScrub.setAttribute('x1', xWide);
        compScrub.setAttribute('x2', xWide);
        compScrub.setAttribute('visibility', 'visible');
      }
    }
    const cardComp = document.getElementById('cardLossComp');
    if (cardComp && cardComp.style.display !== 'none') {
      const activeSeries = getLossCompSeriesDefs().filter(s => epochs.some(r => r[s.key] != null && isFinite(r[s.key])));
      renderLossCompLegend(activeSeries, idx);
    }
  }

  init();
})();
</script>
</body>
</html>
"""
    for token, val in (
        ("__PAGE_TITLE__", page_title),
        ("__HEADER_HTML__", header_html),
        ("__PLAYBACK_CONTROLS_HTML__", playback_controls_html),
        ("__FOLLOW_LIVE_HTML__", follow_live_html),
        ("__METRICS_HTML__", metrics_html),
        ("__VOL3D_EP_HTML__", vol3d_ep_html),
        ("__CHARTS_HTML__", charts_html),
        ("__SHORTCUT_HTML__", shortcut_html),
        ("__DATA_SCRIPTS_HTML__", data_scripts_html),
        ("__IS_DEMO_MODE__", "true" if demo_mode else "false"),
        ("__DEFAULT_REFRESH_SEC__", str(default_refresh)),
    ):
        html = html.replace(token, val)
    return html


class TrainingMonitor:
    """Renders a 6-panel training monitor (loss curves, 3D IoU/amplitude, depth error, and live
    gravity + vertical cross-section under terrain) to a native GUI window and an interactive
    HTML/JS web dashboard that directly paints the actual numerical voxel data on HTML5 canvas."""

    def __init__(self, save_dir, gui=False, vol3d_stride=10, forward_op=None, refresh_sec=60):
        import matplotlib
        if not gui:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        self.save_dir = save_dir
        self.gui = gui
        self.vol3d_stride = int(vol3d_stride)
        self.slice_stride = self.vol3d_stride if self.vol3d_stride > 0 else 5
        self.forward_op = forward_op
        self.refresh_sec = max(0, int(refresh_sec))
        self.meta = None
        hist_path = os.path.join(self.save_dir, "training_history.json")
        if os.path.exists(hist_path):
            try:
                with open(hist_path) as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self.meta = data.get("meta")
                        self.hist = data.get("epochs", [])
                    elif isinstance(data, list):
                        self.hist = data
            except Exception:
                self.hist = []
        else:
            self.hist = []
        self._compact_history_slices()
        js_path = os.path.join(self.save_dir, "training_history.js")
        if not os.path.exists(js_path):
            with open(js_path, "w") as f:
                f.write("window.TRAINING_DATA = {meta: null, epochs: []};\n")
        if gui:
            plt.ion()
        self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
        if gui and hasattr(self.fig.canvas, "manager") and self.fig.canvas.manager is not None:
            try:
                self.fig.canvas.manager.set_window_title("Mod3D .inv — 3D Swin Transformer Training Monitor")
            except Exception:
                pass
        self._write_html()

    def _compact_history_slices(self):
        """Retain dense 2D ``pred_slices`` only on keyframes (Ep 1, stride, best, latest).

        Keeps 100% of scalar metrics for every epoch while cutting ``training_history.{json,js}``
        by ~10-15x (from ~75 MB down to ~5 MB at 250 epochs), slashing Firefox RAM and disk I/O.
        """
        n_hist = len(self.hist)
        if n_hist == 0:
            return
        best_idx = -1
        best_vl = float("inf")
        for i, r in enumerate(self.hist):
            vl = r.get("val_loss")
            if isinstance(vl, (int, float)) and np.isfinite(vl) and vl < best_vl:
                best_vl = float(vl)
                best_idx = i
        stride = max(1, int(self.slice_stride))
        for i, r in enumerate(self.hist):
            ep_num = r.get("epoch", i + 1)
            is_keyframe = (
                i == 0
                or i == n_hist - 1
                or i == best_idx
                or (isinstance(ep_num, int) and (ep_num == 1 or ep_num % stride == 0))
            )
            if is_keyframe:
                # Drop redundant duplicate pred_slice[0] when pred_slices array is present
                if "pred_slices" in r and "pred_slice" in r:
                    r.pop("pred_slice", None)
            else:
                r.pop("pred_slices", None)
                r.pop("pred_slice", None)

    def _write_html(self):
        html_path = os.path.join(self.save_dir, "dashboard.html")
        tmp_path = html_path + ".tmp"
        with open(tmp_path, "w") as f:
            f.write(build_dashboard_html(refresh_sec=self.refresh_sec))
        os.replace(tmp_path, html_path)

    def update(self, rec, vx, vtrue, vpred, vclean, vz, sample_labels=None, is_best=False, detrend_modes=None):
        # Extract slices across up to 16 representative validation samples (val + curated categories)
        n_samples = min(16, vtrue.shape[0])
        x_km = np.arange(NX) * CELL / 1000.0
        y_km = np.arange(NY) * CELL / 1000.0
        z_m = np.arange(NZ) * CELL

        cur_ep = rec.get("epoch")
        restarted = (
            cur_ep is not None
            and (int(cur_ep) <= 1 or any((r.get("epoch") or -1) >= cur_ep for r in self.hist))
        )
        existing_samples = (self.meta or {}).get("samples") or []
        tags_changed = (
            sample_labels is not None
            and len(existing_samples) == n_samples
            and any(
                existing_samples[i].get("tag") != (str(sample_labels[i]) if i < len(sample_labels) else None)
                for i in range(n_samples)
            )
        )
        needs_meta = (
            self.meta is None
            or len(existing_samples) != n_samples
            or restarted
            or tags_changed
            or (sample_labels is not None and any("tag" not in s for s in existing_samples))
        )
        if needs_meta:
            samples_meta = []
            for s_idx in range(n_samples):
                t_vol_s = vtrue[s_idx, 0].detach().cpu().numpy()
                obs_map_s = vx[s_idx, 0].detach().cpu().numpy()
                terr_m_s = vx[s_idx, 1].detach().cpu().numpy() * (NZ * CELL)
                iz_pk_s, ix_pk_s, iy_pk_s = np.unravel_index(np.argmax(np.abs(t_vol_s)), t_vol_s.shape)
                vmax_vol_s = round(max(0.1, float(np.abs(t_vol_s).max())), 3)
                item = {
                    "id": s_idx,
                    "iy": int(iy_pk_s),
                    "y_km": round(float(y_km[iy_pk_s]), 2),
                    "vmax": vmax_vol_s,
                    "truth_slice": np.round(t_vol_s[:, :, iy_pk_s], 3).tolist(),
                    "terrain": np.round(terr_m_s[:, iy_pk_s], 1).tolist(),
                    "obs_profile": np.round(obs_map_s[:, iy_pk_s], 3).tolist(),
                }
                if float(np.abs(obs_map_s).max()) < 1e-6 and float(np.abs(t_vol_s).max()) > 1e-3:
                    item["modality"] = "ftg_only"
                if sample_labels is not None and s_idx < len(sample_labels):
                    item["tag"] = str(sample_labels[s_idx])
                samples_meta.append(item)
            self.meta = {
                "nx": NX,
                "ny": NY,
                "nz": NZ,
                "cell": CELL,
                "iy": samples_meta[0]["iy"],
                "y_km": samples_meta[0]["y_km"],
                "vmax": samples_meta[0]["vmax"],
                "truth_slice": samples_meta[0]["truth_slice"],
                "terrain": samples_meta[0]["terrain"],
                "obs_profile": samples_meta[0]["obs_profile"],
                "samples": samples_meta,
            }
        if rec.get("b3_label"):
            self.meta["b3_label"] = str(rec["b3_label"])
        elif rec.get("ground_only"):
            self.meta["b3_label"] = "GRV"
        if "ground_only" in rec:
            self.meta["ground_only"] = bool(rec["ground_only"])

        # Pick validation sample 0 for matplotlib figures & legacy fields
        t_vol = vtrue[0, 0].detach().cpu().numpy()                 # (nz, nx, ny)
        p_vol = vpred[0, 0].detach().cpu().numpy()
        obs_map = vx[0, 0].detach().cpu().numpy()                  # (nx, ny)
        terr_m = vx[0, 1].detach().cpu().numpy() * (NZ * CELL)     # terrain depth [m]
        iy_pk = self.meta["samples"][0]["iy"]
        vmax_r = max(0.1, float(max(np.abs(t_vol[:, :, iy_pk]).max(), np.abs(p_vol[:, :, iy_pk]).max())))

        # Extract predictions for all tracked validation samples
        pred_slices = []
        for s_idx in range(n_samples):
            p_vol_s = vpred[s_idx, 0].detach().cpu().numpy()
            iy_s = self.meta["samples"][s_idx]["iy"]
            pred_slices.append(np.round(p_vol_s[:, :, iy_s], 3).tolist())

        # Store numerical voxel slices for the current epoch (no image files); convert NaN/Inf to null for JS safety
        rec_entry = {
            k: (None if isinstance(v, (float, np.floating)) and not bool(np.isfinite(v)) else v)
            for k, v in rec.items()
        }
        rec_entry["pred_slices"] = pred_slices
        rec_entry["vmax_pred"] = round(float(np.abs(p_vol[:, :, iy_pk]).max()), 3)
        cur_ep = rec_entry.get("epoch")
        if cur_ep is not None:
            self.hist = [r for r in self.hist if r.get("epoch", -1) < cur_ep]
        self.hist.append(rec_entry)
        self._compact_history_slices()

        payload = {"meta": self.meta, "epochs": self.hist}
        json_str = json.dumps(payload, separators=(",", ":"))
        json_path = os.path.join(self.save_dir, "training_history.json")
        json_tmp = json_path + ".tmp"
        with open(json_tmp, "w") as f:
            f.write(json_str)
        os.replace(json_tmp, json_path)
        js_path = os.path.join(self.save_dir, "training_history.js")
        js_tmp = js_path + ".tmp"
        with open(js_tmp, "w") as f:
            f.write("window.TRAINING_DATA=" + json_str + ";\n")
        os.replace(js_tmp, js_path)

        vtrue_vols = [vtrue[i, 0].detach().cpu().numpy() for i in range(n_samples)]
        vpred_vols = [vpred[i, 0].detach().cpu().numpy() for i in range(n_samples)]
        terr_xy_list = [vx[i, 1].detach().cpu().numpy() * (NZ * CELL) for i in range(n_samples)]
        obs_fields = [vx[i, 0].detach().cpu().numpy() for i in range(n_samples)]
        pred_fields = None
        if self.forward_op is not None:
            with torch.no_grad():
                pf_chunks = [self.forward_op(vpred[i:i + 8], vz[i:i + 8]) for i in range(0, n_samples, 8)]
                pf_cat = torch.cat(pf_chunks, dim=0)
                if detrend_modes is not None:
                    pf_cat = align_pred_field_to_obs_detrend(
                        pf_cat,
                        vx[:n_samples, 0:1].to(device=pf_cat.device, dtype=pf_cat.dtype),
                        list(detrend_modes)[:n_samples],
                    )
                pred_fields = [pf_cat[i, 0].detach().cpu().numpy() for i in range(n_samples)]
        write_vol3d_sidecars(
            self.save_dir, rec["epoch"], NX, NY, NZ, CELL,
            vtrue_vols, vpred_vols, terr_xy_list, self.meta["samples"],
            is_best=is_best, stride=self.vol3d_stride, write_meta=needs_meta,
            obs_fields=obs_fields, pred_fields=pred_fields,
        )

        ep = [r["epoch"] for r in self.hist]
        self.fig.clf()
        ax = self.fig.subplots(2, 3)

        def _num(r, key, default=np.nan):
            val = r.get(key)
            return float(val) if val is not None else default

        # 1. Losses (log y-axis so late fine-tuning drops remain clearly visible)
        ax[0, 0].plot(ep, [max(1e-4, _num(r, "train_loss", 1e-4)) for r in self.hist], "o-", label="Train Total")
        ax[0, 0].plot(ep, [max(1e-4, _num(r, "val_loss", 1e-4)) for r in self.hist], "s-", label="Val Total")
        ax[0, 0].plot(ep, [max(1e-4, _num(r, "data_rel_misfit", 1e-4)) for r in self.hist], "^--", label="Val Data Misfit ||Gm-d||/||d||")
        ax[0, 0].plot(ep, [max(1e-4, _num(r, "halo_opp", 0.0)) for r in self.hist], "d:", label="Val Opposite-Sign Halo")
        if any(r.get("val_coherence") is not None for r in self.hist):
            ax[0, 0].plot(ep, [max(1e-4, _num(r, "val_coherence", 1e-4)) for r in self.hist], "v-", color="#ec4899", label="Val Coherence")
        if any(r.get("train_coherence") is not None for r in self.hist):
            ax[0, 0].plot(ep, [max(1e-4, _num(r, "train_coherence", 1e-4)) for r in self.hist], "--", color="#ec4899", alpha=0.7, label="Train Coherence")
        ax[0, 0].set_yscale("log")
        ax[0, 0].set_title("Loss, Data Misfit & Opposite Halo (Log)")
        ax[0, 0].set_xlabel("Epoch")
        ax[0, 0].grid(True, which="both", alpha=0.25)
        ax[0, 0].legend(fontsize=8)

        # 2. 3D IoU & Amplitude Recovery
        is_grv = (
            (self.meta or {}).get("b3_label") == "GRV"
            or bool((self.meta or {}).get("ground_only", False))
            or any(r.get("b3_label") == "GRV" or r.get("ground_only") for r in self.hist)
        )
        ax[0, 1].plot(ep, [_num(r, "iou") for r in self.hist], "o-", color="#10b981", label="3D Volumetric IoU")
        for bkey, bcol, blbl in (
            ("val_gc_iou", "#059669", "Ground-Clean IoU"),
            ("val_hl_iou", "#8b5cf6", "Hard/Large IoU"),
            ("val_air_iou", "#06b6d4", "Ground Relief/Voids IoU" if is_grv else "Airborne Drape IoU"),
            ("val_ma_iou", "#f59e0b", "Multi-Aspect IoU"),
        ):
            if any(r.get(bkey) is not None for r in self.hist):
                ax[0, 1].plot(ep, [_num(r, bkey) for r in self.hist], ":", color=bcol, label=blbl)
        ax[0, 1].plot(ep, [_num(r, "amp_ratio") for r in self.hist], "s-", color="#3b82f6", label="Amplitude Ratio")
        if any(r.get("keel_mass_ratio") is not None for r in self.hist):
            ax[0, 1].plot(ep, [_num(r, "keel_mass_ratio") for r in self.hist], "d-", color="#ec4899", label="Keel Mass Ratio")
        ax[0, 1].plot(ep, [1.0 - _num(r, "body_l1_rel") for r in self.hist], "^--", color="#f59e0b", label="1 - Body Rel L1")
        ax[0, 1].set_ylim(0.0, 1.05)
        ax[0, 1].set_title("3D Body IoU & Amplitude Recovery")
        ax[0, 1].set_xlabel("Epoch")
        ax[0, 1].grid(True, alpha=0.3)
        ax[0, 1].legend(fontsize=8)

        # 3. Depth Centroid Error
        ax[0, 2].plot(ep, [_num(r, "centroid_dz") for r in self.hist], "o-", color="#ef4444", label="|dz centroid| [m]")
        if any(r.get("signed_centroid_dz") is not None for r in self.hist):
            ax[0, 2].plot(ep, [_num(r, "signed_centroid_dz") for r in self.hist], "s--", color="#38bdf8", label="Signed dz [m]")
            if any(r.get("pos_centroid_dz") is not None for r in self.hist):
                ax[0, 2].plot(ep, [_num(r, "pos_centroid_dz") for r in self.hist], "^:", color="#fb7185", label="Signed +dz [m]")
            if any(r.get("neg_centroid_dz") is not None for r in self.hist):
                ax[0, 2].plot(ep, [_num(r, "neg_centroid_dz") for r in self.hist], "v:", color="#60a5fa", label="Signed -dz [m]")
            ax[0, 2].axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9)
        ax[0, 2].axhline(CELL, color="#6b7280", linestyle=":", label=f"1 cell ({CELL:.0f} m)")
        ax[0, 2].set_title("3D Depth Centroid Error [m]")
        ax[0, 2].set_xlabel("Epoch")
        ax[0, 2].set_ylabel("Metres")
        ax[0, 2].grid(True, alpha=0.3)
        ax[0, 2].legend(fontsize=8)

        # 4. Surface Draped Gravity Anomaly Map
        vlim_g = max(1e-3, float(np.abs(obs_map).max()))
        im0 = ax[1, 0].imshow(obs_map.T, origin="lower", extent=[x_km[0], x_km[-1], y_km[0], y_km[-1]],
                              cmap="RdBu_r", vmin=-vlim_g, vmax=vlim_g, aspect="equal")
        ax[1, 0].axhline(y_km[iy_pk], color="k", linestyle="--", linewidth=1.0, label=f"Profile Y={y_km[iy_pk]:.2f} km")
        ax[1, 0].set_title(f"Val #0 Draped Gravity gz [mGal] (max {vlim_g:.2f})")
        ax[1, 0].set_xlabel("X [km]")
        ax[1, 0].set_ylabel("Y [km]")
        ax[1, 0].legend(loc="upper right", fontsize=8)
        self.fig.colorbar(im0, ax=ax[1, 0], fraction=0.046)

        # 5 & 6. True vs Predicted X-Z Section under Terrain Relief
        for col_idx, (sec, title) in enumerate([(t_vol[:, :, iy_pk], "Ground Truth Density [g/cm³]"),
                                                (p_vol[:, :, iy_pk], f"Swin-3D Prediction (Epoch {rec['epoch']})")]):
            a = ax[1, 1 + col_idx]
            im = a.imshow(sec, origin="upper", extent=[x_km[0], x_km[-1], z_m[-1] + CELL, 0.0],
                          cmap="coolwarm", vmin=-vmax_r, vmax=vmax_r, aspect="auto")
            a.fill_between(x_km, 0.0, terr_m[:, iy_pk], color="#d1d5db", alpha=0.85, label="Air above relief")
            a.plot(x_km, terr_m[:, iy_pk], color="#111827", linewidth=1.5, label="Terrain surface")
            a.set_title(title)
            a.set_xlabel("X [km]")
            a.set_ylabel("Depth below grid top [m]")
            a.legend(loc="lower right", fontsize=8)
            self.fig.colorbar(im, ax=a, fraction=0.046)

        out_png = os.path.join(self.save_dir, "training_monitor.png")
        tmp_png = out_png + ".tmp.png"
        self.fig.savefig(tmp_png, format="png", dpi=130)
        os.replace(tmp_png, out_png)

        if self.gui:
            self.fig.canvas.draw_idle()
            self.plt.pause(0.05)
