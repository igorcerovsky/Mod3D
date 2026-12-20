"""Interactive HTML5/WebGL2 training dashboard for Phase-1 (`p1`) Polyhedral Neural Amoeba.

Reuses Mod3D's battle-tested WebGL2 3D volume/relief raycaster, linked 2D+3D E-W/S-N profile,
4-panel Residual + 2D Surface Gravity Field viewer, Light/Dark theme, and ``file://`` live polling
from ``.inv/python/dashboard.py`` + ``vol3d_io.py``, while adapting KPI cards, expandable SVG
charts, weighted loss breakdowns, and adding an interactive **Amoeba Step (`t=0 Seed .. t=T |
Polish | Play Grow`)** trajectory player and analytical body inspector.

Can be used both:
  1. Directly inside ``train_p1.py`` via ``PolyhedralDashboardMonitor``; and
  2. Standalone on any existing or actively running ``checkpoints_p1`` folder (zero MPS impact)::

        .inv/python/.venv/bin/python .inv/polyhedral/dashboard_p1.py \\
            --sync-dir .inv/polyhedral/checkpoints_p1 [--watch]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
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
    encode_vol3d_rle_b64,
    write_vol3d_sidecars,
)

from polyhedral.amoeba import AmoebaConfig, amoeba_batch_forward_gz, rasterize_decoded_amoeba
from polyhedral.dataset_p1 import PolyhedralSceneDataset, synthesize_p1_batch
from polyhedral.model_p1 import PolyhedralAmoebaNet, polish_amoeba_state

NX, NY, NZ = 64, 64, 32
CELL_M = 50.0


def _replace_once(src: str, target: str, replacement: str, label: str) -> str:
    cnt = src.count(target)
    if cnt != 1:
        raise RuntimeError(f"dashboard_p1 anchor '{label}' matched {cnt} times (expected 1)")
    return src.replace(target, replacement, 1)


def _replace_block(src: str, start_marker: str, end_marker: str, replacement: str, label: str) -> str:
    i0 = src.find(start_marker)
    if i0 < 0:
        raise RuntimeError(f"dashboard_p1 start anchor '{label}' not found")
    i1 = src.find(end_marker, i0 + len(start_marker))
    if i1 < 0:
        raise RuntimeError(f"dashboard_p1 end anchor '{label}' not found")
    return src[:i0] + replacement + src[i1:]


def build_p1_dashboard_html(refresh_sec: int = 30) -> str:
    """Build the standalone interactive ``p1`` Polyhedral Neural Amoeba training dashboard HTML."""
    html = _voxel_dashboard.build_dashboard_html(demo_mode=False, refresh_sec=refresh_sec)

    # 1. Title & Header branding
    html = _replace_once(
        html,
        "<title>Mod3D .inv \u2014 Interactive Voxel Training Monitor</title>",
        "<title>Mod3D .inv \u2014 p1 Polyhedral Neural Amoeba Monitor</title>",
        "page_title",
    )
    html = _replace_once(
        html,
        '<h1>Mod3D .inv &mdash; Swin 3D Voxel Inversion Monitor <span class="tag">Direct Numerical Voxel Rendering</span></h1>',
        '<h1>Mod3D .inv &mdash; p1 Polyhedral Neural Amoeba Monitor <span class="tag">Analytical Pohanka Facets &bull; Grow/Shrink Amoeba</span></h1>',
        "header_h1",
    )
    html = _replace_once(
        html,
        '<h3>Swin-3D Inversion Prediction <span class="badge" id="predEpochBadge">Epoch --</span></h3>',
        '<h3>p1 Polyhedral Amoeba Prediction <span class="badge" id="predEpochBadge">Epoch --</span></h3>',
        "pred_title",
    )

    # 2. p1-native KPI cards (with direction arrows and hover tooltips)
    p1_metrics_html = """<div class="metrics-grid">
  <div class="metric-card" title="Total deep-supervised training objective across amoeba steps t=0..T (lower is better)."><div class="metric-name">Train Loss <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mTrainLoss">--</div></div>
  <div class="metric-card" title="Total deep-supervised validation objective across fixed polyhedral scenes (lower is better)."><div class="metric-name">Val Loss <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mValLoss">--</div></div>
  <div class="metric-card" title="Composite checkpoint selection score: 0.50*IoU + 0.30*(1 - hardMisfit) + 0.20*(1 - rhoMAE) (higher is better)."><div class="metric-name">Selection Score <span class="metric-dir">&uarr;</span></div><div class="metric-value" id="mSelScore" style="color:var(--green);">--</div></div>
  <div class="metric-card" title="Final analytical Pohanka surface gravity misfit ||Pred gz - Clean gz|| / ||Clean gz|| (lower is better).&#10;Shows hard-gated export misfit (or t=T soft misfit on legacy epochs) and polished misfit when enabled."><div class="metric-name">Pohanka Misfit <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mDataMisfit" style="color:var(--purple);">--</div></div>
  <div class="metric-card" title="Sign-aware 3D volumetric IoU of rasterized polyhedra on Mod3D's 64x64x32 (50 m) grid (higher is better).&#10;Shows Neural IoU (and / Polish IoU when analytical Pohanka polish is active)."><div class="metric-name">3D IoU <span class="metric-dir">&uarr;</span></div><div class="metric-value" id="mIoU" style="color:var(--green);">--</div></div>
  <div class="metric-card" title="Exact active body count accuracy on validation scenes at existence threshold p >= 0.5 (higher is better)."><div class="metric-name">Body Count Acc <span class="metric-dir">&uarr;</span></div><div class="metric-value" id="mAmpRatio" style="color:var(--accent);">--</div></div>
  <div class="metric-card" title="Hungarian-matched 3D centroid horizontal (xy) and vertical depth (|dz|) error in meters (lower is better)."><div class="metric-name">Centroid xy / |dz| <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mCentroidDz" style="color:var(--red);">--</div></div>
  <div class="metric-card" title="Mean absolute error of constant per-body density contrast |rho_pred - rho_true| in g/cm^3 (lower is better)."><div class="metric-name">Density MAE <span class="metric-dir">&darr;</span></div><div class="metric-value" id="mHaloOpp" style="color:var(--amber);">--</div></div>
</div>"""
    html = _replace_block(
        html,
        '<div class="metrics-grid">',
        '\n\n<div class="canvas-container" id="canvasContainer">',
        p1_metrics_html,
        "metrics_grid",
    )

    # 3. Interactive Amoeba Step toolbar + Analytical Polyhedral Body Info bar inside the 3D/2D viewer
    amoeba_bar_html = """  <div class="vol3d-toolbar" id="p1AmoebaBar" style="margin-top:6px;justify-content:space-between;display:none;">
    <div class="vol3d-group" style="gap:4px;">
      <span style="font-weight:700;color:var(--accent);" title="Inspect how each compact t=0 seed grows or shrinks across steps t=1..T to fit the analytical Pohanka field">Amoeba Step:</span>
      <span id="p1StepBtns" style="display:inline-flex;align-items:center;gap:3px;flex-wrap:wrap;"></span>
      <button type="button" class="vol3d-btn" id="btnP1GrowPlay" title="Animate amoeba growing/shrinking from t=0 Seed to Final &amp; Polish">&#9654; Grow</button>
    </div>
    <div id="p1BodyInfoPill" class="hover-pill" style="font-size:0.74rem;max-width:65%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="Active analytical polyhedral bodies for the selected validation scene and amoeba step">Polyhedra: --</div>
  </div>
"""
    html = _replace_once(
        html,
        '  <div class="voxel-grid-card" id="voxelCardGrid">',
        amoeba_bar_html + '\n  <div class="voxel-grid-card" id="voxelCardGrid">',
        "amoeba_bar",
    )

    # 4. p1-native Charts Grid (6 focused cards + wide weighted loss components card)
    p1_charts_html = """<div class="charts-grid">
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
      <span class="chart-title-dbl" data-expand-chart="Misfit" title="Double-click to toggle full-size view">Amoeba Grow/Shrink Pohanka Misfit (t=0 &rarr; T)</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Misfit" aria-expanded="false" aria-label="Expand Amoeba Misfit chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbMisfit" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legMisfit" class="chart-legend"></div>
    <svg id="svgMisfit" class="chart-svg"></svg>
  </div>
  <div id="cardIoU" class="chart-card" data-chart-id="IoU">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="IoU" title="Double-click to toggle full-size view">3D Volumetric IoU &amp; Body Count [0..1]</span>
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
      <span class="chart-title-dbl" data-expand-chart="LithoUnc" title="Double-click to toggle full-size view">Constant Body Density Recovery [g/cm&sup3;]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="LithoUnc" aria-expanded="false" aria-label="Expand Body Density chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbLithoUnc" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legLithoUnc" class="chart-legend"></div>
    <svg id="svgLithoUnc" class="chart-svg"></svg>
  </div>
  <div id="cardDz" class="chart-card" data-chart-id="Dz">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Dz" title="Double-click to toggle full-size view">3D Centroid Error (xy &amp; |dz|) [m]</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Dz" aria-expanded="false" aria-label="Expand Centroid Error chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbDz" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legDz" class="chart-legend"></div>
    <svg id="svgDz" class="chart-svg"></svg>
  </div>
  <div id="cardRatio" class="chart-card" data-chart-id="Ratio">
    <h4>
      <span class="chart-title-dbl" data-expand-chart="Ratio" title="Double-click to toggle full-size view">Geometry, Existence &amp; Schedule</span>
      <span class="chart-compact-actions">
        <span class="chart-hint">Click to seek &bull; Dbl-click to expand</span>
        <button type="button" class="playback-btn chart-expand-btn" data-expand-chart="Ratio" aria-expanded="false" aria-label="Expand Geometry &amp; Schedule chart" title="Expand full size (or double-click chart)">&#x2922;</button>
      </span>
      <span id="tbRatio" class="chart-exp-toolbar"></span>
    </h4>
    <div id="legRatio" class="chart-legend"></div>
    <svg id="svgRatio" class="chart-svg"></svg>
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
    html = _replace_block(
        html,
        '<div class="charts-grid">',
        '\n\n<div class="shortcut-footer">',
        p1_charts_html,
        "charts_grid",
    )

    # 5. Update KPI card population inside showEpoch(idx)
    old_kpi_js = """      if (mDataMisfit) mDataMisfit.textContent = entry.data_rel_misfit != null ? (entry.data_rel_misfit * 100).toFixed(1) + '%' : '--';
      if (mIoU) mIoU.textContent = entry.iou != null ? (entry.iou * 100).toFixed(1) + '%' : '--';
      if (mCentroidDz) mCentroidDz.textContent = entry.centroid_dz != null ? Math.round(entry.centroid_dz) + ' m' : '--';
      if (mAmpRatio) mAmpRatio.textContent = entry.amp_ratio != null ? entry.amp_ratio.toFixed(2) : '--';
      if (mHaloOpp) mHaloOpp.textContent = entry.halo_opp != null ? entry.halo_opp.toFixed(3) : '--';"""
    new_kpi_js = """      if (mDataMisfit) {
        const mis = (entry.val_misfit_hard != null && isFinite(entry.val_misfit_hard)) ? entry.val_misfit_hard : entry.data_rel_misfit;
        const pol = (entry.val_polish_misfit != null && isFinite(entry.val_polish_misfit)) ? ` (${(entry.val_polish_misfit * 100).toFixed(1)}%)` : '';
        mDataMisfit.textContent = (mis != null && isFinite(mis)) ? (mis * 100).toFixed(1) + '%' + pol : '--';
      }
      if (mIoU) {
        const iouV = entry.iou;
        const polIou = (entry.val_polish_iou != null && isFinite(entry.val_polish_iou)) ? ` (${(entry.val_polish_iou * 100).toFixed(1)}%)` : '';
        mIoU.textContent = (iouV != null && isFinite(iouV)) ? (iouV * 100).toFixed(1) + '%' + polIou : '--';
      }
      if (mCentroidDz) {
        const xyStr = (entry.val_ctr_xy != null && isFinite(entry.val_ctr_xy)) ? Math.round(entry.val_ctr_xy) : '--';
        const dzStr = (entry.centroid_dz != null && isFinite(entry.centroid_dz)) ? Math.round(entry.centroid_dz) : '--';
        mCentroidDz.textContent = `${xyStr} / ${dzStr} m`;
      }
      if (mAmpRatio) mAmpRatio.textContent = (entry.val_cnt_acc != null && isFinite(entry.val_cnt_acc)) ? (entry.val_cnt_acc * 100).toFixed(0) + '%' : '--';
      if (mHaloOpp) mHaloOpp.textContent = (entry.val_rho_mae != null && isFinite(entry.val_rho_mae)) ? entry.val_rho_mae.toFixed(3) : '--';
      if (typeof syncP1AmoebaToolbar === 'function') syncP1AmoebaToolbar();"""
    html = _replace_once(html, old_kpi_js, new_kpi_js, "kpi_update_js")

    # 6. Protect p1 step cache entries inside pruneVol3dEpochsStore + hook resolveVol3dEpoch & updateVol3dStatusPill
    html = _replace_once(
        html,
        "      if (!keep.has(k)) delete store[k];",
        "      const baseK = String(parseInt(k, 10));\n      if (!keep.has(k) && !keep.has(baseK)) delete store[k];",
        "prune_vol3d_steps",
    )
    html = _replace_once(
        html,
        "  function resolveVol3dEpoch(sliderEp, preferTarget = false) {",
        """  let p1ActiveStep = 'final';
  let p1GrowTimer = null;

  function resolveVol3dEpoch(sliderEp, preferTarget = false) {
    const baseEp = _resolveVol3dBaseEpoch(sliderEp, preferTarget);
    if (preferTarget || baseEp == null || p1ActiveStep === 'final') return baseEp;
    const store = window.VOL3D_EPOCHS || {};
    const rec = store[baseEp];
    if (rec && rec.p1_steps && rec.p1_steps[p1ActiveStep]) {
      const stepKey = `${baseEp} \u00b7 ${p1ActiveStep}`;
      if (!store[stepKey] || store[stepKey]._srcEpoch !== rec.epoch || store[stepKey]._srcObj !== rec.p1_steps[p1ActiveStep]) {
        const sObj = rec.p1_steps[p1ActiveStep];
        store[stepKey] = Object.assign({ epoch: rec.epoch, _srcEpoch: rec.epoch, _srcObj: sObj }, sObj);
      }
      return stepKey;
    }
    return baseEp;
  }

  function _resolveVol3dBaseEpoch(sliderEp, preferTarget = false) {""",
        "resolve_vol3d_step_hook",
    )
    html = _replace_once(
        html,
        """    if (hasPred) {
      if (ep3dKey != null && ep3dKey !== sliderEp) {
        const label = vol3dOpts.epMode === 'best' ? 'Best' : (vol3dOpts.epMode === 'latest' ? 'Latest' : '\u2264 ' + sliderEp);
        vol3dStatusPill.style.display = 'inline-block';
        vol3dStatusPill.textContent = vol3dOpts.epMode === 'match' ? `3D: Ep ${ep3dKey} (${label})` : `3D: ${label} Ep ${ep3dKey}`;
        vol3dStatusPill.onclick = () => {
          const epochs = getEpochs();
          const found = epochs.findIndex(e => (e.epoch || 0) === ep3dKey);
          if (found >= 0) { stopPlayback(); showEpoch(found); }
        };""",
        """    if (hasPred) {
      const ep3dNum = parseInt(String(ep3dKey), 10);
      if (ep3dKey != null && ep3dNum !== sliderEp) {
        const label = vol3dOpts.epMode === 'best' ? 'Best' : (vol3dOpts.epMode === 'latest' ? 'Latest' : '\u2264 ' + sliderEp);
        vol3dStatusPill.style.display = 'inline-block';
        vol3dStatusPill.textContent = vol3dOpts.epMode === 'match' ? `3D: Ep ${ep3dKey} (${label})` : `3D: ${label} Ep ${ep3dKey}`;
        vol3dStatusPill.onclick = () => {
          const epochs = getEpochs();
          const found = epochs.findIndex(e => (e.epoch || 0) === ep3dNum);
          if (found >= 0) { stopPlayback(); showEpoch(found); }
        };""",
        "status_pill_step_num",
    )

    # 7. Replace METRIC_META, CHART_DEFS, and getLossCompSeriesDefs with p1-native metrics
    p1_metric_meta_js = """const METRIC_META = {
    train_loss: { dir: '\u2193', tip: 'Total deep-supervised training objective across amoeba steps t=0..T (lower is better).' },
    val_loss: { dir: '\u2193', tip: 'Total deep-supervised validation objective across fixed polyhedral scenes (lower is better).' },
    val_misfit_t0: { dir: '\u2193', tip: 'Step t=0 compact ellipsoidal seed Pohanka gravity misfit ||Pred gz - Clean gz|| / ||Clean gz||.' },
    val_misfit_t1: { dir: '\u2193', tip: 'Step t=1 Pohanka gravity misfit after 1st closed-loop grow/shrink update.' },
    val_misfit_t2: { dir: '\u2193', tip: 'Step t=2 Pohanka gravity misfit after 2nd closed-loop grow/shrink update.' },
    val_misfit_t3: { dir: '\u2193', tip: 'Step t=3 Pohanka gravity misfit after 3rd closed-loop grow/shrink update.' },
    val_misfit_t4: { dir: '\u2193', tip: 'Step t=4 final neural amoeba Pohanka gravity misfit (lower is better).' },
    val_misfit_t5: { dir: '\u2193', tip: 'Step t=5 neural amoeba Pohanka gravity misfit (lower is better).' },
    val_misfit_t6: { dir: '\u2193', tip: 'Step t=6 neural amoeba Pohanka gravity misfit (lower is better).' },
    val_misfit_hard: { dir: '\u2193', tip: 'Hard-gated export Pohanka misfit (active bodies with p >= 0.5 at full constant density, lower is better).' },
    val_polish_misfit: { dir: '\u2193', tip: 'Pohanka gravity misfit after optional post-inference analytical Adam polish (lower is better).' },
    data_rel_misfit: { dir: '\u2193', tip: 'Final step Pohanka surface gravity misfit ||Pred gz - Clean gz|| / ||Clean gz|| (lower is better).' },
    iou: { dir: '\u2191', tip: 'Sign-aware 3D volumetric IoU of rasterized polyhedra on 64x64x32 (50 m) grid (higher is better).' },
    val_polish_iou: { dir: '\u2191', tip: '3D volumetric IoU after post-inference analytical Pohanka polish (higher is better).' },
    val_cnt_acc: { dir: '\u2191', tip: 'Exact body count accuracy on validation scenes at existence gate p >= 0.5 (higher is better).' },
    selection_score: { dir: '\u2191', tip: 'Composite checkpoint selection score: 0.50*IoU + 0.30*(1 - misfit) + 0.20*(1 - rhoMAE) (higher is better).' },
    val_rho_mae: { dir: '\u2193', tip: 'Mean absolute error of constant body density |rho_pred - rho_true| [g/cm^3] on matched bodies (lower is better).' },
    val_rho_loss: { dir: '\u2193', tip: 'Validation Smooth-L1 density contrast loss on Hungarian-matched bodies (lower is better).' },
    centroid_dz: { dir: '\u2193', tip: 'Mean vertical centroid error |z_pred - z_true| [m] on matched bodies (lower is better; 1 Mod3D voxel = 50 m).' },
    val_ctr_xy: { dir: '\u2193', tip: 'Mean horizontal centroid distance hypot(dx, dy) [m] on matched bodies (lower is better).' },
    val_geom: { dir: '\u2193', tip: 'Validation 3D matched polyhedral geometry loss (centroid, slice depths/XY, Fourier radii, log-volume).' },
    val_exist: { dir: '\u2193', tip: 'Validation slot existence binary cross-entropy loss (lower is better).' },
    lambda_binary: { dir: '\u2192', tip: 'Scheduled weight of the p(1-p) existence-binarization penalty.' },
    lr_milli: { dir: '\u2192', tip: 'Learning rate scaled by 1e3 (e.g. 0.30 = 3.0e-4).' },
    total: { dir: '\u2193', tip: 'Sum of all active weighted p1 loss terms.' },
    data: { dir: '\u2193', tip: 'Weighted analytical Pohanka surface gravity misfit (L2 + 0.35*L1).' },
    geom: { dir: '\u2193', tip: 'Weighted matched 3D polyhedral geometry loss (centroid, slices, radii, log-volume).' },
    rho: { dir: '\u2193', tip: 'Weighted constant body density Smooth-L1 loss.' },
    exist: { dir: '\u2193', tip: 'Weighted slot existence BCE loss.' },
    salience: { dir: '\u2193', tip: 'Weighted CenterNet Gaussian heatmap BCE supervising 2D NMS anchor salience.' },
    smooth: { dir: '\u2193', tip: 'Weighted Fourier harmonic + slice curvature geological smoothness penalty.' },
    repulse: { dir: '\u2193', tip: 'Weighted pairwise centroid repulsion preventing active amoebas from overlapping.' },
    prior: { dir: '\u2193', tip: 'Weighted out-of-bounds penalty outside user [rho_min, rho_max] prior.' },
    mono: { dir: '\u2193', tip: 'Weighted monotonic step-improvement penalty preventing late-step overshoot.' },
    binary: { dir: '\u2193', tip: 'Weighted p(1-p) existence binarization penalty.' }
  };

"""
    html = _replace_block(html, "const METRIC_META = {", "  function getMetricMeta(", p1_metric_meta_js, "metric_meta")

    p1_chart_defs_js = """const CHART_DEFS = [
    {
      id: 'Loss', cardId: 'cardLoss', svgId: 'svgLoss', legId: 'legLoss', tbId: 'tbLoss',
      defaultLog: true, compactMin: null, compactMax: null, fmt: 'num',
      getSeries: (pal) => [
        { key: 'train_loss', color: pal.lossColor, label: 'Train Loss' },
        { key: 'val_loss', color: pal.valColor, label: 'Val Loss' }
      ]
    },
    {
      id: 'Misfit', cardId: 'cardMisfit', svgId: 'svgMisfit', legId: 'legMisfit', tbId: 'tbMisfit',
      defaultLog: false, compactMin: 0.0, compactMax: null, fmt: 'num3',
      getSeries: (pal) => [
        { key: 'val_misfit_t0', color: '#94a3b8', label: 't=0 Seed', dash: true },
        { key: 'val_misfit_t1', color: '#f59e0b', label: 't=1', dash: true },
        { key: 'val_misfit_t2', color: '#38bdf8', label: 't=2', dash: true },
        { key: 'val_misfit_t3', color: '#818cf8', label: 't=3', dash: true },
        { key: 'val_misfit_t4', color: pal.misfitColor, label: 't=4' },
        { key: 'val_misfit_t5', color: '#a855f7', label: 't=5' },
        { key: 'val_misfit_t6', color: '#ec4899', label: 't=6' },
        { key: 'val_misfit_hard', color: pal.valColor, label: 'Hard-Gated' },
        { key: 'val_polish_misfit', color: '#14b8a6', label: 'Polished', dash: true }
      ]
    },
    {
      id: 'IoU', cardId: 'cardIoU', svgId: 'svgIoU', legId: 'legIoU', tbId: 'tbIoU',
      defaultLog: false, compactMin: 0.0, compactMax: 1.0, softBounds: true, fmt: 'num3',
      getSeries: (pal) => [
        { key: 'iou', color: pal.valColor, label: '3D IoU' },
        { key: 'val_polish_iou', color: '#14b8a6', label: 'Polished IoU', dash: true },
        { key: 'val_cnt_acc', color: pal.lossColor, label: 'Body Count Acc' },
        { key: 'selection_score', color: '#8b5cf6', label: 'Sel Score', dash: true }
      ]
    },
    {
      id: 'LithoUnc', cardId: 'cardLithoUnc', svgId: 'svgLithoUnc', legId: 'legLithoUnc', tbId: 'tbLithoUnc',
      defaultLog: false, compactMin: 0.0, compactMax: null, fmt: 'num3',
      getSeries: (pal) => [
        { key: 'val_rho_mae', color: '#f59e0b', label: 'Density MAE' },
        { key: 'val_rho_loss', color: '#fb7185', label: 'Rho Smooth-L1', dash: true }
      ]
    },
    {
      id: 'Dz', cardId: 'cardDz', svgId: 'svgDz', legId: 'legDz', tbId: 'tbDz',
      defaultLog: false, compactMin: 0.0, compactMax: null, fmt: 'm',
      getSeries: (pal) => [
        { key: 'centroid_dz', color: pal.dzColor, label: 'Centroid |dz| [m]' },
        { key: 'val_ctr_xy', color: pal.lossColor, label: 'Centroid xy [m]' }
      ]
    },
    {
      id: 'Ratio', cardId: 'cardRatio', svgId: 'svgRatio', legId: 'legRatio', tbId: 'tbRatio',
      defaultLog: false, compactMin: 0.0, compactMax: null, fmt: 'num3',
      getSeries: (pal) => [
        { key: 'val_geom', color: pal.lossColor, label: 'Val Geom' },
        { key: 'val_exist', color: '#10b981', label: 'Val Exist BCE' },
        { key: 'lr_milli', color: '#a855f7', label: 'LR x1e3', dash: true },
        { key: 'lambda_binary', color: '#f59e0b', label: 'Binary Weight', dash: true }
      ]
    }
  ];

"""
    html = _replace_block(html, "const CHART_DEFS = [", "  const CHART_DEF_MAP =", p1_chart_defs_js, "chart_defs")

    p1_loss_comp_js = """function getLossCompSeriesDefs() {
    const pfx = (compSplit === 'train') ? 'train_wloss_' : 'val_wloss_';
    const totKey = (compSplit === 'train') ? 'train_loss' : 'val_loss';
    return [
      { key: totKey, id: 'total', color: '#94a3b8', label: (compSplit === 'train') ? 'Train Total' : 'Val Total', dash: true, isTotal: true },
      { key: pfx + 'data', id: 'data', color: '#ef4444', label: 'Data (Pohanka gz)' },
      { key: pfx + 'geom', id: 'geom', color: '#3b82f6', label: '3D Geometry' },
      { key: pfx + 'rho', id: 'rho', color: '#f59e0b', label: 'Density (rho)' },
      { key: pfx + 'exist', id: 'exist', color: '#10b981', label: 'Existence BCE' },
      { key: pfx + 'salience', id: 'salience', color: '#06b6d4', label: 'Salience Heatmap' },
      { key: pfx + 'smooth', id: 'smooth', color: '#ec4899', label: 'Smoothness' },
      { key: pfx + 'repulse', id: 'repulse', color: '#8b5cf6', label: 'Repulsion' },
      { key: pfx + 'prior', id: 'prior', color: '#eab308', label: 'Prior Bounds' },
      { key: pfx + 'mono', id: 'mono', color: '#14b8a6', label: 'Monotonic Step' },
      { key: pfx + 'binary', id: 'binary', color: '#f97316', label: 'Binary Gate' }
    ];
  }

"""
    html = _replace_block(
        html,
        "function getLossCompSeriesDefs() {",
        "  function renderLossCompLegend(",
        p1_loss_comp_js,
        "loss_comp_defs",
    )

    # 8. Inject p1 Amoeba Step toolbar controller + Grow animation right before init()
    p1_step_controller_js = """  function getP1CurrentBaseRec() {
    const epochs = getEpochs();
    const entry = (currentIndex >= 0 && epochs[currentIndex]) ? epochs[currentIndex] : null;
    const sliderEp = entry ? (entry.epoch != null ? entry.epoch : (currentIndex + 1)) : 1;
    const baseEp = _resolveVol3dBaseEpoch(sliderEp, false);
    const store = window.VOL3D_EPOCHS || {};
    return (baseEp != null && store[baseEp]) ? store[baseEp] : null;
  }

  function stopP1GrowAnim() {
    if (p1GrowTimer) { clearInterval(p1GrowTimer); p1GrowTimer = null; }
    const btn = document.getElementById('btnP1GrowPlay');
    if (btn) { btn.classList.remove('active'); btn.innerHTML = '&#9654; Grow'; }
  }

  function setP1AmoebaStep(stepKey) {
    p1ActiveStep = stepKey || 'final';
    syncP1AmoebaToolbar();
    field2dLastRenderKey = '';
    if (currentIndex >= 0) {
      renderCurrentVoxelData();
      renderProfileCanvas();
    }
  }

  function syncP1AmoebaToolbar() {
    const bar = document.getElementById('p1AmoebaBar');
    const wrap = document.getElementById('p1StepBtns');
    const infoPill = document.getElementById('p1BodyInfoPill');
    if (!bar || !wrap) return;
    const rec = getP1CurrentBaseRec();
    const stepsObj = (rec && rec.p1_steps && typeof rec.p1_steps === 'object') ? rec.p1_steps : null;
    if (!stepsObj) {
      bar.style.display = 'none';
      return;
    }
    bar.style.display = 'flex';
    const sortStepKeys = (obj) => Object.keys(obj).filter(k => k !== 'polish').sort((a, b) => {
      const na = parseInt(a.replace(/^t/, ''), 10);
      const nb = parseInt(b.replace(/^t/, ''), 10);
      if (!isNaN(na) && !isNaN(nb)) return na - nb;
      return a.localeCompare(b);
    });
    const allKeys = sortStepKeys(stepsObj);
    const hasPol = Object.prototype.hasOwnProperty.call(stepsObj, 'polish');
    const btnSpecs = [];
    for (const k of allKeys) {
      btnSpecs.push({ key: k, label: k === 't0' ? 't=0 Seed' : k.replace(/^t/, 't=') });
    }
    btnSpecs.push({ key: 'final', label: 'Final' });
    if (hasPol) btnSpecs.push({ key: 'polish', label: 'Polish' });

    const sig = btnSpecs.map(b => b.key).join(',');
    if (wrap.dataset.sig !== sig) {
      wrap.dataset.sig = sig;
      wrap.innerHTML = btnSpecs.map(b =>
        `<button type="button" class="vol3d-btn" data-p1-step="${b.key}">${b.label}</button>`
      ).join('');
      wrap.querySelectorAll('[data-p1-step]').forEach(btn => {
        btn.addEventListener('click', () => {
          stopP1GrowAnim();
          setP1AmoebaStep(btn.getAttribute('data-p1-step'));
        });
      });
    }
    wrap.querySelectorAll('[data-p1-step]').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-p1-step') === p1ActiveStep);
    });

    if (infoPill) {
      const activeObj = (p1ActiveStep === 'final') ? rec : (stepsObj[p1ActiveStep] || rec);
      const bList = (activeObj && Array.isArray(activeObj.p1_bodies)) ? activeObj.p1_bodies[currentSampleIndex] : null;
      const misVal = (activeObj && Array.isArray(activeObj.p1_misfits)) ? activeObj.p1_misfits[currentSampleIndex] : null;
      const stepLbl = p1ActiveStep === 'final' ? 'Final' : (p1ActiveStep === 't0' ? 't=0 Seed' : p1ActiveStep);
      if (Array.isArray(bList)) {
        const bodyTxt = bList.length
          ? bList.map((b, i) => `B${i} ${b.rho >= 0 ? '+' : ''}${b.rho.toFixed(2)} (z=${b.z0}..${b.z1}m, r=${b.r}m)`).join(' \u2022 ')
          : '0 active bodies';
        const misTxt = (misVal != null && isFinite(misVal)) ? ` \u2022 Misfit ${(misVal * 100).toFixed(1)}%` : '';
        infoPill.textContent = `${stepLbl}: ${bList.length} polyhedra \u2022 ${bodyTxt}${misTxt}`;
        infoPill.title = infoPill.textContent;
      } else {
        infoPill.textContent = `Step: ${stepLbl}`;
      }
    }
  }

  const btnP1GrowPlay = document.getElementById('btnP1GrowPlay');
  if (btnP1GrowPlay) {
    btnP1GrowPlay.addEventListener('click', () => {
      if (p1GrowTimer) { stopP1GrowAnim(); return; }
      const rec = getP1CurrentBaseRec();
      const stepsObj = (rec && rec.p1_steps) ? rec.p1_steps : null;
      if (!stepsObj) return;
      const seq = Object.keys(stepsObj).filter(k => k !== 'polish').sort((a, b) => {
        const na = parseInt(a.replace(/^t/, ''), 10);
        const nb = parseInt(b.replace(/^t/, ''), 10);
        return (!isNaN(na) && !isNaN(nb)) ? (na - nb) : a.localeCompare(b);
      });
      seq.push('final');
      if (stepsObj.polish) seq.push('polish');
      let pos = seq.indexOf(p1ActiveStep);
      btnP1GrowPlay.classList.add('active');
      btnP1GrowPlay.innerHTML = '&#10074;&#10074; Stop';
      const advance = () => {
        pos = (pos + 1) % seq.length;
        setP1AmoebaStep(seq[pos]);
      };
      advance();
      p1GrowTimer = setInterval(advance, 1100);
    });
  }

  init();
})();"""
    html = _replace_once(html, "  init();\n})();", p1_step_controller_js, "p1_step_controller")

    # Sync body pill whenever sample changes or 3D sidecar loads
    html = _replace_once(
        html,
        "    renderCurrentVoxelData();\n    renderProfileCanvas();\n  }\n\n  function updateMetaDisplay()",
        "    renderCurrentVoxelData();\n    renderProfileCanvas();\n    if (typeof syncP1AmoebaToolbar === 'function') syncP1AmoebaToolbar();\n  }\n\n  function updateMetaDisplay()",
        "sync_on_sample_change",
    )
    html = _replace_once(
        html,
        "      const onSidecarLoaded = () => {\n        pruneVol3dEpochsStore();",
        "      const onSidecarLoaded = () => {\n        pruneVol3dEpochsStore();\n        if (typeof syncP1AmoebaToolbar === 'function') syncP1AmoebaToolbar();",
        "sync_on_sidecar_loaded",
    )
    return html


def _upsample_2d_to_64(arr_b1hw: torch.Tensor) -> np.ndarray:
    """Bilinearly resample (B, 1, H, W) terrain or gravity map to (B, 64, 64) float32 numpy."""
    if arr_b1hw.shape[-2:] != (NX, NY):
        arr_b1hw = F.interpolate(arr_b1hw.float(), size=(NX, NY), mode="bilinear", align_corners=True)
    return arr_b1hw[:, 0].detach().cpu().numpy().astype(np.float32)


def _describe_gt_scene(gt_dec: dict[str, torch.Tensor], gt_mask: torch.Tensor, bi: int) -> str:
    """Short human-readable geological tag for a validation scene."""
    active = torch.nonzero(gt_mask[bi] > 0.5, as_tuple=False).flatten().tolist()
    if not active:
        return "0b: Host"
    parts = []
    for m in active:
        rho = float(gt_dec["rho"][bi, m].detach().cpu().item())
        z0 = float(gt_dec["z_all"][bi, m, 0].detach().cpu().item())
        z1 = float(gt_dec["z_all"][bi, m, -1].detach().cpu().item())
        if rho <= -2.15:
            lbl = "AirVoid"
        elif rho <= -1.48:
            lbl = "WaterVoid"
        elif rho <= -0.82:
            lbl = "Coal"
        elif rho < 0.0:
            lbl = "SaltDome" if (z1 - z0) >= 560.0 else "Basin"
        elif rho <= 0.82:
            lbl = "Mafic"
        else:
            lbl = "Ore"
        parts.append(f"{lbl}({rho:+.1f})")
    return f"{len(active)}b: " + " + ".join(parts)


def _sanitize_for_json(obj):
    if isinstance(obj, float) or isinstance(obj, np.floating):
        return float(obj) if bool(np.isfinite(obj)) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _safe_json_dumps(obj) -> str:
    return json.dumps(_sanitize_for_json(obj), separators=(",", ":"), allow_nan=False)


def _extract_bodies_summary(decoded: dict[str, torch.Tensor], bi: int, exist_thresh: float = 0.5) -> list[dict]:
    """Compact analytical metadata for active predicted polyhedra of sample ``bi``."""
    probs = decoded["exist_prob"][bi].detach().cpu()
    rhos = decoded["rho"][bi].detach().cpu()
    z_all = decoded["z_all"][bi].detach().cpu()
    radii = decoded["radii"][bi].detach().cpu()
    ctr = decoded["centroid"][bi].detach().cpu()
    out = []
    for k in range(probs.shape[0]):
        pk = float(probs[k])
        if not np.isfinite(pk) or pk < exist_thresh:
            continue
        vals = [float(rhos[k]), float(z_all[k, 0]), float(z_all[k, -1]), float(radii[k].mean())] + [float(ctr[k, j]) for j in range(3)]
        if not all(np.isfinite(v) for v in vals):
            continue
        out.append({
            "p": round(pk, 3),
            "rho": round(vals[0], 2),
            "z0": int(round(vals[1])),
            "z1": int(round(vals[2])),
            "r": int(round(vals[3])),
            "ctr": [int(round(vals[4 + j])) for j in range(3)],
        })
    return out


def _encode_step_bundle(
    decoded: dict[str, torch.Tensor],
    gz_pred_flat: torch.Tensor,
    clean_gz_b1hw: torch.Tensor,
    grid_h: int,
    grid_w: int,
    n_samples: int,
    sample_meta_list: list[dict],
    exist_thresh: float = 0.5,
) -> dict:
    """Encode rasterized 3D volumes, 64x64 predicted gz maps, misfits, and body summaries for one step."""
    pred_b64_list = []
    vmax_pred_list = []
    pred_field_b64_list = []
    pred_field_vmax_list = []
    bodies_list = []
    misfits_list = []

    gz_2d = gz_pred_flat[:n_samples].reshape(n_samples, 1, grid_h, grid_w)
    pf_64 = _upsample_2d_to_64(gz_2d)

    clean_f = clean_gz_b1hw[:n_samples].reshape(n_samples, -1)
    rms = clean_f.pow(2).mean(dim=1).sqrt().clamp_min(0.05)
    mis_b = ((gz_pred_flat[:n_samples] - clean_f).pow(2).mean(dim=1).sqrt() / rms).detach().cpu().tolist()

    for bi in range(n_samples):
        p_vol = rasterize_decoded_amoeba(decoded, batch_idx=bi, exist_thresh=exist_thresh, nx=NX, ny=NY, nz=NZ, cell=CELL_M).numpy()
        sm_vmax = float(sample_meta_list[bi].get("vmax", 0.6))
        vmax_s = max(0.1, sm_vmax, float(np.abs(p_vol).max()))
        p_b64, vmax_p = encode_vol3d_rle_b64(p_vol, vmax=vmax_s)
        pred_b64_list.append(p_b64)
        vmax_pred_list.append(vmax_p)

        pf_b64, pf_vmax = encode_field2d_i16_b64(pf_64[bi])
        pred_field_b64_list.append(pf_b64)
        pred_field_vmax_list.append(pf_vmax)
        bodies_list.append(_extract_bodies_summary(decoded, bi, exist_thresh=exist_thresh))
        misfits_list.append(round(float(mis_b[bi]), 4))

    return {
        "vmax_preds": vmax_pred_list,
        "pred_b64": pred_b64_list,
        "pred_field_b64": pred_field_b64_list,
        "pred_field_vmax": pred_field_vmax_list,
        "p1_bodies": bodies_list,
        "p1_misfits": misfits_list,
    }


def _map_p1_history_record(rec: dict) -> dict:
    """Map ``history_p1.json`` keys onto the dashboard schema (preserving all original ``val_*`` keys)."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, (float, np.floating)) and not bool(np.isfinite(v)):
            out[k] = None
        else:
            out[k] = v
    # Standard dashboard aliases
    if "val_loss" in out:
        out["val_loss"] = out["val_loss"]
    if "val_sel" in out and "selection_score" not in out:
        out["selection_score"] = out["val_sel"]
    if "val_iou_3d" in out and "iou" not in out:
        out["iou"] = out["val_iou_3d"]
    if "val_ctr_dz" in out and "centroid_dz" not in out:
        out["centroid_dz"] = out["val_ctr_dz"]
    if "data_rel_misfit" not in out:
        # Pick highest t step or hard misfit
        if out.get("val_misfit_hard") is not None:
            out["data_rel_misfit"] = out["val_misfit_hard"]
        else:
            t_keys = sorted(
                (int(k.split("_t")[-1]), k)
                for k in out.keys()
                if k.startswith("val_misfit_t") and k.split("_t")[-1].isdigit()
            )
            if t_keys:
                out["data_rel_misfit"] = out[t_keys[-1][1]]
    if "lr" in out and out["lr"] is not None:
        out["lr_milli"] = round(float(out["lr"]) * 1000.0, 5)
    return out


class PolyhedralDashboardMonitor:
    """Interactive WebGL2 + 2D + SVG training monitor for ``p1`` Polyhedral Neural Amoeba."""

    def __init__(
        self,
        save_dir: str,
        cfg: AmoebaConfig,
        vol3d_stride: int = 5,
        n_vis_samples: int = 12,
        refresh_sec: int = 30,
    ):
        self.save_dir = save_dir
        self.cfg = cfg
        self.vol3d_stride = max(1, int(vol3d_stride))
        self.n_vis_samples = max(1, int(n_vis_samples))
        self.refresh_sec = max(0, int(refresh_sec))
        os.makedirs(self.save_dir, exist_ok=True)
        self.meta: dict | None = None
        self.hist: list[dict] = []
        self._load_existing()
        self.write_html()

    def _load_existing(self) -> None:
        hp = os.path.join(self.save_dir, "training_history.json")
        if os.path.exists(hp):
            try:
                with open(hp, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if isinstance(d, dict):
                    self.meta = d.get("meta")
                    self.hist = d.get("epochs", [])
            except Exception:
                self.hist = []

    def write_html(self) -> str:
        html_path = os.path.join(self.save_dir, "dashboard.html")
        _atomic_write(html_path, build_p1_dashboard_html(refresh_sec=self.refresh_sec))
        return html_path

    def _compact_history_slices(self, max_slice_keyframes: int = 16) -> None:
        n_h = len(self.hist)
        if n_h == 0:
            return
        best_idx = max(
            range(n_h),
            key=lambda i: float(self.hist[i].get("selection_score") or -1.0),
        )
        # Bound total stored 2D pred_slices keyframes so training_history.js stays <600 KB over 300+ epochs
        dyn_stride = max(self.vol3d_stride, int(np.ceil(n_h / max(1, max_slice_keyframes))))
        for i, r in enumerate(self.hist):
            ep_num = r.get("epoch", i + 1)
            keep = (
                i == 0
                or i == n_h - 1
                or i == best_idx
                or (isinstance(ep_num, int) and (ep_num == 1 or ep_num % dyn_stride == 0))
            )
            if not keep:
                r.pop("pred_slices", None)

    @torch.no_grad()
    def update(
        self,
        rec: dict,
        vis_syn: dict[str, torch.Tensor],
        vis_out: dict,
        vis_polish: dict | None = None,
        is_best: bool = False,
        full_history_records: list[dict] | None = None,
    ) -> None:
        """Update ``training_history.{json,js}``, ``vol3d_*.{json,js}`` (with ``p1_steps``), and PNG."""
        n_s = min(self.n_vis_samples, int(vis_syn["obs_gz"].shape[0]))
        grid_h, grid_w = vis_syn["obs_gz"].shape[-2:]
        obs_64 = _upsample_2d_to_64(vis_syn["obs_gz"][:n_s])       # (n_s, 64, 64)
        terr_64 = _upsample_2d_to_64(vis_syn["terrain"][:n_s])     # (n_s, 64, 64)
        y_km = np.arange(NY) * CELL_M / 1000.0

        # Ground-truth rasterized 3D volumes
        vtrue_vols = [
            rasterize_decoded_amoeba(vis_syn["gt_dec"], batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M).numpy()
            for bi in range(n_s)
        ]

        cur_ep = int(rec.get("epoch", 1))
        existing_samples = (self.meta or {}).get("samples") or []
        needs_meta = (
            self.meta is None
            or len(existing_samples) != n_s
            or not os.path.exists(os.path.join(self.save_dir, "vol3d_meta.js"))
        )
        if needs_meta:
            samples_meta = []
            for bi in range(n_s):
                tv = vtrue_vols[bi]
                _, _, iy_pk = np.unravel_index(np.argmax(np.abs(tv)), tv.shape)
                vmax_s = round(max(0.1, float(np.abs(tv).max())), 3)
                samples_meta.append({
                    "id": bi,
                    "iy": int(iy_pk),
                    "y_km": round(float(y_km[iy_pk]), 2),
                    "vmax": vmax_s,
                    "tag": _describe_gt_scene(vis_syn["gt_dec"], vis_syn["gt_mask"], bi),
                    "truth_slice": np.round(tv[:, :, iy_pk], 3).tolist(),
                    "terrain": np.round(terr_64[bi, :, iy_pk], 1).tolist(),
                    "obs_profile": np.round(obs_64[bi, :, iy_pk], 3).tolist(),
                })
            self.meta = {
                "nx": NX,
                "ny": NY,
                "nz": NZ,
                "cell": CELL_M,
                "iy": samples_meta[0]["iy"],
                "y_km": samples_meta[0]["y_km"],
                "vmax": samples_meta[0]["vmax"],
                "truth_slice": samples_meta[0]["truth_slice"],
                "terrain": samples_meta[0]["terrain"],
                "obs_profile": samples_meta[0]["obs_profile"],
                "samples": samples_meta,
            }

        # Final predicted 3D volumes & 64x64 forward fields (hard-gated at p >= 0.5)
        final_dec = vis_out["final"]["decoded"]
        vpred_vols = [
            rasterize_decoded_amoeba(final_dec, batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M).numpy()
            for bi in range(n_s)
        ]
        final_gz_64 = _upsample_2d_to_64(vis_out["final"]["gz_pred"][:n_s].reshape(n_s, 1, grid_h, grid_w))
        pred_slices = [
            np.round(vpred_vols[bi][:, :, self.meta["samples"][bi]["iy"]], 3).tolist()
            for bi in range(n_s)
        ]

        # Update history (optionally backfilling all prior epochs from history_p1.json)
        if full_history_records is not None:
            mapped_all = [_map_p1_history_record(r) for r in full_history_records]
            # Preserve any previously saved pred_slices on past keyframes
            prev_slices_by_ep = {r.get("epoch"): r.get("pred_slices") for r in self.hist if r.get("pred_slices")}
            for r in mapped_all:
                ep_r = r.get("epoch")
                if ep_r == cur_ep:
                    r["pred_slices"] = pred_slices
                elif ep_r in prev_slices_by_ep:
                    r["pred_slices"] = prev_slices_by_ep[ep_r]
            self.hist = mapped_all
        else:
            rec_entry = _map_p1_history_record(rec)
            rec_entry["pred_slices"] = pred_slices
            self.hist = [r for r in self.hist if r.get("epoch", -1) < cur_ep]
            self.hist.append(rec_entry)

        self._compact_history_slices()
        payload = {"meta": self.meta, "epochs": self.hist}
        json_str = _safe_json_dumps(payload)
        _atomic_write(os.path.join(self.save_dir, "training_history.json"), json_str)
        _atomic_write(os.path.join(self.save_dir, "training_history.js"), "window.TRAINING_DATA=" + json_str + ";\n")

        # Write standard vol3d sidecars first (meta, index, latest, best, stride keyframes)
        write_vol3d_sidecars(
            self.save_dir,
            cur_ep,
            NX,
            NY,
            NZ,
            CELL_M,
            vtrue_vols,
            vpred_vols,
            [terr_64[bi] for bi in range(n_s)],
            self.meta["samples"],
            is_best=is_best,
            stride=self.vol3d_stride,
            write_meta=needs_meta,
            obs_fields=[obs_64[bi] for bi in range(n_s)],
            pred_fields=[final_gz_64[bi] for bi in range(n_s)],
        )

        # Enrich latest & best payloads with full p1_steps (t=0..T-1 + polish) and body summaries;
        # keep historical stride keyframes compact (p1_bodies + p1_misfits only, ~180 KB instead of 2 MB).
        traj = vis_out["trajectory"]
        p1_steps = {}
        for t_idx in range(len(traj) - 1):
            step_rec = traj[t_idx]
            p1_steps[f"t{t_idx}"] = _encode_step_bundle(
                step_rec["decoded"],
                step_rec["gz_pred"],
                vis_syn["clean_gz"],
                grid_h,
                grid_w,
                n_s,
                self.meta["samples"],
                exist_thresh=0.5,
            )
        if vis_polish is not None:
            n_pol_s = int(vis_polish["gz_pred"].shape[0])
            if n_pol_s >= n_s:
                p1_steps["polish"] = _encode_step_bundle(
                    vis_polish["decoded"],
                    vis_polish["gz_pred"],
                    vis_syn["clean_gz"],
                    grid_h,
                    grid_w,
                    n_s,
                    self.meta["samples"],
                    exist_thresh=0.5,
                )

        final_bodies = [_extract_bodies_summary(final_dec, bi, exist_thresh=0.5) for bi in range(n_s)]
        clean_f = vis_syn["clean_gz"][:n_s].reshape(n_s, -1)
        rms = torch.sqrt(clean_f.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
        final_misfits = [
            round(float(v), 4)
            for v in (torch.sqrt((vis_out["final"]["gz_pred"][:n_s] - clean_f).pow(2).mean(dim=1) + 1e-12) / rms).detach().cpu().tolist()
        ]

        lat_json_path = os.path.join(self.save_dir, "vol3d_latest.json")
        with open(lat_json_path, "r", encoding="utf-8") as f:
            ep_payload_base = json.load(f)
        ep_payload_base["p1_bodies"] = final_bodies
        ep_payload_base["p1_misfits"] = final_misfits

        # Compact payload for historical stride keyframes (vol3d_ep_XXXX)
        if self.vol3d_stride > 0 and (cur_ep == 1 or cur_ep % self.vol3d_stride == 0):
            ep_kf_json = _safe_json_dumps(ep_payload_base)
            ep_kf_js = (
                f"window.VOL3D_EPOCHS = window.VOL3D_EPOCHS || {{}};\n"
                f"window.VOL3D_EPOCHS[{cur_ep}] = {ep_kf_json};\n"
            )
            kf_base = f"vol3d_ep_{cur_ep:04d}"
            _atomic_write(os.path.join(self.save_dir, f"{kf_base}.json"), ep_kf_json)
            _atomic_write(os.path.join(self.save_dir, f"{kf_base}.js"), ep_kf_js)

        # Rich payload with p1_steps for Latest & Best (powers interactive Amoeba Step / Play Grow)
        ep_payload_rich = dict(ep_payload_base)
        ep_payload_rich["p1_steps"] = p1_steps
        ep_json = _safe_json_dumps(ep_payload_rich)
        ep_js_head = (
            f"window.VOL3D_EPOCHS = window.VOL3D_EPOCHS || {{}};\n"
            f"window.VOL3D_EPOCHS[{cur_ep}] = {ep_json};\n"
        )
        rich_targets = [("vol3d_latest", f"window.VOL3D_LATEST_EPOCH = {cur_ep};\n")]
        if is_best:
            rich_targets.append(("vol3d_best", f"window.VOL3D_BEST_EPOCH = {cur_ep};\n"))
        for base_name, extra_js in rich_targets:
            _atomic_write(os.path.join(self.save_dir, f"{base_name}.json"), ep_json)
            _atomic_write(os.path.join(self.save_dir, f"{base_name}.js"), ep_js_head + extra_js)

        self._write_monitor_png()

    def _write_monitor_png(self) -> None:
        """Render a compact 2x3 matplotlib summary PNG (training_monitor.png)."""
        if not self.hist:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return

        ep = [r.get("epoch", i + 1) for i, r in enumerate(self.hist)]

        def _arr(key: str) -> list[float]:
            return [float(r[key]) if (r.get(key) is not None and np.isfinite(r[key])) else np.nan for r in self.hist]

        fig, ax = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)

        # 1. Loss
        ax[0, 0].plot(ep, [max(1e-4, v) for v in _arr("train_loss")], "o-", ms=3, label="Train Loss")
        ax[0, 0].plot(ep, [max(1e-4, v) for v in _arr("val_loss")], "s-", ms=3, label="Val Loss")
        ax[0, 0].set_yscale("log")
        ax[0, 0].set_title("Train & Val Loss (Log)")
        ax[0, 0].grid(True, which="both", alpha=0.25)
        ax[0, 0].legend(fontsize=8)

        # 2. Grow/Shrink Misfit
        for k, lbl, ls in (
            ("val_misfit_t0", "t=0 Seed", "--"),
            ("val_misfit_t1", "t=1", ":"),
            ("val_misfit_t2", "t=2", ":"),
            ("val_misfit_t4", "t=4 Final", "-"),
            ("val_misfit_hard", "Hard-Gated", "-"),
            ("val_polish_misfit", "Polished", "--"),
        ):
            vals = _arr(k)
            if any(np.isfinite(vals)):
                ax[0, 1].plot(ep, vals, ls, lw=1.6, label=lbl)
        ax[0, 1].set_title("Amoeba Grow/Shrink Pohanka Misfit")
        ax[0, 1].grid(True, alpha=0.3)
        ax[0, 1].legend(fontsize=8)

        # 3. IoU & Count Accuracy
        ax[0, 2].plot(ep, _arr("iou"), "o-", ms=3, color="#10b981", label="3D IoU")
        pol_iou = _arr("val_polish_iou")
        if any(np.isfinite(pol_iou)):
            ax[0, 2].plot(ep, pol_iou, "--", color="#14b8a6", label="Polished IoU")
        ax[0, 2].plot(ep, _arr("val_cnt_acc"), "s-", ms=3, color="#3b82f6", label="Body Count Acc")
        ax[0, 2].set_ylim(0.0, 1.05)
        ax[0, 2].set_title("3D IoU & Body Count Accuracy")
        ax[0, 2].grid(True, alpha=0.3)
        ax[0, 2].legend(fontsize=8)

        # 4. Centroid xy & |dz|
        ax[1, 0].plot(ep, _arr("centroid_dz"), "o-", ms=3, color="#ef4444", label="Centroid |dz| [m]")
        ax[1, 0].plot(ep, _arr("val_ctr_xy"), "s-", ms=3, color="#3b82f6", label="Centroid xy [m]")
        ax[1, 0].axhline(50.0, color="#6b7280", ls=":", label="1 Mod3D voxel (50 m)")
        ax[1, 0].set_title("3D Centroid Position Error [m]")
        ax[1, 0].set_xlabel("Epoch")
        ax[1, 0].grid(True, alpha=0.3)
        ax[1, 0].legend(fontsize=8)

        # 5. Density MAE
        ax[1, 1].plot(ep, _arr("val_rho_mae"), "o-", ms=3, color="#f59e0b", label="Density MAE [g/cm^3]")
        ax[1, 1].set_title("Constant Body Density MAE")
        ax[1, 1].set_xlabel("Epoch")
        ax[1, 1].grid(True, alpha=0.3)
        ax[1, 1].legend(fontsize=8)

        # 6. Selection score & LR
        ax[1, 2].plot(ep, _arr("selection_score"), "o-", ms=3, color="#8b5cf6", label="Selection Score")
        ax[1, 2].set_title("Selection Score")
        ax[1, 2].set_xlabel("Epoch")
        ax[1, 2].grid(True, alpha=0.3)
        ax[1, 2].legend(fontsize=8)

        out_png = os.path.join(self.save_dir, "training_monitor.png")
        tmp_png = out_png + ".tmp.png"
        fig.savefig(tmp_png, format="png", dpi=125)
        plt.close(fig)
        os.replace(tmp_png, out_png)


def _eval_ckpt_for_dashboard(
    ckpt_path: str,
    vis_syn: dict[str, torch.Tensor],
    cfg: AmoebaConfig,
    polish_steps: int = 15,
) -> tuple[int, dict, dict | None]:
    """Load a checkpoint on CPU and run forward + optional polish on ``vis_syn``."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mk = dict(ckpt.get("model_kwargs", {}))
    model = PolyhedralAmoebaNet(cfg=cfg, **mk).eval()
    model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
    with torch.no_grad():
        out = model(vis_syn["obs_gz"], vis_syn["terrain"], vis_syn["stations"], prior_vec=vis_syn["prior_vec"])
    pol = None
    if polish_steps > 0:
        with torch.enable_grad():
            pol = polish_amoeba_state(
                out["final"]["state"],
                vis_syn["obs_gz"],
                vis_syn["terrain"],
                vis_syn["stations"],
                cfg,
                prior_vec=vis_syn["prior_vec"],
                steps=polish_steps,
            )
    return int(ckpt.get("epoch", 1)), out, pol


def sync_checkpoint_dir(
    save_dir: str,
    n_vis_samples: int = 12,
    grid_n: int = 24,
    seed: int = 42,
    polish_steps: int = 15,
    refresh_sec: int = 30,
) -> int:
    """Backfill or refresh ``dashboard.html`` and all 3D sidecars for a ``p1`` checkpoint dir on CPU."""
    hist_path = os.path.join(save_dir, "history_p1.json")
    last_path = os.path.join(save_dir, "last_p1.pt")
    best_path = os.path.join(save_dir, "best_p1.pt")
    if not os.path.exists(hist_path) or not os.path.exists(last_path):
        raise FileNotFoundError(f"Expected history_p1.json and last_p1.pt in {save_dir}")

    with open(hist_path, "r", encoding="utf-8") as f:
        hist_recs = json.load(f)
    if not hist_recs:
        return 0

    last_ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
    cfg = AmoebaConfig(**last_ckpt["cfg"]) if isinstance(last_ckpt.get("cfg"), dict) else AmoebaConfig()
    max_slots = int(last_ckpt.get("model_kwargs", {}).get("max_slots", 4))
    dk = last_ckpt.get("data_kwargs", {}) if isinstance(last_ckpt.get("data_kwargs"), dict) else {}
    eff_grid_n = int(dk.get("grid_n", grid_n))
    eff_min_b = int(dk.get("min_bodies", 1))
    eff_max_b = int(dk.get("max_bodies", min(3, max_slots)))
    eff_pdrop = float(dk.get("prior_dropout", 0.35))
    eff_seed = int(dk.get("seed", seed))
    del last_ckpt

    # Reconstruct the exact deterministic validation scenes (matching train_p1.py seed=100000+seed)
    val_ds = PolyhedralSceneDataset(
        n_samples=n_vis_samples,
        cfg=cfg,
        grid_n=eff_grid_n,
        min_bodies=eff_min_b,
        max_bodies=min(eff_max_b, max_slots),
        max_slots=max_slots,
        prior_dropout=eff_pdrop,
        seed=100000 + eff_seed,
    )
    raw = next(iter(DataLoader(val_ds, batch_size=n_vis_samples, shuffle=False, num_workers=0)))
    vis_syn = synthesize_p1_batch(raw, cfg, torch.device("cpu"), station_chunk=576)

    mon = PolyhedralDashboardMonitor(
        save_dir=save_dir,
        cfg=cfg,
        vol3d_stride=5,
        n_vis_samples=n_vis_samples,
        refresh_sec=refresh_sec,
    )

    # Check existing vol3d_index so we only evaluate best_p1.pt if not already synced at that epoch
    existing_best_ep = None
    idx_path = os.path.join(save_dir, "vol3d_index.json")
    if os.path.exists(idx_path):
        try:
            with open(idx_path, "r", encoding="utf-8") as f:
                existing_best_ep = json.load(f).get("best")
        except Exception:
            existing_best_ep = None

    last_ep, last_out, last_pol = _eval_ckpt_for_dashboard(last_path, vis_syn, cfg, polish_steps=polish_steps)
    best_ep = last_ep
    if os.path.exists(best_path):
        best_meta = torch.load(best_path, map_location="cpu", weights_only=False)
        best_ep = int(best_meta.get("epoch", last_ep))
        del best_meta
        if best_ep != last_ep and existing_best_ep != best_ep:
            b_ep, b_out, b_pol = _eval_ckpt_for_dashboard(best_path, vis_syn, cfg, polish_steps=polish_steps)
            b_rec = next((r for r in hist_recs if int(r.get("epoch", -1)) == b_ep), hist_recs[-1])
            mon.update(b_rec, vis_syn, b_out, vis_polish=b_pol, is_best=True, full_history_records=hist_recs)

    last_rec = next((r for r in hist_recs if int(r.get("epoch", -1)) == last_ep), hist_recs[-1])
    mon.update(
        last_rec,
        vis_syn,
        last_out,
        vis_polish=last_pol,
        is_best=(best_ep == last_ep),
        full_history_records=hist_recs,
    )
    return last_ep


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build or live-sync p1 Polyhedral Neural Amoeba WebGL2 Dashboard")
    p.add_argument("--sync-dir", type=str, required=True, help="Checkpoint directory containing history_p1.json & last_p1.pt")
    p.add_argument("--n-samples", type=int, default=12)
    p.add_argument("--grid-n", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--polish-steps", type=int, default=15)
    p.add_argument("--refresh-sec", type=int, default=30)
    p.add_argument("--watch", action="store_true", help="Continuously watch history_p1.json and sync new epochs on CPU")
    p.add_argument("--poll-sec", type=float, default=20.0)
    p.add_argument("--max-idle-min", type=float, default=20.0, help="Auto-exit --watch if no new epoch arrives for this long")
    args = p.parse_args(argv)

    torch.set_num_threads(1)

    if not args.watch:
        ep = sync_checkpoint_dir(
            args.sync_dir,
            n_vis_samples=args.n_samples,
            grid_n=args.grid_n,
            seed=args.seed,
            polish_steps=args.polish_steps,
            refresh_sec=args.refresh_sec,
        )
        print(f"Synced p1 dashboard in {args.sync_dir} through Epoch {ep} -> {os.path.join(args.sync_dir, 'dashboard.html')}", flush=True)
        return

    hist_path = os.path.join(args.sync_dir, "history_p1.json")
    last_mtime = -1.0
    last_change_ts = time.time()
    print(f"Watching {args.sync_dir} every {args.poll_sec:.0f}s (1 CPU thread, zero MPS load)...", flush=True)
    while True:
        try:
            if os.path.exists(hist_path):
                mt = os.path.getmtime(hist_path)
                if mt > last_mtime + 1e-3:
                    time.sleep(1.0)  # let last_p1.pt finish saving
                    ep = sync_checkpoint_dir(
                        args.sync_dir,
                        n_vis_samples=args.n_samples,
                        grid_n=args.grid_n,
                        seed=args.seed,
                        polish_steps=args.polish_steps,
                        refresh_sec=args.refresh_sec,
                    )
                    last_mtime = os.path.getmtime(hist_path)
                    last_change_ts = time.time()
                    print(f"[watch] Synced dashboard through Epoch {ep}", flush=True)
        except Exception as exc:
            print(f"[watch] Sync skipped ({exc})", flush=True)
        if (time.time() - last_change_ts) > args.max_idle_min * 60.0:
            print(f"[watch] No updates for {args.max_idle_min:.0f} min — exiting cleanly.", flush=True)
            break
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
