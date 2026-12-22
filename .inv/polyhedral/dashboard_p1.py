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

from polyhedral.amoeba import (
    AmoebaConfig,
    amoeba_batch_forward_gz,
    build_stacked_prism_faces,
    rasterize_decoded_amoeba,
)
from polyhedral.dataset_p1 import SCENE_TYPE_LABELS, TERRAIN_TYPE_LABELS, PolyhedralSceneDataset, synthesize_p1_batch
from polyhedral.model_p1 import PolyhedralAmoebaNet, polish_amoeba_state
from polyhedral.model_p2 import PolyhedralAmoebaNetV2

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


def build_p1_dashboard_html(
    refresh_sec: int = 30,
    demo_mode: bool = False,
    demo_models: list[dict] | None = None,
    demo_nav_html: str = "",
) -> str:
    """Build the interactive ``p1`` Polyhedral Neural Amoeba HTML (training monitor or static demo)."""
    html = _voxel_dashboard.build_dashboard_html(
        demo_mode=demo_mode,
        refresh_sec=(0 if demo_mode else refresh_sec),
        demo_models=(demo_models if demo_mode else None),
        demo_nav_html=(demo_nav_html if demo_mode else ""),
    )

    # 1. Title & Header branding
    if demo_mode:
        html = _replace_once(
            html,
            "<title>Mod3D .inv \u2014 Swin-3D Virtual Inversion Preview</title>",
            "<title>Mod3D .inv \u2014 p-class Polyhedral Neural Amoeba Preview</title>",
            "page_title_demo",
        )
        html = _replace_once(
            html,
            '<h1>Mod3D .inv &mdash; Swin-3D Virtual Inversion Preview <span class="tag">v-class Voxel &bull; 3D &amp; 2D Results</span></h1>',
            '<h1>Mod3D .inv &mdash; p-class Polyhedral Neural Amoeba <span class="tag">Analytical Pohanka Facets &bull; Grow/Shrink Amoeba</span></h1>',
            "header_h1_demo",
        )
        # Isolate p-class demo manifest & bundle namespace from v-class voxel demo
        html = html.replace("demo_models.js", "demo_p_models.js")
        html = html.replace("window.DEMO_MODELS", "window.DEMO_P_MODELS")
        html = html.replace("window.DEMO_BUNDLES", "window.DEMO_P_BUNDLES")
        html = html.replace("mod3d_demo_model_id", "mod3d_demo_p_model_id")
        html = html.replace("mod3d_demo_render_mode", "mod3d_demo_p_render_mode")
        # Default p-class demo to full 1x1 3D Polyhedra view at scene #0 so visitors immediately see the amoeba & Grow bar
        html = _replace_once(
            html,
            "  let currentSampleIndex = IS_DEMO_MODE ? 5 : 0;\n  let gridStartIndex = IS_DEMO_MODE ? 5 : 0;\n  let layoutRows = IS_DEMO_MODE ? 2 : 1;\n  let layoutCols = IS_DEMO_MODE ? 2 : 1;",
            "  let currentSampleIndex = 0;\n  let gridStartIndex = 0;\n  let layoutRows = 1;\n  let layoutCols = 1;",
            "demo_p_defaults",
        )
    else:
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
        '<h3>Ground Truth Density Contrast <span class="badge">&plusmn;True</span></h3>',
        '<h3><span id="p1TruthTitle">Ground Truth 3D Polyhedra</span> <span class="badge">&plusmn;True</span></h3>',
        "truth_title",
    )
    html = _replace_once(
        html,
        '<h3>Swin-3D Inversion Prediction <span class="badge" id="predEpochBadge">Epoch --</span></h3>',
        '<h3>p1 Polyhedral Amoeba Prediction <span class="badge" id="predEpochBadge">Epoch --</span></h3>',
        "pred_title",
    )
    html = _replace_once(
        html,
        '<h3>Inversion Residual Error (Predicted &minus; Ground Truth) <span class="badge">&Delta;&rho; Error</span></h3>',
        '<h3><span id="p1DiffTitle">3D Geometry Overlay (Pred Solid + GT Cage)</span> <span class="badge" id="p1DiffBadge">Poly Overlay</span></h3>',
        "diff_title",
    )

    # 2. p1-native KPI cards (training monitor only)
    if not demo_mode:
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

    # 3. Interactive Amoeba Step toolbar + Native 3D Polyhedral Mesh toggle + Body Info bar
    amoeba_bar_html = """  <div class="vol3d-toolbar" id="p1AmoebaBar" style="margin-top:6px;justify-content:space-between;display:flex;flex-wrap:wrap;gap:6px;">
    <div class="vol3d-group" style="gap:4px;">
      <span style="font-weight:700;color:var(--accent);" title="Switch between native analytical 3D polyhedral mesh rendering and 50 m rasterized voxel raycasting">3D:</span>
      <button type="button" class="vol3d-btn active" id="btnP1RenderMesh" title="Render true analytical watertight 3D Pohanka polyhedra with Mod3D horizontal sections">Polyhedra</button>
      <button type="button" class="vol3d-btn" id="btnP1RenderVoxel" title="Render 50 m rasterized voxel volume raycasting (for voxel Residual Error comparison)">Voxels</button>
      <label class="vol3d-chk" id="lblP1Wire" title="Overlay analytical Pohanka triangle facet wireframe edges on 3D polyhedra"><input type="checkbox" id="chkP1Wire"> Facets</label>
      <label class="vol3d-chk" id="lblP1Sections" title="Highlight Mod3D horizontal cross-section polygon rings on each polyhedron"><input type="checkbox" id="chkP1Sections" checked> Sections</label>
    </div>
    <div class="vol3d-group" id="p1StepsGroup" style="gap:4px;display:none;">
      <span style="font-weight:700;color:var(--accent);" title="Inspect how each compact t=0 seed grows or shrinks across steps t=1..T to fit the analytical Pohanka field">Amoeba Step:</span>
      <span id="p1StepBtns" style="display:inline-flex;align-items:center;gap:3px;flex-wrap:wrap;"></span>
      <button type="button" class="vol3d-btn" id="btnP1GrowPlay" title="Animate amoeba growing/shrinking from t=0 Seed to Final &amp; Polish">&#9654; Grow</button>
    </div>
    <div id="p1BodyInfoPill" class="hover-pill" style="font-size:0.74rem;max-width:48%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="Active analytical polyhedral bodies for the selected validation scene and amoeba step">Polyhedra: --</div>
  </div>
"""
    html = _replace_once(
        html,
        '  <div class="voxel-grid-card" id="voxelCardGrid">',
        amoeba_bar_html + '\n  <div class="voxel-grid-card" id="voxelCardGrid">',
        "amoeba_bar",
    )

    # 4. p1-native Charts Grid (training monitor only)
    if not demo_mode:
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

    # 5. Update KPI card population inside showEpoch(idx) (works in both training & demo mode)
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

    if demo_mode:
        html = _replace_once(
            html,
            "    currentIndex = -1;\n    syncData(window.PREVIEW_2D);\n  }",
            "    if (typeof stopP1GrowAnim === 'function') stopP1GrowAnim();\n    p1ActiveStep = 'polish';\n    currentIndex = -1;\n    syncData(window.PREVIEW_2D);\n    if (typeof syncP1AmoebaToolbar === 'function') syncP1AmoebaToolbar();\n  }",
            "demo_activate_hook",
        )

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
        """  let p1ActiveStep = IS_DEMO_MODE ? 'polish' : 'final';
  let p1GrowTimer = null;
  let p1RenderStyle = 'mesh'; // 'mesh' | 'voxel'
  let p1ShowWire = false;
  let p1ShowSections = true;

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

    # 6b. Native WebGL2 3D Analytical Polyhedral Mesh + Terrain Relief Renderer
    p1_webgl_mesh_js = """  function p1ParseRgb01(rgbStr) {
    const m = /rgb\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\)/.exec(rgbStr || '');
    if (!m) return [0.7, 0.7, 0.75];
    return [Number(m[1]) / 255.0, Number(m[2]) / 255.0, Number(m[3]) / 255.0];
  }

  function p1BodyColorRgb(rho, vmaxDisp) {
    const s = (colormapMode === 'lithology') ? getLithologyColor(rho) : getCoolwarmColor(rho, Math.max(0.1, vmaxDisp || 1.0));
    return p1ParseRgb01(s);
  }

  function p1CompileProg(gl, vsSrc, fsSrc) {
    const comp = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        console.warn('p1 mesh shader error:', gl.getShaderInfoLog(sh));
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    };
    const vs = comp(gl.VERTEX_SHADER, vsSrc);
    const fs = comp(gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.warn('p1 mesh link error:', gl.getProgramInfoLog(prog));
      gl.deleteProgram(prog);
      return null;
    }
    return prog;
  }

  function initPolyMesh3D(r) {
    if (r._p1Mesh) return r._p1Mesh;
    const gl = r.gl;

    const projHeader = `#version 300 es
precision highp float;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform float uTanHalfFov;
uniform float uAspect;
vec4 projWorld(vec3 p) {
  vec3 d = p - uCamPos;
  float cx = dot(d, uCamRight);
  float cy = dot(d, uCamUp);
  float cz = dot(d, uCamFwd);
  float nearP = 0.05;
  float farP = 20.0;
  return vec4(
    cx / (uAspect * uTanHalfFov),
    cy / uTanHalfFov,
    ((farP + nearP) * cz - 2.0 * farP * nearP) / (farP - nearP),
    cz
  );
}`;

    const solidVs = projHeader + `
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
out vec3 vPos;
out vec3 vNorm;
void main() {
  vPos = aPos;
  vNorm = aNorm;
  gl_Position = projWorld(aPos);
}`;
    const solidFs = `#version 300 es
precision highp float;
uniform vec3 uCamPos;
uniform vec4 uColor;
uniform float uDark;
in vec3 vPos;
in vec3 vNorm;
out vec4 fragColor;
void main() {
  vec3 V = normalize(uCamPos - vPos);
  vec3 N = normalize(vNorm);
  if (dot(N, V) < 0.0) N = -N;
  vec3 L1 = normalize(vec3(0.55, -0.45, 0.72));
  vec3 L2 = normalize(vec3(-0.62, 0.50, 0.35));
  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  vec3 H1 = normalize(L1 + V);
  float spec = pow(max(dot(N, H1), 0.0), 28.0) * 0.24;
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.6) * 0.16;
  float amb = mix(0.36, 0.30, uDark);
  vec3 col = uColor.rgb * (amb + 0.56 * diff1 + 0.20 * diff2) + vec3(spec + rim * 0.65);
  fragColor = vec4(clamp(col, 0.0, 1.0), uColor.a);
}`;

    const lineVs = projHeader + `
layout(location=0) in vec3 aPos;
void main() {
  gl_Position = projWorld(aPos);
}`;
    const lineFs = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() {
  fragColor = uColor;
}`;

    const surfVs = projHeader + `
layout(location=0) in vec2 aUv;
uniform sampler2D uTerrain;
out vec2 vUv;
out vec3 vPos;
void main() {
  vUv = aUv;
  float tz = texture(uTerrain, aUv).r;
  vec3 p = vec3(aUv.x * 2.0 - 1.0, aUv.y * 2.0 - 1.0, 0.5 - tz);
  vPos = p;
  gl_Position = projWorld(p);
}`;
    const surfFs = `#version 300 es
precision highp float;
uniform sampler2D uTerrain;
uniform sampler2D uField;
uniform vec2 uTerrRange;
uniform vec2 uTexelStep;
uniform int uSurfaceMode;
uniform int uTerrainOpaque;
uniform vec3 uCamPos;
in vec2 vUv;
in vec3 vPos;
out vec4 fragColor;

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

vec3 bouguerMod3dColor(float tNorm) {
  float t = clamp(tNorm, 0.0, 1.0) * 6.0;
  vec3 p0 = vec3(0.0, 0.0, 153.0 / 255.0);
  vec3 p1 = vec3(0.0, 204.0 / 255.0, 1.0);
  vec3 p2 = vec3(0.0, 1.0, 0.0);
  vec3 p3 = vec3(1.0, 1.0, 0.0);
  vec3 p4 = vec3(1.0, 0.0, 0.0);
  vec3 p5 = vec3(1.0, 0.0, 1.0);
  vec3 p6 = vec3(1.0, 200.0 / 255.0, 1.0);
  if (t < 1.0) return mix(p0, p1, t);
  if (t < 2.0) return mix(p1, p2, t - 1.0);
  if (t < 3.0) return mix(p2, p3, t - 2.0);
  if (t < 4.0) return mix(p3, p4, t - 3.0);
  if (t < 5.0) return mix(p4, p5, t - 4.0);
  return mix(p5, p6, t - 5.0);
}

vec3 diffMod3dColor(float u) {
  float c = clamp(u, -1.0, 1.0);
  if (c < 0.0) return mix(vec3(1.0), vec3(0.0, 0.0, 160.0 / 255.0), -c);
  return mix(vec3(1.0), vec3(160.0 / 255.0, 0.0, 0.0), c);
}

void main() {
  float terrW = texture(uTerrain, vUv).r;
  vec2 hs = uTexelStep * 1.5;
  float tL = texture(uTerrain, clamp(vUv - vec2(hs.x, 0.0), 0.0, 1.0)).r;
  float tR = texture(uTerrain, clamp(vUv + vec2(hs.x, 0.0), 0.0, 1.0)).r;
  float tD = texture(uTerrain, clamp(vUv - vec2(0.0, hs.y), 0.0, 1.0)).r;
  float tU = texture(uTerrain, clamp(vUv + vec2(0.0, hs.y), 0.0, 1.0)).r;
  vec3 N = normalize(vec3((tR - tL) / (4.0 * hs.x), (tU - tD) / (4.0 * hs.y), 1.0));
  vec3 V = normalize(uCamPos - vPos);
  if (dot(N, V) < 0.0) N = -N;
  float hill = 0.56 + 0.44 * max(dot(N, normalize(vec3(0.50, -0.40, 0.76))), 0.0);

  vec3 baseCol;
  float alpha;
  if (uSurfaceMode == 1) {
    float gNorm = texture(uField, vUv).r;
    baseCol = bouguerMod3dColor(gNorm) * (0.74 + 0.26 * hill);
    alpha = (uTerrainOpaque == 1) ? 1.0 : 0.50;
  } else if (uSurfaceMode == 2) {
    float gVal = texture(uField, vUv).r * 2.0 - 1.0;
    baseCol = diffMod3dColor(gVal) * (0.76 + 0.24 * hill);
    alpha = (uTerrainOpaque == 1) ? 1.0 : 0.50;
  } else {
    float span = max(0.008, uTerrRange.y - uTerrRange.x);
    float elev = clamp((uTerrRange.y - terrW) / span, 0.0, 1.0);
    baseCol = topoColor(elev) * hill;
    alpha = (uTerrainOpaque == 1) ? 1.0 : 0.36;
  }
  fragColor = vec4(clamp(baseCol, 0.0, 1.0), alpha);
}`;

    const solidProg = p1CompileProg(gl, solidVs, solidFs);
    const lineProg = p1CompileProg(gl, lineVs, lineFs);
    const surfProg = p1CompileProg(gl, surfVs, surfFs);
    if (!solidProg || !lineProg || !surfProg) return null;

    const getCamLocs = (p) => ({
      uCamPos: gl.getUniformLocation(p, 'uCamPos'),
      uCamRight: gl.getUniformLocation(p, 'uCamRight'),
      uCamUp: gl.getUniformLocation(p, 'uCamUp'),
      uCamFwd: gl.getUniformLocation(p, 'uCamFwd'),
      uTanHalfFov: gl.getUniformLocation(p, 'uTanHalfFov'),
      uAspect: gl.getUniformLocation(p, 'uAspect'),
    });

    // Dynamic solid mesh VAO (interleaved pos3 + norm3)
    const solidVao = gl.createVertexArray();
    const solidVbo = gl.createBuffer();
    gl.bindVertexArray(solidVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, solidVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

    // Dynamic line VAO (pos3)
    const lineVao = gl.createVertexArray();
    const lineVbo = gl.createBuffer();
    gl.bindVertexArray(lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);

    // Static 64x64 UV grid for terrain relief / draped gravity field surface
    const gN = 64;
    const uvArr = new Float32Array(gN * gN * 2);
    for (let iy = 0; iy < gN; ++iy) {
      const v = iy / (gN - 1);
      for (let ix = 0; ix < gN; ++ix) {
        const u = ix / (gN - 1);
        const o = (iy * gN + ix) * 2;
        uvArr[o] = u;
        uvArr[o + 1] = v;
      }
    }
    const idxArr = new Uint16Array((gN - 1) * (gN - 1) * 6);
    let ip = 0;
    for (let iy = 0; iy < gN - 1; ++iy) {
      for (let ix = 0; ix < gN - 1; ++ix) {
        const a = iy * gN + ix;
        const b = a + 1;
        const c = a + gN;
        const d = c + 1;
        idxArr[ip++] = a; idxArr[ip++] = b; idxArr[ip++] = d;
        idxArr[ip++] = a; idxArr[ip++] = d; idxArr[ip++] = c;
      }
    }
    const surfVao = gl.createVertexArray();
    const surfVbo = gl.createBuffer();
    const surfIbo = gl.createBuffer();
    gl.bindVertexArray(surfVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, surfVbo);
    gl.bufferData(gl.ARRAY_BUFFER, uvArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, surfIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxArr, gl.STATIC_DRAW);
    gl.bindVertexArray(r.vao);

    // Static bounding box 12 edges
    const boxVerts = new Float32Array([
      -1,-1,-0.5,  1,-1,-0.5,   1,-1,-0.5,  1, 1,-0.5,   1, 1,-0.5, -1, 1,-0.5,  -1, 1,-0.5, -1,-1,-0.5,
      -1,-1, 0.5,  1,-1, 0.5,   1,-1, 0.5,  1, 1, 0.5,   1, 1, 0.5, -1, 1, 0.5,  -1, 1, 0.5, -1,-1, 0.5,
      -1,-1,-0.5, -1,-1, 0.5,   1,-1,-0.5,  1,-1, 0.5,   1, 1,-0.5,  1, 1, 0.5,  -1, 1,-0.5, -1, 1, 0.5,
    ]);

    r._p1Mesh = {
      solidProg, lineProg, surfProg,
      solidLocs: Object.assign(getCamLocs(solidProg), {
        uColor: gl.getUniformLocation(solidProg, 'uColor'),
        uDark: gl.getUniformLocation(solidProg, 'uDark'),
      }),
      lineLocs: Object.assign(getCamLocs(lineProg), {
        uColor: gl.getUniformLocation(lineProg, 'uColor'),
      }),
      surfLocs: Object.assign(getCamLocs(surfProg), {
        uTerrain: gl.getUniformLocation(surfProg, 'uTerrain'),
        uField: gl.getUniformLocation(surfProg, 'uField'),
        uTerrRange: gl.getUniformLocation(surfProg, 'uTerrRange'),
        uTexelStep: gl.getUniformLocation(surfProg, 'uTexelStep'),
        uSurfaceMode: gl.getUniformLocation(surfProg, 'uSurfaceMode'),
        uTerrainOpaque: gl.getUniformLocation(surfProg, 'uTerrainOpaque'),
      }),
      solidVao, solidVbo,
      lineVao, lineVbo,
      surfVao, surfVbo, surfIbo, surfCount: idxArr.length,
      boxVerts,
    };
    return r._p1Mesh;
  }

  function p1BuildBodyGeom(vertsFlat, faces, nSlices, nAngles, domain) {
    const Lx = (domain && domain[0]) || 3200.0;
    const Ly = (domain && domain[1]) || 3200.0;
    const Lz = (domain && domain[2]) || 1600.0;
    const nV = Math.floor(vertsFlat.length / 3);
    const wv = new Float32Array(nV * 3);
    let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9, minZ = 1e9, maxZ = -1e9;
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < nV; ++i) {
      const wx = (vertsFlat[i * 3] / Lx) * 2.0 - 1.0;
      const wy = (vertsFlat[i * 3 + 1] / Ly) * 2.0 - 1.0;
      const wz = 0.5 - (vertsFlat[i * 3 + 2] / Lz);
      wv[i * 3] = wx; wv[i * 3 + 1] = wy; wv[i * 3 + 2] = wz;
      if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
      if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
      if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
      sx += wx; sy += wy; sz += wz;
    }
    const nF = Math.floor(faces.length / 3);
    const triBuf = new Float32Array(nF * 18); // 3 verts * (pos3 + norm3)
    const wireBuf = new Float32Array(nF * 18); // 3 edges * 2 verts * pos3
    let tp = 0, wp = 0;
    for (let f = 0; f < nF; ++f) {
      const i0 = faces[f * 3] * 3;
      const i1 = faces[f * 3 + 1] * 3;
      const i2 = faces[f * 3 + 2] * 3;
      const x0 = wv[i0], y0 = wv[i0 + 1], z0 = wv[i0 + 2];
      const x1 = wv[i1], y1 = wv[i1 + 1], z1 = wv[i1 + 2];
      const x2 = wv[i2], y2 = wv[i2 + 1], z2 = wv[i2 + 2];
      const ax = x1 - x0, ay = y1 - y0, az = z1 - z0;
      const bx = x2 - x0, by = y2 - y0, bz = z2 - z0;
      let nx = ay * bz - az * by;
      let ny = az * bx - ax * bz;
      let nz = ax * by - ay * bx;
      const nl = Math.hypot(nx, ny, nz) || 1.0;
      nx /= nl; ny /= nl; nz /= nl;
      triBuf[tp++] = x0; triBuf[tp++] = y0; triBuf[tp++] = z0; triBuf[tp++] = nx; triBuf[tp++] = ny; triBuf[tp++] = nz;
      triBuf[tp++] = x1; triBuf[tp++] = y1; triBuf[tp++] = z1; triBuf[tp++] = nx; triBuf[tp++] = ny; triBuf[tp++] = nz;
      triBuf[tp++] = x2; triBuf[tp++] = y2; triBuf[tp++] = z2; triBuf[tp++] = nx; triBuf[tp++] = ny; triBuf[tp++] = nz;
      wireBuf[wp++] = x0; wireBuf[wp++] = y0; wireBuf[wp++] = z0; wireBuf[wp++] = x1; wireBuf[wp++] = y1; wireBuf[wp++] = z1;
      wireBuf[wp++] = x1; wireBuf[wp++] = y1; wireBuf[wp++] = z1; wireBuf[wp++] = x2; wireBuf[wp++] = y2; wireBuf[wp++] = z2;
      wireBuf[wp++] = x2; wireBuf[wp++] = y2; wireBuf[wp++] = z2; wireBuf[wp++] = x0; wireBuf[wp++] = y0; wireBuf[wp++] = z0;
    }

    // Horizontal Mod3D cross-section rings + 4 vertical spine ribs for crisp cage readability
    const sN = nSlices || 6;
    const mN = nAngles || 12;
    const ribStep = Math.max(1, Math.floor(mN / 4));
    const nRibs = Math.ceil(mN / ribStep);
    const ringSegs = sN * mN;
    const ribSegs = (sN - 1) * nRibs;
    const secBuf = new Float32Array((ringSegs + ribSegs) * 6);
    let sp = 0;
    for (let s = 0; s < sN; ++s) {
      const base = s * mN;
      for (let m = 0; m < mN; ++m) {
        const a = (base + m) * 3;
        const b = (base + ((m + 1) % mN)) * 3;
        secBuf[sp++] = wv[a]; secBuf[sp++] = wv[a + 1]; secBuf[sp++] = wv[a + 2];
        secBuf[sp++] = wv[b]; secBuf[sp++] = wv[b + 1]; secBuf[sp++] = wv[b + 2];
      }
    }
    const ringOnlyVerts = ringSegs * 2;
    for (let m = 0; m < mN; m += ribStep) {
      for (let s = 0; s < sN - 1; ++s) {
        const a = (s * mN + m) * 3;
        const b = ((s + 1) * mN + m) * 3;
        secBuf[sp++] = wv[a]; secBuf[sp++] = wv[a + 1]; secBuf[sp++] = wv[a + 2];
        secBuf[sp++] = wv[b]; secBuf[sp++] = wv[b + 1]; secBuf[sp++] = wv[b + 2];
      }
    }
    return {
      triBuf, triVerts: nF * 3,
      wireBuf, wireVerts: nF * 6,
      secBuf, ringOnlyVerts, cageVerts: (ringSegs + ribSegs) * 2,
      bbox: [minX, maxX, minY, maxY, minZ, maxZ],
      center: [sx / Math.max(1, nV), sy / Math.max(1, nV), sz / Math.max(1, nV)],
    };
  }

  function drawPolyhedral3D(targetCanvas, bodies, overlayCageBodies, terrData, nx, ny, nz, vmaxDisp, iySlice, showTriad, fieldSurf, sliceAxis) {
    const r = initWebGL3D();
    if (!r || r.unavailable) {
      drawPlaceholder(targetCanvas, "WebGL2 unavailable in this browser");
      return;
    }
    const pm = initPolyMesh3D(r);
    if (!pm) {
      drawPlaceholder(targetCanvas, "WebGL2 polyhedral shader unavailable");
      return;
    }
    const gl = r.gl;
    const w = targetCanvas.width, h = targetCanvas.height;
    if (r.canvas.width !== w || r.canvas.height !== h) {
      r.canvas.width = w;
      r.canvas.height = h;
    }

    const vMeta = window.VOL3D_META || {};
    const faces = vMeta.p1_faces || [];
    const nSlices = vMeta.p1_n_slices || 6;
    const nAngles = vMeta.p1_n_angles || 12;
    const domain = vMeta.p1_domain || [3200.0, 3200.0, 1600.0];

    const basis = getCamBasis();
    const pal = getThemePalette();
    const dark = isDarkTheme();
    const bgRgb = parseHexRgb(pal.surfaceBg);
    const boxRgb = dark ? [0.58, 0.64, 0.74] : [0.28, 0.34, 0.44];
    const accRgb = parseHexRgb(pal.accent);
    const tanHalfFov = Math.tan((36.0 * Math.PI / 180.0) * 0.5);
    const aspect = w / Math.max(1, h);

    const setCam = (L) => {
      gl.uniform3fv(L.uCamPos, basis.camPos);
      gl.uniform3fv(L.uCamRight, basis.camRight);
      gl.uniform3fv(L.uCamUp, basis.camUp);
      gl.uniform3fv(L.uCamFwd, basis.camFwd);
      gl.uniform1f(L.uTanHalfFov, tanHalfFov);
      gl.uniform1f(L.uAspect, aspect);
    };
    const drawLines = (arr, count, rgba) => {
      gl.useProgram(pm.lineProg);
      setCam(pm.lineLocs);
      gl.uniform4f(pm.lineLocs.uColor, rgba[0], rgba[1], rgba[2], rgba[3]);
      gl.bindVertexArray(pm.lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, pm.lineVbo);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, count);
    };

    gl.viewport(0, 0, w, h);
    gl.clearColor(bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    try {
      // 1. Domain bounding box wireframe
      drawLines(pm.boxVerts, 24, [boxRgb[0], boxRgb[1], boxRgb[2], dark ? 0.58 : 0.62]);

      // 2. Optional active E-W / S-N profile slice plane (translucent tinted quad + crisp border)
      if (vol3dOpts.showSlice) {
        const sAxis = (sliceAxis === 1 || sliceAxis === 'sn') ? 1 : 0;
        const sN = Math.max(1, sAxis === 1 ? nx : ny);
        const sCoord = (((iySlice || 0) + 0.5) / sN) * 2.0 - 1.0;
        const sLines = sAxis === 1
          ? new Float32Array([
              sCoord,-1,-0.5, sCoord, 1,-0.5,  sCoord, 1,-0.5, sCoord, 1, 0.5,
              sCoord, 1, 0.5, sCoord,-1, 0.5,  sCoord,-1, 0.5, sCoord,-1,-0.5,
            ])
          : new Float32Array([
              -1,sCoord,-0.5,  1,sCoord,-0.5,   1,sCoord,-0.5,  1,sCoord, 0.5,
               1,sCoord, 0.5, -1,sCoord, 0.5,  -1,sCoord, 0.5, -1,sCoord,-0.5,
            ]);
        // Subtle tinted plane fill (rendered before bodies with depthMask off so it never hides polyhedra)
        const sQuad = sAxis === 1
          ? new Float32Array([
              sCoord,-1,-0.5, 1,0,0,  sCoord, 1,-0.5, 1,0,0,  sCoord, 1, 0.5, 1,0,0,
              sCoord,-1,-0.5, 1,0,0,  sCoord, 1, 0.5, 1,0,0,  sCoord,-1, 0.5, 1,0,0,
            ])
          : new Float32Array([
              -1,sCoord,-0.5, 0,1,0,   1,sCoord,-0.5, 0,1,0,   1,sCoord, 0.5, 0,1,0,
              -1,sCoord,-0.5, 0,1,0,   1,sCoord, 0.5, 0,1,0,  -1,sCoord, 0.5, 0,1,0,
            ]);
        gl.depthMask(false);
        gl.useProgram(pm.solidProg);
        setCam(pm.solidLocs);
        gl.uniform4f(pm.solidLocs.uColor, accRgb[0], accRgb[1], accRgb[2], 0.11);
        gl.uniform1f(pm.solidLocs.uDark, dark ? 1.0 : 0.0);
        gl.bindVertexArray(pm.solidVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, pm.solidVbo);
        gl.bufferData(gl.ARRAY_BUFFER, sQuad, gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.depthMask(true);
        drawLines(sLines, 16, [accRgb[0], accRgb[1], accRgb[2], 0.92]);
      }

      // 3. Build & sort analytical polyhedral bodies (inner/smaller first, enclosing outer shells translucent)
      const items = [];
      if (Array.isArray(bodies) && faces.length >= 3) {
        for (let bi = 0; bi < bodies.length; ++bi) {
          const b = bodies[bi];
          if (!b || !Array.isArray(b.verts) || b.verts.length < 9) continue;
          const geom = p1BuildBodyGeom(b.verts, faces, nSlices, nAngles, domain);
          items.push({ b, geom, vol: Number(b.vol) || 1.0, enclosing: false });
        }
      }
      items.sort((a, b) => a.vol - b.vol);
      for (let i = 0; i < items.length; ++i) {
        for (let j = i + 1; j < items.length; ++j) {
          const bb = items[j].geom.bbox;
          const c = items[i].geom.center;
          if (c[0] >= bb[0] && c[0] <= bb[1] && c[1] >= bb[2] && c[1] <= bb[3] && c[2] >= bb[4] && c[2] <= bb[5]) {
            items[j].enclosing = true;
          }
        }
      }

      const opSlider = Math.max(0.25, Math.min(3.0, Number(vol3dOpts.opacity) || 1.2));
      const baseAlpha = overlayCageBodies
        ? Math.min(0.80, 0.30 + 0.42 * opSlider)
        : (opSlider >= 1.15 ? 0.96 : Math.max(0.32, 0.24 + 0.62 * opSlider));

      // Draw opaque/inner bodies first (depth-write ON), then translucent/enclosing bodies (depth-write OFF)
      const opaqueItems = [];
      const transItems = [];
      for (const it of items) {
        const a = it.enclosing ? Math.min(baseAlpha, 0.38) : baseAlpha;
        it.alpha = a;
        if (a >= 0.92) opaqueItems.push(it);
        else transItems.push(it);
      }

      const drawSolidMesh = (it) => {
        gl.useProgram(pm.solidProg);
        setCam(pm.solidLocs);
        gl.uniform4f(pm.solidLocs.uColor, it.rgb[0], it.rgb[1], it.rgb[2], it.alpha);
        gl.uniform1f(pm.solidLocs.uDark, dark ? 1.0 : 0.0);
        gl.bindVertexArray(pm.solidVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, pm.solidVbo);
        gl.bufferData(gl.ARRAY_BUFFER, it.geom.triBuf, gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, it.geom.triVerts);
      };

      const renderSolidPass = (list, writeDepth, prePassDepthOnly) => {
        if (!list.length) return;
        for (const it of list) it.rgb = p1BodyColorRgb(it.b.rho, vmaxDisp);

        // Depth pre-pass for translucent solids: rejects back-faces & occluded bodies cleanly
        // and populates the depth buffer with exact Pred Solid depth for the GT cage & 3D crosshair.
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1.0, 1.0);
        if (prePassDepthOnly) {
          gl.colorMask(false, false, false, false);
          gl.depthMask(true);
          gl.depthFunc(gl.LEQUAL);
          for (const it of list) drawSolidMesh(it);
          gl.colorMask(true, true, true, true);
          gl.depthMask(false);
        } else {
          gl.depthMask(writeDepth);
        }

        for (const it of list) {
          drawSolidMesh(it);

          // Optional Pohanka triangle facet wireframe
          if (p1ShowWire) {
            const wCol = dark ? [0.92, 0.96, 1.0, 0.36] : [0.08, 0.12, 0.20, 0.32];
            drawLines(it.geom.wireBuf, it.geom.wireVerts, wCol);
          }
          // Mod3D horizontal cross-section polygon rings
          if (p1ShowSections) {
            const sCol = dark
              ? [Math.min(1.0, it.rgb[0] * 0.45 + 0.55), Math.min(1.0, it.rgb[1] * 0.45 + 0.55), Math.min(1.0, it.rgb[2] * 0.45 + 0.55), 0.72]
              : [it.rgb[0] * 0.35, it.rgb[1] * 0.35, it.rgb[2] * 0.35, 0.68];
            drawLines(it.geom.secBuf, it.geom.ringOnlyVerts, sCol);
          }
        }
        gl.disable(gl.POLYGON_OFFSET_FILL);
      };

      const nonEncTrans = transItems.filter((it) => !it.enclosing);
      const encTrans = transItems.filter((it) => it.enclosing);
      renderSolidPass(opaqueItems, true, false);
      renderSolidPass(nonEncTrans, false, true);
      renderSolidPass(encTrans, false, false);

      // 4. Optional Ground-Truth Wireframe Cage Overlay (for Panel 3 in Polyhedra mode)
      // Two-pass hardware depth test against Pred Solid:
      //   - Pass 1 (GREATER): portion inside/behind Pred Solid renders softly dimmed (x-ray hint).
      //   - Pass 2 (LEQUAL):  portion in front of/outside Pred Solid renders crisp & bright.
      if (Array.isArray(overlayCageBodies) && faces.length >= 3) {
        gl.depthMask(false);
        for (let bi = 0; bi < overlayCageBodies.length; ++bi) {
          const gb = overlayCageBodies[bi];
          if (!gb || !Array.isArray(gb.verts) || gb.verts.length < 9) continue;
          const gGeom = p1BuildBodyGeom(gb.verts, faces, nSlices, nAngles, domain);
          const cageRgb = (gb.rho >= 0)
            ? (dark ? [1.0, 0.84, 0.24] : [0.85, 0.12, 0.46])
            : (dark ? [0.18, 0.95, 0.88] : [0.0, 0.56, 0.62]);
          gl.depthFunc(gl.GREATER);
          drawLines(gGeom.secBuf, gGeom.cageVerts, [cageRgb[0], cageRgb[1], cageRgb[2], 0.24]);
          gl.depthFunc(gl.LEQUAL);
          drawLines(gGeom.secBuf, gGeom.cageVerts, [cageRgb[0], cageRgb[1], cageRgb[2], 0.95]);
        }
      }

      // 4b. Hardware depth-tested 3D Crosshair (true per-pixel occlusion inside/behind solid polyhedra!)
      if (showTriad && hoverCell) {
        const sAxisC = (sliceAxis === 1 || sliceAxis === 'sn') ? 1 : 0;
        const nHC = Math.max(1, sAxisC === 1 ? ny : nx);
        const nSC = Math.max(1, sAxisC === 1 ? nx : ny);
        const nZC = Math.max(1, nz || 32);
        const uHC = ((Math.max(0, Math.min(nHC - 1, hoverCell.ix || 0)) + 0.5) / nHC) * 2.0 - 1.0;
        const uSC = ((Math.max(0, Math.min(nSC - 1, iySlice || 0)) + 0.5) / nSC) * 2.0 - 1.0;
        const xW = sAxisC === 1 ? uSC : uHC;
        const yW = sAxisC === 1 ? uHC : uSC;
        const zW = 0.5 - ((Math.max(0, Math.min(nZC - 1, hoverCell.iz || 0)) + 0.5) / nZC);
        const tick = 0.045;
        const crossLines = new Float32Array([
          // Full domain orthogonal axes through (xW, yW, zW)
          -1.0, yW, zW,  1.0, yW, zW,
          xW, -1.0, zW,  xW,  1.0, zW,
          xW, yW,  0.5,  xW, yW, -0.5,
          // Small 3D diamond jack at the exact intersection point
          xW - tick, yW, zW,  xW, yW + tick, zW,   xW, yW + tick, zW,  xW + tick, yW, zW,
          xW + tick, yW, zW,  xW, yW - tick, zW,   xW, yW - tick, zW,  xW - tick, yW, zW,
          xW - tick, yW, zW,  xW, yW, zW + tick,   xW, yW, zW + tick,  xW + tick, yW, zW,
          xW + tick, yW, zW,  xW, yW, zW - tick,   xW, yW, zW - tick,  xW - tick, yW, zW,
        ]);
        const cRgb = dark ? [1.0, 0.91, 0.40] : [0.86, 0.15, 0.15];
        gl.depthMask(false);
        // Pass 1: portion OCCLUDED inside/behind solid bodies (softly dimmed x-ray hint)
        gl.depthFunc(gl.GREATER);
        drawLines(crossLines, 22, [cRgb[0], cRgb[1], cRgb[2], 0.22]);
        // Pass 2: portion IN FRONT of solid bodies (crisp full brightness)
        gl.depthFunc(gl.LEQUAL);
        drawLines(crossLines, 22, [cRgb[0], cRgb[1], cRgb[2], 0.95]);
      }

      // 5. Smooth hardware-rasterized 3D terrain relief / draped Bouguer gravity surface
      if (vol3dOpts.showTerrain && terrData) {
        const fieldBytes = fieldSurf ? (fieldSurf.bytes || fieldSurf) : null;
        const surfaceMode = fieldBytes ? ((fieldSurf && fieldSurf.mode) || 1) : 0;
        const terrRange = terr3dRanges.get(terrData) || [0.0, 0.25];
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        bindPooledTex2D(r, r.terrTexPool, 24, gl.TEXTURE2, terrData, nx, ny, true);
        bindPooledTex2D(r, r.fieldTexPool, 36, gl.TEXTURE3, fieldBytes, nx, ny, false);

        gl.useProgram(pm.surfProg);
        setCam(pm.surfLocs);
        gl.uniform1i(pm.surfLocs.uTerrain, 2);
        gl.uniform1i(pm.surfLocs.uField, 3);
        gl.uniform2f(pm.surfLocs.uTerrRange, terrRange[0], terrRange[1]);
        gl.uniform2f(pm.surfLocs.uTexelStep, 1.0 / nx, 1.0 / ny);
        gl.uniform1i(pm.surfLocs.uSurfaceMode, surfaceMode);
        gl.uniform1i(pm.surfLocs.uTerrainOpaque, vol3dOpts.terrainOpaque ? 1 : 0);
        gl.depthMask(Boolean(vol3dOpts.terrainOpaque));
        gl.bindVertexArray(pm.surfVao);
        gl.drawElements(gl.TRIANGLES, pm.surfCount, gl.UNSIGNED_SHORT, 0);
      }
    } finally {
      // Restore clean state for voxel raycaster drawVolume3D
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.colorMask(true, true, true, true);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      gl.bindVertexArray(r.vao);
    }

    const ctx = targetCanvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(r.canvas, 0, 0, w, h);
    if (showTriad) {
      drawAxisTriadOverlay(ctx, w, h, basis.camRight, basis.camUp, pal);
    }
  }

"""
    html = _replace_once(
        html,
        "  function drawVolume3D(",
        p1_webgl_mesh_js + "  function drawVolume3D(",
        "inject_webgl_poly_mesh",
    )

    # 6c. Hook native Polyhedral 3D rendering into renderCurrentVoxelData & renderOverviewGrid
    old_main_3d_js = """      if (tBytes) {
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
      } else {"""
    new_main_3d_js = """      const hasP1Mesh = Boolean(vMeta && Array.isArray(vMeta.p1_faces) && vMeta.p1_faces.length >= 3);
      const gtMeshes = (vs && Array.isArray(vs.gt_meshes)) ? vs.gt_meshes : null;
      const predMeshes = (ep3d && Array.isArray(ep3d.pred_meshes)) ? ep3d.pred_meshes[currentSampleIndex] : null;
      const useMeshMode = (p1RenderStyle === 'mesh' && hasP1Mesh && Boolean(gtMeshes));
      const p1TruthEl = document.getElementById('p1TruthTitle');
      const p1DiffEl = document.getElementById('p1DiffTitle');
      const p1DiffBadgeEl = document.getElementById('p1DiffBadge');
      if (p1TruthEl) p1TruthEl.textContent = useMeshMode ? 'Ground Truth 3D Polyhedra' : 'Ground Truth Density Contrast';
      if (p1DiffEl) p1DiffEl.innerHTML = useMeshMode ? '3D Geometry Overlay (Pred Solid + GT Cage)' : 'Inversion Residual Error (Predicted &minus; Ground Truth)';
      if (p1DiffBadgeEl) p1DiffBadgeEl.innerHTML = useMeshMode ? 'Poly Overlay' : '&Delta;&rho; Error';

      if (useMeshMode) {
        drawPolyhedral3D(cvsTruth, gtMeshes, null, terrData, nx, ny, nz, vmaxT, sliceIdx3d, true, truthSurf, sliceAxisInt);
      } else if (tBytes) {
        drawVolume3D(cvsTruth, tBytes, null, terrData, nx, ny, nz, vmaxT, vmaxT, vmaxT, sliceIdx3d, false, 112, true, truthSurf, sliceAxisInt);
      } else {
        drawPlaceholder(cvsTruth, "No 3D truth volume loaded (vol3d_meta.js)");
      }

      if (pBytes || (useMeshMode && Array.isArray(predMeshes))) {
        const usePredDiff = (!useMeshMode && vol3dOpts.predVolMode === 'diff' && Boolean(tBytes));
        const showDiffPanel = Boolean(chkShowDiff && chkShowDiff.checked && (useMeshMode || tBytes));
        const diffRange = (!useMeshMode && (usePredDiff || showDiffPanel) && pBytes && tBytes)
          ? computeVolDiffRangeCached(`vdiff:${ep3dKey}:${currentSampleIndex}`, pBytes, tBytes, vmaxP, vmaxT)
          : null;
        updateDiffVolBar(diffRange, !useMeshMode && showDiffPanel);
        if (useMeshMode && Array.isArray(predMeshes)) {
          if (vol3dOpts.predVolMode === 'diff') {
            drawPolyhedral3D(cvsPred, predMeshes, gtMeshes, terrData, nx, ny, nz, vmaxT, sliceIdx3d, true, predSurf, sliceAxisInt);
          } else {
            drawPolyhedral3D(cvsPred, predMeshes, null, terrData, nx, ny, nz, vmaxT, sliceIdx3d, true, predSurf, sliceAxisInt);
          }
          if (showDiffPanel) {
            drawPolyhedral3D(cvsDiff, predMeshes, gtMeshes, terrData, nx, ny, nz, vmaxT, sliceIdx3d, true, diffSurf, sliceAxisInt);
          }
        } else if (usePredDiff && diffRange) {
          drawVolume3D(cvsPred, pBytes, tBytes, terrData, nx, ny, nz, vmaxP, vmaxT, diffRange.vmax, sliceIdx3d, 2, 112, true, predSurf, sliceAxisInt);
          if (showDiffPanel) drawVolume3D(cvsDiff, pBytes, tBytes, terrData, nx, ny, nz, vmaxP, vmaxT, diffRange.vmax, sliceIdx3d, 2, 112, true, diffSurf, sliceAxisInt);
        } else {
          drawVolume3D(cvsPred, pBytes, null, terrData, nx, ny, nz, vmaxP, vmaxP, vmaxT, sliceIdx3d, false, 112, true, predSurf, sliceAxisInt);
          if (showDiffPanel && diffRange) drawVolume3D(cvsDiff, pBytes, tBytes, terrData, nx, ny, nz, vmaxP, vmaxT, diffRange.vmax, sliceIdx3d, 2, 112, true, diffSurf, sliceAxisInt);
        }
      } else {"""
    html = _replace_once(html, old_main_3d_js, new_main_3d_js, "hook_main_3d_mesh")

    old_grid_3d_js = """        if (cvsT) {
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
        }"""
    new_grid_3d_js = """        const hasP1MeshI = Boolean(vMeta && Array.isArray(vMeta.p1_faces) && vMeta.p1_faces.length >= 3);
        const gtMeshesI = (vs && Array.isArray(vs.gt_meshes)) ? vs.gt_meshes : null;
        const predMeshesI = (ep3d && Array.isArray(ep3d.pred_meshes)) ? ep3d.pred_meshes[i] : null;
        const useMeshI = (p1RenderStyle === 'mesh' && hasP1MeshI && Boolean(gtMeshesI));
        if (cvsT) {
          if (useMeshI) drawPolyhedral3D(cvsT, gtMeshesI, null, terrData, nx, ny, nz, vmaxT, slIdx, false, truthSurf, axInt);
          else if (tBytes) drawVolume3D(cvsT, tBytes, null, terrData, nx, ny, nz, vmaxT, vmaxT, vmaxT, slIdx, false, stepsMini, false, truthSurf, axInt);
          else drawPlaceholder(cvsT, "No 3D");
        }
        if (cvsP) {
          if (useMeshI && Array.isArray(predMeshesI)) {
            if (i === currentSampleIndex) updateDiffVolBar(null);
            const cageI = (vol3dOpts.predVolMode === 'diff') ? gtMeshesI : null;
            drawPolyhedral3D(cvsP, predMeshesI, cageI, terrData, nx, ny, nz, vmaxT, slIdx, false, predSurf, axInt);
          } else if (pBytes) {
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
        }"""
    html = _replace_once(html, old_grid_3d_js, new_grid_3d_js, "hook_grid_3d_mesh")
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
    val_misfit_t7: { dir: '\u2193', tip: 'Step t=7 neural amoeba Pohanka gravity misfit (lower is better).' },
    val_misfit_t8: { dir: '\u2193', tip: 'Step t=8 neural amoeba Pohanka gravity misfit (lower is better).' },
    val_misfit_t9: { dir: '\u2193', tip: 'Step t=9 neural amoeba Pohanka gravity misfit (lower is better).' },
    val_misfit_t10: { dir: '\u2193', tip: 'Step t=10 neural amoeba Pohanka gravity misfit (lower is better).' },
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
        { key: 'val_misfit_t8', color: '#f97316', label: 't=8', dash: true },
        { key: 'val_misfit_t9', color: '#06b6d4', label: 't=9' },
        { key: 'val_misfit_t10', color: '#22c55e', label: 't=10' },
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
    const stepsGrp = document.getElementById('p1StepsGroup');
    const wrap = document.getElementById('p1StepBtns');
    const infoPill = document.getElementById('p1BodyInfoPill');
    const btnMesh = document.getElementById('btnP1RenderMesh');
    const btnVox = document.getElementById('btnP1RenderVoxel');
    const lblWire = document.getElementById('lblP1Wire');
    const lblSec = document.getElementById('lblP1Sections');
    if (!bar) return;
    const vMeta = window.VOL3D_META || {};
    const hasMesh = Boolean(vMeta && Array.isArray(vMeta.p1_faces) && vMeta.p1_faces.length >= 3);
    if (btnMesh) {
      btnMesh.disabled = !hasMesh;
      btnMesh.classList.toggle('active', p1RenderStyle === 'mesh' && hasMesh);
    }
    if (btnVox) btnVox.classList.toggle('active', p1RenderStyle === 'voxel' || !hasMesh);
    if (lblWire) lblWire.style.display = (p1RenderStyle === 'mesh' && hasMesh) ? 'inline-flex' : 'none';
    if (lblSec) lblSec.style.display = (p1RenderStyle === 'mesh' && hasMesh) ? 'inline-flex' : 'none';

    const rec = getP1CurrentBaseRec();
    const stepsObj = (rec && rec.p1_steps && typeof rec.p1_steps === 'object') ? rec.p1_steps : null;
    bar.style.display = (hasMesh || stepsObj) ? 'flex' : 'none';
    if (stepsGrp) stepsGrp.style.display = stepsObj ? 'inline-flex' : 'none';
    if (!wrap) return;
    if (stepsObj) {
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
    }

    if (infoPill) {
      const activeObj = (stepsObj && p1ActiveStep !== 'final') ? (stepsObj[p1ActiveStep] || rec) : rec;
      const bList = (activeObj && Array.isArray(activeObj.p1_bodies)) ? activeObj.p1_bodies[currentSampleIndex] : null;
      const misVal = (activeObj && Array.isArray(activeObj.p1_misfits)) ? activeObj.p1_misfits[currentSampleIndex] : null;
      const stepLbl = p1ActiveStep === 'final' ? 'Final' : (p1ActiveStep === 'polish' ? 'Polish' : (p1ActiveStep === 't0' ? 't=0 Seed' : p1ActiveStep));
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

  const btnP1RenderMesh = document.getElementById('btnP1RenderMesh');
  const btnP1RenderVoxel = document.getElementById('btnP1RenderVoxel');
  const chkP1Wire = document.getElementById('chkP1Wire');
  const chkP1Sections = document.getElementById('chkP1Sections');
  if (btnP1RenderMesh) {
    btnP1RenderMesh.addEventListener('click', () => {
      p1RenderStyle = 'mesh';
      syncP1AmoebaToolbar();
      if (currentIndex >= 0) renderCurrentVoxelData();
    });
  }
  if (btnP1RenderVoxel) {
    btnP1RenderVoxel.addEventListener('click', () => {
      p1RenderStyle = 'voxel';
      syncP1AmoebaToolbar();
      if (currentIndex >= 0) renderCurrentVoxelData();
    });
  }
  if (chkP1Wire) {
    chkP1Wire.addEventListener('change', () => {
      p1ShowWire = Boolean(chkP1Wire.checked);
      if (currentIndex >= 0) renderCurrentVoxelData();
    });
  }
  if (chkP1Sections) {
    chkP1Sections.addEventListener('change', () => {
      p1ShowSections = Boolean(chkP1Sections.checked);
      if (currentIndex >= 0) renderCurrentVoxelData();
    });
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


def _describe_gt_scene(
    gt_dec: dict[str, torch.Tensor],
    gt_mask: torch.Tensor,
    bi: int,
    scene_type_id: int | None = None,
    terrain_type_id: int | None = None,
    relief_m: float | None = None,
) -> str:
    """Short human-readable geological + terrain tag for a validation scene."""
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
    prefix_bits = []
    if scene_type_id is not None and int(scene_type_id) > 0:
        prefix_bits.append(SCENE_TYPE_LABELS.get(int(scene_type_id), "Scene"))
    if terrain_type_id is not None:
        t_lbl = TERRAIN_TYPE_LABELS.get(int(terrain_type_id), "")
        if t_lbl:
            if relief_m is not None and relief_m >= 25.0:
                prefix_bits.append(f"{t_lbl} {int(round(relief_m))}m")
            else:
                prefix_bits.append(t_lbl)
    prefix = (" · ".join(prefix_bits) + " · ") if prefix_bits else ""
    return f"{prefix}{len(active)}b: " + " + ".join(parts)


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


def _extract_meshes_for_sample(decoded: dict[str, torch.Tensor], bi: int, exist_thresh: float = 0.5) -> list[dict]:
    """Extract exact analytical 3D polyhedral vertices, density, and volume for active bodies of sample ``bi``."""
    probs = decoded["exist_prob"][bi].detach().cpu()
    rhos = decoded["rho"][bi].detach().cpu()
    verts = decoded["verts"][bi].detach().cpu()  # (K, V, 3)
    vols = decoded["volume"][bi].detach().cpu() if "volume" in decoded else None
    out = []
    for k in range(probs.shape[0]):
        pk = float(probs[k])
        if not np.isfinite(pk) or pk < exist_thresh:
            continue
        rk = float(rhos[k])
        vk = verts[k].numpy()
        if not (np.isfinite(rk) and bool(np.isfinite(vk).all())):
            continue
        vol_k = float(vols[k]) if vols is not None and np.isfinite(float(vols[k])) else 1.0
        out.append({
            "p": round(pk, 3),
            "rho": round(rk, 3),
            "vol": int(round(max(1.0, vol_k))),
            "verts": [round(float(x), 1) for x in vk.reshape(-1).tolist()],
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
    terrain_b1hw: torch.Tensor | None = None,
) -> dict:
    """Encode rasterized 3D volumes, analytical 3D meshes, 64x64 predicted gz maps, misfits, and body summaries."""
    pred_b64_list = []
    vmax_pred_list = []
    pred_field_b64_list = []
    pred_field_vmax_list = []
    bodies_list = []
    meshes_list = []
    misfits_list = []

    gz_2d = gz_pred_flat[:n_samples].reshape(n_samples, 1, grid_h, grid_w)
    pf_64 = _upsample_2d_to_64(gz_2d)

    clean_f = clean_gz_b1hw[:n_samples].reshape(n_samples, -1)
    rms = torch.sqrt(clean_f.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
    mis_b = (torch.sqrt((gz_pred_flat[:n_samples] - clean_f).pow(2).mean(dim=1) + 1e-12) / rms).detach().cpu().tolist()

    for bi in range(n_samples):
        p_vol = rasterize_decoded_amoeba(
            decoded, batch_idx=bi, exist_thresh=exist_thresh, nx=NX, ny=NY, nz=NZ, cell=CELL_M,
            terrain_hw=terrain_b1hw,
        ).numpy()
        sm_vmax = float(sample_meta_list[bi].get("vmax", 0.6))
        vmax_s = max(0.1, sm_vmax, float(np.abs(p_vol).max()))
        p_b64, vmax_p = encode_vol3d_rle_b64(p_vol, vmax=vmax_s)
        pred_b64_list.append(p_b64)
        vmax_pred_list.append(vmax_p)

        pf_b64, pf_vmax = encode_field2d_i16_b64(pf_64[bi])
        pred_field_b64_list.append(pf_b64)
        pred_field_vmax_list.append(pf_vmax)
        bodies_list.append(_extract_bodies_summary(decoded, bi, exist_thresh=exist_thresh))
        meshes_list.append(_extract_meshes_for_sample(decoded, bi, exist_thresh=exist_thresh))
        misfits_list.append(round(float(mis_b[bi]), 4))

    return {
        "vmax_preds": vmax_pred_list,
        "pred_b64": pred_b64_list,
        "pred_field_b64": pred_field_b64_list,
        "pred_field_vmax": pred_field_vmax_list,
        "p1_bodies": bodies_list,
        "pred_meshes": meshes_list,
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

        # Ground-truth rasterized 3D volumes (strictly masked below terrain so voxels never intersect terrain)
        vtrue_vols = [
            rasterize_decoded_amoeba(
                vis_syn["gt_dec"], batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M,
                terrain_hw=vis_syn["terrain"],
            ).numpy()
            for bi in range(n_s)
        ]

        cur_ep = int(rec.get("epoch", 1))
        existing_samples = (self.meta or {}).get("samples") or []
        meta_json_path = os.path.join(self.save_dir, "vol3d_meta.json")
        has_mesh_meta = False
        if os.path.exists(meta_json_path):
            try:
                with open(meta_json_path, "r", encoding="utf-8") as f:
                    has_mesh_meta = "p1_faces" in json.load(f)
            except Exception:
                has_mesh_meta = False
        needs_meta = (
            self.meta is None
            or len(existing_samples) != n_s
            or not os.path.exists(os.path.join(self.save_dir, "vol3d_meta.js"))
            or not has_mesh_meta
        )
        scene_type_ids = vis_syn.get("scene_type_id")
        terrain_type_ids = vis_syn.get("terrain_type_id")
        if needs_meta:
            samples_meta = []
            for bi in range(n_s):
                tv = vtrue_vols[bi]
                _, _, iy_pk = np.unravel_index(np.argmax(np.abs(tv)), tv.shape)
                vmax_s = round(max(0.1, float(np.abs(tv).max())), 3)
                stid = int(scene_type_ids[bi].item()) if scene_type_ids is not None else None
                ttid = int(terrain_type_ids[bi].item()) if terrain_type_ids is not None else None
                rel_m = float(terr_64[bi].max() - terr_64[bi].min())
                samples_meta.append({
                    "id": bi,
                    "iy": int(iy_pk),
                    "y_km": round(float(y_km[iy_pk]), 2),
                    "vmax": vmax_s,
                    "tag": _describe_gt_scene(
                        vis_syn["gt_dec"], vis_syn["gt_mask"], bi,
                        scene_type_id=stid, terrain_type_id=ttid, relief_m=rel_m,
                    ),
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

        # Final predicted 3D volumes & 64x64 forward fields (hard-gated at p >= 0.5, strictly below terrain)
        final_dec = vis_out["final"]["decoded"]
        vpred_vols = [
            rasterize_decoded_amoeba(
                final_dec, batch_idx=bi, exist_thresh=0.5, nx=NX, ny=NY, nz=NZ, cell=CELL_M,
                terrain_hw=vis_syn["terrain"],
            ).numpy()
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

        # Enrich vol3d_meta with exact analytical Pohanka topology & ground-truth 3D polyhedral meshes
        if needs_meta and os.path.exists(meta_json_path):
            with open(meta_json_path, "r", encoding="utf-8") as f:
                meta_vol = json.load(f)
            faces_flat = build_stacked_prism_faces(self.cfg.n_slices, self.cfg.n_angles).reshape(-1).tolist()
            meta_vol["p1_faces"] = faces_flat
            meta_vol["p1_n_slices"] = int(self.cfg.n_slices)
            meta_vol["p1_n_angles"] = int(self.cfg.n_angles)
            meta_vol["p1_domain"] = [float(self.cfg.domain_x_m), float(self.cfg.domain_y_m), float(self.cfg.z_floor_m)]
            for bi in range(min(n_s, len(meta_vol.get("samples", [])))):
                meta_vol["samples"][bi]["gt_meshes"] = _extract_meshes_for_sample(vis_syn["gt_dec"], bi, exist_thresh=0.5)
            meta_vol_json = _safe_json_dumps(meta_vol)
            _atomic_write(meta_json_path, meta_vol_json)
            _atomic_write(
                os.path.join(self.save_dir, "vol3d_meta.js"),
                f"window.VOL3D_META = {meta_vol_json};\n",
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
                terrain_b1hw=vis_syn["terrain"],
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
                    terrain_b1hw=vis_syn["terrain"],
                )

        final_bodies = [_extract_bodies_summary(final_dec, bi, exist_thresh=0.5) for bi in range(n_s)]
        final_meshes = [_extract_meshes_for_sample(final_dec, bi, exist_thresh=0.5) for bi in range(n_s)]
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
        ep_payload_base["pred_meshes"] = final_meshes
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
    is_p2 = ckpt.get("arch") == "p2"
    if is_p2:
        model = PolyhedralAmoebaNetV2(cfg=cfg, **mk).eval()
    else:
        model = PolyhedralAmoebaNet(cfg=cfg, **mk).eval()
    model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
    with torch.no_grad():
        if is_p2:
            ev_t = int(ckpt.get("eval_max_steps", model.n_evo_steps))
            out = model(
                vis_syn["obs_gz"], vis_syn["terrain"], vis_syn["stations"],
                prior_vec=vis_syn["prior_vec"], n_evo_steps=ev_t, adaptive_stop=True,
            )
        else:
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
    eff_hard_prob = float(dk.get("hard_prob", 0.0))
    eff_clutter_prob = float(dk.get("clutter_prob", 0.0))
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
        hard_prob=eff_hard_prob,
        clutter_prob=eff_clutter_prob,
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

    # Check existing vol3d_index & vol3d_best so we re-eval best_p1.pt if epoch changed or pred_meshes missing
    existing_best_ep = None
    best_has_meshes = False
    idx_path = os.path.join(save_dir, "vol3d_index.json")
    best_json_path = os.path.join(save_dir, "vol3d_best.json")
    if os.path.exists(idx_path):
        try:
            with open(idx_path, "r", encoding="utf-8") as f:
                existing_best_ep = json.load(f).get("best")
        except Exception:
            existing_best_ep = None
    if os.path.exists(best_json_path):
        try:
            with open(best_json_path, "r", encoding="utf-8") as f:
                best_has_meshes = "pred_meshes" in json.load(f)
        except Exception:
            best_has_meshes = False

    last_ep, last_out, last_pol = _eval_ckpt_for_dashboard(last_path, vis_syn, cfg, polish_steps=polish_steps)
    best_ep = last_ep
    if os.path.exists(best_path):
        best_meta = torch.load(best_path, map_location="cpu", weights_only=False)
        best_ep = int(best_meta.get("epoch", last_ep))
        del best_meta
        if best_ep != last_ep and (existing_best_ep != best_ep or not best_has_meshes):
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
