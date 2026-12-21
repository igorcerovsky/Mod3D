window.DEMO_P_MODELS = [
  {
    "id": "p1_hard",
    "label": "p1 Hard + SliceAttn (7 Structural Regimes + Clutter)",
    "file": "demo_p1_hard.js",
    "best_epoch": 269,
    "n_samples": 32,
    "metrics": {
      "iou_3d": 0.6528,
      "cnt_acc": 0.9375,
      "misfit_hard": 0.064,
      "rho_mae": 0.1911,
      "polish_iou": 0.6687,
      "polish_misfit": 0.0265
    }
  },
  {
    "id": "p1_base",
    "label": "p1 Base (1-3 Multi-Body Polyhedra)",
    "file": "demo_p1_base.js",
    "best_epoch": 60,
    "n_samples": 32,
    "metrics": {
      "iou_3d": 0.6433,
      "cnt_acc": 0.9062,
      "misfit_hard": 0.0604,
      "rho_mae": 0.2131,
      "polish_iou": 0.6646,
      "polish_misfit": 0.0243
    }
  }
];
