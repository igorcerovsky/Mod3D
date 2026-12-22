window.DEMO_P_MODELS = [
  {
    "id": "p1_hard",
    "label": "p1 Hard + SliceAttn (7 Regimes + Rough Terrain)",
    "file": "demo_p1_hard.js",
    "best_epoch": 269,
    "n_samples": 32,
    "metrics": {
      "iou_3d": 0.595,
      "cnt_acc": 0.7812,
      "misfit_hard": 0.1026,
      "rho_mae": 0.2172,
      "polish_iou": 0.6054,
      "polish_misfit": 0.0268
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
  },
  {
    "id": "p2_hard",
    "label": "p2 Hard (Residual Spawning + Rough Terrain, T=9)",
    "file": "demo_p2_hard.js",
    "best_epoch": 248,
    "n_samples": 32,
    "metrics": {
      "iou_3d": 0.5878,
      "cnt_acc": 0.875,
      "misfit_hard": 0.0995,
      "rho_mae": 0.231,
      "polish_iou": 0.6115,
      "polish_misfit": 0.0289
    }
  }
];
