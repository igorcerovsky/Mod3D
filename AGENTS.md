# Mod3D — Project Context & Guidance

Mod3D is a real-time 2.5D/3D potential-field (gravity, Marussi tensor, magnetic) forward modeling and inversion suite combining analytical polyhedral physics with 3D focusing and transformer-based neural priors.

## Architectural Intent

- **Decoupled cores**: `units/`, `pfld/`, `profiler/` (C++17), `.inv/include/inv/`, and `mod3d_core` (`include/mod3d/`, `src/`, C++20) are pure computational libraries and stay independent of Qt, OpenGL, and `gui/`.
- **Physical consistency**: Core physics operates in SI units, converting to geophysical display units (`g/cm^3`, `mGal`, Eötvös, `nT`) at UI and I/O boundaries. Interactive modeling paths aim for real-time responsiveness.
- **Neural inversion (`.inv`)**: Pairs C++20 inference/focusing with the PyTorch training & ONNX/CoreML export pipeline in `.inv/python/` (using `.inv/python/.venv/bin/python`) and verification scripts in `.verify/`. Check `.inv/README.md` and `.inv/python/models/` for the active model generation rather than assuming fixed legacy tensor shapes.

## Working Style

- Inspect existing code, `CMakeLists.txt`, and tests (`build/`, `profiler/build/`, `.inv/python/`) to guide changes rather than following rigid recipes.
- Use subagents when helpful to keep context clean—e.g., `build-verifier` (`flash`) for noisy CMake/CTest/Python runs, `research` for broad codebase surveys, and `physics-inversion-auditor` (`pro`) when changing subtle potential-field math, unit/axis conventions, or neural inversion physics.
