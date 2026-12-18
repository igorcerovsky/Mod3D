"""Export the trained transformer to ONNX for C++ inference (inv::NeuralPriorInference).

    python export_onnx.py --checkpoint ./checkpoints/best_swin3d.pt --output ./models/inv_swin3d.onnx

Interface (static shapes, matches neural_prior.hpp):
    v1-v4 input  "observation_field" (1, 2, 64, 64): [gz mGal, terrain depth / domain depth]
          output "density_volume"    (1, 1, 32, 64, 64): g/cm^3 for 50 m training cells
    v5-v6 input  "observation_field" (1, 5, 64, 64): [gz, terr, valid_mask, log(aspect), clearance]
          output "density_volume"    (1, 1, 32, 64, 64)
          output "log_var_volume"    (1, 1, 32, 64, 64)
    v7    input  "observation_field" (1, 6, 64, 64): [gz, terr, valid_mask, log(aspect), clearance, detrend_mode]
          output "density_volume"    (1, 1, 32, 64, 64)
          output "log_var_volume"    (1, 1, 32, 64, 64)
The export is verified against PyTorch with onnxruntime (CPU and CoreML MLProgram on macOS).
"""

import argparse
import hashlib
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn

from dataset import CELL, NX, NY, NZ
from model_swin3d import (
    PotentialFieldTransformer3DV5,
    PotentialFieldTransformer3DV6,
    PotentialFieldTransformer3DV7,
    PotentialFieldTransformer3DV9,
    PotentialFieldTransformer3DV11,
    PotentialFieldTransformer3DV12,
    create_model,
)


class _V5UncertaintyExportWrapper(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        return self.core.forward_uncertainty(x)


class _V11FgnUncertaintyExportWrapper(nn.Module):
    """Exports v11 with explicit ``(observation_field, z_noise)`` inputs for CoreML FGN ensembles."""

    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor, z_noise: torch.Tensor):
        return self.core.forward_uncertainty(x, z_noise=z_noise)


class _V14PriorExportWrapper(nn.Module):
    """Exports v14 with explicit ``(observation_field, prior_vec)`` inputs."""

    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor, prior_vec: torch.Tensor):
        return self.core.forward_uncertainty(x, prior=prior_vec)


class _V14FgnPriorExportWrapper(nn.Module):
    """Exports v14 with explicit ``(observation_field, z_noise, prior_vec)`` inputs for FGN + priors."""

    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor, z_noise: torch.Tensor, prior_vec: torch.Tensor):
        return self.core.forward_uncertainty(x, z_noise=z_noise, prior=prior_vec)


def deduplicate_onnx_constants(model_path: str, min_bytes: int = 1024) -> tuple[int, int]:
    """Share identical large ``Constant`` tensors across repeated ops (e.g. ``OddPyramidGravity``).

    PyTorch's legacy ONNX exporter emits a fresh inline ``Constant`` node on every call to a module
    holding non-persistent buffers (such as ``g_64`` / ``g_mid`` kernels across primal-dual steps
    and ``amp_proj``). Rewiring later duplicates to the first canonical ``Constant`` output preserves
    topological order and exact numerical outputs while removing megabytes of redundant weights.
    Returns ``(removed_nodes, saved_bytes)``.
    """
    try:
        import onnx
    except ImportError:
        return 0, 0

    om = onnx.load(model_path)
    graph = om.graph
    protected_outputs = {o.name for o in graph.output}
    seen: dict[tuple, str] = {}
    remap: dict[str, str] = {}
    new_nodes = []
    removed_nodes = 0
    saved_bytes = 0

    for nd in graph.node:
        if (
            nd.op_type == "Constant"
            and len(nd.output) == 1
            and nd.output[0] not in protected_outputs
            and len(nd.attribute) == 1
            and nd.attribute[0].name == "value"
            and nd.attribute[0].type == onnx.AttributeProto.TENSOR
        ):
            t = nd.attribute[0].t
            if t.raw_data:
                raw = t.raw_data
            else:
                t_norm = onnx.TensorProto()
                t_norm.CopyFrom(t)
                t_norm.name = ""
                raw = t_norm.SerializeToString()
            if len(raw) >= min_bytes:
                key = (int(t.data_type), tuple(int(d) for d in t.dims), hashlib.sha256(raw).digest())
                if key in seen:
                    remap[nd.output[0]] = seen[key]
                    removed_nodes += 1
                    saved_bytes += len(raw)
                    continue
                seen[key] = nd.output[0]
        new_nodes.append(nd)

    if not remap:
        return 0, 0

    def _rewrite_graph(g):
        for nd in g.node:
            for idx, inp in enumerate(nd.input):
                if inp in remap:
                    nd.input[idx] = remap[inp]
            for attr in nd.attribute:
                if attr.type == onnx.AttributeProto.GRAPH and attr.g is not None:
                    _rewrite_graph(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        _rewrite_graph(sg)

    del graph.node[:]
    graph.node.extend(new_nodes)
    kept_vi = [vi for vi in graph.value_info if vi.name not in remap]
    if len(kept_vi) != len(graph.value_info):
        del graph.value_info[:]
        graph.value_info.extend(kept_vi)
    _rewrite_graph(graph)
    onnx.save(om, model_path)
    return removed_nodes, saved_bytes


def export_checkpoint_to_onnx(checkpoint: str, output: str, opset: int = 17, verify: bool = True,
                              variant: str | None = None, verify_mps: bool = True,
                              fgn_input: bool = False, prior_input: bool | None = None):
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    ck = torch.load(checkpoint, map_location="cpu")
    g = ck.get("grid", {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL})
    arch = dict(ck.get("arch", {}))
    if variant is not None:
        arch["variant"] = variant
    model = create_model(g["nx"], g["ny"], g["nz"], **arch)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    resolved_variant = arch.get("variant")
    is_v14 = type(model).__name__ == "PotentialFieldTransformer3DV14" or resolved_variant == "v14"
    is_v13 = type(model).__name__ == "PotentialFieldTransformer3DV13" or resolved_variant == "v13"
    is_v11 = isinstance(model, (PotentialFieldTransformer3DV11, PotentialFieldTransformer3DV12)) or resolved_variant in ("v11", "v11.1", "v12", "v13", "v13_ground", "v14") or is_v13 or is_v14
    is_v7 = isinstance(model, (PotentialFieldTransformer3DV7, PotentialFieldTransformer3DV9, PotentialFieldTransformer3DV11, PotentialFieldTransformer3DV12)) or resolved_variant in ("v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14") or is_v13 or is_v14
    is_v5_or_v6 = (
        isinstance(model, (PotentialFieldTransformer3DV5, PotentialFieldTransformer3DV6, PotentialFieldTransformer3DV7, PotentialFieldTransformer3DV9, PotentialFieldTransformer3DV11, PotentialFieldTransformer3DV12))
        or resolved_variant in ("v5", "v6", "v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14")
        or is_v13 or is_v14
    )
    is_v6 = isinstance(model, (PotentialFieldTransformer3DV6, PotentialFieldTransformer3DV7, PotentialFieldTransformer3DV9, PotentialFieldTransformer3DV11, PotentialFieldTransformer3DV12)) or resolved_variant in ("v6", "v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14") or is_v13 or is_v14
    in_ch = 13 if is_v13 else (6 if is_v7 else (5 if is_v5_or_v6 else 2))
    x = torch.zeros(1, in_ch, g["nx"], g["ny"])
    xx, yy = np.meshgrid(np.arange(g["nx"]) - 0.5 * g["nx"], np.arange(g["ny"]) - 0.5 * g["ny"], indexing="ij")
    x[0, 0] = torch.from_numpy(1.5 * np.exp(-(xx ** 2 + yy ** 2) / 60.0)).float()
    x[0, 1] = torch.from_numpy(0.05 * (1 + np.sin(xx / 9.0))).float()
    if is_v5_or_v6:
        x[0, 2] = 1.0
        x[0, 3] = 0.0
        x[0, 4] = 0.35 / g.get("cell", CELL)
    if is_v7:
        x[0, 5] = 1.0
    if is_v13:
        x[0, 6] = torch.from_numpy(35.0 * np.exp(-(xx ** 2 + yy ** 2) / 40.0)).float()
        x[0, 7] = torch.from_numpy(-15.0 * (xx / 10.0) * np.exp(-(xx ** 2 + yy ** 2) / 40.0)).float()
        x[0, 8] = torch.from_numpy(-15.0 * (yy / 10.0) * np.exp(-(xx ** 2 + yy ** 2) / 40.0)).float()
        x[0, 11] = 1.0
        x[0, 12] = 80.0 / g.get("cell", CELL)

    use_fgn_io = bool(fgn_input and is_v11)
    use_prior_io = bool((is_v14 if prior_input is None else prior_input) and is_v14)
    prior_vec = None
    if use_prior_io:
        prior_dim = int(getattr(model, "prior_dim", 7))
        prior_vec = torch.zeros(1, prior_dim, dtype=x.dtype)
        prior_vec[0, 0] = 1.0
        prior_vec[0, 1] = -2.67 / 2.67
        prior_vec[0, 2] = -2.20 / 2.67
        prior_vec[0, 3] = 1.0
    if use_fgn_io and use_prior_io:
        fgn_dim = int(getattr(model, "fgn_dim", 32))
        z_noise = torch.randn(1, fgn_dim, generator=torch.Generator().manual_seed(42))
        export_mod = _V14FgnPriorExportWrapper(model).eval()
        export_inputs = (x, z_noise, prior_vec)
        input_names = ["observation_field", "z_noise", "prior_vec"]
        feed_dict = {"observation_field": x.numpy(), "z_noise": z_noise.numpy(), "prior_vec": prior_vec.numpy()}
    elif use_prior_io:
        z_noise = None
        export_mod = _V14PriorExportWrapper(model).eval()
        export_inputs = (x, prior_vec)
        input_names = ["observation_field", "prior_vec"]
        feed_dict = {"observation_field": x.numpy(), "prior_vec": prior_vec.numpy()}
    elif use_fgn_io:
        fgn_dim = int(getattr(model, "fgn_dim", 32))
        z_noise = torch.randn(1, fgn_dim, generator=torch.Generator().manual_seed(42))
        export_mod = _V11FgnUncertaintyExportWrapper(model).eval()
        export_inputs = (x, z_noise)
        input_names = ["observation_field", "z_noise"]
        feed_dict = {"observation_field": x.numpy(), "z_noise": z_noise.numpy()}
    else:
        z_noise = None
        export_mod = _V5UncertaintyExportWrapper(model).eval() if is_v5_or_v6 else model
        export_inputs = (x,)
        input_names = ["observation_field"]
        feed_dict = {"observation_field": x.numpy()}
    output_names = ["density_volume", "log_var_volume"] if is_v5_or_v6 else ["density_volume"]

    for stale in (output, output + ".data"):
        if os.path.exists(stale):
            os.remove(stale)
    torch.onnx.export(
        export_mod, export_inputs, output, export_params=True, opset_version=opset,
        do_constant_folding=True, input_names=input_names,
        output_names=output_names, dynamo=False,
    )
    n_dedup, saved_b = deduplicate_onnx_constants(output)
    dedup_msg = f", deduped {n_dedup} constants (-{saved_b / 2**20:.1f} MiB)" if n_dedup > 0 else ""
    print(f"Exported {output} ({os.path.getsize(output) / 2**20:.1f} MB{dedup_msg}, in_ch={in_ch}, inputs={input_names}, outputs={output_names})")

    if not verify:
        return
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output, providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, feed_dict)
        with torch.no_grad():
            y_t = export_mod(*export_inputs)
            if not isinstance(y_t, tuple):
                y_t = (y_t,)
            y_t = [t.numpy() for t in y_t]
        for name, yo, yt in zip(output_names, y_onnx, y_t):
            err = float(np.abs(yo - yt).max() / (np.abs(yt).max() + 1e-12))
            print(f"onnxruntime CPU check ({name}): shape {yo.shape}, max rel diff {err:.2e}")
            assert err < 1e-3, f"CPU parity check failed for {name}: rel diff {err}"

        if "CoreMLExecutionProvider" in ort.get_available_providers():
            with tempfile.TemporaryDirectory(prefix="inv_coreml_verify_") as cache_dir:
                coreml_opts = {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "RequireStaticInputShapes": "1",
                    "ModelCacheDirectory": cache_dir,
                }
                cm_sess = ort.InferenceSession(
                    output,
                    providers=[("CoreMLExecutionProvider", coreml_opts), "CPUExecutionProvider"],
                )
                y_cm = cm_sess.run(None, feed_dict)
                for name, yo, yt in zip(output_names, y_cm, y_t):
                    assert np.isfinite(yo).all(), f"CoreML output {name} contains NaN/Inf"
                    denom = float(np.abs(yt).max()) + 1e-12
                    err_cm = float(np.abs(yo - yt).max() / denom)
                    rmse_cm = float(np.sqrt(np.mean((yo - yt) ** 2)) / denom)
                    print(
                        f"onnxruntime CoreML MLProgram check ({name}): shape {yo.shape}, "
                        f"max rel diff {err_cm:.2e}, rmse rel {rmse_cm:.2e}"
                    )
                    assert rmse_cm < 2e-3 and err_cm < 5.0e-2, (
                        f"CoreML parity check failed for {name}: max rel diff {err_cm:.2e}, rmse rel {rmse_cm:.2e}"
                    )

        if is_v6 and verify_mps and torch.backends.mps.is_available():
            m16 = create_model(g["nx"], g["ny"], g["nz"], **arch).to("mps").half().eval()
            m16.load_state_dict(ck["model_state_dict"])
            z16 = None if z_noise is None else z_noise.to("mps").half()
            p16 = None if prior_vec is None else prior_vec.to("mps").half()
            with torch.no_grad():
                for clr_v in (0.007, 4.0, 8.0):
                    x16 = x.clone().to("mps").half()
                    x16[:, 4] = clr_v
                    if use_prior_io:
                        d16, lv16 = m16.forward_uncertainty(x16, z_noise=z16, prior=p16)
                    elif use_fgn_io:
                        d16, lv16 = m16.forward_uncertainty(x16, z_noise=z16)
                    else:
                        d16, lv16 = m16.forward_uncertainty(x16)
                    assert torch.isfinite(d16).all() and torch.isfinite(lv16).all(), (
                        f"V6/V7/V11 FP16 produced NaN/Inf at clearance={clr_v}"
                    )
                if in_ch >= 13:
                    for mod_name, zero_sl in (("gz_only", slice(6, 13)), ("ftg_only", slice(0, 6))):
                        xm = x.clone().to("mps").half()
                        if mod_name == "ftg_only":
                            xm[:, 0] = 0.0
                            xm[:, 2] = 0.0
                            xm[:, 4] = 0.0
                            xm[:, 5] = 0.0
                        else:
                            xm[:, zero_sl] = 0.0
                        dm, lvm = (
                            m16.forward_uncertainty(xm, z_noise=z16) if use_fgn_io
                            else m16.forward_uncertainty(xm)
                        )
                        assert torch.isfinite(dm).all() and torch.isfinite(lvm).all(), (
                            f"v13 FP16 produced NaN/Inf in modality={mod_name}"
                        )
            mod_msg = " + v13 modalities [gz_only, ftg_only, joint]" if in_ch >= 13 else ""
            print(f"V6/V7/V11 FP16 NaN=0 check passed on MPS across clr=[0.007, 4.0, 8.0]{mod_msg}")
    except ImportError:
        print("onnxruntime not installed; skipped verification")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="./checkpoints/best_swin3d.pt")
    ap.add_argument("--output", default="./models/inv_swin3d.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--variant", default=None, choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14"])
    ap.add_argument("--fgn-input", action="store_true",
                    help="v11+ only: expose z_noise (1, fgn_dim) as an ONNX input for CoreML FGN ensembles")
    ap.add_argument("--prior-input", action=argparse.BooleanOptionalAction, default=None,
                    help="v14 only: expose prior_vec (1, 7) as an ONNX input (default: enabled for v14; --no-prior-input exports 1-input blind drop-in)")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-mps", action="store_true")
    args = ap.parse_args()
    export_checkpoint_to_onnx(
        args.checkpoint, args.output, opset=args.opset, verify=not args.no_verify,
        variant=args.variant, verify_mps=not args.no_mps, fgn_input=args.fgn_input,
        prior_input=args.prior_input,
    )


if __name__ == "__main__":
    main()
