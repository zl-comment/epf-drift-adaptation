"""Locate the first invalid GateTS operation on the 2021 training split.

Only the diagnostic disables the production fallback to reproduce the old path.
No predictions or scores are exported.
The hooks do not consume random numbers or alter model inputs or gradients.
"""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import argparse
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defaults2021 as d
from forecasting import aligned_runner as ar
from forecasting.gatets import model as gate

BASE = "1335401eaf4aed4b2f07197cb8f01683f6b97a93"
BRANCH = "research/ae-v2-gatets-20261216"


def stats(x):
    x = x.detach()
    ok = torch.isfinite(x)
    return dict(shape=list(x.shape), bad=int((~ok).sum()), maxabs=float(x[ok].abs().max()) if ok.any() else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--split-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:3")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(4)
    sources = d.dev.source_hashes()
    for path in (Path(__file__), Path(d.__file__)):
        sources[str(path.resolve().relative_to(d.dev.ROOT))] = d.dev.digest(path)
    parts = d.dev.cached_splits(a, "NSW1", d.FOLD, sources)
    cfg = d.dev.load_forecast_config(d.dev.CONFIG)
    cfg["project_root"] = str(a.repo)
    model_id = "gatets_adapter"
    trial = d.DEFAULT_ANCHORS[model_id]
    report = dict(base=BASE, branch=BRANCH, sources=sources, training=d.TRAIN, seed=d.SEED,
                  params=trial, inputs=d.inputs(parts), torch=torch.__version__, device=a.device,
                  gpu=torch.cuda.get_device_name(a.device), step=0)
    state = {}
    forward, clip = ar._forward, torch.nn.utils.clip_grad_norm_

    def run(m, kind, batch):
        if not m.training:
            return forward(m, kind, batch)
        report["step"] += 1
        state.clear()
        state.update(model=m, batch=batch, rng=torch.cuda.get_rng_state(a.device))
        q, out = forward(m, kind, batch)
        if not torch.isfinite(q).all():
            report.update(stage="forecast", forecast=stats(q))
            raise FloatingPointError("Non-finite forward")
        return q, out

    def guard(params, *args, **kwargs):
        kwargs["error_if_nonfinite"] = True
        norm = clip(params, *args, **kwargs)
        if report["step"] % 200 == 0:
            print(report["step"], float(norm), flush=True)
        return norm

    def compare_operator(saved):
        # Same Q/K/V tensors and incoming cotangent, without the residual path,
        # loss or any expert. Restore RNG state, though kernels may draw different
        # dropout masks. Never propagate the resulting gradients to the model.
        args, kwargs, g, rng = saved
        qkv = [x.detach().requires_grad_() for x in args[:3]]
        details = dict(inputs=[stats(x) for x in qkv], incoming=stats(g))
        for tag, fused in (("default", True), ("math_only", False)):
            torch.cuda.set_rng_state(rng, a.device)
            with torch.backends.cuda.sdp_kernel(enable_flash=fused, enable_mem_efficient=fused,
                                                enable_math=True):
                y = torch.nn.functional.scaled_dot_product_attention(*qkv, *args[3:], **kwargs)
                dq, dk, dv = torch.autograd.grad(y, qkv, g)
            details[tag] = dict(grad_fn=type(y.grad_fn).__name__, output=stats(y),
                                d_query=stats(dq), d_key=stats(dk), d_value=stats(dv))
        return details

    def replay(math):
        m, batch = state["model"], state["batch"]
        m.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(state["rng"], a.device)
        trace = {}
        attention = torch.nn.functional.scaled_dot_product_attention
        saved = []
        def capture(*args, **kwargs):
            rng = torch.cuda.get_rng_state(a.device)
            y = attention(*args, **kwargs)
            y.register_hook(lambda g: saved.append((args, kwargs, g.detach(), rng)))
            return y

        def hook(name):
            def record(module, inputs, output):
                y = output[0] if isinstance(output, tuple) else output
                if isinstance(y, torch.Tensor):
                    if not torch.isfinite(y).all() and "first_bad_layer" not in trace:
                        trace.update(first_bad_layer=name, layer_in=stats(inputs[0]), layer_out=stats(y))
                    if name == "backbone.layers.0.self_attn":
                        trace["attention"] = dict(input=stats(inputs[0]), output=stats(y))
                        def check(g, where):
                            trace["attention"][where] = stats(g)
                        y.register_hook(lambda g: check(g, "grad_output"))
                        inputs[0].register_hook(lambda g: check(g, "grad_input_with_residual"))
            return record
        handles = [mod.register_forward_hook(hook(name)) for name, mod in m.named_modules()]
        try:
            with torch.backends.cuda.sdp_kernel(enable_flash=not math, enable_mem_efficient=not math,
                                                enable_math=True):
                with patch.object(torch.nn.functional, "scaled_dot_product_attention", capture):
                    q, _ = forward(m, model_id, batch)
                error = batch["target_quantile"] - q
                levels = torch.tensor(ar.QUANTILE_LEVELS, device=q.device, dtype=q.dtype)
                loss = torch.maximum(levels * error, (levels - 1) * error).mean()
                trace.update(forecast=stats(q), loss=float(loss) if torch.isfinite(loss) else None)
                loss.backward()
                trace["invalid_gradients"] = [name for name, p in m.named_parameters()
                                              if p.grad is not None and not torch.isfinite(p.grad).all()]
        finally:
            for handle in handles:
                handle.remove()
        if not math:
            # Only the first attention uses need_weights=False in this backbone.
            single, = saved
            trace["operator"] = compare_operator(single)
        return trace

    def reproduce():
        with patch.object(ar, "_forward", run), patch.object(torch.nn.utils, "clip_grad_norm_", guard):
            d._run_single_trial(model_id, trial, *(parts[k] for k in d.dev.ROLES), cfg,
                                seed=d.SEED, device=a.device, neural_overrides=d.TRAIN)

    def diagnose():
        try:
            reproduce()
        except (FloatingPointError, RuntimeError) as e:
            handle(e)
        else:
            report["stage"] = "not_reproduced"

    def handle(e):
        if "non-finite" not in str(e).lower():
            raise e
        report.setdefault("stage", "gradient_norm")
        report.update(reason=str(e), inputs_at_failure={k: stats(v) for k, v in state["batch"].items()
                                                      if v.numel()})
        print(report["step"], report["stage"], str(e), flush=True)
        report["default"] = replay(False)
        report["math_only"] = replay(True)
        print(report["default"], report["math_only"], flush=True)

    with patch.object(gate, "_attention_context", lambda device: nullcontext()):
        diagnose()
    d.dev.write_json(a.output, report)


if __name__ == "__main__":
    main()
