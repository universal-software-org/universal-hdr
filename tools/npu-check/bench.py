#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Runs one of our luma doublers on one backend, paced like a video (a frame every 1/fps s), and reports speed and quality. tools/npu-check/run.mjs
starts this once per backend and measures the machine's power while it runs.

    python3 tools/npu-check/bench.py --model c2f12 --backend ov:NPU [--size 1080x1920] [--fps 30] [--seconds 30] [--warmup 5]

Backends:  ov:CPU | ov:GPU | ov:NPU [:f16 | :f32]     OpenVINO (pip install openvino): Intel CPU, integrated / Arc GPU, NPU
           ort:CPU | ort:CUDA | ort:TensorRT | ort:DML | ort:CoreML-ANE | ort:CoreML-GPU | ort:CoreML-ALL     ONNX Runtime
Prints "READY" once the model is compiled and warm, then "RESULT {json}" after --seconds: frames, fps reached, latency p50 / p99 (ms), late frames
and the PSNR (dB) of the backend's output against the fp32 ONNX Runtime CPU output on a 192x108 test image (the quality cost of fp16 / int8 NPUs).
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import export_onnx  # noqa: E402


def session(spec, onnx_bytes, path):
    """-> run(frame (1, 1, H, W) float32) -> output array."""
    kind, _, rest = spec.partition(":")
    if kind == "ov":
        import openvino as ov
        dev, _, prec = rest.partition(":")
        core = ov.Core()
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if prec:
            cfg["INFERENCE_PRECISION_HINT"] = {"f16": ov.Type.f16, "f32": ov.Type.f32}[prec]
        compiled = core.compile_model(core.read_model(path), dev, cfg)
        return lambda x: compiled(x)[0]
    if kind == "ort":
        import onnxruntime as ort
        providers = {
            "CPU": ["CPUExecutionProvider"],
            "CUDA": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "TensorRT": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
            "DML": ["DmlExecutionProvider", "CPUExecutionProvider"],
            "CoreML-ANE": [("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndNeuralEngine"}), "CPUExecutionProvider"],
            "CoreML-GPU": [("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndGPU"}), "CPUExecutionProvider"],
            "CoreML-ALL": [("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}), "CPUExecutionProvider"],
        }[rest]
        want = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        sess = ort.InferenceSession(onnx_bytes, providers=providers)
        if sess.get_providers()[0] != want:
            raise SystemExit(f"{want} is not available here (got {sess.get_providers()}); installed providers: {ort.get_available_providers()}")
        return lambda x: sess.run(None, {"y": x})[0]
    raise SystemExit(f"unknown backend {spec!r}")


def test_frame(h, w, seed):
    """A deterministic luma frame with edges and texture (not flat: a constant frame would let some runtimes skip work)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = ((xx * 5 + yy * 3 + seed * 17) % 256) / 256.0 * 0.5 + 0.25 * (((xx // 40 + yy // 40) % 2)) + 0.05 * rng.random((h, w))
    return np.round(np.clip(img, 0, 1) * 255).astype(np.float32)[None, None] / 255


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-12 else 10 * np.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=5)
    ap.add_argument("--pad", default="edge", choices=["edge", "zero"], help="edge: replicate padding like the shader; zero: plain Conv padding (diagnosis: NPU-friendly ops)")
    ap.add_argument("--no-resize", action="store_true", help="drop the residual bicubic (diagnosis only)")
    a = ap.parse_args()
    h, w = (int(v) for v in a.size.split("x"))
    m = export_onnx.model_entry(a.model)

    # Quality first (small static shape, the backend against the fp32 CPU reference).
    qh, qw = 108, 192
    qmodel = (export_onnx.build_null((qh, qw)) if a.model == "null" else export_onnx.build(m, (qh, qw), a.pad, not a.no_resize))
    qpath = os.path.join(tempfile.gettempdir(), f"uhdr-{a.model}-{qh}x{qw}.onnx")
    export_onnx.onnx.save(qmodel, qpath)
    q = test_frame(qh, qw, 1)
    ref = session("ort:CPU", qmodel.SerializeToString(), qpath)(q)
    quality = psnr(session(a.backend, qmodel.SerializeToString(), qpath)(q), ref) if a.backend != "ort:CPU" else 99.0

    model = (export_onnx.build_null((h, w)) if a.model == "null" else export_onnx.build(m, (h, w), a.pad, not a.no_resize))
    path = os.path.join(tempfile.gettempdir(), f"uhdr-{a.model}-{h}x{w}.onnx")
    export_onnx.onnx.save(model, path)
    run = session(a.backend, model.SerializeToString(), path)
    frames = [test_frame(h, w, s) for s in range(4)]  # a few distinct frames, cycled
    period = 1.0 / a.fps

    def loop(seconds, record):
        lat, late, n = [], 0, 0
        start = time.perf_counter()
        nxt = start
        while time.perf_counter() - start < seconds:
            t0 = time.perf_counter()
            run(frames[n % len(frames)])
            dt = time.perf_counter() - t0
            if record:
                lat.append(dt * 1000)
                late += dt > period
            n += 1
            nxt += period
            slack = nxt - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                nxt = time.perf_counter()  # fell behind: do not burst to catch up
        return lat, late, n, time.perf_counter() - start

    loop(a.warmup, False)
    print("READY", flush=True)
    lat, late, n, elapsed = loop(a.seconds, True)
    print("RESULT " + json.dumps({
        "backend": a.backend, "model": a.model, "size": a.size, "graph": f"pad={a.pad}" + (", no residual resize" if a.no_resize else ""), "frames": n, "fps": round(n / elapsed, 2), "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2), "late": int(late), "psnr_db": round(quality, 2)}), flush=True)


if __name__ == "__main__":
    main()
