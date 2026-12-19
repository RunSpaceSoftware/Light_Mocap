"""Execution provider selection for the M3 ONNX lifter models.

Provider order: OpenVINO GPU -> OpenVINO CPU -> onnxruntime CPU.

* OpenVINO talks to the ONNX graph through the ``openvino`` Python runtime
  (``mocap/runtime/ov_session.py``; ``ov.Core().compile_model(path, 'GPU')`` or
  ``'CPU'``).  This is an optional dependency: when it is missing or a plugin
  is unavailable the same graph runs in ``onnxruntime`` on CPU.
* ``provider='auto'`` benchmarks every candidate ONCE per model (warm-up +
  two timed runs of a dummy input), picks the fastest working provider,
  caches it in a per-user JSON file
  (``%APPDATA%\\LightMocap\\provider_cache.json``, keyed by model file
  name/size/mtime, threads, kind, and runtime versions) and tries the cached
  provider first on later runs.
* Any failure in a candidate (import, GPU plugin, graph support, compile
  error) silently falls through to the next provider - the lifter must never
  fail because a GPU provider is unavailable.
* An explicit request (``openvino_gpu`` / ``openvino_cpu`` / ``cpu``) tries
  the requested provider first (with the same silent fallback order).

The returned session exposes ``run(None, {input_name: array})`` and
``get_inputs()`` (``.name``, ``.shape``) like an onnxruntime session.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROVIDERS = ("openvino_gpu", "openvino_cpu", "cpu")
_DUMMY = {
    "motionbert_lite": (1, 243, 17, 3),
    # VideoPose3D (valid convs): 243 output frames need 243 + 2*121 = 485 input
    "videopose3d": (1, 485, 17, 2),
}
_BENCH_VERSION = 2


class _ORTSession:
    def __init__(self, path: str, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads and threads > 0:
            so.intra_op_num_threads = int(threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.backend = "onnxruntime"
        self.device = "cpu"

    def get_inputs(self):
        return self._s.get_inputs()

    def run(self, outputs, feeds):
        return self._s.run(outputs, feeds)


class _OVSession:
    """OpenVINO session (imported lazily; the openvino package is optional)."""

    def __init__(self, path: str, device: str, threads: int):
        from .ov_session import OVSession

        self._s = OVSession(path, device=device.upper(), threads=threads,
                            cache_dir=str(_cache_path().parent / "ov_cache"))
        self.backend = "openvino"
        self.device = device.upper()

    def get_inputs(self):
        return self._s.get_inputs()

    def run(self, outputs, feeds):
        return self._s.run(outputs, feeds)


def _cache_path() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "LightMocap" / "provider_cache.json"


def _versions() -> dict:
    v = {"cpu_count": os.cpu_count() or 1, "openvino": None, "onnxruntime": None,
         "ort_providers": []}
    try:
        import openvino as ov
        v["openvino"] = ov.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import onnxruntime as ort
        v["onnxruntime"] = ort.__version__
        v["ort_providers"] = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        pass
    return v


def _key(path: str, kind: str, threads: int, versions: dict) -> str:
    p = Path(path)
    st = p.stat()
    raw = f"{p.name}|{st.st_size}|{int(st.st_mtime)}|{kind}|{threads}|{versions}|v{_BENCH_VERSION}"
    return hashlib.sha1(raw.encode()).hexdigest()


_OPEN_SESSIONS: dict[str, tuple] = {}
_LAST_CHOICE: dict = {}


def _make_session(path: str, cand: str, threads: int, kind: str):
    if cand == "cpu":
        return _ORTSession(path, threads)
    if cand == "openvino_cpu":
        return _OVSession(path, "CPU", threads)
    return _OVSession(path, "GPU", threads)


def get_session(path: str, provider: str = "auto", threads: int = 4,
                kind: str = "motionbert_lite"):
    """Return (session, backend, provider_name_used)."""
    path = str(path)
    ck = f"{path}|{provider}|{threads}|{kind}"
    if ck in _OPEN_SESSIONS:
        return _OPEN_SESSIONS[ck]
    want = {"cpu": ["cpu"], "openvino_cpu": ["openvino_cpu", "cpu"],
            "openvino_gpu": ["openvino_gpu", "openvino_cpu", "cpu"],
            "auto": list(PROVIDERS)}.get(provider, list(PROVIDERS))
    versions = _versions()
    cache = _cache_path()
    cached = None
    if provider == "auto" and cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            cached = data.get(_key(path, kind, threads, versions))
            if cached and cached.get("provider") in PROVIDERS:
                want = [cached["provider"]] + [p for p in want if p != cached["provider"]]
        except Exception:  # noqa: BLE001
            cached = None
    shape = _DUMMY.get(kind, (1, 243, 17, 3))
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    errors: list[str] = []
    import onnxruntime as ort
    avail = ort.get_available_providers()
    best = None   # (ms, sess, cand, info)
    # explicit provider or a cached auto choice: take the first that works;
    # only a fresh auto benchmark compares all candidates
    first_ok = provider != "auto" or cached is not None
    for cand in want:
        if cand.startswith("openvino"):
            try:
                import openvino  # noqa: F401
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{cand}: openvino not installed ({exc})")
                continue
        # speed benchmark of this candidate
        try:
            t0 = time.perf_counter()
            sess = _make_session(path, cand, threads, kind)
            load_s = time.perf_counter() - t0
            inp = sess.get_inputs()[0].name
            sess.run(None, {inp: x})

            t0 = time.perf_counter()
            reps = 2
            for _ in range(reps):
                sess.run(None, {inp: x})
            ms = 1000.0 * (time.perf_counter() - t0) / reps
        except Exception as exc:  # noqa: BLE001 - silent fallback
            errors.append(f"{cand}: {type(exc).__name__}: {exc}")
            continue
        info = {"provider": cand, "backend": sess.backend, "bench_ms": round(ms, 1),
                "load_s": round(load_s, 2), "errors": list(errors),
                "ort_providers": list(avail)}
        if first_ok:
            # explicit request (or cached auto choice): first working provider
            best = (ms, sess, cand, info)
            break
        if best is None or ms < best[0]:
            best = (ms, sess, cand, info)
    if best is None:
        raise RuntimeError("no ONNX execution provider could run the lifter model: "
                           + ("; ".join(errors) if errors else "no provider available"))
    ms, sess, cand, info = best
    _LAST_CHOICE[ck] = info
    if provider == "auto":
        try:
            data = {}
            if cache.is_file():
                data = json.loads(cache.read_text(encoding="utf-8"))
            data[_key(path, kind, threads, versions)] = info
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    _OPEN_SESSIONS[ck] = (sess, sess.backend, cand)
    return sess, sess.backend, cand


def last_choice() -> dict:
    """The provider decision of the most recent get_session call (for reports)."""
    return dict(_LAST_CHOICE)


def provider_report(path: str, kind: str, threads: int = 4, provider: str = "auto") -> dict:
    """Benchmark all providers for one model and return results (for docs/tests)."""
    out: dict = {"ort_providers": []}
    try:
        import onnxruntime as ort
        out["ort_providers"] = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        pass
    x = np.random.default_rng(0).standard_normal(_DUMMY[kind]).astype(np.float32)
    for cand in PROVIDERS:
        try:
            sess = _make_session(path, cand, threads, kind)
            inp = sess.get_inputs()[0].name
            sess.run(None, {inp: x})
            t0 = time.perf_counter()
            for _ in range(2):
                sess.run(None, {inp: x})
            ms = 1000.0 * (time.perf_counter() - t0) / 2
            out[cand] = {"ok": True, "backend": sess.backend, "device": sess.device,
                         "ms": round(ms, 1)}
        except Exception as exc:  # noqa: BLE001
            out[cand] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out
