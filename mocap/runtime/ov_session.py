"""OpenVINO runtime session for the M3 lifter (optional provider).

Uses the ``openvino`` Python package directly (``openvino.Runtime()``):
``compile_model(onnx_path, 'GPU')`` / ``'CPU'``.  This package is an optional
dependency (``pip install -e ".[dev]"`` or ``pip install openvino``); without
it the lifter uses onnxruntime CPU only.  The same OpenVINO graphics/CPU
stack backs the GPU plugin (Intel UHD 730 through OpenCL on this machine).

The wrapper exposes an onnxruntime-like ``get_inputs()`` / ``run()`` so the
lifter code does not care which runtime executes the graph.
"""
from __future__ import annotations

import numpy as np


class TensorInfo:
    def __init__(self, name: str, shape: list):
        self.name = name
        self.shape = shape


class OVSession:
    """onnxruntime-like session over an OpenVINO compiled model."""

    def __init__(self, path: str, device: str = "CPU", threads: int = 4,
                 cache_dir: str | None = None):
        import openvino as ov

        self._core = ov.Core()
        self.device = device.upper()
        model = self._core.read_model(str(path))
        cfg: dict = {}
        if self.device.startswith("CPU"):
            cfg["INFERENCE_NUM_THREADS"] = str(int(threads or 4))
            cfg["INFERENCE_PRECISION_HINT"] = "f32"
        else:
            cfg["PERFORMANCE_HINT"] = "LATENCY"
        if cache_dir:
            try:
                self._core.set_property({"CACHE_DIR": str(cache_dir)})
            except Exception:  # noqa: BLE001
                pass
        self._compiled = self._core.compile_model(model, self.device, cfg)
        self._in = self._compiled.input(0)
        self._out = self._compiled.output(0)
        self._in_name = self._in.get_any_name()
        self._out_name = self._out.get_any_name()
        # static shapes come from the ONNX graph itself: the GPU plugin's
        # compiled port reports everything as dynamic after layout conversion
        try:
            from ..runtime.onnx_shape import onnx_input_shapes

            self._shape = onnx_input_shapes(path)
        except Exception:  # noqa: BLE001
            shape = list(self._in.get_partial_shape())
            self._shape = []
            for d in shape:
                try:
                    self._shape.append(int(d) if d.is_static else -1)
                except Exception:  # noqa: BLE001
                    self._shape.append(-1)
        self.backend = "openvino"

    def get_inputs(self):
        return [TensorInfo(self._in_name, self._shape)]

    def run(self, _outputs, feeds: dict):
        key = next(iter(feeds))
        x = np.ascontiguousarray(feeds[key], dtype=np.float32)
        res = self._compiled([x])[self._out_name]
        return [np.asarray(res)]
