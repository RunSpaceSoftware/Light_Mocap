"""Lightweight ONNX graph shape reader (no onnx package at runtime).

The OpenVINO GPU plugin reports compiled ports as fully dynamic, so the
lifter reads the declared input shape straight from the ONNX graph file with
a minimal protobuf walk (ModelProto.graph.input[].type.tensor_type.shape).

Field numbers (onnx.proto3):
  ModelProto.graph = 7        GraphProto.input = 11 (repeated ValueInfoProto)
  ValueInfoProto.name = 1, ValueInfoProto.type = 2 (TypeProto)
  TypeProto.tensor_type = 1, TypeProto.Tensor.shape = 2 (TensorShapeProto)
  TensorShapeProto.dim = 1 (repeated Dimension)
  Dimension.dim_value = 1, Dimension.dim_param = 2
"""
from __future__ import annotations

import struct


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    r = 0
    s = 0
    while True:
        b = buf[i]
        i += 1
        r |= (b & 0x7F) << s
        if not b & 0x80:
            return r, i
        s += 7


def _fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    """Return [(field_no, wire_type, value)] of a protobuf message."""
    out = []
    i, n = 0, len(buf)
    while i < n:
        tag, i = _varint(buf, i)
        fno, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _varint(buf, i)
            out.append((fno, wt, v))
        elif wt == 1:
            out.append((fno, wt, buf[i:i + 8]))
            i += 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            out.append((fno, wt, buf[i:i + ln]))
            i += ln
        elif wt == 5:
            out.append((fno, wt, buf[i:i + 4]))
            i += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
    return out


def _parse_value_info(buf: bytes) -> tuple[str, list[int]]:
    name = ""
    shape: list[int] = []
    for fno, wt, val in _fields(buf):
        if fno == 1 and wt == 2:
            name = val.decode("utf-8", "replace")
        elif fno == 2 and wt == 2:            # TypeProto
            for t_fno, t_wt, t_val in _fields(val):
                if t_fno == 1 and t_wt == 2:  # TypeProto.tensor_type
                    for tt_fno, tt_wt, tt_val in _fields(t_val):
                        if tt_fno == 2 and tt_wt == 2:   # Tensor.shape
                            for d_fno, d_wt, d_val in _fields(tt_val):
                                if d_fno == 1 and d_wt == 2:   # dim
                                    dim = -1
                                    for dd_fno, dd_wt, dd_val in _fields(d_val):
                                        if dd_fno == 1 and dd_wt == 0:
                                            dim = int(dd_val)
                                            break
                                    shape.append(dim)
    return name, shape


def onnx_input_shapes(path: str) -> list[list[int]]:
    """Declared shapes of the graph inputs (list of int, -1 = dynamic)."""
    data = open(path, "rb").read()
    shapes: list[list[int]] = []
    for fno, wt, val in _fields(data):
        if fno == 7 and wt == 2:               # ModelProto.graph
            for g_fno, g_wt, g_val in _fields(val):
                if g_fno == 11 and g_wt == 2:  # GraphProto.input
                    _name, shape = _parse_value_info(g_val)
                    shapes.append(shape)
    return shapes
