"""Framed stdio v1, derived from BrainCo-IL 7dbbd0d openpi.deploy.protocol.

Wire format unchanged; stricter ndarray validation and partial-write support.
"""

from __future__ import annotations

import json
import math
import struct
from typing import Any, BinaryIO

import numpy as np

_HEADER = struct.Struct("!Q")
_ARRAY_MARKER = "__ndarray_blob__"
_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_BLOB_BYTES = 1024 * 1024 * 1024


def send_frame(stream: BinaryIO, payload: dict[str, Any]) -> None:
    blobs: list[bytes] = []
    encoded = _encode(payload, blobs)
    header = json.dumps(
        {"payload": encoded, "blob_sizes": [len(blob) for blob in blobs]},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    if len(header) > _MAX_HEADER_BYTES or sum(map(len, blobs)) > _MAX_BLOB_BYTES:
        raise ValueError('Outgoing protocol frame exceeds limits')
    for part in [_HEADER.pack(len(header)), header, *blobs]:
        view = memoryview(part)
        while view:
            written = stream.write(view)
            if written is None or written <= 0:
                raise EOFError('Protocol output closed during write')
            view = view[written:]
    stream.flush()


def recv_frame(stream: BinaryIO) -> dict[str, Any]:
    raw_size = _read_exact(stream, _HEADER.size)
    header_size = _HEADER.unpack(raw_size)[0]
    if header_size > _MAX_HEADER_BYTES:
        raise ValueError("invalid inferencer frame header size; stdout may contain non-protocol output")
    header = json.loads(_read_exact(stream, header_size).decode("utf-8"))
    blob_sizes = header.get('blob_sizes', [])
    if not isinstance(blob_sizes, list) or any(type(size) is not int for size in blob_sizes):
        raise ValueError('Invalid blob sizes')
    if any(size < 0 for size in blob_sizes) or sum(blob_sizes) > _MAX_BLOB_BYTES:
        raise ValueError("inferencer frame blobs exceed the protocol safety limit")
    blobs = [_read_exact(stream, size) for size in blob_sizes]
    payload = _decode(header["payload"], blobs)
    if not isinstance(payload, dict):
        raise ValueError("protocol payload must be an object")
    return payload


def _encode(value: Any, blobs: list[bytes]) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.kind not in 'biufc':
            raise ValueError('Protocol only supports numeric/bool ndarrays')
        array = np.ascontiguousarray(value)
        index = len(blobs)
        blobs.append(array.tobytes(order="C"))
        return {
            _ARRAY_MARKER: index,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _encode(item, blobs) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(item, blobs) for item in value]
    return value


def _decode(value: Any, blobs: list[bytes]) -> Any:
    if isinstance(value, dict) and _ARRAY_MARKER in value:
        index, shape = value[_ARRAY_MARKER], value['shape']
        dtype = np.dtype(value['dtype'])
        if type(index) is not int or not 0 <= index < len(blobs):
            raise ValueError('Invalid blob reference')
        if dtype.hasobject or dtype.kind not in 'biufc' or not isinstance(shape, list) or len(shape) > 16:
            raise ValueError('Invalid ndarray dtype/shape')
        if any(type(d) is not int or d < 0 for d in shape) or math.prod(shape) * dtype.itemsize != len(blobs[index]):
            raise ValueError('Array shape/size mismatch')
        return np.frombuffer(blobs[index], dtype=dtype).reshape(tuple(shape))
    if isinstance(value, dict):
        return {key: _decode(item, blobs) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item, blobs) for item in value]
    return value


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("protocol stream closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
