"""
Shared helpers for the federated MS classifier: console colours, the
state-dict <-> Flower ArrayRecord conversion, layout validation, a content
digest, and FedAvg.

Weights travel as a Flower ArrayRecord (one Array per state_dict entry, in
state_dict order). Flower splits it into ~5 MB chunks on the wire and retries
each chunk on its own, so a 1.21 GB RETFound transfer is ~240 small HTTPS
requests rather than one long one. Everything received is still checked
against the receiver's own manifest — names, order and shapes — before it goes
anywhere near load_state_dict or FedAvg.

Dependencies: numpy + flwr + stdlib. Deliberately no torch here.
"""
import hashlib
import json
import sys
from collections import OrderedDict
from datetime import datetime

import numpy as np
from flwr.app import Array, ArrayRecord

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def paint(text: str, color: str, stream=None) -> str:
    """Wrap text in an ANSI color, but only when writing to a real terminal."""
    stream = stream or sys.stdout
    try:
        if not stream.isatty():
            return text
    except Exception:
        return text
    return f"{color}{text}{RESET}"


def manifest_of(params) -> list:
    """params: mapping name -> ndarray-like. Returns [[name, shape, dtype], ...]."""
    out = []
    for k, v in params.items():
        a = np.asarray(v)
        out.append([str(k), [int(x) for x in a.shape], str(a.dtype)])
    return out


def _contiguous(v) -> np.ndarray:
    """C-contiguous copy/view that keeps the shape. np.ascontiguousarray alone
    returns ndim >= 1, which turns 0-d tensors (BatchNorm num_batches_tracked)
    into shape [1] and breaks the manifest check."""
    a = np.asarray(v)
    return np.ascontiguousarray(a).reshape(a.shape)


def to_record(params) -> ArrayRecord:
    """Ordered mapping name -> ndarray  ->  ArrayRecord (order preserved)."""
    return ArrayRecord(OrderedDict(
        (str(k), Array(_contiguous(v)))
        for k, v in params.items()
    ))


def from_record(record: ArrayRecord, expect=None) -> "OrderedDict":
    """
    ArrayRecord -> OrderedDict name -> ndarray.

    When expect is supplied (a manifest from manifest_of), the record must match
    it exactly in names, order and shape, and arrays are cast to the expected
    dtype. Raises ValueError on any mismatch.
    """
    out = OrderedDict((k, v.numpy()) for k, v in record.items())
    if expect is None:
        return out
    if len(expect) != len(out):
        raise ValueError(f"payload has {len(out)} tensors, expected {len(expect)}")
    rebuilt = OrderedDict()
    for (exp_name, exp_shape, exp_dtype), (got_name, got_arr) in zip(
        expect, out.items()
    ):
        if exp_name != got_name:
            raise ValueError(
                f"tensor order mismatch: expected '{exp_name}', got '{got_name}'"
            )
        if list(got_arr.shape) != list(exp_shape):
            raise ValueError(
                f"'{exp_name}': shape {list(got_arr.shape)} != expected {list(exp_shape)}"
            )
        rebuilt[exp_name] = got_arr.astype(np.dtype(exp_dtype), copy=False)
    return rebuilt


def digest(params) -> str:
    """SHA-256 over every tensor's name, shape, dtype and bytes, in order.

    Used by the pre-training debug round to prove the weights arrived
    bit-identical in both directions.
    """
    h = hashlib.sha256()
    for k, v in params.items():
        a = _contiguous(v)
        h.update(json.dumps([str(k), list(a.shape), str(a.dtype)]).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def nbytes(params) -> int:
    return int(sum(np.asarray(v).nbytes for v in params.values()))


def fedavg(results, reference):
    """
    Weighted FedAvg over every entry of the state dict, BatchNorm buffers
    included, matching the previous flwr behaviour.

    results: [(site_id, num_examples, params_mapping, metrics), ...]
    reference: ordered mapping name -> ndarray, supplying key order and dtypes.
    Accumulation is in float64, then cast back to the reference dtype, so
    num_batches_tracked lands back on int64 exactly as load_state_dict used to
    coerce it.
    """
    total = sum(int(n) for _, n, _, _ in results)
    if total <= 0:
        raise ValueError("total num_examples across clients is zero")

    out = OrderedDict()
    for name, ref in reference.items():
        acc = None
        for _, n, params, _ in results:
            if name not in params:
                raise ValueError(f"client update is missing tensor '{name}'")
            contrib = np.asarray(params[name], dtype=np.float64) * (int(n) / total)
            acc = contrib if acc is None else acc + contrib
        out[name] = acc.astype(np.asarray(ref).dtype, copy=False)
    return out
