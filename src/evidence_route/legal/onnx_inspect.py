"""Pure-Python protobuf wire-format scanner for ONNX external data locations."""

from __future__ import annotations

from collections.abc import Iterator

from evidence_route.legal.vector_contracts import LegalVectorIntegrityError as _IE

_FIXED, _MAX_DEPTH = {1: 8, 5: 4}, 32


def _read_varint(v: memoryview, pos: int, end: int) -> tuple[int, int]:
    val = shift = 0
    while pos < end:
        b, pos = v[pos], pos + 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        if (shift := shift + 7) >= 70:
            raise _IE("ONNX protobuf varint overflow.")
    raise _IE("Truncated ONNX protobuf varint.")


def _iter_fields(v: memoryview, pos: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    while pos < end:
        tag, pos = _read_varint(v, pos, end)
        fno, wt = tag >> 3, tag & 0x07
        if fno == 0 or wt not in (0, 1, 2, 5):
            raise _IE(f"Invalid ONNX protobuf tag field={fno} wire={wt}.")
        if wt == 0:
            val, pos = _read_varint(v, pos, end)
            yield fno, 0, val, pos
            continue
        n, pos = _read_varint(v, pos, end) if wt == 2 else (_FIXED[wt], pos)
        if pos + n > end:
            raise _IE("Truncated ONNX protobuf field.")
        yield fno, wt, pos, pos + n
        pos += n


def _sub(v: memoryview, s: int, e: int, wanted: tuple[int, ...]) -> Iterator[tuple[int, int, int]]:
    for fno, wt, fs, fe in _iter_fields(v, s, e):
        if fno in wanted:
            if wt != 2:
                raise _IE(f"Expected length-delimited field {fno}, got wire {wt}.")
            yield fno, fs, fe


def _scan_tensor(v: memoryview, start: int, end: int, ls: set[str]) -> None:
    data_loc, found = 0, False
    for fno, wt, s, e in _iter_fields(v, start, end):
        if fno == 14 and wt == 0:
            data_loc = s
        elif fno == 14 or (fno == 13 and wt != 2):
            raise _IE(f"Unexpected wire type {wt} for TensorProto field {fno}.")
        elif fno == 13:
            try:
                kv = {f: bytes(v[a:b]).decode("utf-8") for f, a, b in _sub(v, s, e, (1, 2))}
            except UnicodeDecodeError as exc:
                raise _IE("Invalid UTF-8 in ONNX external_data.") from exc
            if kv.get(1) == "location":
                r = kv.get(2, "")
                b1 = not r or r != r.strip() or r[0] == "/" or any(c in "\\:\x00" for c in r)
                if b1 or any(x in ("", ".", "..") for x in r.split("/")):
                    raise _IE(f"Unsafe ONNX external_data location: {r!r}.")
                ls.add(r)
                found = True
    if data_loc not in (0, 1) or (data_loc == 1 and not found):
        raise _IE("Invalid or incomplete ONNX external tensor metadata.")


def _scan_sparse_tensor(v: memoryview, start: int, end: int, ls: set[str]) -> None:
    for _, ts, te in _sub(v, start, end, (1, 2)):
        _scan_tensor(v, ts, te, ls)


def _scan_graph(v: memoryview, start: int, end: int, ls: set[str], d: int) -> None:
    if d > _MAX_DEPTH:
        raise _IE("ONNX subgraph nesting depth exceeded.")
    for fno, s, e in _sub(v, start, end, (1, 5, 15)):
        if fno in (5, 15):
            (_scan_tensor if fno == 5 else _scan_sparse_tensor)(v, s, e, ls)
            continue
        for _, a, b in _sub(v, s, e, (5,)):
            for af, ts, te in _sub(v, a, b, (5, 6, 10, 11, 22, 23)):
                if af in (5, 10):
                    _scan_tensor(v, ts, te, ls)
                elif af in (22, 23):
                    _scan_sparse_tensor(v, ts, te, ls)
                else:
                    _scan_graph(v, ts, te, ls, d + 1)


def _scan_onnx_external_data_locations(onnx_bytes: bytes) -> tuple[str, ...]:
    """Return sorted unique safe relative paths referenced by ONNX external tensors."""
    if not onnx_bytes:
        raise _IE("Empty ONNX model payload.")
    v, ls = memoryview(onnx_bytes), set[str]()
    for _, s, e in _sub(v, 0, len(v), (7,)):
        _scan_graph(v, s, e, ls, 0)
    return tuple(sorted(ls))
