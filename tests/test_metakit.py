"""The vectorised column reader must give exactly what the value-by-value port of ColumnMap gives."""

import numpy as np
import pytest
from conftest import bp_int

from volocity_reader.metakit import Column, Stream, _read_column_scalar, read_column


def both(data: bytes, column: str, rows: int, little: bool = True):
    out = []
    for reader in (read_column, _read_column_scalar):
        s = Stream(data)
        s.little = little
        out.append((reader(s, Column.parse(column), rows), s.pos))
    return out


def fixed(payload: bytes, rows: int, size: int | None = None, pointer: int = 64) -> bytes:
    """A buffer with a fixed-size column's refs at 0 and its values at `pointer`."""
    refs = bp_int(len(payload) if size is None else size) + bp_int(pointer)
    return refs + bytes(pointer - len(refs)) + payload


@pytest.mark.parametrize("little", [True, False])
@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("rows", [1, 5, 8, 33])
def test_int_columns(bits, rows, little):
    rng = np.random.default_rng(bits * 100 + rows)
    payload = rng.integers(0, 256, (rows * bits + 7) // 8 + 8, dtype=np.uint8).tobytes()
    data = fixed(payload, rows, size=(rows * bits + 7) // 8)
    fast, slow = both(data, "x:I", rows, little)
    assert fast == slow


@pytest.mark.parametrize("kind", ["F", "D", "L", "Q"])
@pytest.mark.parametrize("little", [True, False])
def test_other_fixed_columns(kind, little):
    payload = np.random.default_rng(0).integers(0, 256, 80, dtype=np.uint8).tobytes()
    fast, slow = both(fixed(payload, 9), f"x:{kind}", 9, little)
    assert fast == slow


@pytest.mark.parametrize("kind", ["I", "F", "D", "L"])
def test_truncated_fixed_columns_keep_what_was_read(kind):
    data = fixed(bytes(range(1, 20)), 10, size=40)  # 10 rows promised, 19 bytes present
    fast, slow = both(data, f"x:{kind}", 10)
    assert fast == slow


def test_empty_fixed_column():
    fast, slow = both(bp_int(0) + bytes(8), "x:I", 4)
    assert fast == slow and fast[0] == [None] * 4


def strings(blobs: list[bytes], bits: int, catalog: bool = False) -> bytes:
    payload = b"".join(blobs)
    if bits == 8:
        sizes = bytes(len(b) for b in blobs)
    elif bits == 16:
        sizes = b"".join(len(b).to_bytes(2, "little") for b in blobs)
    elif bits == 32:
        sizes = b"".join(len(b).to_bytes(4, "little") for b in blobs)
    else:  # 4-bit, packed the way _read_bits unpacks them
        sizes = bytearray((len(blobs) * bits + 7) // 8 + 1)
    payload_at, sizes_at = 64, 64 + len(payload)
    refs = bp_int(len(payload)) + bp_int(payload_at) + bp_int(len(sizes)) + bp_int(sizes_at)
    refs += bp_int(3) + bp_int(0) if catalog else bp_int(0)
    return refs + bytes(payload_at - len(refs)) + payload + bytes(sizes)


@pytest.mark.parametrize("bits", [4, 8, 16, 32])
@pytest.mark.parametrize("kind", ["S", "B"])
@pytest.mark.parametrize("catalog", [False, True])
def test_string_columns(bits, kind, catalog):
    blobs = [b"Channels\x00", b"", "µm/pixel (X)".encode(), b"\xff\xfe", b"Plate\x00"]
    fast, slow = both(strings(blobs, bits, catalog), f"x:{kind}", len(blobs))
    assert fast == slow


def test_string_sizes_past_the_end_fall_back_to_the_scalar_reader():
    data = strings([b"ab", b"cd"], 16)[:-2]  # last size cut off
    fast, slow = both(data, "x:S", 2)
    assert fast == slow
