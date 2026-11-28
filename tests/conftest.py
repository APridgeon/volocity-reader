"""Build tiny synthetic Volocity libraries for the tests (no real data is shipped)."""

import struct
from pathlib import Path

import numpy as np
import pytest

SAMPLE_COLUMNS = [
    "sampleID:I", "sampleParent:I", "sampleChildType:I", "sampleChildPos:I", "sampleOrigChildPos:I",
    "sampleIsLinked:I", "sampleIsCloaked:I", "sampleIsDeleted:I", "sampleDataVersion:I", "sampleDataRevision:I",
    "sampleFileLink:I", "sampleNameLink:I", "sampleChangeTime:L", "sampleData:B", "sampleExternalData:I",
]  # fmt: skip


def bp_int(value: int) -> bytes:
    """Metakit's variable-length unsigned integer: 7-bit groups, the last one flagged with 0x80."""
    groups = []
    while True:
        groups.append(value & 0x7F)
        value >>= 7
        if not value:
            break
    groups.reverse()
    groups[-1] |= 0x80
    return bytes(groups)


class MetakitWriter:
    """Writes non-nested Metakit tables in the little-endian ('JL') layout MetakitReader reads."""

    def __init__(self):
        self.body = bytearray(b"JL\x1a\x00" + b"\x00" * 4)  # footer pointer patched at the end

    def _put(self, data: bytes) -> int:
        offset = len(self.body)
        self.body += data
        return offset

    def column(self, kind: str, values: list) -> bytes:
        rows = len(values)
        if kind == "I":
            data = b"".join(struct.pack("<i", v or 0) for v in values)
            return bp_int(len(data)) + bp_int(self._put(data))
        if kind == "L":
            data = b"".join(struct.pack("<q", v or 0) for v in values)
            return bp_int(len(data)) + bp_int(self._put(data))
        blobs = [v if isinstance(v, bytes) else (v or "").encode() for v in values]
        data = b"".join(blobs)
        sizes = bytes(len(b) for b in blobs)  # one byte per row (bits = 8)
        assert all(len(b) < 256 for b in blobs) and rows
        return bp_int(len(data)) + bp_int(self._put(data)) + bp_int(len(sizes)) + bp_int(self._put(sizes)) + bp_int(0)

    def write(self, tables: list[tuple[str, list[str], list[list]]]) -> bytes:
        structure = ",".join(f"{name}[{','.join(cols)}]" for name, cols, _ in tables)
        refs = []
        for _, cols, rows in tables:
            column_refs = b"".join(self.column(c.split(":")[1][0], [r[i] for r in rows]) for i, c in enumerate(cols))
            refs.append(self._put(b"\x00" + bp_int(len(rows)) + column_refs) - 0)
        toc = bp_int(0) + bp_int(len(structure)) + structure.encode() + bp_int(0)
        for pointer in refs:
            toc += bp_int(0) + bp_int(pointer)
        toc_location = self._put(toc)
        footer = struct.pack(">iiii", 0, 0, 0, toc_location)
        footer_location = self._put(footer)
        self.body[4:8] = struct.pack(">i", footer_location + 16)
        return bytes(self.body)


def aisf(stack: np.ndarray, block_size: int = 256, big_endian: bool = False) -> bytes:
    """An .aisf file holding a (z, y, x) uint16 stack.

    Big-endian files only read back when size_x >= 128: the reader spots the byte order from the
    bounds looking negative when read little-endian, as Bio-Formats does.
    """
    z, y, x = stack.shape
    order = ">" if big_endian else "<"
    header = bytearray(block_size)
    header[0:1] = b"M" if big_endian else b"I"
    header[18:20] = struct.pack(f"{order}h", block_size // 256)
    header[25:49] = struct.pack(f"{order}6i", 0, 0, 0, x, y, z)  # x0, y0, z0, x1, y1, z1
    return bytes(header) + stack.astype(f"{order}u2").tobytes()


def sample(sample_id, parent, name_id, child_type=0, data=b"", external=None):
    return [sample_id, parent, child_type, 0, 0, 0, 0, 0, 0, 0, None, name_id, 0, data, external]


def make_library(
    folder: Path, stacks: dict[str, np.ndarray], pixel_size=0.25, big_endian=False, no_channels=()
) -> Path:
    """A library with one folder sample 'Plate' holding one image per stack (one channel each).

    Images named in `no_channels` get an empty Channels folder and no pixel file.
    """
    data_dir = folder / "Data"
    data_dir.mkdir(parents=True)
    strings = {1: "lib.mvd2\x00", 2: "Plate\x00", 3: "Channels\x00", 4: "Ch1\x00", 5: "um/pixel (X)\x00"}
    samples = [sample(1, 0, 1, child_type=1), sample(2, 1, 2)]
    next_id = 3
    for k, (name, stack) in enumerate(stacks.items()):
        name_id = 10 + k
        strings[name_id] = name + "\x00"
        image, channels, channel, calib = next_id, next_id + 1, next_id + 2, next_id + 3
        next_id += 4
        file_id = 100 + k
        (data_dir / f"{file_id}.aisf").write_bytes(aisf(stack, big_endian=big_endian))
        channel_data = b"\x00" * 22 + struct.pack("<i", file_id)
        calib_data = b"\x00" * 13 + struct.pack("<d", pixel_size)
        samples += [
            sample(image, 2, name_id, child_type=1),
            sample(channels, image, 3),
            sample(calib, image, 5, data=calib_data),
        ]
        if name in no_channels:
            (data_dir / f"{file_id}.aisf").unlink()
        else:
            samples.append(sample(channel, channels, 4, data=channel_data))
    tables = [
        ("variablesView", ["varVersion:I"], [[1]]),
        ("samplesViewR", SAMPLE_COLUMNS, samples),
        ("stringsViewR", ["stringID:I", "stringString:S", "stringRefCount:I"], [[k, v, 1] for k, v in strings.items()]),
    ]
    mvd2 = folder / "lib.mvd2"
    mvd2.write_bytes(MetakitWriter().write(tables))
    return mvd2


@pytest.fixture
def library(tmp_path):
    rng = np.random.default_rng(0)
    stacks = {
        "leaf_1": rng.integers(0, 4096, (3, 5, 7), dtype=np.uint16),
        "leaf_2": rng.integers(0, 4096, (2, 4, 6), dtype=np.uint16),
    }
    return make_library(tmp_path / "lib", stacks), stacks
