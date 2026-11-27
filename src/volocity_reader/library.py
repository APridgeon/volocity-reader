# volocity-reader: read Volocity libraries in pure Python.
#
# This file is a Python port of Bio-Formats' VolocityReader
# (https://github.com/ome/bioformats, components/formats-gpl/src/loci/formats/in/VolocityReader.java),
# Copyright (C) 2005 - 2017 Open Microscopy Environment (Board of Regents of the University of
# Wisconsin-Madison, Glencoe Software, Inc., University of Dundee), licensed GPL-2.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 2 of the
# License, or (at your option) any later version. See LICENSE.
"""Find the image stacks in a Volocity library and read their pixels.

A library is a `<name>.mvd2` Metakit database plus a `Data/` folder of `.aisf` (pixels), `.atsf`
(timestamps), `.aiix` and `.dat` files. The logic follows Bio-Formats' VolocityReader step by step
so images, names and sizes come out the same; LZO-compressed "clipping" data is not supported.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Protocol

import numpy as np

from volocity_reader.metakit import MetakitReader, Stream, _i32

DATA_DIR = "Data"
SIGNATURE_SIZE = 13
EMBEDDED = "<embedded>"


class FileSource(Protocol):
    """Read access to the files of a library, by path relative to the library folder ('Data/12.aisf')."""

    def exists(self, name: str) -> bool: ...
    def size(self, name: str) -> int: ...
    def open(self, name: str) -> BinaryIO: ...
    def list(self, directory: str) -> list[str]: ...


class DirectorySource:
    """Files on disk, relative to the folder holding the .mvd2."""

    def __init__(self, folder: str | os.PathLike):
        self.folder = Path(folder)

    def exists(self, name: str) -> bool:
        return (self.folder / name).is_file()

    def size(self, name: str) -> int:
        return (self.folder / name).stat().st_size

    def open(self, name: str) -> BinaryIO:
        return open(self.folder / name, "rb")

    def list(self, directory: str) -> list[str]:
        d = self.folder / directory
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


@dataclass
class ImageInfo:
    """One image stack (a Bio-Formats series)."""

    index: int
    name: str  # the sample's path in the library, e.g. '0mins_predawn_Col-0_1' (as Bio-Formats' image name)
    size_x: int
    size_y: int
    size_z: int
    size_c: int
    size_t: int
    dtype: np.dtype
    pixel_size_um: float | None  # µm per pixel in x
    pixel_size_y_um: float | None
    z_step_um: float | None
    channel_names: list[str] | None = None
    rgb: bool = False

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        """(t, c, z, y, x)."""
        return (self.size_t, self.size_c, self.size_z, self.size_y, self.size_x)


@dataclass
class _Stack:
    pixels_files: list[str] = field(default_factory=list)
    timestamp_file: str | None = None
    plane_padding: int = 0
    block_size: int = 0
    clipping_data: bool = False
    channel_names: list[str] | None = None
    physical_x: float | None = None
    physical_y: float | None = None
    physical_z: float | None = None
    size_x: int = 0
    size_y: int = 0
    size_z: int = 0
    size_c: int = 1
    size_t: int = 1
    little_endian: bool = True
    rgb: bool = False
    bytes_per_pixel: int = 1
    float_pixels: bool = False
    embedded: bytes | None = None


def _swap32(value: int) -> int:
    return _i32(int.from_bytes((value & 0xFFFFFFFF).to_bytes(4, "big"), "little"))


def _java_trim(s: str | None) -> str | None:
    if s is None:
        return None
    start, end = 0, len(s)
    while start < end and s[start] <= " ":
        start += 1
    while end > start and s[end - 1] <= " ":
        end -= 1
    return s[start:end]


class Library:
    """A Volocity library. `images` lists the stacks in library order; `read(index)` loads one."""

    def __init__(self, source: FileSource, mvd2_name: str):
        self.source = source
        self.mvd2_name = mvd2_name
        with source.open(mvd2_name) as f:
            metakit = MetakitReader(f.read())
        self._samples = metakit.table_data(1)
        self._strings = {row[0]: row[1] for row in reversed(metakit.table_data(2))}  # first match wins, as in Java
        self._stacks: list[_Stack] = []
        self.images: list[ImageInfo] = []
        self._init()

    # -- helpers mirroring VolocityReader's private methods --------------------------------------------

    def _get_string(self, string_id) -> str | None:
        return _java_trim(self._strings.get(string_id))

    def _child_index(self, parent_id, child_name: str) -> int:
        for row, sample in enumerate(self._samples):
            if parent_id == sample[1] and self._get_string(sample[11]) == child_name:
                return row
        return -1

    def _all_children(self, parent_id) -> list[int]:
        return [row for row, sample in enumerate(self._samples) if parent_id == sample[1]]

    def _parent_name(self, parent_id) -> str:
        name = ""
        while parent_id != 1:
            original = parent_id
            for sample in self._samples:
                if parent_id == sample[0]:
                    name = f"{self._get_string(sample[11])}/{name}"
                    parent_id = sample[1]
                    break
            if parent_id == original:
                break
        return name

    def _data(self, name: str) -> str:
        return f"{DATA_DIR}/{name}"

    def _stream(self, row: int) -> Stream:
        link = self._samples[row][14]
        link = "0" if link is None else str(link).strip()
        if link == "0":
            data = self._samples[row][13] or b""
        else:
            with self.source.open(self._data(f"{link}.dat")) as f:
                data = f.read()
        s = Stream(data)
        s.little = True
        return s

    def _file(self, parent_id) -> str | None:
        for sample in self._samples:
            if parent_id == sample[0] and sample[14] is not None:
                return self._data(f"{str(sample[14]).strip()}.dat")
        return None

    def _exists(self, name: str | None) -> bool:
        return name == EMBEDDED or (name is not None and self.source.exists(name))

    def _size(self, stack: _Stack, name: str) -> int:
        return len(stack.embedded) if name == EMBEDDED else self.source.size(name)

    def _open(self, stack: _Stack, name: str) -> BinaryIO:
        return io.BytesIO(stack.embedded) if name == EMBEDDED else self.source.open(name)

    # -- VolocityReader.initFile -----------------------------------------------------------------------

    def _init(self) -> None:
        samples = self._samples
        stack_names: list[str] = []
        parent_ids: list[int] = []
        for i, sample in enumerate(samples):
            name = self._get_string(sample[11])
            channel_index = self._child_index(sample[0], "Channels")
            data = sample[13] or b""
            if (
                i > 0
                and sample[2] == 1
                and (channel_index >= 0 or (sample[14] is not None and sample[14] != 0) or len(data) > 21)
            ):
                parent_name = self._parent_name(sample[1])
                if channel_index < 0:
                    s = self._stream(i)
                    s.seek(0)
                    if s.read() != ord("I"):
                        s.little = False
                    s.seek(22)
                    try:
                        x, y, z = s.read_int(), s.read_int(), s.read_int()
                    except EOFError:
                        continue
                    xyz = _i32(_i32(x * y) * z)  # Java int arithmetic
                    if 0 < xyz < len(s.data) * 3:
                        stack_names.append(parent_name + name)
                        parent_ids.append(sample[0])
                else:
                    stack_names.append(parent_name + name)
                    parent_ids.append(sample[0])

        stacks: list[_Stack] = []
        for parent in parent_ids:
            stack = _Stack()
            channel_index = self._child_index(parent, "Channels")
            if channel_index >= 0:
                channels = self._all_children(samples[channel_index][0])
                stack.size_c = len(channels)
                stack.pixels_files = [None] * len(channels)
                stack.channel_names = [self._get_string(samples[c][11]) for c in channels]
                for c, row in enumerate(channels):
                    data = self._stream(row)
                    if len(data.data) > 22:
                        data.seek(22)
                        stack_id = data.read_int()
                        f = self._data(f"{stack_id}.aisf")
                        if not self.source.exists(f):
                            f = self._data(f"{_swap32(stack_id)}.aisf")
                        stack.pixels_files[c] = f
                    else:
                        child = self._all_children(samples[row][0])[0]
                        stack.pixels_files[c] = self._file(samples[child][0])
            else:
                f = self._file(parent)
                if f is None or not self.source.exists(f):
                    row = next(r for r, s in enumerate(samples) if s[0] == parent)
                    f = EMBEDDED
                    stack.embedded = samples[row][13]
                stack.pixels_files = [f]

            ts = self._child_index(parent, "Timepoint times stream")
            if ts >= 0:
                data = self._stream(ts)
                data.seek(22)
                ts_id = data.read_int()
                f = self._data(f"{ts_id}.atsf")
                if not self.source.exists(f):
                    f = self._data(f"{_swap32(ts_id)}.atsf")
                stack.timestamp_file = f
            for attr, key in (
                ("physical_x", "um/pixel (X)"),
                ("physical_y", "um/pixel (Y)"),
                ("physical_z", "um/pixel (Z)"),
            ):
                idx = self._child_index(parent, key)
                if idx >= 0:
                    data = self._stream(idx)
                    data.seek(SIGNATURE_SIZE)
                    setattr(stack, attr, data.read_double())
            stacks.append(stack)

        # Drop stacks without pixels; split stacks whose channels have different file sizes.
        i = 0
        while i < len(stacks):
            stack = stacks[i]
            if not self._exists(stack.pixels_files[0]):
                # Bio-Formats drops the stack but not its name, so later images take the names of
                # earlier ones. Kept as is so names match what Bio-Formats (and bioio) report.
                del stacks[i]
                continue
            base_length = self._size(stack, stack.pixels_files[0])
            for q in range(1, len(stack.pixels_files)):
                if q >= len(stack.pixels_files) or not self._exists(stack.pixels_files[q]):
                    continue
                if self._size(stack, stack.pixels_files[q]) > base_length:
                    new = _Stack(
                        timestamp_file=stack.timestamp_file,
                        physical_x=stack.physical_x,
                        physical_y=stack.physical_y,
                        physical_z=stack.physical_z,
                    )
                    new.pixels_files = stack.pixels_files[q:]
                    stack.pixels_files = stack.pixels_files[:q]
                    new.channel_names = stack.channel_names[q:]
                    stack.channel_names = stack.channel_names[:q]
                    new.size_c = len(new.channel_names)
                    stack.size_c = len(stack.channel_names)
                    stacks.insert(i + 1, new)
                    stack_names.insert(i + 1, stack_names[i])
            i += 1

        for index, stack in enumerate(stacks):
            name = stack_names[index]
            self._read_dimensions(stack)
            self._stacks.append(stack)
            dtype = np.dtype("float32" if stack.float_pixels else f"uint{8 * stack.bytes_per_pixel}")
            dtype = dtype.newbyteorder("<" if stack.little_endian else ">")
            self.images.append(
                ImageInfo(
                    index=index,
                    name=name,
                    size_x=stack.size_x,
                    size_y=stack.size_y,
                    size_z=stack.size_z,
                    size_c=stack.size_c,
                    size_t=stack.size_t,
                    dtype=dtype,
                    pixel_size_um=stack.physical_x,
                    pixel_size_y_um=stack.physical_y,
                    z_step_um=stack.physical_z,
                    channel_names=stack.channel_names,
                    rgb=stack.rgb,
                )
            )

    def _read_dimensions(self, stack: _Stack) -> None:
        stack.little_endian = True
        if stack.timestamp_file is not None:
            with self.source.open(stack.timestamp_file) as f:
                s = Stream(f.read(21))
            if s.read() != ord("I"):
                stack.little_endian = False
            s.seek(17)
            s.little = stack.little_endian
            stack.size_t = s.read_int()
        else:
            stack.size_t = 1

        first = stack.pixels_files[0]
        file_length = self._size(stack, first)
        with self._open(stack, first) as f:
            header = Stream(f.read(128))
        s = header
        s.little = stack.little_endian
        if first.lower().endswith(".aisf"):
            s.seek(18)
            stack.block_size = s.read_short() * 256
            s.skip(5)
            x, y, z_start, w, h = (s.read_int() for _ in range(5))
            if w - x < 0 or h - y < 0 or _i32((w - x) * (h - y)) < 0:
                stack.little_endian = not stack.little_endian
                s.little = stack.little_endian
                s.seek(s.pos - 20)
                x, y, z_start, w, h = (s.read_int() for _ in range(5))
            stack.size_x = w - x
            stack.size_y = h - y
            stack.size_z = s.read_int() - z_start
            planes_per_file = stack.size_z * stack.size_t
            plane_size = stack.size_x * stack.size_y  # FormatTools.getPlaneSize while the type is still INT8
            bytes_per_plane = (file_length - stack.block_size) // planes_per_file
            bytes_per_pixel = bytes_per_plane // plane_size if plane_size else 0
            if bytes_per_pixel % 3 == 0:
                stack.size_c *= 3
                stack.rgb = True
                bytes_per_pixel //= 3
            stack.bytes_per_pixel = bytes_per_pixel
            stack.float_pixels = bytes_per_pixel > 2
            timepoint = self._plane_bytes(stack) * stack.size_z
            stack.plane_padding = stack.block_size - (timepoint % stack.block_size)
            if stack.plane_padding == stack.block_size:
                stack.plane_padding = 0
        else:
            embedded = stack.embedded is not None
            s.seek(0)
            if s.read() != ord("I"):
                stack.little_endian = False
                s.little = False
            s.seek(22)
            stack.size_x, stack.size_y, stack.size_z = s.read_int(), s.read_int(), s.read_int()
            stack.size_c = 1 if embedded else 4
            stack.rgb = stack.size_c > 1
            stack.bytes_per_pixel = 1
            stack.block_size = s.pos if embedded else 99
            stack.plane_padding = 0
            n = stack.size_x * stack.size_y * stack.size_z
            if file_length > n * 6:
                stack.bytes_per_pixel = 2
                stack.size_c = 3
                stack.rgb = True
            if file_length < n * stack.size_c:
                stack.rgb = False
                stack.size_c = 1
                approx = math.ceil(file_length / n) if n else 1
                stack.bytes_per_pixel = {0: 1, 3: 2}.get(approx, approx)
                s.seek(70)
                stack.block_size = s.read_int()
                stack.clipping_data = True

    @staticmethod
    def _plane_bytes(stack: _Stack) -> int:
        """FormatTools.getPlaneSize: bytes in one plane holding the RGB channel count (1 unless rgb)."""
        rgb_channels = stack.size_c if stack.rgb else 1
        return stack.size_x * stack.size_y * rgb_channels * stack.bytes_per_pixel

    # -- pixels (VolocityReader.openBytes) ---------------------------------------------------------------

    def read_plane(self, index: int, z: int, channel: int = 0, t: int = 0) -> np.ndarray:
        """One (y, x) plane, or (y, x, 3) for RGB stacks. Missing data reads as zeros, as in Bio-Formats."""
        info, stack = self.images[index], self._stacks[index]
        if stack.clipping_data:
            raise NotImplementedError("LZO-compressed Volocity clipping data isn't supported")
        effective_c = 1 if stack.rgb else stack.size_c
        c = 0 if stack.rgb else channel
        if c >= effective_c:
            raise IndexError(f"channel {channel} requested but image {index} has {effective_c} channel(s)")
        plane_size = self._plane_bytes(stack)
        shape = (info.size_y, info.size_x, 3) if stack.rgb else (info.size_y, info.size_x)
        dtype = info.dtype
        blank = np.zeros(shape, dtype=dtype.newbyteorder("="))
        name = stack.pixels_files[c]
        if not self._exists(name):
            return blank
        no = c + effective_c * (z + info.size_z * t)  # XYCZT
        length = self._size(stack, name)
        planes_in_file = length // plane_size
        plane_index = no // effective_c
        padding = t * stack.plane_padding
        if planes_in_file == info.size_t:
            plane_index = t
            padding = stack.block_size - (plane_size % stack.block_size)
            if padding == stack.block_size:
                padding = 0
            padding *= t
        offset = stack.block_size + plane_index * plane_size + padding
        if offset >= length or offset + plane_size > length:
            return blank
        with self._open(stack, name) as f:
            f.seek(offset)
            raw = f.read(plane_size)
        plane = np.frombuffer(raw, dtype=dtype).reshape(shape)
        return plane.astype(dtype.newbyteorder("="))

    def read(self, index: int, channel: int = 0, t: int = 0) -> np.ndarray:
        """The (z, y, x) stack of one channel at one timepoint."""
        info = self.images[index]
        return np.stack([self.read_plane(index, z, channel, t) for z in range(info.size_z)])


def open_library(
    path: str | os.PathLike | None = None, source: FileSource | None = None, mvd2_name: str | None = None
) -> Library:
    """Open a library from the path of its .mvd2 file, or from a FileSource and the .mvd2's name in it."""
    if source is None:
        path = Path(path)
        return Library(DirectorySource(path.parent), path.name)
    if mvd2_name is None:
        raise ValueError("mvd2_name is needed with a FileSource")
    return Library(source, mvd2_name)


__all__ = ["DirectorySource", "FileSource", "ImageInfo", "Library", "open_library"]
