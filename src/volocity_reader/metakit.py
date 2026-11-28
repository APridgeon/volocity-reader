# volocity-reader: read Volocity libraries in pure Python.
#
# This file is a Python port of the read-only Metakit parser in OME's ome-metakit
# (https://github.com/ome/ome-metakit: MetakitReader, ColumnMap, Column, MetakitTools),
# Copyright (C) 2011 - 2016 Open Microscopy Environment (Board of Regents of the University of
# Wisconsin-Madison, Glencoe Software, Inc., University of Dundee), licensed GPL-2.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 2 of the
# License, or (at your option) any later version. See LICENSE.
"""Read the tables of a Metakit database (the format of a Volocity .mvd2 file).

Values come back as Python ints, floats, str or bytes, laid out like ome-metakit's
`getTableData`: one list per row, in column order. Quirks of the Java code (bit unpacking,
byte order switching) are kept on purpose, so tables read the same as Bio-Formats reads them.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np


class MetakitError(ValueError):
    pass


_STRUCTS = {(little, fmt): struct.Struct(("<" if little else ">") + fmt) for little in (True, False) for fmt in "hiqfd"}


class Stream:
    """A byte buffer with a file pointer and switchable byte order (loci RandomAccessInputStream)."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.little = False  # RandomAccessInputStream defaults to big-endian
        self._array: np.ndarray | None = None

    @property
    def array(self) -> np.ndarray:
        """The buffer as a uint8 numpy array (made once, shares memory with `data`)."""
        if self._array is None:
            self._array = np.frombuffer(self.data, dtype=np.uint8)
        return self._array

    def seek(self, pos: int) -> None:
        self.pos = pos

    def skip(self, n: int) -> None:
        self.pos += n

    def read(self) -> int:
        """One unsigned byte, or -1 at the end (as Java's read())."""
        if self.pos >= len(self.data):
            self.pos += 1
            return -1
        b = self.data[self.pos]
        self.pos += 1
        return b

    def read_bytes(self, n: int) -> bytes:
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def _unpack(self, fmt: str, size: int):
        pos = self.pos
        self.pos = pos + size
        if pos < 0 or pos + size > len(self.data):
            raise EOFError
        return _STRUCTS[self.little, fmt].unpack_from(self.data, pos)[0]

    def read_short(self) -> int:
        return self._unpack("h", 2)

    def read_int(self) -> int:
        return self._unpack("i", 4)

    def read_long(self) -> int:
        return self._unpack("q", 8)

    def read_float(self) -> float:
        return self._unpack("f", 4)

    def read_double(self) -> float:
        return self._unpack("d", 8)

    def read_string(self, n: int) -> str:
        return self.read_bytes(n).decode("utf-8", errors="replace")


def _i32(value: int) -> int:
    """Wrap to a Java int."""
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value & 0x80000000 else value


def read_bp_int(stream: Stream) -> int:
    """MetakitTools.readBpInt: Metakit's variable-length integer."""
    data, pos = stream.data, stream.pos
    end = len(data)
    sign_byte = data[pos] if pos < end else -1
    pos += 1
    negative = sign_byte == 0
    if negative:
        data_byte = data[pos] if pos < end else -1
        pos += 1
    else:
        data_byte = sign_byte
    stop_byte = data_byte
    data_bytes = []
    while (stop_byte & 0x80) == 0:
        data_bytes.append(stop_byte)
        stop_byte = data[pos] if pos < end else -1
        pos += 1
    stream.pos = pos
    value = 0
    n = len(data_bytes)
    for i, b in enumerate(data_bytes):
        value |= _i32(b << (((n - i) * 7) & 31))  # Java masks int shift distances to 5 bits
    value |= stop_byte & 0x7F
    value = _i32(value)
    return ~value if negative else value


def read_pstring(stream: Stream) -> str:
    return stream.read_string(read_bp_int(stream))


@dataclass
class Column:
    name: str
    type_string: str

    @classmethod
    def parse(cls, definition: str) -> Column:
        name, _, type_string = definition.partition(":")
        return cls(name, type_string)

    @property
    def type(self) -> str:
        return self.type_string[:1]


def _read_bits(stream: Stream, bits: int, index: int) -> int:
    """ColumnMap.readBits, including its unusual sub-byte unpacking."""
    if bits == 8:
        return stream.read()
    if bits == 16:
        return stream.read_short() & 0xFFFF
    if bits >= 32:
        return stream.read_int()
    fp = stream.pos
    stream.skip((index * bits) // 8)
    b = stream.read()
    mask = (1 << bits) - 1
    bit_index = index % (8 // bits) if bits else 0
    value = b & (mask << (bit_index * bits))
    value >>= (8 - (bit_index * bits)) % 8
    stream.seek(fp)
    return value


def _read_element(stream: Stream, column: Column, vector_size: int, row_count: int, index: int):
    kind = column.type
    if kind == "F":
        return stream.read_float()
    if kind == "D":
        return stream.read_double()
    if kind == "L":
        return stream.read_long()
    if kind == "I":
        bits = (vector_size * 8) // row_count
        if bits in (1, 2, 4):
            return _read_bits(stream, bits, index)
        if bits == 8:
            return stream.read()
        if bits == 16:
            return stream.read_short()
        return stream.read_int()
    return None


def _read_column_scalar(stream: Stream, column: Column, row_count: int) -> list:
    """ColumnMap, value by value: the reference the vectorised read_column must match."""
    values: list = []
    try:
        if column.type not in ("S", "B"):  # fixed-size values
            ivec_size = read_bp_int(stream)
            if ivec_size > 0:
                ivec_pointer = read_bp_int(stream)
                fp = stream.pos
                stream.seek(ivec_pointer)
                for i in range(row_count):
                    values.append(_read_element(stream, column, ivec_size, row_count, i))
                stream.seek(fp)
            else:
                values = [None] * row_count
        else:  # variable-size strings / bytes
            read_bp_int(stream)  # total bytes
            ivec_pointer = read_bp_int(stream)
            map_ivec_size = read_bp_int(stream)
            map_ivec_pointer = read_bp_int(stream)
            catalog_ivec_size = read_bp_int(stream)
            if catalog_ivec_size > 0:
                read_bp_int(stream)
            fp = stream.pos
            stream.seek(map_ivec_pointer)
            bits = (map_ivec_size * 8) // row_count
            byte_counts = [_read_bits(stream, bits, i) for i in range(row_count)]
            stream.seek(ivec_pointer)
            for count in byte_counts:
                buf = stream.read_bytes(max(count, 0))
                values.append(buf if column.type == "B" else buf.decode("utf-8", errors="replace"))
            stream.seek(fp)
    except EOFError:
        pass  # ColumnMap swallows IOExceptions and keeps what it read
    return values


_FIXED = {"F": ("f4", 4), "D": ("f8", 8), "L": ("i8", 8)}


def _packed(stream: Stream, pointer: int, bits: int, count: int) -> np.ndarray | None:
    """_read_bits for 1-, 2- and 4-bit values, all at once; None if any byte lies outside the buffer."""
    i = np.arange(count, dtype=np.int64)
    idx = pointer + (i * bits) // 8
    if count and (pointer < 0 or idx[-1] >= len(stream.data)):
        return None
    b = stream.array[idx].astype(np.int64)
    shift = (i % (8 // bits)) * bits
    return (b & (((1 << bits) - 1) << shift)) >> ((8 - shift) % 8)


def _sequential(stream: Stream, pointer: int, dtype: str, size: int, count: int) -> np.ndarray | None:
    """`count` values of `size` bytes from `pointer`; None if they don't all fit (the scalar code hits EOF)."""
    if pointer < 0 or pointer + count * size > len(stream.data):
        return None
    if size > 1:
        dtype = ("<" if stream.little else ">") + dtype
    return np.frombuffer(stream.data, dtype=dtype, count=count, offset=pointer)


def _bit_values(stream: Stream, pointer: int, bits: int, count: int, signed16: bool) -> np.ndarray | None:
    if bits in (1, 2, 4):
        return _packed(stream, pointer, bits, count)
    if bits == 8:
        return _sequential(stream, pointer, "u1", 1, count)
    if bits == 16:
        return _sequential(stream, pointer, "i2" if signed16 else "u2", 2, count)
    if bits >= 32:
        return _sequential(stream, pointer, "i4", 4, count)
    return None


def _read_column_fast(stream: Stream, column: Column, row_count: int) -> list | None:
    """read_column with numpy, or None where only the scalar code reproduces Java's behaviour."""
    if row_count <= 0:
        return None
    kind = column.type
    if kind not in ("S", "B"):
        ivec_size = read_bp_int(stream)
        if ivec_size <= 0:
            return [None] * row_count
        pointer = read_bp_int(stream)
        if kind in _FIXED:
            dtype, size = _FIXED[kind]
            arr = _sequential(stream, pointer, dtype, size, row_count)
        elif kind == "I":
            bits = (ivec_size * 8) // row_count
            if bits in (1, 2, 4, 8, 16):
                arr = _bit_values(stream, pointer, bits, row_count, signed16=True)
            else:
                arr = _sequential(stream, pointer, "i4", 4, row_count)
        else:
            return [None] * row_count
        return None if arr is None else arr.tolist()

    read_bp_int(stream)  # total bytes
    ivec_pointer = read_bp_int(stream)
    map_ivec_size = read_bp_int(stream)
    map_ivec_pointer = read_bp_int(stream)
    if read_bp_int(stream) > 0:  # catalog
        read_bp_int(stream)
    if ivec_pointer < 0:
        return None
    counts = _bit_values(stream, map_ivec_pointer, (map_ivec_size * 8) // row_count, row_count, signed16=False)
    if counts is None:
        return None
    ends = (ivec_pointer + np.cumsum(np.maximum(counts, 0))).tolist()
    data = stream.data
    starts = [ivec_pointer, *ends[:-1]]
    if kind == "B":
        return [data[a:b] for a, b in zip(starts, ends, strict=True)]
    return [data[a:b].decode("utf-8", errors="replace") for a, b in zip(starts, ends, strict=True)]


def read_column(stream: Stream, column: Column, row_count: int) -> list:
    """ColumnMap: the values of one column."""
    start = stream.pos
    values = _read_column_fast(stream, column, row_count)
    if values is None:
        stream.seek(start)
        return _read_column_scalar(stream, column, row_count)
    return values


class MetakitReader:
    """The tables of a Metakit file: `table_names`, `columns[t]` and `table_data(t)` (rows of values)."""

    def __init__(self, data: bytes):
        self.stream = Stream(data)
        self.table_names: list[str] = []
        self.columns: list[list[Column]] = []
        self.row_count: list[int] = []
        self._data: list[list[list]] = []  # [table][column][row]
        self._initialize()

    def _initialize(self) -> None:
        s = self.stream
        magic = s.read_string(2)
        if magic == "JL":
            self.little_endian = True
        elif magic == "LJ":
            self.little_endian = False
        else:
            raise MetakitError(f"Invalid magic string; got {magic!r}")
        if s.read() != 26:
            raise MetakitError("'valid' flag was set to 'false'")
        header_type = s.read()
        if header_type != 0:
            raise MetakitError(f"Header type {header_type} is not valid.")
        footer_pointer = s.read_int() - 16
        s.seek(footer_pointer)
        s.skip(4)
        s.read_int()  # header location
        s.skip(4)
        toc_location = s.read_int()
        s.seek(toc_location)
        self._read_toc()

    def _read_toc(self) -> None:
        s = self.stream
        read_bp_int(s)  # TOC marker
        structure = read_pstring(s)
        tables = structure.split("],")
        has_subviews = []
        for table in tables:
            open_bracket = table.index("[")
            self.table_names.append(table[:open_bracket])
            column_list = table[open_bracket + 1 :]
            open_bracket = column_list.find("[")
            has_subviews.append(open_bracket >= 0)
            column_list = column_list[open_bracket + 1 :]
            self.columns.append([Column.parse(c) for c in column_list.split(",")])

        read_bp_int(s)
        for t, columns in enumerate(self.columns):
            read_bp_int(s)
            pointer = read_bp_int(s)
            fp = s.pos
            s.seek(pointer + 1)
            rows = read_bp_int(s)
            if has_subviews[t]:
                subview_count = rows
                rows = 0
                subviews: list[list[list] | None] = []
                for subview in range(subview_count):
                    if subview == 0:  # an IVecRef
                        read_bp_int(s)  # size
                        subview_pointer = read_bp_int(s)
                        s.seek(subview_pointer)
                    read_bp_int(s)  # 0x80
                    count = read_bp_int(s)
                    if count > 1:
                        rows += count
                        cols = []
                        for column in columns:
                            s.little = self.little_endian
                            cols.append(read_column(s, column, count))
                        subviews.append(cols)
                    else:
                        subviews.append(None)
                data = [[] for _ in columns]
                for cols in subviews:
                    if cols is not None and cols[0] is not None:
                        for c, values in enumerate(cols):
                            data[c].extend(values)
                self._data.append(data)
            else:
                data = []
                if rows > 0:
                    for column in columns:
                        s.little = self.little_endian
                        data.append(read_column(s, column, rows))
                self._data.append(data)
            self.row_count.append(rows)
            s.seek(fp)

    def table_data(self, table: int | str) -> list[list]:
        """Rows of the table, each a list of values in column order (None where a column is short)."""
        t = self.table_names.index(table) if isinstance(table, str) else table
        cols = self._data[t]
        if not cols:
            return []
        n_rows = len(cols[0]) if cols[0] is not None else 0
        return [[col[r] if r < len(col) else None for col in cols] for r in range(n_rows)]

    def column_names(self, table: int | str) -> list[str]:
        t = self.table_names.index(table) if isinstance(table, str) else table
        return [c.name for c in self.columns[t]]
