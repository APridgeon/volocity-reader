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


class MetakitError(ValueError):
    pass


class Stream:
    """A byte buffer with a file pointer and switchable byte order (loci RandomAccessInputStream)."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.little = False  # RandomAccessInputStream defaults to big-endian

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
        raw = self.read_bytes(size)
        if len(raw) < size:
            raise EOFError
        return struct.unpack(("<" if self.little else ">") + fmt, raw)[0]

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
    sign_byte = stream.read()
    negative = sign_byte == 0
    data_byte = stream.read() if negative else sign_byte
    stop_byte = data_byte
    data_bytes = []
    while (stop_byte & 0x80) == 0:
        data_bytes.append(stop_byte)
        stop_byte = stream.read()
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


def read_column(stream: Stream, column: Column, row_count: int) -> list:
    """ColumnMap: the values of one column."""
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
