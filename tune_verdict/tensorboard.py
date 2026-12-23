# SPDX-License-Identifier: Apache-2.0
"""TensorBoard event files written with the standard library: scalars only.

An event file is a sequence of TFRecords (length, masked CRC-32C of the length, data, masked
CRC-32C of the data). Each record is an Event protocol buffer; a scalar is an Event whose
Summary holds one Value with a tag and a simple_value."""
import os
import struct
import time


def _table():
    table = []
    for n in range(256):
        crc = n
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if crc & 1 else crc >> 1
        table.append(crc)
    return table


_TABLE = _table()


def crc32c(data):
    """CRC-32C (Castagnoli), the checksum TFRecord uses."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc(data):
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(value):
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            return bytes(out)


def _bytes_field(number, payload):
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def event(wall_time, step, file_version=None, tag=None, value=None):
    """One Event: wall_time (field 1, double), step (2, int64), file_version (3), summary (5)."""
    body = _varint(1 << 3 | 1) + struct.pack("<d", wall_time) + _varint(2 << 3) + _varint(step)
    if file_version is not None:
        body += _bytes_field(3, file_version.encode("utf-8"))
    if tag is not None:
        scalar = (_bytes_field(1, tag.encode("utf-8"))
                  + _varint(2 << 3 | 5) + struct.pack("<f", value))
        body += _bytes_field(5, _bytes_field(1, scalar))
    return body


def record(data):
    """One TFRecord around DATA."""
    length = struct.pack("<Q", len(data))
    return (length + struct.pack("<I", masked_crc(length))
            + data + struct.pack("<I", masked_crc(data)))


class Writer:
    """Appends scalars to a new event file in FOLDER, flushed after each one."""

    def __init__(self, folder):
        name = "events.out.tfevents.%d.tune-verdict" % int(time.time())
        self.path = os.path.join(folder, name)
        self.handle = open(self.path, "wb")
        self._write(event(time.time(), 0, file_version="brain.Event:2"))

    def _write(self, data):
        self.handle.write(record(data))
        self.handle.flush()

    def scalar(self, tag, value, step):
        self._write(event(time.time(), int(step), tag=tag, value=float(value)))

    def close(self):
        self.handle.close()
