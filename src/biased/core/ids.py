"""Run ids and host names."""

import secrets
import socket
import time
import uuid


def host_name() -> str:
    """The short host name, as used in ``system/<host>.jsonl`` and ``logs/<host>.rank<r>.log``.

    Returns
    -------
    str
        The host name up to its first dot.
    """
    return socket.gethostname().split(".")[0]


_last_id = 0


def new_id() -> str:
    """A UUIDv7 (RFC 9562): 48 bits of Unix milliseconds, then random bits.

    Ids sort by creation time to the millisecond; within a process they strictly increase.

    Returns
    -------
    str
        The canonical 36-character form, hex digits with hyphens.
    """
    global _last_id
    milliseconds = time.time_ns() // 1_000_000
    value = (milliseconds & (2**48 - 1)) << 80 | secrets.randbits(80)
    # Version 7 in bits 76..79, variant 0b10 in bits 62..63
    value = (value & ~(0xF << 76)) | (0x7 << 76)
    value = (value & ~(0x3 << 62)) | (0x2 << 62)
    # Within one millisecond, step the random bits past the last id (RFC 9562 method 2)
    value = max(value, _last_id + 1)
    _last_id = value
    return str(uuid.UUID(int=value))
