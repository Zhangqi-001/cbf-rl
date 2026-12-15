"""Lossless compression of large advisory messages across the same pipe."""

from functools import partial, wraps
import gc
import pickle
import struct
from time import perf_counter
import zlib


MAGIC = b"C194Z1\0"


def encode(payload):
    payload = bytes(payload)
    if len(payload) < 4096:
        return payload
    compressed = zlib.compress(payload, level=1)
    if len(compressed) + len(MAGIC) + 4 >= len(payload):
        return payload
    return MAGIC + struct.pack("<I", len(payload)) + compressed


def decode(payload):
    if not payload.startswith(MAGIC):
        return payload
    offset = len(MAGIC)
    expected, = struct.unpack("<I", payload[offset:offset + 4])
    result = zlib.decompress(payload[offset + 4:])
    assert len(result) == expected
    return result


class CompactPipe:
    def __init__(self, connection, worker_precollect=False):
        self.connection = connection
        self.sent_logical_bytes = 0
        self.sent_wire_bytes = 0
        self.worker_precollect = worker_precollect
        self.gc_summary = None
        self.gc_callback = None

    def send_bytes(self, payload):
        if self.gc_summary is not None:
            result = pickle.loads(payload)
            if isinstance(result, dict) and "worker_ms" in result:
                result.setdefault("bank", {})["worker_prepared_context_gc"] = dict(
                    self.gc_summary,
                    collections=list(self.gc_summary["collections"]),
                    automatic_gc_still_enabled=gc.isenabled())
                payload = pickle.dumps(result, protocol=5)
        wire = encode(payload)
        self.connection.send_bytes(wire)
        self.sent_logical_bytes += len(payload)
        self.sent_wire_bytes += len(wire)

    def recv_bytes(self):
        return decode(self.connection.recv_bytes())

    def send(self, value):
        if (self.worker_precollect and self.gc_summary is None
                and isinstance(value, dict) and value.get("ready")):
            began = perf_counter()
            gc.collect()
            self.gc_summary = dict(
                mode="collect_after_worker_warmup",
                setup_ms=1000 * (perf_counter() - began),
                collections=[0, 0, 0], maximum_in_cycle_pause_ms=0.,
                prepared_objects_not_frozen=True,
                original_gc_thresholds=gc.get_threshold())
            started = {}

            def callback(phase, info):
                generation = info["generation"]
                if phase == "start":
                    started[generation] = perf_counter()
                else:
                    begin = started.pop(generation, None)
                    if begin is not None:
                        summary = self.gc_summary
                        summary["collections"][generation] += 1
                        summary["maximum_in_cycle_pause_ms"] = max(
                            summary["maximum_in_cycle_pause_ms"],
                            1000 * (perf_counter() - begin))

            self.gc_callback = callback
            gc.callbacks.append(callback)
        self.send_bytes(pickle.dumps(value, protocol=5))

    def recv(self):
        return pickle.loads(self.recv_bytes())

    def poll(self, *args):
        return self.connection.poll(*args)

    def close(self):
        if self.gc_callback is not None:
            gc.callbacks.remove(self.gc_callback)
            self.gc_callback = None
        return self.connection.close()


def worker(original_worker, connection, *args, worker_precollect=False, **kwargs):
    return original_worker(CompactPipe(
        connection, worker_precollect=worker_precollect), *args, **kwargs)


def install(worker_precollect=False):
    from . import parallel_contract_adviser as module

    original_init, original_start = module.Adviser.__init__, module.Adviser.start
    module.adviser_worker = partial(
        worker, module.adviser_worker, worker_precollect=worker_precollect)

    @wraps(original_init)
    def initialize(adviser, *args, **kwargs):
        original_init(adviser, *args, **kwargs)
        adviser.connection = CompactPipe(adviser.connection)

    @wraps(original_start)
    def start(adviser, env):
        logical = adviser.connection.sent_logical_bytes
        wire = adviser.connection.sent_wire_bytes
        result = original_start(adviser, env)
        if result is not None:
            result.update(
                lossless_compact_transport=True,
                worker_startup_precollect_requested=worker_precollect,
                request_logical_bytes=adviser.connection.sent_logical_bytes - logical,
                request_wire_bytes=adviser.connection.sent_wire_bytes - wire)
        return result

    module.Adviser.__init__ = initialize
    module.Adviser.start = start
