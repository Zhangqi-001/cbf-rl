"""Move advisory bytes through owned shared memory and small pipe notices.

The pipe keeps message ordering and notification. A producer retains each
mapping until the receiver has copied and acknowledged it. Acknowledgements
are consumed internally and never make poll() report a result as ready.
"""

from functools import partial, wraps
import hashlib
from multiprocessing.shared_memory import SharedMemory
import pickle
from queue import Full, Queue
from threading import Thread
from time import perf_counter


NOTICE = b"C194M1\0"
ACK = b"C194A1\0"


class MailboxPipe:
    def __init__(self, connection, threshold=1024, slots=4, slot_bytes=262144,
                 async_writes=False):
        self.connection = connection
        self.threshold = threshold
        self.owned = {}
        self.pending = None
        # Allocate and touch mappings at worker startup, before any timed
        # cycle. The first Windows mapping creation can have a cold delay.
        self.pool = {}
        for _ in range(slots):
            segment = SharedMemory(create=True, size=slot_bytes)
            segment.buf[:] = b"\0" * slot_bytes
            self.pool[segment.name] = segment
        self.free = list(self.pool.values())
        self.metrics = dict(
            shared_messages=0, shared_bytes=0, notification_bytes=0,
            inline_messages=0, send_ms=0., max_send_ms=0.,
            shared_copy_ms=0., received_shared_messages=0,
            allocation_ms=0., payload_copy_hash_ms=0.,
            notice_send_ms=0., fallback_allocations=0, pooled_sends=0,
            physical_write_ms=0., physical_writes_completed=0)
        self.async_writes = bool(async_writes)
        self.transfers, self.sequence = [], 0
        self._write_error, self._closed = None, False
        self._outgoing = Queue(maxsize=64) if self.async_writes else None
        self._writer = None
        if self.async_writes:
            self._writer = Thread(
                target=self._write_loop, name="rt_ercs_project-mailbox-writer", daemon=True)
            self._writer.start()

    def _write_loop(self):
        while True:
            item = self._outgoing.get()
            if item is None:
                return
            wire, record = item
            try:
                self._physical_write(wire, record)
            except (OSError, EOFError) as error:
                self._write_error = error
                return

    def _physical_write(self, wire, record):
        record["write_started_s"] = perf_counter()
        try:
            self.connection.send_bytes(wire)
        except BaseException as error:
            record["write_error"] = type(error).__name__
            raise
        finally:
            record["write_finished_s"] = perf_counter()
        self.metrics["physical_write_ms"] += (
            record["write_finished_s"] - record["write_started_s"]) * 1000
        self.metrics["physical_writes_completed"] += 1

    def _send_wire(self, wire):
        if self._closed:
            raise OSError("Mailbox is closed")
        if self._write_error is not None:
            raise OSError("Mailbox writer failed") from self._write_error
        record = dict(
            sequence=self.sequence, bytes=len(wire), queued_s=perf_counter(),
            kind="notice" if wire.startswith(NOTICE) else
                "acknowledgement" if wire.startswith(ACK) else "inline",
            write_started_s=None, write_finished_s=None)
        self.sequence += 1
        self.transfers.append(record)
        if len(self.transfers) > 128 and self.transfers[0]["write_finished_s"] is not None:
            del self.transfers[0]
        if self.async_writes:
            try:
                self._outgoing.put_nowait((wire, record))
            except Full as error:
                raise OSError("Mailbox notification queue is full") from error
        else:
            self._physical_write(wire, record)

    def _release(self, name):
        segment = self.owned.pop(name, None)
        if segment is not None:
            if name in self.pool:
                self.free.append(segment)
            else:
                segment.close()
                segment.unlink()

    def _acknowledge(self, wire):
        if wire.startswith(ACK):
            self._release(wire[len(ACK):].decode("ascii"))
            return True
        return False

    def send_bytes(self, payload):
        began = perf_counter()
        payload = bytes(payload)
        if len(payload) <= self.threshold:
            self._send_wire(payload)
            self.metrics["inline_messages"] += 1
        else:
            allocation_began = perf_counter()
            segment = next(
                (item for item in self.free if item.size >= len(payload)), None)
            if segment is None:
                segment = SharedMemory(create=True, size=len(payload))
                self.metrics["fallback_allocations"] += 1
            else:
                self.free.remove(segment)
                self.metrics["pooled_sends"] += 1
            self.metrics["allocation_ms"] += (perf_counter() - allocation_began) * 1000
            try:
                copy_began = perf_counter()
                segment.buf[:len(payload)] = payload
                digest = hashlib.sha256(payload).digest()
                notice = NOTICE + pickle.dumps(
                    (segment.name, len(payload), digest), protocol=5)
                self.owned[segment.name] = segment
                self.metrics["payload_copy_hash_ms"] += (perf_counter() - copy_began) * 1000
                notice_began = perf_counter()
                self._send_wire(notice)
                self.metrics["notice_send_ms"] += (perf_counter() - notice_began) * 1000
            except BaseException:
                self.owned.pop(segment.name, None)
                if segment.name in self.pool:
                    self.free.append(segment)
                else:
                    segment.close()
                    segment.unlink()
                raise
            self.metrics["shared_messages"] += 1
            self.metrics["shared_bytes"] += len(payload)
            self.metrics["notification_bytes"] += len(notice)
        elapsed = (perf_counter() - began) * 1000
        self.metrics["send_ms"] += elapsed
        self.metrics["max_send_ms"] = max(self.metrics["max_send_ms"], elapsed)

    def recv_bytes(self):
        while True:
            wire = self.pending
            self.pending = None
            if wire is None:
                wire = self.connection.recv_bytes()
            if self._acknowledge(wire):
                continue
            if not wire.startswith(NOTICE):
                return wire
            name, length, digest = pickle.loads(wire[len(NOTICE):])
            began = perf_counter()
            segment = SharedMemory(name=name)
            try:
                assert 0 < length <= segment.size
                payload = bytes(segment.buf[:length])
                assert hashlib.sha256(payload).digest() == digest
            finally:
                segment.close()
            self._send_wire(ACK + name.encode("ascii"))
            self.metrics["received_shared_messages"] += 1
            self.metrics["shared_copy_ms"] += (perf_counter() - began) * 1000
            return payload

    def poll(self, timeout=0.):
        if self.pending is not None:
            return True
        until = perf_counter() + max(0., timeout or 0.)
        while self.connection.poll(max(0., until - perf_counter())):
            wire = self.connection.recv_bytes()
            if not self._acknowledge(wire):
                self.pending = wire
                return True
        return False

    def send(self, value):
        self.send_bytes(pickle.dumps(value, protocol=5))

    def recv(self):
        return pickle.loads(self.recv_bytes())

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            try:
                self._outgoing.put_nowait(None)
            except Full:
                pass
            self._writer.join(.5)
        # A completed pipe write does not mean the receiver has opened the
        # Windows mapping. Retain ownership until its copy acknowledgement.
        until = perf_counter() + .5
        while self.owned and perf_counter() < until:
            try:
                if not self.connection.poll(min(.01, until - perf_counter())):
                    continue
                self._acknowledge(self.connection.recv_bytes())
            except (OSError, EOFError):
                break
        self.connection.close()
        if self._writer is not None:
            self._writer.join(.5)
        for name in list(self.owned):
            self._release(name)
        for segment in self.pool.values():
            segment.close()
            segment.unlink()
        self.pool.clear()
        self.free.clear()


def worker(original, connection, *args, **kwargs):
    mailbox = MailboxPipe(connection, async_writes=True)
    try:
        return original(mailbox, *args, **kwargs)
    finally:
        mailbox.close()


def install():
    from . import parallel_contract_adviser as module
    from . import post_default_adviser as post
    from .compact_adviser_transport import CompactPipe

    original_init, original_start = module.Adviser.__init__, module.Adviser.start
    original_finish = post.finish_ready_advice
    module.adviser_worker = partial(worker, module.adviser_worker)

    @wraps(original_init)
    def initialize(adviser, *args, **kwargs):
        original_init(adviser, *args, **kwargs)
        assert isinstance(adviser.connection, CompactPipe)
        adviser.connection.connection = MailboxPipe(
            adviser.connection.connection, async_writes=True)

    @wraps(original_start)
    def start(adviser, env):
        mailbox = adviser.connection.connection
        adviser._mailbox_begin = dict(mailbox.metrics)
        result = original_start(adviser, env)
        if result is not None:
            result.update(
                deadline_mailbox=True,
                shared_memory_preserves_message_bytes=True,
                parent_request_send_ms=mailbox.metrics["send_ms"]
                - adviser._mailbox_begin["send_ms"])
        return result

    @wraps(original_finish)
    def finish(env, context, admitted, clock_ms):
        # Capture transport costs before the original final clock receipt.
        mailbox = env.adviser.connection.connection
        begin = getattr(env.adviser, "_mailbox_begin", {})
        env.adviser_detail["deadline_mailbox_transport"] = {
            key: value - begin.get(key, 0.)
            for key, value in mailbox.metrics.items()
            if key != "max_send_ms"}
        env.adviser_detail["deadline_mailbox_transport"]["maximum_send_ms"] = (
            mailbox.metrics["max_send_ms"])
        env.adviser_detail["deadline_mailbox_transport"].update(
            asynchronous_ordered_notifications=mailbox.async_writes,
            physical_arrival_still_required_for_admission=True,
            recent_wire_transfers=[dict(record) for record in mailbox.transfers[-8:]])
        return original_finish(env, context, admitted, clock_ms)

    module.Adviser.__init__ = initialize
    module.Adviser.start = start
    post.finish_ready_advice = finish
