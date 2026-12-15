"""Local worker channels using queues or inherited standard streams."""

import pickle
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread


class Endpoint:
    def __init__(self, inbox, outbox):
        self.inbox, self.outbox = inbox, outbox
        self.peer = None
        self.notify = None
        self.prefetched = []

    def send(self, message):
        self.outbox.put(message)
        if self.notify is not None:
            self.notify.put(self.peer)

    def recv(self):
        return self.prefetched.pop() if self.prefetched else self.inbox.get()

    def poll(self, timeout):
        if self.prefetched:
            return True
        try:
            self.prefetched.append(self.inbox.get(timeout=timeout))
        except Empty:
            return False
        return True

    def close(self):
        pass

    send_bytes = send
    recv_bytes = recv


def endpoints(notify=None):
    a, b = Queue(), Queue()
    parent, child = Endpoint(a, b), Endpoint(b, a)
    child.peer, child.notify = parent, notify
    return parent, child


def ready_channels(notify, timeout):
    try:
        first = notify.get(timeout=timeout)
    except Empty:
        return []
    ready = [first]
    while True:
        try:
            ready.append(notify.get_nowait())
        except Empty:
            return ready


class Streams:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    def recv(self):
        return pickle.load(self.reader)

    def send(self, message):
        pickle.dump(message, self.writer, protocol=5)
        self.writer.flush()

    def close(self):
        pass

    send_bytes = send
    recv_bytes = recv


def child_streams():
    channel = Streams(sys.stdin.buffer, sys.stdout.buffer)
    sys.stdout = sys.stderr
    return channel


class SubprocessChannel:
    def __init__(self, module, init, notify=None, *, worker_flag="--stdio-worker"):
        self.child = subprocess.Popen(
            [sys.executable, "-m", module, worker_flag],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.transport = Streams(self.child.stdout, self.child.stdin)
        self.inbox = Queue()
        self.prefetched = []
        self.notify = notify
        self.reader = Thread(target=self.read_replies, daemon=True)
        self.reader.start()
        self.send(init)

    def read_replies(self):
        while True:
            try:
                message = self.transport.recv()
            except (EOFError, OSError, ValueError, pickle.UnpicklingError):
                message = None
            self.inbox.put(message)
            if self.notify is not None:
                self.notify.put(self)
            if message is None:
                break

    poll = Endpoint.poll

    def recv(self):
        message = Endpoint.recv(self)
        if message is None:
            raise EOFError(f"worker pid={self.child.pid} exited ({self.child.poll()})")
        return message

    def send(self, message):
        self.transport.send(message)

    def is_alive(self):
        return self.child.poll() is None

    def join(self, timeout=None):
        try:
            self.child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self):
        if self.is_alive():
            self.child.terminate()

    def close(self):
        self.child.stdin.close()
        self.child.stdout.close()

    recv_bytes = recv
