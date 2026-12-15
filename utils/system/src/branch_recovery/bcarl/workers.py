"""Run isolated local simulators over the project's standard I/O channel."""

from concurrent.futures import ThreadPoolExecutor
from traceback import format_exc

from src.branch_recovery.local_channel import SubprocessChannel, child_streams


def worker(initialize, run):
    channel = child_streams()
    try:
        initialize(*channel.recv())
        channel.send(("ready", None))
        while (task := channel.recv()) is not None:
            channel.send(("result", run(task)))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        channel.send(("error", format_exc()))


def parallel(module, init, tasks, count):
    def receive(channel, expected):
        kind, value = channel.recv()
        if kind != expected:
            raise RuntimeError(value)
        return value

    def run(group):
        channel = SubprocessChannel(module, init)
        try:
            receive(channel, "ready")
            rows = []
            for index, task in group:
                channel.send(task)
                rows.append((index, receive(channel, "result")))
            channel.send(None)
            channel.join(20)
            return rows
        finally:
            if channel.is_alive():
                channel.terminate()
                channel.join(5)
            channel.close()

    numbered = list(enumerate(tasks))
    with ThreadPoolExecutor(count) as pool:
        chunks = pool.map(run, (numbered[i::count] for i in range(count)))
        return [row for _, row in sorted(item for chunk in chunks for item in chunk)]
