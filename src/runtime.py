"""Live subprocess log tee with bounded, whole-process-group cancellation."""

from __future__ import annotations

import codecs
import logging
import math
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path


def _kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_logged(
    command,
    stdout_path: Path,
    stderr_path: Path,
    *,
    timeout=None,
    env=None,
    label="stage",
    heartbeat=30,
):
    """Execute without a shell, tee raw bytes to disk and decoded text to the console.

    A fresh POSIX session owns the worker and every model/Node subprocess it starts.
    Timeout, interrupt, or tee errors kill that complete process group, not just
    the immediate Python worker. stdout/stderr stay separate on disk.
    """
    logger = logging.getLogger("src.runtime")
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    started = time.monotonic()
    deadline = started + timeout if timeout is not None else None
    with stdout_path.open("wb") as out_log, stderr_path.open("wb") as err_log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=env,
            bufsize=0,
        )
        try:
            with selectors.DefaultSelector() as selector:
                for pipe, file, console in (
                    (process.stdout, out_log, sys.stdout),
                    (process.stderr, err_log, sys.stderr),
                ):
                    os.set_blocking(pipe.fileno(), False)
                    selector.register(
                        pipe,
                        selectors.EVENT_READ,
                        (file, console, codecs.getincrementaldecoder("utf-8")("replace")),
                    )
                next_heartbeat = started + heartbeat
                exited_at = None
                while selector.get_map() or process.poll() is None:
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if now >= next_heartbeat:
                        logger.info(
                            "%s still running (%.0fs); logs: %s",
                            label,
                            now - started,
                            stdout_path.parent,
                        )
                        next_heartbeat = now + heartbeat
                    if process.poll() is not None:
                        exited_at = exited_at or now
                        # A child must not keep the tee waiting forever after its worker exits.
                        if now - exited_at > 2:
                            _kill_group(process)
                    for key, _ in selector.select(0.1):
                        block = os.read(key.fileobj.fileno(), 65536)
                        file, console, decoder = key.data
                        if block:
                            file.write(block)
                            file.flush()
                            console.write(decoder.decode(block))
                            console.flush()
                        else:
                            console.write(decoder.decode(b"", final=True))
                            console.flush()
                            selector.unregister(key.fileobj)
                returncode = process.wait()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
        except BaseException:
            _kill_group(process)
            raise
        finally:
            process.stdout.close()
            process.stderr.close()
