# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import multiprocessing
import queue
import signal
import socket
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection, wait
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")

# one stuck would keep the evaluation waiting for ever
EACH_TIMEOUT_S = 3600  # a process of run_each's, a kernel's every workload going through a task in it
GROUP_TIMEOUT_S = 300  # a group of run_group's


def run_each(
    fn: Callable[[T], R], items: list[T], devices: list[int], timeout: float = EACH_TIMEOUT_S
) -> list[R | Exception]:
    """fn(item) for each item, each in a new process on one of devices, its default device, as many at once as
    there are devices. Where fn raises, the process dies or is not done in timeout seconds, the exception
    stands in for the value. fn, the items and the values must pickle, and no value holds a tensor: a
    tensor is fetched from its process, which may be gone by then.
    """
    free: queue.Queue[int] = queue.Queue()
    for device in devices:
        free.put(device)

    def one(item: T) -> R | Exception:
        device = free.get()
        try:
            return _in_process(fn, item, device, timeout)
        finally:
            free.put(device)

    with ThreadPoolExecutor(len(devices)) as pool:
        return list(pool.map(one, items))


def _in_process(fn: Callable[[T], R], item: T, device: int, timeout: float) -> R | Exception:
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(fn, item, device, send))
    process.start()
    send.close()
    with receive:
        if not receive.poll(timeout):
            process.kill()
            process.join()
            return TimeoutError(f"the process on device {device} was not done in {timeout} s")
        try:
            failed, value = receive.recv()
        except EOFError:  # it died before sending
            process.join()
            return RuntimeError(f"the process on device {device} died, exit code {process.exitcode}")
    process.join()
    return RuntimeError(value) if failed else value


def run_group(
    fn: Callable[[T], R], item: T, devices: list[int], timeout: float = GROUP_TIMEOUT_S
) -> list[R] | Exception:
    """fn(item) at once in a new process on each of devices, its default device, the processes one
    torch.distributed group whose ranks are in the order of devices. What each returned, by rank; an
    exception where one raises or dies, or they are not all done in timeout seconds. fn, item and the
    values are as run_each's.
    """
    context = multiprocessing.get_context("spawn")
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        port = found.getsockname()[1]  # a free one, for the group to meet at
    ranks = []
    try:
        for rank, device in enumerate(devices):
            receive, send = context.Pipe(duplex=False)
            in_group = functools.partial(_in_group, fn, rank, len(devices), port)
            process = context.Process(target=_member, args=(in_group, item, device, send))
            process.start()
            send.close()
            ranks.append((process, receive))
        return _gathered(ranks, timeout)
    finally:  # rank 0 last: the others meet at it, and complain when it is gone
        for process, receive in reversed(ranks):
            receive.close()
            process.kill()
            process.join()


def _gathered(ranks: list[tuple[Any, Connection]], timeout: float) -> list[Any] | Exception:
    """What each process sent, by rank; an exception at the first that fails, or at the timeout."""
    deadline = time.monotonic() + timeout
    waiting = {receive: rank for rank, (_, receive) in enumerate(ranks)}
    values: dict[int, Any] = {}
    while waiting:
        ready = wait(list(waiting), timeout=max(0.0, deadline - time.monotonic()))
        if not ready:
            return TimeoutError(f"ranks {sorted(waiting.values())} were not done in {timeout} s")
        for receive in [receive for receive in waiting if receive in ready]:
            rank = waiting.pop(receive)
            try:
                failed, value = receive.recv()
            except EOFError:  # it died before sending
                process = ranks[rank][0]
                process.join()
                return RuntimeError(f"the process of rank {rank} died, exit code {process.exitcode}")
            if failed:
                return RuntimeError(f"rank {rank}: {value}")
            values[rank] = value
    return [values[rank] for rank in range(len(ranks))]


def _member(fn: Callable[[Any], Any], item: Any, device: int, send: Connection) -> None:
    """_child, then waiting to be killed: a process leaving the group by itself makes the others complain."""
    _child(fn, item, device, send)
    signal.pause()


def _in_group(fn: Callable[[Any], Any], rank: int, size: int, port: int, item: Any) -> Any:
    import torch

    torch.distributed.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size
    )
    return fn(item)


def _child(fn: Callable[[Any], Any], item: Any, device: int, send: Connection) -> None:
    import torch

    torch.cuda.set_device(device)
    try:
        with torch.device("cuda", device):
            send.send((False, fn(item)))
    except Exception as e:  # noqa: BLE001 - whatever fn raises is sent on as text: not every exception pickles
        send.send((True, f"{type(e).__name__}: {e}"))
