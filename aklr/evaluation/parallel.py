# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import multiprocessing
import queue
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def spread(fn: Callable[[T], R], items: list[T], devices: list[int]) -> list[R | Exception]:
    """fn(item) for each item, each in a new process on one of devices, its default device, as many at once as
    there are devices. Where fn raises or the process dies, the exception stands in for the value. fn and the
    items must pickle.
    """
    free: queue.Queue[int] = queue.Queue()
    for device in devices:
        free.put(device)

    def one(item: T) -> R | Exception:
        device = free.get()
        try:
            return _in_process(fn, item, device)
        finally:
            free.put(device)

    with ThreadPoolExecutor(len(devices)) as pool:
        return list(pool.map(one, items))


def _in_process(fn: Callable[[T], R], item: T, device: int) -> R | Exception:
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(fn, item, device, send))
    process.start()
    send.close()
    with receive:
        try:
            failed, value = receive.recv()
        except EOFError:  # it died before sending
            process.join()
            return RuntimeError(f"the process on device {device} died, exit code {process.exitcode}")
    process.join()
    return RuntimeError(value) if failed else value


def _child(fn: Callable[[Any], Any], item: Any, device: int, send: Connection) -> None:
    import torch

    torch.cuda.set_device(device)
    try:
        with torch.device("cuda", device):
            send.send((False, fn(item)))
    except Exception as e:  # sent as text: not every exception pickles
        send.send((True, f"{type(e).__name__}: {e}"))
