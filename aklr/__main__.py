# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""python -m aklr evaluate: put kernels through tasks, write their results and reports, print the reports."""

import argparse
from pathlib import Path

import torch

from aklr.evaluation.report import report, write
from aklr.evaluation.runner import evaluate
from aklr.evaluation.tasks import TASKS


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aklr")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("evaluate", help="put kernels through tasks, write their results")
    command.add_argument("--tasks", default="correctness,performance", help="comma separated, run in order")
    command.add_argument("--kernels", type=Path, nargs="+", required=True, help="kernel files or directories")
    command.add_argument("--devices", type=_devices, help="such as 4-7 or 0,2; all visible ones by default")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--repeats", type=int, default=1, help="seeds drawn from --seed, each making inputs")
    command.add_argument(
        "--out", type=Path, required=True, help="where <id>.results.json, <id>.report.txt go"
    )
    args = parser.parse_args()
    names = args.tasks.split(",")
    unknown = [name for name in names if name not in TASKS]
    if unknown:
        parser.error(f"no task {', '.join(unknown)}; there are {', '.join(TASKS)}")
    paths = [
        path
        for given in args.kernels
        for path in (sorted(given.glob("*.json")) if given.is_dir() else [given])
    ]
    devices = args.devices or list(range(torch.cuda.device_count()))
    for results in evaluate(paths, [TASKS[name] for name in names], devices, args.seed, args.repeats):
        write(results, args.out)
        print(report(results))


def _devices(text: str) -> list[int]:
    """'4-7' or '0,2' as device indices."""
    devices: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        devices += range(int(first), int(last or first) + 1)
    return devices


if __name__ == "__main__":
    main()
