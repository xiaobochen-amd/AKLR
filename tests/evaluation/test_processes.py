# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The processes evaluation starts: one an item, or several together as one torch.distributed group."""

import time

import pytest
import torch
import torch.distributed as dist

from tests.evaluation.run_task import run_group
from tests.fake_op.dist_operator import AllSum

needs_gpus = pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")


def workload(ranks: int) -> dict:
    axes = {"m": {"fixed": 4}, "k": {"fixed": 8}, "ranks": {"fixed": ranks}}
    return {"operator": AllSum.name, "axes": axes, "inputs": {"x": {"tensor": {"dtype": "float32"}}}}


def place(_: None) -> tuple[int, int, int]:
    return dist.get_rank(), dist.get_world_size(), torch.cuda.current_device()


def all_sum(data: dict) -> tuple[list, list, list]:
    """This rank's x of the workload, a seed a rank, and what the baseline and the reference make of it."""
    AllSum.reference.setup()
    AllSum.baseline.setup()
    (inputs,) = AllSum.inputs_from_workload(AllSum.workload_from_json(data), seed=dist.get_rank())
    x = inputs["x"]
    return x.tolist(), AllSum.baseline().run(x).tolist(), AllSum.reference().run(x).tolist()


def raises_on_rank_1(_: None) -> None:
    if dist.get_rank() == 1:
        raise ValueError("no")
    time.sleep(60)  # the others wait, as for a rank that never calls


def sleeps(_: None) -> None:
    time.sleep(60)


def sleeps_but_for_none(seconds: int | None) -> None:
    time.sleep(seconds or 0)


@needs_gpus
@pytest.mark.parametrize("devices", [[0, 1], [3, 2, 1, 0]])
def test_processes_started_together_are_one_group_ranked_in_the_order_of_the_devices(devices):
    size = len(devices)
    assert run_group(place, None, devices) == [(rank, size, device) for rank, device in enumerate(devices)]


@needs_gpus
def test_each_rank_of_an_operator_several_gpus_compute_gets_the_answer_of_all():
    results = run_group(all_sum, workload(4), [0, 1, 2, 3])
    total = torch.tensor([x for x, _, _ in results]).sum(dim=0)
    assert results[0][0] != results[1][0]  # each rank its own x
    for _, baseline, reference in results:
        assert torch.allclose(torch.tensor(baseline), total)
        assert torch.allclose(torch.tensor(reference), total)


@needs_gpus
def test_a_workload_of_other_ranks_than_the_group_has_is_refused():
    failure = run_group(all_sum, workload(8), [0, 1])
    assert isinstance(failure, RuntimeError)
    assert "outside the workload" in str(failure)


@needs_gpus
def test_one_rank_raising_fails_them_all_without_waiting_for_the_others():
    start = time.monotonic()
    failure = run_group(raises_on_rank_1, None, [0, 1])
    assert isinstance(failure, RuntimeError)
    assert str(failure) == "rank 1: ValueError: no"
    assert time.monotonic() - start < 30


def test_a_process_not_done_in_time_is_killed_and_the_others_go_on():
    device = torch.cuda.current_device()
    stuck = run_group(sleeps_but_for_none, 60, [device], timeout=15, group=False)
    assert isinstance(stuck, TimeoutError)
    assert run_group(sleeps_but_for_none, None, [device], group=False) == [None]


@needs_gpus
def test_ranks_not_done_in_time_are_killed():
    failure = run_group(sleeps, None, [0, 1], timeout=5)
    assert isinstance(failure, TimeoutError)
    assert "ranks [0, 1]" in str(failure)
