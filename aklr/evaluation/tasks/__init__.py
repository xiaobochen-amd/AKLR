# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.evaluation.task import Task
from aklr.evaluation.tasks.correctness import CorrectnessTask
from aklr.evaluation.tasks.performance import PerformanceTask

TASKS: dict[str, Task] = {task.name: task for task in (CorrectnessTask(), PerformanceTask())}
