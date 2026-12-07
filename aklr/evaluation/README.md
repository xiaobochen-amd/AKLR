# evaluation

kernel 对不对、快多少，由 evaluation 测出来，不靠人读代码。它读算子模板和 kernel 文件，写出结果文件和报告。core 不 import 它。

## 用法

```bash
python -m aklr evaluate \
    --tasks correctness,cudagraph,torch_compile,performance \
    --kernels <kernel 文件或目录> \
    --devices 4,5,6,7 \
    --seed 0 \
    --repeats 3 \
    --out <目录>
```

| 参数 | 意思 |
|---|---|
| `--tasks` | 跑哪些 task，按写的顺序跑 |
| `--kernels` | kernel 文件，或目录（测目录下所有 `*.json`）；不写就测 `aklr/plugins` 下所有算子的 `impls/*.json` |
| `--devices` | 用哪几张卡，默认全部 |
| `--seed` | 种子，默认 0 |
| `--repeats` | 几个种子，默认 1，CI 用 3。每个种子给每条 workload 造一组或几组输入；有范围的 workload，trace 上每个点各造一组 |
| `--out` | 结果文件和报告写到哪 |

## task

### P0

| task | 测什么 | 必须通过 | 已实现 |
|---|---|---|---|
| static_check | 不运行 kernel，只看 kernel 文件和源码：格式对不对、入口参数和算子对得上、没有不许的写法（全局状态、改进程级设置、把 GPU 的数读回 CPU、打印、读写文件、调用自己要替换的那个引擎函数）、只 import 允许的库 | 是 | 否 |
| correctness | 和 Reference 比。baseline 也和 Reference 比，对不上就记下来、报出来查（可能是 Reference 写错了，也可能是引擎不准），不影响 kernel 合不合格 | 是 | 是 |
| cudagraph | 录一次 CUDA graph，换一组输入重放，每次都对 | 是 | 是 |
| torch_compile | 能被 torch.compile 编译，编译后结果也对 | 是 | 是 |
| performance | 和 baseline 比快多少，只测不判 | 否 | 是 |

### P1

| task | 测什么 | 必须通过 |
|---|---|---|
| deterministic | 同样的输入跑两次，结果一样 | 否，只记录 |
| memory_safety | 只写该写的输出：不越界（输出两边放哨兵字节，跑完看有没有被改），不改不该改的输入 | 待定 |
| kernel 质量 | 一个角度一个 task；怎么评估还没定 | 否，只记录 |

## 怎么跑

- 开跑前先查：kernel 写的架构和本机不一样，或者 kernel 和它的算子写的 `requires` 本机装的库不满足，这个 kernel 就不测，打印原因；一个都不剩就报错退出。
- task 按 `--tasks` 的顺序一个接一个跑：一个 task 测完所有 kernel，下一个才开始。
- 每个 task 自己决定怎么并行：static_check 在 CPU 上逐个查；用 GPU 的 task 把 kernel 分到各张卡上，单卡算子并行，多卡算子逐个跑。卡数不够某个多卡算子时，开始前报错退出。
- 一个 kernel 在必须通过的 task 上有任何一条 workload 没通过，后面的 task 不再测它。

## 代码

- `runner.py`：去掉架构、版本对不上的 kernel，算 trace 文件的哈希，按顺序跑 task，去掉没通过的 kernel，写出结果和报告。算子到 kernel 文件旁边找：kernel 文件在算子目录的 `impls/` 下，算子就是这个目录的 `operator.py` 里名字对得上的那个。
- `task.py`：task 的基类：拿到要测的 kernel、它们的算子、卡、种子，交出每条 workload 的结果。
- `tasks/`：每个 task 一个文件。
- `parallel.py`：把任务分到各张卡上，每个任务一个新进程；报错或进程退出都记为失败。现在只支持单卡。
- `report.py`：写结果文件和报告。

## 输出

- 报告：每条 workload 过没过、快多少、没通过的原因。
- 结果文件：每个 kernel 一个，编号和 kernel 文件相同：`impls/3f9a2c1b.json` 的结果是 `results/3f9a2c1b.results.json`。运行时读它；只有 CI 能写，PR 不能改。里面记着 kernel 代码和 trace 文件的哈希：代码变了，运行时不用这份结果；trace 变了，要重测。

## 合格

一条 workload 上能不能用某个 kernel，只由一个函数判断（`aklr/core/kernel/result.py` 的 `qualified`）：必须通过的 task 都通过、比 baseline 快 1.05 倍以上。baseline 对不对不算在内：对不上的报出来查，kernel 照样按 Reference 判。运行时和 CI 都用它。

PR 能合入的条件：必须通过的 task 都通过，并且至少一条 workload 合格。
