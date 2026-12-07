# evaluation

kernel 对不对、快多少，由 evaluation 测出来，不靠人读代码。它读算子模板和 kernel 文件，写出结果文件和报告。core 不 import 它。

## 用法

```bash
python -m aklr evaluate \
    --tasks static_check,correctness,cudagraph,torch_compile,performance \
    --kernels <kernel 文件或目录> \
    --devices 4,5,6,7 \
    --seed 0 \
    --repeats 3 \
    --out <目录>
```

| 参数 | 意思 |
|---|---|
| `--tasks` | 跑哪些 task，按写的顺序跑，默认全部 |
| `--kernels` | kernel 文件，或目录（测目录下每一层的 `*.json`）；不写就测 `aklr/plugins` 下所有算子给本机架构的 kernel（`impls/<本机架构>/*.json`）。kernel 文件必须在算子目录的 `impls/<架构>/` 下，架构和文件里写的一样；算子从算子目录的 `operator.py` 里找 |
| `--devices` | 用哪几张卡，默认全部 |
| `--seed` | 种子，默认 0 |
| `--repeats` | 几个种子，默认 1，CI 用 3。每个种子给每条 workload 造一组输入；有范围的 workload，trace 上每个点各造一组 |
| `--out` | 结果文件和报告写到哪，必填 |

## task

| task | 测什么 | 必须通过 |
|---|---|---|
| static_check | 不运行 kernel，只看源码：能解析；入口是一个函数，参数正好是算子的输入（名字和顺序）；不 import AKLR 和引擎（aiter、sglang、vllm）；不影响整个进程（不用 `global`，不改 torch 的进程级设置和随机种子，不读写文件、不打印、不退出）。不用 GPU | 是 |
| correctness | 和 Reference 比。baseline 也和 Reference 比，对不上就在报告里标出来让人查，不影响 kernel 合不合格 | 是 |
| cudagraph | 录一次 CUDA graph，换一组输入重放，每次都对 | 是 |
| torch_compile | 能被 torch.compile 编译，编译后结果也对 | 是 |
| performance | 和 baseline 比快多少，只测不判 | 否 |

还没做的：

| task | 测什么 |
|---|---|
| deterministic | 同样的输入跑两次，结果一样 |
| memory_safety | 只写该写的输出：不越界，不改不该改的输入 |
| kernel 质量 | 怎么评估还没定 |

## 怎么跑

- 开跑前先查：`--kernels` 给的 kernel 不是本机架构的，或者 kernel 和它的算子写的 `requires` 本机装的库不满足，这个 kernel 就不测，打印原因；一个都不剩就报错退出。只跑 static_check 时不查，所有架构的 kernel 都测，没有 GPU 也行。
- task 按 `--tasks` 的顺序一个接一个跑：一个 task 测完所有 kernel，下一个才开始。
- 用 GPU 的 task 把 kernel 分到各张卡上并行，每个 kernel 一个新进程；报错或进程退出，记为这个 kernel 没通过。现在只支持单卡算子。
- 一个 kernel 在必须通过的 task 上有任何一条 workload 没通过，后面的 task 不再测它。

## 输出

每个 kernel 两个文件，写在 `--out` 下，编号和 kernel 文件相同：

- `<编号>.report.txt`：报告，同时打印出来。每条 workload 一行：各 task 过没过、快多少、合不合格；没通过的原因写在下面。
- `<编号>.results.json`：结果文件。运行时读的是算子目录下 `results/<架构>/` 里的那份，只有 CI 能写。里面记着 kernel 代码和 trace 文件的哈希：代码变了，运行时不用这份结果；trace 变了，要重测。

## 合格

一条 workload 上能不能用某个 kernel，只由一个函数判断（`aklr/core/kernel/result.py` 的 `qualified`）：必须通过的 task 都通过，并且比 baseline 快 1.05 倍以上。运行时和 CI 都用它。
