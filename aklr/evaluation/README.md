# AKLR 的 Evaluation

测 kernel 对不对、比 baseline 快多少。读入 Operator 和 kernel 文件，写出结果文件和报告。core 不 import 它。

## 1 使用

```bash
python -m aklr evaluate \
    --tasks static_check,correctness,cudagraph,torch_compile,performance \
    --kernels <kernel 文件或目录> \
    --devices 4,5,6,7 \
    --seed 0 \
    --repeats 3 \
    --out <目录>
```

| 参数 | 含义 | 默认 |
|---|---|---|
| `--tasks` | 跑哪些 task，按写的顺序跑 | 全部 |
| `--kernels` | kernel 文件，或目录（测目录下每一层的 `*.json`） | `aklr/plugins` 下所有 Operator 给本机架构的 kernel |
| `--devices` | 用哪几张卡 | 全部 |
| `--seed` | 种子 | 0 |
| `--repeats` | 用几个种子。每个种子给每条 workload 造一组输入；有范围的 workload，trace 上每个点各造一组 | 1（CI 用 3） |
| `--out` | 结果文件和报告写到哪个目录 | 必填 |

kernel 文件必须放在 Operator 目录的 `impls/<架构>/` 下，目录名里的架构要和文件里写的一致。Operator 从 Operator 目录的 `operator.py` 里找。

## 2 Task

### 2.1 已实现

| task | 测什么 | 必须通过 |
|---|---|---|
| static_check | 不运行 kernel，只看源码，不用 GPU。见 2.2 | 是 |
| correctness | kernel 的结果和 Reference 一致；入口函数里可以不传的参数，默认值和 Operator 的一样。baseline 也和 Reference 比，对不上会在报告里标出来；这时 kernel 不用比它快也算合格，见第 5 节 | 是 |
| cudagraph | 录一次 CUDA graph，换一组输入重放，每次结果都对 | 是 |
| torch_compile | 能被 torch.compile 编译，编译后结果也对 | 是 |
| performance | 比 baseline 快多少。只测不判 | 否 |

### 2.2 static_check 的规则

1. 源码能解析。
2. 入口是一个函数，参数的名字和顺序与 Operator 的输入一致。
3. 不 import AKLR 和引擎（aiter、sglang、vllm）。
4. 不影响整个进程：不用 `global` 和 `nonlocal`，不改 torch 的进程级设置和随机种子，不读写文件，不打印，不退出。

### 2.3 未实现

| task | 测什么 |
|---|---|
| deterministic | 同样的输入跑两次，结果一样 |
| memory_safety | 只写该写的输出：不越界，不改不该改的输入 |
| kernel 质量 | 怎么评估还没定 |

## 3 运行过程

1. 开跑前筛选 kernel。不是本机架构的，或者 kernel 和它的 Operator 写的 `requires` 本机不满足的，不测，并打印原因。一个都不剩就报错退出。多卡 Operator 的 kernel 需要的卡比 `--devices` 给的多，直接报错退出，什么都不测。只跑 static_check 时不筛选：所有架构的 kernel 都测，没有 GPU 也能跑。
2. task 按 `--tasks` 的顺序跑。一个 task 测完所有 kernel，下一个才开始。
3. 用 GPU 的 task 把单卡 Operator 的 kernel 分到各张卡上并行，每个 kernel 一个新进程。进程报错、退出，或 1 小时没跑完，这个 kernel 记为没通过。
4. 多卡 Operator（`DistOperator`）的 kernel 排在单卡的后面，一个一个跑：
   - 每条 workload 写了 `ranks`（几张卡一起算），就在 `--devices` 的前 `ranks` 张卡上各起一个进程，一起跑。
   - 这些进程由框架组成一个 torch.distributed 的进程组，一直用到进程结束。
   - 每个进程先调 Operator 的 Reference 和 Baseline 的 `setup()`，跑完调 `teardown()`。它们只搭自己另外要的东西，比如 Baseline 搭引擎的通信环境。
   - 测速时各卡先同步，再一起开始。
   - 每张卡都通过才算通过，耗时取最慢的那张卡。任何一个进程报错、退出，或 5 分钟没跑完，这些 workload 记为没通过。
5. 一个 kernel 在某个 task 上有任何一条 workload 没通过，后面的 task 不再测它。

## 4 输出

每个 kernel 两个文件，写在 `--out` 下，编号和 kernel 文件相同：

| 文件 | 内容 |
|---|---|
| `<编号>.report.txt` | 报告，同时打印到终端。每条 workload 一行：各 task 过没过、快多少、合不合格；没通过的原因写在下一行 |
| `<编号>.results.json` | 结果文件。里面记着 kernel 代码和 trace 文件的哈希 |

运行时读的不是 `--out` 下的这份，而是 Operator 目录下 `results/<架构>/` 里的那份，只有 CI 能写。代码的哈希变了，运行时不用这份结果；trace 的哈希变了，要重测。

## 5 合格

一条 workload 上能不能用某个 kernel，只由一个函数判断：`aklr/core/kernel/result.py` 的 `qualified`。条件是必须通过的 task 都通过，并且比 baseline 快 1.05 倍以上。运行时和 CI 都用它。

baseline 自己算错的 workload 上，不要求比它快：kernel 是对的就合格。同一次调用有几个合格的 kernel 时，运行时挑最快的。没测出时间的 workload 不合格。
