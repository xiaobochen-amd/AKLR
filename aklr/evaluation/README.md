# evaluation

人不读 kernel，一张卷子对不对、快多少，全靠 evaluation 测出来。它只读算子模板和卷子，只写成绩和报告。core 不 import 它。

## 用法

```bash
python -m aklr evaluate \
    --tasks static_check,correctness,cudagraph,torch_compile,performance \
    --kernels <卷子文件或目录> \
    --seeds 0,1,2 \
    --devices 4-7 \
    --out <目录>
```

`--kernels` 不写，就测全部卷子。

## task

每项检查是一个 task，平级，按名字选，按写的顺序跑。

| task | 测什么 | 必须通过 |
|---|---|---|
| static_check | 不跑 kernel，只看卷子和源码：卷子写得对不对、入口参数和算子对得上、没有不许的写法（全局状态、改进程级设置、把 GPU 的数读回 CPU、打印、读写文件）、只 import 允许的库 | 是 |
| correctness | 和 Reference 比；baseline 也比一次，baseline 算错的地方，kernel 算对就接管 | 是 |
| cudagraph | 录一次图，换几组值重放，每次都对 | 是 |
| torch_compile | 能被 torch.compile 编译，结果也对 | 是 |
| performance | 和 baseline 比快多少，只测不判 | — |

下一阶段：deterministic、memory_safety、kernel 质量。

## 怎么跑

- 一张卷子一个进程，kernel 只编译一次，输入和正确答案各 task 共用。
- 必须通过的 task 挂了，在哪挂的就停在哪：static_check 没过或编译失败，这张卷子后面的 task 都不跑；某条 workload 算错了，只有这条 workload 后面的 task（比如 performance）不跑，别的 workload 照常跑。

## 输出

- 报告：给人和 agent 看，失败要写清原因。
- 成绩：一张卷子一个文件，和卷子同一个编号，比如卷子 `impl/3f9a2c1b.json`，成绩 `results/3f9a2c1b.results.json`，运行时读。只能由 CI 写，PR 不能改。

## 合格

kernel 能不能被用上（比如快得够不够），由同一段代码判断：运行时用它决定用不用这个 kernel，CI 用它决定 PR 能不能合入。

PR 能合入的条件：static_check、correctness、cudagraph、torch_compile 都通过，并且至少有一条 workload 能被用上。
