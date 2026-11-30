# evaluation

人不读 kernel，一张卷子对不对、快多少，全靠 evaluation 测出来。它只读算子模板和卷子，只写成绩和报告。core 不 import 它。

## 用法

```bash
python -m aklr evaluate \
    --tasks static_check,correctness,cudagraph,torch_compile,performance \
    --kernels <卷子文件或目录> \
    --seed 0 --repeats 3 \
    --devices 4-7 \
    --out <目录>
```

`--kernels` 不写，就测全部卷子。`--repeats` 是每条 workload 造几组数据来测，默认 1，CI 上建议 3。

## task

每项检查是一个 task，平级，按名字选，按写的顺序跑。

| task | 测什么 | 必须通过 |
|---|---|---|
| static_check | 不跑 kernel，只看卷子和源码：卷子写得对不对、入口参数和算子对得上、没有不许的写法（全局状态、改进程级设置、把 GPU 的数读回 CPU、打印、读写文件）、只 import 允许的库 | 是 |
| correctness | 和 Reference 比；baseline 也比一次，对不上说明哪里有问题（可能是 Reference 写错了），这条 workload 先关闭、报出来查 | 是 |
| cudagraph | 录一次图，换几组值重放，每次都对 | 是 |
| torch_compile | 能被 torch.compile 编译，结果也对 | 是 |
| performance | 和 baseline 比快多少，只测不判 | — |

下一阶段：deterministic、memory_safety、kernel 质量。

## 怎么跑

- task 之间串行：一个 task 把所有卷子测完，下一个才开始。
- task 内部怎么并行，由 task 自己定：static_check 在 CPU 上查；用卡的 task 把卷子分到各张卡上，单卡的并行、多卡的串行。给的卡不够某个多卡算子用，开始前就报错退出。
- 必须通过的 task 挂了，整张卷子停下：卷子里只要有一条 workload 没过，后面的 task 都不再测它。跳过哪些卷子由框架决定，task 只管自己的检查。

## 代码

- `runner.py`：按顺序跑各个 task，挂了的卷子不再往下，最后写出成绩和报告。按名字找算子也在这里：扫 `aklr/plugins` 下的 `operator.py` 建表。
- `task.py`：task 的基类。一个 task 拿到这次要测的卷子和卡，交出每条 workload 的结果。
- `tasks/`：一个 task 一个文件，只管一件事。
- `parallel.py`：task 用来分卡的工具，一份活一个新进程，卡有几张就同时跑几份；报错或进程死掉都变成那份活的失败。现在只有单卡的，多卡的以后加。
- `report.py`：写成绩文件和报告。

## 输出

- 报告：给人和 agent 看，失败要写清原因。
- 成绩：一张卷子一个文件，和卷子同一个编号，比如卷子 `impl/3f9a2c1b.json`，成绩 `results/3f9a2c1b.results.json`，运行时读。只能由 CI 写，PR 不能改。

## 合格

kernel 能不能被用上，由同一段代码判断：必须通过的 task 都过了、baseline 也是对的、快 1.05 倍以上。运行时用它决定用不用这个 kernel，CI 用它决定 PR 能不能合入。

PR 能合入的条件：static_check、correctness、cudagraph、torch_compile 都通过，并且至少有一条 workload 能被用上。
