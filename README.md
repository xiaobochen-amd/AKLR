# 用法

```bash
git clone https://github.com/AMD-AGI/AKLR.git
cd AKLR
pip3 install -e .
```

装好以后，sglang、vLLM 原来怎么启动，现在还怎么启动，AKLR 会自动接上。

现在要先手动装 aiter 0.1.30：AKLR 通过 aiter 的插件接口接管 aiter 的算子，这个接口 0.1.30 才有，sglang、vLLM 镜像里带的 aiter 还更旧。

```bash
pip3 install git+https://github.com/ROCm/aiter.git@v0.1.30
```

设了 sglang、vLLM 的插件白名单（`SGLANG_PLUGINS`、`VLLM_PLUGINS`）的，要把 `aklr` 加进去。

# 重点模型

| 模型 | HF 名字 |
|---|---|
| GLM-5.2 | `zai-org/GLM-5.2` |
| GLM-5.3 | `zai-org/GLM-5.3` |
| DeepSeek-V4 Flash | `deepseek-ai/DeepSeek-V4-Flash` |
| DeepSeek-V4.1 Flash | `deepseek-ai/DeepSeek-V4.1-Flash` |
| Kimi-K3 | `moonshotai/Kimi-K3` |
| Kimi-K3.1 | `moonshotai/Kimi-K3.1-Pro` |
| Muse | `meta-models/Muse-Spark-Open-816B-A42B` |
| MiniMax-M3 | `MiniMaxAI/MiniMax-M3` |

# 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `AKLR_KERNEL_CACHE_DIR` | kernel 的缓存目录 | `~/.cache/aklr/kernels` |
| `AKLR_LOG_LEVEL` | 日志级别，比如 `INFO` | `WARNING` |
| `AKLR_PLUGIN` | 插件总开关：`0` 全关；`1` 时看各插件自己的开关 | `1` |
| `AKLR_PLUGIN_AITER` | aiter 插件 | `1` |
| `AKLR_PLUGIN_SGLANG` | sglang 插件里接 sglang 自己函数的部分 | `1` |
| `AKLR_PLUGIN_VLLM` | vLLM 插件里接 vLLM 自己的类和模型的部分 | `1` |

# Tests / CICD

方案，还没实现。

## tests

- 测 core 和 evaluation 的功能是否正常。
- 用假 kernel 测：有对的，也有故意写错的，看框架选得对不对、判得对不对。
- 在一张 GPU 上跑，镜像是 `stack.json` 的 `aiter_image`。
- 不测真实的算子和 kernel：它们由 eval（`python -m aklr evaluate`）测。
- 插件先不测。

## CICD

PR 上按顺序跑，前一步过了才跑后一步：lint → 静态检查 → tests → eval（aiter、sglang、vllm 三个任务并行）。

| 什么时候 | 跑什么 |
|---|---|
| 每个 PR | lint；静态检查；tests |
| PR 打 `ci:eval` | eval：测 kernel |
| PR 打 `ci:e2e` | 待定 |
| 合入后 | eval，CI 把成绩写回 |
| 定时 | e2e：跑全部重点模型 |
| 定时 | 巡检：抽查、批量测试、清理 |

**eval**

- 只测没有成绩或成绩过期的 kernel。
- 成绩过期：
  - kernel 的代码、trace、算子模板变了：用到它们的 kernel 过期。
  - `aklr/core`、`aklr/evaluation`、`stack.json` 变了：全部过期。
- 三个任务，镜像和 aiter 的版本取自 `stack.json`：

| 任务 | 镜像 | aiter | 测哪些 kernel（查对错、测速） |
|---|---|---|---|
| aiter | `aiter_image` | `stack.json` 指定的（0.1.30） | `aklr/plugins/aiter` |
| sglang | `sglang_image` | 镜像自带的 | `aklr/plugins/sglang`、`aklr/plugins/aiter` |
| vllm | `vllm_image` | 镜像自带的 | `aklr/plugins/vllm`、`aklr/plugins/aiter` |

- `aklr/plugins/aiter` 的 kernel 在三个镜像里各有一份成绩，怎么存待定。
- 成绩只由 CI 写，PR 里不能改。

**e2e**

- 接进 sglang、vLLM 跑真实模型，开、关 AKLR 各跑一次，比速度和精度。
- 定时：跑全部重点模型，跟踪整体性能。
- `ci:e2e`：待定。
