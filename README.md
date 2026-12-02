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
| `AKLR_PLUGIN` | 插件总开关：`0` 全关；`1` 时看各插件自己的开关 | `1` |
| `AKLR_PLUGIN_AITER` | aiter 插件 | `1` |
