# sglang 插件

把 AKLR 的 kernel 接进 sglang。

## 现状

- 已做好：sglang 调到的 aiter 函数（比如 fp8 的 gemm）由 AKLR 接；sglang 自己的 kernel 函数可以接（见 [kernels](#kernels)），已有一个 Op 和它的一个 kernel。
- 只有方案：mono-kernel。
- 还没设计：层。
- 验过的环境：sglang v1.0.0，MI355X，GLM-5.3。

## 入口和开关

sglang 启动时，在每个进程里调 `aklr.plugins.sglang:register`（入口点 `sglang.srt.plugins`）。它做两件事：

1. 打开 AKLR 的 aiter 插件。
2. 安装 `kernels/` 下登记的钩子。

| 环境变量 | 设成 0 时 |
|---|---|
| `AKLR_PLUGIN` | AKLR 什么都不接 |
| `AKLR_PLUGIN_AITER` | 不接 aiter 的函数 |
| `AKLR_PLUGIN_SGLANG` | 不接 sglang 自己的函数 |

## 目录

```text
aklr/plugins/sglang/
├── __init__.py       register
├── kernels/          接 sglang.kernels.ops 下的函数
├── mono_kernels/     （计划）接 sglang 给 mono-kernel 留的入口
├── layers/           （计划）接 sglang.srt.layers 下各模型共用的层
├── models/           （计划）接 sglang.srt.models 下某个模型自己的层
└── speculative/      （计划）接 sglang.srt.speculative 下投机解码的部分
```

放在哪个目录，就只能接 sglang 对应的那一块。Op 不知道 sglang，接到哪里由插件决定。

## kernels

把 `sglang.kernels.ops` 下的一个函数换成 AKLR 的 kernel。

### Op 和函数的关系

Op 就是这个函数：Op 的输入是函数的参数，baseline 是调这个函数。所以 sglang 传什么参数，就原样交给 Op，中间没有转换。

### 一次调用怎么走

1. sglang 启动时调 `register`，`register` 调 `kernels.install()`。
2. `install()` 读 `kernels/` 下每个子目录的 `operator.py`，收集里面登记的钩子，留下版本对得上的，逐条核对，然后交给 sglang 的 `HookRegistry`。
3. sglang 把这些函数包一层。
4. 之后 sglang 每次调这个函数：AKLR 有合适的 kernel 就跑 kernel，没有就跑 sglang 原来的函数。

选 kernel 用的是 core 的 `api`，和 aiter 插件用的是同一套。core 不知道 sglang。

### 加一个 Op

1. 在 `kernels/` 下建一个目录，文件和 aiter 的 Op 一样：`operator.py`、`reference.py`、`baseline.py`、`initializer.py`、`workloads/`、`impls/`、`results/`。
2. 在 `operator.py` 里，Op 的类上面写装饰器：

```python
@sgl_kernel_hook(
    target="sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    version="==1.0.0",
)
class SparseMlaFwd(Operator):
    ...
```

- `target`：sglang 函数的完整路径。
- `version`：这个路径在哪些 sglang 版本里是这个函数。

别的文件不用改。装饰器只做登记，不改 Op 这个类。

### 规则

- 只能接 `sglang.kernels.ops` 下的函数，名字以下划线开头的不行。
- Op 的输入和函数的参数必须一样：名字、顺序；可以不传的参数，不传时取的值。
- `version` 和 Op 的 `requires` 都和装的 sglang 对得上才接。有一个对不上就不接，记一条日志。
- 一个函数只能有一个 Op 接。
- sglang 把函数挪了位置、函数本身没变时，在同一个 Op 上写两个装饰器，各带各的 `version`。
- 没有 `operator.py` 的子目录不读。

### 写错了会怎样

下面几种情况 `install()` 会报错，一个钩子都不装：

- `target` 找不到，或者不符合第一条规则。
- Op 的输入和函数的参数不一样。
- 两个 Op 接了同一个函数。

sglang 不会因此停下来：它把错误记在自己的启动日志里，继续启动。结果是 sglang 自己的函数都没被接，aiter 的函数照常由 AKLR 接。

`tests/plugins/test_sglang_kernels.py` 里有一个测试把真实登记的钩子装一遍，写错了测试会失败。

### 已有的 Op

`sparse_mla/`：接 `triton_sparse_mla_fwd`，sglang 自己的稀疏注意力函数。GLM-5.3 的注意力用 `triton` 后端时，prefill 和 MTP 验证 token 的那一步会调它。

- 只接在 MI355X 上录到的那种调用：q 和 KV 都是 fp8，KV 每行 576 个数、没有 scale。别的调用照旧跑 sglang 的函数。
- 有一个 kernel，`impls/gfx950/412b62b0.json`，是 main 上 8 头的那个，入口改成了这个函数的参数。KV cache 一层在 2 GB 以内时用它，比 sglang 自己的快 1.5 到 1.9 倍；超过 2 GB 的照旧跑 sglang 的函数，因为这个 kernel 在那里比 sglang 自己的慢。
- 在 MI355X 上起 GLM-5.3 验过（2026-12-08）：服务里跑的是这个 kernel，TPOT 降 2% 到 3%，GSM8K 准确率看不出差别。
- `workloads/` 里只有 MTP 验证那一步的（4 到 36 行），prefill 的还没有。
- MI300X 上没录过。
- 每个请求只有一行的那种 decode step 走的是另一个函数 `triton_sparse_mla_decode_splitk`，还没接。

### main 上可以搬过来的

main 上能归到 kernels 的大约有 10 个：一半本来就接在 `sglang.kernels.ops` 的函数上，另一半接高了一层，挪下来就行。

## mono-kernel

方案，还没实现。

换的是模型的一整步。sglang 有正式入口，开关是 `--enable-amd-monokernel`：

- 插件登记一个规格（`MonoSpec`）。
- sglang 启动时拿它核对配置，不满足就列出原因、不启动。
- 模型建好后 sglang 调它的 `build`，然后把 decode 和 target_verify 两种 step 交给它。别的 step、它没覆盖到的 batch 大小，跑 sglang 原来的。

规则：只用这个入口，不给 sglang 和 aiter 的别的函数打补丁，不改环境变量。

main 上有两个模型的：

- GLM-5.3 的基本只用了正式入口，可以当样板。它另打了两处补丁，因为正式入口不管草稿模型的 step；这个到时再定。
- DeepSeek-V4.1 的在入口之外又打了大约 14 处补丁，不照搬。

## 层

还没设计，下面是现在知道的。

换的是某个模型某一层的 `forward`，比如 GLM-5.3 的 MoE 层：路由、top-k、专家合成一个 Op。

和 kernels 不一样的地方：权重和配置在层对象上，所以插件要多做两件事，判断这次调用能不能接，从层对象上取出 Op 的输入。

还没定的：main 上有 11 个只换了一层中间的一段，前后还是 sglang 的代码，由插件照着 sglang 的顺序去调。照搬的话，插件里等于抄了一遍 sglang 的流程；要求整层换掉的话，这些 kernel 都要重写。

## 不接的

下面这些不是换 kernel，新的插件不接。main 上有 20 个：

- 改 sglang 的流程或设置的，比如替用户打开 sglang 默认关着的开关。
- 一个 Op 拆在几个钩子上，钩子之间传状态的。
- 接在构造函数、录 CUDA graph 的函数上的。
- 绕过 Op 直接启动 kernel 的。
