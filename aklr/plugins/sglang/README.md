# AKLR 的 SGLang plugin

让 SGLang 用 AKLR 的 kernel 代替它自己的实现。不改 SGLang 的代码，SGLang 的启动方式也不变。

## 1 使用

装好 AKLR（见仓库根目录的 README），SGLang 照常启动。SGLang 启动时会自己加载这个 plugin。

如果设了 SGLang 的 plugin 白名单，把 `aklr` 加进去：

```bash
SGLANG_PLUGINS=aklr sglang serve ...
```

确认生效：加 `AKLR_LOG_LEVEL=INFO` 启动，日志里会写出接管了什么。例如：

```
sglang.triton_sparse_mla_fwd@1 serves sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd
aklr.plugins.sglang.layers.activation.layer:AklrSiluAndMul serves sglang.srt.layers.activation.SiluAndMul
aklr.plugins.sglang.models.glm53.model:GlmMoeDsaForCausalLM serves GlmMoeDsaForCausalLM
aklr.plugins.sglang.monokernels.glm53.spec:SPEC serves the steps of GlmMoeDsaForCausalLM
```

没有接管的也会写出原因，比如 SGLang 的版本不符。

开关：

| 环境变量 | 作用 | 默认 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 0：关闭整个 AKLR | 1 |
| `AKLR_PLUGIN_SGLANG` | 设为 0：关闭 `kernels/`、`layers/`、`models/` 和 `monokernels/`。aiter 的函数仍由 aiter plugin 接管 | 1 |
| `AKLR_PLUGIN_SGLANG_MONO_CHECK` | 设为 1：打开 `monokernels/` 的对照开关，开发时用，见 [monokernels/README.md](monokernels/README.md) 第 7 节 | 0 |
| `AKLR_LOG_LEVEL` | 设为 `INFO`：日志里写出接管了什么、没接管的原因 | `WARNING` |

## 2 四种接管方式

| 目录 | 接管什么 | 什么时候生效 | 文档 |
|---|---|---|---|
| `kernels/` | SGLang 的一个 kernel 函数（`sglang.kernels.ops` 下的） | 装好就生效 | [kernels/README.md](kernels/README.md) |
| `layers/` | 各模型共用的一个层的类（`sglang.srt.layers` 下的）：SGLang 建这个类时，建的是我们的子类 | 装好就生效 | 第 6 节 |
| `models/` | 一个模型的模型类：SGLang 按架构名建模型时，建的是我们的类。模型里的块可以换成我们的 | 装好就生效 | 第 5 节 |
| `monokernels/` | 一个模型的整步推理 | 启动 SGLang 时加 `--enable-amd-monokernel` | [monokernels/README.md](monokernels/README.md) |

`layers/` 和 `models/` 都是把 SGLang 的类换成我们的，分工不同：

- `layers/`：各模型共用的类。换的是这个类本身，所有用到它的模型都生效。
- `models/`：一个模型自己的东西。按架构名换模型类，只影响这一个模型。一个模型一份代码，可以只为它做到最好；两个模型各接各的，互不相干。

要加新的 kernel，先看它属于哪一种，再看对应的文档。能接什么、接了什么，见 [PLUGIN_LIST.md](PLUGIN_LIST.md)。

SGLang 调用的 aiter 函数不在这里，由 AKLR 的 aiter plugin 接管（`aklr/plugins/aiter`）。这个 plugin 加载时会一并启用它。

## 3 原则

几种方式都要遵守。各自的规则写在各自的文档里。

1. Operator 只描述计算。它接管 SGLang 的哪段代码，在 Operator 之外声明。
2. 接管的对象必须是 SGLang 中一个完整的、有名字的单位，并且整个接管。
3. 不允许：
   - 修改 SGLang 的流程或配置。
   - 把一个 Operator 拆到多个钩子上，在钩子之间传递状态。
   - 挂在构造函数或录制 CUDA graph 的函数上。
   - 绕过 Operator 直接调用 kernel。
4. 例外只有一处：`monokernels/` 在建 mono kernel 时把 SGLang 的 logits processor 的 `_get_logits` 换成自己的。SGLang 在 logits processor 内部算 logits，没有参数能把算好的交进去。见 [monokernels/README.md](monokernels/README.md)。

## 4 工作方式

SGLang 启动时，通过入口点 `sglang.srt.plugins` 在每个进程里调用 `aklr.plugins.sglang:register`。它做五件事：启用 aiter plugin，安装 `kernels/` 的钩子，登记 `layers/` 的子类，登记 `models/` 的模型类，登记 `monokernels/` 的模型。

## 5 `models/`

做法和 vLLM plugin 的 `models/` 一样（[../vllm/README.md](../vllm/README.md) 第 4 节）：一个模型一个目录，目录里是我们自己的模型类，模型里的块（比如 MoE）可以换成我们的类，块的计算由 Operator 接管。

### 5.1 目录

```
models/glm53/
├── model.py              模型类、里面的模型、解码层
└── layers/
    └── moe/              MoE 这一块
        ├── layer.py      MoE 类
        ├── operator.py   它的 Operator，和 baseline.py、reference.py、initializer.py
        ├── workloads/、traces/
        └── impls/、results/
```

### 5.2 模型类

```python
@sgl_model(architecture="GlmMoeDsaForCausalLM", version="==1.0.0")
class GlmMoeDsaForCausalLM(glm4_moe.GlmMoeDsaForCausalLM):
    ...


EntryClass = GlmMoeDsaForCausalLM
```

- `@sgl_model` 声明这个类替哪个架构、为哪个版本的 SGLang 写的，写法和 vLLM plugin 的 `@vllm_model` 一样。SGLang 的版本不符时，这个类不登记，日志里写原因。
- `EntryClass` 是 SGLang 自己的约定，它的注册表靠这个找到类，并且把类名当架构名。所以模型类要和架构同名。
- plugin 加载时用 SGLang 的 `ModelRegistry.register(目录, overwrite=True)` 登记。登记前检查，不通过就报错、SGLang 不启动：类必须继承 SGLang 给这个架构的类；一个架构只能有一个声明；别的 plugin 已经登记了这个架构时，要用户用 `SGLANG_PLUGINS` 选一个。

写模型类时要知道：

1. SGLang 的 `DeepseekV2ForCausalLM`、`DeepseekV2Model`、`DeepseekV2DecoderLayer` 在构造函数里写死了下一层的类名，没有替换的入口。`model.py` 里这三个类的构造函数是照 SGLang 1.0.0 抄的，只改了要换的类。SGLang 换版本后要对着新版本重抄。`tests/plugins/sglang/test_models.py` 逐句对比抄的和原来的，只允许列出来的几处不同。
2. 里面的模型和解码层也和 SGLang 的类同名（`DeepseekV2Model`、`DeepseekV2DecoderLayer`）：SGLang 有几处按类名办事，比如 two batch overlap 按解码层的类名选做法。
3. `model.py` 不管 SGLang 是什么版本都会被导入。新版本里它导入的 SGLang 模块挪了地方，启动会报错，可以先用 `AKLR_PLUGIN_SGLANG=0` 关掉。

### 5.3 模型里的块

`model.py` 的 `MOES` 列出我们的 MoE 类。每个类的 `config_disable_reasons` 给出它不支持这个模型或这台机器的原因。第一个没有原因的被用上；都有原因就用 SGLang 的 MoE，原因写进日志。

`AklrGlm53MoEFp8`（`layers/moe/layer.py`）继承 SGLang 的 `DeepseekV2MoE`，用在 FP8 权重、GPU 的 FP8 是 e4m3fnuz（MI300X）的时候。它的 `forward`：

| 这次调用 | 谁算 |
|---|---|
| 解码层的调用（只给 `hidden_states`），有合格的 kernel | kernel |
| 解码层的调用，没有合格的 kernel | SGLang 的 `forward` |
| 带别的参数的调用、0 行、要给填充行打掩码的 step、分段录的 CUDA graph 里的调用 | SGLang 的 `forward`，日志里写一次原因 |
| 层的建法和 Operator 描述的不一样的 server（TP 不是 8、开了 EP、共享专家没有并进路由专家、不是 aiter 的 fused MoE 等） | 每次调用都是 SGLang 的 `forward`，日志里写原因 |

### 5.4 MoE 的 Operator

`sglang.glm53_moe_fp8@1` 描述一张卡上一次 MoE 的计算：gate 打分、选专家，到各专家输出的加权和。输入是 `hidden_states` 和层上存的权重（gate 的权重和 bias、专家的 FP8 权重和 scale）、`top_k`、`routed_scaling_factor`。

- Baseline：按 SGLang `forward_normal` 的顺序调它自己的四步（router GEMM、分组 top-k、补上共享专家、aiter 的 `fused_moe`）。没有建真的层：SGLang 建层要读 server 的运行时设置。
- Reference：同样的数学用 torch 写一遍。SGLang 的 router GEMM 输出 bf16，所以 logits 先舍入到 bf16。
- 正确性的标准：kernel 和 Reference 比，SNR 不低于 25 dB，即 `aklr/core/operator/criteria.py` 的 `FP8_E4M3_SNR`。
- workload：decode 是 CUDA graph 的 7 个大小（1、2、4、8、12、16、20 行），prefill 是 1 到 32768 行，分成 12 段。行数是从 MI300X 上的服务里录的。

评测：

```bash
python -m aklr evaluate --kernels aklr/plugins/sglang/models/glm53/layers/moe/impls/gfx942/<编号>.json \
    --devices 0 --repeats 3 --out <目录>
```

## 6 `layers/`

各模型共用的层，即 `sglang.srt.layers` 下的类。做法和 vLLM plugin 的 `custom_ops/` 一样（[../vllm/README.md](../vllm/README.md)）：我们写一个子类，SGLang 建这个类的地方，建出来的都是我们的子类。

### 6.1 目录

SGLang 的一个文件对应这里的一个目录，名字相同。这个文件里的类共用这个目录：

```
layers/activation/    对应 sglang/srt/layers/activation.py
├── layer.py          我们的子类，一个类一个
├── operator.py       它们的 Operator，和 baseline.py、reference.py、initializer.py
├── workloads/、traces/
└── impls/、results/
```

现在里面只有 `SiluAndMul`。

### 6.2 子类

```python
@sgl_layer(target="sglang.srt.layers.activation.SiluAndMul", version="==1.0.0")
class AklrSiluAndMul(SiluAndMul):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.SiluAndMul, fallback=super().forward_cuda)

    def forward_cuda(self, x):
        return self._dispatch(x)
```

- `@sgl_layer` 声明这个子类换哪个类、为哪个版本的 SGLang 写的。SGLang 的版本不符时不换，日志里写原因。
- 子类只重写 Operator 接管的方法，其余都是 SGLang 的。可以重写下划线开头的内部方法。
- 重写哪个方法，由这个算子自己定。原则：SGLang 在 AMD 上默认跑哪个实现，就换哪个，评测的 Baseline 就是它。`SiluAndMul` 默认跑的是 `forward_cuda`，所以重写它。
- `__init__` 只用来建子类自己的东西（比如 dispatcher），参数原样交给 SGLang 的构造函数。
- 调 SGLang 原来的方法用 `super()`，不要写 `SiluAndMul.forward_cuda`：换上之后，这个文件里 `SiluAndMul` 这个名字指的也是我们的子类。

plugin 加载时用 SGLang 的 `HookRegistry`（`HookType.REPLACE`）登记。登记前检查，不通过就报错、SGLang 不启动：

1. 目标是 `sglang.srt.layers` 下的公开类，写成定义它的模块加类名。
2. 子类只继承目标类，中间不隔别的类。
3. 子类里定义的每个方法（`__init__` 除外），目标类都有，参数一样。至少有一个。
4. 子类里和目标类同名的只能是方法。比如不能写 `priority = ...`：它决定 SGLang 的 `forward` 按什么顺序选实现。子类自己新起的名字（比如常量）可以有。
5. 一个目标只能有一个声明。

写子类时要知道：

1. `BaseFusedOp` 的 `forward` 负责按 backend 选实现，SGLang 的源码里写着不要重写它：重写了，SGLang 的 backend 开关就不起作用。框架不拦，要重写它得有理由。
2. 换的只是目标类本身。SGLang 里已经继承了它的类还是 SGLang 的，比如继承 `SiluAndMul` 的 `BeamSiluAndMul`。要接就另外声明。
3. `BaseFusedOp` 的 `forward` 按 server 的设置选一个 `forward_<...>`。选中的不是子类重写的那个时，跑的是 SGLang 的。比如 `SiluAndMul`：设了 `SGLANG_OPT_USE_AITER_SILU_MUL` 时选 `forward_aiter`，`torch.compile` 时选 `forward_native`。
4. `layer.py` 不管 SGLang 是什么版本都会被导入。新版本里它导入的 SGLang 模块挪了地方，启动会报错，可以先用 `AKLR_PLUGIN_SGLANG=0` 关掉。

### 6.3 `SiluAndMul` 的 Operator

`sglang.silu_and_mul@1`：`out = silu(x[:, :d]) * x[:, d:]`，`d` 是 `x` 列数的一半。输入是 `forward_cuda` 的参数 `x`，bf16，一行一个 token。

- Baseline：SGLang 的 `SiluAndMul.forward_cuda`（`sgl_kernel` 的 `silu_and_mul`），即 AMD GPU 上 `forward` 默认选中的那个。
- Reference：用 float32 算，只舍入一次到 bf16。
- 正确性的标准：kernel 和 Reference 比，每个元素的误差在 `aklr/core/operator/criteria.py` 的 `BF16_TOLERANCE` 之内。
- workload：GLM-5.3 前 3 层（dense MLP）在 TP 8 的一张卡上，`x` 是 3072 列。行数和同一个服务的 MoE 一样：decode 是 CUDA graph 的 7 个大小，prefill 是 1 到 32768 行，分成 12 段。

评测：

```bash
python -m aklr evaluate --kernels aklr/plugins/sglang/layers/activation/impls/gfx942/<编号>.json \
    --devices 0 --repeats 3 --out <目录>
```
