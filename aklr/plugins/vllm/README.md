# AKLR 的 vLLM plugin

让 vLLM 用 AKLR 的 kernel 代替它自己的实现。不改 vLLM 的代码。针对 vLLM 0.35.0。

现状：三个目录的框架都有了，在 vLLM 0.35.0 上用 GLM-5.3 起服务跑通过。接了哪些见 [PLUGIN_LIST.md](PLUGIN_LIST.md)，没做的见第 6 节。

## 1 使用

装好 AKLR（见仓库根目录的 README），vLLM 照常启动。vLLM 启动时会自己加载这个 plugin。

如果设了 vLLM 的 plugin 白名单，把 `aklr` 加进去：

```bash
VLLM_PLUGINS=aklr vllm serve ...
```

确认生效：加 `AKLR_LOG_LEVEL=INFO` 启动，日志里会写出接管了什么。例如：

```
aklr.plugins.vllm.custom_ops.silu_and_mul.custom_op.AklrSiluAndMul serves vllm.model_executor.layers.activation.SiluAndMul
aklr.plugins.vllm.pluggable_layers.gate_linear.pluggable_layer.AklrGateLinear serves vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear
aklr.plugins.vllm.models.glm53.model:AklrGlm53ForCausalLM serves GlmMoeDsaForCausalLM
```

为别的 vLLM 版本写的类不接管，日志里有一行原因。

启动时报 `another plugin has a class for ... too`：别的 vLLM plugin 也换了同一个类或同一个模型。用 `VLLM_PLUGINS` 选一个，只加载 AKLR 就是 `VLLM_PLUGINS=aklr`。

开关：

| 环境变量 | 作用 | 默认 |
|---|---|---|
| `AKLR_PLUGIN` | 设为 0：关闭整个 AKLR | 1 |
| `AKLR_PLUGIN_VLLM` | 设为 0：关闭 `custom_ops/`、`pluggable_layers/` 和 `models/`。aiter 的函数仍由 aiter plugin 接管 | 1 |
| `AKLR_LOG_LEVEL` | 设为 `INFO`：日志里写出接管了什么、没接管的原因 | `WARNING` |

vLLM 调用的 aiter 函数不在这里，由 AKLR 的 aiter plugin 接管（`aklr/plugins/aiter`）。这个 plugin 加载时会一并启用它。

## 2 目录

```
aklr/plugins/vllm/
├── custom_ops/              换 vLLM 的一个算子类
│   └── <算子>/              operator.py、custom_op.py、...
├── pluggable_layers/        换 vLLM 的一个层的类
│   └── <层>/                operator.py、pluggable_layer.py、...
└── models/                  换一个模型
    └── <模型>/              model.py、mono/、layers/
```

| 目录 | 接管什么 | vLLM 的官方入口 | 影响谁 |
|---|---|---|---|
| `custom_ops/` | 一个通用的算子类的 `forward`，如 `RMSNorm`、`SiluAndMul` | `CustomOp.register_oot` | 所有用到这个类的模型 |
| `pluggable_layers/` | 一个通用的层类的 `forward`，如线性层、MoE 的 runner | `PluggableLayer.register_oot` | 所有用到这个类的模型 |
| `models/` | 一个模型自己的一切：整步、解码层、它自己的模块 | `ModelRegistry.register_model`，里面也可以用上面两个 | 只有这一个模型 |

放哪个目录，跟着 vLLM 的目录走。vLLM 的代码分两种地方：

| vLLM 把它放在 | 是什么 | AKLR 放在 |
|---|---|---|
| `vllm/model_executor/layers/` | 各模型通用的算子类 | `custom_ops/` |
| `vllm/model_executor/layers/` | 各模型通用的层类 | `pluggable_layers/` |
| `vllm/models/<模型>/` | 某个模型自己的 | `models/<模型>/` |

- `models/` 下只给我们要做的模型建目录。这个模型的东西全放在里面：mono、解码层、MoE，以及 vLLM 放在它目录里的算子类和层类，比如 Muse 的 `MuseMoERunner`。
- 模型的目录里，三种入口都可以用。`MuseMoERunner` 放在 Muse 的目录里，换进 vLLM 用的是 `PluggableLayer.register_oot`。
- vLLM 还有一处老的放模型的地方，`vllm/model_executor/models/`，一个模型一个文件（Llama、Qwen3 等）。重点模型都不在那里，不给那里的模型建目录。重点模型用到那里的类时（GLM-5.3 的 `DeepseekV2MoE` 在 `deepseek_v2.py` 里），代码放在这个重点模型的目录里。

一步推理里，三者从大到小依次生效，都没有合格的 kernel 时跑 vLLM 原来的代码：

1. `models/` 里这个模型的 mono。
2. `models/` 里这个模型别的块，比如解码层里的 MoE。
3. `custom_ops/`、`pluggable_layers/` 和 `aiter/`。

## 3 `custom_ops/` 和 `pluggable_layers/`

两个目录用同一个方案。下面以 `custom_ops/silu_and_mul/` 为例，它换的是 vLLM 的 `SiluAndMul`。

### 3.1 接的是什么

vLLM 的 `CustomOp` 和 `PluggableLayer` 是同一套机制（`vllm/model_executor/custom_op.py`）：登记一个类，vLLM 里任何地方创建原来的类时，创建出来的都是登记的类。按类名换，所有用到它的模型都换了。只匹配这一个类名，不包括它的子类。

- 算子类继承 `CustomOp`，层类继承 `PluggableLayer`。这两个都是 vLLM 自己的类。一个类算哪种，只看它继承了哪个。
- 算子类像一个函数：进去张量，出来张量，一次计算，一般没有权重。vLLM 给每种硬件写一个实现（`forward_native`、`forward_cuda`、`forward_hip`）。比如 `SiluAndMul`。
- 层类像一个 torch module：有权重，自己负责加载；`forward` 里是好几步，会调别的模块。比如 `RowParallelLinear`。
- 界线 vLLM 画得不严：`RMSNorm` 是算子类，但有权重。
- 通用的算子类有 60 个，通用的层类有 39 个。清单见 [PLUGIN_LIST.md](PLUGIN_LIST.md)。
- vLLM 对层类的要求：我们的类继承原来的类；构造参数和权重加载方式不变；在建模型之前登记。

### 3.2 一个 Operator 的目录

比 `sglang/kernels/` 多一个文件，放继承 vLLM 的那个类：

```
custom_ops/silu_and_mul/
├── operator.py     Operator 的定义，不依赖 vLLM
├── custom_op.py    继承 vLLM 的类，只在 vLLM 里才导入
├── reference.py
├── baseline.py
└── ...             其余和 sglang/kernels/ 一样
```

子类不能写在 `operator.py` 里：AKLR 在没装 vLLM 的地方也会导入所有的 `operator.py`，`operator.py` 不能导入 vLLM。`sglang/mono_kernels/` 的 `spec.py` 单独放也是这个原因。

放子类的文件，名字是所在目录名的单数：

| 目录 | 文件 | 里面的类继承 vLLM 的什么 |
|---|---|---|
| `custom_ops/<名字>/` | `custom_op.py` | 一个算子类 |
| `pluggable_layers/<名字>/` | `pluggable_layer.py` | 一个层的类 |
| `models/<名字>/` | `model.py` | 模型类 |
| `models/<名字>/layers/<块>/` | `layer.py` | 解码层里的一个类 |

### 3.3 写的人写什么

`operator.py`：照常写 Operator，算它要的输入全部列出来。

```python
class SiluAndMul(Operator):
    name = "vllm.silu_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        inputs={"x": ...},
        outputs={"out": ...},
    )
```

`custom_op.py`：写一个子类，继承 vLLM 的类，直接用 core 的 `api`。类上面声明它换 vLLM 的哪个类、对应 vLLM 哪个版本。

```python
@vllm_custom_op(target="SiluAndMul", version="==0.35.0")
class AklrSiluAndMul(SiluAndMul):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aklr = api(operator.SiluAndMul, fallback=lambda x: SiluAndMul.forward(self, x))  # 每个对象建一次

    def forward(self, x):
        return self._aklr(x)
```

- `api` 负责选 kernel 和退回。`fallback` 是这个对象原来的 `forward`。
- `target` 是 vLLM 的类名。层类用 `@vllm_pluggable_layer`，写法一样。

计算要用到存在对象上的东西时（权重、配置），也列进 Operator 的输入，`forward` 里从对象上原样拿。例如 `pluggable_layers/gate_linear/`：

```python
@vllm_pluggable_layer(target="GateLinear", version="==0.35.0")
class AklrGateLinear(GateLinear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aklr = api(
            operator.GateLinear,
            fallback=lambda x, weight, bias, out_dtype, return_bias: GateLinear.forward(self, x),
        )

    def forward(self, x):
        return self._aklr(x, getattr(self, "weight", None), self.bias, self.out_dtype, self.return_bias)
```

- `x` 来自 `forward` 的参数；`weight`、`bias`、`out_dtype`、`return_bias` 从对象上原样拿。

### 3.4 运行时

1. vLLM 建模型时，每创建一个 `SiluAndMul`，实际创建的是 `AklrSiluAndMul`。
2. 每次调用 `forward`，`api` 按这次的输入找合格的 kernel。
3. 找到就跑 kernel；找不到就跑这个对象原来的 `forward`，和不装 AKLR 一样。

别的模型也会用到 `AklrSiluAndMul`，它们找不到合格的 kernel，走的是第 3 步。

### 3.5 规则

1. 子类继承 vLLM 原来的类，`forward` 的参数和原来的一样。算子类自己的 `forward` 写的是任意参数，以它的 `forward_native` 的参数为准。
2. `forward` 里只有一句：调 `api`。前后不加别的代码。
3. 交给 Operator 的只能是 `forward` 的参数，或者对象上原样的属性，子模块上的也算（如 `self.gate.weight`）。不能加工。
4. 整个 `forward` 一起接管。层的 `forward` 是一串步骤，比如 `RowParallelLinear.forward`：按卡切分输入，做 GEMM，在第 0 张卡上加 bias，多卡之间 all-reduce。Operator 负责其中的全部步骤。只换中间某一步的，不走这个入口。
5. 只接管 `forward`，不接管 `forward_hip` 这类：vLLM 默认的配置下大部分算子不走 `forward_hip`。有的层 vLLM 不是从 `forward` 调的，比如 MoE 的 router 调的是 `select_experts`，这些先不接。
6. 构造和权重加载不改。`__init__` 里只多建一个 `api`。
7. 登记由框架做：写的人在子类上面用 `@vllm_custom_op` 或 `@vllm_pluggable_layer` 声明换哪个类、对应 vLLM 哪个版本，框架在加载时检查，再调 vLLM 的 `register_oot`。
8. 框架检查的是：第 1 条，一个类只被声明一次，vLLM 里这个类还没有被别的 plugin 换掉。不符合的报错，vLLM 起不来。为别的 vLLM 版本写的子类不登记，日志里写一行。
9. 一个类要支持多个 vLLM 版本时，每个版本的子类都写在这一个文件里，各自声明版本。vLLM 新版本把被继承的类挪了位置时，按版本导入，子类也放进判断里：

```python
from aklr.core.platform.versions import unmet

if not unmet({"vllm": "==0.35.0"}):
    from vllm.model_executor.layers.activation import SiluAndMul

    @vllm_custom_op(target="SiluAndMul", version="==0.35.0")
    class AklrSiluAndMul(SiluAndMul):
        ...
```

### 3.6 多卡的算子

vLLM 里层的 `forward` 常带多卡通信，比如 `RowParallelLinear.forward` 是 GEMM 加 all-reduce。这种用 core 的多卡算子（`DistOperator`）来接，子类的写法不变：vLLM 每张卡一个进程，各自建各自的对象，各自调 `api`。

要求：各张卡必须选得一样，要么都跑 kernel，要么都退回。各卡的输入不完全一样时（`RowParallelLinear` 只在第 0 张卡上有 bias），Operator 的定义要保证这个差别不让各卡选出不同的结果。

## 4 `models/`

以 `models/glm53/` 为例。

### 4.1 接的是什么

vLLM 有一张表：架构名 → 模型类。登记同名的架构，vLLM 就用我们的类来搭这个模型。vLLM 的文档承诺这个接口一直可用。文档讲的是登记新的架构；覆盖已有的架构，文档没有明说，代码是允许的。

- 按架构名换，只影响这一个架构。
- 我们的类继承 vLLM 原来的模型类。草稿模型是另一个架构名，要接就另外登记一个类。

模型由我们的类来搭，所以模型里每个位置放什么，由我们决定。

### 4.2 原则

- **把优化的单位做大。** `custom_ops/` 和 `pluggable_layers/` 一次换一个算子、一个层。这里可以换更大的一段：整个 MoE、整个解码层、整步。切多大、怎么切，按这个模型的结构和它的负载来定。mono 是其中一种切法，适合低并发的 decode。
- **属于这个模型的，归这个模型自己。** 它的 Operator、模型类、检查配置和判断步子的代码，都在自己的目录里。两个模型有相似的代码，各写各的，不抽成公共的。
- **一个模型的目录里怎么组织，是它自己的事。** 乱也只乱它自己。
- **一块一块做，一种配置一种配置做。** 一个模型要支持的东西很多：TP、EP、DP 和各种卡数，FP8、FP4。不一次写完，写了多少就接管多少。
- **没接管的地方，和 vLLM 一模一样。**

就是一个模型一份实现（one model one engine），运行时用 vLLM 的。

框架只管两样：core（Operator、评测、选 kernel 和退回），和 4.9 的边界。

### 4.3 块

**块**：模型里我们自己写的一段，放在 vLLM 原来那一段的位置上。大小不限：一个 MoE、一个 attention、一整个解码层、一整步。

每一块回答两个问题：

| 什么时候 | 问题 | 回答"不"时 |
|---|---|---|
| 启动，搭模型时 | 这台服务的配置，我支持吗 | 这个位置放 vLLM 原来的类，日志里写一行原因 |
| 运行，每次调用 | 这次的输入，有合格的 kernel 吗 | 跑 vLLM 原来的算法。由 core 的 `api` 负责，同第 3 节 |

两条规则：

1. 一块支持哪些配置，写在这一块自己身上。不写在 `model.py` 里，也不写在别的块里。
2. 配置不支持，只退这一块。别的块不受影响。

GLM-5.3 的块：

| 块 | 目录 | 代替 vLLM 的 | 支持的配置 |
|---|---|---|---|
| MoE | `layers/moe/` | `DeepseekV2MoE` | TP 8，不开 EP，用 aiter 的 MoE 且共享专家并进普通专家（`VLLM_ROCM_USE_AITER=1`、`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`）。权重两种：FP8（`AklrGlm53MoEFp8`，scale 按 128×128 分块，GPU 的 fp8 是 e4m3fnuz，如 MI300X）；MXFP4（`AklrGlm53MoEMxfp4`，Quark 的 checkpoint，专家的权重和输入都是 MXFP4，gfx950，如 MI355X；还没有 kernel，每一步都是 vLLM 的） |
| mono | `mono/` | `DeepseekV32Model.forward` 里纯 decode 的步子 | 还没做 |

大的块包着小的块。一步里先问大的；大的接了，里面小的这一步就不跑。

### 4.4 一个模型的目录

```
models/glm53/
├── model.py              搭模型：每个位置放我们的块，还是 vLLM 的类。类上面声明这个模型
│
├── layers/               解码层里的块，一块一个目录
│   ├── moe/              MoE
│   │   ├── layer.py      继承 vLLM 的 MoE：一个基类，每种权重格式一个子类（支持哪些配置、forward）
│   │   └── operator.py   它们的 Operator，一种权重格式一个；其余文件同 3.2，两个 Operator 共用
│   └── attention/        attention
│
└── mono/                 整步的块，自成一体
    ├── spec.py           支持哪些配置、接哪些步子、怎么把 kernel 串起来
    ├── embed/            Operator：token embedding
    ├── layers/           Operator：一个 kernel 跑一整个解码层
    └── ...
```

现在有的是 `model.py` 和 `layers/moe/`。

- 以后要加接管整个解码层的块，也放在 `layers/` 里。
- `mono/` 里面和 `sglang/mono_kernels/glm53/` 的结构相近。
- `mono/layers/` 和外面的 `layers/` 都和解码层有关，算的东西相近，但各有各的，互不依赖。

### 4.5 `model.py`：搭模型

`model.py` 是这个模型和 vLLM 之间唯一的接口。目录里别的东西 vLLM 看不到，别的模型也看不到。

vLLM 里 GLM-5.3 是三层套着的：`DeepseekV32ForCausalLM`（最外面，登记在表里）包着 `DeepseekV32Model`（embedding、78 个解码层、最后的 norm），每个解码层是一个 `DeepseekV32DecoderLayer`（attention、MoE、两个 norm）。`model.py` 里对应写三个类，各继承 vLLM 的那一个：

```python
class AklrGlm53DecoderLayer(DeepseekV32DecoderLayer):
    def __init__(self, vllm_config, prefix, config=None, topk_indices_buffer=None):
        torch.nn.Module.__init__(self)                 # 不调 vLLM 的构造函数，下面自己搭
        ...                                            # vLLM 的构造函数抄过来，只有放 MoE 的这一处不一样
        # MOES = (AklrGlm53MoEFp8, AklrGlm53MoEMxfp4)：按顺序问，第一个支持的；都不支持就是 vLLM 的
        moe = next((moe for moe in MOES if not moe.unmet(vllm_config)), DeepseekV2MoE)
        self.mlp = moe(config=config, parallel_config=parallel_config,
                       quant_config=quant_config, prefix=f"{prefix}.mlp")
        ...
    # forward 是 vLLM 的


class AklrGlm53Model(DeepseekV32Model):
    def __init__(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        ...                                            # vLLM 的构造函数抄过来，只有一处不一样
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AklrGlm53DecoderLayer(...),  # 每一层是我们的解码层
            prefix=f"{prefix}.layers",
        )
        ...
    # forward、load_weights 是 vLLM 的


@vllm_model(architecture="GlmMoeDsaForCausalLM", version="==0.35.0")   # 架构名，对应的 vLLM 版本
class AklrGlm53ForCausalLM(DeepseekV32ForCausalLM):
    model_cls = AklrGlm53Model                         # vLLM 的类按它来建里面的模型
```

规则：

1. 三个类各继承 vLLM 原来的那一个，对外的样子不变。
2. 构造函数是把 vLLM 的抄过来，只改放块的那几处。别的语句不动，顺序也不动，方便和 vLLM 的对照。
3. `forward` 和 `load_weights` 不写，用 vLLM 的。块跨出了一个类时，才写自己的 `forward`（见 4.6 的表）。
4. 对象建好以后不再改它。一个位置放什么，搭的时候就定了。
5. 只登记自己的架构名。

抄来的构造函数只对 vLLM 0.35.0 成立，所以声明里写 `version="==0.35.0"`。换 vLLM 版本时，要和新版本的构造函数重新对照。`tests/plugins/vllm/test_models.py` 里有一个测试，核对我们搭出来的和 vLLM 搭出来的一样。

搭好以后，`AKLR_LOG_LEVEL=INFO` 的日志里，每个进程有一行，列出模型里 AKLR 的类各有多少个。有块没放上去时，前面写原因，我们的 MoE 每个一行：

```
AklrGlm53Model has vLLM's MoE, not AklrGlm53MoEFp8: expert parallel is on
AklrGlm53Model has vLLM's MoE, not AklrGlm53MoEMxfp4: expert parallel is on; the weights are fp8, a Quark MXFP4 checkpoint is required
AklrGlm53Model is built with 75 AklrGateLinear, 78 AklrGlm53DecoderLayer, 3 AklrSiluAndMul
```

登记由框架做：写的人在最外面的类上面用 `@vllm_model` 声明架构名、对应 vLLM 哪个版本，和 3.5 的做法一样。

- vLLM 加载 AKLR 时，框架导入每个模型的 `model.py`，把声明的类登记进去；为别的 vLLM 版本写的不登记，日志里写一行。
- `model.py` 导入出错、一个架构名被声明两次、vLLM 里没有这个架构、别的 plugin 也登记了这个架构名：报错，vLLM 起不来。
- 一个模型要支持多个 vLLM 版本时，每个版本的类都写在这一个 `model.py` 里，各自声明版本。vLLM 新版本把被继承的类挪了位置时，按版本导入，写法见 3.5 第 9 条。

### 4.6 写一块

以 MoE 为例，`layers/moe/layer.py`：

```python
class AklrGlm53MoE(DeepseekV2MoE):                     # 基类：各种权重格式共用的，自己不搭进模型
    @classmethod
    def unmet(cls, vllm_config) -> list[str]:
        """这台服务的配置里，这一块不支持的地方。都支持时是空的。"""
        ...                                            # 只查模型的路由方式是不是 GLM-5.3 的
        return missed


class AklrGlm53MoEFp8(AklrGlm53MoE):                   # 权重是 FP8 的 MoE
    @classmethod
    def unmet(cls, vllm_config) -> list[str]:
        parallel, quant = vllm_config.parallel_config, vllm_config.quant_config
        missed = []
        if parallel.tensor_parallel_size != 8:
            missed.append(f"tensor parallel size {parallel.tensor_parallel_size} is not 8")
        if parallel.enable_expert_parallel:
            missed.append("expert parallel is on")
        ...                                            # 权重不是分块的 FP8、没用 aiter 的 MoE
        return missed + super().unmet(vllm_config)

    def forward(self, hidden_states, already_sequence_parallel=False):
        return self._aklr(hidden_states, already_sequence_parallel,
                          self.gate.weight, ..., self.experts.router.top_k, ...)
```

- 继承 vLLM 原来的类。vLLM 用 `isinstance` 找模型里的 MoE，子类它认得。
- 基类只做简单的限制。TP、EP、权重格式这些由子类自己定：每种权重格式一个子类，各有各的 Operator。现在有 FP8 的 `AklrGlm53MoEFp8` 和 MXFP4 的 `AklrGlm53MoEMxfp4`，`model.py` 里按顺序问，第一个支持的搭进去。
- 两个 Operator 写在同一个目录里：`operator.py` 里两个类，`reference.py`、`baseline.py`、`initializer.py` 里各两个，共用的部分（选专家、怎么建 vLLM 的层、怎么计时、gate 的权重）只写一份。workloads 各一个文件，kernel 文件里写它是哪个 Operator 的。
- `unmet` 返回的是原因，不只是行不行：日志里要写出为什么没放上去。
- 构造和权重加载不改。
- `forward` 里只有一句调 `api`，`fallback` 是 vLLM 原来的 `forward`。写法和规则同 3.3、3.5。
- Operator 算的是 vLLM 这个 `forward` 的全部：选专家、每个专家的两次 GEMM、加权求和。所以 `unmet` 里要把 Operator 假定的东西都查到，比如模型的路由方式。

以后要加东西，改哪里：

| 要做的 | 改哪里 |
|---|---|
| 多支持一种配置，如 TP 4 | 那个子类的 `unmet`，再加这种配置的 kernel |
| 多支持一种权重格式 | `layers/moe/` 里加一个子类和它的 Operator；`model.py` 的 `MOES` 里加上它 |
| 多一块，如 attention | 新建 `layers/attention/`；`AklrGlm53DecoderLayer.__init__` 里放 attention 的那一处 |
| 把块做大，跨出一个类。如 MoE 连同它后面的多卡求和、norm | `AklrGlm53DecoderLayer` 写自己的 `forward` |
| 整步 | `AklrGlm53Model` 写自己的 `forward`，见 4.8 |

### 4.7 一步推理怎么走

| 这一步 | 谁管 |
|---|---|
| mono 接的步子：纯 decode，行数在范围内 | `mono/` 的 kernel 从 embedding 一直跑到最后的 norm |
| 别的步子，或者没有 mono | 走 vLLM 的 `forward`。走到我们的一块时：有合格的 kernel 就跑 kernel，没有就跑 vLLM 原来的算法 |
| 配置不支持的块 | 那个位置本来就是 vLLM 的类 |

### 4.8 mono

mono 是最大的一块：在 `AklrGlm53Model` 这一层，一条 kernel 的链把整个模型跑完，从 embedding 到最后的 norm。还没做，下面是定下来的做法。

```python
class AklrGlm53Model(DeepseekV32Model):
    def __init__(self, *, vllm_config, prefix=""):
        ...
        self.mono = None if Glm53Mono.unmet(vllm_config) else Glm53Mono(self)

    def process_weights_after_loading(self):           # vLLM 在权重加载、处理完以后调
        if self.mono is not None:
            self.mono.prepare()                        # 取一次权重

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self.mono is not None and self.mono.takes():   # 这一步接不接
            return self.mono(input_ids, positions)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
```

它比别的块多三件事：

1. **每一步都要判断接不接。** vLLM 不告诉模型这一步是 prefill 还是 decode。从这一步的 attention 元数据里读：`get_forward_context().attn_metadata`，里面有 `num_prefills` 和 `num_decodes`。vLLM 自己给 DeepSeek-V4 做的 mono 也是这样判断的。
2. **权重要等加载完再取。** 搭模型时权重还没有。vLLM 把权重加载、处理完以后，会调模块的 `process_weights_after_loading`，在那里取。
3. **输出头不在里面。** vLLM 算 logits 是另一次调用（最外面的类的 `compute_logits`）。mono 跑到最后的 norm 为止。

vLLM 只负责把类换上去，别的都不管。SGLang 的 mono-kernel 入口替我们做的事，这里由 `mono/` 自己做：

- 启动时检查配置。
- 各张卡对"接不接"取得一致：`takes()` 只读每张卡上都一样的东西。
- 核对 CUDA graph 录到了什么。
- 不归自己的步子，调 vLLM 原来的 `forward`。

vLLM 这边没有"只给 decode 和 verify"的限制，prefill 和大 batch 的步子以后也可以接。

### 4.9 边界

保证一个模型影响不到别的模块。

1. 模型的目录之间不互相导入。
2. core 和评测不导入任何模型的目录。
3. 一个模型只通过自己的架构名进 vLLM。不去改 vLLM 里别的模型也在用的东西。
4. 一个模型的 `model.py` 出错，vLLM 加载 AKLR 时报错，服务起不来，起的是哪个模型都一样。不退回 vLLM 自己的类。

## 5 模型被 torch.compile 编译时

core 的两个入口表现不一样：

- `api`（第 3、4 节用的）：编译器追踪时，它把"选 kernel，没有就退回"作为一个 torch 自定义算子交给编译器。编译器不展开它，每一步照常选。所以被编译的模型也能用。两个例外：有可选输出的 Operator，在被编译的模型里不接管；把写过的输入原样返回的 Operator，现在不支持。
- `select`（`aiter/` 用的）：只回答"选哪个 kernel"。编译器追踪到它时返回 None，AKLR 不接。所以要 aiter 自己把这个函数包成 torch 自定义算子才行，包了的函数在被编译的模型里才能用上 AKLR。

aiter 包了多少，升级 aiter 就能用上更多，AKLR 不用改：

| aiter | 走插件的函数 | 包成自定义算子的 |
|---|---|---|
| v0.1.30、v0.1.30.post2（vLLM 0.35.0 固定的） | 40 | 16，包括两个 gemm，不包括 `mla_decode_fwd` |
| v0.1.31.post1 | 41 | 17 |
| main（`dc9985d`，2026-12-11） | 41 | 23，包括 `mla_decode_fwd` |

vLLM 0.35.0 在 ROCm 上、默认配置下，哪些模型被编译（把模型类导入后逐个检查得出，没有起服务实测）：

| | 模型 |
|---|---|
| 不编译 | 重点模型全部：GLM-5.2、GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3。另有 Mistral Large 4、Qwen3.5 |
| 编译 | Qwen4 Exp、Step5；Muse 和 MiniMax-M3 的 DSpark 草稿模型；没有 AMD 专用实现的模型，如 Llama、Qwen3 |

## 6 还没做的

- `pluggable_layers/gate_linear/`：gfx942 有 2 个 kernel，接 64 行以内的。65 行以上还没有。
- `models/glm53/`：MoE 这一块有 Operator，gfx942 有 1 个 kernel，1 到 16 个 token 时跑它（9 到 16 个 token 时 vLLM 自己算错，kernel 不用比它快），17 个以上跑 vLLM 的。别的块和 `mono/` 还没做。
- 多卡的算子（3.6）还没接过。

**还没定的：**

- mono 怎么打开：装了 AKLR 就生效，还是要用户加开关。vLLM 自带的 `--monokernel` 对 GLM-5.3 有副作用（会排除一种线性层的 kernel）。
- GLM-5.2 和 GLM-5.3 共用一个架构名（PLUGIN_LIST.md 第 3 节），所以 GLM-5.2 也由我们的类来搭。块检查配置时，要不要认出 GLM-5.2 并把位置留给 vLLM。
- 一个 vLLM 的类要对应几个 Operator 时怎么办。vLLM 一个类名只能登记一个子类，而 3.5 第 2 条规定 `forward` 里只有一句调用。例子：`RMSNorm` 带不带 `residual`，返回的东西不一样，可能要两个 Operator。
- 3.3 里那几行重复的写法，以后要不要用小工具缩短、要不要加检查，等写了两三个再定。

**要动手才知道的：**

- 带草稿模型时的 verify 步，mono 怎么认、接不接。
- SGLang 上给 GLM-5.3 做的 kernel 能搬多少过来。vLLM 的解码层边界不一样：上一层 MoE 的多卡求和，放在下一层开头做。
- 我们的模型类继承的是 vLLM 内部的类，构造函数也是照它们抄的。这些 vLLM 没有承诺不变，升级时要重新核对。

## 7 清单：能接什么

见 [PLUGIN_LIST.md](PLUGIN_LIST.md)：vLLM 0.35.0 通用的算子类、通用的层类、重点模型，各自被哪些重点模型用到，AKLR 接了哪些。清单随时增删，不写在这里。

## 8 附：vLLM 官方支持的 plugin

来自 vLLM 0.35.0 的代码和文档。

vLLM 按入口点分组：

| 入口点 | 用途 | AKLR 用不用 |
|---|---|---|
| `vllm.general_plugins` | 加载时执行一个函数，在里面做各种登记 | 用 |
| `vllm.platform_plugins` | 加一种 vLLM 不认识的硬件 | 不用，AMD 是 vLLM 自带的平台 |
| 其余三组 | 请求的前后处理、统计日志、HTTP 路由 | 不用，和 kernel 无关 |

`vllm.general_plugins` 的要求：vLLM 在每个进程里加载它，在建模型之前；可以用 `VLLM_PLUGINS` 指定只加载哪些；登记的函数抛异常，这个进程就起不来；vLLM 只承诺登记的接口不变，被替换的类以后怎么变，由 plugin 自己跟。

能登记的：

| 登记函数 | 替换什么 | 文档 | AKLR |
|---|---|---|---|
| `CustomOp.register_oot` | 一个算子类 | 有 | `custom_ops/` |
| `PluggableLayer.register_oot` | 一个层的类 | 有 | `pluggable_layers/` |
| `ModelRegistry.register_model` | 一个架构的整个模型类 | 有 | `models/` |
| `register_backend` | 一个 attention 后端 | 有 | 现在用不上 |
| `register_kernels` | 一个 Triton kernel | 没有，vLLM 的设计是由平台调用它 | 现在用不上，暂时保留 |
| `register_mla_prefill_backend`、`register_linear_kernel` | MLA prefill 的后端、量化线性层的 kernel | 没有 | 不用 |

vLLM 没有提供的：

- 接管一个模型整步推理的入口。`--monokernel` 只是一个开关，vLLM 自带的各个模型自己读它。
- 替换层或模型里某一个方法的入口。
- 通用的打补丁工具。SGLang 有 `HookRegistry`，vLLM 没有。

## 9 附：main 上 vLLM 的 38 个挂点

按现在的方案看（根据 2026-12-11 的调研归的类，没有重新逐个读代码）：

| 归类 | 个数 | 怎么处理 |
|---|---|---|
| 直接符合 | 2（Kimi-K3 的 `kda_core`、`attn_res`） | 可以搬 |
| 想做的事合理，接法不行：算子跨了 vLLM 的几个函数，用几个挂点传状态 | 23 | 放进 `models/` 下这个模型的目录里重做。其中不少 vLLM 0.35.0 自己已经做了，不用重做 |
| 把 vLLM 通用的 GEMM 改走 aiter | 5 | 删，这是 `aiter/` 的事 |
| 不是算子：发通知、改元数据、改多卡通信 | 8 | 删，大多是为了配合上面 23 个才存在的 |

另有 2 个挂点没算在 38 个里：Kimi-K3 的 `layer_post` 用自己写的 `graph_route` 声明的，没有归类。

main 在 vLLM 上只做了 Kimi-K3 和 Muse，没有给 GLM-5.3 做专门的东西。
