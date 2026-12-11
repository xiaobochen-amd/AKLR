# AKLR 的 vLLM plugin

让 vLLM 用 AKLR 的 kernel 代替它自己的实现。不改 vLLM 的代码。针对 vLLM 0.35.0。

现状：只启用了 `aiter/`（vLLM 调用的 aiter 函数由 AKLR 接管）。下面三个目录的方案定了，代码还没写，没有在 vLLM 里跑过。

## 1 目录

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
| `custom_ops/` | 一个算子类的 `forward`，如 `RMSNorm`、`SiluAndMul` | `CustomOp.register_oot` | 所有用到这个类的模型 |
| `pluggable_layers/` | 一个层类的 `forward`，如线性层、MoE 的 runner | `PluggableLayer.register_oot` | 所有用到这个类的模型 |
| `models/` | 一个模型自己的一切：整步、一层、层里的一部分 | `ModelRegistry.register_model` | 只有这一个模型 |

目录的名字照着 vLLM 的入口起。

一步推理里，三者从大到小依次生效，都没有合格的 kernel 时跑 vLLM 原来的代码：

1. `models/` 里这个模型的 mono。
2. `models/` 里这个模型的层和模块。
3. `custom_ops/`、`pluggable_layers/` 和 `aiter/`。

## 2 `custom_ops/` 和 `pluggable_layers/`

两个目录用同一个方案。下面以 `RMSNorm` 为例。

### 2.1 接的是什么

vLLM 的 `CustomOp` 和 `PluggableLayer` 是同一套机制（`vllm/model_executor/custom_op.py`）：登记一个类，vLLM 里任何地方创建原来的类时，创建出来的都是登记的类。按类名换，所有用到它的模型都换了。只匹配这一个类名，不包括它的子类。

- 算子类有 70 个，大部分在 `vllm/model_executor/layers/` 下，比如 `RMSNorm`、`SiluAndMul`、RoPE。
- 层类有 74 个：线性层 10 个，MoE 的 router、experts、runner 15 个，attention 10 个，embedding 和输出头 3 个，各个模型自己的层 36 个。
- vLLM 对层类的要求：我们的类继承原来的类；构造参数和权重加载方式不变；在建模型之前登记。

### 2.2 一个 Operator 的目录

比 `sglang/kernels/` 多一个文件，放继承 vLLM 的那个类：

```
custom_ops/rms_norm/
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

### 2.3 写的人写什么

`operator.py`：照常写 Operator，算它要的输入全部列出来，包括存在对象上的权重。

```python
class RmsNorm(Operator):
    definition = Definition(
        inputs={"x": ..., "residual": ..., "weight": ..., "epsilon": ...},
        outputs={...},
    )
```

`custom_op.py`：写一个子类，继承 vLLM 的类，直接用 core 的 `api`。

```python
class AklrRMSNorm(RMSNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aklr = api(                      # 每个对象建一次
            RmsNorm,
            fallback=lambda x, residual, weight, epsilon: RMSNorm.forward(self, x, residual),
        )

    def forward(self, x, residual=None):
        return self._aklr(x, residual, self.weight, self.variance_epsilon)
```

- `x`、`residual` 来自 `forward` 的参数；`weight`、`epsilon` 从对象上原样拿。
- `api` 负责选 kernel 和退回。`fallback` 是这个对象原来的 `forward`。

### 2.4 运行时

1. vLLM 建模型时，每创建一个 `RMSNorm`，实际创建的是 `AklrRMSNorm`。
2. 每次调用 `forward`，`api` 按这次的输入找合格的 kernel。
3. 找到就跑 kernel；找不到就跑这个对象原来的 `forward`，和不装 AKLR 一样。

别的模型也会用到 `AklrRMSNorm`，它们找不到合格的 kernel，走的是第 3 步。

### 2.5 规则

1. 子类继承 vLLM 原来的类，`forward` 的参数和原来的一样。算子类自己的 `forward` 写的是任意参数，以它的 `forward_native` 的参数为准。
2. `forward` 里只有一句：调 `api`。前后不加别的代码。
3. 交给 Operator 的只能是 `forward` 的参数，或者对象上原样的属性。不能加工。
4. 整个 `forward` 一起接管。层的 `forward` 是一串步骤，比如 `RowParallelLinear.forward`：按卡切分输入，做 GEMM，在第 0 张卡上加 bias，多卡之间 all-reduce。Operator 负责其中的全部步骤。只换中间某一步的，不走这个入口。
5. 只接管 `forward`，不接管 `forward_hip` 这类：vLLM 默认的配置下大部分算子不走 `forward_hip`。有的层 vLLM 不是从 `forward` 调的，比如 MoE 的 router 调的是 `select_experts`，这些先不接。
6. 构造和权重加载不改。`__init__` 里只多建一个 `api`。
7. 登记由框架做：写的人声明接管哪个类、对应 vLLM 哪个版本，框架在加载时检查版本，再调 vLLM 的 `register_oot`。

### 2.6 多卡的算子

vLLM 里层的 `forward` 常带多卡通信，比如 `RowParallelLinear.forward` 是 GEMM 加 all-reduce。这种用 core 的多卡算子（`DistOperator`）来接，子类的写法不变：vLLM 每张卡一个进程，各自建各自的对象，各自调 `api`。

要求：各张卡必须选得一样，要么都跑 kernel，要么都退回。各卡的输入不完全一样时（`RowParallelLinear` 只在第 0 张卡上有 bias），Operator 的定义要保证这个差别不让各卡选出不同的结果。

## 3 `models/`

以 GLM-5.3 为例。

### 3.1 接的是什么

vLLM 有一张表：架构名 → 模型类。登记同名的架构，vLLM 就用我们的类。vLLM 的文档承诺这个接口一直可用。文档讲的是登记新的架构；覆盖已有的架构，文档没有明说，代码是允许的。

- 按架构名换，只影响这一个架构。
- 我们的类继承 vLLM 原来的模型类。草稿模型是另一个架构名，另外登记一个类。

换了模型类，这个模型的代码就是我们自己的一份，里面想换哪一块都行：整步、一层、层里的一部分。

### 3.2 原则

- **属于这个模型的，归这个模型自己。** 它的 Operator、模型类、判断步子和检查配置的代码，都在自己的目录里。两个模型有相似的代码，各写各的，不抽成公共的。
- **一个模型的目录里怎么组织，是它自己的事。** 乱也只乱它自己。
- 就是一个模型一份实现（one model one engine）。

框架只管两样：core（Operator、评测、选 kernel 和退回），和 3.6 的边界。

### 3.3 一个模型的目录

```
models/glm53/
├── model.py              和 vLLM 的接口
│
├── mono/                 整步接管，自成一体。只管 decode 和 verify
│   ├── spec.py           接哪些步子、要求什么配置、怎么把 kernel 串起来
│   ├── embed/            Operator：token embedding
│   ├── layers/           Operator：一个 kernel 跑一整个解码层
│   ├── head/             Operator：输出头
│   └── ...               草稿模型的部分
│
└── layers/               mono 不接的步子（prefill、大 batch）：接管 vLLM 的解码层
    ├── attention/        解码层里的 attention
    └── moe/              解码层里的 MoE
```

- `mono/` 里面和 `sglang/mono_kernels/glm53/` 是一样的结构。
- `mono/layers/` 和外面的 `layers/` 都和解码层有关，算的东西相近，但各有各的，互不依赖。
- `layers/` 包着 `attention/` 和 `moe/`：它们是解码层里的一部分。第一阶段只做 `moe/`。以后要加接管整个解码层的 Operator，也放在 `layers/` 里：整层有合格的 kernel 就整层跑掉，没有才轮到里面的。

### 3.4 一步推理怎么走

| 这一步 | 谁管 |
|---|---|
| decode、verify，行数在范围内 | `mono/` 的 kernel 把 embedding、每一层、输出头全部跑完 |
| 别的步子 | 走 vLLM 原来的 `forward`。走到某一层时，`layers/` 和它里面的各自看有没有合格的 kernel，做法同第 2 节 |
| 都没有合格的 kernel | vLLM 原来的代码 |

### 3.5 `model.py`

`model.py` 是这个模型和 vLLM 之间唯一的接口。目录里别的东西 vLLM 看不到，别的模型也看不到。

vLLM 里 GLM-5.3 是三层套着的：`DeepseekV32ForCausalLM`（最外面，登记在表里）包着 `DeepseekV32Model`（embedding 和 78 个解码层），解码层里有 `DeepseekV2MoE`。`model.py` 里对应写三个类，各继承 vLLM 的那一个，只改一点：

```python
class AklrGlm53MoE(DeepseekV2MoE):               # 换 MoE
    def forward(self, hidden_states, ...):
        ...                                      # 走 api，Operator 在 layers/moe/ 里


class AklrGlm53Model(DeepseekV32Model):          # 换里面的模型
    def __init__(self, **kwargs):
        super().__init__(**kwargs)               # vLLM 照常把模型建好
        ...                                      # 把每个解码层里的 MoE 换成 AklrGlm53MoE
        self.mono = ...                          # 建 mono

    def forward(self, input_ids, positions, ...):
        if ...:                                  # mono 接这一步
            return ...                           # mono 跑完这一步
        return super().forward(input_ids, positions, ...)


class AklrGlm53ForCausalLM(DeepseekV32ForCausalLM):   # 换最外面的类
    model_cls = AklrGlm53Model
```

`model.py` 要做好四件事：

1. 继承 vLLM 原来的模型类，对外的样子不变。
2. 每一步决定谁来跑：先问 `mono/`，不接就走 vLLM 原来的 `forward`。
3. 都接不了时，和 vLLM 原来一模一样。
4. 只登记自己的架构名。

登记由框架做：vLLM 加载 AKLR 时，框架检查 vLLM 的版本，把每个模型的类登记进去。GLM-5.3 的架构名是 `GlmMoeDsaForCausalLM`。

### 3.6 边界

保证一个模型影响不到别的模块。

1. 模型的目录之间不互相导入。
2. core 和评测不导入任何模型的目录。
3. 一个模型只通过自己的架构名进 vLLM。不去改 vLLM 里别的模型也在用的东西。
4. 一个模型登记或加载出错，只是它自己不接管，别的模型照常。

### 3.7 mono 要自己做的事

vLLM 只负责把类换上去，别的都不管。SGLang 的 mono-kernel 入口替我们做的事，这里由模型自己的 `mono/` 做：

- 启动时检查配置，不支持就不接。
- 判断这一步是不是 decode。vLLM 不告诉模型，要从它的内部状态里判断。
- 各张卡对"接不接"取得一致。
- 核对 CUDA graph 录到了什么。
- 不归自己的步子，调 vLLM 原来的 `forward`。

vLLM 这边没有"只给 decode 和 verify"的限制，prefill 和大 batch 的步子以后也可以接。

## 4 模型被 torch.compile 编译时

core 的两个入口表现不一样：

- `api`（第 2、3 节用的）：编译器追踪时，它把"选 kernel，没有就退回"作为一个 torch 自定义算子交给编译器。编译器不展开它，每一步照常选。所以被编译的模型也能用。两个例外：有可选输出的 Operator，在被编译的模型里不接管；把写过的输入原样返回的 Operator，现在不支持。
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
| 不编译 | GLM-5.2、GLM-5.3、DeepSeek V4、DeepSeek V4.1、Kimi K3、MiniMax M3、Muse Spark、Mistral Large 4、Qwen3.5 |
| 编译 | Qwen4 Exp、Step5；Muse Spark 和 MiniMax M3 的 DSpark 草稿模型；没有 AMD 专用实现的模型，如 Llama、Qwen3 |

## 5 还没做的

都没写代码。验证只做到用测试里的假 Operator 跑通第 2 节的写法（编译和不编译两种）。

**要先改的：**

- core 的 `api` 登记 torch 自定义算子时，每次用不同的名字。现在用的是 Operator 的名字：一个模型里同一个类有多个对象时，后登记的盖掉先登记的，被编译后每个对象都退回到最后一个对象的 `forward` 上，结果不对也不报错。改动两三行。

**下一步：**

- 挑一个单卡的算子（比如 `RMSNorm`）在 vLLM 0.35.0 里接通。多卡的等单卡跑通了再做。要先有 vLLM 0.35.0 的 ROCm 镜像。

**还没定的：**

- mono 怎么打开：装了 AKLR 就生效，还是要用户加开关。vLLM 自带的 `--monokernel` 对 GLM-5.3 有副作用（会排除一种线性层的 kernel）。
- 2.5 第 7 条的声明怎么写（接管哪个类、对应 vLLM 哪个版本）。
- 一个 vLLM 的类要对应几个 Operator 时怎么办。vLLM 一个类名只能登记一个子类，而 2.5 第 2 条规定 `forward` 里只有一句调用。例子：`RMSNorm` 带不带 `residual`，返回的东西不一样，可能要两个 Operator。
- 2.3 里那几行重复的写法，以后要不要用小工具缩短、要不要加检查，等写了两三个再定。

**要动手才知道的：**

- 把建好的 MoE 换成我们的类，具体怎么写。GLM-5.3 的解码层和 MoE 在 vLLM 里是直接按类名创建的。
- mono 怎么从 vLLM 的内部状态判断这一步是不是 decode。
- vLLM 里输出头在最外面的类里，mono 怎么接。
- SGLang 上给 GLM-5.3 做的 kernel 能搬多少过来。vLLM 的解码层边界不一样：上一层 MoE 的多卡求和，放在下一层开头做。
- 我们的模型类继承的是 vLLM 内部的类，这些 vLLM 没有承诺不变，升级时要重新核对。

## 6 附：vLLM 官方支持的 plugin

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

## 7 附：main 上 vLLM 的 38 个挂点

按现在的方案看（根据 2026-12-11 的调研归的类，没有重新逐个读代码）：

| 归类 | 个数 | 怎么处理 |
|---|---|---|
| 直接符合 | 2（Kimi K3 的 `kda_core`、`attn_res`） | 可以搬 |
| 想做的事合理，接法不行：算子跨了 vLLM 的几个函数，用几个挂点传状态 | 23 | 放进 `models/` 下这个模型的目录里重做。其中不少 vLLM 0.35.0 自己已经做了，不用重做 |
| 把 vLLM 通用的 GEMM 改走 aiter | 5 | 删，这是 `aiter/` 的事 |
| 不是算子：发通知、改元数据、改多卡通信 | 8 | 删，大多是为了配合上面 23 个才存在的 |

另有 2 个挂点没算在 38 个里：Kimi K3 的 `layer_post` 用自己写的 `graph_route` 声明的，没有归类。

main 在 vLLM 上只做了 Kimi K3 和 Muse Spark，没有给 GLM-5.3 做专门的东西。
