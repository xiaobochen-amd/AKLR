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
2. `models/` 里这个模型的层和模块。
3. `custom_ops/`、`pluggable_layers/` 和 `aiter/`。

## 2 `custom_ops/` 和 `pluggable_layers/`

两个目录用同一个方案。下面以 `RMSNorm` 为例。

### 2.1 接的是什么

vLLM 的 `CustomOp` 和 `PluggableLayer` 是同一套机制（`vllm/model_executor/custom_op.py`）：登记一个类，vLLM 里任何地方创建原来的类时，创建出来的都是登记的类。按类名换，所有用到它的模型都换了。只匹配这一个类名，不包括它的子类。

- 算子类继承 `CustomOp`，层类继承 `PluggableLayer`。这两个都是 vLLM 自己的类。一个类算哪种，只看它继承了哪个。
- 算子类像一个函数：进去张量，出来张量，一次计算，一般没有权重。vLLM 给每种硬件写一个实现（`forward_native`、`forward_cuda`、`forward_hip`）。比如 `SiluAndMul`。
- 层类像一个 torch module：有权重，自己负责加载；`forward` 里是好几步，会调别的模块。比如 `RowParallelLinear`。
- 界线 vLLM 画得不严：`RMSNorm` 是算子类，但有权重。
- 通用的算子类有 60 个，通用的层类有 39 个。清单见第 6 节。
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
| 不编译 | 重点模型全部：GLM-5.2、GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3。另有 Mistral Large 4、Qwen3.5 |
| 编译 | Qwen4 Exp、Step5；Muse 和 MiniMax-M3 的 DSpark 草稿模型；没有 AMD 专用实现的模型，如 Llama、Qwen3 |

## 5 还没做的

都没写代码。验证只做到用测试里的假 Operator 跑通第 2 节的写法（编译和不编译两种）。

**下一步：**

- 挑一个单卡的算子在 vLLM 0.35.0 里接通，比如 `SiluAndMul`：没有权重，只有一种返回。多卡的等单卡跑通了再做。镜像用 `vllm/vllm-openai-rocm:v0.35.0-rocm101`。

**还没定的：**

- mono 怎么打开：装了 AKLR 就生效，还是要用户加开关。vLLM 自带的 `--monokernel` 对 GLM-5.3 有副作用（会排除一种线性层的 kernel）。
- 2.5 第 7 条的声明怎么写（接管哪个类、对应 vLLM 哪个版本）。
- GLM-5.2 和 GLM-5.3 共用一个架构名（6.3）。只做了 GLM-5.3 时，模型类里怎么认出 GLM-5.2 并原样交还给 vLLM。
- 一个 vLLM 的类要对应几个 Operator 时怎么办。vLLM 一个类名只能登记一个子类，而 2.5 第 2 条规定 `forward` 里只有一句调用。例子：`RMSNorm` 带不带 `residual`，返回的东西不一样，可能要两个 Operator。
- 2.3 里那几行重复的写法，以后要不要用小工具缩短、要不要加检查，等写了两三个再定。

**要动手才知道的：**

- 把建好的 MoE 换成我们的类，具体怎么写。GLM-5.3 的解码层和 MoE 在 vLLM 里是直接按类名创建的。
- mono 怎么从 vLLM 的内部状态判断这一步是不是 decode。
- vLLM 里输出头在最外面的类里，mono 怎么接。
- SGLang 上给 GLM-5.3 做的 kernel 能搬多少过来。vLLM 的解码层边界不一样：上一层 MoE 的多卡求和，放在下一层开头做。
- 我们的模型类继承的是 vLLM 内部的类，这些 vLLM 没有承诺不变，升级时要重新核对。

## 6 清单：能接什么

vLLM 0.35.0 一共有 70 个算子类、74 个层类。按 vLLM 把它们放在哪来列（第 1 节的规则）：

- 6.1：放在通用的地方的算子类，60 个。
- 6.2：放在通用的地方的层类，39 个。
- 6.3：重点模型，和 vLLM 放在它们目录里的算子类、层类，15 个。
- 其余 30 个属于我们不做的模型，不列。

怎么查的：在 vLLM 0.35.0 的 ROCm 镜像里把 vLLM 的模块全部导入，列出 `CustomOp` 和 `PluggableLayer` 的所有子类。没有建模型。

- `nvidia/`、`cpu/`、`xpu/` 目录下的模块没有专门去导入。另有 55 个模块导入失败，都是缺 NVIDIA 那边的库或别的可选的包，里面的类没算。
- 这是能接的候选，不等于值得接。哪个值得做，要看它在模型里占多少时间，现在没有数据。
- "哪些重点模型写到"一栏：只算模型自己的代码里直接写到的类，空着不代表重点模型用不到。vLLM 通用的层在内部创建的类不算在某个模型头上，比如 MoE 里的 router、用工厂函数建的 RoPE。准确的要把模型建出来再查。
- 模型的简称：DSV4 是 DeepSeek-V4 Flash，DSV4.1 是 DeepSeek-V4.1 Flash，K3 是 Kimi-K3 和 Kimi-K3.1，M3 是 MiniMax-M3。GLM-5.3 也指 GLM-5.2，两个是同一个模型类。
- "AKLR"一栏：接了就填。

### 6.1 `custom_ops/`：通用的算子类，60 个

都在 `vllm/model_executor/layers/` 下，只有最后一个在 vLLM 带的第三方代码里。其中 21 个被重点模型的代码写到。

| 类 | 在 vLLM 的哪个文件 | `forward` 的参数 | 哪些重点模型写到 | AKLR |
|---|---|---|---|---|
| `FastGELU` | `model_executor/layers/activation.py` | `x` |  | |
| `FatreluAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `GELU` | `model_executor/layers/activation.py` | `x` |  | |
| `GELUTanh` | `model_executor/layers/activation.py` | `x` |  | |
| `GeluAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `GeluAndMulSparse` | `model_executor/layers/activation.py` | `x` |  | |
| `MulAndSilu` | `model_executor/layers/activation.py` | `x` |  | |
| `NewGELU` | `model_executor/layers/activation.py` | `x` |  | |
| `QuickGELU` | `model_executor/layers/activation.py` | `x` |  | |
| `ReLUSquaredActivation` | `model_executor/layers/activation.py` | `x` |  | |
| `SiluAndMul` | `model_executor/layers/activation.py` | `x` | GLM-5.3、DSV4、DSV4.1、K3、Muse | |
| `SiluAndMulWithClamp` | `model_executor/layers/activation.py` | `x` | DSV4、DSV4.1 | |
| `SituAndMul` | `model_executor/layers/activation.py` | `x` | K3 | |
| `SwigluOAIAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `SwigluStepAndMul` | `model_executor/layers/activation.py` | `x` |  | |
| `XIELU` | `model_executor/layers/activation.py` | `input` |  | |
| `_DecodeConcatQuantFP8` | `model_executor/layers/attention/mla_attention.py` | `decode_ql_nope`、`decode_q_pe`、`scale`、`scale_ub` | GLM-5.3 | |
| `MMEncoderAttention` | `model_executor/layers/attention/mm_encoder_attention.py` | `query`、`key`、`value`、`cu_seqlens`、`max_seqlen`、`sequence_lengths` | DSV4.1、K3、Muse | |
| `StaticSinkAttention` | `model_executor/layers/attention/static_sink_attention.py` | `query`、`key`、`value`、`output_shape` |  | |
| `Conv2dLayer` | `model_executor/layers/conv.py` | `x` | K3 | |
| `Conv3dLayer` | `model_executor/layers/conv.py` | `x` |  | |
| `ConvLayerBase` | `model_executor/layers/conv.py` | 任意 |  | |
| `FusedMoEModularMethod` | `model_executor/layers/fused_moe/fused_moe_modular_method.py` | 任意 |  | |
| `GroupedTopk` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | `hidden_states`、`gating_output`、`e_score_correction_bias` |  | |
| `UnquantizedFusedMoEMethod` | `model_executor/layers/fused_moe/unquantized_fused_moe_method.py` | `layer`、`x`、`topk_weights`、`topk_ids`、`shared_experts`、`shared_experts_input` | DSV4、DSV4.1、Muse | |
| `FusedMMInputNorm` | `model_executor/layers/fusion/mm_input_norm.py` | `pixel_values`、`visual_dtype` | DSV4.1 | |
| `HpcRopeNorm` | `model_executor/layers/hpc/rope_norm.py` | `qkv`、`layer_name` |  | |
| `GemmaRMSNorm` | `model_executor/layers/layernorm.py` | `x`、`residual` |  | |
| `LayerNorm` | `model_executor/layers/layernorm.py` | `x` | GLM-5.3 | |
| `RMSNorm` | `model_executor/layers/layernorm.py` | `x`、`residual` | GLM-5.3、DSV4、DSV4.1、K3、Muse | |
| `RMSNormGated` | `model_executor/layers/layernorm.py` | `x`、`z` |  | |
| `ChunkGatedDeltaRule` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `q`、`k`、`v`、`g` 等 13 个 |  | |
| `Mixer2RMSNormGated` | `model_executor/layers/mamba/mamba_mixer2.py` | `x`、`gate` |  | |
| `HCHeadOp` | `model_executor/layers/mhc.py` | 任意 | DSV4 | |
| `MHCFusedPostPreOp` | `model_executor/layers/mhc.py` | `x`、`residual`、`post_layer_mix`、`comb_res_mix` 等 16 个 | DSV4 | |
| `MHCPostOp` | `model_executor/layers/mhc.py` | `x`、`residual`、`post_layer_mix`、`comb_res_mix` | DSV4、DSV4.1 | |
| `MHCPreDelayedOp` | `model_executor/layers/mhc.py` | `residual`、`fn`、`hc_scale`、`hc_base` 等 17 个 | DSV4.1 | |
| `MHCPreOp` | `model_executor/layers/mhc.py` | `residual`、`fn`、`hc_scale`、`hc_base` 等 12 个 | DSV4 | |
| `MiniMaxText01RMSNormTP` | `model_executor/layers/minimax_rms_norm/rms_norm_tp.py` | 任意 |  | |
| `QuantFP8` | `model_executor/layers/quantization/input_quant_fp8.py` | `x`、`scale`、`scale_ub`、`use_triton` | GLM-5.3 | |
| `RocmSparseAttnIndexer` | `model_executor/layers/rocm_paged_mxfp4_indexer.py` | `hidden_states`、`q_quant`、`k`、`weights` | DSV4、DSV4.1 | |
| `BailingMRotaryEmbedding` | `model_executor/layers/rotary_embedding/bailing_mrope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `RotaryEmbedding` | `model_executor/layers/rotary_embedding/base.py` | `positions`、`query`、`key` | DSV4、DSV4.1、Muse | |
| `RotaryEmbeddingBase` | `model_executor/layers/rotary_embedding/base.py` | 任意 |  | |
| `ApplyRotaryEmb` | `model_executor/layers/rotary_embedding/common.py` | `x`、`cos`、`sin` | K3 | |
| `DeepseekScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `DeepseekV4ScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | `positions`、`query`、`key`、`offsets`、`inverse` |  | |
| `DynamicNTKAlphaRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_alpha_rope.py` | `positions`、`query`、`key` |  | |
| `DynamicNTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `Ernie4_5_VLRotaryEmbedding` | `model_executor/layers/rotary_embedding/ernie45_vl_rope.py` | `positions`、`query`、`key` |  | |
| `FourierRotaryEmbedding` | `model_executor/layers/rotary_embedding/fope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `Gemma4RotaryEmbedding` | `model_executor/layers/rotary_embedding/gemma4_rope.py` | `positions`、`query`、`key` |  | |
| `LinearScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/linear_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `Llama3RotaryEmbedding` | `model_executor/layers/rotary_embedding/llama3_rope.py` | `positions`、`query`、`key` |  | |
| `Llama4VisionRotaryEmbedding` | `model_executor/layers/rotary_embedding/llama4_vision_rope.py` | `query`、`key` |  | |
| `MRotaryEmbedding` | `model_executor/layers/rotary_embedding/mrope.py` | `positions`、`query`、`key`、`offsets` |  | |
| `NTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/ntk_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `YaRNScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/yarn_scaling_rope.py` | `positions`、`query`、`key` |  | |
| `SparseAttnIndexer` | `model_executor/layers/sparse_attn_indexer.py` | `hidden_states`、`q_quant`、`k`、`weights` | GLM-5.3、DSV4、DSV4.1、K3 | |
| `FusedRMSNormGated` | `third_party/flash_linear_attention/ops/kda.py` | `x`、`g`、`residual`、`prenorm`、`residual_in_fp32` | K3 | |

### 6.2 `pluggable_layers/`：通用的层类，39 个

都在 `vllm/model_executor/layers/` 下。其中 25 个被重点模型的代码写到。13 个没有自己的 `forward`（router 和只当基类用的），按 2.5 第 5 条先不接。

| 类 | 在 vLLM 的哪个文件 | `forward` 的参数 | 哪些重点模型写到 | AKLR |
|---|---|---|---|---|
| `SubstitutedRoutedExperts` | `model_executor/layers/fused_moe/expert_substitution.py` | 任意 |  | |
| `RoutedExperts` | `model_executor/layers/fused_moe/routed_experts.py` | 任意 | DSV4、DSV4.1、K3、Muse、M3 | |
| `AiterSharedRoutedFusedMoERouter` | `model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` | 没有自己的 `forward` |  | |
| `BaseRouter` | `model_executor/layers/fused_moe/router/base_router.py` | 没有自己的 `forward` | Muse | |
| `CPURouter` | `model_executor/layers/fused_moe/router/cpu_router.py` | 没有自己的 `forward` |  | |
| `CustomRoutingRouter` | `model_executor/layers/fused_moe/router/custom_routing_router.py` | 没有自己的 `forward` |  | |
| `FusedMoERouter` | `model_executor/layers/fused_moe/router/fused_moe_router.py` | 没有自己的 `forward` | K3、Muse | |
| `FusedTopKBiasRouter` | `model_executor/layers/fused_moe/router/fused_topk_bias_router.py` | 没有自己的 `forward` |  | |
| `FusedTopKRouter` | `model_executor/layers/fused_moe/router/fused_topk_router.py` | 没有自己的 `forward` |  | |
| `GateLinear` | `model_executor/layers/fused_moe/router/gate_linear.py` | `x` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `GroupedTopKRouter` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | 没有自己的 `forward` |  | |
| `RoutingSimulatorRouter` | `model_executor/layers/fused_moe/router/routing_simulator_router.py` | 没有自己的 `forward` | K3、Muse | |
| `ZeroExpertRouter` | `model_executor/layers/fused_moe/router/zero_expert_router.py` | 没有自己的 `forward` | K3、Muse | |
| `MoERunner` | `model_executor/layers/fused_moe/runner/moe_runner.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | K3、Muse | |
| `MoERunnerInterface` | `model_executor/layers/fused_moe/runner/moe_runner_interface.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | K3、Muse | |
| `ColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse | |
| `DCPGroupColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3 | |
| `KimiK3MergedQKVGateLinear` | `model_executor/layers/linear.py` | `input_` | K3 | |
| `LinearBase` | `model_executor/layers/linear.py` | 没有自己的 `forward` | GLM-5.3、DSV4、DSV4.1、K3、Muse | |
| `MergedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `MinimaxM3QKVParallelLinearWithIndexer` | `model_executor/layers/linear.py` | `input_` | M3 | |
| `QKVParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4.1、K3、Muse、M3 | |
| `ReplicatedLinear` | `model_executor/layers/linear.py` | `x` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `RowParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `StackedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DSV4、DSV4.1 | |
| `LogitsProcessor` | `model_executor/layers/logits_processor.py` | `lm_head`、`hidden_states`、`embedding_bias`、`skip_gather` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `GatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/base.py` | 没有自己的 `forward` | K3 | |
| `KimiGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | `hidden_states`、`positions` | K3 | |
| `_KimiGDNMergedColumnParallelLinear` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | `input_` | K3 | |
| `OlmoHybridGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` | `hidden_states` |  | |
| `QwenGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `hidden_states` |  | |
| `BailingMoELinearAttention` | `model_executor/layers/mamba/linear/bailing_linear_attn.py` | `hidden_states`、`output`、`positions` |  | |
| `LinearAttention` | `model_executor/layers/mamba/linear/base.py` | 没有自己的 `forward` |  | |
| `MambaMixer2` | `model_executor/layers/mamba/mamba_mixer2.py` | `hidden_states`、`mup_vector` |  | |
| `ShortConv` | `model_executor/layers/mamba/short_conv.py` | `hidden_states`、`output` |  | |
| `MultiHeadLatentAttentionWrapper` | `model_executor/layers/mla.py` | `positions`、`hidden_states`、`llama_4_scaling`、`skip_o_proj` | GLM-5.3、K3 | |
| `VitMropeSetup` | `model_executor/layers/rotary_embedding/mrope_vit_setup.py` | `inv_freq_t`、`inv_freq_h`、`inv_freq_w`、`grid_thw`、`spatial_merge_size` |  | |
| `ParallelLMHead` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |
| `VocabParallelEmbedding` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DSV4、DSV4.1、K3、Muse、M3 | |

### 6.3 `models/`：重点模型

每个重点模型在 vLLM 0.35.0 里的架构名，和 ROCm 上用的模型类（文件相对 `vllm/models/`）。架构名就是 `models/` 下登记时用的名字。

| 模型 | 架构名 | ROCm 上的模型类 | vLLM 自带的 AMD mono | AKLR |
|---|---|---|---|---|
| GLM-5.2、GLM-5.3 | `GlmMoeDsaForCausalLM` | `DeepseekV32ForCausalLM`，`deepseek_v32/amd/model.py` | 没有 | |
| DeepSeek-V4 Flash | `DeepseekV4ForCausalLM` | `DeepseekV4ForCausalLM`，`deepseek_v4/amd/model.py` | 有 | |
| DeepSeek-V4.1 Flash | `DeepseekV41ForCausalLM` | `DeepseekV41ForCausalLM`，`deepseek_v41/amd/vl_model.py` | 有 | |
| Kimi-K3 | `KimiK3ForConditionalGeneration`，里面的文本模型是 `KimiLinearForCausalLM` | `KimiK3ForConditionalGeneration`，`kimi_k3/amd/model.py`；`KimiLinearForCausalLM`，`kimi_k3/amd/linear.py` | 有 | |
| Kimi-K3.1 | `KimiK31ForConditionalGeneration`，文本模型同上 | 和 Kimi-K3 是同一个类 | 有 | |
| Muse | `MuseSparkForConditionalGeneration` | `MuseSparkForConditionalGeneration`，`muse_spark/amd/multimodal.py` | 有 | |
| MiniMax-M3 | `MiniMaxM3SparseForCausalLM`、`MiniMaxM3SparseForConditionalGeneration` | 同名的两个类，`minimax_m3/amd/model.py` | 有 | |

草稿模型是另外的架构名，要另外登记：

| 模型 | 草稿模型的架构名 | ROCm 上的类 | 被编译 |
|---|---|---|---|
| GLM-5.2、GLM-5.3 | `DeepseekV32MTPModel` | `DeepseekV32MTP`，`deepseek_v32/amd/mtp.py` | 否 |
| DeepSeek-V4 Flash | `DeepSeekV4MTPModel`、`DSparkDraftModel` | `DeepSeekV4MTP`，`deepseek_v4/amd/mtp.py`；`DSparkDeepseekV4ForCausalLM`，`deepseek_v4/amd/dspark.py` | 否 |
| DeepSeek-V4.1 Flash | `DSparkV41DraftModel` | `DSparkDeepseekV4ForCausalLM`，`deepseek_v41/amd/dspark.py` | 否 |
| Kimi-K3、Kimi-K3.1 | `KimiK3MTPModel` | `KimiK3MTP`，`kimi_k3/amd/mtp.py` | 否 |
| Muse | `MuseSparkDSparkModel` | `MuseSparkDSparkForCausalLM`，`muse_spark/amd/dspark.py` | 是 |
| MiniMax-M3 | `MiniMaxM3MTP`、`DSparkMiniMaxDraftModel` | `MiniMaxM3MTP`，`minimax_m3/amd/mtp.py`；`MiniMaxM3DSparkForCausalLM`，`minimax_m3/common/dspark.py` | MTP 否，DSpark 是 |

模型自己的算子类和层类：vLLM 放在这个模型目录里的，和重点模型用到的老文件里的。它们能用换算子类、换层的类的办法换进 vLLM，代码放在 `models/` 下这个模型的目录里。

| 模型 | 算子类 | 层类 |
|---|---|---|
| GLM-5.2、GLM-5.3 | | `DeepSeekV2FusedQkvAProjLinear`，在老的 `model_executor/models/deepseek_v2.py` 里 |
| DeepSeek-V4 Flash | | `DeepseekV4HeterogeneousSharedRoutedExperts`、`DeepseekV4GroupedWoA`、`DeepseekV4CompressorKVScoreLinear` |
| DeepSeek-V4.1 Flash | `Gfx942SparseAttnIndexer` | 用 DeepSeek-V4 Flash 的那三个 |
| Kimi-K3、Kimi-K3.1 | | `KimiK3DeltaAttention`、`ROCmLatentMoERunner`、`KimiRoutedInputLinear`、`KimiK3MultiHeadLatentAttentionWrapper` |
| Muse | `MuseSparkUnquantizedFusedMoE` | `MuseMoERunner`、`MuseSparkRoutedExperts`、`MuseSparkQKVOGateParallelLinear`、`MuseSparkConsolidatedRoutedExperts`、`MuseSparkRouter`（没有自己的 `forward`） |
| MiniMax-M3 | | |

- 主模型在 ROCm 上默认都不被编译（第 4 节）。
- GLM-5.2 和 GLM-5.3 是同一个架构名。按架构名登记，两个模型会一起换掉，要在模型类里自己区分。
- 类和文件是在 vLLM 0.35.0 的 ROCm 镜像里查的。哪个模型对应哪个架构名：GLM-5.2、DeepSeek-V4、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 来自 vLLM 的文档；GLM-5.3 和 DeepSeek-V4.1 Flash 是按名字和旁证推的，没有读模型的 `config.json`。哪个模型默认用哪个草稿模型，没有核实。

## 7 附：vLLM 官方支持的 plugin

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

## 8 附：main 上 vLLM 的 38 个挂点

按现在的方案看（根据 2026-12-11 的调研归的类，没有重新逐个读代码）：

| 归类 | 个数 | 怎么处理 |
|---|---|---|
| 直接符合 | 2（Kimi-K3 的 `kda_core`、`attn_res`） | 可以搬 |
| 想做的事合理，接法不行：算子跨了 vLLM 的几个函数，用几个挂点传状态 | 23 | 放进 `models/` 下这个模型的目录里重做。其中不少 vLLM 0.35.0 自己已经做了，不用重做 |
| 把 vLLM 通用的 GEMM 改走 aiter | 5 | 删，这是 `aiter/` 的事 |
| 不是算子：发通知、改元数据、改多卡通信 | 8 | 删，大多是为了配合上面 23 个才存在的 |

另有 2 个挂点没算在 38 个里：Kimi-K3 的 `layer_post` 用自己写的 `graph_route` 声明的，没有归类。

main 在 vLLM 上只做了 Kimi-K3 和 Muse，没有给 GLM-5.3 做专门的东西。
