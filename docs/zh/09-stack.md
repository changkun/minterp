# 9. 从业者的工具栈

脚本：[`scripts/stack.py`](../../scripts/stack.py) · 测试：[`tests/test_stack.py`](../../tests/test_stack.py) · 结果：[`runs/stack/`](../../runs/stack/)

本仓库自己写了钩子（hook）、logit 透镜（logit lens）、修补（patch）、字典（dictionary）和引导（steering），为的是不把任何东西藏起来。每一部分都有专做这件事的现有库。这一步把各部分对应到这些库，并在[第 8 步](08-limits.md)的公开模型上运行其中一个库，检查它给出的数是否相同。

这篇笔记遵守两条规则。第一，下面的每个调用都在 2026 年 11 月 21 日查阅过：查的是库的文档，只有 `decompose_resid`、`logit_attrs`、`logit_lens` 以及 `fwd_hooks` 参数和它的钩子函数，查的是已安装包中的文档字符串和函数签名。`AutoModelForCausalLM.from_pretrained` 是运行过的，没有查阅。第二，表中每一行都注明这个调用是在这里运行过，还是只查阅过。库注明了版本的，这里给出版本。circuit-tracer 查阅的是它的 main 分支（最新的标签是 v0.5.3）；TransformerLens 和 nnsight 的文档网站没有说明它们描述的是哪个版本。

第一条规则的必要，在写这篇笔记时就显出来了。在 TransformerLens 3 之前写成的教程，用 `HookedTransformer.from_pretrained` 加载模型。TransformerLens 的 README 说，这一用法“已在 TransformerLens 4.0 中移除”（was removed in TransformerLens 4.0）；迁移指南则说，导入这个类会报错。取代它的是 `TransformerBridge`。

## 对照表

| 本仓库中 | 库 | 文档所写的调用 | |
|---|---|---|---|
| `Tap`：记录模块的输出，或替换它 | PyTorch 2.15 | `module.register_forward_hook(hook)`：钩子接收 `(module, args, output)`，可以返回另一个输出。`register_forward_pre_hook(hook)`：钩子接收 `(module, args)`，即位置参数，可以返回另一组参数。两者都返回带 `remove()` 的句柄。 | 运行过：`Tap` 用的就是它 |
| `with Tap(model) as tap: model(tokens)` | TransformerLens 4.4.0 | `bridge = TransformerBridge.boot_transformers(name)`，然后 `logits, cache = bridge.run_with_cache(tokens)` | 运行过，`hf_model=` 和 `tokenizer=` 取自磁盘上的文件 |
| `tap["resid", i]` | | `cache["blocks.{i-1}.hook_resid_post"]`，以及对应 `tap["resid", 0]` 的 `cache["hook_embed"]` | 运行过 |
| `tap["attn", i]`、`tap["mlp", i]` | | `cache["blocks.{i-1}.hook_attn_out"]`、`cache["blocks.{i-1}.hook_mlp_out"]` | 运行过 |
| `tap["heads", i]` | | `cache["blocks.{i-1}.attn.hook_z"]`：输出投影的输入，按头分开 | 运行过 |
| `attention.patterns` | | `cache["blocks.{i-1}.attn.hook_pattern"]` | 运行过 |
| `lens.decode` | | `cache.logit_lens()`，作用于 `cache.accumulated_resid(...)` | 查阅过 |
| `lens.attribute`，在每个块（block）内把各个头的部分相加 | | `cache.decompose_resid(pos_slice=-1, return_labels=True)` 和 `cache.logit_attrs(stack, tokens=..., incorrect_tokens=..., pos_slice=-1)` | 运行过，有一处要注意，见下文 |
| `Tap(model, edit=...)`、`patch.run`、`steer.steered` | | `bridge.run_with_hooks(tokens, fwd_hooks=[(name, fn)])`，其中 `fn(activation, hook)` 返回激活，而且它的第二个参数必须叫 `hook` | 运行过，只用在一处的残差流（residual stream）上 |
| 同上，但没有自己的一套名字 | nnsight 0.8.3 | `model = TransformersModel(name, task='text-generation', ...)`；在 `with model.trace(prompt):` 之内，读取用 `model.transformer.h[-1].output.save()`，写入用 `model.transformer.h[0].output[:] = 0`，最后取 `model.lm_head.output.save()`。这些是 GPT-2 的路径，即快速入门里的例子。 | 查阅过 |
| `probe.fit` | 这里没有指名 | 在记录下的激活上做岭回归或逻辑回归 | 既未运行，也未查阅 |
| `sae.SAE`、`encode`、`decode` | SAELens 6.56.1 | `sae = SAE.from_pretrained(release=..., sae_id=...)`、`sae.encode(activations)`、`sae.decode(features)` | 查阅过 |
| `sae.train` | | `LanguageModelSAETrainingRunner(LanguageModelSAERunnerConfig(..., sae=TopKTrainingSAEConfig(k=..., d_in=..., d_sae=...))).run()` | 查阅过 |
| `attribute.through` | circuit-tracer | `circuit-tracer attribute --prompt ... --transcoder_set ...`，加上 `--graph_output_path`，或者加上 `--slug` 和 `--graph_file_dir`：得到一张图，表示转码器（transcoder）的特征（feature）、误差节点（error node）、token 与 logit 之间的直接效应 | 查阅过 |
| `minllm.pretrained.load_model` | transformers 5.24.0 | `AutoModelForCausalLM.from_pretrained(folder)` | 运行过 |

表中 TransformerLens 的六个名字，有五个是旧名，它把旧名保留为别名；`attn.hook_pattern` 已经是规范名。TransformerLens 的文档页《TransformerBridge Model Structure》要求新代码使用规范名：`embed.hook_out`、`blocks.{i}.hook_out`、`blocks.{i}.attn.hook_out`、`blocks.{i}.mlp.hook_out` 和 `blocks.{i}.attn.o.hook_in`。在只经过包装的模型上，钩子函数从 `hook.name` 得到的是规范名。开启兼容模式后，这里试过的四个名字中，有两个传给钩子函数的是别名。

关于这些调用，文档还说了以下几点：

- **TransformerLens** 说它能加载“140 多个架构系列中的 15,000 多个开源语言模型”（15,000+ open source language models across 140+ architecture families）。它的注册表文件列出 15,753 个模型，其中 1,204 个经过验证，`Qwen/Qwen2.5-0.5B-Instruct` 就在这些经过验证的模型之中。包装后的模型保留公开的权重。`bridge.enable_compatibility_mode()` 把归一化折叠进权重，对权重做中心化，并把注意力的值偏置移进它的输出偏置；已移除的那个类默认就是这样做的。
- **nnsight** 包装模型时不改任何名字，所以路径取决于模型。transformers 构建出的公开模型，块在 `model.layers` 之下，没有 `transformer.h`。在追踪（trace）中读取的值必须用 `.save()` 保存，否则追踪结束后它就不存在。nnsight 的快速入门提醒：在 transformers 5 中，块返回的是张量本身，而注意力模块仍然返回元组，所以从旧代码照抄来的索引 `[0]` 会不声不响地取到批次中的第一个提示词（prompt）。
- **SAELens** 说它的字典是标准的 PyTorch 模块，适用于任何来源的激活。它把 BatchTopK、JumpReLU 和 Matryoshka BatchTopK 列为最先进的设计，把第 5 步的普通 top-k 字典列在旧版设计之中。
- **circuit-tracer** 用转码器实现 Ameisen 等（2025）的归因图（attribution graph）：转码器代替 MLP，每层一个，或者跨越多层。第 6 步用的是流上的字典，以及两次运行之间的梯度。circuit-tracer 的 README 列出的转码器，针对的是 Gemma 2 和 3、Llama 3.1 和 3.2、Qwen 3 以及 GPT-OSS 的某些规模，第 8 步的公开模型不在其中。circuit-tracer 把 transformers 限定在 5 以下的版本，默认建立在已移除的 `HookedTransformer` 之上，所以需要自己单独的环境，与这张表里的版本分开。

## 运行其中一个库

```sh
uv run --with transformer-lens==4.4.0 --with transformers==5.24.0 scripts/stack.py
```

这个库不是本仓库的依赖。`--with` 只在运行这一条命令时把它临时装进项目，这里用的是生成记录时的版本。脚本从同样的文件加载公开模型，一次用 minllm 的加载器，一次用 transformers，比较两者，再把 transformers 的模型包装进 `TransformerBridge`。两边输入的 token id 相同：第一种句式 132 个干净（clean）提示词中的前 16 个，其中第一个名字是 Lily 的有 11 个，是 Tom 的有 5 个。

| 比较的对象 | 任一元素上的最大绝对差 | 元素绝对值的最大值 |
|---|---|---|
| logit：minllm 的加载器与 transformers，包装前 | 0.00008 | 21.4 |
| logit：库与 minterp | 0.00008 | 21.4 |
| logit：库与包装前的 transformers | 0.00008 | 21.4 |
| 嵌入 | 0 | 0.07 |
| 第 1、12、24 块之后的流 | 0.0002，在第 24 块之后 | 第 24 块之后为 40；第 12 块之后为 1,394，出现在第一个 token 上（其余位置为 12） |
| 这几个块中注意力和 MLP 写入的量 | 0.0001 | 63 |
| 这几个块的各个头，在输出投影的输入处 | 0.00002 | 6 |
| 这几个块的注意力权重 | 0.000007 | 1 |

包装会就地改动 transformers 的模型。为了给出注意力权重，库用它自己的注意力取代 transformers 的注意力，计算时用的是 transformers 的投影层：库的代码里写着，它“逐步重新实现注意力”（reimplements attention step-by-step）。未包装的模型做一次前向计算（forward pass），调用 transformers 的 24 个注意力模块共 24 次；包装后的模型做一次前向计算，调用它们 0 次。实际运行的 MLP 仍是 transformers 自己的，调用 24 次。logit 变化了 0.00008。所以这里相互一致的，一方是 minllm 的前向计算，另一方是 transformers 的模块加上库的注意力；此外一致的还有名字的对应。

有两种干预，用两种方式各做一遍，结果相同，都取 16 个提示词上的均值。在第 12 块之后的施动者（即做动作的那个名字）处，把翻转（flipped）运行的流放进干净运行：logit 差（logit difference）用 `patch.run` 从 +6.552 变为 −7.431，用 `run_with_hooks` 也变为 −7.431。如果改为在同一处加上两次运行在那里的流之差的一半，每个提示词一个向量，那么用 `steer.steered` 得到 +0.087，用库也得到 +0.087。

**有一个辅助函数需要小心。** `cache.logit_attrs` 把 logit 差拆分到嵌入以及每个块的注意力和 MLP 上，在这里共 49 个部分。第 1 步的 `lens.attribute` 把每个注意力再按头拆开，一共 361 个部分；为了比较，脚本把同一个块内各个头的部分相加。这样得到的 49 个和，加起来等于 logit 差 +6.552。在原样的公开权重上，库的 49 个部分加起来是 +0.793。

这个辅助函数把每个部分除以最终归一化的尺度，不计归一化学到的增益。各维度上的增益从 −0.01 到 16.8 不等，所以得到的结果并不是正确结果的重新缩放：单个部分最多相差 5.04（单位是 logit）。如果先把拆出的那组向量乘以增益，再调用辅助函数，它的各部分加起来就是 +6.552，并且逐个部分与 minterp 的一致，相差在 0.00002 以内。兼容模式把增益折叠进反嵌入（unembedding）；在那里，对两个 logit 之差，这个辅助函数不加改动就是对的：+6.552，逐个部分相差在 0.00002 以内。

所以，这个辅助函数假定权重已经折叠，而包装后的模型除非明确要求，否则不折叠权重。库在文档里写了这一点，只是没有写在这个辅助函数的说明中。库的文档页《Compatibility Mode》把直接 logit 归因（direct logit attribution）列为需要这种模式的分析之一：“原始的 HF 权重会产生不同的（错误的）归因”（raw HF weights produce different (wrong) attributions）。辅助函数自己的文档字符串对此只字未提，在未折叠的权重上运行时也不打印任何东西。在这里发现问题的，是第 1 步检查自己的代码时用的那项检查：各部分加起来必须等于整体。

**这种模式还改变别的数。** 它也对反嵌入做中心化。这样一来，logit 与按公开权重算出的 logit 最多相差 5.33。在每个提示词的每个位置上，这个差对整个词表是同一个常数：兼容模式减去了那里按公开权重算出的 logit 的均值。这个均值是负的，在这里介于 −5.33 到 −0.25 之间，在最后一个位置上为 −4.19 到 −3.06，所以兼容模式下的 logit 高出同样的量。对数概率相差在 0.0001 以内，两个 logit 之差不变。对单个 token 的 logit，辅助函数的各部分加起来等于中心化后的 logit：对正确的名字，取 16 个提示词上的均值，结果是 22.48，而按公开权重算出的 logit 是 18.91。

表中名字的对应，则是在公开的权重上比较的。在兼容模式下，第 12 块的 `hook_z` 与 `tap["heads", 12]` 最多相差 1.3，而它最大的元素是 2.9。这个差在每个提示词、每个位置上都是同一个向量，大小与这个块的值偏置相同；兼容模式已把值偏置移进输出偏置。注意力和 MLP 写入的量仍和之前一样一致。在兼容模式下，库连 MLP 也自己计算：transformers 自己的 MLP 被调用 0 次。

## 这一步不能说明什么

- **“其他库也给出这些数”这一点。** 只运行了 TransformerLens。nnsight、SAELens 和 circuit-tracer 那几行，是它们的文档上写的内容。
- **完全独立的另一种实现。** 只经过包装时，库运行的是 transformers 自己的块、归一化和 MLP，注意力则由库用 transformers 的权重自己计算。一致的是 minllm 的前向计算与这种混合，再加上名字的对应。
- **哪个库用得最多**，或者哪个库最适合做什么。
- **以后的版本。** 这些调用是在 2026 年 11 月 21 日查阅的。记录中有三个版本，其余的在表中。有两个文档网站没有注明版本；上面的命令之所以固定版本，是因为最新的 transformers 正好在生成记录的当天发布。
- **模型一角以外的部分。** 一个模型；一种句式的前 16 个提示词，第一个名字只有两种；24 个块中的 3 个；在 CPU 上用 32 位浮点数计算。通过库编辑的只有一处的流：注意力、MLP 和头都没有编辑，也没有按头做归因。
- **兼容模式下三项检查以外的情形。** 在兼容模式下只看了归因之和、logit，以及第 12 块之后的各个量。
- **经由库重做的整个第 8 步。** 这里没有训练字典，也没有通过潜变量（latent）做任何归因。
- **以字符串传入的文本。** 脚本传入的是 token id。对这个模型，库的分词器不会给字符串加上开头的 token，而本仓库给每个提示词的开头都放上 `<|endoftext|>`。

## 练习

1. 用 `run_with_hooks` 在公开模型上重做第 8 步按位置和深度的修补，所用提示词与 `runs/patch/patch-qwen.json` 相同，并比较结果。深度 0 是 `hook_embed`。
2. 用 nnsight 写出同样的修补，写在文件或交互式笔记本的单元格里，不要用管道传给解释器，因为追踪会读取它自己的源代码。公开模型的块是 `model.model.layers[i]`。
3. 用 SAELens 在故事模型第 4 块之后的流上训练第 5 步的字典，一次用 top-k，一次用 BatchTopK。表中的运行器接受 TransformerLens 或 transformers 能加载的模型，而这两者都不能加载故事模型：SAELens 的文档（《Extending SAELens》）指向 `SAETrainer`，激活由你自己提供。第 6 步的共享潜变量在两个字典中都会出现吗？第 8 步用本仓库自己的代码训练批 top-k（batch top-k）字典，没有用 Bussmann 等（2024）的辅助损失，所以它的答案不一定与库的相同。
4. 通过库按头拆分 logit 差：先调用 `bridge.set_use_attn_result(True)`，再调用 `cache.get_full_resid_decomposition(expand_neurons=False, pos_slice=-1, return_labels=True)`，然后对乘以增益之后的那组向量调用 `cache.logit_attrs`。把库按头得到的部分与 `lens.attribute` 的比较。
5. 在单独的环境中，从 circuit-tracer 的克隆出发，挑一个它有转码器的模型，追踪第 1 步的提示词。其中一些模型需要访问令牌。有没有表示名字类别的特征？

## 参考文献

文档（2026 年 11 月 21 日查阅）：

- PyTorch 2.15，《[torch.nn.Module](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)》：`register_forward_hook` 与 `register_forward_pre_hook`。
- TransformerLens 4.4.0：[README](https://github.com/TransformerLensOrg/TransformerLens)、《[Migrating to TransformerLens 4.0](https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html)》、《[Migrating to TransformerLens 3](https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v3.html)》、讲钩子名字的《[TransformerBridge Model Structure](https://transformerlensorg.github.io/TransformerLens/content/model_structure.html)》，以及《[Compatibility Mode](https://transformerlensorg.github.io/TransformerLens/content/compatibility_mode.html)》。
- nnsight 0.8.3：[快速入门](https://nnsight.net/getting-started/quickstart/)。
- SAELens 6.56.1：[文档](https://decoderesearch.github.io/SAELens/v6.56.1/)、《[Training SAEs](https://decoderesearch.github.io/SAELens/v6.56.1/training_saes/)》与《[Extending SAELens](https://decoderesearch.github.io/SAELens/v6.56.1/extending_saelens/)》。
- circuit-tracer，main 分支：[README](https://github.com/decoderesearch/circuit-tracer)。

论文：

- Fiotto-Kaufman 等（2024），《[NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals](https://arxiv.org/abs/2407.14561)》。
- Ameisen 等（2025），《[Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)》。
- Bussmann、Leask 与 Nanda（2024），《[BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410)》。批 top-k 字典；训练时用的辅助损失与 top-k 字典相同，针对停止激活的潜变量。
