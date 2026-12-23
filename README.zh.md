# 动手学可解释性

拆解一个自己训练的语言模型

可解释性研究神经网络内部发生了什么。本书以最简的方式，带你把它的方法走一遍，所用的语言模型小到能在笔记本电脑上训练。全书围绕模型会做的一件事，用观察网络内部的常用方法一路追查下去。这些方法是读取激活、探针（probe）、修补（patch）、回路（circuit）、稀疏自编码器（sparse autoencoder，SAE）与引导（steering）。激活就是模型在得出答案的途中算出的各个数。本书写给会读 Python 的程序员，这个领域的术语，笔记会在第一次用到时解释。

模型是姊妹篇《[从零实现语言模型](https://github.com/changkun/minllm)》中的故事模型，那本书的代码 minllm 用 20 分钟训练出它。它有 8 个块，也就是 8 层，每块有 6 个注意力头，共 1400 万参数。给它下面这段文本：

    One day, Lily and Tom were playing in the garden. Lily said hello to

它认为下一个词是 `" Tom"` 的概率为 0.99。没有人为此写过规则。本书的问题是模型怎样做到这一点。各步按一定的次序追问这个问题。每一步能支持的主张都比前一步更强，也都需要前一步的发现。

唯一的机器学习依赖是 PyTorch。探针、修补和自编码器都在这里写成，放在 minterp 包中，多数步骤只有几百行。模型代码和分词器来自 minllm，分词器把文本切成模型读取的小段。本书对 minllm 不做任何改动。每一次观察模型内部都通过钩子（hook）进行，钩子是模型的某个部件运行时由 PyTorch 调用的函数。第 9 步还会在这些代码旁边运行另一个库，这个库只为一条命令临时安装。

## 步骤

每一步都有一篇解释它的笔记、实现它的代码、检查笔记所述内容的测试，以及保存下来的结果。笔记中的每个数都从这些结果中读出。

| | 步 | 能支持的主张 | 构建了什么 |
|---|---|---|---|
| 1 | [读取](docs/zh/01-read.md) | 答案在这里看得见 | 任务及其指标，记录残差流（residual stream，每个 token 的一个向量，每个块都往上面加东西）的钩子，在每个块之后解码的流，以及把最终答案拆成每个头和每个 MLP 写入的部分 |
| 2 | [探针](docs/zh/02-probe.md) | 答案在这里可以读出 | 在两个名字的位置和最后一个位置上、为每个深度训练的线性读出器；以及几组对照，用来表明读出器的得分不能说明什么 |
| 3 | [修补](docs/zh/03-patch.md) | 模型需要这个部件 | 把一次运行的激活放进另一次运行：先按块与位置，再按头；以及另一次运行选哪一种，结果会有什么不同 |
| 4 | [回路](docs/zh/04-circuit.md) | 这些部件以这种方式完成任务 | 第 1 步与第 3 步找到的头读取什么、写入什么，哪个头经由哪个头起作用，以及把这组头一起修补，与其余的头和随机集合比较 |
| 5 | [特征](docs/zh/05-features.md) | 可以用这些单元描述模型 | 流上的稀疏自编码器，它把流改写成许多单元中少数几个激活的单元，这些单元称为潜变量（latent）：它重建了什么，换上它会让模型付出多少代价，它的潜变量在什么上激活，以及第 4 步机制所用的东西，在它里面有没有对应的单元 |
| 6 | [特征回路](docs/zh/06-feature-circuit.md) | 用这些单元表述的机制 | 用梯度把答案归因到各个潜变量，再实际修补这些潜变量来核对，并与第 4 步的否决头（veto head）放在一起比较 |
| 7 | [引导](docs/zh/07-steer.md) | 凭这个描述就能改变行为 | 把第 2、3、6 步得到的方向在一个位置加到流上：剂量、对照、效果，以及其他变化 |
| 8 | [局限](docs/zh/08-limits.md) | 这部分结论在另一个模型上也成立 | 前七步中在两个模型上都相同的结果，在第三个模型上、换用其他字典（dictionary，即重新训练的稀疏自编码器）和一种较新的字典时是否依然相同；再把同一个任务放到一个 5 亿参数的公开模型上，一直查到它的各个头 |
| 9 | [常用工具库](docs/zh/09-stack.md) | 另一个库给出同样的数 | 把每一部分对应到专做这件事的现有库；每个调用都在注明的日期查阅过文档；并让其中一个库与本仓库自己的代码并排运行 |

每篇笔记都以它的发现不能说明什么结尾，下一步就从那里出发。

## 你训练的模型会不一样

笔记报告的两个模型只在训练运行的随机种子上不同，也就是训练的随机起点不同。你的模型又会不同：哪个头做什么，不由配方决定。所以没有哪个脚本把某个头或某个位置写死在代码里。每个脚本都自己找出它们，笔记则说明哪些发现在两个模型中相同、哪些不同。第 8 步把第三个模型与这两个并列。

## 方法的来龙去脉

笔记讲的是方法做什么，以及它在这里发现了什么。《[AI Alignment](https://alignment.latere.site)》的第七部分讲每种方法从哪里来，背后的论文测了什么，以及它对安全方面的主张能支撑到什么程度。本书各步依循那一部分的各章：

| 步 | 章 |
|---|---|
| 1 至 3 | [Questions and methods](https://alignment.latere.site/en/inside/01-questions-and-methods.html) |
| 5 | [Superposition and features](https://alignment.latere.site/en/inside/02-superposition-and-features.html) |
| 4 与 6 | [Circuits](https://alignment.latere.site/en/inside/03-circuits.html) |
| 2 与 7 | [Representations and steering](https://alignment.latere.site/en/inside/04-representations-and-steering.html) |
| 8 | [Limits of inspection](https://alignment.latere.site/en/inside/05-limits-of-inspection.html) |

## 快速开始

你需要 git 和 [uv](https://docs.astral.sh/uv/)。uv 会安装 PyTorch 等依赖；如果没有 Python 3.12 或更新的版本，它也会装上。第 1 至 7 步约占 3 GB 磁盘空间，第 8 步和第 9 步所用的公开模型另占 1 GB。下面的时间在一台 MacBook Pro（M5 Pro，64 GB 内存）的 GPU 上测得。代码依次选用 NVIDIA GPU、Apple GPU 和 CPU，设置 `MINLLM_DEVICE=cpu` 可以强制用 CPU。NVIDIA GPU 没有测试过；在 CPU 上训练要久得多。

模型在 minllm 中训练，它的代码要放在与本仓库并列的目录中（或放在 `MINLLM_DIR` 指向的位置）。

```sh
git clone https://github.com/changkun/minterp
git clone https://github.com/changkun/minllm

cd minterp
uv sync
uv run pytest                        # 约一分钟，不需要训练好的模型

cd ../minllm
uv sync
uv run scripts/download_data.py      # TinyStories，训练用的短篇故事：534 MB
uv run scripts/train_tokenizer.py    # 5 秒
uv run scripts/encode_data.py        # 不到一分钟
uv run scripts/train.py                                  # 故事模型，20 分钟
uv run scripts/train.py --seed 1 --out out/base-seed1    # 第二个模型，用于比较，20 分钟
uv run scripts/train.py --seed 2 --out out/base-seed2    # 第三个模型：只用于第 8 步的一节
uv run scripts/download_qwen.py                          # 一个 5 亿参数的公开模型，1 GB：只用于第 8 步和第 9 步

cd ../minterp
uv run scripts/behavior.py           # 第 1 步从这里开始
```

然后打开第 1 步，[读取](docs/zh/01-read.md)。每篇笔记都给出自己的命令。有了训练好的模型之后，`uv run pytest` 还会运行需要模型的测试。其中两项与作者的第一个模型作比较，在你的模型上可能失败。

脚本把结果写到 `out/runs/`。`runs/` 下的文件是笔记引用的记录，描述的是作者的模型。第 4 至 8 步的脚本从这份记录中读取前几步的发现。要研究你自己的模型，从第 1 步起，在每条命令前加上 `MINTERP_RUNS=runs`。这样会覆盖这份记录，检查笔记中各个数的测试因此会失败，直到用 `git checkout runs` 把记录恢复回来。

## 网站

这些笔记、本页和它们链接的代码也是一个网站：[changkun.de/minterp](https://changkun.de/minterp/)。网站由本仓库原样构建，除了 [`book.config.ts`](book.config.ts) 和一条样式规则（[`site/zh.css`](site/zh.css)），没有为网站另写任何东西。构建它的引擎 [bookkit](https://github.com/changkun/bookkit) 也用来构建作者的其他书。`make site` 需要把 bookkit 克隆到本仓库旁边（`../bookkit`），切到 `book.config.ts` 指定的提交，并在其中运行过 `npm ci`。

## 中文版

中文各页是英文原文的译文：本页是 [`README.zh.md`](README.zh.md)，九篇笔记在 [`docs/zh/`](docs/zh/) 中。图用同样的运行记录重新绘制，标签换成中文（`scripts/make_figures.py --lang zh`）。在网站上，中文页位于 [changkun.de/minterp/zh](https://changkun.de/minterp/zh/)。中文页逐块对应原文，`python3 tools/zh_parity.py --all` 负责检查这一点。

## 许可证

MIT，见 [LICENSE](LICENSE)。
