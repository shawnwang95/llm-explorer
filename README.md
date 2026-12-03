# LLM Explorer

[中文说明](#中文说明) · [GitHub Pages](https://shawnwang95.github.io/llm-explorer/)

Seven interactive experiments for learning machine learning and language models. Open `docs/index.html` in a browser to run them locally. The interface starts in English. Switch between **EN** and **中文** in the header to keep learning with the same inputs and results.

| Experiment | Try it |
| --- | --- |
| [Forward and backward propagation](https://shawnwang95.github.io/llm-explorer/?lang=en) | Follow a 2 × 2 input matrix through predictions, loss, and gradients. |
| [Self-attention](https://shawnwang95.github.io/llm-explorer/attention.html?lang=en) | Choose a query token and compare attention weights as you change the causal mask and temperature. |
| [Token sampling](https://shawnwang95.github.io/llm-explorer/sampling.html?lang=en) | Adjust temperature and top-k, then compare predicted probabilities with observed frequencies. |
| [Gradient descent](https://shawnwang95.github.io/llm-explorer/gradient.html?lang=en) | Vary the learning rate to see convergence, oscillation, and divergence. |
| [Activation functions](https://shawnwang95.github.io/llm-explorer/activations.html?lang=en) | Compare values, derivatives and the gate inside SwiGLU. |
| [Optimizers](https://shawnwang95.github.io/llm-explorer/optimizers.html?lang=en) | Compare parameter updates and state from SGD through AdamW. |
| [Tokenizers](https://shawnwang95.github.io/llm-explorer/tokenizer.html?lang=en) | Train byte-level BPE one merge at a time and encode new text. |

GitHub Pages serves `/docs` on `main` directly. All calculations run in the browser.

## 中文说明

[English](#llm-explorer) · 中文

直接用浏览器打开 `docs/index.html` 即可开始。首次打开默认显示英文，顶部可以随时切换到**中文**，保留当前实验的步骤和数值。

| 实验 | 可以观察什么 |
| --- | --- |
| [前向与反向传播](https://shawnwang95.github.io/llm-explorer/?lang=zh) | 用 2 × 2 输入矩阵逐步计算预测、损失与梯度。 |
| [注意力机制](https://shawnwang95.github.io/llm-explorer/attention.html?lang=zh) | 选择查询词元，调整温度与因果掩码，查看注意力权重。 |
| [词元采样](https://shawnwang95.github.io/llm-explorer/sampling.html?lang=zh) | 比较温度和 top-k 对理论概率与抽样频率的影响。 |
| [梯度下降](https://shawnwang95.github.io/llm-explorer/gradient.html?lang=zh) | 调整学习率，在二次损失曲线上比较收敛、振荡与发散。 |
| [激活函数](https://shawnwang95.github.io/llm-explorer/activations.html?lang=zh) | 比较函数值、导数和 SwiGLU 的门控计算。 |
| [优化器](https://shawnwang95.github.io/llm-explorer/optimizers.html?lang=zh) | 在同一串梯度上，逐步比较 SGD 到 AdamW 的参数更新。 |
| [分词器](https://shawnwang95.github.io/llm-explorer/tokenizer.html?lang=zh) | 逐次合并训练字节级 BPE，再编码新的文本。 |

计算在浏览器本地完成。GitHub Pages 从 `main` 分支的 `/docs` 目录发布。
