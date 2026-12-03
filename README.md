# LLM Explorer

[打开交互实验室](https://shawnwang95.github.io/llm-explorer/)

从一个两层神经网络出发，在浏览器里动手学习机器学习与语言模型。四个实验都支持调整参数，计算在浏览器本地完成。

| 实验 | 可以观察什么 |
| --- | --- |
| [前向与反向传播](https://shawnwang95.github.io/llm-explorer/) | 用 2 × 2 输入矩阵逐步计算预测、损失与梯度 |
| [注意力机制](https://shawnwang95.github.io/llm-explorer/attention.html) | 选择查询词元，调整温度与因果掩码，查看注意力权重 |
| [词元采样](https://shawnwang95.github.io/llm-explorer/sampling.html) | 比较温度和 top-k 对概率分布与抽样频率的影响 |
| [梯度下降](https://shawnwang95.github.io/llm-explorer/gradient.html) | 在二次损失曲线上比较收敛、振荡与发散 |

打开 `docs/index.html` 即可在本地学习。GitHub Pages 从 `main` 分支的 `/docs` 目录发布，无需构建。
