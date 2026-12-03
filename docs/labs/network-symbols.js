// The indices below follow the axes of this particular two-layer network.
(() => {
  const terms = {
    B: ["批次大小，也就是一次计算损失时一起使用的样本数。这里 X 有两行，所以 B = 2。", "Batch size, the number of examples used together to compute the loss. X has two rows here, so B = 2."],
    F: ["每个样本的输入特征数。这里每行 X 有两个数，所以 F = 2。", "Number of input features per example. Each row of X has two entries, so F = 2."],
    D: ["隐藏层的宽度，由设计网络的人选择。这里有两个隐藏单元，所以 D = 2。", "Hidden width, chosen when designing the network. There are two hidden units here, so D = 2."],
    i: ["样本编号。对某个预测求导时，i 指定正在考察的那个样本。", "Example index. When differentiating a prediction, i identifies the particular example under study."],
    r: ["求和时用的样本编号，从 1 取到 B。它遍历整批，i 可以保持固定。", "Index running over all examples from 1 to B in a sum. It varies while i can stay fixed."],
    j: ["隐藏单元编号，从 1 到 D。", "Hidden-unit index, from 1 to D."],
    k: ["输入特征编号，从 1 到 F。", "Input-feature index, from 1 to F."],
    L: ["整批样本的损失，是每个样本误差平方的一半取平均后得到的一个数。", "One scalar loss for the batch, obtained by averaging half the squared prediction error across examples."],
    MSE: ["均方误差，把整批的预测误差逐一平方后取平均。本实验的损失 L 取 MSE 的一半。", "Mean squared error, the batch average of the squared prediction errors. The loss L is half this value in this experiment."],
    E: ["整批预测误差组成的列向量。每一行存一个预测值减去对应的目标值。", "Column of prediction errors for the whole batch. Each row is a prediction minus the matching target."],
    X: ["输入矩阵。每行是一个样本，每列是一个输入特征，这里是 2 × 2。", "Input matrix, with one row per example and one column per input feature. Its shape here is 2 × 2."],
    "W₁": ["第一层权重矩阵。行对应输入特征，列对应隐藏单元，这里是 2 × 2。", "First-layer weights, with one row per input feature and one column per hidden unit. Shape 2 × 2 here."],
    "W₂": ["输出层权重。它将同一个样本的两个隐藏激活加权合成一个预测，形状是 2 × 1。", "Output-layer weights, combining the two hidden activations into one prediction. Shape 2 × 1."],
    "b₁": ["第一层偏置。每个隐藏单元有一个偏置，各样本共用这一行。", "First-layer biases. Each hidden unit has one bias, shared across examples."],
    "b₂": ["输出层偏置。这里每个样本只预测一个数，所以所有样本都加上同一个标量。", "Output bias. Each example produces one prediction, so the same scalar is added to each row."],
    "Z₁": ["第一层的线性输出 XW₁ + b₁，也就是送进 ReLU 的值。形状是 B × D。", "First-layer pre-activations XW₁ + b₁, the values fed into ReLU. Shape B × D."],
    H: ["隐藏激活矩阵 ReLU(Z₁)。行对应样本，列对应隐藏单元。", "Hidden activations ReLU(Z₁). Rows index examples and columns index hidden units."],
    Ŷ: ["整批的预测值。帽子表示模型预测，每个样本对应一行。", "Predictions for the whole batch. The hat indicates a model prediction, with one row per example."],
    y: ["目标值列向量。每行是该样本已知的正确答案，求导时保持固定。", "Column of target values, one known answer per example. The targets stay fixed during differentiation."],
    z: ["送进激活函数的单个线性输出。", "One pre-activation value passed into the activation function."],
    f: ["本章的激活函数 ReLU，它将每个输入 z 变为 max(0, z)。", "The activation function in this network, ReLU. It maps z to max(0, z)."],
    ReLU: ["逐元素取输入和 0 中较大的值。负数归零，正数原样通过。", "An elementwise activation returning the larger of zero and its input."],
    A: ["ReLU 的导数掩码，与 Z₁ 同形。正值位置是 1，其余位置在本实验中是 0。", "ReLU derivative mask, with the same shape as Z₁. Positive entries give 1, all other entries give 0 in this experiment."],
    "𝟙_B": ["长度为 B 的全 1 列向量。乘以一行偏置后，就为每个样本复制一行偏置。", "Column of B ones. Multiplying it by the bias row repeats that row for every example."],
    "𝟙[Z₁ > 0]": ["指示函数。逐个检查 Z₁ 的值，大于 0 记作 1，否则记作 0。", "Indicator mask. Each entry is 1 when its corresponding Z₁ entry is positive and 0 otherwise."],
    T: ["转置，把矩阵的行和列互换。", "Transpose, which exchanges the rows and columns of a matrix."],
    "X_ik": ["样本 i 的第 k 个输入特征，即 X 第 i 行、第 k 列。", "Feature k of example i, at row i and column k of X."],
    "H_ij": ["样本 i 的隐藏单元 j 经过 ReLU 后的值。", "Activation of hidden unit j for example i, after ReLU."],
    "A_ij": ["样本 i、隐藏单元 j 的 ReLU 局部斜率。", "Local ReLU slope for hidden unit j of example i."],
    "Z_1,ij": ["第一层中，样本 i 在隐藏单元 j 的线性输出，还没有经过 ReLU。", "First-layer pre-activation of hidden unit j for example i, before ReLU."],
    "W_1,kj": ["从第 k 个输入特征连到第 j 个隐藏单元的第一层权重。", "First-layer weight connecting input feature k to hidden unit j."],
    "W_2,j": ["第 j 个隐藏激活连到唯一输出的权重。", "Weight connecting hidden unit j to the single output."],
    "b_1,j": ["第一层第 j 个隐藏单元的偏置，所有样本共享。", "Bias of first-layer hidden unit j, shared by all examples."],
    "ℓ_i": ["单个样本 i 的损失，等于该样本预测误差平方的一半。对这些损失取平均得到 L。", "Loss for example i, equal to half its squared prediction error. Averaging these losses gives L."],
    "dŷ_i": ["损失 L 对第 i 个预测的偏导数，此处等于该样本的误差除以 B。", "Partial derivative of L with respect to prediction i, equal to its residual divided by B here."],
    "dH_ij": ["损失 L 对样本 i、第 j 个隐藏激活的偏导数。", "Partial derivative of L with respect to hidden activation j of example i."],
    "dZ_1,ij": ["损失 L 对第一层样本 i、单元 j 的线性输出的偏导数。", "Partial derivative of L with respect to the first-layer pre-activation at example i, unit j."]
  };
  for (const index of ["i", "r"]) {
    terms["e_" + index] = [
      "第 " + index + " 个样本的预测误差，等于这个样本的预测值减去目标值。正数表示预测偏高，负数表示偏低。",
      "Prediction error (residual) for example " + index + ": its prediction minus its target. A positive error means the prediction is too high."
    ];
    terms["ŷ_" + index] = ["模型对第 " + index + " 个样本的预测值。", "Model prediction for example " + index + "."];
    terms["y_" + index] = ["第 " + index + " 个样本的目标值，也就是已知答案。", "Target value, or known answer, for example " + index + "."];
  }
  for (const number of [1, 2]) {
    const ordinal = number === 1 ? "first" : "second";
    terms["e_" + number] = ["第 " + number + " 个样本的误差，等于它的预测值减去它的目标值。", "Residual for the " + ordinal + " example, equal to its prediction minus its target."];
    terms["ŷ_" + number] = ["模型对第 " + number + " 个样本的预测值。", "The model’s prediction for the " + ordinal + " example."];
    terms["y_" + number] = ["第 " + number + " 个样本的目标值，也就是它的已知答案。", "The target value for the " + ordinal + " example."];
  }
  for (const symbol of ["Ŷ", "W₁", "W₂", "b₁", "b₂", "H", "Z₁", "X"]) {
    terms["d" + symbol] = [
      "损失 L 对 " + symbol + " 的梯度。每个位置表示只改变该位置时，损失的局部变化率。它的形状与 " + symbol + " 相同。",
      "Gradient of L with respect to " + symbol + ". Each entry gives the local rate of change of the loss for that entry. Its shape matches " + symbol + "."
    ];
  }
  for (const symbol of ["X", "H", "W₁", "W₂"]) {
    terms[symbol + "ᵀ"] = [symbol + " 的转置，原来的行和列互换。", "Transpose of " + symbol + ", with rows and columns exchanged."];
  }
  (window.labSymbols ??= {}).network = terms;
})();
