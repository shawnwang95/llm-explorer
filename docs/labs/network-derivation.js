(() => {
  const M = window.labMath;
  const {i, n, o, f, row, sub, sup} = M;
  const equal = o('='), plus = o('+'), minus = o('−'), times = o('·');
  const paren = expression => row(o('('), expression, o(')'));
  const d = (output, input) => f(row(o('∂'), output), row(o('∂'), input));
  const at = (symbol, indices) => sub(i(symbol), i(indices));
  const sum = (index, limit) => '<munderover>' + o('∑') + row(i(index), equal, n(1)) + i(limit) + '</munderover>';
  const tr = symbol => sup(i(symbol), i('T'));
  const cases = (first, condition, second, otherwise) =>
    o('{') + '<mtable columnalign="left left"><mtr><mtd>' + first + '</mtd><mtd>' + condition +
    '</mtd></mtr><mtr><mtd>' + second + '</mtd><mtd>' + otherwise + '</mtd></mtr></mtable>';
  const Z = (indices) => at('Z', '1,' + indices);
  const W = (layer, indices) => at('W', layer + ',' + indices);
  const b = (layer, index) => at('b', layer + ',' + index);
  const B = i('B'), L = i('L'), E = i('E'), twoB = row(n(2), B);
  const e = at('e','i'), y = at('y','i'), pred = at('ŷ','i');
  const h = at('H','ij'), z = Z('ij'), x = at('X','ik'), mask = at('A','ij');
  const dp = at('dŷ','i'), dh = at('dH','ij'), dz = at('dZ','1,ij');
  const residual = row(pred, minus, y);
  const sumBatch = sum('i', 'B'), sumHidden = sum('j', 'D');
  const biasColumn = sub(i('𝟙'), B);
  const biasRow = sup(biasColumn, i('T'));

  window.networkDerivation = function renderDerivation(step, batch) {
    const {t} = window.llmLocale;
    const line = (...terms) => '<div class="nn-eq-line">' + M.display(row(...terms)) + '</div>';
    const note = (zh, en) => '<p>' + t(zh,en) + '</p>';
    const heading = (zh,en) => '<h4 data-math-text>' + t(zh,en) + '</h4>';
    const shown = value => n(String(Number(value.toPrecision(5))).replace('-', '−'));
    const signed = value => value < 0 ? paren(shown(value)) : shown(value);
    // Use ≈ whenever rounding affects the displayed calculation.
    const relation = (...values) => values.every(v => Number(v.toPrecision(5)) === v) ? equal : o('≈');
    const example = (index, symbol, prediction, target) => {
      const predValue = batch.Yhat[index][0], targetValue = batch.y[index][0], error = batch.E[index][0];
      return line(symbol, equal, prediction, minus, target, relation(predValue,targetValue),
        shown(predValue), minus, signed(targetValue), relation(predValue,targetValue,error), shown(error));
    };
    switch (step) {
      case 0:
        return note('设 B 是样本数，F 是输入特征数，D 是隐藏单元数。第 i 个样本在第 j 个隐藏单元上的线性输出是', 'Let B be the batch size, F the input width and D the hidden width. The first layer output for example i and hidden unit j is') +
          line(z, equal, sum('k','F'), x, W(1,'kj'), plus, b(1,'j')) +
          note('把所有样本放在一起。全 1 列向量把同一行偏置加到每个样本上。', 'Stack the examples. A column of ones repeats the same bias row across the batch.') +
          line(i('Z₁'), equal, i('X'), i('W₁'), plus, biasColumn, i('b₁'));
      case 1:
        return note('ReLU 对每个元素使用同一个分段函数。', 'ReLU applies the same piecewise function to each entry.') +
          line(i('f'), paren(i('z')), equal, cases(i('z'), row(i('z'),o('>'),n(0)), n(0),row(i('z'),o('≤'),n(0)))) +
          note('每个输出只依赖相同位置的输入，因此样本数和隐藏宽度都保留。', 'Each output uses only the input at the same position, preserving both the batch size and the hidden width.') +
          line(h, equal, i('f'), paren(z)) + line(i('H'), equal, M.text('ReLU'), paren(i('Z₁')));
      case 2:
        return note('每个样本只产生一个预测值。对它的 D 个隐藏单元求和，再加上共享的输出偏置。', 'Each example produces one prediction. Sum over its D hidden units and add the shared output bias.') +
          line(pred, equal, sumHidden, h, W(2,'j'), plus, i('b₂')) +
          note('对 B 个样本同时计算，输出权重的形状是 D × 1，预测的形状是 B × 1。', 'For the whole batch, the output weights have shape D × 1 and the predictions have shape B × 1.') +
          line(i('Ŷ'), equal, i('H'), i('W₂'), plus, biasColumn, i('b₂'));
      case 3: {
        const err1 = batch.E[0][0], err2 = batch.E[1][0];
        const mse = M.text('MSE');
        return heading('从预测值到误差', 'Start with the prediction errors') +
          note('这张网络为每个样本预测一个实数。训练时，需要选一个量来衡量预测离目标有多远。先用预测减目标，算出每条样本的误差。', 'The network predicts one real number per example. To train it, we choose a measure of how far the predictions are from their targets. Start by subtracting each target from its prediction.') +
          example(0,at('e','1'),at('ŷ','1'),at('y','1')) + example(1,at('e','2'),at('ŷ','2'),at('y','2')) +
          heading('为什么平方再取平均？', 'Why square the errors and average them?') +
          note('直接把误差相加，偏高和偏低的预测可能互相抵消。这里选择把每个误差平方：正负误差都会产生代价，误差的大小翻倍，代价就变成四倍。再除以样本数 B，就得到每条样本的平均代价，也就是均方误差 MSE。', 'Overpredictions and underpredictions can cancel if we add the signed errors. Here we square each error. Errors of either sign incur a cost, and doubling the magnitude quadruples the cost. Divide their sum by the number of examples B to get the mean squared error (MSE).') +
          line(mse,equal,f(row(sum('i','B'),sup(e,n(2))),B)) +
          line(mse,relation(err1,err2),f(row(sup(signed(err1),n(2)),plus,sup(signed(err2),n(2))),n(2)),relation(err1,err2,2*batch.loss),shown(2*batch.loss)) +
          heading('L 里的二分之一从哪里来？', 'Where does the extra half in L come from?') +
          note('实验把训练损失 L 定义为均方误差的一半。这是一个方便求导的选择：平方求导会带出系数 2，前面的二分之一正好抵消它。所有损失都按同一个正数缩放，使损失最小的预测也相同。', 'We define the training loss L as half the MSE. The half is a convenient choice for differentiation: squaring contributes a factor of two to the derivative, and the half cancels it. Scaling every loss by the same positive constant preserves the predictions that minimize it.') +
          line(at('ℓ','i'),equal,f(sup(e,n(2)),n(2)),o(','),d(at('ℓ','i'),e),equal,f(row(n(2),e),n(2)),equal,e) +
          note('把这条定义代回整批的平均值，二分之一和样本平均的系数相乘，就得到开头的分母 2B。', 'Average these per-example losses. The half for the square and the factor for the batch average combine to give the denominator 2B.') +
          line(L,equal,f(mse,n(2)),equal,f(n(1),n(2)),times,f(n(1),B),sumBatch,sup(e,n(2)),equal,f(n(1),twoB),sumBatch,sup(e,n(2))) +
          line(L,relation(2*batch.loss),f(shown(2*batch.loss),n(2)),relation(2*batch.loss,batch.loss),shown(batch.loss));
      }
      case 4: {
        const er = at('e','r');
        const e1 = at('e','1'), e2 = at('e','2');
        const p1 = at('ŷ','1'), p2 = at('ŷ','2');
        const y1 = at('y','1'), y2 = at('y','2');
        const sq = value => sup(value,n(2));
        const half = f(n(1),n(2)), quarter = f(n(1),n(4));
        const evaluated = (index, prediction) => {
          const error = batch.E[index][0], gradient = batch.dYhat[index][0];
          return line(d(L,prediction), equal, f(index ? e2 : e1,n(2)),
            relation(error), f(shown(error),n(2)), relation(error,gradient), shown(gradient));
        };
        return heading('把两条样本的损失写开', 'Write out the loss for these two examples') +
          note('先给每条样本记一个误差。帽子表示预测值，减去同一条样本的目标值，就得到它的误差。下面用的是编辑器里的当前数值。',
            'Give each example its own error. Subtract its target from its prediction, marked with a hat. These numbers come from the current batch.') +
          example(0,e1,p1,y1) + example(1,e2,p2,y2) +
          note('每条样本的损失是误差平方的一半。现在有两条样本，批次损失再取一次平均，所以每个误差平方前的系数是四分之一。',
            'Each example contributes half its squared error. Averaging those two losses gives a coefficient of one quarter on each squared error.') +
          line(L, equal, half, paren(row(f(sq(e1),n(2)), plus, f(sq(e2),n(2)))), equal, quarter, paren(row(sq(e1), plus, sq(e2)))) +
          heading('只改变第一个预测，哪一项会动？', 'Which error changes if only the first prediction moves?') +
          note('在损失函数里，两个预测是两个输入。对第一个预测求偏导时，保持两个目标和第二个预测不变。如果第一个预测增加 0.01，第一个误差也增加 0.01；第二个误差仍等于原来的值。因此两条误差对第一个预测的变化率分别是 1 和 0。',
            'Treat the two predictions as separate inputs of the loss. To differentiate with respect to the first, hold both targets and the second prediction fixed. Raising the first prediction by 0.01 raises the first error by 0.01. The second error stays where it was. Their rates of change with respect to the first prediction are therefore 1 and 0.') +
          line(d(e1,p1), equal, n(1), o(','), d(e2,p1), equal, n(0)) +
          heading('沿着“预测 → 误差 → 平方 → 损失”求导', 'Follow the prediction through the error and its square to the loss') +
          note('先保留四分之一，把括号内两项各自对第一个预测求导。', 'Keep the factor of one quarter and differentiate the two terms inside the parentheses separately.') +
          line(d(L,p1), equal, quarter, paren(row(d(sq(e1),p1), plus, d(sq(e2),p1)))) +
          note('对每个平方用链式法则。第一段是平方对误差的斜率，第二段是误差对第一个预测的斜率。两段相乘。', 'Apply the chain rule to each square. Multiply the slope of the square with respect to its error by the slope of that error with respect to the first prediction.') +
          line(d(sq(e1),p1), equal, d(sq(e1),e1), times, d(e1,p1), equal, n(2), e1, times, n(1), equal, n(2), e1) +
          line(d(sq(e2),p1), equal, d(sq(e2),e2), times, d(e2,p1), equal, n(2), e2, times, n(0), equal, n(0)) +
          note('把这两个结果放回括号。第二条样本贡献零，第一条的系数从四分之一变成二分之一。', 'Put the two results back into the parentheses. The second example contributes zero. The factor of two from the first square leaves one half.') +
          line(d(L,p1), equal, quarter, paren(row(n(2),e1,plus,n(0))), equal, f(e1,n(2))) +
          heading('读出这批数据的两个梯度', 'Read off the two gradients for this batch') +
          note('对第二个预测重复同样的推导，这次只有第二条误差贡献梯度。代入开头算出的两个误差。', 'Repeat the calculation for the second prediction. This time only the second error contributes. Substitute the two errors found above.') +
          evaluated(0,p1) + evaluated(1,p2) +
          note('梯度为正，表示把这个预测略微调高会增加损失；梯度为负，略微调高预测会减小损失。', 'A positive gradient means raising that prediction slightly increases the loss. A negative gradient means a small increase reduces it.') +
          heading('从两条样本推广到 B 条', 'Generalize from two examples to B') +
          note('用 r 遍历批次，用 i 指定你要改变的那个预测。前面的两项现在写成一个和。', 'Let r run through the batch and let i identify the prediction you change. The two terms above become a sum.') +
          line(L, equal, f(n(1),B), sum('r','B'), f(sq(er),n(2))) +
          note('和式中只有第 i 个误差依赖第 i 个预测。这一项保留了批次平均的系数、损失里的二分之一、平方的斜率，以及误差对预测的斜率 1。', 'Only error i depends on prediction i. Its derivative keeps the batch averaging factor, the half in the loss, the slope of the square, and the unit slope of error versus prediction.') +
          line(d(L,pred), equal, f(n(1),B), times, half, times, paren(row(n(2),e)), times, n(1),
            equal, f(e,B), equal, f(residual,B)) +
          note('最后按原来的样本顺序把这些梯度排成一列。', 'Stack these derivatives in their original example order to obtain the prediction gradient.') +
          line(i('dŶ'), equal, f(E,B), equal, f(row(i('Ŷ'),minus,i('y')),B));
      }
      case 5:
        return note('先只改第 j 个输出权重。样本 i 的预测中，只有第 j 项会变。该项是隐藏激活乘以这个权重，所以局部斜率等于隐藏激活。', 'Vary output weight j alone. Only term j in prediction i changes. That term is the hidden activation times the weight, so its slope is the activation.') +
          line(d(pred,W(2,'j')),equal,h) +
          note('这个权重在每个样本的预测里都出现。对每条路径，先把损失对预测的导数乘以预测对权重的导数，再把各样本的贡献加起来。', 'The same weight appears in every prediction. For each path, multiply the loss derivative at the prediction by the prediction derivative at the weight. Add those contributions across examples.') +
          line(d(L,W(2,'j')),equal,sumBatch,d(L,pred),times,d(pred,W(2,'j'))) +
          line(d(L,W(2,'j')),equal,sumBatch,dp,times,h) +
          note('H 的第 j 列装着所有样本在单元 j 的激活。转置后，这一行与整列预测梯度做点积，结果落在输出权重梯度的第 j 行。', 'Column j of H holds the activation of unit j for every example. After transposition that row takes a dot product with the prediction gradients, giving row j of the weight gradient.') +
          line(i('dW₂'),equal,tr('H'),i('dŶ')) +
          note('共享偏置在每个预测里都直接相加，因此每条路径的局部斜率是 1。把每行的预测梯度相加，得到一个偏置梯度。', 'The shared bias is added directly to every prediction, so every local slope is 1. Adding the prediction gradients over rows gives a single bias gradient.') +
          line(d(pred,i('b₂')),equal,n(1)) +
          line(i('db₂'),equal,sumBatch,dp,equal,biasRow,i('dŶ'));
      case 6:
        return note('固定样本 i。改变隐藏激活 Hᵢⱼ 时，预测随第 j 个输出权重成比例变化。', 'Fix example i. The effect of hidden activation j on its prediction is the corresponding output weight.') +
          line(d(pred,h), equal, W(2,'j')) +
          note('这一格激活只参与样本 i 的预测。在下式中，其余样本的预测对这一格的导数都是 0，求和只留下样本 i 的路径。', 'This activation enters only prediction i. In the sum below every other prediction has zero derivative with respect to this entry, so only the path through example i remains.') +
          line(d(L,h),equal,sum('r','B'),d(L,at('ŷ','r')),times,d(at('ŷ','r'),h)) +
          line(d(L,h),equal,d(L,pred),times,d(pred,h),equal,dp,W(2,'j')) +
          note('生成第 i 行时，用该样本的一个预测梯度分别乘以 D 个输出权重。第 j 列就是上式的乘积。对每个样本各做一行，得到 B × D 的矩阵。', 'To build row i, multiply its one prediction gradient by each of the D output weights. Column j gets the product above. One such row per example gives a B × D matrix.') +
          line(i('dH'),equal,i('dŶ'),tr('W₂'));
      case 7:
        return note('从前向的 Z₁ 建立导数掩码 A。正值处 ReLU 原样传递输入，斜率为 1。负值处输出恒为 0，斜率为 0。本实验在折点也取 0。', 'Build the derivative mask A from the saved pre-activations. Above zero ReLU copies its input, so its slope is 1. Below zero its output is constant, so its slope is 0. We use 0 at the kink.') +
          line(mask, equal, d(h,z), equal, cases(n(1),row(z,o('>'),n(0)),n(0),row(z,o('≤'),n(0)))) +
          note('每个位置只连接对应的激活。按位置将上游梯度乘以该处的局部斜率。', 'Each position connects to its own activation. Multiply the upstream gradient by the slope at that position.') +
          line(d(L,z), equal, d(L,h), times, d(h,z), equal, dh, mask) +
          line(dz,equal,cases(dh,row(z,o('>'),n(0)),n(0),row(z,o('≤'),n(0)))) +
          note('例如某格收到负的上游梯度，只要该格前向输入为正，这个负梯度也会完整通过。对所有格子分别做这一步，得到同形的梯度矩阵。', 'For example, a negative incoming gradient passes through unchanged if the saved input in that cell was positive. Applying this rule separately to every cell gives a gradient matrix of the same shape.') +
          line(i('dZ₁'),equal,i('dH'),o('⊙'),i('A'));
      case 8:
        return note('选中从输入特征 k 连到隐藏单元 j 的权重。它在样本 i 的线性输出里乘以第 k 个输入特征，所以这个特征值就是输出对权重的局部斜率。', 'Select the weight from input feature k to hidden unit j. In the pre-activation for example i, this weight multiplies feature k. That feature value is the local slope with respect to the weight.') +
          line(d(z,W(1,'kj')),equal,x) +
          note('这个权重只连到单元 j，但每个样本都用到它。对样本 i，先乘上该单元的上游梯度，然后把所有样本的贡献相加。', 'This weight connects only to unit j, and every example uses it. For example i multiply the local slope by the upstream gradient at that unit, then sum the contributions across examples.') +
          line(d(L,W(1,'kj')),equal,sumBatch,d(L,z),times,d(z,W(1,'kj'))) +
          line(d(L,W(1,'kj')),equal,sumBatch,dz,times,x) +
          note('X 的第 k 列收集同一特征，dZ₁ 的第 j 列收集同一单元的梯度。两列逐个样本相乘并求和，就是 dW₁ 第 k 行、第 j 列的一个数。', 'Column k of X contains one feature across examples. Column j of dZ₁ contains the matching unit gradients. Their dot product fills row k, column j of dW₁.') +
          line(i('dW₁'),equal,tr('X'),i('dZ₁')) +
          note('单元 j 的偏置在每行直接加一次，局部斜率为 1。把 dZ₁ 第 j 列纵向相加，就是偏置梯度第 j 项。', 'Unit j adds its bias once to every row, so its local slope is 1. Adding down column j of dZ₁ gives bias gradient entry j.') +
          line(d(z,b(1,'j')),equal,n(1)) +
          line(d(L,b(1,'j')),equal,sumBatch,dz) + line(i('db₁'),equal,biasRow,i('dZ₁'));
      case 9:
        return note('样本 i 的输入特征 k 同时连向 D 个隐藏单元，每条连接的局部导数就是对应权重。', 'Feature k of example i feeds D hidden units. Each connection’s local derivative is its weight.') +
          line(d(z,x),equal,W(1,'kj')) +
          note('沿着单元 j 这条路径，将到达该单元的损失梯度乘以连接权重。同一个输入会通过全部 D 条路径改变损失，所以要把这些乘积加起来。其他样本使用各自的输入。', 'Along the path through unit j, multiply its incoming loss gradient by the connecting weight. This input changes the loss through all D paths, so add their products. The other examples have their own input entries.') +
          line(d(L,x),equal,sumHidden,d(L,z),times,d(z,x)) +
          line(d(L,x),equal,sumHidden,dz,times,W(1,'kj')) +
          note('取 dZ₁ 的第 i 行，再取 W₁ 的第 k 行。两行的第 j 项都对应隐藏单元 j。将这两行做点积，结果放在 dX 的第 i 行、第 k 列。', 'Take row i of dZ₁ and row k of W₁. Entry j in both rows refers to the same hidden unit. Their dot product fills row i, column k of dX.') +
          line(i('dX'),equal,i('dZ₁'),tr('W₁'));
    }
  };
})();
