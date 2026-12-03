(() => {
  "use strict";

  const t = (zh, en) => window.llmLocale.t(zh, en);
  const methods = ["SGD", "Momentum", "AdaGrad", "RMSProp", "Adam", "AdamW"];
  const colors = ["#22674c", "#aa5725", "#62579c", "#367989", "#526784", "#ad465d"];
  const initial = 2, beta1 = 0.9, beta2 = 0.99, epsilon = 1e-8;
  const defaultGradients = [2, 2, 2, -2, -2, 0, 0, 1];

  function describe(method) {
    switch (method) {
      case "SGD": return [
        t("从当前梯度起步", "Start with the current gradient"),
        t("每一步只看现在的梯度，乘以同一个学习率。把相邻两步的梯度设为一正一负，观察方向怎样立即翻转。", "Scale the current gradient by one learning rate. Give two successive gradients opposite signs and watch the direction reverse immediately."),
        t("无需额外状态，更新易于解释。", "Simple update with no per-weight history."),
        t("噪声会直接改变步向，各坐标共用学习率。", "Noise affects every step. All coordinates share a learning rate.")];
      case "Momentum": return [
        t("记住方向", "Carry direction forward"),
        t("SGD 会跟着每个梯度转向。动量把过去的梯度按时间衰减后累加。连续同号的梯度能让速度积累，换向后会留下惯性。", "SGD follows every change in sign. Momentum accumulates past gradients with exponential decay. Consistent gradients build velocity, which can persist after a reversal."),
        t("平滑短期方向波动，沿一致方向加速。", "Smooths short-lived reversals and builds speed in consistent directions."),
        t("可能冲过最低点，还需保存速度。", "Can overshoot and needs one velocity per weight.")];
      case "AdaGrad": return [
        t("按坐标调整步幅", "Scale each coordinate separately"),
        t("动量保留方向，却没有为每个坐标校准步幅。AdaGrad 累加该坐标所有梯度的平方。过去更新较少的坐标，分母通常更小。", "Momentum remembers direction. AdaGrad adds up squared gradients separately for each coordinate to set its step size. Rarely updated coordinates can retain a smaller denominator."),
        t("可给少见特征更大的相对步幅。", "Can give infrequent features larger relative steps."),
        t("累计量只增不减，后期步幅可能过小。", "A growing accumulator can make late steps too small.")];
      case "RMSProp": return [
        t("逐渐忘记旧的尺度", "Let old scales fade"),
        t("AdaGrad 会一直保留早期的大梯度。RMSProp 用平方梯度的指数移动平均估计近期尺度。试着在大梯度后加入几个 0，看平方平均怎样下降。", "AdaGrad retains every early spike. RMSProp estimates recent scale with an exponential average of squared gradients. Add zeros after a spike to see the average decay."),
        t("近期尺度改变时，分母可随之下降。", "Its scale estimate can shrink when recent gradients get smaller."),
        t("基本版本只平滑平方值，梯度方向仍受噪声影响。", "The basic version smooths magnitude while direction still follows the current gradient.")];
      case "Adam": return [
        t("同时估计方向和尺度", "Track direction and scale"),
        t("RMSProp 估计尺度，动量估计方向。Adam 同时维护一阶和二阶矩的移动平均，并修正它们从 0 起步产生的早期偏差。", "RMSProp tracks scale and momentum tracks direction. Adam averages both gradients and squared gradients, then corrects the early bias introduced by initializing both moments at zero."),
        t("综合历史方向与各坐标的近期尺度。", "Combines directional history with a recent scale per coordinate."),
        t("每个权重需两份状态，步幅仍依赖超参数。", "Stores two values per weight and still requires tuning.")];
      case "AdamW": return [
        t("把参数收缩单独处理", "Apply weight decay separately"),
        t("把 L₂ 惩罚加进梯度，会让 Adam 的矩估计也混入这项惩罚。AdamW 先用数据梯度更新矩，再单独按旧权重决定收缩量。把 λ 调到 0，两条 Adam 轨迹就会重合。", "Adding an L₂ penalty to the gradient also feeds it into Adam’s moment estimates. AdamW keeps the data gradient in the moments and calculates a separate shrinkage from the previous weight. Set λ to zero and its trajectory matches Adam’s."),
        t("衰减项独立于梯度的自适应缩放。", "Weight decay is independent of adaptive gradient scaling."),
        t("保留 Adam 的状态开销，还需选择衰减系数。", "Retains Adam’s memory cost and adds a decay setting.")];
    }
  }

  function simulate(method, gradients, learningRate, decay) {
    const path = [{ weight: initial, m: 0, v: 0 }];
    for (const [index, g] of gradients.entries()) {
      const previous = path[index];
      const step = index + 1;
      let { m, v } = previous;
      let direction = g;
      let mHat, vHat;
      if (method === "Momentum") {
        m = beta1 * m + g;
        direction = m;
      } else if (method === "AdaGrad" || method === "RMSProp") {
        v = method === "AdaGrad" ? v + g * g : beta2 * v + (1 - beta2) * g * g;
        direction = g / (Math.sqrt(v) + epsilon);
      } else if (method === "Adam" || method === "AdamW") {
        m = beta1 * m + (1 - beta1) * g;
        v = beta2 * v + (1 - beta2) * g * g;
        mHat = m / (1 - beta1 ** step);
        vHat = v / (1 - beta2 ** step);
        // CS336 applies bias correction to the step size and uses ε with the raw second moment.
        const biasFactor = Math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step);
        direction = biasFactor * m / (Math.sqrt(v) + epsilon);
      }
      const shrink = method === "AdamW" ? learningRate * decay * previous.weight : 0;
      path.push({ weight: previous.weight - shrink - learningRate * direction,
        m, v, mHat, vHat, direction, shrink });
    }
    return path;
  }

  function format(number) {
    if (number === 0) return "0";
    if (Math.abs(number) < 0.0001 || Math.abs(number) >= 10000) return number.toExponential(2);
    return String(Number(number.toFixed(4)));
  }

  function workedUpdate(method, path, step, g, learningRate, decay) {
    const {display, i, n, o, row, f, sup, root} = window.labMath;
    const prev = path[step - 1], now = path[step], rows = [];
    const value = num => n(format(num));
    const enclosed = num => row(o('('), value(num), o(')'));
    const square = num => sup(enclosed(num), n(2));
    const product = o('×'), plus = o('+'), minus = o('−'), approx = o('≈');
    const equation = (label, ...lines) => rows.push(
      '<div><dt>' + label + '</dt><dd>' + lines.map(line => display(line)).join('') + '</dd></div>');
    const tiny = sup(n(10), n('−8'));
    const adam = method === 'Adam' || method === 'AdamW';
    if (method === 'Momentum') {
      equation(t('把旧速度加到当前梯度','Add the carried velocity to the gradient'),
        i('uₜ') + approx + n(0.9) + product + enclosed(prev.m) + plus + enclosed(g) + approx + value(now.m));
    }
    if (method === 'AdaGrad') {
      equation(t('累计平方梯度','Accumulate the squared gradient'),
        i('Gₜ') + approx + value(prev.v) + plus + square(g) + approx + value(now.v));
    }
    if (adam) {
      equation(t('更新一阶矩','Update the first moment'),
        i('mₜ') + approx + n(0.9) + product + enclosed(prev.m) + plus + n(0.1) + product + enclosed(g) + approx + value(now.m));
    }
    if (adam || method === 'RMSProp') {
      equation(t('更新二阶矩','Update the second moment'),
        i('vₜ') + approx + n(0.99) + product + value(prev.v) + plus + n(0.01) + product + square(g) + approx + value(now.v));
    }
    if (adam) {
      const remaining = beta => row(n(1), minus, sup(n(beta), n(step)));
      equation(t('偏差修正','Bias correction'),
        i('m̂ₜ') + approx + f(value(now.m), remaining(beta1)) + approx + value(now.mHat),
        i('v̂ₜ') + approx + f(value(now.v), remaining(beta2)) + approx + value(now.vHat));
      const stepSize = learningRate * Math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step);
      equation(t('合并到修正步长','Fold the correction into the step size'),
        i('αₜ') + approx + value(learningRate) + product + f(root(remaining(beta2)), remaining(beta1)) + approx + value(stepSize));
      equation(t('用原始二阶矩缩放更新量','Scale the update using the raw second moment'),
        i('Δₜ') + approx + f(row(value(stepSize), product, enclosed(now.m)), row(root(value(now.v)), plus, tiny))
          + approx + value(learningRate * now.direction));
    } else if (method === 'AdaGrad' || method === 'RMSProp') {
      equation(t('得到缩放后的更新量','Scale the update'),
        i('Δₜ') + approx + value(learningRate) + product + f(value(g), row(root(value(now.v)), plus, tiny))
          + approx + value(learningRate * now.direction));
    } else {
      equation(t('算出更新量','Compute the update'),
        i('Δₜ') + approx + value(learningRate) + product + enclosed(now.direction) + approx + value(learningRate * now.direction));
    }
    if (method === 'AdamW') {
      equation(t('先单独收缩旧权重','Shrink the old weight separately'),
        i('cₜ') + approx + value(learningRate) + product + value(decay) + product + enclosed(prev.weight) + approx + value(now.shrink));
    }
    equation(t('新权重','New weight'), i('θₜ') + approx + value(prev.weight)
      + (method === 'AdamW' ? minus + enclosed(now.shrink) : '') + minus + enclosed(learningRate * now.direction) + approx + value(now.weight));
    return rows.join('');
  }

  function deriveMethod(method) {
    const {display, i, n, o, row, f, root, sub, sup} = window.labMath;
    const eq = o('='), minus = o('−'), plus = o('+');
    const namedSub = (name, index, key) => '<msub data-symbol="' + key + '">' + i(name) + index + '</msub>';
    const subscript = (name, index) => namedSub(name, i(index), name + (index === 't' ? 'ₜ' : 'ₖ'));
    const square = term => sup(term, n(2));
    const parens = (...parts) => row(o('('), ...parts, o(')'));
    const at = name => subscript(name, 't');
    const old = name => namedSub(name, row(i('t'), minus, n(1)), name + 'ₜ₋₁');
    const eta = i('η'), eps = i('ε');
    const mu = method === 'Momentum' ? i('μ') : '<mi data-symbol="μ = E[z]">μ</mi>';
    const g = at('g'), theta = old('θ'), delta = at('Δ'), one = n(1);
    const b1 = namedSub('β', n(1), 'β₁'), b2 = namedSub('β', n(2), 'β₂');
    const zero = n(0);
    const sum = (lo, hi, term) => '<munderover>' + o('∑') + row(lo) + row(hi) + '</munderover>' + term;
    const past = term => sum(row(i('k'), eq, one), i('t'), term);
    const weighted = (beta, term) => past(sup(beta, row(i('t'), minus, i('k'))) + term);
    const complement = beta => parens(one, minus, beta);
    const finiteMass = beta => row(one, minus, sup(beta, i('t')));
    const dOver = (a, b) => f(row(i('d'), a), row(i('d'), b));
    const sections = [];
    function part(heading, explanation, ...lines) {
      sections.push('<li><h4>' + heading + '</h4><p>' + explanation + '</p>'
        + lines.map(line => '<div class="op-math-line">' + display(line) + '</div>').join('') + '</li>');
    }

    if (method === 'SGD') {
      part(t('在旧权重处取一个梯度','Take a gradient at the old weight'),
        t('把 gₜ 看作当前小批次损失的一个坐标导数。这个实验直接提供 gₜ，方便让六种方法看到完全相同的输入。','Read gₜ as one coordinate of the current minibatch gradient. This experiment supplies it directly so that every method receives the same inputs.'),
        g + eq + row(o('('), f(row(o('∂'), i('ℓₜ')), row(o('∂'), i('θ'))), o(')'),
          sub(o('|'), row(i('θ'), eq, theta))));
      part(t('用局部模型选择移动量','Choose a displacement using a local model'),
        t('设 s 为有符号的参数位移。用一阶近似 <span data-symbol="gₜ">gₜ</span><span data-symbol="s">s</span> 表示损失变化，再加上二次项来限制位移大小。学习率越大，同样位移的代价越低。','Let s be a signed change in weight. Approximate the loss change by <span data-symbol="gₜ">gₜ</span><span data-symbol="s">s</span> and penalize large displacements with a quadratic term. A larger learning rate makes a given displacement cheaper.'),
        i('Q') + parens(i('s')) + eq + g + i('s') + plus + f(square(i('s')), row(n(2), eta)));
      part(t('令局部模型的导数为零','Set the model derivative to zero'),
        t('η 为正，局部模型是凸二次函数。它的导数为零时取得最小值。解出 s，再加回旧权重。','For positive η this model is a convex quadratic. Set its derivative to zero, solve for s, then add that displacement to the old weight.'),
        dOver(i('Q'),i('s')) + eq + g + plus + f(i('s'), eta) + eq + zero,
        i('s') + eq + minus + eta + g,
        at('θ') + eq + theta + minus + eta + g);
    } else if (method === 'Momentum') {
      part(t('给较早梯度乘上逐次衰减的权重','Give older gradients geometrically smaller weights'),
        t('速度从 0 开始。上一步梯度的权重是 μ，再前一步是 <span data-math-text>μ²</span>。本实验采用累加式动量，最新梯度的系数为 1。','Velocity starts at zero. The preceding gradient gets weight μ and the one before it gets <span data-math-text>μ²</span>. This is the accumulating form of momentum, with coefficient 1 on the newest gradient.'),
        at('u') + eq + weighted(mu, subscript('g','k')));
      part(t('分离最新的一项','Separate the newest term'),
        t('拿掉最后一项 gₜ，剩余部分恰好等于旧速度乘 μ。因此每个权重只需要存一个速度值。','Remove the newest term gₜ. The remaining sum is exactly μ times the previous velocity, so one stored value is sufficient per weight.'),
        at('u') + eq + mu + old('u') + plus + g);
      part(t('用累积方向移动','Step along the accumulated direction'),
        t('一致的符号会累积，反向梯度会抵消部分旧速度。单步更新量取决于历史速度和当前梯度。','Matching signs reinforce one another while an opposite gradient cancels part of the old velocity. The update now depends on history as well as the latest gradient.'),
        delta + eq + eta + at('u'), at('θ') + eq + theta + minus + delta);
    } else if (method === 'AdaGrad' || method === 'RMSProp') {
      const adagrad = method === 'AdaGrad';
      const scale = at(adagrad ? 'G' : 'v');
      if (adagrad) {
        part(t('为该坐标累加历史能量','Accumulate the history of this coordinate'),
          t('从 <span data-math-text>G₀ = 0</span> 开始，把每个梯度平方以去掉符号。将历史求和的最后一项拆出，就得到只需一个状态量的递推式。','Begin at <span data-math-text>G₀ = 0</span>. Squaring removes the sign. Splitting the final term out of the sum gives a recurrence that stores just one value per weight.'),
          scale + eq + past(square(subscript('g','k'))), scale + eq + old('G') + plus + square(g));
      } else {
        part(t('把全部历史改为近期历史','Replace the cumulative sum with recent history'),
          t('从 <span data-math-text>v₀ = 0</span> 开始。用 β₂ 折扣旧的平方梯度，并给新平方梯度权重 <span data-math-text>1 − β₂</span>。早期的大梯度逐步失去影响。','Start at <span data-math-text>v₀ = 0</span>. Discount older squared gradients by β₂ and give the newest one weight <span data-math-text>1 − β₂</span>. An early spike gradually loses influence.'),
          scale + eq + complement(b2) + weighted(b2, square(subscript('g','k'))),
          scale + eq + b2 + old('v') + plus + complement(b2) + square(g));
      }
      part(t('让梯度尺度决定移动成本','Use gradient scale to price a displacement'),
        t('取平方根恢复梯度的量纲。把这个正尺度加上 ε，乘到局部模型的二次项上。状态越大，同样的移动就越昂贵。','The square root restores the units of the gradient. Add ε to keep the denominator positive and multiply the quadratic displacement cost by this scale. A larger state makes the same move more expensive.'),
        at('a') + eq + root(scale) + plus + eps,
        i('Q') + parens(i('s')) + eq + g + i('s') + plus + f(row(at('a'), square(i('s'))), row(n(2), eta)));
      part(t('对位移求导并解出更新','Differentiate with respect to displacement'),
        t('令导数为零，解出 s。分子保留当前梯度的符号，分母按这个坐标的历史尺度调节步幅。','Set the derivative to zero and solve for s. The numerator keeps the sign of the current gradient. The denominator adjusts the step to this coordinate’s historical scale.'),
        dOver(i('Q'),i('s')) + eq + g + plus + f(row(at('a'), i('s')), eta) + eq + zero,
        at('θ') + eq + theta + minus + eta + f(g, row(root(scale), plus, eps)));
    } else {
      const m = at('m'), v = at('v'), beta = i('β'), r = at('r'), z = at('z');
      part(t('分别保存方向与平方尺度','Track direction and squared magnitude'),
        t('两份状态都从 0 起步。m 混合带符号的梯度以估计方向。v 混合梯度平方以估计各坐标的尺度。','Both states start at zero. The signed-gradient average m tracks direction. The squared-gradient average v tracks each coordinate’s scale.'),
        m + eq + b1 + old('m') + plus + complement(b1) + g,
        v + eq + b2 + old('v') + plus + complement(b2) + square(g));
      part(t('展开从零开始的滑动平均','Unroll a zero-initialized moving average'),
        t('用 z 代表梯度或梯度平方，β 代表对应的衰减率。将递推式反复代入，得到每个历史样本的系数。','Let z stand for the gradient or its square and β for the corresponding decay. Repeated substitution reveals the coefficient of every past observation.'),
        r + eq + beta + old('r') + plus + complement(beta) + z,
        r + eq + complement(beta) + weighted(beta, subscript('z','k')));
      part(t('用几何级数找回缺失的权重','Find the missing mass with a geometric sum'),
        t('若 z 每一步的期望都等于 <span data-symbol="μ = E[z]">μ</span>，线性取期望后只需加总系数。前 t 步的总权重为 1 − <span data-symbol="β">β</span><sup data-symbol="t">t</sup>，因此早期平均值偏向初始值 0。','Assume the expected value of z is the same <span data-symbol="μ = E[z]">μ</span> at every step. By linearity of expectation, only the sum of the coefficients remains. At finite t their mass is 1 − <span data-symbol="β">β</span><sup data-symbol="t">t</sup>, pulling the estimate toward its zero initialization.'),
        sum(row(i('j'), eq, zero), row(i('t'), minus, one), sup(beta, i('j'))) + eq + f(finiteMass(beta), row(one, minus, beta)),
        i('E') + o('[') + r + o(']') + eq + mu + complement(beta) + f(finiteMass(beta), row(one, minus, beta)) + eq + mu + parens(finiteMass(beta)));
      part(t('各自除以实际权重和','Normalize each moment by its coefficient mass'),
        t('对 m 用 β₁，对 v 用 β₂。修正后，两份估计在上述假设下分别以梯度均值和梯度平方的均值为期望。','Use β₁ for m and β₂ for v. Under the stated assumption, the corrected estimates have the expected gradient and expected squared gradient respectively.'),
        at('m̂') + eq + f(m, finiteMass(b1)), at('v̂') + eq + f(v, finiteMass(b2)));
      part(t('按 CS336 讲义计算更新量','Compute the update with the CS336 convention'),
        t('把两个修正因子合并到步长 αₜ 中。用原始 vₜ 先开方，再加 ε。若把公式改写成修正矩的形式，ε 也要同步缩放。','Fold both corrections into αₜ. Take the square root of the uncorrected vₜ before adding ε. Rewriting the same update in terms of corrected moments also rescales ε.'),
        at('α') + eq + eta + f(root(finiteMass(b2)), finiteMass(b1)),
        delta + eq + at('α') + f(m, row(root(v), plus, eps)),
        delta + eq + eta + f(at('m̂'), row(root(at('v̂')), plus, f(eps, root(finiteMass(b2))))));
      if (method === 'AdamW') {
        part(t('将权重衰减与自适应更新解耦','Separate weight decay from the adaptive update'),
          t('若把 L₂ 惩罚放进损失，其导数 <span data-symbol="λ">λ</span><span data-symbol="θ">θ</span> 会进入 g，影响 m 和 v。AdamW 只将数据梯度送入矩估计，另外从旧权重中减去 <span data-symbol="η">η</span><span data-symbol="λ">λ</span><span data-symbol="θ">θ</span>，然后再减去自适应更新量。','An L₂ penalty in the loss contributes <span data-symbol="λ">λ</span><span data-symbol="θ">θ</span> to g, affecting both m and v. AdamW sends only the data gradient into the moments. It separately subtracts <span data-symbol="η">η</span><span data-symbol="λ">λ</span><span data-symbol="θ">θ</span> from the old weight, then subtracts the adaptive update.'),
          f(row(i('d'), parens(f(row(i('λ'), square(i('θ'))), n(2)))), row(i('d'), i('θ'))) + eq + i('λ') + i('θ'),
          at('c') + eq + eta + i('λ') + theta,
          at('θ') + eq + theta + minus + at('c') + minus + delta);
      } else {
        part(t('从旧权重中减去更新量','Subtract the update from the old weight'),
          t('一阶矩决定方向，二阶矩调节大小。这里的更新只含数据梯度。可切换到 AdamW，比较增加独立收缩项后的同一步。','The first moment sets the direction and the second adjusts the scale. This update uses the data gradient alone. Switch to AdamW to examine the same step with a separate decay term.'),
          at('θ') + eq + theta + minus + delta);
      }
    }
    return sections.join('');
  }

  function drawChart(svg, paths, method, step) {
    const width = Math.max(235, Math.round(svg.getBoundingClientRect().width) || 560);
    const height = width < 420 ? 208 : 248;
    const left = 50, right = width - 12, top = 22, bottom = height - 29;
    const weights = Object.values(paths).flatMap(path => path.map(s => s.weight));
    const minimum = Math.min(...weights), maximum = Math.max(...weights);
    const padding = Math.max((maximum - minimum) * 0.09, 0.1);
    const low = minimum - padding, high = maximum + padding, length = paths.SGD.length - 1;
    const x = i => left + (right - left) * i / length;
    const y = w => bottom - (bottom - top) * (w - low) / (high - low);
    const labels = [];
    for (let i = 0; i <= 4; i++) {
      const val = low + i * (high - low) / 4;
      labels.push(`<line class="op-grid" x1="${left}" y1="${y(val)}" x2="${right}" y2="${y(val)}"/><text x="${left - 5}" y="${y(val) + 4}" text-anchor="end">${format(Number(val.toFixed(2)))}</text>`);
    }
    for (let i = 0; i <= length; i++) {
      if (i === 0 || i === length || i % Math.ceil(length / 5) === 0) labels.push(`<text x="${x(i)}" y="${bottom + 17}" text-anchor="middle">${i}</text>`);
    }
    const sorted = methods.filter(name => name !== method).concat(method);
    const trajectories = sorted.map(name => {
      const points = paths[name].map((state, index) => x(index).toFixed(2) + ',' + y(state.weight).toFixed(2)).join(' ');
      return `<polyline fill="none" stroke="${colors[methods.indexOf(name)]}" stroke-width="${name === method ? 2.9 : 1.4}" opacity="${name === method ? 1 : .58}" points="${points}"/>`;
    });
    const value = format(paths[method][step].weight);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("aria-label", t(`各优化器的权重随步数变化。第 ${step} 步，${method} 的权重为 ${value}。`, `Weight versus step for all optimizers. At step ${step}, ${method} has weight ${value}.`));
    svg.innerHTML = labels.join('') + trajectories.join('') +
      `<line class="op-cursor" x1="${x(step)}" x2="${x(step)}" y1="${top}" y2="${bottom}"/><circle fill="${colors[methods.indexOf(method)]}" stroke="white" stroke-width="2" cx="${x(step)}" cy="${y(paths[method][step].weight)}" r="5"/><text data-symbol="θ" x="${left}" y="12">θ</text><text x="${right}" y="${height - 1}" text-anchor="end">${t("步数", "Step")}</text>`;
  }

  window.labs.optimizers = function (container, state) {
    let method = state?.method ?? "SGD";
    let gradients = state?.gradients.slice() ?? defaultGradients.slice();
    let step = state?.step ?? 0;
    let rate = state?.rate ?? 0.1, decay = state?.decay ?? 0.1;
    const find = selector => container.querySelector(selector);
    container.innerHTML = `<div class="op-lab">
      <div class="op-choices" role="group" aria-label="${t('选择优化器','Choose an optimizer')}">${methods.map((name, i) => `<button type="button" data-method="${name}" style="--method-color:${colors[i]}"><i aria-hidden="true"></i>${name}</button>`).join('')}</div>
      <div class="op-layout">
        <section class="op-panel" aria-labelledby="op-chart-title">
          <h2 id="op-chart-title">${t('同一串梯度，六条权重轨迹', 'One gradient stream, six weight trajectories')}</h2>
          <p>${t('所有方法均从 <span data-math-text>θ₀ = 2</span> 开始，依次接收下方同一串梯度。纵轴是权重，竖线标记正在查看的步骤。轨迹只描述对这组输入的响应。', 'Every method starts at <span data-math-text>θ₀ = 2</span> and receives the same gradients in order. The vertical axis is the weight. The cursor marks the selected step. Each curve shows the response to this input stream.')}</p>
          <svg class="op-chart" role="img"></svg>
          <div class="op-controls"><button data-back type="button">${t('上一步','Previous')}</button><output data-position></output><button class="op-primary" data-next type="button">${t('走一步','Step')}</button><button data-reset type="button">${t('回到起点','Reset step')}</button></div>
          <div class="op-parameters">
            <label for="op-rate">${t('学习率','Learning rate')} <span data-symbol="η">η</span> <output data-rate-label></output></label><input id="op-rate" type="range" min="0.01" max="0.3" step="0.01">
            <label for="op-decay">${t('AdamW 衰减系数','AdamW decay')} <span data-symbol="λ">λ</span> <output data-decay-label></output></label><input id="op-decay" type="range" min="0" max="0.5" step="0.01">
            <form class="op-sequence"><label for="op-seq">${t('梯度序列','Gradient stream')}</label><div><input id="op-seq" type="text" spellcheck="false" maxlength="360" aria-describedby="op-seq-hint op-seq-error"><button>${t('应用','Apply')}</button></div><small id="op-seq-hint">${t('输入 1 至 24 个数（−100 至 100），用逗号或空格分隔。','Enter 1–24 numbers from −100 to 100, separated by commas or spaces.')}</small><small class="op-error" id="op-seq-error" role="status"></small></form>
          </div>
        </section>
        <section class="op-panel" aria-labelledby="op-method"><h2 id="op-method"></h2><p data-motivation></p><h3 data-update-title></h3><p class="op-settings" data-settings></p><dl class="op-calcs"></dl></section>
      </div>
      <section class="op-derivation"><h2 data-derivation-title></h2><ol data-derivation></ol></section>
      <section class="op-compare"><h2>${t('方法如何取舍','Choosing among methods')}</h2><table><thead><tr><th scope="col">${t('方法','Method')}</th><th scope="col">${t('适用之处','Strength')}</th><th scope="col">${t('代价与局限','Trade-off')}</th></tr></thead><tbody>${methods.map(name=>{const copy=describe(name);return `<tr><th scope="row">${name}</th><td>${copy[2]}</td><td>${copy[3]}</td></tr>`;}).join('')}</tbody></table></section>
      <div class="op-reading"><h2>${t('对应 CS336 作业','Connection to CS336')}</h2><p>${t('作业 1 第 4.3 节要求实现 AdamW。这里沿用讲义的计算顺序，将偏差修正合并到步长 <span data-symbol="αₜ">αₜ</span>，分母使用未经修正的 <span data-math-text>√vₜ + ε</span>，并先对旧权重做衰减。','Section 4.3 of Assignment 1 asks you to implement AdamW. As in the handout, fold the bias correction into the step size <span data-symbol="αₜ">αₜ</span>, use the uncorrected <span data-math-text>√vₜ + ε</span> denominator, and decay the old weight before subtracting the gradient update.')}</p><div class="op-links"><a href="https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf">CS336 · ${t('作业 1 讲义','Assignment 1 handout')}</a><a href="https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf">Hinton · Momentum &amp; RMSProp</a><a href="https://jmlr.org/papers/v12/duchi11a.html">Duchi et al. · AdaGrad</a><a href="https://arxiv.org/abs/1412.6980">Kingma &amp; Ba · Adam</a><a href="https://arxiv.org/abs/1711.05101">Loshchilov &amp; Hutter · AdamW</a></div></div>
    </div>`;
    const rateInput = find('#op-rate'), decayInput = find('#op-decay'), sequence = find('#op-seq');
    rateInput.value = rate; decayInput.value = decay;
    sequence.value = state?.draft ?? gradients.join(', ');
    const validationMessage = t('请检查数值个数和范围。','Check the length and range of the gradient stream.');
    if (state?.invalid) {
      sequence.setAttribute('aria-invalid', 'true');
      find('.op-error').textContent = validationMessage;
    }
    let paths;
    function calculate() {
      paths = Object.fromEntries(methods.map(name => [name, simulate(name, gradients, rate, decay)]));
    }
    function render() {
      const copy = describe(method), example = Math.max(1, step);
      find('#op-method').textContent = method + ' · ' + copy[0];
      find('[data-motivation]').textContent = copy[1];
      if (find('[data-derivation]').dataset.method !== method) {
        find('[data-derivation-title]').textContent = t(method + ' 更新规则的推导', 'Deriving the ' + method + ' update');
        find('[data-derivation]').innerHTML = deriveMethod(method);
        find('[data-derivation]').dataset.method = method;
      }
      find('[data-update-title]').innerHTML = (step ? t('本步计算', 'Worked update') : t('预览第一步', 'Preview of the first update')) + ' · <span data-math-text>t = ' + example + '</span>';
      const settings = ['gₜ = ' + format(gradients[example - 1]), 'η = ' + format(rate)];
      if (method === 'Momentum') settings.push('μ = 0.9');
      if (method === 'Adam' || method === 'AdamW') settings.push('β₁ = 0.9');
      if (['RMSProp','Adam','AdamW'].includes(method)) settings.push('β₂ = 0.99');
      if (!['SGD','Momentum'].includes(method)) settings.push('ε = 10⁻⁸');
      if (method === 'AdamW') settings.push('λ = ' + format(decay));
      find('[data-settings]').innerHTML = settings.map(value => '<span data-math-text>' + value + '</span>').join(' · ');
      find('.op-calcs').innerHTML = workedUpdate(method, paths[method], example, gradients[example - 1], rate, decay);
      find('[data-position]').innerHTML = t(`第 ${step} 步，共 ${gradients.length} 步`, `Step ${step} of ${gradients.length}`) + ' · <span data-math-text>θ = ' + format(paths[method][step].weight) + '</span>';
      find('[data-next]').disabled = step === gradients.length;
      find('[data-back]').disabled = find('[data-reset]').disabled = step === 0;
      find('[data-rate-label]').textContent = rate.toFixed(2);
      find('[data-decay-label]').textContent = decay.toFixed(2);
      for (const button of container.querySelectorAll('[data-method]')) button.setAttribute('aria-pressed', button.dataset.method === method);
      drawChart(find('.op-chart'), paths, method, step);
    }
    const events = new AbortController(), listener = { signal: events.signal };
    for (const button of container.querySelectorAll('[data-method]')) button.addEventListener('click', () => { method = button.dataset.method; render(); }, listener);
    find('[data-next]').addEventListener('click', () => { step++; render(); }, listener);
    find('[data-back]').addEventListener('click', () => { step--; render(); }, listener);
    find('[data-reset]').addEventListener('click', () => { step = 0; render(); }, listener);
    for (const input of [rateInput, decayInput]) input.addEventListener('input', () => {
      rate = Number(rateInput.value); decay = Number(decayInput.value); calculate(); render();
    }, listener);
    find('.op-sequence').addEventListener('submit', event => {
      event.preventDefault();
      const tokens = sequence.value.trim().split(/[\s,，]+/u).filter(Boolean);
      const values = tokens.map(Number);
      if (!values.length || values.length > 24 || values.some(n => !Number.isFinite(n) || Math.abs(n) > 100)) {
        sequence.setAttribute('aria-invalid','true');
        find('.op-error').textContent = validationMessage;
        return;
      }
      sequence.removeAttribute('aria-invalid'); find('.op-error').textContent = '';
      gradients = values; step = 0; calculate(); render();
    }, listener);
    calculate(); render();
    const chart = find('.op-chart');
    const observer = new ResizeObserver(() => drawChart(chart, paths, method, step));
    observer.observe(chart.parentElement);
    return {
      getState: () => ({method, gradients: gradients.slice(), step, rate, decay, draft: sequence.value, invalid: sequence.getAttribute('aria-invalid') === 'true'}),
      dispose() { events.abort(); observer.disconnect(); }
    };
  };
})();
