(() => {
  "use strict";

  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const density = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
  // Normal CDF, Abramowitz and Stegun 26.2.17 (absolute error below 8e-8).
  function normalCDF(x) {
    if (x === 0) return 0.5;
    const t = 1 / (1 + 0.2316419 * Math.abs(x));
    const tail = density(x) * t * (0.319381530 + t * (-0.356563782 + t *
      (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return x < 0 ? tail : 1 - tail;
  }

  const silu = x => x * sigmoid(x);
  const dSilu = x => sigmoid(x) * (1 + x * (1 - sigmoid(x)));
  const fmt = x => String(Number(x.toFixed(4)));
  const keys = ["identity", "sigmoid", "tanh", "relu", "leaky", "gelu", "silu", "swiglu"];
  const labels = {identity: "Identity", sigmoid: "Sigmoid", tanh: "tanh", relu: "ReLU", leaky: "Leaky ReLU", gelu: "GELU", silu: "SiLU", swiglu: "SwiGLU"};
  // For the gated case the same scalar moves one coordinate of a 2D input.
  // The displayed function and its derivative describe that specific slice.
  function point(key, x) {
    const s = sigmoid(x);
    switch (key) {
      case "identity": return [x, 1];
      case "sigmoid": return [s, s * (1 - s)];
      case "tanh": { const h = Math.tanh(x); return [h, 1 - h * h]; }
      case "relu": return [Math.max(0, x), x > 0 ? 1 : 0];
      case "leaky": return [Math.max(0.1 * x, x), x > 0 ? 1 : 0.1];
      case "gelu": return [x * normalCDF(x), normalCDF(x) + x * density(x)];
      case "silu": return [silu(x), dSilu(x)];
      case "swiglu": {
        const g = x - 1, v = 0.5 * x + 1;
        return [v * silu(g), 0.5 * silu(g) + v * dSilu(g)];
      }
    }
  }
  const kink = key => key === "relu" || key === "leaky";
  function lessonCopy(t) {
    return {
      identity: [
        t("两层之间为什么要加激活函数？", "Why insert a function between layers?"),
        t("让 f(x) = x，第二个线性层就能和第一个合并。例如 3(2x + 1) − 4 = 6x − 1。把它与 ReLU 的折线对照，看看一个输入区间能否有不同的斜率。", "With f(x) = x, two affine layers collapse into one. For example, 3(2x + 1) − 4 = 6x − 1. Compare that single slope with the two slopes of ReLU."),
        t("原样传值，局部梯度恒为 1。", "Passes values through with unit slope."),
        t("堆叠仿射层仍只有一个仿射变换。", "Stacked affine layers still give an affine map."),
        t("连续值回归的输出层，以及维度相同的残差捷径。", "Continuous regression outputs and same-shape residual shortcuts.")
      ],
      sigmoid: [
        t("把实数压进 0 和 1 之间", "Squash a real number into (0, 1)"),
        t("Sigmoid 把输入变成平滑的开关。在 x = 0 附近，小改动最明显。试把 x 拉到 4，再看导数，接近饱和的门对输入变化不敏感。", "Sigmoid acts as a smooth gate. Small input changes matter most near x = 0. Move x to 4 and inspect the slope as the gate approaches saturation."),
        t("平滑、有界，适合表示门的开合。", "Smooth and bounded, useful as a gate."),
        t("最大斜率只有 0.25，两端趋近 0。", "Slope peaks at 0.25 and fades in both tails."),
        t("二分类输出的概率，以及 LSTM 的输入门、遗忘门和输出门。", "Binary class probabilities and the input, forget, and output gates of an LSTM.")
      ],
      tanh: [
        t("让压缩后的值保留正负号", "Keep the sign of a bounded signal"),
        t("tanh 把值压到 −1 和 1 之间，并通过原点。把它与 Sigmoid 放在同一张图上，比较零点和两端的斜率。", "Tanh maps inputs into (−1, 1) and passes through the origin. Compare its slope with sigmoid at the origin and in the tails."),
        t("关于原点对称，零点斜率为 1。", "Symmetric around zero with unit slope at the origin."),
        t("较大的正负输入都使梯度趋近 0。", "Large positive and negative inputs saturate."),
        t("LSTM 用它生成写入记忆单元的候选值。", "An LSTM uses tanh to generate candidate values for its cell state.")
      ],
      relu: [
        t("让正信号直接通过", "Pass positive signals through"),
        t("ReLU 把负数变成 0，正数直接通过。与 tanh 比较 x = 4 的斜率，再改成 −1，观察哪一侧的梯度完全消失。", "ReLU clips negatives to zero and passes positive inputs through. Compare its slope with tanh at x = 4, then try −1 and inspect the blocked gradient."),
        t("计算简单，正半轴斜率恒为 1。", "Cheap to compute, with unit slope for positive inputs."),
        t("持续为负的单元在此处得不到梯度。", "A unit that stays negative receives zero local gradient."),
        t("多层感知机的隐藏层，以及 ResNet 卷积残差块。", "Hidden layers of MLPs and convolutional residual blocks in ResNet.")
      ],
      leaky: [
        t("为负信号留一条梯度通路", "Keep a gradient for negative inputs"),
        t("把 ReLU 的平坦左半边换成小斜率，这里取 0.1。在 x = −2 时，值和斜率都留下了。", "Replace the flat negative half of ReLU with a small slope, here 0.1. Try x = −2 and check the surviving value and slope."),
        t("负半轴仍能回传梯度。", "Negative inputs retain a gradient."),
        t("需选择负斜率，零点仍有折角。", "Requires a negative-side slope and has a kink at zero."),
        t("DCGAN 判别器识别图像真伪，原论文中负半轴斜率为 0.2。", "The DCGAN image discriminator uses a negative slope of 0.2.")
      ],
      gelu: [
        t("用平滑的权重替代硬阈值", "Replace the hard threshold with a smooth weight"),
        t("GELU 把输入 x 乘以 0 和 1 之间的权重 Φ(x)。分别试试 x = −1 和 x = 1，看看两者各保留了多少。", "GELU multiplies x by a weight Φ(x) between 0 and 1. Try x = −1 and x = 1 and compare how much of each input passes through."),
        t("过渡平滑，保留部分负信号。", "Smooth transition that retains some negative signal."),
        t("精确计算需要正态累积分布，负端梯度趋小。", "The exact form needs a normal CDF, and the negative tail flattens."),
        t("BERT 编码器的前馈网络。", "The feed-forward networks in BERT encoders.")
      ],
      silu: [
        t("让输入调节自己的通过量", "Let an input control how much of itself passes"),
        t("SiLU 用 Sigmoid 给同一个输入加权。在零点，门值是 0.5，于是局部斜率也是 0.5。与 GELU 对照，观察两个平滑过渡的宽度。", "SiLU weights an input with its own sigmoid. At zero, the gate is 0.5 and the slope is 0.5. Compare the width of its smooth transition with GELU."),
        t("连续光滑，正端近似线性。", "Smooth and nearly linear for large positive inputs."),
        t("需要计算 Sigmoid，较负的输入仍趋于饱和。", "Requires a sigmoid and still flattens far into the negative tail."),
        t("EfficientNet 图像分类器采用该函数，也称为 Swish（β = 1）。", "EfficientNet image classifiers use SiLU, also called Swish with β = 1.")
      ],
      swiglu: [
        t("让另一个投影控制信息流", "Let a separate projection control the value"),
        t("对同一输入 h 分别求 g = hWg 和 v = hWv，再算 z = v ⊙ SiLU(g)。曲线只画下方固定权重、h = [x, 1] 时的一维切片。前馈层最后还用 Wo 将 z 投影回输出维度。", "Project the same h into g = hWg and v = hWv, then compute z = v ⊙ SiLU(g). The curve shows a one-dimensional slice with the weights below and h = [x, 1]. The feed-forward layer then projects z to its output dimension with Wo."),
        t("门和值来自不同的可学习投影，能相乘交互。", "Separate learned gate and value projections can interact multiplicatively."),
        t("固定中间宽度时，比单分支前馈层多一个投影。", "At equal intermediate width, the extra projection adds parameters and compute."),
        t("Llama 2 的前馈层，以及 CS336 作业一的 Transformer 前馈层。", "Feed-forward blocks in Llama 2 and the Transformer in CS336 Assignment 1.")
      ]
    };
  }

  function activationMath(key, value, t) {
    const {row, i, n, o, sup, f, root, display} = window.labMath;
    const x = i("x"), h = i("h"), g = i("g"), v = i("v"), z = i("z");
    const uTerm = key === "tanh" ? "u (tanh)" : "u (Sigmoid)";
    const u = `<mi data-symbol="${uTerm}">u</mi>`;
    const plus = o("+"), minus = o("−"), times = o("×"), eq = o("="), near = o("≈");
    const one = n(1), two = n(2), zero = n(0);
    const brackets = a => row(o("("), a, o(")"));
    const call = (name, arg) => row(i(name), brackets(arg));
    const number = v => n(fmt(v).replace("-", "−"));
    const productFactor = v => v < 0 ? brackets(number(v)) : number(v);
    const ePower = exponent => sup(i("e"), exponent);
    const differential = '<mi mathvariant="normal">d</mi>';
    const D = (val, arg = x) => f(row(differential, val), row(differential, arg));
    const line = (...pieces) => '<div class="ac-math-line">' + display(row(...pieces)) + "</div>";
    const rule = (explanation, ...lines) => {
      const text = explanation.replace(/\bu\b/g, `<span data-symbol="${uTerm}">u</span>`);
      return '<li><p data-math-text>' + text + '</p>' + lines.join("") + '</li>';
    };
    const vector = (...parts) => row(o("["), ...parts.flatMap((v, j) => j ? [o(","), v] : [v]), o("]"));
    const fx = call("f", x), prime = call("f′", x);
    const fxAt = call("f", number(value)), primeAt = call("f′", number(value));
    const sigma = call("σ", x), phi = call("φ", x), cdf = call("Φ", x);
    const [out, grad] = point(key, value);
    const result = {formula: "", steps: [], example: []};

    switch (key) {
      case "identity": {
        result.formula = line(fx, eq, x);
        result.steps = [
          rule(t("把输入从 x 增加到 x+h，输出也增加 h。", "Raise the input from x to x+h. The output increases by exactly h."),
            line(call("f", row(x, plus, h)), minus, fx, eq, brackets(row(x, plus, h)), minus, x),
            line(brackets(row(x, plus, h)), minus, x, eq, h)),
          rule(t("将变化量相除，再令非零的 h 趋近零。", "Divide the two changes, then let the nonzero increment h approach zero."),
            line(prime, eq, '<munder><mo>lim</mo><mrow><mi>h</mi><mo>→</mo><mn>0</mn></mrow></munder>', f(h, h), eq, one))
        ];
        result.example = [line(fxAt, eq, number(out)), line(primeAt, eq, number(grad))];
        break;
      }
      case "sigmoid": {
        const exp = ePower(row(minus, x));
        const den = row(one, plus, exp);
        const s = sigmoid(value);
        result.formula = line(sigma, eq, f(one, den));
        result.steps = [
          rule(t("把分母记为 u。求指数的导数时，指数 −x 再贡献一个负号。", "Call the denominator u. Differentiating the exponent −x contributes a minus sign."),
            line(u, eq, den), line(D(u), eq, minus, exp)),
          rule(t("对倒数求导，再乘以内层的导数。两个负号相消。", "Differentiate the reciprocal and multiply by the inner derivative. The two minus signs cancel."),
            line(D(i("σ")), eq, minus, f(one, sup(u, two)), o("·"), D(u), eq, f(exp, sup(u, two)))),
          rule(t("把分母的两个因子拆开。第一项是门值，第二项是 1 减去门值。", "Split the denominator into two factors. The first is the gate value and the second is its complement."),
            line(f(exp, sup(u, two)), eq, f(one, u), o("·"), f(row(u, minus, one), u)),
            line(prime, eq, sigma, brackets(row(one, minus, sigma))))
        ];
        result.example = [line(call("σ", number(value)), eq, f(one, row(one, plus, ePower(number(-value)))), near, number(out)),
          line(primeAt, near, number(s), times, brackets(row(one, minus, number(s))), near, number(grad))];
        break;
      }
      case "tanh": {
        const up = row(u, plus, one), um = row(u, minus, one), den = sup(brackets(up), two);
        result.formula = line(fx, eq, call("tanh", x), eq, f(row(ePower(row(two, x)), minus, one), row(ePower(row(two, x)), plus, one)));
        result.steps = [
          rule(t("用 u 表示重复出现的指数，再对 u 求导。", "Substitute u for the repeated exponential and differentiate it."),
            line(u, eq, ePower(row(two, x)), o(","), D(u), eq, two, u)),
          rule(t("商法则给出函数对 u 的导数。分子中两项的 u 正好抵消。", "Apply the quotient rule with respect to u. The two u terms in the numerator cancel."),
            line(D(i("f"), u), eq, f(row(brackets(up), minus, brackets(um)), den)),
            line(D(i("f"), u), eq, f(two, den))),
          rule(t("乘上 u 对 x 的导数。把分母与分子的平方差展开，得到只用输出值的表达式。", "Multiply by the derivative of u with respect to x. The difference of the two squares below gives a formula in terms of the output."),
            line(D(i("f")), eq, f(row(n(4), u), den)),
            line(den, minus, sup(brackets(um), two), eq, n(4), u),
            line(prime, eq, one, minus, sup(brackets(fx), two)))
        ];
        const uv = Math.exp(2 * value);
        result.example = [line(u, eq, ePower(number(2 * value)), near, number(uv)),
          line(fxAt, near, f(row(number(uv), minus, one), row(number(uv), plus, one)), near, number(out)),
          line(primeAt, near, one, minus, sup(productFactor(out), two), near, number(grad))];
        break;
      }
      case "relu":
      case "leaky": {
        const a = key === "relu" ? 0 : 0.1;
        const cases = (left, right, rightSign) => row(o("{"), '<mtable columnalign="left left" columnspacing="1em"><mtr><mtd>' +
          left + '</mtd><mtd>' + row(x, o("<"), zero) + '</mtd></mtr><mtr><mtd>' + right + '</mtd><mtd>' +
          row(x, o(rightSign), zero) + '</mtd></mtr></mtable>');
        const leftLimit = (side, branch) => line(
          '<munder><mo>lim</mo><mrow><mi>h</mi><mo>→</mo><msup><mn>0</mn><mo>' + side + '</mo></msup></mrow></munder>',
          f(row(call("f", h), minus, call("f", zero)), h), eq, branch);
        result.formula = line(fx, eq, cases(a ? row(number(a), x) : zero, x, "≥"));
        result.steps = [
          rule(t("分别对零点两侧的直线求导。斜率就是 x 的系数。", "Differentiate the straight line on each side of zero. Its slope is the coefficient of x."),
            line(prime, eq, cases(number(a), one, ">"))),
          rule(t("在零点分别从左、右取差商极限。两个值不同，因此该点没有普通导数。", "At zero take the difference quotient from each side. The two limits differ, so the ordinary derivative is undefined there."),
            leftLimit("−", number(a)), leftLimit("+", one)),
          rule(t(`本实验在零点反传时选左侧斜率 ${a}。图中实心取值遵循这一约定。`,
            `For backpropagation at zero, this lab uses the left slope, ${a}. The plotted value follows this convention.`))
        ];
        result.example = [line(fxAt, eq, call("max", row(number(a * value), o(","), number(value))), eq, number(out)),
          value === 0 ? '<p>' + t(`此处不可导，反传取 ${a}。`, `The derivative is undefined here. Backprop uses ${a}.`) + '</p>' :
            line(primeAt, eq, number(grad))];
        break;
      }
      case "gelu": {
        result.formula = line(fx, eq, x, cdf);
        result.steps = [
          rule(t("标准正态密度 φ 给出每一点的密度。把密度从负无穷积分到 x，就得到累积概率 Φ。", "The standard normal density φ gives the density at each point. Integrating up to x gives the cumulative probability Φ."),
            line(phi, eq, f(ePower(row(minus, f(sup(x, two), two))), root(row(two, i("π"))))),
            line(cdf, eq, '<msubsup><mo>∫</mo><mrow><mo>−</mo><mi>∞</mi></mrow><mi>x</mi></msubsup>', call("φ", i("t")), differential, i("t"))),
          rule(t("由微积分基本定理，累积概率在 x 处的斜率就是该点密度。", "By the fundamental theorem of calculus, the slope of the CDF at x equals the density there."),
            line(D(i("Φ")), eq, phi)),
          rule(t("对 x 与累积概率的乘积求导，分别让两个因子变化一次。", "Apply the product rule, differentiating one factor at a time."),
            line(prime, eq, one, o("·"), cdf, plus, x, phi))
        ];
        result.example = [line(call("Φ", number(value)), near, number(normalCDF(value)), o(","), call("φ", number(value)), near, number(density(value))),
          line(fxAt, near, number(value), times, number(normalCDF(value)), near, number(out)),
          line(primeAt, near, number(normalCDF(value)), plus, productFactor(value), times, number(density(value)), near, number(grad))];
        break;
      }
      case "silu": {
        const s = '<mi data-symbol="s (SiLU)">s</mi>', sv = sigmoid(value);
        result.formula = line(fx, eq, x, sigma);
        result.steps = [
          rule(t("先单独看 Sigmoid 门。它的导数可以用门值本身计算。", "First isolate the sigmoid gate. Its derivative can be computed from its own value."),
            line(s, eq, f(one, row(one, plus, ePower(row(minus, x))))), line(D(s), eq, s, brackets(row(one, minus, s)))),
          rule(t("乘积的第一项来自输入本身，第二项来自输入改变门值。", "In the product rule one term comes from the input itself and the other from the changing gate."),
            line(D(i("f")), eq, s, plus, x, D(s))),
          rule(t("把门的导数代回第二项。", "Substitute the derivative of the gate into the second term."),
            line(prime, eq, s, plus, x, s, brackets(row(one, minus, s))))
        ];
        const gateSlope = sv * (1 - sv);
        result.example = [line(s, near, number(sv)),
          line(fxAt, near, number(value), times, number(sv), near, number(out)),
          line(call("σ′", number(value)), near, number(sv), brackets(row(one, minus, number(sv))), near, number(gateSlope)),
          line(primeAt, near, number(sv), plus, productFactor(value), times, number(gateSlope)),
          line(primeAt, near, number(grad))];
        break;
      }
      case "swiglu": {
        const gv = value - 1, vv = value * 0.5 + 1;
        const gate = call("SiLU", g), ds = call("SiLU′", g);
        const W = k => `<msub data-symbol="W${k}">${i("W")}${i(k)}</msub>`;
        const gateValue = '<mi data-symbol="s (SwiGLU)">s</mi>';
        const inputRow = '<mi data-symbol="h (SwiGLU)">h</mi>';
        result.formula = line(z, eq, v, o("·"), gate);
        result.steps = [
          rule(t("固定两组权重，让输入的第一个坐标 x 变化。两个线性投影从同一行输入读出不同的值。", "Fix both sets of weights and vary the first input coordinate x. The two projections read different values from the same row."),
            line(inputRow, eq, vector(x, one)),
            line(W("g"), eq, sup(vector(one, number(-1)), i("T")), o(","), W("v"), eq, sup(vector(n(0.5), one), i("T"))),
            line(g, eq, inputRow, W("g"), eq, x, minus, one),
            line(v, eq, inputRow, W("v"), eq, n(0.5), x, plus, one)),
          rule(t("用乘积法则把变化拆成值分支和门分支，再对门分支应用链式法则。", "Use the product rule for the value and gate branches, then apply the chain rule through the gate."),
            line(D(z), eq, D(v), gate, plus, v, ds, D(g)),
            line(D(v), eq, n(0.5), o(","), D(g), eq, one),
            line(gateValue, eq, call("σ", g)),
            line(ds, eq, gateValue, plus, g, gateValue, brackets(row(one, minus, gateValue)))),
          rule(t("最后的输出投影将一个中间值映射回两个输出坐标。每个坐标的导数乘上对应的输出权重。", "The final projection maps the gated unit to two output coordinates. Scale the derivative for each coordinate by its output weight."),
            line(W("o"), eq, vector(two, number(-1))),
            line(i("o"), eq, z, W("o"), o(","), D(i("o")), eq, D(z), W("o")))
        ];
        result.example = [
          line(g, eq, number(value), minus, one, eq, number(gv)),
          line(v, eq, n(0.5), times, productFactor(value), plus, one, eq, number(vv)),
          line(call("SiLU", number(gv)), near, number(silu(gv))),
          line(z, near, number(vv), times, productFactor(silu(gv)), near, number(out)),
          line(D(z), near, n(0.5), times, productFactor(silu(gv)), plus, productFactor(vv), times, productFactor(dSilu(gv))),
          line(D(z), near, number(grad)),
          line(i("o"), near, vector(number(2 * out), number(-out))),
          line(D(i("o")), near, vector(number(2 * grad), number(-grad)))
        ];
        break;
      }
    }
    return result;
  }

  const chart = {left: 45, right: 496, top: 20, bottom: 213, width: 520, height: 250};
  const chartX = x => chart.left + (x + 4) / 8 * (chart.right - chart.left);

  function graphSVG(key, compare, slope, x) {
    const lines = [key, compare];
    const values = lines.map(k => Array.from({length: 201}, (_, i) => point(k, (i - 100) / 25)[slope ? 1 : 0]));
    const low = Math.min(0, ...values.flat()), high = Math.max(0.1, ...values.flat());
    const step = [0.1, 0.2, 0.25, 0.5, 1, 2, 3, 4, 5, 10].find(n => (high - low) / n <= 5) || 10;
    const min = Math.floor(low / step) * step, max = Math.ceil(high / step) * step;
    const y = value => chart.bottom - 5 - (value - min) / (max - min) * (chart.bottom - chart.top - 10);
    const out = [];
    for (let value = min; value <= max + 1e-8; value += step) {
      out.push(`<line class="ac-gridline" x1="${chart.left}" x2="${chart.right}" y1="${y(value)}" y2="${y(value)}"/><text x="${chart.left - 9}" y="${y(value) + 4}" text-anchor="end">${fmt(value)}</text>`);
    }
    for (const tick of [-4,-2,0,2,4]) {
      out.push(`<line class="ac-gridline" x1="${chartX(tick)}" x2="${chartX(tick)}" y1="${chart.top}" y2="${chart.bottom}"/><text x="${chartX(tick)}" y="${chart.bottom + 18}" text-anchor="middle">${tick}</text>`);
    }
    out.push(`<path class="ac-axis" d="M ${chart.left} ${y(0)} H ${chart.right} M ${chartX(0)} ${chart.top} V ${chart.bottom}"/><text data-symbol="x" x="${chart.right + 11}" y="${chart.bottom + 18}">x</text>`);
    for (const line of [1,0]) {
      const k = lines[line], jump = slope && kink(k);
      const path = values[line].map((v, i) => {
        const x = chartX((i - 100) / 25);
        if (jump && i === 101) return `M ${chartX(0)} ${y(v)} L ${x} ${y(v)}`;
        return `${i === 0 ? "M" : "L"} ${x.toFixed(2)} ${y(v).toFixed(2)}`;
      }).join(" ");
      const style = line ? "ac-secondary" : "ac-primary";
      out.push(`<path class="ac-line ${style}" d="${path}"/>`);
      if (jump) out.push(`<circle class="ac-open ${style}" cx="${chartX(0)}" cy="${y(1)}" r="3"/>`);
    }
    out.push(`<path class="ac-cursor" d="M ${chartX(x)} ${chart.top} V ${chart.bottom}"/>`);
    for (const line of [1,0]) {
      const reading = point(lines[line], x)[slope ? 1 : 0];
      out.push(`<circle class="ac-marker ${line ? "ac-secondary" : "ac-primary"}" cx="${chartX(x)}" cy="${y(reading)}" r="${line ? 5 : 3.25}"/>`);
    }
    return out.join("");
  }

  window.labs.activations = function renderActivations(container, saved) {
    const t = (zh, en) => window.llmLocale.t(zh, en);
    const requestedTopic = new URL(location.href).searchParams.get("topic");
    let key = keys.includes(saved?.key) ? saved.key : "identity";
    if (requestedTopic !== null) key = keys.includes(requestedTopic) ? requestedTopic : "identity";
    let compare = keys.includes(saved?.compare) ? saved.compare : "relu";
    if (compare === key) compare = key === "relu" ? "identity" : "relu";
    let x = saved?.x ?? -1, slope = saved?.slope ?? false;
    const copy = lessonCopy(t);
    const label = k => k === "identity" ? t("恒等函数", "Identity") : labels[k];
    const curveLabel = k => k === "swiglu" ? t("SwiGLU 示例切片", "SwiGLU example slice") : label(k);
    const columns = [t("函数或模块", "Function or block"), t("优势", "Strength"), t("局限", "Limitation"), t("应用场景", "Typical uses")];
    container.innerHTML = `<div class="ac-lab">
      <nav class="ac-topics" aria-label="${t("按顺序探索激活函数", "Explore activation functions in sequence")}">
        ${keys.map(k => `<button type="button" data-topic="${k}">${label(k)}</button>`).join("")}
      </nav>
      <div class="ac-layout">
        <section class="ac-card ac-explorer">
          <div class="ac-head"><h3>${t("对照曲线", "Compare curves")}</h3><div class="ac-modes" role="group" aria-label="${t("图中纵轴", "Chart vertical axis")}">
            <button type="button" data-mode="value">f(x)</button><button type="button" data-mode="slope">f′(x)</button></div></div>
          <div class="ac-legend"><span class="ac-legend-selected"><i></i><span data-active></span></span>
            <label><i></i>${t("对照", "Compare with")} <select class="ac-compare"></select></label></div>
          <svg class="ac-chart" viewBox="0 0 ${chart.width} ${chart.height}" role="group"></svg>
          <div class="ac-inspect"><div><label for="ac-x" data-math-text>${t("输入", "Input")} x</label>
            <input type="number" id="ac-x" min="-4" max="4" step="any" value="${x}"></div>
            <label class="ac-slide"><span>−4</span><input type="range" min="-4" max="4" step=".01" value="${x}" aria-label="${t("移动输入 x", "Move input x")}"><span>4</span></label></div>
          <div class="ac-readouts"><div><small data-value-label data-math-text>f(x)</small><output data-output></output><span data-compare-output></span></div><div><small data-slope-label data-math-text>f′(x)</small><output data-derivative></output><span data-compare-slope></span></div></div>
        </section>
        <section class="ac-card ac-lesson"><div class="ac-head"><h3>${t("设计动机", "Design question")}</h3><span data-progress></span></div>
          <div class="ac-prose"><h4 data-question></h4><p data-reason data-math-text></p><div data-gelu-cdf hidden></div>
            <div class="ac-work"><h4>${t("代入当前输入", "Work through this input")}</h4><div data-formula></div><div data-work></div></div>
            <p class="ac-note" data-note data-math-text></p>
            <div class="ac-sequence"><button type="button" data-prev>${t("上一个", "Previous")}</button><button type="button" data-next>${t("下一个", "Next")}</button></div>
          </div></section>
      </div>
      <details class="ac-card ac-proof"${saved?.derivationOpen === false ? "" : " open"}><summary>${t("逐步推导导数", "Derive the slope step by step")}</summary><ol data-proof></ol></details>
      <section class="ac-card ac-table"><div class="ac-head"><h3>${t("各自解决了什么，又付出什么代价？", "What does each choice gain or give up?")}</h3></div>
        <div class="ac-table-wrap"><table><thead><tr>${columns.map(c => `<th scope="col">${c}</th>`).join("")}</tr></thead>
          <tbody>${keys.map(k => `<tr data-summary="${k}"><th scope="row">${label(k)}</th>${copy[k].slice(2).map((body,j) =>
            `<td><span class="ac-mobile-heading" aria-hidden="true">${columns[j + 1]}</span><span${k === "silu" && j === 2 ? " data-math-text" : ""}>${body}</span></td>`).join("")}</tr>`).join("")}</tbody></table></div>
      </section>
    </div>`;
    const root = container.querySelector(".ac-lab");
    const get = q => root.querySelector(q);
    const svg = get(".ac-chart");
    const input = get("#ac-x");
    const slider = get('input[type="range"]');
    const compareMenu = get(".ac-compare");

    function updateNumbers() {
      const [value, derivative] = point(key, x);
      const symbol = key === "swiglu" ? "z" : "f(x)";
      get("[data-value-label]").textContent = key === "swiglu" ? t("门控中间值 z", "Gated value z") : t("输出 f(x)", "Output f(x)");
      get("[data-slope-label]").textContent = x === 0 && kink(key) ? t("反传约定", "Backprop convention") : key === "swiglu" ? t("门控值的局部导数", "Slope of the gated value") : t("局部导数 f′(x)", "Local derivative f′(x)");
      get("[data-output]").textContent = fmt(value);
      get("[data-derivative]").textContent = fmt(derivative);
      const [otherValue, otherSlope] = point(compare, x);
      get("[data-compare-output]").textContent = curveLabel(compare) + " · " + fmt(otherValue);
      get("[data-compare-slope]").textContent = curveLabel(compare) + " · " + fmt(otherSlope) +
        (x === 0 && kink(compare) ? t("（反传约定）", " (backprop convention)") : "");
      const cdfPanel = get("[data-gelu-cdf]");
      cdfPanel.hidden = key !== "gelu";
      if (!cdfPanel.hidden) window.renderGeluCDF(cdfPanel, x, normalCDF(x));
      const worked = activationMath(key, x, t);
      get("[data-work]").innerHTML = worked.example.join("");
      get("[data-formula]").innerHTML = worked.formula;
      get("[data-proof]").innerHTML = worked.steps.join("");
      const note = key === "gelu" ? t("φ(x) 是标准正态密度，Φ(x) 是其累积分布。", "φ(x) is the standard normal density and Φ(x) its cumulative distribution.") :
        key === "swiglu" ? t("曲线与读数对应中间值 z；最后两行给出投影后的二维输出及其变化率。", "The plot and readouts track the intermediate z. The last two lines show the projected output and its rate of change.") :
        t("若上游梯度为 1，回传给 x 的梯度就等于这里的局部导数。", "With an upstream gradient of 1, the gradient passed to x equals this local derivative.");
      get("[data-note]").textContent = note;
      svg.setAttribute("aria-label", t(`${curveLabel(key)} 与 ${curveLabel(compare)} 的${slope ? "导数" : "输出"}曲线。x = ${fmt(x)}，${symbol} = ${fmt(value)}，反传斜率 ${fmt(derivative)}。`, `${slope ? "Slope" : "Output"} curves for ${curveLabel(key)} and ${curveLabel(compare)}. At x = ${fmt(x)}, ${symbol} = ${fmt(value)} and the backprop slope is ${fmt(derivative)}.`));
      svg.innerHTML = graphSVG(key, compare, slope, x);
      slider.value = String(x);
    }

    function render() {
      const i = keys.indexOf(key);
      get("[data-active]").textContent = curveLabel(key);
      get("[data-progress]").textContent = t(`第 ${i + 1} 项，共 ${keys.length} 项`, `${i + 1} of ${keys.length}`);
      get("[data-question]").textContent = copy[key][0];
      get("[data-reason]").innerHTML = key === "swiglu" ?
        copy[key][1].replace(/hW([gv])/g, "h · W$1").replace(/\bh\b/g, '<span data-symbol="h (SwiGLU)">h</span>') :
        copy[key][1];
      get("[data-prev]").disabled = i === 0;
      get("[data-next]").disabled = i === keys.length - 1;
      root.querySelectorAll("[data-topic]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.topic === key)));
      root.querySelectorAll("[data-mode]").forEach(b => {
        const isSlope = b.dataset.mode === "slope";
        b.setAttribute("aria-label", isSlope ? t("查看局部导数", "Show local derivatives") : t("查看输出", "Show outputs"));
        b.setAttribute("aria-pressed", String(slope === isSlope));
      });
      root.querySelectorAll("[data-summary]").forEach(tr => tr.classList.toggle("ac-current", tr.dataset.summary === key));
      compareMenu.innerHTML = keys.filter(k => k !== key).map(k => `<option value="${k}">${curveLabel(k)}</option>`).join("");
      compareMenu.value = compare;
      updateNumbers();
    }

    function select(k) {
      if (k === compare) compare = key;
      key = k;
      const url = new URL(location.href);
      url.searchParams.set("topic", k);
      try { history.replaceState(history.state, "", url); } catch { /* Local file viewers may restrict history updates. */ }
      render();
    }
    root.addEventListener("click", e => {
      const button = e.target.closest("button");
      if (!button) return;
      if (button.dataset.topic) select(button.dataset.topic);
      if (button.hasAttribute("data-prev")) select(keys[keys.indexOf(key) - 1]);
      if (button.hasAttribute("data-next")) select(keys[keys.indexOf(key) + 1]);
      if (button.dataset.mode) { slope = button.dataset.mode === "slope"; render(); }
    });
    compareMenu.addEventListener("change", () => { compare = compareMenu.value; updateNumbers(); });
    input.addEventListener("input", () => {
      if (Number.isFinite(input.valueAsNumber) && input.validity.valid) { x = input.valueAsNumber; updateNumbers(); }
    });
    input.addEventListener("blur", () => { input.value = String(x); });
    slider.addEventListener("input", () => { x = Number(slider.value); input.value = String(x); updateNumbers(); });
    function moveCursor(event) {
      const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
      x = Math.round(Math.max(-4, Math.min(4, (p.x - chart.left) * 8 / (chart.right - chart.left) - 4)) * 100) / 100;
      input.value = String(x);
      updateNumbers();
    }
    svg.addEventListener("pointerdown", event => {
      if (event.target.closest("[data-symbol]")) return;
      svg.setPointerCapture(event.pointerId);
      moveCursor(event);
    });
    svg.addEventListener("pointermove", event => { if (svg.hasPointerCapture(event.pointerId)) moveCursor(event); });
    render();
    return {getState: () => ({key, compare, x, slope, derivationOpen: get(".ac-proof").open})};
  };
})();
