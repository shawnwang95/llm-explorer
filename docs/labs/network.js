(() => {
  "use strict";

  const stages = [
    ["第一层线性变换", "把每个样本的一行输入乘以同一组权重，再加上偏置。偏置在两个样本间共享。"],
    ["ReLU 激活", "逐元素取输入和 0 中较大的值。负数归零，正数原样传给下一层。"],
    ["第二层线性变换", "给每个隐藏单元的激活值乘上输出权重，再加上输出偏置，得到每个样本的预测值。"],
    ["计算批次损失", "先求预测与目标的差，再对误差平方取均值并乘 ½。L 是整个批次共用的一个标量。"],
    ["损失对预测的梯度", "从标量 L 开始反向传播。对平方项求导后，½ 与系数 2 抵消，批次均值留下 1/B。"],
    ["输出层的参数梯度", "每个权重收集来自所有样本的梯度。偏置在每一行都加了一次，因此它的梯度沿样本行求和。"],
    ["传回隐藏层", "用链式法则将每个样本的预测梯度乘以输出层权重，得到损失对各隐藏单元的梯度。"],
    ["穿过 ReLU", "将上游梯度逐元素乘以 ReLU 的导数。这里约定输入恰好等于 0 时导数取 0。"],
    ["第一层的参数梯度", "用输入与第一层的上游梯度计算权重梯度。沿样本维度求和，就得到每个隐藏单元的偏置梯度。"],
    ["传回输入", "同一个输入特征会影响多个隐藏单元。把每条路径对损失的梯度相加，得到输入梯度。"],
  ];
  const names = { X: "X", W1: "W₁", b1: "b₁", W2: "W₂", b2: "b₂", y: "y" };
  const parameterNames = { X: "输入", W1: "第一层权重", b1: "第一层偏置", W2: "第二层权重", b2: "第二层偏置", y: "目标" };

  function format(number) {
    if (number === 0) return "0";
    if (Math.abs(number) < 0.001 || Math.abs(number) >= 10000) return number.toExponential(2);
    return String(Number(number.toFixed(3)));
  }

  function operand(number) {
    return number < 0 ? "(" + format(number) + ")" : format(number);
  }

  function transpose(matrix) {
    return matrix[0].map((_, column) => matrix.map((row) => row[column]));
  }

  function matrix(label, values, selectedRow, result = false) {
    const height = values.length;
    const width = values[0].length;
    const cells = values.map((row, index) => row.map((number) =>
      '<span class="nn-cell' + (index === selectedRow ? ' nn-row-active' : '') + '" title="' + number + '">' + format(number) + '</span>'
    ).join("")).join("");
    return `<span class="nn-matrix${result ? ' nn-result' : ''}" role="group" aria-label="${label}，${height} 行 ${width} 列">
      <span class="nn-m-label">${label}</span>
      <span class="nn-m-grid" style="--cols:${width}">${cells}</span>
    </span>`;
  }

  function operation(...parts) {
    return '<div class="nn-block">' + parts.map((part) =>
      part.startsWith('<') ? part : '<span class="nn-op">' + part + '</span>'
    ).join("") + '</div>';
  }

  function lesson(index, a, i) {
    const { X, W1, b1, W2, b2, y, Z1, H, Yhat, E, loss, dYhat, dH, dZ1, dW1, db1, dW2, db2, dX } = a;
    const j = Math.max(0, Z1[i].findIndex((value) => value > 0));
    const n = format;
    const t = operand;
    const M = matrix;
    const B = X.length;
    const sample = '样本 ' + (i + 1);
    const hidden = '隐藏单元 ' + (j + 1);
    const gate = Z1.map((row) => row.map((value) => Number(value > 0)));
    switch (index) {
      case 0:
        return {
          formula: "Z₁ = X W₁ + b₁",
          rows: operation(M("X", X, i), "×", M("W₁", W1), "+", M("b₁", b1), "=", M("Z₁", Z1, i, true)),
          focus: sample + ' · ' + hidden,
          example: `${n(X[i][0])} × ${t(W1[0][j])} + ${t(X[i][1])} × ${t(W1[1][j])} + ${t(b1[0][j])} = ${n(Z1[i][j])}`,
        };
      case 1:
        return {
          formula: "H = ReLU(Z₁)",
          rows: operation("ReLU", M("Z₁", Z1, i), "=", M("H", H, i, true)),
          focus: sample + ' · 两个隐藏单元',
          example: Z1[i].map((value, k) => `max(0, ${n(value)}) = ${n(H[i][k])}`).join("，"),
        };
      case 2:
        return {
          formula: "Ŷ = H W₂ + b₂",
          rows: operation(M("H", H, i), "×", M("W₂", W2), "+", M("b₂", b2), "=", M("Ŷ", Yhat, i, true)),
          focus: sample + ' · 预测值',
          example: `${n(H[i][0])} × ${t(W2[0][0])} + ${t(H[i][1])} × ${t(W2[1][0])} + ${t(b2[0][0])} = ${n(Yhat[i][0])}`,
        };
      case 3:
        return {
          formula: "E = Ŷ − y，L = Σᵢ Eᵢ² / (2B)",
          rows: operation(M("Ŷ", Yhat, i), "−", M("y", y, i), "=", M("E", E, i, true))
            + operation("Σ", M("E ⊙ E", E.map(([v]) => [v * v]), i), "÷", M("2B", [[2 * B]]), "=", M("L", [[loss]], null, true)),
          focus: '批次损失 · B = ' + B,
          example: `(${t(E[0][0])}² + ${t(E[1][0])}²) / ${2 * B} = ${n(loss)}`,
        };
      case 4:
        return {
          formula: "dŶ = (Ŷ − y) / B",
          rows: operation(M("E", E, i), "÷", M("B", [[B]]), "=", M("dŶ", dYhat, i, true)),
          focus: sample + ' · 损失对预测的导数',
          example: `(${n(Yhat[i][0])} − ${t(y[i][0])}) / ${B} = ${n(dYhat[i][0])}`,
        };
      case 5:
        return {
          formula: "dW₂ = Hᵀ dŶ，db₂ = Σ行 dŶ",
          rows: operation(M("Hᵀ", transpose(H)), "×", M("dŶ", dYhat, i), "=", M("dW₂", dW2, null, true))
            + operation("Σ 行", M("dŶ", dYhat, i), "=", M("db₂", db2, null, true)),
          focus: hidden + '的输出权重 · 汇总两个样本',
          example: `${n(H[0][j])} × ${t(dYhat[0][0])} + ${t(H[1][j])} × ${t(dYhat[1][0])} = ${n(dW2[j][0])}`,
        };
      case 6:
        return {
          formula: "dH = dŶ W₂ᵀ",
          rows: operation(M("dŶ", dYhat, i), "×", M("W₂ᵀ", transpose(W2)), "=", M("dH", dH, i, true)),
          focus: sample + ' · ' + hidden,
          example: `${n(dYhat[i][0])} × ${t(W2[j][0])} = ${n(dH[i][j])}`,
        };
      case 7:
        return {
          formula: "dZ₁ = dH ⊙ 𝟙[Z₁ > 0]",
          rows: operation(M("dH", dH, i), "⊙", M("𝟙[Z₁ > 0]", gate, i), "=", M("dZ₁", dZ1, i, true)),
          focus: sample + ' · 两条路径的梯度',
          example: dH[i].map((value, k) => `${n(value)} × ${gate[i][k]} = ${n(dZ1[i][k])}`).join("，"),
        };
      case 8:
        return {
          formula: "dW₁ = Xᵀ dZ₁，db₁ = Σ行 dZ₁",
          rows: operation(M("Xᵀ", transpose(X)), "×", M("dZ₁", dZ1, i), "=", M("dW₁", dW1, null, true))
            + operation("Σ 行", M("dZ₁", dZ1, i), "=", M("db₁", db1, null, true)),
          focus: '特征 1 到' + hidden + '的权重 · 汇总两个样本',
          example: `${n(X[0][0])} × ${t(dZ1[0][j])} + ${t(X[1][0])} × ${t(dZ1[1][j])} = ${n(dW1[0][j])}`,
        };
      case 9:
        return {
          formula: "dX = dZ₁ W₁ᵀ",
          rows: operation(M("dZ₁", dZ1, i), "×", M("W₁ᵀ", transpose(W1)), "=", M("dX", dX, i, true)),
          focus: sample + ' · 对输入特征 1 的梯度',
          example: `${n(dZ1[i][0])} × ${t(W1[0][0])} + ${t(dZ1[i][1])} × ${t(W1[0][1])} = ${n(dX[i][0])}`,
        };
    }
  }

  function diagram(step, a, sample) {
    const backward = step >= 4;
    const hidden = step === 0 || step === 7 || step === 8 || step === 9 ? "Z₁" : "H";
    const labels = ["X", hidden, "Ŷ", "L"].map((label) => backward && label !== "L" ? "d" + label : label);
    const coordinates = [[62, [54, 115]], [229, [54, 115]], [398, [84]], [540, [84]]];
    const values = backward
      ? [a.dX[sample], (hidden === "H" ? a.dH : a.dZ1)[sample], a.dYhat[sample], [1]]
      : [a.X[sample], (hidden === "H" ? a.H : a.Z1)[sample], a.Yhat[sample], [a.loss]];
    const activeLayer = [0, 1, 1, 2, 2, 1, 1, 1, 0, 0][step];
    const relu = step === 1 || step === 7;
    const activeNode = (layer) => relu ? layer === 1 : layer === activeLayer || layer === activeLayer + 1;
    const wires = [];
    for (let layer = 0; layer < coordinates.length - 1; layer++) {
      const [x1, previous] = coordinates[layer];
      const [x2, next] = coordinates[layer + 1];
      previous.forEach((y1) => next.forEach((y2) => {
        const length = Math.hypot(x2 - x1, y2 - y1);
        const dx = 26 * (x2 - x1) / length;
        const dy = 26 * (y2 - y1) / length;
        const active = !relu && layer === activeLayer;
        const startX = backward ? x2 - dx : x1 + dx;
        const startY = backward ? y2 - dy : y1 + dy;
        const stopX = backward ? x1 + dx : x2 - dx;
        const stopY = backward ? y1 + dy : y2 - dy;
        wires.push(`<line class="nn-wire${active ? ' nn-active' : ''}" x1="${startX}" y1="${startY}" x2="${stopX}" y2="${stopY}"${active ? ' marker-end="url(#nn-arrow)"' : ''}/>`);
      }));
    }
    const nodes = coordinates.map(([x, ys], layer) => {
      const label = backward && layer === 3 ? 'dL/dL' : labels[layer];
      return `<text class="nn-svg-label" text-anchor="middle" x="${x}" y="16">${label}</text>` + ys.map((y, j) => {
        const v = values[layer][j];
        const actual = format(v);
        return `<g><title>${label}${ys.length > 1 ? ' 分量 ' + (j + 1) : ''} = ${v}</title><circle class="nn-node${activeNode(layer) ? ' nn-active' : ''}" cx="${x}" cy="${y}" r="23"/><text class="nn-svg-value" x="${x}" y="${y}" text-anchor="middle" dominant-baseline="central"${actual.length > 5 ? ' textLength="38" lengthAdjust="spacingAndGlyphs"' : ''}>${actual}</text></g>`;
      }).join("");
    }).join("");
    const arrowColor = backward ? '#b4562c' : '#176e4b';
    return `<svg viewBox="0 0 600 150" role="img" aria-label="样本 ${sample + 1} 的${backward ? '梯度' : '激活值'}，当前步骤为${stages[step][0]}"><defs><marker id="nn-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="${arrowColor}"/></marker></defs>${wires.join("")}${nodes}</svg>`;
  }

  function editorFields(params) {
    return Object.entries(params).map(([key, matrix]) => `
      <fieldset class="nn-edit-block"><legend>${names[key]} · ${parameterNames[key]}</legend>
        <div class="nn-m-grid" style="--cols:${matrix[0].length}">${matrix.map((row, i) => row.map((value, j) =>
          `<input class="nn-input" type="number" step="any" data-key="${key}" data-i="${i}" data-j="${j}" value="${value}" aria-label="${names[key]} 第 ${i + 1} 行第 ${j + 1} 列">`
        ).join("")).join("")}</div>
      </fieldset>`).join("");
  }

  window.labs.network = function (container) {
    const core = window.networkMath;
    let params = core.defaults();
    let computed = core.compute(params);
    let step = 0;
    let sample = 0;
    const find = (selector) => container.querySelector(selector);
    function stageGroup(start, end, label) {
      const items = stages.slice(start, end).map(([title], offset) => {
        const index = start + offset;
        return `<button class="nn-step" type="button" data-step="${index}"><span class="nn-step-num">${String(index + 1).padStart(2, '0')}</span><span>${title}</span></button>`;
      }).join("");
      return `<div class="nn-step-group"><h4 class="nn-group-label">${label}</h4><div class="nn-step-items">${items}</div></div>`;
    }
    container.innerHTML = `
      <div class="nn-lab">
        <div class="nn-layout">
          <div class="nn-main">
            <section class="nn-card nn-canvas" aria-labelledby="nn-active-title">
              <div class="nn-head"><span class="nn-phase"></span><span class="nn-counter"></span></div>
              <h3 class="nn-title" id="nn-active-title" tabindex="-1"></h3>
              <p class="nn-caption"></p>
              <div class="nn-flow">
                <div class="nn-flow-head"><span class="nn-flow-name"></span><div class="nn-flow-tools"><button type="button" class="nn-open-editor" aria-controls="nn-matrix-editor">编辑矩阵</button><label>样本 <select class="nn-sample"><option value="0">1</option><option value="1">2</option></select></label></div></div>
                <div data-diagram></div>
              </div>
              <div class="nn-equation" aria-label="矩阵运算"></div>
              <div class="nn-scalar"><span class="nn-scalar-title"></span><code class="nn-example"></code></div>
              <div class="nn-sgd" hidden><strong>试算一次 SGD 更新</strong><p>用学习率 0.1 沿负梯度更新权重和偏置，再算同一批样本的损失。此预览保留编辑器里的原值。</p><code class="nn-sgd-result"></code></div>
              <div class="nn-nav"><button class="nn-prev" type="button">上一步</button><span class="nn-nav-meta"></span><button class="nn-next" type="button">下一步</button></div>
            </section>
          </div>
          <aside class="nn-side">
            <div class="nn-card nn-detail"><h3 class="nn-aside-title">传播步骤</h3><nav class="nn-steps" aria-label="传播步骤">
              ${stageGroup(0, 4, '前向传播')}${stageGroup(4, stages.length, '反向传播')}
            </nav>
            <div class="nn-shapes"><strong>怎样读矩阵</strong><p class="nn-guide">X 每行是一个样本，每列是一个特征。W 的行对应输入、列对应输出。dA 表示 ∂L/∂A，形状与 A 相同。</p></div></div>
          </aside>
        </div>
        <details class="nn-editor" id="nn-matrix-editor"><summary>编辑输入、权重和目标</summary>
          <p class="nn-edit-intro">修改任一数值，当前步骤会立即重算。矩阵最多显示三位小数，悬停可查看更高精度。</p>
          <div class="nn-edit-grids">${editorFields(params)}</div>
          <div class="nn-editor-actions"><button class="nn-return" type="button">返回当前计算</button><button class="nn-reset" type="button">恢复默认数值</button><span class="nn-feedback" role="status"></span></div>
        </details>
      </div>`;
    const root = find('.nn-lab');
    const buttons = [...container.querySelectorAll('[data-step]')];

    function render() {
      const backward = step >= 4;
      const data = {...params, ...computed};
      const current = lesson(step, data, sample);
      root.classList.toggle('nn-direction-backward', backward);
      find('.nn-phase').textContent = backward ? '反向传播' : '前向传播';
      find('.nn-counter').textContent = '步骤 ' + String(step + 1).padStart(2, '0') + ' / 10';
      find('.nn-title').textContent = stages[step][0];
      find('.nn-caption').textContent = stages[step][1];
      find('.nn-flow-name').textContent = backward ? '梯度从右向左传递' : '激活值从左向右传递';
      find('[data-diagram]').innerHTML = diagram(step, data, sample);
      find('.nn-equation').innerHTML = '<div class="nn-formula">' + current.formula + '</div>' + current.rows;
      find('.nn-scalar-title').textContent = current.focus;
      find('.nn-example').textContent = current.example;
      find('.nn-sgd').hidden = step !== stages.length - 1;
      if (step === stages.length - 1) {
        const trialLoss = core.compute(core.step(params, 0.1)).loss;
        find('.nn-sgd-result').textContent = '当前 L = ' + format(computed.loss)
          + '，更新后 L = ' + (Number.isFinite(trialLoss) ? format(trialLoss) : '超出数值范围');
      }
      find('.nn-prev').disabled = step === 0;
      find('.nn-next').disabled = step === stages.length - 1;
      find('.nn-nav-meta').textContent = step === stages.length - 1 ? '已算完输入梯度' : '接下来 · ' + stages[step + 1][0];
      buttons.forEach((button, index) => {
        if (step === index) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
      });
    }

    function navigate(index) {
      step = Math.min(stages.length - 1, Math.max(0, index));
      render();
      find('.nn-title').focus({preventScroll: true});
      const title = find('.nn-title').getBoundingClientRect();
      if (title.top < 0 || title.top >= window.innerHeight) find('.nn-canvas').scrollIntoView({block: 'start'});
    }

    buttons.forEach((button) => button.addEventListener('click', () => navigate(Number(button.dataset.step))));
    find('.nn-prev').addEventListener('click', () => navigate(step - 1));
    find('.nn-next').addEventListener('click', () => navigate(step + 1));
    find('.nn-sample').addEventListener('change', (event) => {
      sample = Number(event.target.value);
      render();
    });
    find('.nn-open-editor').addEventListener('click', () => {
      const editor = find('.nn-editor');
      editor.open = true;
      find('.nn-input').focus({preventScroll: true});
      editor.scrollIntoView({block: 'start'});
    });
    find('.nn-return').addEventListener('click', () => {
      find('.nn-title').focus({preventScroll: true});
      find('.nn-canvas').scrollIntoView({block: 'start'});
    });
    find('.nn-edit-grids').addEventListener('input', (event) => {
      const input = event.target;
      if (!input.matches('.nn-input')) return;
      const value = input.valueAsNumber;
      if (!Number.isFinite(value) || !input.validity.valid) {
        input.setAttribute('aria-invalid', 'true');
        find('.nn-feedback').textContent = '请输入有效数值。';
        return;
      }
      const {key, i, j} = input.dataset;
      const previous = params[key][i][j];
      params[key][i][j] = value;
      const next = core.compute(params);
      if (Object.values(next).some((entry) => Array.isArray(entry)
          ? entry.some((row) => row.some((cell) => !Number.isFinite(cell)))
          : !Number.isFinite(entry))) {
        params[key][i][j] = previous;
        input.setAttribute('aria-invalid', 'true');
        find('.nn-feedback').textContent = '计算结果超出数值范围，请减小输入。';
        return;
      }
      input.removeAttribute('aria-invalid');
      computed = next;
      find('.nn-feedback').textContent = find('[aria-invalid="true"]') ? '请检查标出的数值。' : '';
      render();
    });
    find('.nn-reset').addEventListener('click', () => {
      params = core.defaults();
      computed = core.compute(params);
      find('.nn-edit-grids').innerHTML = editorFields(params);
      find('.nn-feedback').textContent = '已恢复默认数值。';
      render();
    });
    render();
  };
})();
