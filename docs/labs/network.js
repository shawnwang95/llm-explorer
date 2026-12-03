(() => {
  "use strict";

  const t = (zh, en) => window.llmLocale.t(zh, en);
  function stageCopy() {
    return [
      [t("第一层线性变换", "First linear layer"),
        t("把每个样本的一行输入乘以同一组权重，再加上偏置。偏置在两个样本间共享。", "Multiply each input row by the shared weight matrix, then add the same bias to both rows.")],
      [t("ReLU 激活", "ReLU activation"),
        t("逐元素取输入和 0 中较大的值。负数归零，正数原样传给下一层。", "For each entry, take the maximum of its value and zero. Positive values pass through unchanged.")],
      [t("第二层线性变换", "Second linear layer"),
        t("给每个隐藏单元的激活值乘上输出权重，再加上输出偏置，得到每个样本的预测值。", "Weight the hidden activations and add the output bias to get one prediction per example.")],
      [t("计算批次损失", "Batch loss"),
        t("先求预测与目标的差，平方后取均值，再取一半。L 是整个批次共用的一个标量。", "Subtract the target from each prediction. Half the mean squared error gives one scalar loss for the batch.")],
      [t("损失对预测的梯度", "Prediction gradient"),
        t("从标量 L 开始反向传播。沿着误差、平方和批次均值这三步，求出损失对每个预测的梯度。", "Differentiate the squared loss with respect to each prediction. Follow the residual, square, and batch mean to find the gradient for each prediction.")],
      [t("输出层的参数梯度", "Output parameter gradients"),
        t("每个权重收集来自所有样本的梯度。偏置在每一行都加了一次，因此它的梯度沿样本行求和。", "Each weight receives gradient contributions from both examples. Sum over the batch rows to get the bias gradient.")],
      [t("传回隐藏层", "Gradient at the hidden layer"),
        t("用链式法则将每个样本的预测梯度乘以输出层权重，得到损失对各隐藏单元的梯度。", "Apply the chain rule to the output weights and each prediction gradient to find the hidden activation gradients.")],
      [t("穿过 ReLU", "Backward through ReLU"),
        t("将上游梯度逐元素乘以 ReLU 的导数。这里约定输入恰好等于 0 时导数取 0。", "Multiply the upstream gradient elementwise by the ReLU derivative. This example uses a derivative of zero at the origin.")],
      [t("第一层的参数梯度", "First-layer parameter gradients"),
        t("用输入与第一层的上游梯度计算权重梯度。沿样本维度求和，就得到每个隐藏单元的偏置梯度。", "Combine the inputs and upstream gradients to get the weight gradients. Sum over the batch rows to get the gradient for each bias.")],
      [t("传回输入", "Input gradient"),
        t("同一个输入特征会影响多个隐藏单元。把每条路径对损失的梯度相加，得到输入梯度。", "An input feature affects multiple hidden units. Sum the gradient contributions along those paths to get its input gradient.")],
    ];
  }
  const names = { X: "X", W1: "W₁", b1: "b₁", W2: "W₂", b2: "b₂", y: "y" };
  const parameterNames = {
    X: ["输入", "Input"], W1: ["第一层权重", "Layer 1 weights"], b1: ["第一层偏置", "Layer 1 bias"],
    W2: ["第二层权重", "Layer 2 weights"], b2: ["第二层偏置", "Layer 2 bias"], y: ["目标", "Targets"]
  };

  function format(number) {
    if (number === 0) return "0";
    if (Math.abs(number) < 0.001 || Math.abs(number) >= 10000) return number.toExponential(2);
    return String(Number(number.toFixed(3)));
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
    return `<span class="nn-matrix${result ? ' nn-result' : ''}" role="group" aria-label="${t(`${label}，${height} 行 ${width} 列`, `${label}, ${height} by ${width} matrix`)}">
      <span class="nn-m-label" data-math-text>${label}</span>
      <span class="nn-m-grid" style="--cols:${width}">${cells}</span>
    </span>`;
  }

  function operation(...parts) {
    return '<div class="nn-block">' + parts.map((part) =>
      part.startsWith('<') ? part : '<span class="nn-op">' + part + '</span>'
    ).join("") + '</div>';
  }

  function matrixFraction(numerator, denominator) {
    return '<span class="nn-matrix-fraction"><span>' + numerator + '</span><span>' + denominator + '</span></span>';
  }

  function lesson(index, a, i) {
    const { X, W1, b1, W2, b2, y, Z1, H, Yhat, E, loss, dYhat, dH, dZ1, dW1, db1, dW2, db2, dX } = a;
    const M = matrix;
    const B = X.length;
    const gate = Z1.map((row) => row.map((value) => Number(value > 0)));
    switch (index) {
      case 0:
        return {
          rows: operation(M("X", X, i), "×", M("W₁", W1), "+", M("b₁", b1), "=", M("Z₁", Z1, i, true)),
        };
      case 1:
        return {
          rows: operation("ReLU", M("Z₁", Z1, i), "=", M("H", H, i, true)),
        };
      case 2:
        return {
          rows: operation(M("H", H, i), "×", M("W₂", W2), "+", M("b₂", b2), "=", M("Ŷ", Yhat, i, true)),
        };
      case 3:
        return {
          rows: operation(M("Ŷ", Yhat, i), "−", M("y", y, i), "=", M("E", E, i, true))
            + operation(matrixFraction("Σ " + M("E ⊙ E", E.map(([v]) => [v * v]), i), M("2B", [[2 * B]])), "=", M("L", [[loss]], null, true)),
        };
      case 4:
        return {
          rows: operation(matrixFraction(M("E", E, i), M("B", [[B]])), "=", M("dŶ", dYhat, i, true)),
        };
      case 5:
        return {
          rows: operation(M("Hᵀ", transpose(H)), "×", M("dŶ", dYhat, i), "=", M("dW₂", dW2, null, true))
            + operation(t("Σ 行", "Σ rows"), M("dŶ", dYhat, i), "=", M("db₂", db2, null, true)),
        };
      case 6:
        return {
          rows: operation(M("dŶ", dYhat, i), "×", M("W₂ᵀ", transpose(W2)), "=", M("dH", dH, i, true)),
        };
      case 7:
        return {
          rows: operation(M("dH", dH, i), "⊙", M("𝟙[Z₁ > 0]", gate, i), "=", M("dZ₁", dZ1, i, true)),
        };
      case 8:
        return {
          rows: operation(M("Xᵀ", transpose(X)), "×", M("dZ₁", dZ1, i), "=", M("dW₁", dW1, null, true))
            + operation(t("Σ 行", "Σ rows"), M("dZ₁", dZ1, i), "=", M("db₁", db1, null, true)),
        };
      case 9:
        return {
          rows: operation(M("dZ₁", dZ1, i), "×", M("W₁ᵀ", transpose(W1)), "=", M("dX", dX, i, true)),
        };
    }
  }

  function createMatrixPipeline(host, inspect) {
    const sizes = {X:[2,2], W1:[2,2], b1:[1,2], Z1:[2,2], H:[2,2], W2:[2,1], b2:[1,1], Yhat:[2,1], y:[2,1], L:[1,1]};
    const symbols = {...names, Z1:'Z₁', H:'H', Yhat:'Ŷ', L:'L'};
    const outputs = {Z1:0, H:1, Yhat:2, L:3};
    const cells = [];
    const blocks = {};
    const chain = document.createElement('div');
    chain.className = 'nn-chain';
    host.append(chain);

    function block(id, caption, kind) {
      const section = document.createElement('div');
      section.className = 'nn-station nn-' + kind;
      section.dataset.station = id;
      const heading = document.createElement('strong');
      heading.className = 'nn-station-title';
      heading.textContent = caption;
      if (kind === 'tensor' || kind === 'relu') heading.dataset.symbol = caption;
      section.append(heading);
      chain.append(section);
      blocks[id] = section;
      return section;
    }

    function addMatrix(section, key, showSymbol) {
      const [rows, cols] = sizes[key];
      const wrap = document.createElement('div');
      wrap.className = 'nn-chip-matrix';
      wrap.dataset.tensor = key;
      const caption = document.createElement('span');
      caption.className = 'nn-chip-symbol';
      if (showSymbol) caption.dataset.symbol = symbols[key];
      caption.textContent = showSymbol ? symbols[key] : rows + '×' + cols;
      wrap.append(caption);
      const grid = document.createElement('div');
      grid.className = 'nn-number-grid';
      grid.style.setProperty('--columns', cols);
      grid.setAttribute('role', 'group');
      grid.setAttribute('aria-label', symbols[key] + ', ' + rows + ' × ' + cols);
      wrap.append(grid);
      section.append(wrap);
      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const interactive = key in outputs;
          const cell = document.createElement(interactive ? 'button' : 'span');
          cell.className = 'nn-number';
          if (interactive) {
            cell.type = 'button';
            cell.addEventListener('click', () => inspect(outputs[key], key === 'L' ? null : row, cols > 1 ? col : null));
          }
          grid.append(cell);
          cells.push({key, row, col, cell, interactive});
        }
      }
    }

    addMatrix(block('X', 'X', 'tensor'), 'X', false);
    const layer1 = block('linear1', t('线性层 1','Linear 1'), 'linear');
    addMatrix(layer1, 'W1', true);
    addMatrix(layer1, 'b1', true);
    addMatrix(block('Z1', 'Z₁', 'tensor'), 'Z1', false);
    const relu = block('relu', 'ReLU', 'relu');
    const reluFormula = document.createElement('span');
    reluFormula.className = 'nn-chip-symbol';
    reluFormula.dataset.mathText = '';
    reluFormula.textContent = 'max(0,z)';
    relu.append(reluFormula);
    addMatrix(block('H', 'H', 'tensor'), 'H', false);
    const layer2 = block('linear2', t('线性层 2','Linear 2'), 'linear');
    addMatrix(layer2, 'W2', true);
    addMatrix(layer2, 'b2', true);
    addMatrix(block('Yhat', 'Ŷ', 'tensor'), 'Yhat', false);
    addMatrix(block('loss', t('损失','Loss'), 'loss'), 'y', true);
    addMatrix(block('L', 'L', 'tensor'), 'L', false);

    const stations = Object.entries(blocks);
    const connectors = stations.slice(0, -1).map(([id, section], index) => {
      const link = document.createElement('span');
      link.className = 'nn-connector';
      link.setAttribute('aria-hidden', 'true');
      const arrow = document.createElement('span');
      arrow.className = 'nn-flow-arrow';
      link.append(arrow);
      section.append(link);
      return {left: id, right: stations[index + 1][0], link};
    });

    // Parameter gradients combine a cached activation with an upstream gradient.
    // Their two incoming arrows therefore meet at the layer in steps 6 and 9.
    const routes = [
      [[['X', 'linear1'], ['linear1', 'Z1']], 'X · W₁ + b₁ → Z₁'],
      [[['Z1', 'relu'], ['relu', 'H']], 'Z₁ → ReLU → H'],
      [[['H', 'linear2'], ['linear2', 'Yhat']], 'H · W₂ + b₂ → Ŷ'],
      [[['Yhat', 'loss'], ['loss', 'L']], 'Ŷ, y → L'],
      [[['L', 'loss'], ['loss', 'Yhat']], 'L → dŶ'],
      [[['Yhat', 'linear2'], ['H', 'linear2']], 'dŶ, H → dW₂, db₂'],
      [[['Yhat', 'linear2'], ['linear2', 'H']], 'dŶ → dH'],
      [[['H', 'relu'], ['relu', 'Z1']], 'dH → dZ₁'],
      [[['Z1', 'linear1'], ['X', 'linear1']], 'dZ₁, X → dW₁, db₁'],
      [[['Z1', 'linear1'], ['linear1', 'X']], 'dZ₁ → dX']
    ];
    function cellRole(step, key, row, col, sample, unit) {
      if (step === 0) {
        if (key === 'Z1' && row === sample && col === unit) return 'result';
        if ((key === 'X' && row === sample) || (['W1','b1'].includes(key) && col === unit)) return 'operand';
      } else if (step === 1 && row === sample && col === unit) {
        if (key === 'H') return 'result';
        if (key === 'Z1') return 'operand';
      } else if (step === 2) {
        if (key === 'Yhat' && row === sample) return 'result';
        if ((key === 'H' && row === sample) || ['W2','b2'].includes(key)) return 'operand';
      } else if (step === 3) {
        if (key === 'L') return 'result';
        if (key === 'Yhat' || key === 'y') return 'operand';
      }
      return '';
    }
    return function update(step, a, sample, unit) {
      const [edges, formula] = routes[step];
      const activeStations = new Set(edges.flat());
      for (const [id, section] of stations) {
        section.classList.toggle('nn-active', activeStations.has(id));
      }
      for (const {left, right, link} of connectors) {
        const edge = edges.find(([from, to]) =>
          (from === left && to === right) || (from === right && to === left));
        link.classList.toggle('nn-flowing', Boolean(edge));
        if (edge) {
          link.dataset.flow = edge[0] === left ? 'forward' : 'backward';
          const followsUpstreamEdge = edges.some(([, to]) => to === edge[0]);
          link.style.setProperty('--flow-delay', followsUpstreamEdge ? '320ms' : '0ms');
        } else {
          delete link.dataset.flow;
          link.style.removeProperty('--flow-delay');
        }
      }
      for (const {key, row, col, cell, interactive} of cells) {
        const value = key === 'L' ? a.loss : a[key][row][col];
        const address = symbols[key] + '[' + (row + 1) + ',' + (col + 1) + ']';
        cell.textContent = format(value);
        cell.classList.toggle('nn-long', cell.textContent.length > 4);
        cell.dataset.role = cellRole(step, key, row, col, sample, unit);
        cell.title = address + ' = ' + value;
        if (interactive) cell.setAttribute('aria-label', t('查看对应矩阵运算','Show matrix operation for') + ' ' + cell.title);
      }
      return formula;
    };
  }

  function editorFields(params) {
    return Object.entries(params).map(([key, matrix]) => `
      <fieldset class="nn-edit-block"><legend><span data-symbol="${names[key]}">${names[key]}</span> · ${t(...parameterNames[key])}</legend>
        <div class="nn-m-grid" style="--cols:${matrix[0].length}">${matrix.map((row, i) => row.map((value, j) =>
          `<input class="nn-input" type="number" step="any" data-key="${key}" data-i="${i}" data-j="${j}" value="${value}" aria-label="${t(`${names[key]} 第 ${i + 1} 行第 ${j + 1} 列`, `${names[key]}, row ${i + 1}, column ${j + 1}`)}">`
        ).join("")).join("")}</div>
      </fieldset>`).join("");
  }

  window.labs.network = function (container, state) {
    const core = window.networkMath;
    const stages = stageCopy();
    let params = state?.params ?? core.defaults();
    let computed = core.compute(params);
    const urlStep = Number(new URL(location.href).searchParams.get('step'));
    let step = Number.isInteger(urlStep) && urlStep >= 1 && urlStep <= stages.length
      ? urlStep - 1 : state?.step ?? 0;
    let sample = state?.sample ?? 0;
    let unit = state?.unit ?? 0;
    const find = (selector) => container.querySelector(selector);
    function stageGroup(start, end, label, shortLabel) {
      const items = stages.slice(start, end).map(([title], offset) => {
        const index = start + offset;
        const name = t(`${label}，第 ${index + 1} 步，${title}`, `${label}, step ${index + 1}, ${title}`);
        return `<button class="nn-step" type="button" data-step="${index}" aria-label="${name}" title="${name}"><span class="nn-step-num">${String(index + 1).padStart(2, '0')}</span><span class="nn-step-name">${title}</span></button>`;
      }).join("");
      return `<div class="nn-step-group"><h4 class="nn-group-label" aria-label="${label}"><span class="nn-group-long">${label}</span><span class="nn-group-short" aria-hidden="true">${shortLabel}</span></h4><div class="nn-step-items">${items}</div></div>`;
    }
    container.innerHTML = `
      <div class="nn-lab">
        <div class="nn-layout">
          <aside class="nn-side">
            <div class="nn-card nn-detail"><h3 class="nn-aside-title">${t("传播步骤", "Propagation steps")}</h3><nav class="nn-steps" aria-label="${t("传播步骤", "Propagation steps")}">
              ${stageGroup(0, 4, t('前向传播', 'Forward pass'), t('前向', 'Fwd'))}${stageGroup(4, stages.length, t('反向传播', 'Backward pass'), t('反向', 'Bwd'))}
            </nav></div>
          </aside>
          <div class="nn-main">
            <section class="nn-card nn-canvas" aria-labelledby="nn-active-title">
              <div class="nn-head"><span class="nn-phase"></span><span class="nn-counter"></span></div>
              <div class="nn-flow">
                <div class="nn-flow-head"><strong class="nn-flow-name">${t("完整网络", "Full network")}</strong><div class="nn-flow-tools"><button type="button" class="nn-open-editor" aria-haspopup="dialog" aria-controls="nn-matrix-editor">${t("编辑矩阵", "Edit matrices")}</button><label>${t("样本 ", "Sample ")}<select class="nn-sample"><option value="0">1</option><option value="1">2</option></select></label></div></div>
                <div data-diagram></div>
                <div class="nn-graph-footer"><strong class="nn-route" data-math-text></strong><span class="nn-readout-key"></span></div>
              </div>
              <h3 class="nn-title" id="nn-active-title" tabindex="-1"></h3>
              <p class="nn-caption"></p>
              <div class="nn-derivation" aria-label="${t('公式推导', 'Derivation')}"></div>
              <div class="nn-equation" aria-label="${t("矩阵运算", "Matrix calculation")}"></div>
              <div class="nn-sgd" hidden><strong>${t("试算一次 SGD 更新", "Preview one SGD update")}</strong><p>${t("用学习率 0.1 沿负梯度更新权重和偏置，再算同一批样本的损失。此预览保留编辑器里的原值。", "Update the weights and biases with a learning rate of 0.1, then recompute the loss on this batch. The preview keeps the editor values intact.")}</p><code class="nn-sgd-result" data-math-text></code></div>
              <div class="nn-nav"><button class="nn-prev" type="button">${t("上一步", "Previous")}</button><button class="nn-next" type="button">${t("下一步", "Next")}</button></div>
            </section>
          </div>
        </div>
        <dialog class="nn-editor" id="nn-matrix-editor" aria-labelledby="nn-editor-heading">
          <header class="nn-editor-heading"><h2 id="nn-editor-heading">${t("编辑输入、权重和目标", "Edit inputs, weights, and targets")}</h2><button type="button" class="nn-return" autofocus>${t("关闭", "Close")}</button></header>
          <div class="nn-editor-body">
          <p class="nn-edit-intro">${t("X 每行是一个样本，每列是一个特征。W 的行对应输入、列对应输出。dA 是损失对 A 的梯度，形状与 A 相同。", "Each row of X is an example and each column is a feature. The rows of W index inputs and its columns index outputs. dA is the loss gradient with respect to A and has the same shape as A.")}</p>
          <p class="nn-edit-intro">${t("修改任一数值，当前步骤会立即重算。矩阵最多显示三位小数，悬停可查看更高精度。", "Edit a value to recalculate this step. Values are rounded for display. Hover over a matrix entry to see its full precision.")}</p>
          <div class="nn-edit-grids">${editorFields(params)}</div>
          <div class="nn-editor-actions"><button class="nn-reset" type="button">${t("恢复默认数值", "Restore defaults")}</button><span class="nn-feedback" role="status"></span></div>
          </div>
        </dialog>
      </div>`;
    const root = find('.nn-lab');
    const editor = find('.nn-editor');
    const editButton = find('.nn-open-editor');
    const updateDiagram = createMatrixPipeline(find('[data-diagram]'), (index, row, col) => {
      if (row !== null) sample = row;
      if (col !== null) unit = col;
      navigate(index);
    });
    const buttons = [...container.querySelectorAll('[data-step]')];

    function render() {
      const backward = step >= 4;
      const data = {...params, ...computed};
      const current = lesson(step, data, sample);
      find('.nn-sample').value = String(sample);
      root.classList.toggle('nn-direction-backward', backward);
      find('.nn-phase').textContent = backward ? t('反向传播', 'Backward pass') : t('前向传播', 'Forward pass');
      find('.nn-counter').textContent = t('步骤 ', 'Step ') + String(step + 1).padStart(2, '0') + ' / 10';
      find('.nn-title').textContent = stages[step][0];
      find('.nn-caption').textContent = stages[step][1];
      find('.nn-route').textContent = updateDiagram(step, data, sample, unit);
      find('.nn-readout-key').textContent = backward
        ? t('图中保留整批前向值，下方矩阵展示本步梯度。', 'The diagram keeps the full batch of forward values. The matrices below show this step’s gradients.')
        : t('点选 Z₁、H、Ŷ 或 L 中的数值，可跳到对应的矩阵运算。', 'Select an entry in Z₁, H, Ŷ, or L to see its matrix operation.');
      find('.nn-derivation').innerHTML = window.networkDerivation(step, data);
      find('.nn-equation').innerHTML = '<div class="nn-formula">' + t('代入本批数据', 'With this batch') + '</div>' + current.rows;
      find('.nn-sgd').hidden = step !== stages.length - 1;
      if (step === stages.length - 1) {
        const trialLoss = core.compute(core.step(params, 0.1)).loss;
        find('.nn-sgd-result').textContent = t("当前 L = ", "Current L = ") + format(computed.loss)
          + t("，更新后 L = ", ", updated L = ") + (Number.isFinite(trialLoss) ? format(trialLoss) : t("超出数值范围", "outside numeric range"));
      }
      find('.nn-prev').disabled = step === 0;
      find('.nn-next').disabled = step === stages.length - 1;
      buttons.forEach((button, index) => {
        if (step === index) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
      });
    }

    function navigate(index) {
      step = Math.min(stages.length - 1, Math.max(0, index));
      const url = new URL(location.href);
      url.searchParams.set('step', String(step + 1));
      history.replaceState(history.state, '', url);
      render();
      find('.nn-title').focus({preventScroll: true});
      const figure = find('.nn-flow');
      const bounds = figure.getBoundingClientRect();
      if (bounds.top < 0 || bounds.bottom > window.innerHeight) figure.scrollIntoView({block: 'start'});
    }

    buttons.forEach((button) => button.addEventListener('click', () => navigate(Number(button.dataset.step))));
    find('.nn-prev').addEventListener('click', () => navigate(step - 1));
    find('.nn-next').addEventListener('click', () => navigate(step + 1));
    find('.nn-sample').addEventListener('change', (event) => {
      sample = Number(event.target.value);
      render();
    });
    editButton.addEventListener('click', () => editor.showModal());
    find('.nn-return').addEventListener('click', () => editor.close());
    editor.addEventListener('close', () => editButton.focus({preventScroll: true}));
    const onBackdrop = event => {
      if (event.target !== editor) return false;
      const rect = editor.getBoundingClientRect();
      return event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom;
    };
    let startedOnBackdrop = false;
    editor.addEventListener('pointerdown', event => { startedOnBackdrop = onBackdrop(event); });
    editor.addEventListener('click', event => {
      if (startedOnBackdrop && onBackdrop(event)) editor.close();
      startedOnBackdrop = false;
    });
    find('.nn-edit-grids').addEventListener('input', (event) => {
      const input = event.target;
      if (!input.matches('.nn-input')) return;
      const value = input.valueAsNumber;
      if (!Number.isFinite(value) || !input.validity.valid) {
        input.setAttribute('aria-invalid', 'true');
        find('.nn-feedback').textContent = t("请输入有效数值。", "Enter a valid number.");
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
        find('.nn-feedback').textContent = t("计算结果超出数值范围，请减小输入。", "The calculation exceeded the numeric range. Try smaller values.");
        return;
      }
      input.removeAttribute('aria-invalid');
      computed = next;
      find('.nn-feedback').textContent = find('[aria-invalid="true"]') ? t("请检查标出的数值。", "Check the highlighted entries.") : '';
      render();
    });
    find('.nn-reset').addEventListener('click', () => {
      params = core.defaults();
      computed = core.compute(params);
      find('.nn-edit-grids').innerHTML = editorFields(params);
      find('.nn-feedback').textContent = t("已恢复默认数值。", "Default values restored.");
      render();
    });
    render();
    if (state?.editorOpen) editor.showModal();
    return { getState: () => ({params, step, sample, unit, editorOpen: editor.open}) };
  };
})();
