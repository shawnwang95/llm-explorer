(() => {
  const t = (zh, en) => window.llmLocale.t(zh, en);
  const initialWeight = -3;
  const loss = w => w * w / 2;
  const symbol = n => String(n).replace('-', '−');

  function format(n) {
    if (n === 0) return '0';
    if (Math.abs(n) < 0.001) return symbol(n.toExponential(1));
    return symbol(Number(n.toFixed(3)));
  }

  function icon(name) {
    const paths = {
      step: '<path d="m5 4 9 6-9 6Z"/><path d="M16 4v12"/>',
      play: '<path d="m6 4 9 6-9 6Z"/>',
      pause: '<path d="M7 4v12M13 4v12"/>',
      reset: '<path d="M3 8a7 7 0 1 1 1.7 7.4M3 3v5h5"/>'
    };
    return '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' + paths[name] + '</svg>';
  }

  function drawChart(svg, history, rate, stopped) {
    const width = Math.max(260, Math.round(svg.getBoundingClientRect().width) || 550);
    const height = width < 410 ? 214 : 252;
    const left = width < 410 ? 36 : 44;
    const right = width - 18;
    const top = 22;
    const bottom = height - 34;
    const w = history[history.length - 1];
    const next = w * (1 - rate);
    const furthest = Math.max(3, ...history.map(Math.abs), stopped ? 0 : Math.abs(next));
    const limit = 4 * 2 ** Math.max(0, Math.ceil(Math.log2(furthest * 1.08 / 4)));
    const maxLoss = loss(limit);
    const x = value => left + (value + limit) * (right - left) / (2 * limit);
    const y = value => bottom - value * (bottom - top) / maxLoss;
    const position = value => x(value).toFixed(2) + ',' + y(loss(value)).toFixed(2);
    const text = (xPos, yPos, content, anchor = 'middle', key = '') =>
      '<text class="gd-axis-label"' + (key ? ' data-symbol="' + key + '"' : '') + ' x="' + xPos + '" y="' + yPos + '" text-anchor="' + anchor + '">' + content + '</text>';
    const line = (x1, y1, x2, y2, cls) =>
      '<line class="' + cls + '" x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '"/>';
    const circle = (value, radius, cls) =>
      '<circle class="' + cls + '" cx="' + x(value) + '" cy="' + y(loss(value)) + '" r="' + radius + '"/>';
    const grid = [];
    for (let i = 0; i <= 4; i++) {
      const tick = i * maxLoss / 4;
      grid.push(line(left, y(tick), right, y(tick), tick === 0 ? 'gd-axis' : 'gd-grid'),
        text(left - 7, y(tick) + 4, format(tick), 'end'));
    }
    for (let i = -2; i <= 2; i++) {
      const tick = i * limit / 2;
      grid.push(line(x(tick), top, x(tick), bottom, tick === 0 ? 'gd-axis' : 'gd-grid'),
        text(x(tick), bottom + 16, format(tick)));
    }
    const curve = [];
    for (let i = 0; i <= 100; i++) {
      curve.push(position(-limit + i * 2 * limit / 100));
    }
    const path = 'M' + curve.join(' L');
    const trace = '<polyline class="gd-trace" points="' + history.map(position).join(' ') + '"/>';
    const prediction = stopped ? '' : line(x(w), y(loss(w)), x(next), y(loss(next)), 'gd-forecast') + circle(next, 4.5, 'gd-next');
    const step = history.length - 1;
    const chartLabel = t(`第 ${step} 步，权重 ${format(w)}，损失 ${format(loss(w))}`,
      `Step ${step}, weight ${format(w)}, loss ${format(loss(w))}`);
    svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    svg.setAttribute('aria-label', chartLabel);
    svg.innerHTML = '<title>' + chartLabel + '</title>' + grid.join('') +
      '<path class="gd-fill" d="' + path + ' L' + right + ',' + bottom + ' H' + left + 'Z"/>' +
      '<path class="gd-curve" d="' + path + '"/>' + trace +
      history.slice(0, -1).map(value => circle(value, 3, 'gd-visited')).join('') + prediction +
      circle(w, 9, 'gd-halo') + circle(w, 5, 'gd-current') +
      text(left, 12, 'L(w)', 'start', 'L(w)') + text(right, height - 1, 'w', 'end', 'w');
  }

  function explanation(rate) {
    if (rate < 1) return t("学习率小于 1。每次更新都会缩小权重的绝对值，沿抛物线的同一侧走向谷底。", "With a learning rate below 1, each update reduces the magnitude of the weight. It approaches the minimum from the same side.");
    if (rate === 1) return t("学习率等于 1。这个函数的梯度恰好等于权重，一步更新就能到达谷底。", "At a learning rate of 1, a single update reaches the minimum because the gradient of this loss equals the weight.");
    if (rate < 2) return t("学习率介于 1 和 2 之间。权重会越过谷底，在两侧来回摆动，损失仍逐步下降。", "Between 1 and 2, each update crosses the minimum. The weight alternates sides while the loss decreases.");
    if (rate === 2) return t("学习率等于 2。更新只会翻转权重的符号，两个位置的损失相同，训练陷入振荡。", "At a learning rate of 2, each update flips the sign of the weight. The weight cycles between two positions with the same loss.");
    return t("学习率大于 2。每一步都越过谷底，而且离谷底更远。观察损失如何逐步增大。", "Above 2, each update crosses the minimum and lands farther away. Watch how quickly the loss grows.");
  }

  function lossFormula() {
    const {inline, i, n, f, o, sup} = window.labMath;
    return inline(i('L') + o('(') + i('w') + o(')') + o('=') + f(sup(i('w'), n(2)), n(2)));
  }

  function deriveUpdate() {
    const {display, i, n, o, row, f, sup} = window.labMath;
    const w = i('w'), h = i('h'), eta = i('η'), two = n(2);
    const equals = o('='), plus = o('+'), minus = o('−');
    const bracket = (...parts) => row(o('('), ...parts, o(')'));
    const limit = '<munder><mi>lim</mi><mrow><mi>h</mi><mo>→</mo><mn>0</mn></mrow></munder>';
    const squared = a => sup(a, two);
    const factor = bracket(n(1), minus, eta);
    const at = (index, key) => '<msub data-symbol="' + key + '">' + w + index + '</msub>';
    const current = at(i('t'), 'wₜ'), next = at(row(i('t'), plus, n(1)), 'wₜ₊₁');
    const derivative = f(row(i('d'), i('L')), row(i('d'), w));
    const step = (heading, body, ...expressions) => `<li><h4>${heading}</h4><p>${body}</p>${expressions.map(expr => '<div class="gd-math-line">' + display(expr) + '</div>').join('')}</li>`;
    return `<section class="gd-derivation"><h3>${t('从损失到收敛条件','From the loss to the convergence condition')}</h3><ol>
      ${step(t('把斜率写成差商','Start with a difference quotient'),
        t('让权重增加 h，取两点的损失差并除以 h。令 h 趋近于 0，就得到当前位置的斜率。',
          'Increase the weight by h. Divide the change in loss by that displacement, then let h approach zero to get the local slope.'),
        derivative + equals + limit + f(row(i('L'), bracket(w, plus, h), minus, i('L'), bracket(w)), h),
        equals + limit + f(row(squared(bracket(w, plus, h)), minus, squared(w)), row(two, h)))}
      ${step(t('展开平方并消去 h','Expand the square and cancel h'),
        t('展开后，两个 w² 项抵消。差商中的 h 在极限之前非零，因此可以约去。剩下的 h 项在极限中消失。',
          'The two squared-weight terms cancel. In the difference quotient h is nonzero before taking the limit, so it cancels as well. The remaining h term then vanishes.'),
        derivative + equals + limit + f(row(two, w, h, plus, squared(h)), row(two, h)),
        equals + limit + bracket(w, plus, f(h, two)) + equals + w)}
      ${step(t('沿负梯度更新权重','Move against the gradient'),
        t('当前位置的斜率就是权重。将它乘以学习率并从旧权重中减去，每走一步都相当于乘上相同的因子。',
          'The slope equals the current weight. Subtract the slope times the learning rate. Every update therefore multiplies the weight by the same factor.'),
        next + equals + current + minus + eta + current + equals + factor + current,
        current + equals + sup(factor,i('t')) + at(n(0),'w₀'))}
      ${step(t('用损失比判断收敛','Find when the loss shrinks'),
        t('损失与权重的平方成正比。只要当前损失非零，连续两步的损失比就是更新因子的平方。这个比例小于 1 时，损失会趋近于 0。',
          'Loss is proportional to the squared weight. Whenever the current loss is nonzero, the ratio of consecutive losses is the square of the update factor. A ratio below one gives convergence to zero.'),
        f(row(i('L'),bracket(next)), row(i('L'),bracket(current))) + equals + squared(factor),
        squared(factor) + o('<') + n(1) + o('⇔') + n(0) + o('<') + eta + o('<') + two)}
      </ol><p class="gd-regions">${t('当 <span data-math-text>0 &lt; η &lt; 1</span> 时，权重从一侧接近 0。<span data-math-text>η = 1</span> 时一步到达。<span data-math-text>1 &lt; η &lt; 2</span> 时，权重左右交替并逐渐收敛。<span data-math-text>η = 2</span> 时在两个等损失位置间振荡。<span data-math-text>η &gt; 2</span> 时，振幅逐步增大。',
        'For <span data-math-text>0 &lt; η &lt; 1</span> the weight approaches zero from one side. At <span data-math-text>η = 1</span> it arrives in one step. For <span data-math-text>1 &lt; η &lt; 2</span> it alternates sides while shrinking. At <span data-math-text>η = 2</span> it repeats two points of equal loss. Above 2 the oscillations grow.')}</p></section>`;
  }

  function currentCalculation(weight, rate) {
    const {display, f, i, n, o, row, sup} = window.labMath;
    const value = num => n(format(num));
    const enclosed = num => row(o('('), value(num), o(')'));
    return display(i('L') + o('(') + i('wₜ') + o(')') + o('=') + f(sup(enclosed(weight), n(2)), n(2)) + o('≈') + value(loss(weight)))
      + display(i('gₜ') + o('=') + i('wₜ') + o('≈') + value(weight))
      + display(i('wₜ₊₁') + o('≈') + value(weight) + o('−') + value(rate) + o('×') + enclosed(weight) + o('≈') + value(weight * (1-rate)));
  }

  window.labs.gradient = function (container, state) {
    container.innerHTML = `
      <div class="gd-lab">
        <section class="gd-card gd-plot-card" aria-labelledby="gd-plot-title">
          <div class="gd-card-heading">
            <h3 id="gd-plot-title">${t("损失曲线", "Loss curve")}</h3><span class="gd-equation">${lossFormula()}</span>
          </div>
          <div class="gd-graph">
            <svg class="gd-chart" role="img"></svg>
            <div class="gd-legend" aria-hidden="true">
              <span><i class="gd-legend-current"></i>${t("当前位置", "Current weight")}</span>
              <span><i class="gd-legend-trace"></i>${t("已走轨迹", "Path so far")}</span>
              <span><i class="gd-legend-next"></i>${t("下一步", "Next step")}</span>
            </div>
          </div>
          <dl class="gd-stats">
            <div><dt>${t("迭代步数", "Iterations")}</dt><dd data-gd="count"></dd></div>
            <div><dt>${t("权重", "Weight")} <span data-symbol="w">w</span></dt><dd data-gd="weight"></dd></div>
            <div><dt>${t("损失", "Loss")} <span data-symbol="L(w)">L(w)</span></dt><dd data-gd="loss"></dd></div>
          </dl>
        </section>
        <section class="gd-card gd-controls" aria-labelledby="gd-control-title">
          <h3 id="gd-control-title">${t("实验参数", "Parameters")}</h3>
          <label class="gd-range-heading" for="gd-rate"><span>${t("学习率", "Learning rate")} <span data-symbol="η">η</span></span> <output for="gd-rate" data-gd="rate"></output></label>
          <input id="gd-rate" type="range" min="0.1" max="2.4" step="0.1" value="0.4" />
          <div class="gd-range-ends" aria-hidden="true"><span>0.1</span><span>2.4</span></div>
          <p class="gd-note">${t("调整学习率会从 <span data-math-text>w₀ = −3</span> 重新开始。", "Changing the learning rate restarts the path at <span data-math-text>w₀ = −3</span>.")}</p>
          <div class="gd-buttons">
            <button type="button" class="gd-primary" data-gd="step">${icon('step')}${t("走一步", "Step")}</button>
            <button type="button" data-gd="run"></button>
          </div>
          <button type="button" class="gd-reset" data-gd="reset">${icon('reset')}${t("重置轨迹", "Reset path")}</button>
          <div class="gd-update">
            <h4>${t("权重如何更新", "Weight update")}</h4>
            <div class="gd-calculation" data-gd="calculation"></div>
          </div>
          <p class="gd-observation" data-gd="note"></p>
          <p class="gd-status" role="status" data-gd="status"></p>
        </section>
        ${deriveUpdate()}
      </div>`;
    const get = key => container.querySelector('[data-gd="' + key + '"]');
    const slider = container.querySelector('#gd-rate');
    const svg = container.querySelector('.gd-chart');
    const step = get('step');
    const run = get('run');
    const reset = get('reset');
    if (state) slider.value = state.rate;
    let rate = Number(slider.value);
    let history = state?.history.slice() ?? [initialWeight];
    let timer = null;

    function stopRun() {
      if (timer !== null) window.clearInterval(timer);
      timer = null;
    }

    function stopReason() {
      const w = history[history.length - 1];
      if (w === 0) return t("已到达谷底，梯度和损失均为 0。", "The weight reached the minimum. The gradient and loss are both 0.");
      if (Math.abs(w) < 0.001) return t("权重与 0 的距离已小于 0.001，本次实验已收敛。", "The weight is within 0.001 of zero and has met the convergence threshold.");
      if (Math.abs(w) > 50) return t("权重的绝对值已超过 50，实验已停止。调低学习率可比较结果。", "The weight’s magnitude exceeded 50 and the run stopped. Lower the learning rate and compare the paths.");
      if (history.length === 3 && rate === 2) return t("权重已回到起点，之后会重复这两个位置。", "The weight has returned to its initial value. Further steps repeat the same two positions.");
      return '';
    }

    function render() {
      const weight = history[history.length - 1];
      const reason = stopReason();
      get('count').textContent = history.length - 1;
      get('weight').textContent = format(weight);
      get('loss').textContent = format(loss(weight));
      get('rate').textContent = rate.toFixed(1);
      run.innerHTML = timer === null ? icon('play') + t('自动运行', 'Run') : icon('pause') + t('暂停', 'Pause');
      run.disabled = Boolean(reason);
      step.disabled = Boolean(reason) || timer !== null;
      get('calculation').innerHTML = currentCalculation(weight, rate);
      get('note').textContent = explanation(rate);
      get('status').textContent = reason;
      drawChart(svg, history, rate, Boolean(reason));
    }

    function advance() {
      const weight = history[history.length - 1];
      history.push(weight * (1 - rate));
      if (stopReason()) stopRun();
      render();
    }

    function restart() {
      stopRun();
      history = [initialWeight];
      render();
    }

    function changeRate() {
      rate = Number(slider.value);
      restart();
    }

    function toggleRun() {
      if (timer !== null) {
        stopRun();
        render();
      } else {
        timer = window.setInterval(advance, 550);
        advance();
      }
    }

    slider.addEventListener('input', changeRate);
    step.addEventListener('click', advance);
    run.addEventListener('click', toggleRun);
    reset.addEventListener('click', restart);
    const observer = new ResizeObserver(() => {
      drawChart(svg, history, rate, Boolean(stopReason()));
    });
    observer.observe(svg.parentElement);
    if (state?.running && !stopReason()) timer = window.setInterval(advance, 550);
    render();
    return {
      getState: () => ({ rate, history: history.slice(), running: timer !== null }),
      dispose() {
        stopRun();
        observer.disconnect();
        slider.removeEventListener('input', changeRate);
        step.removeEventListener('click', advance);
        run.removeEventListener('click', toggleRun);
        reset.removeEventListener('click', restart);
      }
    };
  };
})();
