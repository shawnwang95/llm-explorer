(() => {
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
    const text = (xPos, yPos, content, anchor = 'middle') =>
      '<text class="gd-axis-label" x="' + xPos + '" y="' + yPos + '" text-anchor="' + anchor + '">' + content + '</text>';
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
    const chartLabel = '第 ' + (history.length - 1) + ' 步，权重 ' + format(w) + '，损失 ' + format(loss(w));
    svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    svg.setAttribute('aria-label', chartLabel);
    svg.innerHTML = '<title>' + chartLabel + '</title>' + grid.join('') +
      '<path class="gd-fill" d="' + path + ' L' + right + ',' + bottom + ' H' + left + 'Z"/>' +
      '<path class="gd-curve" d="' + path + '"/>' + trace +
      history.slice(0, -1).map(value => circle(value, 3, 'gd-visited')).join('') + prediction +
      circle(w, 9, 'gd-halo') + circle(w, 5, 'gd-current') +
      text(left, 12, 'L(w)', 'start') + text(right, height - 1, 'w', 'end');
  }

  function explanation(rate) {
    if (rate < 1) return '学习率小于 1。每次更新都会缩小权重的绝对值，沿抛物线的同一侧走向谷底。';
    if (rate === 1) return '学习率等于 1。这个函数的梯度恰好等于权重，一步更新就能到达谷底。';
    if (rate < 2) return '学习率介于 1 和 2 之间。权重会越过谷底，在两侧来回摆动，损失仍逐步下降。';
    if (rate === 2) return '学习率等于 2。更新只会翻转权重的符号，两个位置的损失相同，训练陷入振荡。';
    return '学习率大于 2。每一步都越过谷底，而且离谷底更远。观察损失如何逐步增大。';
  }

  window.labs.gradient = function (container) {
    container.innerHTML = `
      <div class="gd-lab">
        <section class="gd-card gd-plot-card" aria-labelledby="gd-plot-title">
          <div class="gd-card-heading">
            <h3 id="gd-plot-title">损失曲线</h3><span class="gd-equation">L(w) = ½w²</span>
          </div>
          <div class="gd-graph">
            <svg class="gd-chart" role="img"></svg>
            <div class="gd-legend" aria-hidden="true">
              <span><i class="gd-legend-current"></i>当前位置</span>
              <span><i class="gd-legend-trace"></i>已走轨迹</span>
              <span><i class="gd-legend-next"></i>下一步</span>
            </div>
          </div>
          <dl class="gd-stats">
            <div><dt>迭代步数</dt><dd data-gd="count"></dd></div>
            <div><dt>权重 w</dt><dd data-gd="weight"></dd></div>
            <div><dt>损失 L(w)</dt><dd data-gd="loss"></dd></div>
          </dl>
        </section>
        <section class="gd-card gd-controls" aria-labelledby="gd-control-title">
          <h3 id="gd-control-title">实验参数</h3>
          <label class="gd-range-heading" for="gd-rate">学习率 η <output for="gd-rate" data-gd="rate"></output></label>
          <input id="gd-rate" type="range" min="0.1" max="2.4" step="0.1" value="0.4" />
          <div class="gd-range-ends" aria-hidden="true"><span>0.1</span><span>2.4</span></div>
          <p class="gd-note">调整学习率会从 w₀ = −3 重新开始。</p>
          <div class="gd-buttons">
            <button type="button" class="gd-primary" data-gd="step">${icon('step')}走一步</button>
            <button type="button" data-gd="run"></button>
          </div>
          <button type="button" class="gd-reset" data-gd="reset">${icon('reset')}重置轨迹</button>
          <div class="gd-update">
            <h4>权重如何更新</h4>
            <code>wₜ₊₁ = wₜ − η · ∇L(wₜ)</code>
            <p data-gd="calculation"></p>
          </div>
          <p class="gd-observation" data-gd="note"></p>
          <p class="gd-status" role="status" data-gd="status"></p>
        </section>
      </div>`;
    const get = key => container.querySelector('[data-gd="' + key + '"]');
    const slider = container.querySelector('#gd-rate');
    const svg = container.querySelector('.gd-chart');
    const step = get('step');
    const run = get('run');
    const reset = get('reset');
    let rate = Number(slider.value);
    let history = [initialWeight];
    let timer = null;

    function stopRun() {
      if (timer !== null) window.clearInterval(timer);
      timer = null;
    }

    function stopReason() {
      const w = history[history.length - 1];
      if (w === 0) return '已到达谷底，梯度和损失均为 0。';
      if (Math.abs(w) < 0.001) return '权重与 0 的距离已小于 0.001，本次实验已收敛。';
      if (Math.abs(w) > 50) return '权重的绝对值已超过 50，实验已停止。调低学习率可比较结果。';
      if (history.length === 3 && rate === 2) return '权重已回到起点，之后会重复这两个位置。';
      return '';
    }

    function render() {
      const weight = history[history.length - 1];
      const reason = stopReason();
      get('count').textContent = history.length - 1;
      get('weight').textContent = format(weight);
      get('loss').textContent = format(loss(weight));
      get('rate').textContent = rate.toFixed(1);
      run.innerHTML = timer === null ? icon('play') + '自动运行' : icon('pause') + '暂停';
      run.disabled = Boolean(reason);
      step.disabled = Boolean(reason) || timer !== null;
      get('calculation').textContent = '当前梯度 ∇L(w) = w = ' + format(weight) + '。';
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
    render();
    return () => {
      stopRun();
      observer.disconnect();
      slider.removeEventListener('input', changeRate);
      step.removeEventListener('click', advance);
      run.removeEventListener('click', toggleRun);
      reset.removeEventListener('click', restart);
    };
  };
})();
