(() => {
  "use strict";

  // An illustrative five-token vocabulary, ordered by decreasing logit.
  const vocabulary = [
    { text: "雨伞", logit: 3.2 },
    { text: "外套", logit: 2.5 },
    { text: "手机", logit: 1.6 },
    { text: "地图", logit: 1.1 },
    { text: "画笔", logit: 0.4 },
  ];

  function distribution(temperature, topK) {
    const maximum = vocabulary[0].logit;
    const weights = vocabulary.map(({ logit }, index) =>
      index < topK ? Math.exp((logit - maximum) / temperature) : 0
    );
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return weights.map((weight) => weight / total);
  }

  function draw(probabilities, topK) {
    let target = Math.random();
    for (let i = 0; i < topK - 1; i++) {
      target -= probabilities[i];
      if (target < 0) return i;
    }
    return topK - 1;
  }

  window.labs.sampling = function (container) {
    container.innerHTML = `
      <div class="sampling-lab">
        <section class="sp-card sp-chart-card" aria-labelledby="sp-chart-title">
          <header class="sp-card-heading">
            <h2 id="sp-chart-title">下一个词元的概率</h2>
            <span class="sp-sample-count" data-count>已采样 0 次</span>
          </header>
          <div class="sp-prompt">
            <span class="sp-prompt-label">给定上文</span>
            <p>雨停了，我收起了<span class="sp-completion" data-last>待采样</span></p>
          </div>
          <div class="sp-data">
            <div role="table" aria-label="各词元的理论概率和实测频率">
              <div class="sp-data-header" role="row">
                <span role="columnheader">候选词元</span><span class="sp-plot-heading" aria-hidden="true">概率分布</span>
                <span role="columnheader">理论概率</span><span role="columnheader">实测频率</span>
              </div>
              <div role="rowgroup" data-rows></div>
            </div>
            <div class="sp-axis" aria-hidden="true">
              <div class="sp-axis-ticks"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
            <div class="sp-legend" aria-hidden="true">
              <span><i class="sp-legend-line"></i>理论概率</span><span><i class="sp-legend-dot"></i>实测频率</span>
            </div>
          </div>
          <div class="sp-actions">
            <button type="button" class="sp-primary" data-once><span aria-hidden="true">▶</span> 采样 1 次</button>
            <button type="button" data-batch>采样 100 次</button>
            <button type="button" class="sp-clear" data-clear disabled>清空记录</button>
          </div>
          <p class="sp-screen-reader" data-announcement role="status"></p>
        </section>

        <aside class="sp-card sp-control-card" aria-labelledby="sp-control-title">
          <header class="sp-card-heading"><h2 id="sp-control-title">采样参数</h2></header>
          <div class="sp-settings">
            <div class="sp-setting">
              <label for="sp-temperature">温度 <span lang="en">Temperature</span></label>
              <output for="sp-temperature" data-temperature>1.0</output>
              <input type="range" id="sp-temperature" min="0.1" max="2" value="1" step="0.1">
              <div class="sp-endpoints"><span>0.1 · 更集中</span><span>2.0 · 更均匀</span></div>
            </div>
            <div class="sp-setting">
              <label for="sp-top-k">候选数 <span lang="en">Top-k</span></label>
              <output for="sp-top-k" data-k>5</output>
              <input type="range" id="sp-top-k" min="1" max="5" value="5" step="1">
              <div class="sp-endpoints"><span>1 个词元</span><span>全部 5 个</span></div>
            </div>
            <p class="sp-parameter-note">调整参数会清空抽样记录，方便在同一分布下比较频率。</p>
          </div>
          <div class="sp-note">
            <h3>观察与思考</h3>
            <p data-guidance></p>
          </div>
          <details class="sp-details">
            <summary>概率是怎么算的？</summary>
            <p>这里把五个词各视为一个词元，并为它们设定示例分数（logit）。先保留分数最高的 k 个，再用温度 T 缩放它们的分数并进行 softmax。</p>
            <code>P(i) = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)</code>
            <p>zᵢ 是词元 i 的分数，分母对保留的词元求和。被移除的词元概率为 0。</p>
          </details>
        </aside>
      </div>`;

    const find = (selector) => container.querySelector(selector);
    const temperatureInput = find("#sp-temperature");
    const topKInput = find("#sp-top-k");
    const counts = vocabulary.map(() => 0);
    let sampleCount = 0;
    let lastIndex = null;
    let topK = Number(topKInput.value);
    let probabilities = distribution(Number(temperatureInput.value), topK);
    const percentage = (value) => (value * 100).toFixed(1) + "%";
    const formatCount = new Intl.NumberFormat("zh-CN");

    find("[data-rows]").innerHTML = vocabulary.map(({ text, logit }) => `
      <div class="sp-row" role="row">
        <div class="sp-token" role="rowheader"><strong>${text}</strong><small lang="en">logit ${logit.toFixed(1)}</small></div>
        <div class="sp-track" aria-hidden="true"><i class="sp-bar"></i><i class="sp-marker" hidden></i></div>
        <span class="sp-prob" role="cell"></span><span class="sp-frac" role="cell"></span>
      </div>`).join("");
    const rows = Array.from(container.querySelectorAll(".sp-row"));

    function render() {
      const temperature = Number(temperatureInput.value);
      find("[data-temperature]").value = temperature.toFixed(1);
      find("[data-k]").value = String(topK);
      find("[data-count]").textContent = "已采样 " + formatCount.format(sampleCount) + " 次";
      const last = find("[data-last]");
      last.textContent = lastIndex === null ? "待采样" : vocabulary[lastIndex].text;
      last.classList.toggle("sp-filled", lastIndex !== null);
      find("[data-clear]").disabled = sampleCount === 0;
      rows.forEach((row, index) => {
        const probability = probabilities[index];
        const fraction = sampleCount ? counts[index] / sampleCount : 0;
        row.classList.toggle("sp-excluded", index >= topK);
        const marker = row.querySelector(".sp-marker");
        marker.hidden = !sampleCount || index >= topK;
        marker.style.left = percentage(fraction);
        row.querySelector(".sp-bar").style.width = percentage(probability);
        const theoretical = row.querySelector(".sp-prob");
        const empirical = row.querySelector(".sp-frac");
        theoretical.textContent = percentage(probability);
        theoretical.setAttribute("aria-label", "理论概率 " + percentage(probability));
        empirical.textContent = sampleCount ? percentage(fraction) : "—";
        empirical.setAttribute("aria-label", sampleCount
          ? "实测频率 " + percentage(fraction) + "，出现 " + counts[index] + " 次"
          : "尚无采样记录");
      });

      let guidance;
      if (topK === 1) {
        guidance = "现在只保留「雨伞」。试着调高温度，再采样 100 次，看看还有没有其他词能出现。";
      } else if (temperature < 0.6) {
        guidance = "低温放大了词元间的分数差距。试着把温度调回 1.0，观察「雨伞」让出了多少概率。";
      } else if (topK < vocabulary.length) {
        guidance = "被截断的词元抽不到。增大候选数，观察原先保留的词元如何与新加入的词元分享概率。";
      } else if (temperature > 1.4) {
        guidance = "高温让候选词的概率更接近。连续采样几批，看看原本低分的「画笔」会出现多少次。";
      } else {
        guidance = "先采样 1 次，再连续采样几批。观察橙点与绿条末端的距离，看看样本增加时频率怎样变化。";
      }
      find("[data-guidance]").textContent = guidance;
    }

    function clearSamples() {
      counts.fill(0);
      sampleCount = 0;
      lastIndex = null;
    }

    function changeParameters() {
      topK = Number(topKInput.value);
      probabilities = distribution(Number(temperatureInput.value), topK);
      clearSamples();
      render();
      find("[data-announcement]").textContent = "概率已更新，采样记录已清空。";
    }

    function sample(amount) {
      for (let i = 0; i < amount; i++) {
        lastIndex = draw(probabilities, topK);
        counts[lastIndex]++;
      }
      sampleCount += amount;
      render();
      find("[data-announcement]").textContent =
        "累计采样 " + sampleCount + " 次，最后抽到「" + vocabulary[lastIndex].text + "」。";
    }

    temperatureInput.addEventListener("input", changeParameters);
    topKInput.addEventListener("input", changeParameters);
    find("[data-once]").addEventListener("click", () => sample(1));
    find("[data-batch]").addEventListener("click", () => sample(100));
    find("[data-clear]").addEventListener("click", () => {
      clearSamples();
      render();
      find("[data-announcement]").textContent = "采样记录已清空。";
    });
    render();
  };
})();
