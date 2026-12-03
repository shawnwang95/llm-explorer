(() => {
  "use strict";

  // Hand-picked two-dimensional projections keep every dot product inspectable.
  const tokens = [
    { word: "The",  query: [0.3, 0.6],  key: [0.2, -0.7] },
    { word: "cat",  query: [1.6, -0.2], key: [1.8, 0.1] },
    { word: "saw",  query: [1.6, 0.5],  key: [0.6, 1.6] },
    { word: "a",    query: [-0.5, 0.8], key: [-0.4, 0.2] },
    { word: "bird", query: [1.2, 1.8],  key: [1.0, 0.5] },
    { word: ".",    query: [0.4, 1.4],  key: [0.1, -0.2] }
  ];

  function attentionFor(queryIndex, temperature, causal) {
    const query = tokens[queryIndex].query;
    const scores = tokens.map(({key}, i) =>
      causal && i > queryIndex ? -Infinity :
      (query[0] * key[0] + query[1] * key[1]) / (Math.sqrt(2) * temperature)
    );
    const peak = Math.max(...scores);
    const exponentials = scores.map(score => Math.exp(score - peak));
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    return {scores, weights: exponentials.map(value => value / total)};
  }

  const plotIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" aria-hidden="true"><path d="M4 18h16M6 15c0-11 12-11 12 0M10 15c0-6 8-6 8 0"/><circle cx="6" cy="18" r="1"/><circle cx="18" cy="18" r="1"/></svg>';
  const controlsIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" aria-hidden="true"><path d="M4 7h4m4 0h8M4 17h10m4 0h2"/><circle cx="10" cy="7" r="2"/><circle cx="16" cy="17" r="2"/></svg>';
  const percent = value => (value * 100).toFixed(1) + "%";
  const vector = values => "[" + values.map(value => value.toFixed(1)).join(", ") + "]";

  window.labs.attention = function renderAttention(container) {
    container.innerHTML = `
      <div class="att-lab">
        <section class="att-card att-main" aria-label="自注意力可视化">
          <div class="att-card-header">
            <h2>${plotIcon}注意力连线</h2><span class="att-query-tag"></span>
          </div>
          <div class="att-plot">
            <div class="att-legend"><span><i></i>注意力权重</span><span><i></i>当前查询</span><span class="att-plot-help">点选词元切换查询</span></div>
            <div class="att-plot-inner">
              <svg class="att-arcs" viewBox="0 0 600 137" preserveAspectRatio="none" aria-hidden="true"></svg>
              <div class="att-tokens" role="group" aria-label="选择查询词元"></div>
            </div>
          </div>
          <div class="att-distribution">
            <div class="att-dist-title"><h3>权重分布</h3><span>Σ α = 1</span></div>
            <div class="att-bars"></div>
          </div>
          <details class="att-derivation"><summary>查看向量与计算过程</summary>
            <div class="att-details-body"><p class="att-vector"></p>
              <div class="att-table-scroll"><table>
                <caption>当前查询与各个键的匹配结果</caption>
                <thead><tr><th scope="col">词元</th><th scope="col">键向量 k</th><th scope="col">q · k</th><th scope="col">归一化前的分数</th></tr></thead>
                <tbody></tbody>
              </table></div>
            </div>
          </details>
        </section>
        <section class="att-card att-controls" aria-label="注意力实验参数">
          <div class="att-card-header"><h2>${controlsIcon}实验参数</h2></div>
          <div class="att-control-body">
            <div class="att-temperature">
              <div class="att-label-row"><label for="att-temperature-input">温度 <code>T</code></label><output for="att-temperature-input">1.0</output></div>
              <input id="att-temperature-input" type="range" min="0.2" max="2.0" value="1" step="0.1">
              <div class="att-range-ends"><span>0.2 · 集中</span><span>2.0 · 平缓</span></div>
            </div>
            <div class="att-mask">
              <label class="att-switch-row"><span>因果掩码</span><span class="att-switch"><input type="checkbox" role="switch" checked><i aria-hidden="true"></i></span></label>
              <p class="att-mask-copy"></p>
            </div>
            <div class="att-formula"><h3>权重怎么算？</h3>
              <div class="att-equation" aria-label="注意力权重等于对点积除以根号二与温度的乘积，然后沿键做 softmax">α<sub>ij</sub> = softmax<sub>j</sub> <span class="att-math-paren">(</span><span class="att-frac"><span>q<sub>i</sub> · k<sub>j</sub></span><span>√2 × T</span></span><span class="att-math-paren">)</span></div>
              <p>这里的查询和键都是二维示例向量。调低温度，匹配分数的差距就会被放大。</p>
            </div>
            <div class="att-insight"><h3>观察结果</h3><p aria-live="polite" aria-atomic="true"></p></div>
          </div>
        </section>
      </div>`;
    const root = container.querySelector(".att-lab");
    const mask = root.querySelector('[role="switch"]');
    const slider = root.querySelector('input[type="range"]');
    let queryIndex = 4;
    const tokenGroup = root.querySelector(".att-tokens");
    tokenGroup.innerHTML = tokens.map(({word}, i) => `
      <button type="button" class="att-token" aria-label="选择第 ${i + 1} 个词元 ${word} 作为查询" data-token="${i}"><span>${word}</span><small>${i + 1}</small></button>`
    ).join("");

    function draw() {
      const temperature = Number(slider.value);
      const {scores, weights} = attentionFor(queryIndex, temperature, mask.checked);
      const q = tokens[queryIndex];
      const peakWeight = Math.max(...weights);
      const peakIndex = weights.indexOf(peakWeight);
      const center = index => 50 + 100 * index;
      const queryX = center(queryIndex);
      const y = 131;
      const visible = tokens.filter((token, i) => Number.isFinite(scores[i])).length;
      root.querySelector(".att-query-tag").textContent = "Q = " + q.word;
      root.querySelector("output").textContent = temperature.toFixed(1);
      slider.style.setProperty("--att-range-fill", ((temperature - 0.2) / 1.8 * 100) + "%");
      tokenGroup.querySelectorAll("button").forEach((button, i) => {
        button.setAttribute("aria-pressed", String(i === queryIndex));
        button.classList.toggle("att-masked-token", !Number.isFinite(scores[i]));
      });
      const paths = weights.map((weight, i) => {
        if (!Number.isFinite(scores[i])) return "";
        const keyX = center(i);
        const gap = Math.abs(queryIndex - i);
        const height = 35 + gap * 24;
        const path = i === queryIndex ?
          `M ${queryX - 8} ${y} C ${queryX - 22} ${y - 47}, ${queryX + 22} ${y - 47}, ${queryX + 8} ${y}` :
          `M ${queryX} ${y} C ${queryX} ${y - height}, ${keyX} ${y - height}, ${keyX} ${y}`;
        return `<path d="${path}" opacity="${0.36 + 0.64 * weight / peakWeight}" stroke-width="${0.75 + 5 * weight}"/>`;
      }).join("");
      root.querySelector(".att-arcs").innerHTML = `
        <path class="att-base-line" d="M 0 ${y} H 600"/>
        <g class="att-arc-paths">${paths}</g>
        ${tokens.map((token, i) => `<circle class="${i === queryIndex ? "att-query-node" : Number.isFinite(scores[i]) ? "att-key-node" : "att-mask-node"}" cx="${center(i)}" cy="${y}" r="${i === queryIndex ? 4.5 : 3}"/>`).join("")}`;
      root.querySelector(".att-bars").innerHTML = tokens.map(({word}, i) => `
        <div class="att-bar ${i === peakIndex ? "att-highest" : ""} ${Number.isFinite(scores[i]) ? "" : "att-masked-bar"}">
          <span class="att-bar-word">${word}</span>
          <b>${Number.isFinite(scores[i]) ? percent(weights[i]) : "屏蔽"}</b>
          <div class="att-track"><i style="width:${weights[i] * 100}%"></i></div>
        </div>`).join("");
      root.querySelector(".att-vector").textContent = `查询词元 ${q.word} 的 q = ${vector(q.query)}。点积除以 √2 × T，再对可见位置做 softmax。`;
      root.querySelector("tbody").innerHTML = tokens.map(({word, key}, i) => {
        const dot = q.query[0] * key[0] + q.query[1] * key[1];
        return `<tr><th scope="row">${word}</th><td>${vector(key)}</td><td>${dot.toFixed(2)}</td><td>${Number.isFinite(scores[i]) ? scores[i].toFixed(2) : "−∞"}</td></tr>`;
      }).join("");
      root.querySelector(".att-mask-copy").textContent = mask.checked ?
        `查询只能看自己和前面的词元，当前位置可见 ${visible} / ${tokens.length} 个。` :
        `查询可以查看全部 ${tokens.length} 个位置，包括后面的词元。`;
      const result = visible === 1 ?
        `「${q.word}」只看得到自己，因此自己的权重始终是 100%。` :
        `「${q.word}」给「${tokens[peakIndex].word}」的权重最高，占 ${percent(peakWeight)}。`;
      root.querySelector(".att-insight p").textContent = result;
    }
    tokenGroup.addEventListener("click", event => {
      const button = event.target.closest("button[data-token]");
      if (button) {
        queryIndex = Number(button.dataset.token);
        draw();
      }
    });
    slider.addEventListener("input", draw);
    mask.addEventListener("change", draw);
    draw();
  };
})();
