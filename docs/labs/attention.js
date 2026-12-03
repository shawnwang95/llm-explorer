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
    const dots = tokens.map(({key}) => query[0] * key[0] + query[1] * key[1]);
    const scaled = dots.map(dot => dot / (Math.sqrt(query.length) * temperature));
    const scores = scaled.map((value, i) => causal && i > queryIndex ? -Infinity : value);
    const peak = Math.max(...scores);
    const exponentials = scores.map(score => Math.exp(score - peak));
    const total = exponentials.reduce((sum, value) => sum + value, 0);
    return {dots, scaled, scores, peak, exponentials, total, weights: exponentials.map(value => value / total)};
  }

  function attentionDerivation(t, queryIndex, keyIndex, temperature, causal, result) {
    const {display, i, n, o, row, sub, sup, f, root} = window.labMath;
    const {dots, scaled, scores, peak, exponentials, total, weights} = result;
    const idx = i("i"), j = i("j"), r = i("r"), l = i("ℓ");
    const dk = '<msub data-symbol="dₖ"><mi>d</mi><mi>k</mi></msub>';
    const eq = o("="), near = o("≈"), dot = o("·"), minus = o("−"), plus = o("+");
    const ij = row(idx, j), il = row(idx, l);
    const sym = (name, index) => sub(i(name), index);
    const sum = (index, limit) => '<munderover><mo>∑</mo>' + row(index, eq, n(1)) + limit + '</munderover>';
    const par = content => row(o("("), content, o(")"));
    const num = x => n(String(Number(x.toFixed(4))).replace("-", "−"));
    const factor = x => x < 0 ? par(num(x)) : num(x);
    const ePower = content => sup(i("e"), content);
    const line = (...parts) => '<div class="att-math-line">' + display(row(...parts)) + "</div>";
    const step = (title, text, ...math) => {
      // The two variables mentioned by name here are N and T. The English
      // article “a” in this prose is unrelated to the raw score a in the math.
      const prose = text.replace(/\b[NT]\b/g, name => `<span data-symbol="${name}">${name}</span>`);
      return '<li><h4>' + title + '</h4><p>' + prose + '</p>' + math.join("") + '</li>';
    };
    const q = tokens[queryIndex].query, key = tokens[keyIndex].key;
    const zij = sym("z", ij), sij = sym("s", ij), uij = sym("u", ij), mi = sym("m", idx);
    const alpha = sym("α", ij), D = sym("D", idx);
    const negativeInfinity = row(minus, i("∞"));
    const isMasked = !Number.isFinite(scores[keyIndex]);
    const scaledDot = f(sym("a", ij), row(root(dk), i("T")));
    const piecewise = row(o("{"), '<mtable columnalign="left left"><mtr><mtd>' + zij + '</mtd><mtd>' + row(j, o("≤"), idx) +
      '</mtd></mtr><mtr><mtd>' + negativeInfinity + '</mtd><mtd>' + row(j, o(">"), idx) + '</mtd></mtr></mtable>');
    const maskedScore = isMasked ? negativeInfinity : num(scores[keyIndex]);
    return [
      step(t("匹配查询和键", "Match a query to a key"),
        t(`查询来自第 ${queryIndex + 1} 个词元「${tokens[queryIndex].word}」，键来自第 ${keyIndex + 1} 个词元「${tokens[keyIndex].word}」。将同坐标的分量相乘，再沿键维度求和。`,
          `Use the query at position ${queryIndex + 1} (“${tokens[queryIndex].word}”) and the key at position ${keyIndex + 1} (“${tokens[keyIndex].word}”). Multiply matching coordinates and add across the key dimension.`),
        line(sym("a", ij), eq, sum(r, dk), '<msub data-symbol="qᵢᵣ">' + i("q") + row(idx, r) + '</msub>',
          '<msub data-symbol="kⱼᵣ">' + i("k") + row(j, r) + '</msub>'),
        line(sym("a", ij), eq, num(q[0]), dot, factor(key[0]), plus, factor(q[1]), dot, factor(key[1]), eq, num(dots[keyIndex]))),
      step(t("缩放分数", "Scale the score"),
        t("若各个乘积独立、方差均为 1，点积的方差随键维度增长。除以维度的平方根后，典型分数的尺度保持稳定。温度 T 越小，分数之间的差距越大。",
          "If the coordinate products are independent and each has variance one, the dot product’s variance grows with the key dimension. Dividing by its square root keeps typical scores on a stable scale. A smaller temperature T increases the gaps between scores."),
        line(zij, eq, scaledDot),
        line(zij, eq, f(num(dots[keyIndex]), row(root(n(2)), dot, num(temperature))), near, num(scaled[keyIndex]))),
      step(t("屏蔽未来位置", "Mask future positions"),
        causal ? t(isMasked ? "当前键在查询之后。因果掩码把它的分数设为负无穷，所以它的指数权重为零。" : "当前键位于查询或其前面，因果掩码保留这个分数。其余未来位置被设为负无穷。",
          isMasked ? "This key is later than the query. The causal mask sets its score to negative infinity, so its exponential weight is zero." : "This key is at or before the query, so the causal mask keeps its score. Later positions get negative infinity.") :
          t("掩码已关闭，每个位置都保留缩放后的分数。", "With the mask off, every position keeps its scaled score."),
        line(sij, eq, causal ? piecewise : zij),
        line(sij, isMasked ? eq : near, maskedScore)),
      step(t("先减最大值，再取指数", "Shift by the maximum, then exponentiate"),
        t("在这一行中找最大的可见分数。把分子和分母都乘以它的负指数，商保持不变。这样所有指数都不大于 1，能避免直接计算大指数时溢出。",
          "Find the largest visible score in this row. Multiplying both numerator and denominator by the same exponential with a negative exponent leaves the ratio unchanged. Each shifted exponential is at most one, avoiding overflow."),
        line(mi, eq, sub(o("max"), l), sym("s", il), near, num(peak)),
        line(f(ePower(sij), row(sum(l, i("N")), ePower(sym("s", il)))), eq,
          f(ePower(row(sij, minus, mi)), row(sum(l, i("N")), ePower(row(sym("s", il), minus, mi))))),
        line(uij, eq, ePower(row(sij, minus, mi)), near, num(exponentials[keyIndex]))),
      step(t("除以所有键的权重之和", "Normalize over all keys"),
        t("把 N 个位置的指数相加，包括被屏蔽位置的零。每一项除以同一个分母，就得到图上的注意力权重。这一行的权重之和为 1。",
          "Sum the exponentials across all N positions, including zeros at masked keys. Dividing each by that shared sum gives the attention weights in the chart. The weights in this row sum to one."),
        line(D, eq, sum(l, i("N")), sym("u", il), near, num(total)),
        line(alpha, eq, f(uij, D), near, f(num(exponentials[keyIndex]), num(total)), near, num(weights[keyIndex])),
        line(sum(j, i("N")), alpha, eq, f(D, D), eq, n(1)))
    ].join("");
  }

  const plotIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" aria-hidden="true"><path d="M4 18h16M6 15c0-11 12-11 12 0M10 15c0-6 8-6 8 0"/><circle cx="6" cy="18" r="1"/><circle cx="18" cy="18" r="1"/></svg>';
  const controlsIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" aria-hidden="true"><path d="M4 7h4m4 0h8M4 17h10m4 0h2"/><circle cx="10" cy="7" r="2"/><circle cx="16" cy="17" r="2"/></svg>';
  const percent = value => (value * 100).toFixed(1) + "%";
  const vector = values => "[" + values.map(value => value.toFixed(1)).join(", ") + "]";

  window.labs.attention = function renderAttention(container, state) {
    const t = (zh, en) => window.llmLocale.t(zh, en);
    const M = window.labMath;
    const qr = '<msub data-symbol="qᵢ"><mi>q</mi><mi>i</mi></msub>';
    const kr = '<msub data-symbol="kⱼ"><mi>k</mi><mi>j</mi></msub>';
    const scaledDot = M.f(M.row(qr, M.o("·"), kr), M.row(M.root(M.n(2)), M.i("T")));
    const indexedScore = name => M.sub(M.i(name), M.row(M.i("i"), M.i("j")));
    container.innerHTML = `
      <div class="att-lab">
        <section class="att-card att-main" aria-label="${t("自注意力可视化", "Self-attention visualization")}">
          <div class="att-card-header">
            <h2>${plotIcon}${t("注意力连线", "Attention links")}</h2><span class="att-query-tag"></span>
          </div>
          <div class="att-plot">
            <div class="att-legend"><span><i></i>${t("注意力权重", "Attention weight")}</span><span><i></i>${t("当前查询", "Query token")}</span><span class="att-plot-help">${t("点选词元切换查询", "Select a token to change the query")}</span></div>
            <div class="att-plot-inner">
              <svg class="att-arcs" viewBox="0 0 600 137" preserveAspectRatio="none" aria-hidden="true"></svg>
              <div class="att-tokens" role="group" aria-label="${t("选择查询词元", "Select a query token")}"></div>
            </div>
          </div>
          <div class="att-distribution">
            <div class="att-dist-title"><h3>${t("权重分布", "Weight distribution")}</h3><span data-math-text>Σ α = 1</span></div>
            <div class="att-bars"></div>
          </div>
          <details class="att-derivation"><summary>${t("逐步推导注意力权重", "Derive the attention weights step by step")}</summary>
            <div class="att-details-body"><label class="att-inspect-key">${t("跟算哪个键？", "Which key should we trace?")}
                <select class="att-key-choice">${tokens.map(({word}, j) => `<option value="${j}">${j + 1} · ${word}</option>`).join("")}</select></label>
                <ol class="att-proof"></ol><p class="att-vector" data-math-text></p>
              <div class="att-table-scroll"><table>
                <caption>${t("当前查询与各个键的匹配结果", "Scores for the current query and each key")}</caption>
                <thead><tr><th scope="col">${t("词元", "Token")}</th><th scope="col" data-math-text>${t("键向量 k", "Key vector k")}</th><th scope="col" data-math-text>q · k</th><th scope="col">${t("掩码后分数", "Masked score")}</th><th scope="col">${t("平移后的指数", "Shifted exp.")}</th><th scope="col"><span data-symbol="α">α</span></th></tr></thead>
                <tbody></tbody>
              </table></div>
            </div>
          </details>
        </section>
        <section class="att-card att-controls" aria-label="${t("注意力实验参数", "Attention controls")}">
          <div class="att-card-header"><h2>${controlsIcon}${t("实验参数", "Experiment controls")}</h2></div>
          <div class="att-control-body">
            <div class="att-temperature">
              <div class="att-label-row"><label for="att-temperature-input">${t("温度", "Temperature")} <code data-symbol="T">T</code></label><output for="att-temperature-input">1.0</output></div>
              <input id="att-temperature-input" type="range" min="0.2" max="2.0" value="1" step="0.1">
              <div class="att-range-ends"><span>${t("0.2 · 集中", "0.2 \u00b7 Focused")}</span><span>${t("2.0 · 平缓", "2.0 \u00b7 Flatter")}</span></div>
            </div>
            <div class="att-mask">
              <label class="att-switch-row"><span>${t("因果掩码", "Causal mask")}</span><span class="att-switch"><input type="checkbox" role="switch" checked><i aria-hidden="true"></i></span></label>
              <p class="att-mask-copy"></p>
            </div>
            <div class="att-formula"><h3>${t("权重怎么算？", "How are weights calculated?")}</h3>
              <div class="att-equation">
                ${M.display(M.row(indexedScore("z"), M.o("="), scaledDot))}
                ${M.display(M.row(indexedScore("α"), M.o("="), M.sub(M.i("softmax"), M.i("j")), M.o("("), indexedScore("s"), M.o(")")))}
              </div>
              <p data-math-text>${t("查询和键都是二维向量。对缩放分数 z 应用掩码得到 s，然后在同一行的键之间做 softmax。", "The query and keys have two dimensions. Apply the mask to the scaled score z to get s, then take softmax across keys in the same row.")}</p>
            </div>
            <div class="att-insight"><h3>${t("观察结果", "What to notice")}</h3><p aria-live="polite" aria-atomic="true"></p></div>
          </div>
        </section>
      </div>`;
    const root = container.querySelector(".att-lab");
    const mask = root.querySelector('[role="switch"]');
    const slider = root.querySelector('input[type="range"]');
    const derivation = root.querySelector(".att-derivation");
    let queryIndex = state?.queryIndex ?? 4;
    const keyChoice = root.querySelector(".att-key-choice");
    keyChoice.value = String(state?.keyIndex ?? 4);
    mask.checked = state?.causal ?? true;
    slider.value = state?.temperature ?? 1;
    derivation.open = state?.expanded ?? false;
    const tokenGroup = root.querySelector(".att-tokens");
    tokenGroup.innerHTML = tokens.map(({word}, i) => `
      <button type="button" class="att-token" aria-label="${t(`选择第 ${i + 1} 个词元 ${word} 作为查询`, `Select token ${i + 1}, ${word}, as query`)}" data-token="${i}"><span>${word}</span><small>${i + 1}</small></button>`
    ).join("");

    function draw() {
      const temperature = Number(slider.value);
      const result = attentionFor(queryIndex, temperature, mask.checked);
      const {scores, weights, dots, exponentials} = result;
      const q = tokens[queryIndex];
      const peakWeight = Math.max(...weights);
      const peakIndex = weights.indexOf(peakWeight);
      const center = index => 50 + 100 * index;
      const queryX = center(queryIndex);
      const y = 131;
      const visible = tokens.filter((token, i) => Number.isFinite(scores[i])).length;
      root.querySelector(".att-query-tag").innerHTML = '<span data-symbol="Q">Q</span> = ' + q.word;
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
          <b>${Number.isFinite(scores[i]) ? percent(weights[i]) : t("屏蔽", "Masked")}</b>
          <div class="att-track"><i style="width:${weights[i] * 100}%"></i></div>
        </div>`).join("");
      root.querySelector(".att-proof").innerHTML = attentionDerivation(t, queryIndex, Number(keyChoice.value), temperature, mask.checked, result);
      root.querySelector(".att-vector").textContent = t(
        `查询向量 q = ${vector(q.query)}。下表列出每一个键的计算结果。`,
        `Query vector q = ${vector(q.query)}. The table shows the same calculation for each key.`
      );
      root.querySelector("tbody").innerHTML = tokens.map(({word, key}, i) =>
        `<tr><th scope="row">${word}</th><td>${vector(key)}</td><td>${dots[i].toFixed(2)}</td><td>${Number.isFinite(scores[i]) ? scores[i].toFixed(2) : "−∞"}</td><td>${exponentials[i].toFixed(4)}</td><td>${percent(weights[i])}</td></tr>`
      ).join("");
      root.querySelector(".att-mask-copy").textContent = mask.checked ?
        t(`查询只能看自己和前面的词元，在 ${tokens.length} 个位置中可见 ${visible} 个。`,
          `The query can attend to itself and earlier tokens. It can see ${visible} of ${tokens.length} positions.`) :
        t(`查询可以查看全部 ${tokens.length} 个位置，包括后面的词元。`,
          `The query can attend to all ${tokens.length} positions, including later tokens.`);
      const observation = visible === 1 ?
        t(`「${q.word}」只看得到自己，因此自己的权重始终是 100%。`,
          `“${q.word}” can see only itself, so its own weight stays at 100%.`) :
        t(`「${q.word}」给「${tokens[peakIndex].word}」的权重最高，占 ${percent(peakWeight)}。`,
          `“${q.word}” gives its highest attention weight to “${tokens[peakIndex].word}” (${percent(peakWeight)}).`);
      root.querySelector(".att-insight p").textContent = observation;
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
    keyChoice.addEventListener("change", draw);
    draw();
    return {
      getState: () => ({queryIndex, keyIndex: Number(keyChoice.value), temperature: Number(slider.value), causal: mask.checked, expanded: derivation.open})
    };
  };
})();
