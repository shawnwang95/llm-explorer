(() => {
  "use strict";

  const t = (zh, en) => window.llmLocale.t(zh, en);

  // An illustrative five-token vocabulary, ordered by decreasing logit.
  const vocabulary = [
    { zh: "雨伞", en: "umbrella", logit: 3.2 },
    { zh: "外套", en: "coat", logit: 2.5 },
    { zh: "手机", en: "phone", logit: 1.6 },
    { zh: "地图", en: "map", logit: 1.1 },
    { zh: "画笔", en: "paintbrush", logit: 0.4 },
  ];

  function distribution(temperature, topK) {
    const maximum = vocabulary[0].logit;
    const weights = vocabulary.map(({ logit }) => Math.exp((logit - maximum) / temperature));
    const sum = (total, weight) => total + weight;
    const retainedTotal = weights.slice(0, topK).reduce(sum, 0);
    return {
      weights,
      retainedTotal,
      retainedMass: retainedTotal / weights.reduce(sum, 0),
      probabilities: weights.map((weight, index) => index < topK ? weight / retainedTotal : 0)
    };
  }

  function draw(probabilities, topK) {
    let target = Math.random();
    for (let i = 0; i < topK - 1; i++) {
      target -= probabilities[i];
      if (target < 0) return i;
    }
    return topK - 1;
  }

  window.labs.sampling = function (container, state) {
    container.innerHTML = `
      <div class="sampling-lab">
        <section class="sp-card sp-chart-card" aria-labelledby="sp-chart-title">
          <header class="sp-card-heading">
            <h2 id="sp-chart-title">${t("下一个词元的概率", "Next-token probabilities")}</h2>
            <span class="sp-sample-count" data-count></span>
          </header>
          <div class="sp-prompt">
            <span class="sp-prompt-label">${t("给定上文", "Prompt")}</span>
            <p>${t("雨停了，我收起了", "The rain stopped, so I put away my")}<span class="sp-completion" data-last></span></p>
          </div>
          <div class="sp-data">
            <div role="table" aria-label="${t("各词元的理论概率和实测频率", "Expected probability and observed frequency for each token")}">
              <div class="sp-data-header" role="row">
                <span role="columnheader">${t("候选词元", "Token")}</span><span class="sp-plot-heading" aria-hidden="true">${t("概率分布", "Distribution")}</span>
                <span role="columnheader">${t("理论概率", "Expected")}</span><span role="columnheader">${t("实测频率", "Observed")}</span>
              </div>
              <div role="rowgroup" data-rows></div>
            </div>
            <div class="sp-axis" aria-hidden="true">
              <div class="sp-axis-ticks"><span>0%</span><span>50%</span><span>100%</span></div>
            </div>
            <div class="sp-legend" aria-hidden="true">
              <span><i class="sp-legend-line"></i>${t("理论概率", "Expected")}</span><span><i class="sp-legend-dot"></i>${t("实测频率", "Observed")}</span>
            </div>
          </div>
          <div class="sp-actions">
            <button type="button" class="sp-primary" data-once><span aria-hidden="true">▶</span> ${t("采样 1 次", "Draw once")}</button>
            <button type="button" data-batch>${t("采样 100 次", "Draw 100")}</button>
            <button type="button" class="sp-clear" data-clear disabled>${t("清空记录", "Clear draws")}</button>
          </div>
          <p class="sp-screen-reader" data-announcement role="status"></p>
        </section>

        <aside class="sp-card sp-control-card" aria-labelledby="sp-control-title">
          <header class="sp-card-heading"><h2 id="sp-control-title">${t("采样参数", "Sampling parameters")}</h2></header>
          <div class="sp-settings">
            <div class="sp-setting">
              <label for="sp-temperature">${t('温度 <span lang="en">Temperature</span>', 'Temperature')}</label>
              <output for="sp-temperature" data-temperature>1.0</output>
              <input type="range" id="sp-temperature" min="0.1" max="2" value="1" step="0.1">
              <div class="sp-endpoints"><span>${t("0.1 · 更集中", "0.1 · More peaked")}</span><span>${t("2.0 · 更均匀", "2.0 · More uniform")}</span></div>
            </div>
            <div class="sp-setting">
              <label for="sp-top-k">${t('候选数 <span lang="en">Top-k</span>', 'Top-k')}</label>
              <output for="sp-top-k" data-k>5</output>
              <input type="range" id="sp-top-k" min="1" max="5" value="5" step="1">
              <div class="sp-endpoints"><span>${t("1 个词元", "1 token")}</span><span>${t("全部 5 个", "All 5 tokens")}</span></div>
            </div>
            <p class="sp-parameter-note">${t("调整参数会清空抽样记录，方便在同一分布下比较频率。", "Changing either setting clears the draws so each frequency describes a single distribution.")}</p>
          </div>
          <div class="sp-note">
            <h3>${t("观察与思考", "What to look for")}</h3>
            <p data-guidance></p>
          </div>
        </aside>
        <details class="sp-card sp-details" open>
          <summary>${t("从分数推导到采样频率", "From logits to observed frequencies")}</summary>
          <div class="sp-derivation" data-derivation></div>
        </details>
      </div>`;

    const find = (selector) => container.querySelector(selector);
    const temperatureInput = find("#sp-temperature");
    const topKInput = find("#sp-top-k");
    const names = vocabulary.map(({ zh, en }) => t(zh, en));
    const details = find(".sp-details");
    temperatureInput.value = state?.temperature ?? temperatureInput.defaultValue;
    topKInput.value = state?.topK ?? topKInput.defaultValue;
    details.open = state?.detailsOpen ?? details.open;
    // A record from an earlier version may contain settings without draw history.
    const counts = vocabulary.map((_, index) => state?.counts?.[index] ?? 0);
    let sampleCount = counts.reduce((sum, count) => sum + count, 0);
    let lastIndex = state?.lastIndex ?? null;
    let topK = Number(topKInput.value);
    let scores = distribution(Number(temperatureInput.value), topK);
    const locale = t("zh-CN", "en-US");
    const percentFormat = new Intl.NumberFormat(locale, { style: "percent", minimumFractionDigits: 1 });
    const formatCount = new Intl.NumberFormat(locale);

    find("[data-rows]").innerHTML = vocabulary.map(({ logit }, index) => `
      <div class="sp-row" role="row">
        <div class="sp-token" role="rowheader"><strong>${names[index]}</strong><small lang="en"><span data-symbol="z">logit</span> ${logit.toFixed(1)}</small></div>
        <div class="sp-track" aria-hidden="true"><i class="sp-bar"></i><i class="sp-marker" hidden></i></div>
        <span class="sp-prob" role="cell"></span><span class="sp-frac" role="cell"></span>
      </div>`).join("");
    const rows = Array.from(container.querySelectorAll(".sp-row"));

    function render() {
      const temperature = Number(temperatureInput.value);
      find("[data-temperature]").value = temperature.toFixed(1);
      find("[data-k]").value = String(topK);
      const total = formatCount.format(sampleCount);
      find("[data-count]").textContent = t(`已采样 ${total} 次`, `${total} ${sampleCount === 1 ? "draw" : "draws"}`);
      const last = find("[data-last]");
      last.textContent = lastIndex === null ? t("待采样", "Draw a token") : names[lastIndex];
      last.classList.toggle("sp-filled", lastIndex !== null);
      find("[data-clear]").disabled = sampleCount === 0;
      rows.forEach((row, index) => {
        const probability = scores.probabilities[index];
        const fraction = sampleCount ? counts[index] / sampleCount : 0;
        row.classList.toggle("sp-excluded", index >= topK);
        const marker = row.querySelector(".sp-marker");
        marker.hidden = !sampleCount || index >= topK;
        marker.style.left = (fraction * 100) + "%";
        row.querySelector(".sp-bar").style.width = (probability * 100) + "%";
        const theoretical = row.querySelector(".sp-prob");
        const empirical = row.querySelector(".sp-frac");
        theoretical.textContent = percentFormat.format(probability);
        theoretical.setAttribute("aria-label", t("理论概率 ", "Expected probability ") + percentFormat.format(probability));
        empirical.textContent = sampleCount ? percentFormat.format(fraction) : "—";
        empirical.setAttribute("aria-label", sampleCount
          ? t(`实测频率 ${percentFormat.format(fraction)}，出现 ${formatCount.format(counts[index])} 次`,
              `Observed frequency ${percentFormat.format(fraction)}, count ${formatCount.format(counts[index])}`)
          : t("尚无采样记录", "No draws yet"));
      });

      let guidance;
      if (topK === 1) {
        guidance = t("现在只保留「雨伞」。试着调高温度，再采样 100 次，看看还有没有其他词能出现。", "Only “umbrella” remains. Raise the temperature and draw 100 times. Can any other token appear?");
      } else if (temperature < 0.6) {
        guidance = t("低温放大了词元间的分数差距。试着把温度调回 1.0，观察「雨伞」让出了多少概率。", "A low temperature amplifies score differences. Return the temperature to 1.0 and see how much probability “umbrella” gives up.");
      } else if (topK < vocabulary.length) {
        guidance = t("被截断的词元抽不到。增大候选数，观察原先保留的词元如何与新加入的词元分享概率。", "Only retained tokens can be drawn. Increase top-k and see how probability shifts to the newly included tokens.");
      } else if (temperature > 1.4) {
        guidance = t("高温让候选词的概率更接近。连续采样几批，看看原本低分的「画笔」会出现多少次。", "A higher temperature evens out the probabilities. Draw a few batches and see how often “paintbrush,” the lowest-scoring token, appears.");
      } else {
        guidance = t("先采样 1 次，再连续采样几批。观察橙点与绿条末端的距离，看看样本增加时频率怎样变化。", "Draw once, then draw a few batches. As the sample grows, compare each orange dot with the end of its green bar.");
      }
      find("[data-guidance]").textContent = guidance;
      renderDerivation(temperature);
    }

    function renderDerivation(temperature) {
      const M = window.labMath;
      const {i, n, o, row, f, sub, display} = M;
      const variable = (name, index) => sub(i(name), i(index));
      const sum = (index, term) => row(`<munder>${o("∑")}${index}</munder>`, term);
      const exp = (power) => row('<mi mathvariant="normal">exp</mi>', o("("), power, o(")"));
      const inSet = row(i("j"), o("∈"), variable("S", "k"));
      const approx = (x) => Number(x.toPrecision(4)).toString();
      const mathPercent = (value) => row(n((value * 100).toFixed(1)), o("%"));
      const secondWeight = display(row(sub(i("w"), n(2)), o("="), exp(f(row(n(2.5), o("−"), n(3.2)), n(temperature))), o("≈"), n(approx(scores.weights[1]))));
      const normalized = display(row(sub(i("p"), n(1)), o("≈"), f(n(1), n(approx(scores.retainedTotal))), o("≈"), mathPercent(scores.probabilities[0])));
      const frequency = display(row(variable("r", "i"), o("="), f(variable("c", "i"), i("N"))));
      const observed = sampleCount
        ? display(row(sub(i("r"), n(1)), o("="), f(n(counts[0]), n(sampleCount)), o("≈"), mathPercent(counts[0] / sampleCount)))
        : "";
      const mass = percentFormat.format(scores.retainedMass);
      find("[data-derivation]").innerHTML = `
        <section><h3>${t("温度改变分数差距", "Temperature scales score gaps")}</h3>
          <p>${t("每个词元有一个示例分数 <span data-symbol='z'>zᵢ</span>（logit）。先减去最大分数 <span data-symbol='m'>m</span>，再除以正温度 <span data-symbol='T'>T</span>，并取指数，得到正权重 <span data-symbol='w'>wᵢ</span>。减去同一个 <span data-symbol='m'>m</span> 只会给所有权重乘上同一个因子，归一化时会抵消。", "Each token has an example score (logit) <span data-symbol='z'>zᵢ</span>. Subtract the largest score <span data-symbol='m'>m</span>, divide by the positive temperature <span data-symbol='T'>T</span>, then exponentiate to get a positive weight <span data-symbol='w'>wᵢ</span>. Subtracting <span data-symbol='m'>m</span> multiplies all weights by the same factor, which cancels when they are normalized.")}</p>
          ${display(row(variable("w","i"), o("="), exp(f(row(variable("z","i"), o("−"), i("m")), i("T")))))}
          <p>${t("「雨伞」的分数最高，为 3.2，所以它的权重始终是 1。「外套」的分数是 2.5。降低温度会让它的负分差变得更大，权重变得更小。", "“Umbrella” has the top logit, 3.2, so its weight is always 1. “Coat” scores 2.5. Lowering <span data-symbol='T'>T</span> makes its negative gap larger in magnitude and its weight smaller.")}</p>
          ${secondWeight}
        </section>
        <section><h3>${t("截断后重新归一化", "Renormalize the top-k tokens")}</h3>
          <p>${t("把每个权重除以全部权重之和，得到完整的 <span data-symbol='softmax'>softmax</span> 概率 <span data-symbol='q'>qᵢ</span>。取分数最高的 <span data-symbol='k'>k</span> 个词元组成集合 <span data-symbol='S'>Sₖ</span>。", "Dividing each weight by the sum of all five gives its full <span data-symbol='softmax'>softmax</span> probability <span data-symbol='q'>qᵢ</span>. Let <span data-symbol='S'>Sₖ</span> contain the <span data-symbol='k'>k</span> highest-scoring tokens.")}</p>
          ${display(row(variable("q","i"), o("="), f(variable("w","i"), sum(i("j"), variable("w","j")))))}
          <p>${t(`当前保留 ${topK} 个词元，覆盖原概率的 ${mass}。对保留词元，用其概率除以这部分总概率，使剩余概率加起来等于 1。被截断词元的概率变为 0。`, `The retained ${topK} cover ${mass} of the original probability mass. Divide each retained probability by that mass to make the remaining probabilities sum to 1. Excluded tokens receive zero.`)}</p>
          ${display(row(variable("p","i"), o("="), f(variable("q","i"), sum(inSet, variable("q","j"))), o("="), f(variable("w","i"), sum(inSet, variable("w","j")))))}
          <p>${t("「雨伞」的权重除以保留权重之和，就是图中的理论概率。", "For “umbrella,” divide its unit weight by the retained weight sum to get the probability on the chart.")}</p>
          ${normalized}
        </section>
        <section><h3>${t("与实际抽样比较", "Compare with actual draws")}</h3>
          <p>${t("每次都从同一个分布中独立抽取一个词元。<span data-symbol='N'>N</span> 是抽样总次数，<span data-symbol='c'>cᵢ</span> 是词元 <span data-symbol='i'>i</span> 出现的次数。两者之比 <span data-symbol='r'>rᵢ</span> 就是橙点的位置。", "Each draw independently samples the same distribution. <span data-symbol='N'>N</span> is the number of draws and <span data-symbol='c'>cᵢ</span> counts the appearances of token <span data-symbol='i'>i</span>. Their ratio <span data-symbol='r'>rᵢ</span> positions the orange dot.")}</p>
          ${frequency}
          <p>${sampleCount
            ? t(`当前「雨伞」出现 ${counts[0]} 次，共抽样 ${sampleCount} 次。次数较少时，观察到的频率可以与理论概率相差很大。`, `“Umbrella” appeared ${counts[0]} times in ${sampleCount} draws. With few draws, the observed frequency can differ substantially from the theoretical probability.`)
            : t("尚未抽样，<span data-symbol='N'>N</span> 为 0，频率未定义。点击「采样 100 次」可看到当前「雨伞」的次数与频率。", "There are no draws yet. At <span data-symbol='N'>N</span> = 0 the frequency is undefined. Select “Draw 100” to see the count and frequency for “umbrella.”")}</p>
          ${observed}
        </section>`;
    }

    function clearSamples() {
      counts.fill(0);
      sampleCount = 0;
      lastIndex = null;
    }

    function changeParameters() {
      topK = Number(topKInput.value);
      scores = distribution(Number(temperatureInput.value), topK);
      clearSamples();
      render();
      find("[data-announcement]").textContent = t("概率已更新，采样记录已清空。", "Probabilities updated and previous draws cleared.");
    }

    function sample(amount) {
      for (let i = 0; i < amount; i++) {
        lastIndex = draw(scores.probabilities, topK);
        counts[lastIndex]++;
      }
      sampleCount += amount;
      render();
      find("[data-announcement]").textContent =
        t(`累计采样 ${formatCount.format(sampleCount)} 次，最后抽到「${names[lastIndex]}」。`,
          `Total draws: ${formatCount.format(sampleCount)}. Last token: ${names[lastIndex]}.`);
    }

    const events = new AbortController();
    const listener = { signal: events.signal };
    temperatureInput.addEventListener("input", changeParameters, listener);
    topKInput.addEventListener("input", changeParameters, listener);
    find("[data-once]").addEventListener("click", () => sample(1), listener);
    find("[data-batch]").addEventListener("click", () => sample(100), listener);
    find("[data-clear]").addEventListener("click", () => {
      clearSamples();
      render();
      find("[data-announcement]").textContent = t("采样记录已清空。", "Draw history cleared.");
    }, listener);
    render();
    return {
      getState: () => ({ temperature: Number(temperatureInput.value), topK, counts: counts.slice(), lastIndex, detailsOpen: details.open }),
      dispose: () => events.abort()
    };
  };
})();
