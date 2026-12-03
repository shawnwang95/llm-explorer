(() => {
  "use strict";

  const center = 164, scale = 34, baseline = 70;
  const horizontal = z => center + z * scale;
  const vertical = z => baseline - 60 * Math.exp(-0.5 * z * z);
  const curve = Array.from({length: 181}, (_, index) => {
    const z = (index - 90) / 20;
    return (index ? "L" : "M") + horizontal(z).toFixed(2) + " " + vertical(z).toFixed(2);
  }).join(" ");

  window.renderGeluCDF = function (panel, x, probability) {
    const {t} = window.llmLocale;
    if (!panel.firstElementChild) {
      panel.innerHTML = `
        <h4 data-math-text>${t("怎样读 Φ(x)？", "How do you read Φ(x)?")}</h4>
        <p data-math-text>${t(
          "想象从均值为 0、标准差为 1 的正态分布中随机抽一个数 Z。钟形曲线下的总面积是 1。竖线 x 左边的面积 Φ(x)，就是抽到 Z ≤ x 的概率。曲线左右对称，所以 Φ(0) = 0.5。",
          "Draw a number Z from a normal distribution with mean 0 and standard deviation 1. The total area under the bell curve is 1. The shaded area to the left of x, called Φ(x), is the probability of drawing Z ≤ x. By symmetry, Φ(0) = 0.5."
        )}</p>
        <figure><svg viewBox="0 0 328 91" role="img">
          <defs><clipPath id="ac-cdf-left"><rect data-cdf-clip x="0" y="0" height="${baseline}"/></clipPath></defs>
          <path class="ac-cdf-area" clip-path="url(#ac-cdf-left)" d="${curve} V ${baseline} H ${horizontal(-4.5)} Z"/>
          <path class="ac-cdf-axis" d="M 7 ${baseline} H 321"/>
          ${[-4,-2,0,2,4].map(z => `<path class="ac-cdf-axis" d="M ${horizontal(z)} ${baseline} v 3"/><text x="${horizontal(z)}" y="87">${String(z).replace("-", "−")}</text>`).join("")}
          <path class="ac-cdf-curve" d="${curve}"/>
          <path class="ac-cdf-cut" data-cdf-cut/>
          <circle data-cdf-point r="3"/>
        </svg><figcaption data-math-text></figcaption></figure>`;
    }
    const cut = horizontal(x), point = vertical(x);
    panel.querySelector("[data-cdf-clip]").setAttribute("width", cut);
    panel.querySelector("[data-cdf-cut]").setAttribute("d", `M ${cut} 6 V ${baseline}`);
    const dot = panel.querySelector("[data-cdf-point]");
    dot.setAttribute("cx", cut);
    dot.setAttribute("cy", point);
    const value = String(x).replace("-", "−");
    const relation = x === 0 ? "=" : "≈";
    const label = `Φ(${value}) ${relation} ${probability.toFixed(4)}`;
    const percent = (100 * probability).toFixed(2) + "%";
    panel.querySelector("figcaption").textContent = t(
      `${label}，左侧面积占 ${percent}。`, `${label}. The shaded area is ${percent} of the total.`
    );
    panel.querySelector("svg").setAttribute("aria-label", t(
      `标准正态分布：x = ${value} 左侧的阴影占总面积的 ${percent}。`,
      `Standard normal distribution with ${percent} of its area shaded to the left of x = ${value}.`
    ));
  };
})();
