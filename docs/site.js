(() => {
  "use strict";
  const locale = window.llmLocale;
  const {t} = locale;
  const chapters = [
    {
      key: "network", file: "index.html",
      name: ["前向与反向传播", "Network"],
      subject: ["前向与反向传播", "Forward and backward propagation"],
      title: ["拆解一次前向与反向传播", "Forward and backward through a neural network"],
      subtitle: ["从一个 2 × 2 输入矩阵出发，先算出预测和损失，再反向求出每个参数的梯度。", "Start with a 2 × 2 input matrix, compute the predictions and loss, then work backward to find each parameter’s gradient."],
      exercise: ["把 X 的第一行看作一个样本。先手算它在隐藏层的第一个值，再翻到反向传播，看 ReLU 如何影响回传的梯度。", "Treat the first row of X as one example. Work out its first hidden activation by hand, then follow the gradient back through ReLU."],
      reading: ["《动手学深度学习》· 前向与反向传播", "Dive into Deep Learning · Forward and backward propagation"],
      source: "https://d2l.ai/chapter_multilayer-perceptrons/backprop.html"
    },
    {
      key: "activations",
      file: "activations.html",
      name: ["激活函数", "Activations"],
      subject: ["激活函数与门控", "Activation functions and gating"],
      title: ["一个激活函数怎样改变信号？", "What does an activation do?"],
      subtitle: ["固定输入，比较不同函数的输出、斜率，以及进入门控层后信号如何变化。", "Compare outputs and slopes at the same input, then see how a gate changes the signal."],
      exercise: ["先在负半轴比较 ReLU 和 SiLU 的斜率，再选择 SwiGLU，改变输入，观察两条支路怎样共同影响输出。", "Compare the slopes of ReLU and SiLU for a negative input. Then select SwiGLU and vary the input to see how both branches affect the output."],
      reading: ["CS336 · 作业 1", "CS336 · Assignment 1"],
      source: "https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf"
    },
    {
      key: "gradient", file: "gradient.html",
      name: ["梯度下降", "Gradient descent"],
      subject: ["梯度下降", "Gradient descent"],
      title: ["梯度怎样改变下一步的位置？", "Where does a gradient step take you?"],
      subtitle: ["改变学习率，在一条二次损失曲线上观察收敛、振荡和发散。", "Adjust the learning rate to see a weight converge, oscillate, or diverge on a quadratic loss curve."],
      exercise: ["分别试试小于 1、等于 2 和大于 2 的学习率，比较每一次参数更新后的损失。", "Try learning rates below 1, equal to 2, and above 2. Compare the loss after each update."],
      reading: ["《动手学深度学习》· 梯度下降", "Dive into Deep Learning · Gradient descent"],
      source: "https://d2l.ai/chapter_optimization/gd.html"
    },
    {
      key: "optimizers",
      file: "optimizers.html",
      name: ["优化器", "Optimizers"],
      subject: ["优化器", "Optimizers"],
      title: ["同一个梯度，不同优化器怎样迈步？", "How do optimizers turn gradients into updates?"],
      subtitle: ["从 SGD 到 AdamW，逐步对比每种方法记住了哪些数，以及这些数如何改变下一步。", "Follow SGD through AdamW and compare what each method remembers and how that changes the next update."],
      exercise: ["在同一个梯度序列上比较 SGD 和 Adam，再观察 AdamW 如何单独施加权重衰减。", "Compare SGD and Adam on the same gradient sequence. Then inspect the separate weight-decay term in AdamW."],
      reading: ["CS336 · 作业 1", "CS336 · Assignment 1"],
      source: "https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf"
    },
    {
      key: "tokenizer",
      file: "tokenizer.html",
      name: ["分词器", "Tokenizers"],
      subject: ["分词与字节级 BPE", "Tokenizers and byte-level BPE"],
      title: ["文本怎样变成词元 ID？", "How does text become token IDs?"],
      subtitle: ["从词、字符和 UTF-8 字节出发，亲手训练一个字节级 BPE，再用学到的规则编码新文本。", "Start with words, characters and UTF-8 bytes. Train byte-level BPE one merge at a time, then encode new text with its learned rules."],
      exercise: ["先预测下一轮会合并哪对字节，再在新文本里寻找这条已学到的规则。", "Predict which pair will merge next. Then find that learned merge in a new input."],
      reading: ["CS336 · 作业 1", "CS336 · Assignment 1"],
      source: "https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf"
    },
    {
      key: "attention", file: "attention.html",
      name: ["注意力机制", "Attention"],
      subject: ["注意力机制", "Self-attention"],
      title: ["一个词会关注哪些词？", "Which tokens does a word attend to?"],
      subtitle: ["选择一个查询词元，观察它如何把注意力分给上下文里的各个词元。", "Select a query token to see how it distributes attention across the sequence."],
      exercise: ["选中一个词元，先预测关闭因果掩码后哪些连线会出现，再用权重表检查。", "Select a token. Predict which connections will appear when you turn off the causal mask, then check the weights."],
      reading: ["Attention Is All You Need · §3.2", "Attention Is All You Need · §3.2"],
      source: "https://arxiv.org/abs/1706.03762"
    },
    {
      key: "sampling", file: "sampling.html",
      name: ["词元采样", "Sampling"],
      subject: ["词元采样", "Token sampling"],
      title: ["下一个词元是怎样抽出来的？", "How is the next token sampled?"],
      subtitle: ["调整温度和候选词数量，比较理论概率与多次抽样得到的频率。", "Adjust temperature and top-k, then compare predicted probabilities with frequencies from repeated draws."],
      exercise: ["固定 top-k，降低温度，先预测概率最大的词会出现多少次，再抽样 100 次验证。", "Keep top-k fixed and lower the temperature. Predict how often the most likely token will appear, then draw 100 samples and compare."],
      reading: ["Transformers · Generation strategies", "Transformers · Generation strategies"],
      source: "https://huggingface.co/docs/transformers/main/en/generation_strategies"
    }
  ];

  const current = chapters.find(chapter => chapter.key === document.body.dataset.lab);
  const app = document.getElementById("app");
  let controller;

  function render(state) {
    const guideTitle = t("学习指南", "Study guide");
    const link = (file) => "./" + file + "?lang=" + locale.lang;
    const langButton = (code) => {
      const [label, name] = code === "en" ? ["EN", "English"] : ["中文", "中文"];
      return `<button type="button" data-lang="${code}" lang="${code}" aria-label="${name}" aria-pressed="${locale.lang === code}">${label}</button>`;
    };

    document.title = t(...current.subject) + " · LLM Explorer";
    document.querySelector('meta[name="description"]').content = t(...current.subtitle);
    app.innerHTML = `
      <a class="shell-skip" href="#lesson">${t("跳到当前实验", "Skip to experiment")}</a>
      <header class="topbar"><div class="wrap topbar-inner">
        <a class="brand" href="${link("index.html")}" lang="en">LLM Explorer</a>
        <nav class="chapter-nav" id="experiments" aria-label="${t("选择实验", "Experiments")}">
          ${chapters.map(c => `<a class="chapter" href="${link(c.file)}#experiments" ${c === current ? 'aria-current="page"' : ''}>${t(...c.name)}</a>`).join("")}
        </nav>
        <div class="header-tools">
          <button class="guide-open" type="button" id="guide-open" aria-haspopup="dialog">${guideTitle}</button>
          <div class="language-switch" role="group" aria-label="${t("界面语言", "Interface language")}">
            ${langButton(locale.lang === "en" ? "zh" : "en")}<span aria-hidden="true">/</span>${langButton(locale.lang)}
          </div>
        </div>
      </div></header>
      <main class="site-main wrap" id="lesson" tabindex="-1" aria-labelledby="lesson-title">
        <div class="lesson-heading"><h1 id="lesson-title">${t(...current.title)}</h1><p>${t(...current.subtitle)}</p>
          <p class="symbol-hint">${t("悬停或点按变量可查看含义。键盘可用 Tab 和左右方向键。", "Hover or tap a variable for its meaning. Use Tab and the arrow keys with a keyboard.")}</p></div>
        <div id="lab"></div>
      </main>
      <dialog class="guide" aria-labelledby="guide-title">
        <div class="guide-head"><h2 id="guide-title">${guideTitle}</h2><button type="button" aria-label="${t("关闭学习指南", "Close study guide")}">${t("关闭", "Close")}</button></div>
        <ul class="guide-list">${chapters.map(c => `<li><h3>${t(...c.subject)}</h3><p>${t(...c.exercise)}</p><a href="${c.source}" target="_blank" rel="noopener noreferrer">${t(...c.reading)}</a></li>`).join("")}</ul>
      </dialog>`;

    const guide = app.querySelector(".guide");
    app.querySelector("#guide-open").addEventListener("click", () => guide.showModal());
    guide.querySelector("button").addEventListener("click", () => guide.close());
    guide.addEventListener("click", event => {
      if (event.target !== guide) return;
      const rect = guide.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) guide.close();
    });

    controller = window.labs[current.key](app.querySelector("#lab"), state);
  }

  app.addEventListener("click", (event) => {
    const button = event.target.closest("[data-lang]");
    if (!button) return;
    const selected = button.dataset.lang;
    if (locale.lang === selected) {
      locale.setLanguage(selected);
      return;
    }
    const previousScroll = window.scrollY;
    const state = controller?.getState?.();
    if (typeof controller === "function") controller();
    else controller?.dispose?.();
    locale.setLanguage(selected);
    render(state);
    app.querySelector('.language-switch button[aria-pressed="false"]').focus({preventScroll: true});
    window.scrollTo(0, previousScroll);
  });

  // Session storage is scoped to this browser tab. Revisiting an experiment
  // restores its own state, including a batch edited before a refresh.
  const progressKey = 'llm-explorer.progress.v1.' + current.key;
  function saveProgress() {
    if (!controller?.getState) return;
    try {
      sessionStorage.setItem(progressKey, JSON.stringify(controller.getState()));
    } catch { /* The experiment also works with browser storage disabled. */ }
  }
  let saved;
  try {
    saved = JSON.parse(sessionStorage.getItem(progressKey));
  } catch { /* A first visit or an invalid record starts with the defaults. */ }
  if (saved && typeof saved === 'object') {
    try { render(saved); }
    catch { render(); }
  } else {
    render();
  }
  window.addEventListener('pagehide', saveProgress);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') saveProgress();
  });
})();
