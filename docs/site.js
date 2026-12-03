(() => {
  const icon = (content) => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + content + '</svg>';
  const icons = {
    network: icon('<path d="m6 7 11 5-11 5m0-10v10"/><circle cx="5" cy="6.5" r="2.35" fill="currentColor"/><circle cx="5" cy="17.5" r="2.35" fill="currentColor"/><circle cx="18.4" cy="12" r="2.5" fill="currentColor"/>'),
    attention: icon('<path d="M3 16.5c0-13 18-13 18 0M9 16.5c0-7 12-7 12 0"/><path d="M3 19h1m5 0h1m5 0h1m4 0h1" stroke-width="2.5"/>'),
    sampling: icon('<path d="M4 20h16M6 16v-3m6 3V5m6 11V9" stroke-width="2.5"/>'),
    gradient: icon('<path d="M3.5 5.5c2 0 3.5 12 9.5 12 3.4 0 5.4-4.1 7.3-9.7"/><circle cx="7.1" cy="11.5" r="1.8" fill="currentColor"/>'),
    grid: icon('<rect x="3.5" y="3.5" width="6.4" height="6.4" rx=".8"/><rect x="14" y="3.5" width="6.4" height="6.4" rx=".8"/><rect x="3.5" y="14" width="6.4" height="6.4" rx=".8"/><rect x="14" y="14" width="6.4" height="6.4" rx=".8"/>'),
    book: icon('<path d="M12 6.5C9 4.5 6 4.5 2.8 5.2v13.5c3.2-.8 6.3-.7 9.2 1.3 2.9-2 6-2.1 9.2-1.3V5.2C18 4.5 15 4.5 12 6.5Zm0 0V20"/>'),
    close: icon('<path d="m6 6 12 12M18 6 6 18"/>')
  };
  const chapters = [
    {key: 'network', file: 'index.html', name: '前向与反向传播', en: 'Forward & backward', title: '拆解一次前向与反向传播', subtitle: '从一个 2 × 2 输入矩阵出发，先算出预测和损失，再反向求出每个参数的梯度。',
      exercise: '把 X 的第一行看作一个样本。先手算它在隐藏层的第一个值，再翻到反向传播，看 ReLU 如何影响回传的梯度。',
      source: 'https://d2l.ai/chapter_multilayer-perceptrons/backprop.html', reading: '《动手学深度学习》· 前向与反向传播'},
    {key: 'attention', file: 'attention.html', name: '注意力机制', en: 'Self-attention', title: '一个词会关注哪些词？', subtitle: '选择一个查询词元，观察它如何把注意力分给上下文里的各个词元。',
      exercise: '选中一个词元，先预测关闭因果掩码后哪些连线会出现，再用权重表检查。',
      source: 'https://arxiv.org/abs/1706.03762', reading: 'Attention Is All You Need · §3.2'},
    {key: 'sampling', file: 'sampling.html', name: '词元采样', en: 'Token sampling', title: '下一个词元是怎样抽出来的？', subtitle: '调整温度和候选词数量，比较理论概率与多次抽样得到的频率。',
      exercise: '固定 top-k，降低温度，先预测概率最大的词会出现多少次，再抽样 100 次验证。',
      source: 'https://huggingface.co/docs/transformers/main/en/generation_strategies', reading: 'Transformers · Generation strategies'},
    {key: 'gradient', file: 'gradient.html', name: '梯度下降', en: 'Gradient descent', title: '梯度怎样改变下一步的位置？', subtitle: '改变学习率，在一条二次损失曲线上观察收敛、振荡和发散。',
      exercise: '分别试试小于 1、等于 2 和大于 2 的学习率，比较每一次参数更新后的损失。',
      source: 'https://d2l.ai/chapter_optimization/gd.html', reading: '《动手学深度学习》· 梯度下降'}
  ];
  const current = chapters.find(item => item.key === document.body.dataset.lab);
  const heading = document.getElementById('app');
  heading.innerHTML = `
    <a class="shell-skip" href="#lesson">跳到当前实验</a>
    <header class="topbar"><div class="wrap topbar-inner">
      <a class="brand" href="./index.html"><img src="./brand.svg" width="33" height="33" alt="">LLM Explorer</a>
      <nav class="shell-links" aria-label="主导航">
        <a class="top-labs" href="#experiments">${icons.grid}实验室</a>
        <button type="button" id="guide-open">${icons.book}学习指南</button>
      </nav></div></header>
    <main class="site-main wrap">
      <section class="hero" aria-labelledby="site-title">
        <div class="hero-copy"><div class="hero-domain" lang="en">LLM × ML</div>
          <h1 id="site-title">模型学习实验室</h1>
          <p>调整一个参数，推演一步计算。<br>从矩阵、概率和梯度出发，理解语言模型。</p></div>
        <svg class="hero-chart" viewBox="0 0 500 220" role="img" aria-label="二元损失曲面，橙色点表示梯度下降的轨迹"></svg>
      </section>
      <nav class="chapter-nav" id="experiments" aria-label="选择实验">
      ${chapters.map(c => `<a class="chapter" href="./${c.file}#experiments" ${c === current ? 'aria-current="page"' : ''}>
        <span class="chapter-icon">${icons[c.key]}</span><span><span class="chapter-name">${c.name}</span><span class="chapter-en" lang="en">${c.en}</span></span></a>`).join('')}
      </nav>
      <section id="lesson" aria-labelledby="lesson-title"><div class="lesson-heading"><h2 id="lesson-title">${current.title}</h2><p>${current.subtitle}</p></div>
        <div id="lab"></div>
      </section>
    </main>
    <dialog class="guide" aria-labelledby="guide-title"><div class="guide-head"><h2 id="guide-title">学习指南</h2><button type="button" aria-label="关闭学习指南">${icons.close}</button></div>
      <ul class="guide-list">${chapters.map(c => `<li><h3>${c.name}</h3><p>${c.exercise}</p><a href="${c.source}" target="_blank" rel="noopener noreferrer">${c.reading}</a></li>`).join('')}</ul></dialog>`;
  drawLossSurface(document.querySelector('.hero-chart'));
  const guide = document.querySelector('.guide');
  document.getElementById('guide-open').addEventListener('click', () => guide.showModal());
  guide.querySelector('button').addEventListener('click', () => guide.close());
  guide.addEventListener('click', event => {
    if (event.target !== guide) return;
    const rect = guide.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) guide.close();
  });
  window.labs[current.key](document.getElementById('lab'));
})();
