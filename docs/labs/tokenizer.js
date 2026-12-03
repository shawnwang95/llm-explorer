(() => {
  "use strict";

  const encoder = new TextEncoder();
  const decoder = new TextDecoder("utf-8", {fatal: true, ignoreBOM: true});
  const endOfText = "<|endoftext|>";
  const t = (zh, en) => window.llmLocale.t(zh, en);
  const methodNames = () => [
    t("词", "Word"), t("Unicode 码点", "Code point"), t("UTF-8 字节", "UTF-8 byte"), t("字节级 BPE", "Byte-level BPE")
  ];

  // The CS336 GPT-2-style pre-tokenizer, using JavaScript Unicode properties.
  function preTokens(text) {
    const chunks = [];
    text.split(endOfText).forEach((document, i) => {
      if (i) chunks.push(endOfText);
      chunks.push(...(document.match(/'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) || []));
    });
    return chunks;
  }

  function frequencies(items) {
    const counts = new Map();
    for (const item of items) counts.set(item, (counts.get(item) || 0) + 1);
    return counts;
  }

  function newModel(text) {
    const chunks = frequencies(preTokens(text));
    return {
      // Each code unit of these binary strings represents exactly one byte.
      vocab: [...Array.from({length: 256}, (_, id) => String.fromCharCode(id)), endOfText],
      groups: Array.from(chunks, ([text, count]) => ({text, count, ids: text === endOfText ? [256] : Array.from(encoder.encode(text))})),
      merges: [],
    };
  }

  function compare(a, b) {
    return a === b ? 0 : a < b ? -1 : 1;
  }

  function rankedPairs(model) {
    const pairs = new Map();
    for (const {ids, count} of model.groups) {
      for (let i = 1; i < ids.length; i++) {
        const left = ids[i - 1];
        const right = ids[i];
        const key = left + "," + right;
        if (!pairs.has(key)) pairs.set(key, {left, right, count: 0});
        pairs.get(key).count += count;
      }
    }
    return [...pairs.values()].sort((a, b) =>
      b.count - a.count || compare(model.vocab[b.left], model.vocab[a.left]) || compare(model.vocab[b.right], model.vocab[a.right])
    );
  }

  function substitute(ids, rule) {
    const result = [];
    for (let i = 0; i < ids.length; i++) {
      if (ids[i] === rule.left && ids[i + 1] === rule.right) {
        result.push(rule.id);
        i++;
      } else {
        result.push(ids[i]);
      }
    }
    return result;
  }

  function learn(model, candidate) {
    if (!candidate) return;
    const rule = {...candidate, id: model.vocab.length};
    model.vocab.push(model.vocab[rule.left] + model.vocab[rule.right]);
    model.merges.push(rule);
    for (const group of model.groups) group.ids = substitute(group.ids, rule);
  }

  function encodeBpe(model, text) {
    return preTokens(text).flatMap((chunk) => {
      if (chunk === endOfText) return [256];
      let ids = Array.from(encoder.encode(chunk));
      for (const rule of model.merges) ids = substitute(ids, rule);
      return ids;
    });
  }

  function bytes(binary) {
    return Uint8Array.from(binary, (c) => c.charCodeAt(0));
  }

  function hex(binary) {
    return Array.from(bytes(binary), (b) => b.toString(16).toUpperCase().padStart(2, "0")).join(" ");
  }

  function visible(text) {
    return text.replaceAll(" ", "␠").replaceAll("\t", "⇥").replaceAll("\n", "↵").replaceAll("\r", "␍");
  }

  function piece(binary) {
    try {
      const text = decoder.decode(bytes(binary));
      return /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\ufeff]/u.test(text) ? hex(binary) : visible(text);
    } catch {
      return hex(binary);
    }
  }

  function escape(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
  }

  function tradeoffs() {
    const rows = [
      [t("词", "Word"), t("常见词通常只需一个 ID。", "A known word needs one ID."), t("词表随语料增长；未见词共用 [UNK]。这里的空白分词也会丢掉间距。", "Vocabulary grows with the corpus. Unseen words share [UNK]. This whitespace splitter also loses spacing.")],
      [t("码点", "Code point"), t("可直接用 Unicode 编号，保留文本与空格。", "Unicode values give a reversible mapping, including spaces."), t("编号空间很大；一个可见表情可能由多个码点组成。", "The ID space is large. A displayed emoji may contain multiple code points.")],
      ["UTF-8", t("256 个 ID 即可表示任何有效 UTF-8 文本。", "Only 256 IDs cover all valid UTF-8 text."), t("一个码点占 1–4 个字节，序列可能很长。", "One code point takes 1–4 bytes, so sequences can be long.")],
      ["BPE", t("将常见字节串压为一个 ID，罕见文本仍可退回字节。", "Frequent byte strings get one ID; rare text can fall back to bytes."), t("需要训练，词表增大；压缩效果取决于语料。", "Training adds vocabulary entries. Compression depends on the training corpus.")],
    ];
    return `<table class="tk-trade-table"><thead><tr><th>${t("方法","Method")}</th><th>${t("优势","Strength")}</th><th>${t("代价","Trade-off")}</th></tr></thead><tbody>${rows.map(([name, win, cost]) =>
      `<tr><th scope="row">${name}</th><td>${win}</td><td>${cost}</td></tr>`).join("")}</tbody></table>`;
  }

  window.labs.tokenizer = function (container, state) {
    const corpus = state?.corpus ?? "low low low lower lowest";
    const input = state?.text ?? "low 猫🙂";
    const methods = methodNames();
    let method = state?.method ?? 0;
    let model;
    let candidates;

    container.innerHTML = `<div class="tk-lab">
      <div class="tk-layout">
        <section class="tk-panel" aria-labelledby="tk-compare-heading">
          <h2 id="tk-compare-heading">${t("同一段文本，四种序列","One text, four sequences")}</h2>
          <label for="tk-input">${t("要编码的文本","Text to encode")}</label>
          <textarea id="tk-input" rows="2" maxlength="600" spellcheck="false"></textarea>
          <h3>${t("序列长度","Sequence length")}</h3>
          <p class="tk-hint">${t("选择一行，查看该方法的词元与 ID。","Select a row to inspect its tokens and IDs.")}</p>
          <div class="tk-chart" aria-label="${t("按方法比较词元数","Token counts by method")}">
            ${methods.map((name, i) => `<button class="tk-row" type="button" data-method="${i}"><span>${name}</span><i class="tk-track" aria-hidden="true"><i></i></i><b></b></button>`).join("")}
          </div>
          <div class="tk-result">
            <h3 data-piece-title></h3><p class="tk-hint" data-piece-note></p>
            <div class="tk-chips" data-pieces></div>
            <p class="tk-hint" data-extra hidden></p>
            <div class="tk-decode"><strong>${t("解码","Decoded text")}</strong><code data-decoded></code></div>
          </div>
          <div class="tk-byte-rate" data-rate></div>
          <p class="tk-example">${t("例如，猫的码点是 U+732B，在 UTF-8 中是 E7 8C AB，三个字节的十进制 ID 为 231、140、171。🙂 占四个字节。","For example, 猫 is U+732B. Its UTF-8 bytes are E7 8C AB, giving decimal IDs 231, 140, and 171. The emoji 🙂 takes four bytes.")}</p>
          <button type="button" class="tk-try" data-special>${t("试算文档边界","Try a document boundary")}</button>
        </section>
        <section class="tk-panel" aria-labelledby="tk-train-heading">
          <h2 id="tk-train-heading">${t("逐次训练字节级 BPE","Train byte-level BPE")}</h2>
          <label for="tk-corpus">${t("训练语料","Training corpus")}</label>
          <textarea id="tk-corpus" rows="2" maxlength="2400" spellcheck="false"></textarea>
          <p class="tk-hint">${t("预切分保留空白。相同片段合并计数，词元对只在各片段内部统计。修改语料会重新开始。","Pre-tokenization keeps whitespace. Identical chunks share a frequency; pairs are counted only within a chunk. Editing the corpus restarts training.")}</p>
          <div class="tk-boundaries" data-chunks></div>
          <div class="tk-train-head"><h3>${t("最高频相邻对","Most frequent pairs")}</h3><span class="tk-meta" data-round role="status"></span></div>
          <div data-pairs></div>
          <p class="tk-hint" data-next></p>
          <div class="tk-controls"><button class="tk-primary" type="button" data-merge>${t("合并下一对","Merge next pair")}</button><button type="button" data-undo>${t("撤销","Undo")}</button><button type="button" data-reset>${t("清空合并","Reset merges")}</button></div>
          <details class="tk-count"><summary>${t("推导本轮的计数与合并","Work through this merge")}</summary><div data-contributions></div></details>
          <details class="tk-rules"><summary>${t("已学合并规则","Learned merge rules")} <span data-rule-count></span></summary><div data-rules></div></details>
          <p class="tk-hint">${t("编码新文本时仍从字节和文档边界词元出发，按训练顺序应用已学规则。相同的词表和规则会给出相同的 ID 序列。","Encoding new text starts from bytes and the document-boundary token, then applies the learned rules in training order. The same vocabulary and rules give the same sequence of IDs.")}</p>
        </section>
      </div>
      <section class="tk-panel tk-comparison" aria-labelledby="tk-table-heading">
        <h2 id="tk-table-heading">${t("怎样选择分词单位？","What do the units trade off?")}</h2>${tradeoffs()}
        <p class="tk-source">${t("本实验在小语料上使用 GPT-2 风格预切分，每轮重算计数。先识别特殊词元，再拆分普通文本，合并不会跨过文档边界。","This small-corpus trainer uses GPT-2-style pre-tokenization and recounts pairs each round. It recognizes the reserved token before splitting ordinary text, so merges cannot cross document boundaries.")} <a href="https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf" target="_blank" rel="noopener noreferrer">${t("CS336 作业 1 · 第 2 节","CS336 Assignment 1 · §2")}</a></p>
      </section></div>`;
    const find = (q) => container.querySelector(q);
    const probe = find("#tk-input");
    const training = find("#tk-corpus");
    training.value = corpus;
    probe.value = input;
    const chartRows = [...container.querySelectorAll("[data-method]")];

    function rebuild(rounds = 0) {
      model = newModel(training.value);
      candidates = rankedPairs(model);
      for (let i = 0; i < rounds && candidates.length; i++) {
        learn(model, candidates[0]);
        candidates = rankedPairs(model);
      }
    }

    function renderEncoding() {
      const text = probe.value;
      const wordVocab = new Map([...new Set(training.value.match(/\S+/gu) || [])].map((w, i) => [w, i + 1]));
      const words = text.match(/\S+/gu) || [];
      const chars = [...text];
      const raw = Array.from(encoder.encode(text));
      const bpe = encodeBpe(model, text);
      const lengths = [words.length, chars.length, raw.length, bpe.length];
      const largest = Math.max(1, ...lengths);
      chartRows.forEach((row, i) => {
        row.setAttribute("aria-pressed", String(i === method));
        row.querySelector("b").textContent = lengths[i];
        row.querySelector(".tk-track i").style.width = 100 * lengths[i] / largest + "%";
      });
      const notes = [
        t("用训练语料按出现顺序编号，0 表示未见词 [UNK]。以空白分词，解码时用一个空格连接。","Words get IDs in corpus order. Unseen words use [UNK] (ID 0). Decoding joins whitespace-split words with one space."),
        t("每个 Unicode 码点直接使用其十进制编号；不按可见字形分组。","Each Unicode code point uses its decimal value as its ID. A visible character may span several code points."),
        t("每个 UTF-8 字节就是一个 ID（0–255）。词元上方显示十六进制，下方显示十进制。","Each UTF-8 byte is an ID from 0 to 255. The token label is hexadecimal and the ID is decimal."),
        t("0–255 为字节，256 是文档边界 <|endoftext|>，合并项从 257 开始。␠ 表示空格；不完整的 UTF-8 片段显示为十六进制。","IDs 0–255 are bytes, 256 is the document boundary <|endoftext|>, and merges start at 257. ␠ marks a space. Incomplete UTF-8 pieces appear in hex."),
      ];
      let tokens, decoded;
      if (method === 0) {
        tokens = words.map(w => ({label: wordVocab.has(w) ? visible(w) : "[UNK]", id: wordVocab.get(w) || 0, title: w}));
        decoded = words.map(w => wordVocab.has(w) ? w : "[UNK]").join(" ");
      } else if (method === 1) {
        tokens = chars.map(c => ({label: visible(c), id: c.codePointAt(0), title: "U+" + c.codePointAt(0).toString(16).toUpperCase()}));
        decoded = tokens.map(({id}) => String.fromCodePoint(id)).join("");
      } else {
        const ids = method === 2 ? raw : bpe;
        tokens = ids.map(id => ({id, label: method === 2 ? hex(model.vocab[id]) : piece(model.vocab[id]), title: "UTF-8: " + hex(model.vocab[id])}));
        decoded = decoder.decode(bytes(ids.map(id => model.vocab[id]).join("")));
      }
      find("[data-piece-title]").textContent = methods[method] + " · " + tokens.length + t(" 个词元", tokens.length === 1 ? " token" : " tokens");
      find("[data-piece-note]").textContent = notes[method];
      const limit = 64;
      find("[data-pieces]").innerHTML = tokens.slice(0, limit).map(({id, label, title}) =>
        `<span class="tk-token" title="${escape(title)}"><code>${escape(label)}</code><small>ID ${id}</small></span>`).join("");
      const extra = find("[data-extra]");
      extra.hidden = tokens.length <= limit;
      extra.textContent = t("仅展示前 64 个词元，解码使用完整序列。","Showing the first 64 tokens. Decoding uses the full sequence.");
      find("[data-decoded]").textContent = JSON.stringify(decoded);
      const M = window.labMath;
      const ratio = bpe.length ? M.row(M.o("="), M.f(M.n(raw.length), M.n(bpe.length)),
        M.o("≈"), M.n(Number((raw.length / bpe.length).toFixed(3)))) : "";
      find("[data-rate]").innerHTML = `<h3>${t("每个 BPE 词元表示多少字节？", "How many bytes does a BPE token carry?")}</h3>
        <p class="tk-hint">${t("<span data-symbol='B'>B</span> 是原文的 UTF-8 字节数，<span data-symbol='N'>N</span> 是 BPE 输出的词元数。两者之比 <span data-symbol='ρ'>ρ</span> 表示每个词元平均覆盖的字节数，包括文档边界标记的原文字节。", "<span data-symbol='B'>B</span> counts the original UTF-8 bytes and <span data-symbol='N'>N</span> counts the output BPE tokens. Their ratio <span data-symbol='ρ'>ρ</span> measures how many source bytes each token represents on average, including the literal bytes of any document marker.")}</p>
        ${M.display(M.row(M.i("ρ"), M.o("="), M.f(M.i("B"), M.i("N")), ratio))}
        ${bpe.length ? "" : '<p class="tk-hint">' + t("空输入产生零个词元，平均值未定义。", "Empty input produces zero tokens, so the average is undefined.") + '</p>'}`;
    }

    function pairName(rule) {
      return piece(model.vocab[rule.left]) + " + " + piece(model.vocab[rule.right]);
    }

    function renderTraining() {
      const groups = model.groups.slice(0, 8).map(g =>
        `<span><code>${escape(visible(g.text))}</code> × ${g.count}</span>`);
      if (model.groups.length > 8) groups.push(`<span>+ ${model.groups.length - 8}</span>`);
      find("[data-chunks]").innerHTML = groups.join("");
      find("[data-round]").textContent = t("词表大小 ", "Vocabulary size ") + model.vocab.length;
      const next = candidates[0];
      find("[data-pairs]").innerHTML = next
        ? '<ol class="tk-pairs">' + candidates.slice(0, 3).map(rule =>
          `<li><code>${escape(pairName(rule))}</code><span>× ${rule.count}</span></li>`).join("") + '</ol>'
        : '<p class="tk-hint">' + t("片段内已无相邻对。","No adjacent pairs remain inside the chunks.") + '</p>';
      find("[data-next]").textContent = next
        ? `${t("下一项", "Next entry")} · ${pairName(next)} → ${piece(model.vocab[next.left] + model.vocab[next.right])} (ID ${model.vocab.length})`
        : "";
      find(".tk-count").hidden = !next;
      if (next) renderMergeExplanation(next);
      find("[data-merge]").disabled = !next;
      find("[data-undo]").disabled = find("[data-reset]").disabled = !model.merges.length;
      find("[data-rule-count]").textContent = "(" + model.merges.length + ")";
      find("[data-rules]").innerHTML = model.merges.length ? '<ol class="tk-history">' + model.merges.map(rule =>
        `<li><code>${escape(pairName(rule))} → ${escape(piece(model.vocab[rule.id]))}</code> · ID ${rule.id}</li>`).join("") + '</ol>'
        : '<p class="tk-hint">' + t("起始词表含 256 个字节和一个文档边界词元。","The initial vocabulary contains 256 bytes and one document-boundary token.") + '</p>';
    }

    function renderMergeExplanation(next) {
      const M = window.labMath;
      const {i, n, o, sub, row, display} = M;
      const pair = row(o("("), i("a"), o(","), i("b"), o(")"));
      const score = row(i("C"), pair);
      const count = row(sub(i("c"), i("u")), pair);
      const countFormula = display(row(score, o("="), `<munder>${o("∑")}${i("u")}</munder>`, sub(i("f"), i("u")), o("·"), count));
      const rankFormula = display(row(`<munder><mtext>arg max</mtext>${pair}</munder>`, score));
      const terms = [];
      let beforeLength = 0;
      let replacements = 0;
      for (const group of model.groups) {
        beforeLength += group.count * group.ids.length;
        const hits = group.ids.reduce((total, left, j) => total + Number(left === next.left && group.ids[j + 1] === next.right), 0);
        if (!hits) continue;
        const merged = substitute(group.ids, {...next, id: model.vocab.length});
        replacements += group.count * (group.ids.length - merged.length);
        terms.push(`<li><code>${escape(visible(group.text))}</code> · ${M.inline(row(n(group.count), o("×"), n(hits), o("="), n(group.count * hits)))}</li>`);
      }
      const tie = candidates[1]?.count === next.count;
      const other = tie ? pairName(candidates[1]) : "";
      const winner = pairName(next);
      const delta = display(row(n(beforeLength), o("−"), n(replacements), o("="), n(beforeLength - replacements)));
      find("[data-contributions]").innerHTML = `
        <h4>${t("统计相邻窗口","Count adjacent windows")}</h4>
        <p>${t("<span data-symbol='u'>u</span> 是一种预切分片段，<span data-symbol='f'>fᵤ</span> 是它在语料中的出现次数，<span data-symbol='c'>cᵤ(a,b)</span> 是其中相邻词元对 (<span data-symbol='a'>a</span>,<span data-symbol='b'>b</span>) 的匹配次数。沿每个片段逐位扫描，允许计数窗口重叠。乘以片段频率，再对所有片段求和。", "Let <span data-symbol='u'>u</span> be a distinct pre-tokenized chunk, <span data-symbol='f'>fᵤ</span> its frequency, and <span data-symbol='c'>cᵤ(a,b)</span> the number of adjacent matches of (<span data-symbol='a'>a</span>,<span data-symbol='b'>b</span>) in that chunk. Scan one position at a time, allowing overlapping windows. Multiply by chunk frequency and sum over chunks.")}</p>
        ${countFormula}
        <p>${t("本轮「", "For “")}${escape(winner)}${t("」的片段贡献如下，合计 ", "”, these chunk contributions total ")}<b>${next.count}</b>${t("。", ".")}</p><ul>${terms.join("")}</ul>
        <h4>${t("确定本轮合并项", "Choose the winning pair")}</h4>
        ${rankFormula}
        <p>${t("arg max 选取得分 <span data-symbol='C'>C</span> 最大的词元对。若多个对同分，先比较左词元的原始字节串，再比较右词元的原始字节串，选择字典序较大的对。", "Arg max selects a pair with the highest count <span data-symbol='C'>C</span>. Ties are broken by comparing the left token’s byte string first and the right token’s byte string second, taking the lexicographically larger pair.")}</p>
        <p>${tie
          ? escape(t(`本轮「${winner}」和「${other}」都是 ${next.count} 次；按上述顺序选中「${winner}」。`, `“${winner}” and “${other}” both score ${next.count}; the tie-break picks “${winner}”.`))
          : escape(t(`本轮「${winner}」以 ${next.count} 次单独领先。`, `“${winner}” is the sole leader at ${next.count}.`))}</p>
        <h4>${t("替换时消费两个位置", "Consume both matched positions")}</h4>
        <p>${t("从左向右合并后跳过两个位置。例如 aaaa 有三个相邻 aa 窗口，却只能替换两处，得到 [aa, aa]。每次替换都让序列缩短一个词元。", "After a match, advance two positions. For example, aaaa has three adjacent aa windows but only two non-overlapping replacements, giving [aa, aa]. Each replacement removes one token from the sequence.")}</p>
        <p>${t(`当前语料共 ${beforeLength} 个词元，本轮可替换 ${replacements} 处。合并后的词元总数为`, `The corpus currently has ${beforeLength} tokens and this round can replace ${replacements} non-overlapping matches. The new token count will be`)}</p>
        ${delta}`;
    }

    function render() {
      renderEncoding();
      renderTraining();
    }

    chartRows.forEach((row, i) => row.addEventListener("click", () => { method = i; renderEncoding(); }));
    find("[data-special]").addEventListener("click", () => {
      probe.value = "猫" + endOfText + "🙂";
      method = 3;
      renderEncoding();
    });
    probe.addEventListener("input", renderEncoding);
    training.addEventListener("input", () => { rebuild(); render(); });
    find("[data-merge]").addEventListener("click", () => {
      learn(model, candidates[0]);
      candidates = rankedPairs(model);
      method = 3;
      render();
    });
    find("[data-undo]").addEventListener("click", () => { rebuild(model.merges.length - 1); render(); });
    find("[data-reset]").addEventListener("click", () => { rebuild(); render(); });
    rebuild(state?.rounds ?? 0);
    find(".tk-rules").open = state?.rulesOpen ?? false;
    find(".tk-count").open = state?.countOpen ?? true;
    render();
    return {getState: () => ({corpus: training.value, text: probe.value, rounds: model.merges.length, method, rulesOpen: find(".tk-rules").open, countOpen: find(".tk-count").open})};
  };
})();
