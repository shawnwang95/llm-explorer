// Enhance native MathML in place. A chapter can also mark a plain-text formula
// with data-math-text or give a symbol an explicit, context-specific data-symbol.
(() => {
  "use strict";
  const terms = window.labSymbols?.[document.body.dataset.lab] || Object.create(null);
  const hasTerm = key => Object.hasOwn(terms, key);
  const mathNS = "http://www.w3.org/1998/Math/MathML";
  const svgNS = "http://www.w3.org/2000/svg";
  const selector = "[data-glossary-key]";
  const app = document.getElementById("app");
  const normalize = value => value.trim().replace(/\s+/g, " ");
  const definition = key => terms[key] && window.llmLocale.t(...terms[key]);
  const isControl = el => el.closest("button,a,input,select,textarea,summary,label");
  const formulaSelector = "math,[data-math-text]";

  function register(node, key) {
    if (!hasTerm(key) || node.dataset.glossaryKey === key) return;
    node.dataset.glossaryKey = key;
    if (!isControl(node)) node.setAttribute("tabindex", "-1");
  }

  function enhanceMath(node) {
    const tag = node.localName;
    const explicit = node.getAttribute("data-symbol");
    if (explicit && hasTerm(explicit)) {
      register(node, explicit);
      return;
    }
    if (tag === "msub" || tag === "msup") {
      const [base, script] = node.children;
      const expression = normalize(base.textContent) + (tag === "msub" ? "_" : "^") + normalize(script.textContent);
      if (hasTerm(expression)) {
        register(node, expression);
        return;
      }
    }
    if (["mi", "mtext"].includes(tag)) {
      register(node, normalize(node.textContent));
      return;
    }
    for (const child of node.children) enhanceMath(child);
  }

  // Only examine explicitly marked text and keep surrounding prose and numbers
  // intact. Longest match first preserves symbols such as dW₁ and Φ(x).
  const textKeys = Object.keys(terms)
    .sort((a,b) => b.length - a.length);
  const escapeRE = key => key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const matcher = new RegExp(textKeys.map(escapeRE).join("|") || "(?!)", "gu");
  const isLetter = ch => !!ch && /[\p{Script=Latin}\p{Script=Greek}_]/u.test(ch);
  function decorateText(host) {
    if (host.closest("math,[data-symbol]," + selector)) return;
    const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const node of nodes) {
      if (node.parentElement.closest("math,script,style,input,select,textarea,[data-symbol]," + selector)) continue;
      const source = node.data, fragment = document.createDocumentFragment();
      let end = 0;
      for (const match of source.matchAll(matcher)) {
        const key = match[0], start = match.index, next = start + key.length;
        if ((key === "s" && /['’]/.test(source[start - 1] || "")) ||
            (isLetter(key[0]) && isLetter(source[start - 1])) ||
            (isLetter(key.at(-1)) && isLetter(source[next]))) continue;
        const mark = node.parentElement.namespaceURI === svgNS
          ? document.createElementNS(svgNS, "tspan") : document.createElement("span");
        mark.textContent = key;
        register(mark, key);
        if (start > end) fragment.append(source.slice(end, start));
        fragment.append(mark);
        end = next;
      }
      if (end) { fragment.append(source.slice(end)); node.replaceWith(fragment); }
    }
  }

  function keyboardEntry(host) {
    const items = [...host.querySelectorAll(selector)].filter(el => !isControl(el));
    if (items.length && !items.some(el => el.getAttribute("tabindex") === "0")) {
      const first = items.find(el => !el.querySelector(selector)) || items[0];
      first.setAttribute("tabindex", "0");
    }
  }
  function enhance(host) {
    if (!host.isConnected) return;
    if (host.matches("math")) { enhanceMath(host); keyboardEntry(host); }
    else if (host.hasAttribute("data-math-text")) {
      decorateText(host);
      host.querySelectorAll("[data-symbol]").forEach(node => register(node, node.dataset.symbol));
      keyboardEntry(host);
    }
    else if (host.hasAttribute("data-symbol")) {
      register(host, host.dataset.symbol);
      if (!isControl(host) && !host.closest(formulaSelector) && terms[host.dataset.symbol]) host.setAttribute("tabindex", "0");
    }
  }
  const tip = document.createElement("div");
  tip.id = "symbol-definition";
  tip.className = "symbol-definition";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  tip.innerHTML = '<strong></strong><span></span>';
  document.body.append(tip);
  let active = null, pinned = false, timer;

  function hide() {
    clearTimeout(timer);
    if (active) {
      active.removeAttribute("data-symbol-active");
      const ids = (active.getAttribute("aria-describedby") || "").split(/\s+/).filter(s => s && s !== tip.id);
      if (ids.length) active.setAttribute("aria-describedby", ids.join(" "));
      else active.removeAttribute("aria-describedby");
    }
    active = null; pinned = false; tip.hidden = true;
  }
  function position() {
    if (!active) return;
    const r = active.getBoundingClientRect();
    if (!active.isConnected || !r.width || r.bottom < 0 || r.top > innerHeight) { hide(); return; }
    const w = tip.offsetWidth, h = tip.offsetHeight;
    const x = Math.max(8, Math.min(innerWidth - w - 8, r.left + (r.width - w) / 2));
    const y = r.top >= h + 15 ? r.top - h - 7 : Math.min(innerHeight - h - 8, r.bottom + 7);
    tip.style.left = x + "px"; tip.style.top = Math.max(8, y) + "px";
  }
  function show(node) {
    clearTimeout(timer);
    if (active === node) return;
    hide();
    active = node;
    const title = tip.firstElementChild;
    title.replaceChildren();
    if (node.namespaceURI === mathNS) {
      const math = document.createElementNS(mathNS, "math");
      const copy = node.cloneNode(true);
      for (const part of [copy, ...copy.querySelectorAll("*")]) {
        for (const attr of [...part.attributes]) if (attr.name !== "mathvariant") part.removeAttribute(attr.name);
      }
      math.append(copy); title.append(math);
    } else title.textContent = node.textContent;
    tip.lastElementChild.textContent = definition(node.dataset.glossaryKey);
    const parent = node.closest("dialog[open]") || document.body;
    if (parent !== tip.parentElement) parent.append(tip);
    tip.hidden = false;
    node.setAttribute("data-symbol-active", "");
    const ids = (node.getAttribute("aria-describedby") || "").split(/\s+/).filter(Boolean);
    node.setAttribute("aria-describedby", [...new Set([...ids, tip.id])].join(" "));
    position();
  }
  function nodeAt(target) {
    const node = target.closest?.(selector);
    return node && app.contains(node) ? node : null;
  }
  function leave() {
    if (!pinned) timer = setTimeout(() => {
      if (!tip.matches(":hover") && document.activeElement !== active) hide();
    }, 180);
  }

  app.addEventListener("pointerover", event => {
    const node = nodeAt(event.target);
    if (node && event.pointerType !== "touch") show(node);
  });
  app.addEventListener("pointerout", event => {
    if (nodeAt(event.target) && nodeAt(event.relatedTarget || {}) !== active) leave();
  });
  tip.addEventListener("pointerenter", () => clearTimeout(timer));
  tip.addEventListener("pointerleave", leave);
  app.addEventListener("focusin", event => { const node = nodeAt(event.target); if (node) show(node); });
  app.addEventListener("focusout", event => { if (nodeAt(event.target) && !pinned) hide(); });
  document.addEventListener("click", event => {
    if (tip.contains(event.target)) return;
    const node = nodeAt(event.target);
    if (!node || (node === active && pinned)) hide();
    else { show(node); pinned = true; }
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && active) {
      hide(); event.preventDefault(); event.stopPropagation(); return;
    }
    const node = nodeAt(event.target);
    if (!node || isControl(node)) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (node === active && pinned) hide(); else { show(node); pinned = true; }
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const scope = node.closest(formulaSelector);
      if (!scope) return;
      const items = [...scope.querySelectorAll(selector)].filter(el => !isControl(el));
      const index = items.indexOf(node) + (event.key === "ArrowRight" ? 1 : -1);
      if (items[index]) {
        event.preventDefault(); node.setAttribute("tabindex", "-1");
        items[index].setAttribute("tabindex", "0"); items[index].focus();
      }
    }
  }, true);
  window.addEventListener("resize", position);
  document.addEventListener("scroll", position, true);

  const sources = formulaSelector + ",[data-symbol]";
  const observer = new MutationObserver(records => {
    if (active && !active.isConnected) hide();
    const changed = new Set();
    for (const record of records) {
      if (tip.contains(record.target)) continue;
      for (const node of record.addedNodes) {
        if (node.nodeType === Node.TEXT_NODE) {
          const parent = node.parentElement;
          if (parent && !parent.closest(selector)) {
            const host = parent.closest(formulaSelector);
            if (host) changed.add(host);
          }
        } else if (node.nodeType === Node.ELEMENT_NODE && node.isConnected && !node.matches(selector) && !tip.contains(node)) {
          if (node.matches(sources)) changed.add(node);
          node.querySelectorAll(sources).forEach(el => changed.add(el));
        }
      }
    }
    changed.forEach(enhance);
  });
  app.querySelectorAll(sources).forEach(enhance);
  observer.observe(app, {childList: true, subtree: true});
})();
