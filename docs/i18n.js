(() => {
  "use strict";

  const storageKey = "llm-explorer.language";
  const supported = (value) => value === "en" || value === "zh";
  let lang = "en";

  function select(value) {
    if (!supported(value)) return;
    lang = value;
    document.documentElement.lang = value === "zh" ? "zh-CN" : "en";
  }

  function remember(value) {
    try {
      localStorage.setItem(storageKey, value);
    } catch {
      // Query parameters carry the language between pages when storage is unavailable.
    }
  }

  const requested = new URL(location.href).searchParams.get("lang");
  if (supported(requested)) {
    select(requested);
    remember(requested);
  } else {
    try {
      select(localStorage.getItem(storageKey));
    } catch {
      // New visits use English.
    }
  }

  window.llmLocale = Object.freeze({
    get lang() { return lang; },
    t(zh, en) { return lang === "zh" ? zh : en; },
    setLanguage(value) {
      if (!supported(value)) return;
      select(value);
      remember(value);
      const url = new URL(location.href);
      url.searchParams.set("lang", value);
      try {
        history.replaceState(history.state, "", url);
      } catch {
        // Some local-file viewers prohibit history changes. In-page switching still works.
      }
    }
  });
})();
