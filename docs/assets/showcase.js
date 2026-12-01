/* ==========================================================================
   Proofs — Example DAG Viewer (home page)
   Zero dependencies · Reads docs/examples/dags.json (with file:// fallback)
   ========================================================================== */

(function () {
  "use strict";

  // Used when the manifest can't be fetched (e.g. the page is opened via file://).
  const FALLBACK_DAGS = [
    {
      file: "inv.html",
      title: "Involution",
      stats: "563 lemmas · 634 citations · 2 contributors",
      size: "3.1 MB",
      repo: "https://github.com/eoinmackall/Central_Simple_Algebras"
    },
    {
      file: "semisimplicity.html",
      title: "Semisimplicity",
      stats: "1,196 lemmas · 2,958 citations · 3 contributors",
      size: "9.1 MB",
      repo: "https://github.com/eoinmackall/Algebraic_Cycles"
    }
  ];

  async function loadManifest() {
    try {
      const res = await fetch("examples/dags.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("manifest fetch failed");
      const data = await res.json();
      if (Array.isArray(data)) {
        const valid = data.filter((d) => d && typeof d.file === "string" && d.file.trim());
        if (valid.length) return valid;
      }
    } catch {
      /* fall through */
    }
    return FALLBACK_DAGS;
  }

  function initDagViewer() {
    const wrap = document.querySelector(".dag-frame-wrap");
    if (!wrap) return;
    const $ = (id) => document.getElementById(id);
    const poster = $("dag-poster");
    const loadBtn = $("dag-load");
    const loadLabel = loadBtn ? loadBtn.textContent : "";
    const navGroup = document.querySelector(".dag-nav-group");

    let dags = FALLBACK_DAGS.slice();
    let idx = 0;

    // One iframe per graph, made when the visitor first loads it and kept
    // afterwards, so switching back to a graph shows it again without a reload.
    // Frames stay laid out at full size (hidden with visibility, not display),
    // so a graph never sees its viewport collapse while it is out of view.
    const frames = new Map(); // url -> { frame, ready }

    const srcFor = (entry) => (entry.file.includes("/") ? entry.file : `examples/${entry.file}`);
    const current = () => dags[idx] || FALLBACK_DAGS[0];
    const setText = (el, text) => {
      if (!el) return;
      el.textContent = text || "";
      el.hidden = !text;
    };

    function render() {
      const entry = current();
      const url = srcFor(entry);
      const title = entry.title || entry.file;
      const state = frames.get(url);

      setText($("dag-viewer-title"), title);
      setText($("dag-viewer-stats"), entry.stats);
      setText($("dag-size"), entry.size ? `${entry.size} · math rendered with KaTeX` : "");
      if ($("dag-viewer-count")) $("dag-viewer-count").textContent = `${idx + 1} / ${dags.length}`;
      if ($("dag-open-full")) $("dag-open-full").setAttribute("href", url);
      if (navGroup) navGroup.hidden = dags.length < 2;

      const repoBar = $("dag-repo-bar");
      const repoLink = $("dag-repo-link");
      const repoText = $("dag-repo-text");
      if (repoBar && repoLink) {
        if (entry.repo) {
          repoBar.hidden = false;
          repoLink.setAttribute("href", entry.repo);
          if (repoText) repoText.textContent = entry.repo.replace(/^https?:\/\//, "");
        } else {
          repoBar.hidden = true;
        }
      }

      for (const [key, s] of frames) {
        s.frame.classList.toggle("is-active", key === url && s.ready);
      }
      if (poster) poster.hidden = !!(state && state.ready);
      if (loadBtn) {
        const loading = !!(state && !state.ready);
        loadBtn.disabled = loading;
        loadBtn.textContent = loading ? "Loading…" : loadLabel;
      }
    }

    function load(entry) {
      const url = srcFor(entry);
      if (frames.has(url)) return;
      const frame = document.createElement("iframe");
      frame.className = "dag-frame";
      frame.title = `${entry.title || entry.file} — interactive citation graph`;
      const state = { frame, ready: false };
      frames.set(url, state);
      // Shown only once loaded: until its stylesheet is parsed, a page in an
      // iframe paints an opaque white canvas, a flash against the dark site.
      frame.addEventListener("load", () => {
        state.ready = true;
        render();
        if (srcFor(current()) === url && poster) frame.focus();
      }, { once: true });
      frame.src = url;
      wrap.appendChild(frame);
    }

    function step(delta) {
      if (dags.length < 2) return;
      idx = (idx + delta + dags.length) % dags.length;
      render();
    }

    if ($("dag-prev")) $("dag-prev").addEventListener("click", () => step(-1));
    if ($("dag-next")) $("dag-next").addEventListener("click", () => step(1));
    if (loadBtn) {
      loadBtn.addEventListener("click", () => {
        load(current());
        render();
      });
    }

    render();
    loadManifest().then((list) => {
      const prevUrl = srcFor(current());
      dags = list;
      const matchIdx = dags.findIndex((d) => srcFor(d) === prevUrl);
      idx = matchIdx >= 0 ? matchIdx : 0;
      if (!poster) load(current()); // no poster on the page: load straight away
      render();
    });
  }

  document.addEventListener("DOMContentLoaded", initDagViewer);
})();
