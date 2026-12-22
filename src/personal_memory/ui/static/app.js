/* =====================================================================
   个人记忆工作台 · 星流与暗夜静室
   页面节点使用 DOM 构建，所有写请求走本机同源接口。
   ===================================================================== */
"use strict";

(() => {
  // ------------------------------------------------------------------ 基础工具
  const UI_HEADER = "X-Personal-Memory-UI";
  const $ = (sel, root = document) => root.querySelector(sel);
  const SVG_NS = $("#sky-overlay").namespaceURI;
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const enc = encodeURIComponent;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

  function applyProps(node, props) {
    if (!props) return;
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.setAttribute("class", value);
      else if (key === "text") node.textContent = String(value);
      else if (key === "data") for (const [k, v] of Object.entries(value)) node.dataset[k] = v;
      else if (key === "on") for (const [ev, fn] of Object.entries(value)) node.addEventListener(ev, fn);
      else if (key === "style" || /^on/i.test(key)) continue; // CSP：永不写内联样式或内联事件
      else node.setAttribute(key, value === true ? "" : String(value));
    }
  }

  function appendKids(node, kids) {
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      node.append(kid instanceof Node ? kid : String(kid));
    }
  }

  function el(tag, props, ...kids) {
    const node = document.createElement(tag);
    applyProps(node, props);
    appendKids(node, kids);
    return node;
  }

  // replaceChildren 会把 null 转成文本 "null"，统一经由 fill 过滤空值
  function fill(node, ...kids) {
    node.replaceChildren();
    appendKids(node, kids);
    return node;
  }

  function svg(tag, props, ...kids) {
    const node = document.createElementNS(SVG_NS, tag);
    applyProps(node, props);
    appendKids(node, kids);
    return node;
  }

  async function requestJSON(path, method = "GET", body) {
    const init = { method, headers: { Accept: "application/json" }, cache: "no-store", credentials: "same-origin",
      mode: "same-origin", redirect: "error", referrerPolicy: "same-origin" };
    if (body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.headers[UI_HEADER] = "1";
      init.body = JSON.stringify(body);
    }
    let res;
    try { res = await fetch(path, init); }
    catch (_) { throw new Error("无法连接本机工作台，请检查服务后重试。"); }
    const data = await res.json().catch(() => null);
    if (!res.ok || !data || data.ok === false) {
      const error = new Error(data?.error || `接口暂不可用（HTTP ${res.status}）`);
      error.status = res.status;
      throw error;
    }
    return data;
  }

  const getJSON = (path) => requestJSON(`/api/${path}`);
  const postJSON = (path, body) => requestJSON(path, "POST", body);

  const two = (n) => String(Math.max(0, n | 0)).padStart(2, "0");
  const nf = new Intl.NumberFormat("zh-CN");
  const num = (n) => nf.format(Number(n) || 0);
  const ymd = (s) => { const m = /(\d{4})-(\d{2})-(\d{2})/.exec(s || ""); return m ? m.slice(1) : null; };
  const dotDate = (s) => { const m = ymd(s); return m ? `${m[1]}.${m[2]}` : ""; };
  const dashDate = (s) => { const m = ymd(s); return m ? `${m[1]}-${m[2]}` : ""; };
  const stamp = (iso) => {
    const m = /(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})/.exec(iso || "");
    return m ? `${m[1]} ${m[2]}` : String(iso || "").slice(0, 10);
  };
  const kb = (b) => (b >= 1024 ? `${(b / 1024).toFixed(1)} KB` : `${b || 0} B`);
  // 与 Python len(body.strip()) 一致，按码点计数，保留正文内部空白。
  const charCount = (s) => Array.from(String(s || "").replace(/^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu, "")).length;

  function wrapUnits(text, maxUnits, maxLines) {
    const out = [];
    let line = "";
    let width = 0;
    for (const ch of Array.from(String(text || "").replace(/\s+/g, " ").trim())) {
      const w = /[⺀-￯]/.test(ch) ? 1 : 0.56;
      if (width + w > maxUnits) {
        out.push(line);
        line = "";
        width = 0;
        if (out.length === maxLines) break;
      }
      line += ch;
      width += w;
    }
    if (out.length < maxLines && line) out.push(line);
    else if (out.length === maxLines && line) out[maxLines - 1] = out[maxLines - 1].replace(/.$/, "…");
    return out;
  }

  const BUCKET = { core: "核心", projects: "项目卡", episodic: "情景", daily: "每日日志", inbox: "待整理", archive: "冷库" };
  const CORE_META = [
    { file: "profile.md", label: "个人侧写" },
    { file: "preferences.md", label: "协作偏好" },
    { file: "decision_style.md", label: "决策风格" },
    { file: "rules.md", label: "行为底线" },
  ];

  const REPORT_KIND = {
    daily: { node: "晨报", title: "日梦晨报", label: "日梦", teaser: "当日做梦晨报" },
    weekly: { node: "周梦", title: "周梦复盘", label: "周报", teaser: "跨天周梦复盘" },
    monthly: { node: "月梦", title: "月梦复盘", label: "月报", teaser: "跨周月梦复盘" },
  };

  // ------------------------------------------------------------------ 全局状态
  const state = {
    overview: null,
    proposals: [],
    reports: [],
    periodReports: {},
    reportsError: null,
  };

  // ------------------------------------------------------------------ 轻提示
  let toastTimer = 0;
  function toast(main, sub, warm) {
    const node = $("#toast");
    fill(node, el("span", { class: warm ? "warm" : "", text: main }), sub ? el("span", { class: "meta", text: sub }) : null);
    node.hidden = true;
    void node.offsetWidth; // 重新触发入场动画
    node.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { node.hidden = true; }, 3000);
  }

  function setBusy(buttons, busy) {
    for (const button of buttons) button.disabled = busy;
  }

  // ------------------------------------------------------------------ 极简 Markdown → DOM
  const LEGACY_ID = /^(?:mem|proj)_[\w-]+$/;
  const REPORT_ID_SRC = "(?:mem|proj|daily|ep|prop)_[A-Za-z0-9][A-Za-z0-9_-]*";
  const REPORT_ID = new RegExp(`^${REPORT_ID_SRC}$`);
  const INLINE_SRC = (ids) => "(`[^`\\n]+`)|(\\*\\*[^*\\n]+\\*\\*)|(\\[[^\\]\\n]+\\]\\([^)\\s]+\\))|(" + ids + ")|(https?://[^\\s)）\\]，。；、]+)";
  const VAULT_LINK_BUCKETS = new Set(["projects", "episodic", "daily", "archive"]);

  function memLink(ref, label = ref) {
    return el("a", { class: "mem-link", href: `#/vault/doc/${enc(ref)}`, text: label, title: "在库藏中打开" });
  }

  function reportDocReference(ref, label, refs, fallback = document.createTextNode(label)) {
    if (!refs.has(ref)) refs.set(ref, []);
    refs.get(ref).push({ fallback, label });
    return fallback;
  }

  function reportReference(ref, label, refs, fallback = document.createTextNode(label)) {
    if (ref.startsWith("prop_") && REPORT_ID.test(ref)) {
      return state.proposals.some((p) => p.proposal_id === ref)
        ? el("a", { class: "mem-link", href: `#/proposals/${enc(ref)}`, text: label }) : fallback;
    }
    return reportDocReference(ref, label, refs, fallback);
  }

  function safePathParts(parts) {
    return parts.every((part) => part && !/[ .]$/.test(part) && !/[\/\\:<>"|?*\x00-\x1f]/.test(part)
      && !/^(?:con|prn|aux|nul|(?:com|lpt)[1-9])(?:\.|$)/i.test(part));
  }

  function reportPath(href) {
    if (/[?#]/.test(href)) return null;
    const path = href.replace(/^\.\.\//, "");
    if (path === "proposals/") return ["proposals"];
    let parts;
    try { parts = path.split("/").map(decodeURIComponent); } catch (_) { return null; }
    return parts.length >= 2 && safePathParts(parts) ? parts : null;
  }

  function internalLink(label, href, refs) {
    const fallback = document.createTextNode(label);
    if (href === "#/") return el("a", { href, text: label });
    let parts;
    try { parts = href.slice(2).split("/").map(decodeURIComponent); } catch (_) { return fallback; }
    if (parts.some((part) => !part || /[\x00-\x1f]/.test(part))) return fallback;
    const [room, section, ref] = parts;
    if (room === "vault" && section === "doc" && parts.length === 3) {
      if (ref !== ref.trim()) return fallback;
      if (ref.includes("/")) {
        const path = ref.split("/");
        const [bucket, folder] = path;
        const managed = VAULT_LINK_BUCKETS.has(bucket) || bucket === "core"
          || (bucket === "inbox" && path.length >= 3 && ["pending", "backfill"].includes(folder));
        if (!managed || !safePathParts(path) || !/\.md$/i.test(path.at(-1))) return fallback;
      } else if (/[\\?#]/.test(ref) || ref === "." || ref === "..") return fallback;
      return refs ? reportDocReference(ref, label, refs, fallback) : memLink(ref, label);
    }
    const allowed = (parts.length === 1 && ROOMS.includes(room))
      || (parts.length === 2 && (room === "core" || room === "profile") && CORE_META.some((m) => m.file === section))
      || (parts.length === 2 && room === "proposals" && state.proposals.some((p) => p.proposal_id === section))
      || (room === "vault" && section === "lineage" && parts.length <= 3)
      || (room === "reports" && parts.length === 3 && state.reports.some((r) => r.date === section && r.kind === ref));
    return allowed ? el("a", { href: `#/${parts.map(enc).join("/")}`, text: label }) : fallback;
  }

  function linkNode(label, href, refs) {
    if (/^https?:\/\//i.test(href)) {
      return el("a", { href, target: "_blank", rel: "noopener noreferrer", text: label });
    }
    if (href.startsWith("#/")) return internalLink(label, href, refs);
    if (!refs && LEGACY_ID.test(href)) return memLink(href, label);
    if (refs) {
      if (REPORT_ID.test(href)) return reportReference(href, label, refs);
      const parts = reportPath(href);
      if (parts) {
        const [bucket, file] = parts;
        const path = parts.join("/");
        if (bucket === "proposals" && (parts.length === 1 || state.proposals.some((p) => p.rel_path === path))) {
          return el("a", { href: "#/proposals", text: label });
        }
        if (bucket === "core" && parts.length === 2 && CORE_META.some((m) => m.file === file)) {
          return el("a", { href: `#/core/${file}`, text: label });
        }
        if (VAULT_LINK_BUCKETS.has(bucket) && /\.md$/i.test(parts.at(-1))) {
          return reportDocReference(path, label, refs);
        }
      }
    }
    return document.createTextNode(label);
  }

  function renderInline(text, refs) {
    const frag = document.createDocumentFragment();
    const ids = refs ? `\\[${REPORT_ID_SRC}\\]|\\b${REPORT_ID_SRC}` : "\\b(?:mem|proj)_[A-Za-z0-9][A-Za-z0-9_-]*";
    const re = new RegExp(INLINE_SRC(ids), "g");
    let last = 0;
    let m;
    while ((m = re.exec(text))) {
      if (m.index > last) frag.append(text.slice(last, m.index));
      const tok = m[0];
      if (m[1]) {
        const code = tok.slice(1, -1);
        const fallback = el("code", { text: code });
        frag.append(refs && REPORT_ID.test(code) ? reportReference(code, code, refs, fallback)
          : !refs && LEGACY_ID.test(code) ? memLink(code) : fallback);
      }
      else if (m[2]) frag.append(el("strong", null, renderInline(tok.slice(2, -2), refs)));
      else if (m[3]) {
        const parts = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(tok);
        frag.append(parts ? linkNode(parts[1], parts[2], refs) : tok);
      } else if (m[4]) {
        const ref = tok.startsWith("[") ? tok.slice(1, -1) : tok;
        frag.append(refs ? reportReference(ref, ref, refs, document.createTextNode(tok)) : memLink(ref));
      } else if (m[5]) frag.append(linkNode(tok, tok, refs));
      last = m.index + tok.length;
    }
    if (last < text.length) frag.append(text.slice(last));
    return frag;
  }

  const isCJKEdge = (a, b) => /[⺀-￯]$/.test(a) || /^[⺀-￯]/.test(b);
  const joinLines = (buf) => buf.reduce((acc, cur) => (acc ? acc + (isCJKEdge(acc, cur) ? "" : " ") + cur : cur), "");

  function renderMarkdown(src, refs) {
    const inline = (text) => renderInline(text, refs);
    const frag = document.createDocumentFragment();
    let lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
    if (lines[0] === "---") {
      const end = lines.indexOf("---", 1);
      if (end > 0) lines = lines.slice(end + 1);
    }
    let i = 0;
    const LIST = /^(\s*)(?:[-*+]|\d+[.)])\s+/;
    const indentOf = (l) => (/^\s*/.exec(l)[0].replace(/\t/g, "  ").length);
    const isList = (l) => LIST.test(l);
    const isBlockStart = (l) => /^(#{1,6}\s|```|\s*>|\s*\|)/.test(l) || /^\s*([-*_])(\s*\1){2,}\s*$/.test(l);

    function parseList() {
      const base = indentOf(lines[i]);
      const list = el(/^\s*\d/.test(lines[i]) ? "ol" : "ul");
      let li = null;
      while (i < lines.length) {
        const l = lines[i];
        if (!l.trim()) {
          if (i + 1 < lines.length && isList(lines[i + 1]) && indentOf(lines[i + 1]) >= base) { i++; continue; }
          break;
        }
        const ind = indentOf(l);
        if (ind < base) break;
        if (isList(l) && ind <= base + 1) {
          li = el("li", null, inline(l.replace(LIST, "")));
          list.append(li);
          i++;
        } else if (isList(l) && li) {
          li.append(parseList());
        } else if (li && !isBlockStart(l)) {
          li.append(isCJKEdge(li.textContent, l.trim()) ? "" : " ", inline(l.trim()));
          i++;
        } else break;
      }
      return list;
    }

    function parseTable() {
      const rows = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\s*\|?\s*:?-{2,}/.test(r));
      const [head, ...rest] = body;
      if (!head) return document.createTextNode("");
      return el("table", { class: "ledger" },
        el("thead", null, el("tr", null, cells(head).map((c) => el("th", null, inline(c))))),
        el("tbody", null, rest.map((r) => el("tr", null, cells(r).map((c) => el("td", null, inline(c)))))));
    }

    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      let m;
      if (/^```/.test(line)) {
        const buf = [];
        i++;
        while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
        i++;
        frag.append(el("pre", null, el("code", { text: buf.join("\n") })));
      } else if ((m = /^(#{1,6})\s+(.*)$/.exec(line))) {
        const level = m[1].length <= 2 ? 2 : m[1].length === 3 ? 3 : 4;
        frag.append(el(`h${level}`, null, inline(m[2].replace(/\s+#+\s*$/, ""))));
        i++;
      } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
        frag.append(el("hr"));
        i++;
      } else if (/^\s*>/.test(line)) {
        const buf = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ""));
        frag.append(el("blockquote", null, renderMarkdown(buf.join("\n"), refs)));
      } else if (/^\s*\|/.test(line)) {
        frag.append(parseTable());
      } else if (isList(line)) {
        frag.append(parseList());
      } else {
        const buf = [];
        while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i]) && !isList(lines[i])) buf.push(lines[i++].trim());
        frag.append(el("p", null, inline(joinLines(buf))));
      }
    }
    return frag;
  }

  function metaLine(parts, extraClass) {
    const node = el("p", { class: `reader-meta ${extraClass || ""}`.trim() });
    parts.filter(Boolean).forEach((part, idx) => {
      if (idx) node.append(el("span", { class: "sep", text: "·" }));
      node.append(part instanceof Node ? part : el("span", { text: part }));
    });
    return node;
  }

  function validityBadge(item) {
    if (!item || !item.valid_until) return null;
    return item.is_expired
      ? el("span", { class: "badge badge-expired", text: `已过期 · ${dashDate(item.valid_until)}` })
      : el("span", { class: "badge", text: `有效至 ${dashDate(item.valid_until)}` });
  }

  // =====================================================================
  //  首页 · 梦境星流（Canvas 2D）
  // =====================================================================
  const Sky = (() => {
    const canvas = $("#sky-canvas");
    const ctx = canvas.getContext("2d", { alpha: false });
    const backdrop = document.createElement("canvas");
    const base = backdrop.getContext("2d", { alpha: false });
    const sky = $("#sky");
    const overlay = $("#sky-overlay");
    const nav = $$(".sky-nav-item");
    const searchField = $(".sky-search-field");
    const footer = $(".sky-foot");
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const SEG = 72;
    const INTRO_DURATION = 16;
    const SEED_START = 0.6;
    const LAUNCH = 4.2;
    const VAULT_ARRIVAL = 6.24;
    const PROPOSAL_ARRIVAL = 8.86;
    const PROFILE_ARRIVAL = 11.2;
    const WAVE_END = 14.52;
    const UI_REVEAL = 14.6;
    const PULSE_DURATION = 0.56;
    const LAUNCH_RAMP = 0.48;
    const SLOW_RAMP = 0.42;
    const SLOW_HOLD = 2;
    const SLOW_RELEASE = 0.62;
    const SLOW_SPEED = 0.23;
    const NIGHT = "#000000";
    const STAR_MARGIN = 16;
    const easeOutCubic = (t) => 1 - (1 - t) ** 3;

    const COOL = [146, 186, 226];
    const SILVER = [182, 204, 232];
    const MOON = [214, 224, 240];
    const WARM = [240, 204, 160];
    const STAR_COLORS = [[242, 247, 255], [188, 224, 249], [247, 223, 195]];
    const METEOR_COLORS = [[242, 247, 255], [140, 200, 245], [243, 194, 136], [239, 227, 208]];
    const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${clamp(a, 0, 1).toFixed(3)})`;

    let W = 0;
    let H = 0;
    let G = null;
    let raf = 0;
    let running = false;
    let lastTs = 0;
    let time = 14;
    let timeScale = 1;
    let reduced = motion.matches;
    let introElapsed = reduced ? INTRO_DURATION : 0;
    let introFast = null;
    let introFront = 0;
    let motionTime = 0;
    let nextMeteor = Infinity;
    const meteors = [];
    const farField = document.createElement("canvas");
    const farBrush = farField.getContext("2d");
    let middleStars = [];
    let nearStars = [];
    let skyGrain;
    let mouseX = 0;
    let mouseY = 0;
    let parallaxX = 0;
    let parallaxY = 0;

    const sample = Array.from({ length: SEG + 1 }, (_, i) => {
      const u = i / SEG;
      return {
        u, center: smooth(0, 1, u), drift: 0.035 * Math.sin(u * Math.PI * 1.2 + 0.6) * (1 - u),
        spread: (1 - u) ** 0.85, envelope: (1 - u) ** 0.6 * (0.4 + 0.6 * Math.min(1, u * 4 + 0.2)),
      };
    });
    const dotSprites = new Map();
    const headSprites = new Map();
    const ignitionSprites = new Map();
    const pulseSprites = new Map();
    const starSprites = [];
    const meteorSprites = [];
    const profileNode = { u: 1, size: 38, color: WARM, litAt: -Infinity };
    let profileGlow;
    let strandGradient;
    let veilGradient;
    let warmGradient;
    let strands = [];
    let veils = [];
    let trails = [];
    let outflows = [];
    let dots = [];
    let groups = [];
    let card = null;
    let guide = null;
    let shownKey = "";

    let pointerFocus = null;
    let navFocus = null;
    const weights = { vault: 1, proposals: 1, profile: 1, reports: 1 };
    let hiStrand = -1;
    let hiAmt = 0;

    const data = { active: 0, backfill: 0, projects: 0, inbox: 0, archive: 0, proposals: [], reports: [], core: [], periodReports: {} };

    function rng(seed) {
      let s = seed >>> 0;
      return () => {
        s = (s + 0x6D2B79F5) >>> 0;
        let t = s;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    function initHead(track, previous) {
      track.headU = previous?.headU ?? (time * track.headSpeed + track.headPhase) % track.headCycle;
      return track;
    }

    // ---------------- 构建：星流束（由活跃记忆数 + 活跃项目映射）
    function buildStrands() {
      const n = clamp(Math.round(12 + Math.sqrt(data.active || 0) / 2.4 + Math.min(4, (data.projects || 0) / 3)), 16, 24);
      const r = rng(20261204);
      const lifetime = rng(12042026);
      const previous = strands;
      strands = [];
      for (let k = 0; k < n; k++) {
        const f = k / (n - 1);
        const s = {
          entry: 0.19 + 0.6 * f + (r() - 0.5) * 0.05,
          amp: 0.022 + r() * 0.05,
          freq: 0.85 + r() * 1.05,
          phase: r() * Math.PI * 2,
          omega: (0.12 + r() * 0.16) * (r() < 0.5 ? -1 : 1),
          amp2: 0.25 + r() * 0.4,
          freq2: 1.9 + r() * 1.4,
          phase2: r() * Math.PI * 2,
          omega2: 0.1 + r() * 0.12,
          width: 0.45 + r() * 0.6 + (k % 5 === 2 ? 0.25 : 0),
          alpha: 0.2 + r() * 0.28 + (k % 5 === 2 ? 0.22 : 0),
          headSpeed: 0.029 + r() * 0.030,
          headPhase: r() * 4,
          headCycle: 1.7 + r() * 1.9,
          // 将半途消散的星辰分散到各束，不改变原有流线的随机序列。
          headEnd: (k * 3) % 11 < 6 ? lerp(0.28, 0.72, lifetime()) : 1,
          pts: new Float32Array((SEG + 1) * 2),
          stops: [],
        };
        if (s.headEnd === 1) s.stops.push(profileNode);
        strands.push(initHead(s, previous[k]));
      }
      veils = [];
      for (let v = 0; v < 6; v++) {
        const a = Math.min(n - 3, 1 + Math.round(v * (n - 4) / 5));
        veils.push([a, a + 2, 0.035 + (v % 3) * 0.012]);
      }
      prepareStrands();
    }

    function prepareStarfield(dpr) {
      const r = rng(424242);
      const tint = () => { const value = r(); return value < 0.65 ? 0 : value < 0.85 ? 1 : 2; };
      const star = (minRadius, maxRadius, minAlpha, maxAlpha) => ({
        x: lerp(-STAR_MARGIN, W + STAR_MARGIN, r()), y: lerp(-STAR_MARGIN, H + STAR_MARGIN, r()),
        radius: lerp(minRadius, maxRadius, r()), alpha: lerp(minAlpha, maxAlpha, r()), tint: tint(),
      });
      farField.width = Math.ceil((W + STAR_MARGIN * 2) * dpr);
      farField.height = Math.ceil((H + STAR_MARGIN * 2) * dpr);
      farBrush.setTransform(dpr, 0, 0, dpr, STAR_MARGIN * dpr, STAR_MARGIN * dpr);
      for (let i = 0; i < 180; i++) {
        const s = star(0.45, 0.75, 0.08, 0.22);
        farBrush.fillStyle = rgba(STAR_COLORS[s.tint], s.alpha);
        farBrush.beginPath();
        farBrush.arc(s.x, s.y, s.radius, 0, Math.PI * 2);
        farBrush.fill();
      }
      middleStars = Array.from({ length: 55 }, () => ({ ...star(0.8, 1.25, 0.22, 0.46),
        phase: r() * Math.PI * 2, speed: Math.PI * 2 / lerp(4.8, 13.5, r()) }));
      nearStars = Array.from({ length: 10 }, (_, i) => {
        const s = star(1.3, 1.8, 0.6, 0.84);
        s.x = W * ((i + 0.18 + 0.64 * r()) / 10);
        return s;
      });
    }

    function drawStarfield() {
      ctx.drawImage(farField, parallaxX * 2 - STAR_MARGIN, parallaxY * 2 - STAR_MARGIN,
        farField.width / G.dpr, farField.height / G.dpr);
      const mx = parallaxX * 6, my = parallaxY * 6;
      for (const s of middleStars) {
        const r = s.radius * 1.25;
        const shimmer = reduced ? 0.94 : 0.90 + 0.10 * Math.cos(motionTime * s.speed + s.phase);
        ctx.globalAlpha = s.alpha * shimmer;
        ctx.drawImage(starSprites[s.tint].point, s.x + mx - r, s.y + my - r, r * 2, r * 2);
      }
      const nx = parallaxX * 12, ny = parallaxY * 12;
      for (const s of nearStars) {
        const r = s.radius * 3.6;
        ctx.globalAlpha = s.alpha;
        ctx.drawImage(starSprites[s.tint].glow, s.x + nx - r, s.y + ny - r, r * 2, r * 2);
      }
      ctx.globalAlpha = 1;
    }

    function bezierPts(p0, c1, c2, p3, steps) {
      const pts = new Float32Array((steps + 1) * 2);
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const mt = 1 - t;
        const a = mt * mt * mt;
        const b = 3 * mt * mt * t;
        const c = 3 * mt * t * t;
        const d = t * t * t;
        pts[i * 2] = a * p0[0] + b * c1[0] + c * c2[0] + d * p3[0];
        pts[i * 2 + 1] = a * p0[1] + b * c1[1] + c * c2[1] + d * p3[1];
      }
      return pts;
    }

    // ---------------- 构建：晨报尾迹（每缕对应一份周梦/日梦）
    function buildTrails() {
      const r = rng(1204);
      const count = clamp(Math.max(5, data.reports.length), 4, 6);
      const previous = trails;
      trails = [];
      for (let j = 0; j < count; j++) {
        // 扇形散开：越新的报告越靠右上，末端彼此留出呼吸距离
        const end = [W * (0.968 - 0.03 * j + (j % 2) * 0.008), H * (0.16 + 0.058 * j)];
        const p0 = [G.cx, G.cy];
        const c1 = [G.cx + W * (0.12 - 0.017 * j), G.cy - H * (0.004 + 0.026 * j)];
        const c2 = [end[0] - W * (0.055 - 0.005 * j), end[1] + H * (0.15 - 0.018 * j)];
        const report = data.reports[j] || null;
        const pts = bezierPts(p0, c1, c2, end, 60);
        const node = report || j === 0 ? {
          u: 1, size: 19, color: j === 0 ? WARM : MOON,
          litAt: previous[j]?.stops[0]?.litAt ?? -Infinity,
        } : null;
        trails.push(initHead({
          pts, end, report,
          stops: node ? [node] : [],
          width: 0.55 + (j % 3) * 0.12,
          alpha: report ? 0.5 - j * 0.04 : 0.2,
          headSpeed: 0.043 + r() * 0.025,
          headPhase: r() * 3,
          headCycle: 1.9 + r() * 1.6,
          tw: r() * 6,
        }, previous[j]));
      }
      for (const t of trails) {
        t.path = tracePath(t.pts);
        t.gradient = ctx.createLinearGradient(t.pts[0], t.pts[1], t.end[0], t.end[1]);
        t.gradient.addColorStop(0, rgba(WARM, 0.06));
        t.gradient.addColorStop(0.45, rgba(MOON, t.alpha * 0.55));
        t.gradient.addColorStop(1, rgba(MOON, t.alpha));
      }
    }

    function buildOutflows() {
      outflows = [0, 1].map((k) => {
        const points = bezierPts([G.cx, G.cy], [G.cx + W * 0.08, G.cy + H * 0.012],
          [W * 0.9, G.cy - H * (0.05 - 0.07 * k)], [W * 1.03, H * (0.44 + 0.07 * k)], 50);
        return { points, path: tracePath(points), alpha: 0.13 - k * 0.03 };
      });
    }

    // 预计算曲线的空间项，逐帧只更新两道波的时间相位。
    function prepareStrands() {
      if (!G) return;
      for (const s of strands) {
        s.wave = new Float32Array(sample.length * 5);
        for (let i = 0; i < sample.length; i++) {
          const { u, center, drift, spread, envelope } = sample[i];
          const a = 2 * Math.PI * s.freq * u + s.phase;
          const b = 2 * Math.PI * s.freq2 * u + s.phase2;
          const scale = s.amp * H * envelope;
          const j = i * 5;
          s.pts[i * 2] = lerp(G.x0, G.cx, u);
          s.wave[j] = lerp(H * 0.49, G.cy, center) + H * (drift + (s.entry - 0.49) * spread);
          s.wave[j + 1] = scale * Math.sin(a);
          s.wave[j + 2] = scale * Math.cos(a);
          s.wave[j + 3] = scale * s.amp2 * Math.sin(b);
          s.wave[j + 4] = scale * s.amp2 * Math.cos(b);
        }
      }
    }

    function computeStrands() {
      for (const s of strands) {
        const a = time * s.omega;
        const b = -time * s.omega2;
        const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
        const wave = s.wave;
        for (let i = 0, j = 0; i <= SEG; i++, j += 5) {
          s.pts[i * 2 + 1] = wave[j] + ca * wave[j + 1] + sa * wave[j + 2] + cb * wave[j + 3] + sb * wave[j + 4];
        }
      }
    }

    function pointAt(pts, u) {
      const segs = pts.length / 2 - 1;
      const f = clamp(u, 0, 1) * segs;
      const i = Math.min(segs - 1, Math.floor(f));
      const t = f - i;
      return [lerp(pts[i * 2], pts[i * 2 + 2], t), lerp(pts[i * 2 + 1], pts[i * 2 + 3], t)];
    }

    function tracePath(pts, stride = 1) {
      const path = new Path2D();
      const end = pts.length - 2;
      const step = stride * 2;
      path.moveTo(pts[0], pts[1]);
      for (let i = step; i < end; i += step) {
        const next = Math.min(end, i + step);
        path.quadraticCurveTo(pts[i], pts[i + 1], (pts[i] + pts[next]) / 2, (pts[i + 1] + pts[next + 1]) / 2);
      }
      path.lineTo(pts[end], pts[end + 1]);
      return path;
    }

    // ---------------- 绘制
    function paintBackdrop(dpr) {
      backdrop.width = canvas.width;
      backdrop.height = canvas.height;
      base.setTransform(dpr, 0, 0, dpr, 0, 0);
      const atmosphere = base.createLinearGradient(0, 0, 0, H);
      atmosphere.addColorStop(0, "#04070F");
      atmosphere.addColorStop(0.52, "#091122");
      atmosphere.addColorStop(1, "#101B31");
      base.fillStyle = atmosphere;
      base.fillRect(0, 0, W + 1, H + 1);
      function ellipse(x, y, rx, ry, angle, color) {
        base.save();
        base.translate(W * x, H * y);
        base.rotate(angle);
        base.scale(W * rx, H * ry);
        const gradient = base.createRadialGradient(0, 0, 0, 0, 0, 1);
        gradient.addColorStop(0, color);
        gradient.addColorStop(1, "transparent");
        base.fillStyle = gradient;
        base.fillRect(-1, -1, 2, 2);
        base.restore();
      }
      ellipse(0.13, 0.38, 0.46, 0.29, 0.23, "rgba(110,136,170,0.048)");
      ellipse(0.39, 0.60, 0.42, 0.24, 0.30, "rgba(111,128,158,0.056)");
      ellipse(0.73, 0.44, 0.40, 0.20, -0.35, "rgba(163,179,202,0.039)");
      ellipse(0.62, 0.98, 0.65, 0.32, -0.12, "rgba(127,153,192,0.047)");
      if (!skyGrain) {
        skyGrain = document.createElement("canvas");
        skyGrain.width = skyGrain.height = 192;
        const brush = skyGrain.getContext("2d");
        const tile = brush.createImageData(192, 192);
        const r = rng(307761);
        for (let i = 0; i < tile.data.length; i += 4) {
          const light = r() < 0.47 ? 235 : 0;
          tile.data[i] = tile.data[i + 1] = tile.data[i + 2] = light;
          tile.data[i + 3] = Math.floor(r() * 256);
        }
        brush.putImageData(tile, 0, 0);
      }
      // 噪点以设备像素铺开，避免暗部出现重复条带。
      base.resetTransform();
      base.globalAlpha = 0.015;
      base.fillStyle = base.createPattern(skyGrain, "repeat");
      base.fillRect(0, 0, backdrop.width, backdrop.height);
      base.globalAlpha = 1;
      prepareStarfield(dpr);
    }

    // 小尺寸光效预绘一次，逐帧仅缩放与合成。
    function prepareSprites() {
      for (const color of [SILVER, MOON, WARM]) {
        const bitmap = document.createElement("canvas");
        bitmap.width = bitmap.height = 48;
        const brush = bitmap.getContext("2d");
        const halo = brush.createRadialGradient(24, 24, 0, 24, 24, 24);
        halo.addColorStop(0, rgba(color, 0.42));
        halo.addColorStop(0.35, rgba(color, 0.14));
        halo.addColorStop(1, rgba(color, 0));
        brush.fillStyle = halo;
        brush.fillRect(0, 0, 48, 48);
        dotSprites.set(color, bitmap);

        const head = document.createElement("canvas");
        head.width = head.height = 48;
        const core = head.getContext("2d");
        core.drawImage(bitmap, 0, 0);
        core.fillStyle = "#fffaf2";
        core.beginPath();
        core.arc(24, 24, 4.6, 0, Math.PI * 2);
        core.fill();
        headSprites.set(color, head);

        const ignition = document.createElement("canvas");
        ignition.width = ignition.height = 64;
        const flame = ignition.getContext("2d");
        const glowRadius = flame.createRadialGradient(32, 32, 0, 32, 32, 32);
        for (const [offset, alpha] of [[0, 1], [0.12, 0.92], [0.23, 0.65], [0.39, 0.26], [0.65, 0.065], [1, 0]]) {
          glowRadius.addColorStop(offset, rgba(color, alpha));
        }
        flame.fillStyle = glowRadius;
        flame.fillRect(0, 0, 64, 64);
        flame.fillStyle = color === WARM ? "#fff5db" : "#f8fbff";
        flame.beginPath();
        flame.arc(32, 32, 4.1, 0, Math.PI * 2);
        flame.fill();
        ignitionSprites.set(color, ignition);

        const pulse = document.createElement("canvas");
        pulse.width = pulse.height = 96;
        const glow = pulse.getContext("2d");
        const ring = glow.createRadialGradient(48, 48, 0, 48, 48, 48);
        for (const [offset, alpha] of [[0, 0], [0.58, 0], [0.69, 0.09], [0.72, 0.18], [0.75, 0.77], [0.78, 0.15], [0.91, 0], [1, 0]]) {
          ring.addColorStop(offset, rgba(color, alpha));
        }
        glow.fillStyle = ring;
        glow.fillRect(0, 0, 96, 96);
        pulseSprites.set(color, pulse);
      }

      for (const color of STAR_COLORS) {
        const point = document.createElement("canvas");
        point.width = point.height = 16;
        const pin = point.getContext("2d");
        pin.fillStyle = rgba(color, 0.95);
        pin.beginPath();
        pin.arc(8, 8, 6.4, 0, Math.PI * 2);
        pin.fill();
        const glow = document.createElement("canvas");
        glow.width = glow.height = 48;
        const lamp = glow.getContext("2d");
        const halo = lamp.createRadialGradient(24, 24, 0, 24, 24, 24);
        for (const [offset, alpha] of [[0, 0.99], [0.2, 0.89], [0.3, 0.34], [0.55, 0.09], [1, 0]]) {
          halo.addColorStop(offset, rgba(color, alpha));
        }
        lamp.fillStyle = halo;
        lamp.fillRect(0, 0, 48, 48);
        starSprites.push({ point, glow });
      }

      for (const color of METEOR_COLORS) {
        const tailStops = [[0, 0], [0.32, 0.07], [0.62, 0.23], [0.86, 0.57], [1, 0.95]]
          .map(([offset, alpha]) => [offset, rgba(color, alpha)]);
        // 星头单独预绘，保留圆润锐点。
        const head = document.createElement("canvas");
        head.width = head.height = 24;
        const spark = head.getContext("2d");
        const halo = spark.createRadialGradient(12, 12, 0, 12, 12, 11);
        halo.addColorStop(0, rgba(color, 0.91));
        halo.addColorStop(0.37, rgba(color, 0.36));
        halo.addColorStop(1, rgba(color, 0));
        spark.fillStyle = halo;
        spark.fillRect(1, 1, 22, 22);
        spark.fillStyle = rgba(color, 0.73);
        spark.beginPath();
        spark.moveTo(12, 4);
        spark.lineTo(14, 11);
        spark.lineTo(20, 12);
        spark.lineTo(14, 13);
        spark.lineTo(12, 20);
        spark.lineTo(10, 13);
        spark.lineTo(5, 12);
        spark.lineTo(10, 11);
        spark.fill();
        spark.fillStyle = "#FAFCFF";
        spark.beginPath();
        spark.arc(12, 12, 2.6, 0, Math.PI * 2);
        spark.fill();
        meteorSprites.push({ tailStops, head });
      }

      profileGlow = document.createElement("canvas");
      profileGlow.width = profileGlow.height = 240;
      const light = profileGlow.getContext("2d");
      const layers = [[120, [196, 196, 196], 0.06], [67, [230, 212, 186], 0.11],
        [33, [242, 226, 202], 0.15], [15, [250, 238, 222], 0.16]];
      light.globalCompositeOperation = "lighter";
      for (const [r, color, alpha] of layers) {
        const gradient = light.createRadialGradient(120, 120, 0, 120, 120, r);
        for (const [stop, strength] of [[0, 1], [0.15, 0.8], [0.32, 0.5], [0.5, 0.25], [0.7, 0.09], [0.86, 0.025], [1, 0]]) {
          gradient.addColorStop(stop, rgba(color, alpha * strength));
        }
        light.fillStyle = gradient;
        light.fillRect(120 - r, 120 - r, r * 2, r * 2);
      }
    }

    function prepareBrushes() {
      function horizontal(x1, x2, stops) {
        const g = ctx.createLinearGradient(x1, 0, x2, 0);
        for (const [stop, color, alpha] of stops) g.addColorStop(stop, rgba(color, alpha));
        return g;
      }
      veilGradient = horizontal(G.x0, G.cx, [[0, COOL, 0.12], [0.45, SILVER, 0.62], [0.82, MOON, 0.25], [0.95, MOON, 0]]);
      strandGradient = horizontal(G.x0, G.cx, [
        [0, COOL, 0.12], [0.18, COOL, 0.25], [0.38, SILVER, 0.53], [0.62, MOON, 0.79],
        [0.83, WARM, 0.84], [0.92, WARM, 0.56], [1, WARM, 0.06],
      ]);
      warmGradient = horizontal(G.x0, G.cx, [[0, WARM, 0.08], [0.45, WARM, 0.62], [0.84, WARM, 0.82], [1, WARM, 0.06]]);
      for (const flow of outflows) flow.gradient = horizontal(G.cx, W, [[0, WARM, flow.alpha], [1, MOON, 0]]);
      if (!profileGlow) prepareSprites();
    }

    function zoneWeightAt(u) {
      if (u < 0.42) return weights.vault;
      if (u < 0.86) return lerp(weights.proposals, weights.profile, smooth(0.7, 0.86, u));
      return weights.profile;
    }

    function drawVeils(strength) {
      ctx.fillStyle = veilGradient;
      for (const [a, b, alpha] of veils) {
        const A = strands[a].pts;
        const B = strands[b].pts;
        const end = Math.round(SEG * 0.93 / 2) * 4;
        const path = new Path2D();
        path.moveTo(A[0], A[1]);
        for (let i = 4; i <= end; i += 4) path.lineTo(A[i], A[i + 1]);
        for (let i = end; i >= 0; i -= 4) path.lineTo(B[i], B[i + 1]);
        path.closePath();
        ctx.globalAlpha = strength * alpha * (1 - 0.45 * hiAmt);
        ctx.fill(path);
      }
      ctx.globalAlpha = 1;
    }

    function drawStrands(strength) {
      const baseWeight = clamp((weights.vault + weights.proposals * 0.4) / 1.4, 0.38, 1.15);
      for (let k = 0; k < strands.length; k++) {
        const s = strands[k];
        const path = tracePath(s.pts, 2);
        const lit = strength * (k === hiStrand ? 1 + 0.46 * hiAmt : baseWeight * (1 - 0.62 * hiAmt));
        ctx.strokeStyle = strandGradient;
        ctx.globalAlpha = s.alpha * 0.10 * lit;
        ctx.lineWidth = 3 + s.width * 2.2;
        ctx.stroke(path);
        ctx.strokeStyle = k === hiStrand && hiAmt > 0.08 ? warmGradient : strandGradient;
        ctx.globalAlpha = clamp(s.alpha * lit, 0, 1);
        ctx.lineWidth = s.width;
        ctx.stroke(path);
      }
      ctx.globalAlpha = 1;
    }

    function drawOutflows(strength) {
      ctx.lineWidth = 0.6;
      ctx.globalAlpha = strength * Math.min(1, weights.profile);
      for (const flow of outflows) {
        ctx.strokeStyle = flow.gradient;
        ctx.stroke(flow.path);
      }
      ctx.globalAlpha = 1;
    }

    function drawTrails(edge = W) {
      const w = Math.min(1, weights.reports);
      const clipped = edge < W;
      if (clipped) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, edge, H);
        ctx.clip();
      }
      for (const t of trails) {
        ctx.strokeStyle = t.gradient;
        ctx.globalAlpha = 0.12 * w;
        ctx.lineWidth = 3.2;
        ctx.stroke(t.path);
        ctx.globalAlpha = w;
        ctx.lineWidth = t.width;
        ctx.stroke(t.path);
      }
      ctx.globalAlpha = 1;
      if (clipped) ctx.restore();
    }

    function glowDot(x, y, color, rCore, rGlow, alpha) {
      ctx.globalAlpha = clamp(alpha, 0, 1);
      ctx.drawImage(dotSprites.get(color), x - rGlow, y - rGlow, rGlow * 2, rGlow * 2);
      ctx.fillStyle = "rgb(255,250,242)";
      ctx.beginPath();
      ctx.arc(x, y, rCore, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    function headPointAt(track, u, flow) {
      if (u < 0 && track.incoming) return pointAt(track.incoming, 1 + u * 0.8);
      if (u <= 1) return pointAt(track.pts, u);
      if (flow) return pointAt(flow.points, (u - 1) * 2.2);
      const { pts, end } = track;
      const distance = (u - 1) * 42;
      return [end[0] + (end[0] - pts[pts.length - 4]) * distance,
        end[1] + (end[1] - pts[pts.length - 3]) * distance];
    }

    function drawHead(track, color, fade, flow) {
      if (fade <= 0) return;
      const u = track.headU;
      const tail = track.incoming ? u - 0.13 : Math.max(0, u - 0.13);
      const head = headPointAt(track, u, flow);
      const back = headPointAt(track, tail, flow);
      // 沿采样曲线连续描一条彗尾，以短段透明度和宽度渐变收尖。
      ctx.strokeStyle = color === WARM ? "#f0cca0" : color === MOON ? "#d6e0f0" : "#b6cce8";
      let last = back;
      for (let i = 1; i <= 6; i++) {
        const t = i / 6;
        const next = i === 6 ? head : headPointAt(track, lerp(tail, u, t), flow);
        ctx.globalAlpha = fade * 0.63 * t * t;
        ctx.lineWidth = 0.35 + t * 0.65;
        ctx.beginPath();
        ctx.moveTo(last[0], last[1]);
        ctx.lineTo(next[0], next[1]);
        ctx.stroke();
        last = next;
      }
      ctx.globalAlpha = clamp(fade, 0, 1);
      ctx.drawImage(headSprites.get(color), head[0] - 5.5, head[1] - 5.5, 11, 11);
      ctx.globalAlpha = 1;
    }

    function drawSource(strength) {
      // 星尘以错开的周期补入流线，首尾都以零亮度交接。
      for (let i = 0; i < 8; i++) {
        const s = strands[(i * 7) % strands.length];
        const p = (time * (0.16 + i * 0.008) + i * 0.37) % 1;
        const [x, y] = pointAt(s.pts, lerp(0.046, 0.26, p));
        const size = 4 + i % 4;
        ctx.globalAlpha = strength * weights.vault * 0.27 * smooth(0, 0.26, p) * (1 - smooth(0.45, 1, p));
        ctx.drawImage(headSprites.get(SILVER), x - size / 2, y - size / 2, size, size);
      }
      ctx.globalAlpha = 1;
    }

    function drawHeads(strength = 1) {
      for (let k = 0; k < strands.length; k++) {
        const s = strands[k];
        const u = s.headU;
        const full = s.headEnd === 1;
        const end = full ? 1.21 : s.headEnd;
        if (u < 0 || u >= end) continue;
        const color = u > 0.78 ? WARM : u > 0.45 ? MOON : SILVER;
        const light = lerp(0.045, 1, smooth(0, 0.76, u));
        const fade = 1 - smooth(end - (full ? 0.22 : 0.16), end, u);
        const weight = clamp(zoneWeightAt(u) * (1 - 0.6 * hiAmt), 0, 1.4);
        drawHead(s, color, light * fade * weight * strength, outflows[k % outflows.length]);
      }
      for (const t of trails) {
        const u = t.headU;
        const tailFade = t.stops.length ? 1 - smooth(0.99, 1.085, u) : 1 - smooth(0.86, 0.99, u);
        const fade = smooth(0, 0.06, u) * tailFade * Math.min(weights.reports * 0.9, 1.4);
        if (fade >= 0.02) drawHead(t, MOON, fade * strength);
      }
    }

    function buildDots() {
      const previous = dots;
      const n = Math.min(data.proposals.length, 7);
      dots = [];
      for (const s of strands) s.stops.length = s.headEnd === 1 ? 1 : 0;
      // 提案落在离原位置最近的可达流线上，短寿命星辰仍按原节奏消散。
      for (let i = 0; i < Math.max(1, n); i++) {
        const id = data.proposals[i]?.proposal_id;
        // 数据到达或束数变化时沿用正在飞向该点的星辰。
        const prior = previous.find((d) => d.id === id)
          ?? (i === 0 && introElapsed < INTRO_DURATION && previous[0]?.index === -1 ? previous[0] : null);
        const near = Math.round((strands.length - 1) * (n ? 0.2 + 0.6 * ((i * 0.618 + 0.31) % 1) : 0.42));
        const u = prior?.u ?? (n ? 0.56 + 0.2 * ((i * 0.382 + 0.15) % 1) : 0.64);
        let k = prior?.strand ?? near;
        if (!prior || !strands[k] || strands[k].headEnd <= u + 0.08) {
          let best = Infinity;
          for (let j = 0; j < strands.length; j++) {
            const distance = Math.abs(j - near) + (dots.some((d) => d.strand === j) ? 1.5 : 0);
            if (strands[j].headEnd > u + 0.08 && distance < best) {
              k = j;
              best = distance;
            }
          }
        }
        const dot = { id, u, index: n ? i : -1, strand: k, x: 0, y: 0,
          size: 21, color: n ? WARM : MOON, litAt: prior?.litAt ?? -Infinity };
        dots.push(dot);
        strands[k].stops.push(dot);
      }
      for (const s of strands) s.stops.sort((a, b) => a.u - b.u);
    }

    function drawRipple(x, y, color, size, age, strength) {
      if (age < 0 || age >= 1) return;
      const r = lerp(5, size, age);
      ctx.globalAlpha = clamp(smooth(0, 0.11, age) * (1 - age) ** 1.45 * strength, 0, 1);
      ctx.drawImage(pulseSprites.get(color), x - r, y - r, r * 2, r * 2);
      ctx.globalAlpha = 1;
    }

    function drawDots(focus, strength) {
      const pulse = reduced ? 1 : 0.85 + 0.15 * Math.sin(time * 1.4);
      const w = weights.proposals;
      for (const d of dots) {
        const [x, y] = pointAt(strands[d.strand].pts, d.u);
        d.x = x;
        d.y = y;
        if (!strength) continue;
        const hot = focus?.zone === "proposals" && focus.key === d.index;
        if (d.index < 0) glowDot(x, y, MOON, 1.5, 7, 0.55 * w * strength);
        else glowDot(x, y, WARM, hot ? 2.6 : 2.1, hot ? 15 : 11, (hot ? 1.25 : 0.95) * pulse * clamp(w, 0.5, 1.3) * strength);
        if (!reduced) drawRipple(x, y, d.color, d.size, (motionTime - d.litAt) / PULSE_DURATION, w * 0.45);
      }
      if (!reduced) drawRipple(G.cx, G.cy, profileNode.color, profileNode.size,
        (motionTime - profileNode.litAt) / PULSE_DURATION, weights.profile * 0.52);
    }

    function drawEnds(focus, edge) {
      for (let j = 0; j < trails.length; j++) {
        const t = trails[j];
        const node = t.stops[0];
        if (!node || t.end[0] > edge) continue;
        const tw = reduced ? 1 : 0.82 + 0.18 * Math.sin(time * 1.1 + t.tw);
        const hot = focus?.zone === "reports" && (focus.key === j || (focus.key == null && j === 0));
        const weight = clamp(weights.reports, 0.5, 1.3);
        const light = edge >= W ? 1 : smooth(t.end[0], t.end[0] + 12, edge);
        glowDot(t.end[0], t.end[1], node.color, hot ? 1.9 : 1.5, hot ? 10 : 7, light * tw * weight * (t.report ? 1 : 0.33));
        if (!reduced) drawRipple(t.end[0], t.end[1], node.color, node.size,
          (motionTime - node.litAt) / PULSE_DURATION, weight * 0.48);
      }
    }

    // 尾迹和星头的整段轨迹都留在安全带内，窄屏允许尾部自然掠过屏幕边缘。
    function spawnMeteor() {
      const upper = Math.max(H * 0.065, searchField.getBoundingClientRect().bottom + 12);
      const lower = Math.min(H * 0.95, footer.getBoundingClientRect().top - 12);
      const bands = [[upper, H * 0.214, W * 0.68], [H * 0.807, lower, W * 0.94]]
        .filter(([lo, hi]) => hi - lo >= 30);
      if (!bands.length) {
        const side = searchField.getBoundingClientRect().left - 10;
        const bottom = Math.min(30, H * 0.17);
        if (bottom < 22 || side < 34) return null;
        bands.push([8, bottom, side]);
      }
      const tier = Math.random();
      const depth = Math.random();
      const desired = tier < 0.33 ? lerp(220, 340, depth) : tier < 0.63 ? lerp(360, 520, depth)
        : tier < 0.84 ? lerp(560, 670, depth) : lerp(680, 780, depth);
      const scale = Math.min(1, W / 1200);
      const roomy = bands.filter(([, , end]) => end >= desired * scale + Math.min(160, W * 0.12));
      const pool = roomy.length ? roomy : bands;
      const [lo, hi, endX] = pool[Math.floor(Math.random() * pool.length)];
      const dx = Math.min(endX * 0.48, clamp(W * lerp(0.13, 0.22, tier), 48, 370));
      const maxStartX = endX - dx;
      const limit = Math.min(desired * scale, endX * 0.81);
      const grade = Math.min(lerp(0.11, 0.21, Math.random()), (hi - lo - 10) / (limit + dx));
      const tail = limit / Math.hypot(1, grade * 1.66);
      const x = lerp(Math.min(maxStartX, tail + 8), maxStartX, Math.random());
      const curve = grade * 0.66 / (tail + dx);
      const slope = grade * 0.34 + 2 * curve * tail;
      const y = lerp(lo + 5 + tail * (slope - curve * tail),
        hi - 5 - dx * (slope + curve * dx), Math.random());
      const tint = Math.random();
      const sprite = meteorSprites[tint < 0.47 ? 0 : tint < 0.72 ? 1 : tint < 0.85 ? 2 : 3];
      return { x, y, dx, slope, curve, tail, sprite,
        height: lerp(5.5, 9, tier), alpha: lerp(0.46, 0.81, tier),
        born: motionTime, life: lerp(1.05, 1.98, tier) + depth * 0.16 };
    }

    function meteorY(meteor, distance) {
      return meteor.y + distance * (meteor.slope + meteor.curve * distance);
    }

    function drawMeteors() {
      for (const m of meteors) {
        const t = (motionTime - m.born) / m.life;
        const distance = m.dx * lerp(t, easeOutCubic(t), 0.17);
        const tail = m.tail * lerp(0.78, 1, smooth(0, 0.3, t));
        const start = distance - tail;
        const x = m.x + distance;
        const y = meteorY(m, distance);
        const tx = m.x + start;
        const ty = meteorY(m, start);
        // 二次贝塞尔的中心线与星头轨迹重合，两侧在尾端收尖。
        const cx = (tx + x) * 0.5;
        const cy = (ty + y - m.curve * tail ** 2) * 0.5;
        const gradient = ctx.createLinearGradient(tx, 0, x, 0);
        for (const [offset, color] of m.sprite.tailStops) gradient.addColorStop(offset, color);
        const edge = m.height * 0.105;
        ctx.globalAlpha = m.alpha * smooth(0, 0.19, t) * (1 - smooth(0.46, 1, t));
        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.quadraticCurveTo(cx, cy - edge * 0.25, x, y - edge);
        ctx.lineTo(x, y + edge);
        ctx.quadraticCurveTo(cx, cy + edge * 0.25, tx, ty);
        ctx.fill();
        ctx.drawImage(m.sprite.head, x - m.height * 0.5, y - m.height * 0.5, m.height, m.height);
      }
      ctx.globalAlpha = 1;
    }

    function accelerateIntro() {
      if (introElapsed >= INTRO_DURATION || introFast) return;
      introFast = { from: introElapsed, elapsed: 0, duration: Math.min(0.78, INTRO_DURATION - introElapsed) };
      sky.classList.add("sky-intro-fast");
    }

    function finishIntro(skip = false) {
      introElapsed = INTRO_DURATION;
      introFast = null;
      sky.classList.remove("sky-intro", "sky-intro-lit", "sky-intro-fast");
      nextMeteor = motionTime + lerp(2.5, 6, Math.random());
      if (skip) {
        for (const track of [...strands, ...trails]) {
          track.headU = (time * track.headSpeed + track.headPhase) % track.headCycle;
        }
      }
    }

    function skipIntro() {
      if (introElapsed >= INTRO_DURATION) return false;
      finishIntro(true);
      drawOnce();
      return true;
    }

    const introLeader = { pts: null, incoming: null, end: null, headU: 0 };
    const introHits = { vault: Infinity, proposal: Infinity, report: Infinity };
    const VAULT_U = 0.24;
    const LEADER_START = 0.074;
    const LEADER_SPEED = (1 - LEADER_START) / (PROFILE_ARRIVAL - LAUNCH - LAUNCH_RAMP / 2);
    const REPORT_SPEED = 0.84;
    const settled = (t) => smooth(14.26, INTRO_DURATION, t);

    // 固定种子和粒子池使逐点亮起、补充和半途消散的节奏可重现。
    const introParticles = (() => {
      const r = rng(11817);
      const rippleSeeds = [1, 6, 11, 16, 21, 26];
      return Array.from({ length: 48 }, (_, i) => {
        const seed = i < 32;
        const birth = seed ? SEED_START + (LAUNCH - SEED_START) * (i + r() * 0.76) / 32 : 0.045 + (i - 32) * 0.069;
        const ripple = rippleSeeds.includes(i);
        const start = lerp(0.050, 0.148, r());
        const speed = lerp(0.56, 0.91, r());
        const strand = Math.floor(r() * 24);
        const end = r() < 0.56 ? lerp(0.32, 0.78, r()) : 1.12;
        const phase = r() * Math.PI * 2;
        const twist = lerp(1.3, 3.8, r());
        const amplitude = lerp(0.55, 1, r());
        const size = lerp(5, 14, r() ** 1.6);
        const light = lerp(0.24, 0.93, r() ** 1.4);
        const heat = r();
        const tint = heat < 0.32 ? WARM : heat < 0.72 ? MOON : SILVER;
        return { seed, birth, ripple, origin: null, start, speed, strand, end, phase, twist, amplitude,
          size: ripple ? Math.max(13, size) : size, light: ripple ? Math.max(0.9, light) : light, tint };
      });
    })();

    // 三次平滑速度曲线的积分，确保每段衔接处位置与速度连续。
    function rampArea(t) { return t ** 3 * (1 - t * 0.5); }

    function slowMotionTravel(t) {
      const down = Math.min(t, SLOW_RAMP);
      const hold = clamp(t - SLOW_RAMP, 0, SLOW_HOLD);
      const recovery = Math.max(0, t - SLOW_RAMP - SLOW_HOLD);
      const up = Math.min(recovery, SLOW_RELEASE);
      return down - (1 - SLOW_SPEED) * SLOW_RAMP * rampArea(down / SLOW_RAMP)
        + SLOW_SPEED * (hold + up) + (1 - SLOW_SPEED) * SLOW_RELEASE * rampArea(up / SLOW_RELEASE)
        + Math.max(0, recovery - SLOW_RELEASE);
    }

    function introTimeScale(t) {
      const after = t - PROFILE_ARRIVAL;
      const down = smooth(0, SLOW_RAMP, after);
      const up = smooth(SLOW_RAMP + SLOW_HOLD, SLOW_RAMP + SLOW_HOLD + SLOW_RELEASE, after);
      return 1 - (1 - SLOW_SPEED) * (down - up);
    }

    function introTravel(t) {
      if (t >= PROFILE_ARRIVAL) return 1 - LEADER_START + LEADER_SPEED * slowMotionTravel(t - PROFILE_ARRIVAL);
      const elapsed = Math.max(0, t - LAUNCH);
      return LEADER_SPEED * (elapsed < LAUNCH_RAMP
        ? LAUNCH_RAMP * rampArea(elapsed / LAUNCH_RAMP) : elapsed - LAUNCH_RAMP / 2);
    }

    // 节点之间平滑校正领航星的位置，穿过三个锚点时保持相同速度。
    function introLeaderU(t, travel, proposalU) {
      const vaultOffset = VAULT_U - (LEADER_START + introTravel(VAULT_ARRIVAL));
      const proposalOffset = proposalU - (LEADER_START + introTravel(PROPOSAL_ARRIVAL));
      return LEADER_START + travel
        + vaultOffset * smooth(LAUNCH + LAUNCH_RAMP, VAULT_ARRIVAL, t)
        + (proposalOffset - vaultOffset) * smooth(VAULT_ARRIVAL, PROPOSAL_ARRIVAL, t)
        - proposalOffset * smooth(PROPOSAL_ARRIVAL, PROFILE_ARRIVAL, t);
    }

    function drawIntroParticles(travel, strength) {
      const t = introElapsed;
      const launch = smooth(LAUNCH, LAUNCH + 0.68, t);
      const clock = t < PROFILE_ARRIVAL ? t : PROFILE_ARRIVAL + slowMotionTravel(t - PROFILE_ARRIVAL);
      for (const p of introParticles) {
        const age = p.seed ? t - p.birth : (travel - p.birth) / LEADER_SPEED;
        if (age <= 0) continue;
        const u = p.start + (p.seed ? travel : travel - p.birth) * p.speed;
        if (u >= p.end) continue;
        const strand = strands[p.strand % strands.length];
        const [alongX, alongY] = pointAt(strand.pts, Math.min(1, u));
        const x = alongX + Math.max(0, u - 1) * W * 0.64;
        // 两个相反绕向叠加一层轻跳，沿途穿插，临近侧写时收束。
        const orbit = p.phase + u * 21 - clock * p.twist;
        const loop = Math.sin(orbit) * 0.76 + Math.cos(orbit * 1.81 + p.phase) * 0.24;
        const leap = Math.sin(clock * 4.5 + u * 35 + p.phase * 2);
        const scale = Math.min(34, H * 0.048) * (1 - smooth(0.77, 1, u));
        const bob = (loop * lerp(0.13, 0.93, launch) + leap * launch * 0.18) * scale * p.amplitude;
        const y = alongY + bob;
        const wake = smooth(0, p.seed ? 0.19 : 0.5, age);
        const fade = 1 - smooth(p.end - 0.13, p.end, u);
        const twinkle = 0.91 + 0.09 * Math.sin(clock * 2.6 + p.phase);
        const alpha = wake * fade * twinkle * p.light * strength;
        if (alpha < 0.005) continue;
        if (p.ripple && age < 0.58) {
          p.origin ??= [x / W, y / H];
          drawRipple(p.origin[0] * W, p.origin[1] * H, p.tint, p.size * 2.18, age / 0.58, p.light * strength * 0.68);
        }
        if (launch > 0.02) {
          const tailU = Math.max(p.start, u - 0.037);
          const [tx, ty] = pointAt(strand.pts, Math.min(1, tailU));
          ctx.strokeStyle = p.tint === WARM ? "#DEBA91" : "#BACFEA";
          ctx.lineWidth = p.size * 0.07;
          ctx.globalAlpha = alpha * launch * 0.24;
          ctx.beginPath();
          ctx.moveTo(tx + Math.max(0, tailU - 1) * W * 0.64, ty + bob * 0.64);
          ctx.lineTo(x, y);
          ctx.stroke();
        }
        const flare = smooth(0, 0.13, age) * (1 - smooth(0.13, 0.48, age));
        const r = p.size * (0.70 + flare * 0.34);
        ctx.globalAlpha = Math.min(1, alpha * (1 + flare * 0.29));
        ctx.drawImage(ignitionSprites.get(p.tint), x - r, y - r, r * 2, r * 2);
      }
      ctx.globalAlpha = 1;
    }

    function positionIntroLeader(travel) {
      const t = introElapsed;
      const dot = dots[0];
      const u = introLeaderU(t, travel, dot.u);
      const reporter = t >= PROFILE_ARRIVAL;
      const reportU = slowMotionTravel(Math.max(0, t - PROFILE_ARRIVAL)) * REPORT_SPEED;
      const approach = strands[dot.strand].pts;
      const beam = reporter ? trails[0] : strands[dot.strand];
      introLeader.pts = beam.pts;
      introLeader.incoming = reporter ? approach : null;
      introLeader.end = beam.end;
      introLeader.headU = reporter ? reportU : u;
      introFront = reporter ? headPointAt(beam, reportU)[0] : lerp(G.x0, G.cx, u);
      // 越过节点只登记波纹起点，星辰速度全程由同一条时间曲线决定。
      if (u >= VAULT_U && introHits.vault === Infinity) introHits.vault = t;
      if (u >= dot.u && introHits.proposal === Infinity) introHits.proposal = t;
      if (reportU >= 1 && introHits.report === Infinity) introHits.report = t;
    }

    function drawOpeningRipples(radius, phase) {
      const t = introElapsed;
      const vaultAge = (t - introHits.vault) / 0.92;
      if (vaultAge >= 0 && vaultAge < 1) {
        const anchor = pointAt(strands[dots[0].strand].pts, VAULT_U);
        glowDot(anchor[0], anchor[1], SILVER, 1.15, 11, (1 - vaultAge) * 0.30);
        drawRipple(anchor[0], anchor[1], SILVER, 62, vaultAge, 0.77);
      }
      const dot = dots[0];
      drawRipple(dot.x, dot.y, dot.color, 69, (t - introHits.proposal) / 0.93, 0.79);
      const end = trails[0].end;
      drawRipple(end[0], end[1], MOON, 52, (t - introHits.report) / 0.65, 0.59);
      if (phase <= 0 || phase >= 1) return;
      // 同心的细亮波峰、柔带和尾波使用恒定线宽，越过屏幕时自然消散。
      const strength = smooth(0, 0.095, phase) * (1 - smooth(0.72, 1, phase));
      ctx.beginPath();
      ctx.arc(G.cx, G.cy, radius, 0, Math.PI * 2);
      ctx.strokeStyle = "#AECFF1";
      ctx.globalAlpha = strength * 0.045;
      ctx.lineWidth = 29;
      ctx.stroke();
      ctx.globalAlpha = strength * 0.092;
      ctx.lineWidth = 10;
      ctx.stroke();
      ctx.globalAlpha = strength * 0.58;
      ctx.lineWidth = 1.25;
      ctx.stroke();
      if (radius > 26) {
        ctx.beginPath();
        ctx.arc(G.cx, G.cy, radius - 22, 0, Math.PI * 2);
        ctx.globalAlpha = strength * 0.19;
        ctx.lineWidth = 0.7;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    function paintNight(phase, radius) {
      if (phase === 0) {
        ctx.fillStyle = NIGHT;
        ctx.fillRect(0, 0, W + 1, H + 1);
        return;
      }
      ctx.drawImage(backdrop, 0, 0, backdrop.width / G.dpr, backdrop.height / G.dpr);
      drawStarfield();
      if (phase < 1) {
        // 波前外仍为纯黑，宽而柔的径向过渡跟随同一个扩散半径。
        const fade = ctx.createRadialGradient(G.cx, G.cy, Math.max(0, radius - G.feather), G.cx, G.cy, radius);
        fade.addColorStop(0, "rgba(0,0,0,0)");
        fade.addColorStop(0.52, "rgba(0,0,0,0.45)");
        fade.addColorStop(1, NIGHT);
        ctx.fillStyle = fade;
        ctx.fillRect(0, 0, W + 1, H + 1);
      }
    }

    function render() {
      if (!G) return;
      const t = introElapsed;
      const opening = t < INTRO_DURATION;
      const phase = clamp((t - PROFILE_ARRIVAL) / (WAVE_END - PROFILE_ARRIVAL), 0, 1);
      const radius = phase * G.waveRadius;
      paintNight(phase, radius);
      if (t <= SEED_START) return;
      const focus = currentFocus();
      computeStrands();
      const travel = opening ? introTravel(t) : 0;
      if (opening) positionIntroLeader(travel);
      const light = opening ? smooth(LAUNCH + 0.35, PROFILE_ARRIVAL + 0.35, t) : 1;
      const edge = opening && introHits.report === Infinity ? introFront : W;
      ctx.globalCompositeOperation = "lighter";
      if (t > PROFILE_ARRIVAL) {
        const r = H * 0.36;
        ctx.globalAlpha = smooth(PROFILE_ARRIVAL, PROFILE_ARRIVAL + 0.84, t);
        ctx.drawImage(profileGlow, G.cx - r, G.cy - r, r * 2, r * 2);
        ctx.globalAlpha = 1;
      }
      if (light) {
        const clipped = opening && t < PROFILE_ARRIVAL;
        if (clipped) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, Math.min(G.cx, introFront + W * 0.025), H);
          ctx.clip();
        }
        drawVeils(light);
        drawStrands(light);
        if (clipped) ctx.restore();
      }
      if (t > PROFILE_ARRIVAL) {
        drawOutflows(smooth(PROFILE_ARRIVAL, PROFILE_ARRIVAL + 1.0, t));
        drawTrails(edge);
      }
      const blend = settled(t);
      if (blend > 0) {
        if (!reduced) drawSource(blend);
        drawHeads(blend);
      }
      const proposalLight = opening ? smooth(0, 0.36, t - introHits.proposal) : 1;
      drawDots(focus, proposalLight);
      if (t > PROFILE_ARRIVAL) drawEnds(focus, edge);
      if (opening) {
        drawIntroParticles(travel, 1 - blend);
        const alpha = smooth(SEED_START + 0.04, SEED_START + 0.36, t)
          * lerp(0.76, 0.88, smooth(LAUNCH, VAULT_ARRIVAL, t)) * (1 - blend);
        if (t >= LAUNCH) drawHead(introLeader, MOON, alpha);
        else if (alpha > 0) {
          const head = pointAt(introLeader.pts, introLeader.headU);
          ctx.globalAlpha = alpha;
          ctx.drawImage(ignitionSprites.get(MOON), head[0] - 11, head[1] - 11, 22, 22);
          ctx.globalAlpha = 1;
        }
        drawOpeningRipples(radius, phase);
      } else if (meteors.length) drawMeteors();
      ctx.globalCompositeOperation = "source-over";
      updateGuide();
    }

    function advanceHead(track, travel, ripples) {
      const from = track.headU;
      const to = from + travel;
      if (ripples) {
        for (const node of track.stops) {
          if (from < node.u && to >= node.u && motionTime - node.litAt >= PULSE_DURATION) node.litAt = motionTime;
        }
      }
      track.headU = to >= track.headCycle ? to % track.headCycle : to;
    }

    function updateEffects(dt) {
      if (!dt) return;
      motionTime += dt;
      if (introElapsed < INTRO_DURATION) {
        const before = introElapsed;
        if (introFast) {
          introFast.elapsed += dt;
          const progress = smooth(0, introFast.duration, introFast.elapsed);
          introElapsed = Math.max(before, lerp(introFast.from, INTRO_DURATION, progress));
        } else introElapsed = Math.min(INTRO_DURATION, before + dt);
        if (before < UI_REVEAL && introElapsed >= UI_REVEAL) sky.classList.add("sky-intro-lit");
        if (introElapsed === INTRO_DURATION) finishIntro();
      } else {
        if (meteors.length && motionTime - meteors[0].born >= meteors[0].life) meteors.shift();
        if (motionTime >= nextMeteor) {
          const meteor = meteors.length < 2 ? spawnMeteor() : null;
          if (meteor) meteors.push(meteor);
          nextMeteor = motionTime + lerp(2.5, 6, Math.random());
        }
      }
    }

    // ---------------- 动画循环（切页 / 隐藏即暂停）
    function step(focusTarget, dt) {
      const k = reduced ? 1 : Math.min(1, dt * 4.2);
      for (const z of Object.keys(weights)) {
        const target = !focusTarget ? 1 : focusTarget.zone === z ? 1.6 : 0.42;
        weights[z] += (target - weights[z]) * k;
      }
      const wantHi = focusTarget && focusTarget.zone === "proposals" && focusTarget.key != null && focusTarget.key >= 0;
      if (wantHi) {
        const d = dots.find((x) => x.index === focusTarget.key);
        if (d) hiStrand = d.strand;
      }
      hiAmt += ((wantHi ? 1 : 0) - hiAmt) * k;
      if (hiAmt < 0.01 && !wantHi) hiStrand = -1;
      if (introElapsed < INTRO_DURATION) timeScale = introTimeScale(introElapsed);
      else timeScale += ((focusTarget ? 0.32 : 1) - timeScale) * Math.min(1, dt * 2.5);
      if (!reduced) {
        time += dt * timeScale;
        const damping = 1 - Math.exp(-dt * 5.5);
        parallaxX = lerp(parallaxX, mouseX, damping);
        parallaxY = lerp(parallaxY, mouseY, damping);
      }
    }

    function frame(ts) {
      raf = 0;
      const dt = lastTs ? (ts - lastTs) / 1000 : 0;
      lastTs = ts;
      // 波动限步以防跳动，开场与绽放按真实帧间隔结束。
      updateEffects(dt);
      const frameStep = Math.min(0.05, dt);
      step(currentFocus(), frameStep);
      const travel = frameStep * timeScale;
      const ripples = introElapsed >= INTRO_DURATION;
      for (const s of strands) advanceHead(s, travel * s.headSpeed, ripples);
      for (const t of trails) advanceHead(t, travel * t.headSpeed, ripples);
      render();
      if (running && !reduced && !document.hidden) raf = requestAnimationFrame(frame);
    }

    function drawOnce() {
      if (!G) return;
      step(currentFocus(), reduced ? 1 : 0);
      render();
    }

    function start() {
      running = true;
      if (reduced && sky.classList.contains("sky-intro")) finishIntro();
      if (!reduced && introElapsed === INTRO_DURATION && nextMeteor === Infinity) {
        nextMeteor = motionTime + lerp(2.5, 6, Math.random());
      }
      if (document.hidden) return;
      if (reduced) { drawOnce(); return; }
      if (!raf) {
        lastTs = 0;
        raf = requestAnimationFrame(frame);
      }
    }

    function stop() {
      running = false;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      if (sky.classList.contains("sky-intro")) finishIntro(true);
    }

    // ---------------- 尺寸 / 高清适配
    function resize() {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (W === rect.width && H === rect.height && G?.dpr === dpr) return;
      W = rect.width;
      H = rect.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      const cx = W * 0.715, cy = H * 0.545;
      const feather = clamp(H * 0.13, 44, 126);
      G = { cx, cy, x0: -W * 0.03, dpr, feather,
        waveRadius: Math.hypot(Math.max(cx, W - cx), Math.max(cy, H - cy)) + feather };
      if (strands.length) prepareStrands();
      else {
        buildStrands();
        buildDots();
      }
      meteors.length = 0;
      paintBackdrop(dpr);
      buildOutflows();
      prepareBrushes();
      buildTrails();
      if (!document.hidden && (running || !document.body.classList.contains("is-room"))) drawOnce();
      buildOverlay();
    }

    // ---------------- 叠加层（SVG 文字 + 柔弧引导线）
    function labelGroup(zone, x, y, text, dotClass, numeric) {
      return svg("g", { class: "ov-group sky-reveal", data: { zone } },
        svg("circle", { class: `ov-dot ${dotClass || ""}`.trim(), cx: x.toFixed(1), cy: (y - 5).toFixed(1), r: 2 }),
        svg("text", { class: `ov-label ${numeric ? "ov-label-num" : ""}`.trim(), x: (x + 12).toFixed(1), y: y.toFixed(1), text }));
    }

    function reportLabel(rep) {
      if (!rep) return "晨报";
      return `${dotDate(rep.date)} ${REPORT_KIND[rep.kind].node}`;
    }

    function buildOverlay() {
      if (!G) return;
      overlay.setAttribute("viewBox", `0 0 ${W.toFixed(0)} ${H.toFixed(0)}`);
      const pc = data.proposals.length;
      const proposalLabel = data.proposalsError ? "提案 · 读取异常" : pc ? `提案 · ${two(pc)}` : "提案 · 已清零";
      groups = [
        labelGroup("vault", W * 0.095, H * 0.29, "库藏", "ov-dot-cool"),
        labelGroup("proposals", W * 0.462, H * 0.448, proposalLabel, pc || data.proposalsError ? "ov-dot-warm" : "", true),
        labelGroup("profile", G.cx - W * 0.012, G.cy - H * 0.07, "侧写", ""),
      ];
      if (trails[0]) {
        groups.push(labelGroup("reports", trails[0].end[0] - W * 0.1, trails[0].end[1] + 5, reportLabel(trails[0].report), "", true));
      }
      card = svg("g", { class: "ov-card" });
      fill(overlay, ...groups, card);
      shownKey = "";
      guide = null;
      syncOverlay();
    }

    function focusKey(f) {
      return f ? `${f.zone}:${f.key == null ? "" : f.key}` : "";
    }

    function currentFocus() {
      return navFocus || pointerFocus;
    }

    function syncOverlay() {
      const f = currentFocus();
      overlay.classList.toggle("has-focus", !!f);
      for (const g of groups) g.classList.toggle("is-lit", !!f && g.dataset.zone === f.zone);
      for (const b of nav) b.classList.toggle("is-lit", !!f && b.dataset.zone === f.zone);
      document.body.classList.toggle("sky-pointer", !!pointerFocus);
      const key = focusKey(f);
      if (key !== shownKey) {
        shownKey = key;
        buildCard(f);
      }
      if (reduced && running && !document.hidden) drawOnce();
    }

    function cardLines(x, y, rows) {
      const g = svg("g", { class: "ov-card-text" });
      let cy = y;
      for (const row of rows) {
        cy += row.gap || 0;
        const t = svg("text", { class: row.cls, x: x.toFixed(1), y: cy.toFixed(1) });
        if (row.spans) for (const sp of row.spans) t.append(svg("tspan", { class: sp.cls || null, text: sp.text }));
        else t.textContent = row.text;
        g.append(t);
        if (row.cta) {
          row.ctaNode = t;
        }
      }
      return g;
    }

    function buildCard(f) {
      card.replaceChildren();
      card.classList.remove("is-on");
      guide = null;
      if (!f || !G) return;
      let rows = [];
      let anchor = null;
      let at = [0, 0];
      let side = "right";
      let cool = false;
      if (f.zone === "vault") {
        cool = true;
        const k = Math.round((strands.length - 1) * 0.3);
        anchor = () => pointAt(strands[k].pts, 0.2);
        at = [W * 0.17, H * 0.12];
        rows = [
          { cls: "ov-kicker ov-kicker-cool", text: "库藏 · 记忆库与冷库" },
          { cls: "ov-title", text: `活跃 ${num(data.active)} 条 / 待溯 ${num(data.backfill)} 份`, gap: 30 },
          { cls: "ov-line", text: `项目卡 ${num(data.projects)} · 待整理 ${num(data.inbox)} · 冷库 ${num(data.archive)}`, gap: 24 },
          { cls: "ov-cta", text: "潜入库藏 →", gap: 34, cta: true },
        ];
      } else if (f.zone === "proposals") {
        const d = dots.find((x) => x.index === (f.key == null ? (data.proposals.length ? 0 : -1) : f.key)) || dots[0];
        const idx = d ? d.index : -1;
        anchor = () => {
          const live = dots.find((x) => x.index === idx);
          return live ? [live.x, live.y] : [W * 0.5, H * 0.5];
        };
        const base = d ? [d.x, d.y] : [W * 0.5, H * 0.5];
        at = [Math.min(base[0] + W * 0.085, W * 0.66), clamp(base[1] - H * 0.27, H * 0.13, H * 0.5)];
        const p = idx >= 0 ? data.proposals[idx] : null;
        if (p) {
          const title = wrapUnits(p.title, 19, 2);
          rows = [
            { cls: "ov-kicker", text: `待审提案 · ${String(p.created_at || "").slice(0, 10)}` },
            ...title.map((t, i) => ({ cls: "ov-title", text: t, gap: i ? 26 : 30 })),
            { cls: "ov-line", text: `目标 ${p.target_file || "核心档案"}${p.source_agent ? ` · 来自 ${p.source_agent}` : ""}`, gap: 24 },
            { cls: "ov-cta", text: "潜入静室审阅 →", gap: 34, cta: true },
          ];
          if (data.proposals.length > 1) rows.splice(rows.length - 1, 0, { cls: "ov-line", text: `共 ${two(data.proposals.length)} 条待审`, gap: 20 });
        } else {
          rows = [
            { cls: "ov-kicker", text: data.proposalsError ? "提案" : "提案 · 已清零" },
            { cls: "ov-title", text: data.proposalsError ? "待审读取异常" : "暂无待审核心提案", gap: 30 },
            { cls: "ov-cta", text: "进入提案静室 →", gap: 34, cta: true },
          ];
        }
      } else if (f.zone === "profile") {
        anchor = () => [G.cx, G.cy];
        at = [G.cx + W * 0.06, G.cy + H * 0.1];
        const core = CORE_META.map((m) => {
          const hit = data.core.find((c) => c.file === m.file);
          return { cls: "ov-line", gap: 22, spans: [
            { cls: "ov-line-strong", text: `${m.label}  ` },
            { text: `${m.file} · ${hit ? num(hit.chars) : "—"} 字` },
          ] };
        });
        rows = [
          { cls: "ov-kicker", text: "侧写 · 四份核心档案" },
          ...core.map((r, i) => (i ? r : { ...r, gap: 28 })),
          { cls: "ov-cta", text: "进入编辑室 →", gap: 34, cta: true },
        ];
      } else if (f.zone === "reports") {
        side = "left";
        const j = f.key == null ? 0 : f.key;
        const t = trails[j] || trails[0];
        const rep = t && t.report;
        anchor = () => (t ? t.end : [W * 0.9, H * 0.2]);
        at = [W * 0.54, H * 0.14];
        const periodReport = rep ? data.periodReports[repKey(rep)] : null;
        const summary = periodReport?.summary ? wrapUnits(periodReport.summary, 25, 2) : [];
        rows = rep ? [
          { cls: "ov-kicker", text: `${reportLabel(rep)}${periodReport?.coverage ? ` · 覆盖 ${periodReport.coverage}` : ""}` },
          { cls: "ov-title", text: wrapUnits(rep.title, 19, 1)[0] || rep.title, gap: 30 },
          ...(summary.length
            ? summary.map((s, i) => ({ cls: "ov-line", text: s, gap: i ? 20 : 24 }))
            : [{ cls: "ov-line", text: `${REPORT_KIND[rep.kind].teaser} · ${kb(rep.bytes)}`, gap: 24 }]),
          { cls: "ov-cta", text: "阅读长文 →", gap: 34, cta: true },
        ] : [
          { cls: "ov-kicker", text: "晨报" },
          { cls: "ov-title", text: "暂无晨报", gap: 30 },
          { cls: "ov-cta", text: "进入阅读室 →", gap: 34, cta: true },
        ];
      }
      const text = cardLines(at[0], at[1], rows);
      const path = svg("path", { class: `ov-guide ${cool ? "ov-guide-cool" : ""}`.trim(), pathLength: 1 });
      const tip = svg("circle", { class: `ov-dot ${cool ? "ov-dot-cool" : "ov-dot-warm"}`, r: 1.6, cx: 0, cy: 0 });
      card.append(path, tip, text);
      // 测量文字，算出引导线落点与 CTA 细下划线
      let box;
      try { box = text.getBBox(); } catch (_) { box = { x: at[0], y: at[1] - 12, width: 260, height: 120 }; }
      const ctaRow = rows.find((r) => r.cta);
      if (ctaRow && ctaRow.ctaNode) {
        let w = 90;
        try { w = ctaRow.ctaNode.getComputedTextLength(); } catch (_) { /* 未渲染时用默认宽度 */ }
        const y = Number(ctaRow.ctaNode.getAttribute("y")) + 8;
        card.append(svg("line", { class: "ov-cta-line", x1: at[0], y1: y, x2: (at[0] + w).toFixed(1), y2: y }));
      }
      const attach = side === "left" ? [box.x + box.width + 16, box.y + 8] : [box.x - 14, box.y + box.height * 0.42];
      tip.setAttribute("cx", attach[0].toFixed(1));
      tip.setAttribute("cy", attach[1].toFixed(1));
      guide = { path, anchor, attach, last: null, updatedAt: -Infinity };
      updateGuide();
      card.classList.add("is-on");
    }

    function updateGuide() {
      if (!guide) return;
      const now = performance.now();
      if (now - guide.updatedAt < 80) return;
      const a = guide.anchor();
      if (guide.last && Math.hypot(a[0] - guide.last[0], a[1] - guide.last[1]) < 2) return;
      guide.last = a;
      guide.updatedAt = now;
      const b = guide.attach;
      const cx = b[0] - (b[0] - a[0]) * 0.22;
      const cy = a[1];
      guide.path.setAttribute("d", `M${a[0].toFixed(1)} ${a[1].toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${b[0].toFixed(1)} ${b[1].toFixed(1)}`);
    }

    // ---------------- 命中检测：四段直接悬停 + 点击潜入
    function hitTest(x, y, activate = false) {
      if (!G || (!activate && introElapsed < INTRO_DURATION && (introElapsed < LAUNCH || x > introFront + 12))) return null;
      for (const d of dots) if (Math.hypot(d.x - x, d.y - y) < 15) return { zone: "proposals", key: d.index };
      for (let j = 0; j < trails.length; j++) {
        const t = trails[j];
        if (t.report && Math.hypot(t.end[0] - x, t.end[1] - y) < 16) return { zone: "reports", key: j };
      }
      if (Math.hypot(G.cx - x, G.cy - y) < Math.max(56, H * 0.08)) return { zone: "profile" };
      if (x > G.cx + 24 && y < G.cy + 12) {
        for (let j = 0; j < trails.length; j++) {
          const pts = trails[j].pts;
          for (let i = 0; i < pts.length; i += 4) {
            if (Math.hypot(pts[i] - x, pts[i + 1] - y) < 20) return { zone: "reports", key: trails[j].report ? j : 0 };
          }
        }
      }
      if (x < G.cx - 8 && strands.length) {
        const u = clamp((x - G.x0) / (G.cx - G.x0), 0, 1);
        let lo = Infinity;
        let hi = -Infinity;
        for (const s of strands) {
          const sy = pointAt(s.pts, u)[1];
          lo = Math.min(lo, sy);
          hi = Math.max(hi, sy);
        }
        if (y > lo - 16 && y < hi + 16) {
          if (u < 0.43) return { zone: "vault" };
          if (x > G.cx - W * 0.055) return { zone: "profile" };
          return { zone: "proposals", key: null };
        }
      }
      return null;
    }

    function setPointer(f) {
      if (focusKey(f) === focusKey(pointerFocus)) return;
      pointerFocus = f;
      syncOverlay();
    }

    function targetHash(f) {
      if (!f) return null;
      if (f.zone === "vault") return "#/vault";
      if (f.zone === "profile") return "#/profile";
      if (f.zone === "proposals") {
        const p = f.key != null && f.key >= 0 ? data.proposals[f.key] : null;
        return p ? `#/proposals/${enc(p.proposal_id)}` : "#/proposals";
      }
      if (f.zone === "reports") {
        const t = trails[f.key == null ? 0 : f.key];
        const rep = t && t.report;
        return rep ? `#/reports/${rep.date}/${rep.kind}` : "#/reports";
      }
      return null;
    }

    sky.addEventListener("pointermove", (e) => {
      if (reduced || e.pointerType !== "mouse" || !G) return;
      mouseX = clamp(e.clientX / W * 2 - 1, -1, 1);
      mouseY = clamp(e.clientY / H * 2 - 1, -1, 1);
    });
    sky.addEventListener("pointerleave", () => { mouseX = mouseY = 0; });
    sky.addEventListener("click", accelerateIntro);
    canvas.addEventListener("pointermove", (e) => setPointer(hitTest(e.clientX, e.clientY)));
    canvas.addEventListener("pointerleave", () => setPointer(null));
    canvas.addEventListener("click", (e) => {
      const hash = targetHash(hitTest(e.clientX, e.clientY, true));
      if (hash) location.hash = hash;
    });

    for (const btn of nav) {
      const on = () => { navFocus = { zone: btn.dataset.zone, key: null }; syncOverlay(); };
      const off = () => { navFocus = null; syncOverlay(); };
      btn.addEventListener("mouseenter", on);
      btn.addEventListener("focus", on);
      btn.addEventListener("mouseleave", off);
      btn.addEventListener("blur", off);
      btn.addEventListener("click", () => {
        navFocus = null;
        location.hash = targetHash({ zone: btn.dataset.zone, key: null }) || "#/";
      });
    }

    let resizeTimer = 0;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(resize, 80);
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        if (raf) cancelAnimationFrame(raf);
        raf = 0;
      } else if (running) {
        start();
      }
    });

    const onMotion = () => {
      reduced = motion.matches;
      if (reduced) {
        meteors.length = 0;
        mouseX = mouseY = parallaxX = parallaxY = 0;
        motionTime += PULSE_DURATION;
        if (introElapsed < INTRO_DURATION) finishIntro(true);
      }
      if (running) { stop(); start(); }
    };
    if (motion.addEventListener) motion.addEventListener("change", onMotion);

    function setData(next) {
      const needStrands = (next.active !== undefined && next.active !== data.active)
        || (next.projects !== undefined && next.projects !== data.projects);
      const needTrails = next.reports !== undefined && next.reports !== data.reports;
      const needDots = next.proposals !== undefined && next.proposals !== data.proposals;
      Object.assign(data, next);
      if (needStrands || !strands.length) buildStrands();
      if (needStrands || needDots || !dots.length) buildDots();
      if (G) {
        if (needTrails) buildTrails();
        if (running && !document.hidden) drawOnce();
        buildOverlay();
      }
    }

    function clearFocus() {
      navFocus = null;
      pointerFocus = null;
      syncOverlay();
    }

    return { start, stop, resize, setData, clearFocus, accelerateIntro, skipIntro };
  })();

  // =====================================================================
  //  顶部正中搜索
  // =====================================================================
  const Search = (() => {
    const input = $("#sky-search-input");
    const list = $("#sky-search-results");
    let seq = 0;
    let timer = 0;
    let items = [];
    let active = -1;

    function close() {
      seq++;
      clearTimeout(timer);
      list.hidden = true;
      list.replaceChildren();
      items = [];
      active = -1;
      input.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
    }

    function go(item) {
      close();
      input.blur();
      if (item.kind === "doc") {
        Vault.cat = "all";
        $("#vault-q").value = input.value;
        location.hash = `#/vault/doc/${enc(item.doc.id)}`;
      } else {
        location.hash = `#/vault/lineage/${enc(item.project)}`;
      }
    }

    function paint() {
      list.replaceChildren();
      if (!items.length) {
        list.append(el("li", { class: "sr-empty", role: "presentation", text: "没有找到相关记忆或脉络" }));
      }
      items.forEach((item, i) => {
        const id = `sr-${i}`;
        const isDoc = item.kind === "doc";
        const d = item.doc;
        const li = el("li", {
          id, role: "option", class: `sr-item${i === active ? " is-active" : ""}`, "aria-selected": i === active ? "true" : "false",
          on: { click: () => go(item), mousemove: () => { if (active !== i) { active = i; paint(); } } },
        },
        isDoc
          ? [
            el("span", { class: "sr-title", text: d.title || d.id }),
            el("span", { class: "sr-meta", text: [BUCKET[d.bucket] || d.bucket, d.project || "未归属", dashDate(d.updated_at)].filter(Boolean).join(" · ") }),
            d.snippet ? el("span", { class: "sr-snippet", text: d.snippet }) : null,
          ]
          : [
            el("span", { class: "sr-title" }, el("span", { class: "sr-kind", text: "演变脉络" }), item.project),
            el("span", { class: "sr-meta", text: "查看该项目的旧卡 → 定型卡演变链" }),
          ]);
        list.append(li);
      });
      list.hidden = false;
      input.setAttribute("aria-expanded", "true");
      if (active >= 0) input.setAttribute("aria-activedescendant", `sr-${active}`);
      else input.removeAttribute("aria-activedescendant");
      const cur = list.querySelector(".is-active");
      if (cur) cur.scrollIntoView({ block: "nearest" });
    }

    async function run() {
      const q = input.value.trim();
      if (!q) { close(); return; }
      const my = ++seq;
      let res;
      try {
        res = await getJSON(`search?q=${enc(q)}&category=all`);
      } catch (err) {
        if (my !== seq) return;
        fill(list, el("li", { class: "sr-empty", text: err.message }));
        list.hidden = false;
        return;
      }
      if (my !== seq || input.value.trim() !== q) return;
      const lower = q.toLowerCase();
      const projects = lineageProjects();
      const lineage = projects.filter((p) => p.toLowerCase().includes(lower)).slice(0, 2).map((project) => ({ kind: "lineage", project }));
      items = [...(res.items || []).slice(0, 7).map((doc) => ({ kind: "doc", doc })), ...lineage];
      active = items.length ? 0 : -1;
      paint();
    }

    input.addEventListener("input", () => {
      Sky.accelerateIntro();
      clearTimeout(timer);
      timer = setTimeout(run, 140);
    });
    input.addEventListener("focus", () => {
      Sky.accelerateIntro();
      if (input.value.trim()) run();
    });
    input.addEventListener("blur", () => setTimeout(() => { if (document.activeElement !== input) close(); }, 120));
    list.addEventListener("mousedown", (e) => e.preventDefault()); // 保持输入框焦点，点击即潜入
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (!items.length) return;
        active = (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
        paint();
      } else if (e.key === "Enter") {
        e.preventDefault();
        const item = items[active >= 0 ? active : 0];
        if (item) go(item);
        else run();
      } else if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        if (input.value) { input.value = ""; close(); } else { close(); input.blur(); }
      }
    });

    return { close, focus: () => input.focus() };
  })();

  // =====================================================================
  //  静室 · 库藏
  // =====================================================================
  const Vault = {
    cat: "all",
    q: "",
    items: [],
    loadedKey: null,
    selected: null,
    mode: "list",
    project: "",
    docs: new Map(),
    rels: new Map(),
    corrections: new Map(),
    writing: new Set(),
    listSeq: 0,
    docSeq: 0,
    routeSeq: 0,
    dataVersion: 0,
  };

  function paintVaultList() {
    const box = $("#vault-list");
    box.replaceChildren();
    if (!Vault.items.length) {
      const next = Vault.cat === "all" ? "archive" : "all";
      box.append(el("li", { class: "list-more" }, Vault.q ? "没有匹配的记忆，换个说法试试。" : "这个分类暂时是空的。",
        Vault.q ? el("button", { type: "button", class: "list-more-action btn-text",
          text: next === "all" ? "改在全部活跃中搜索" : "查看冷库归档", on: { click: () => {
            Vault.cat = next;
            browseVault();
          } } }) : null));
      return;
    }
    for (const item of Vault.items) {
      const active = item.id === Vault.selected || item.rel_path === Vault.selected;
      box.append(el("li", null, el("a", {
        class: `vl-item${active ? " is-active" : ""}`, href: `#/vault/doc/${enc(item.id)}`, "aria-current": active ? "true" : null,
      },
      el("span", { class: "vl-title" },
        el("span", { class: "vl-title-text", text: item.title || item.id }),
        item.pinned ? el("span", { class: "vl-pin", text: "置顶" }) : null),
      el("span", { class: "vl-meta" },
        el("span", { text: item.project || BUCKET[item.bucket] || item.bucket }),
        el("span", { text: dashDate(item.updated_at) }),
        item.project ? el("span", { text: BUCKET[item.bucket] || item.bucket }) : null,
        item.status === "superseded" ? el("span", { class: "vl-status-superseded", text: "已过时" }) : null,
        item.bucket === "archive" || item.status === "archived" ? el("span", { text: "冷库" }) : null,
        item.valid_until ? el("span", null, validityBadge(item)) : null))));
    }
    if (Vault.items.length >= 40) box.append(el("li", { class: "list-more", text: "仅列出前 40 条，可用上方搜索收窄范围。" }));
  }

  async function loadVaultList() {
    const key = `${Vault.cat}|${Vault.q}`;
    const my = ++Vault.listSeq;
    if (Vault.loadedKey === key) {
      paintVaultList();
      return Vault.items;
    }
    Vault.loadedKey = null;
    fill($("#vault-list"), el("li", { class: "skeleton", text: "正在读取记忆…" }));
    try {
      const res = await getJSON(`search?q=${enc(Vault.q)}&category=${enc(Vault.cat)}`);
      if (my !== Vault.listSeq) return null;
      if (res.index_error) toast("索引刷新失败", res.index_error);
      Vault.items = res.items || [];
      if (!res.index_error) Vault.loadedKey = key;
      paintVaultList();
      return res.index_error ? null : Vault.items;
    } catch (err) {
      if (my !== Vault.listSeq) return null;
      Vault.items = [];
      fill($("#vault-list"), el("li", { class: "list-more", text: err.message }));
      return null;
    }
  }

  function timelineNode(card, role) {
    const kids = [
      el("span", { class: "tl-dot" }),
      el("span", { class: "tl-date", text: dotDate(card.date || card.updated_at) || "—" }),
      el("span", { class: "tl-title", text: card.title || card.id }),
      el("span", { class: "tl-tag", text: role === "current" ? "当前" : role === "new" ? "新卡" : card.status === "superseded" ? "旧卡" : "前序" }),
    ];
    const cls = `tl-node${role === "current" ? " is-current" : role === "new" ? " is-new" : ""}`;
    return role === "current"
      ? el("div", { class: cls }, kids)
      : el("a", { class: cls, href: `#/vault/doc/${enc(card.id)}`, title: card.title }, kids);
  }

  function relatedDocs(items) {
    if (!items.length) return null;
    return el("ul", { class: "related" }, items.map((c) => el("li", null,
      el("a", { class: "related-item", href: `#/vault/doc/${enc(c.id)}` },
        el("span", { class: "related-kind", text: BUCKET[c.bucket] || c.bucket }),
        el("span", { text: c.title || c.id }),
        el("span", { class: "meta", text: [c.project, dashDate(c.date)].filter(Boolean).join(" · ") })))));
  }

  function legacyDocRelations(doc) {
    const rel = doc.relations || {};
    const older = [...(rel.supersedes || [])].sort((a, b) => String(a.date).localeCompare(String(b.date)));
    const newer = [...(rel.superseded_by || [])].sort((a, b) => String(a.date).localeCompare(String(b.date)));
    const shownOlder = older.slice(-4);
    const cur = { id: doc.id, title: doc.title, date: (doc.updated_at || "").slice(0, 10) };
    const related = relatedDocs(rel.related || []);
    const lineage = older.length || newer.length
      ? el("ol", { class: "timeline" },
        older.length > shownOlder.length ? el("li", null, el("div", { class: "tl-node" }, el("span", { class: "tl-dot" }), el("span", { class: "tl-date", text: "…" }), el("span", { class: "tl-title", text: `更早 ${older.length - shownOlder.length} 张` }))) : null,
        shownOlder.map((c) => el("li", null, timelineNode(c, "old"))),
        el("li", null, timelineNode(cur, "current")),
        newer.map((c) => el("li", null, timelineNode(c, "new"))))
      : el("p", { class: "meta", text: "这条记忆还没有演变链：它既未合并旧卡，也未被新卡取代。" });

    return [
      el("h2", { class: "section-title" }, "演变与关联脉络", el("span", { class: "meta", text: `前序 ${older.length} · 后继 ${newer.length} · 关联 ${(rel.related || []).length}` })),
      lineage,
      related ? el("div", { class: "related-wrap" }, el("p", { class: "meta", text: "关联记忆" }), related) : null,
    ];
  }

  function docLinks(doc) {
    if (!doc.links) return legacyDocRelations(doc);

    const successors = new Map((doc.links.superseded_by || []).map((link) => [link.id, link]));
    for (const link of doc.relations?.superseded_by || []) {
      if (!successors.has(link.id)) successors.set(link.id, link);
    }
    const groups = [
      ["outgoing", "关联引用"],
      ["backlinks", "被以下记忆引用"],
      ["supersedes", "替代了旧记忆"],
      ["superseded_by", "已被新记忆替代"],
    ];
    const explicitIds = new Set();
    const sections = [];
    for (const [key, label] of groups) {
      const links = key === "superseded_by" ? [...successors.values()] : (doc.links[key] || []);
      if (!links.length) continue;
      const rows = links.map((link) => {
        explicitIds.add(link.id);
        const kind = key === "outgoing" ? (link.link_type === "wikilink" ? "双链" : "关联") : null;
        return el("li", null, el("a", { class: "related-item", href: `#/vault/doc/${enc(link.id)}` },
          el("span", { text: link.title || link.id }),
          kind ? el("span", { class: `related-kind${link.link_type === "related" ? " warm" : ""}`, text: kind }) : null));
      });
      sections.push(el("section", { class: "doc-link-group" },
        el("h3", { text: label }), el("ul", { class: "related" }, rows)));
    }
    const recommendations = relatedDocs((doc.relations?.related || []).filter((c) => !explicitIds.has(c.id)));
    if (!sections.length) return recommendations ? [el("h2", { class: "section-title", text: "关联记忆" }), recommendations] : null;

    return el("section", { class: "doc-links", "aria-labelledby": "doc-links-heading" },
      el("h2", { class: "section-title", id: "doc-links-heading", text: "关联脉络" }),
      sections,
      recommendations ? el("section", { class: "doc-link-group" }, el("h3", { text: "更多关联记忆" }), recommendations) : null);
  }

  function invalidateVaultData() {
    // 旧卡也可能出现在其他详情的关联中。
    Vault.dataVersion++;
    Vault.docs.clear();
    Vault.rels.clear();
    Vault.loadedKey = null;
    Vault.listSeq++;
  }

  function correctionSearchSummary(receipt, items) {
    if (items === null) return `「${receipt.q}」复查未完成，可以重试。`;
    const oldVisible = receipt.oldId !== receipt.docId && items.some((item) => item.id === receipt.oldId);
    const oldEntry = receipt.oldId === receipt.docId ? "" : oldVisible ? "，列表仍显示旧卡" : "，本次列表未显示旧卡";
    const current = items.some((item) => item.id === receipt.docId) ? "列表中已显示更正后的卡片" : "本次列表未包含更正后的卡片";
    return `「${receipt.q}」复查完成${oldEntry}。${current}。`;
  }

  function correctionReceipt(id) {
    const receipt = Vault.corrections.get(id);
    if (!receipt) return null;
    const summary = el("p", { class: "meta", text: receipt.summary });
    const check = receipt.q ? el("button", { type: "button", class: "btn-text", text: "用原词复查召回",
      on: { click: async () => {
        check.disabled = true;
        summary.textContent = "正在复查原检索词…";
        clearTimeout(vaultSearchTimer);
        $("#vault-q").value = Vault.q = receipt.q;
        Vault.cat = receipt.cat;
        paintVaultBar();
        Vault.loadedKey = null;
        const items = await loadVaultList();
        summary.textContent = receipt.summary = correctionSearchSummary(receipt, items);
        check.disabled = false;
      } } }) : null;
    return el("div", { class: "vault-correction-receipt" },
      el("div", { role: "status" }, el("p", { text: receipt.message }), summary), check);
  }

  function correctionPanel(doc, actions) {
    const content = el("textarea", { class: "editor", rows: 7, spellcheck: "false" });
    // 项目正文含自动生成的现况与旧版本，不能预填成新事实。
    const initial = doc.bucket === "projects" ? "" : (doc.body ?? "");
    content.value = initial;
    const title = el("input", { class: "editor", type: "text", placeholder: "留空时从新正文生成" });
    const reason = el("input", { class: "editor", type: "text" });
    const feedback = el("p", { class: "action-error", role: "alert" });
    const submit = el("button", { type: "submit", class: "btn-line", text: "保存更正" });
    const cancel = el("button", { type: "button", class: "btn-text", text: "取消", on: { click: () => {
      panel.hidden = true;
      trigger.setAttribute("aria-expanded", "false");
      content.value = initial;
      title.value = reason.value = "";
      feedback.textContent = "";
      trigger.focus();
    } } });
    const panel = el("form", { class: "vault-correction", id: "vault-correction", hidden: true },
      el("label", null, "新标题（可选）", title),
      el("label", null, "新结论/正确正文", content),
      el("label", null, "更正原因（可选）", reason),
      el("div", { class: "actions" }, submit, cancel), feedback);
    const trigger = el("button", { type: "button", class: "btn-text", text: "更正这条",
      disabled: Vault.writing.has(doc.id), "aria-expanded": "false", "aria-controls": panel.id,
      on: { click: () => {
        panel.hidden = false;
        trigger.setAttribute("aria-expanded", "true");
        content.focus({ preventScroll: true });
        content.scrollIntoView({ block: "nearest" });
      } } });
    panel.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (Vault.writing.has(doc.id)) return;
      if (!content.value.trim()) {
        feedback.textContent = "更正后的正文不能为空。";
        content.focus();
        return;
      }
      const { q, cat, routeSeq } = Vault;
      const hash = location.hash;
      const buttons = [...actions.querySelectorAll("button"), submit, cancel];
      Vault.writing.add(doc.id);
      setBusy(buttons, true);
      content.readOnly = title.readOnly = reason.readOnly = true;
      feedback.textContent = "";
      let result;
      try {
        result = await postJSON(`/api/doc/${enc(doc.id)}/correct`, { title: title.value.trim(), content: content.value, reason: reason.value.trim() });
      } catch (err) {
        feedback.textContent = err.message;
        if (!feedback.isConnected || currentRoom !== "vault" || Vault.mode !== "list") toast("更正未完成", err.message, true);
      } finally {
        Vault.writing.delete(doc.id);
        setBusy(buttons, false);
        content.readOnly = title.readOnly = reason.readOnly = false;
      }
      if (!result) return;

      invalidateVaultData();
      const receipt = { q, cat, docId: result.doc_id, oldId: result.old_id, message: result.message };
      Vault.corrections.delete(doc.id);
      Vault.corrections.set(result.doc_id, receipt);
      const reading = currentRoom === "vault" && Vault.mode === "list";
      const selected = Vault.selected;
      const sameDoc = selected === doc.id || selected === doc.rel_path;
      if (reading && sameDoc && (location.hash === `#/vault/doc/${enc(selected)}`
        || (location.hash === hash && Vault.routeSeq === routeSeq))) {
        history.replaceState(history.state, "", `#/vault/doc/${enc(result.doc_id)}`);
        await showVault(["doc", result.doc_id], receipt);
      } else {
        toast(result.message);
        if (reading) await loadVaultList();
        else if (currentRoom === "vault" && Vault.mode === "lineage") await showLineage();
      }
      refreshOverview().catch(() => {});
    });
    if (actions.childElementCount) actions.append(el("span", { class: "action-sep", "aria-hidden": "true" }));
    actions.append(trigger);
    return panel;
  }

  function renderDoc(doc) {
    const box = $("#vault-detail");
    const statusText = doc.status === "superseded" ? "已过时" : doc.bucket === "archive" || doc.status === "archived" ? "冷库" : null;
    const actions = el("div", { class: "actions" });
    const addAction = (kind, label, confirmation, title) => {
      if (actions.childElementCount) actions.append(el("span", { class: "action-sep", "aria-hidden": "true" }));
      actions.append(el("button", {
        type: "button", class: "btn-text", text: label, title, disabled: Vault.writing.has(doc.id),
        on: { click: () => writeDoc(kind, doc, actions, confirmation) },
      }));
    };
    if (doc.can_pin) addAction("pin", doc.pinned ? "取消置顶" : "置顶", null,
      doc.pinned ? null : "保留在活跃库，不自动沉降");
    if (doc.can_supersede) addAction("supersede", "标记过时", "确定标记过时？这条记忆将退出正常召回。");
    if (doc.can_archive) addAction("archive", "归档至冷库", "确定将这条记忆移至冷库？之后可从冷库捞回。");
    if (doc.can_reactivate) addAction("reactivate", "从冷库捞回");
    const correction = doc.can_correct !== false && doc.status === "active" && ["projects", "episodic"].includes(doc.bucket)
      ? correctionPanel(doc, actions) : null;

    fill(box,
      metaLine([
        BUCKET[doc.bucket] || doc.bucket,
        doc.project || "未归属项目",
        doc.source_agent ? `来自 ${doc.source_agent}` : null,
        `更新于 ${stamp(doc.updated_at)}`,
        `工具读取 ${num(doc.hit_count)} 次`,
        doc.pinned ? el("span", { class: "warm", text: "已置顶", title: "保留在活跃库，不自动沉降" }) : null,
        statusText ? el("span", { class: "cool", text: statusText }) : null,
        validityBadge(doc),
      ]),
      el("h1", { text: doc.title || doc.id }),
      (doc.tags || []).length ? el("div", { class: "tags" }, doc.tags.slice(0, 10).map((t) => el("span", { class: "tag", text: t }))) : null,
      el("hr", { class: "reader-rule" }),
      el("div", { class: "prose" }, renderMarkdown(doc.body || "（正文为空）")),
      correctionReceipt(doc.id),
      actions.childElementCount ? actions : null,
      correction,
      docLinks(doc),
    );
  }

  async function writeDoc(kind, doc, actions, confirmation) {
    if (Vault.writing.has(doc.id) || (confirmation && !window.confirm(confirmation))) return;
    Vault.writing.add(doc.id);
    setBusy(actions.querySelectorAll("button"), true);
    let result;
    try {
      result = await postJSON("/api/doc/" + kind, { id: doc.id });
    } catch (err) {
      toast("操作未完成", err.message, true);
    } finally {
      Vault.writing.delete(doc.id);
      setBusy(actions.querySelectorAll("button"), false);
    }
    const selected = Vault.selected;
    const reading = currentRoom === "vault" && Vault.mode === "list";
    if (!result) {
      if (reading && !actions.isConnected && Vault.docs.get(selected)?.id === doc.id) await openDoc(selected);
      return;
    }

    invalidateVaultData();
    toast(kind === "pin" && result.doc?.pinned ? "已置顶，保留在活跃库，不自动沉降。" : result.message);
    if (reading) {
      const moved = selected === doc.rel_path && result.doc?.rel_path !== doc.rel_path;
      if (moved && location.hash === `#/vault/doc/${enc(selected)}`) {
        history.replaceState(history.state, "", `#/vault/doc/${enc(doc.id)}`);
      }
      if (selected) await openDoc(moved ? doc.id : selected);
      if (currentRoom === "vault" && Vault.mode === "list") await loadVaultList();
    } else if (currentRoom === "vault") {
      await showLineage();
    }
    refreshOverview().catch(() => {});
  }

  async function openDoc(id) {
    Vault.selected = id;
    if (Vault.loadedKey !== null) paintVaultList();
    const box = $("#vault-detail");
    const my = ++Vault.docSeq;
    const routeSeq = Vault.routeSeq;
    const current = () => my === Vault.docSeq && routeSeq === Vault.routeSeq && currentRoom === "vault" && Vault.mode === "list";
    const version = Vault.dataVersion;
    let doc = Vault.docs.get(id);
    if (!doc) {
      fill(box, el("p", { class: "skeleton", text: "正在展开这条记忆…" }));
      try {
        doc = (await getJSON(`doc?id=${enc(id)}`)).doc;
      } catch (err) {
        if (!current()) return;
        if (version !== Vault.dataVersion) return openDoc(id);
        fill(box, correctionReceipt(id), el("div", { class: "reader-empty" }, "没能打开这条记忆。",
          el("span", { class: "meta", text: err.message }),
          el("button", { type: "button", class: "btn-text", text: "重新读取", on: { click: () => openDoc(id) } })));
        return;
      }
      if (version !== Vault.dataVersion) {
        if (current()) return openDoc(id);
        return;
      }
      Vault.docs.set(id, doc);
    }
    if (current()) renderDoc(doc);
  }

  function buildChains(rel) {
    const nodes = new Map((rel.nodes || []).map((n) => [n.id, n]));
    const sup = (rel.edges || []).filter((e) => e.type === "supersedes" && nodes.has(e.source) && nodes.has(e.target));
    const targets = new Set(sup.map((e) => e.target));
    const out = new Map();
    for (const e of sup) {
      if (!out.has(e.source)) out.set(e.source, []);
      out.get(e.source).push(e.target);
    }
    const chains = [...out.keys()].filter((id) => !targets.has(id)).map((fid) => {
      const seen = new Set([fid]);
      const stack = [fid];
      const older = [];
      while (stack.length) {
        for (const t of out.get(stack.pop()) || []) {
          if (seen.has(t)) continue;
          seen.add(t);
          older.push(nodes.get(t));
          stack.push(t);
        }
      }
      older.sort((a, b) => String(a.date).localeCompare(String(b.date)));
      return { final: nodes.get(fid), older };
    });
    chains.sort((a, b) => String(b.final.date).localeCompare(String(a.final.date)));
    const related = (rel.edges || []).filter((e) => e.type === "related" && nodes.has(e.source) && nodes.has(e.target))
      .map((e) => [nodes.get(e.source), nodes.get(e.target)]);
    return { chains, nodes: nodes.size, related };
  }

  function lineageProjects(selected) {
    const projects = new Set((state.overview?.projects || []).map((p) => p.project));
    for (const rel of Vault.rels.values()) for (const p of rel.projects || []) projects.add(p);
    if (selected) projects.add(selected);
    return [...projects].filter(Boolean).sort((a, b) => a.localeCompare(b, "zh-CN"));
  }

  async function showLineage() {
    const version = Vault.dataVersion;
    const routeSeq = Vault.routeSeq;
    const key = Vault.project;
    const visible = () => version === Vault.dataVersion && routeSeq === Vault.routeSeq
      && currentRoom === "vault" && Vault.mode === "lineage" && Vault.project === key;
    const box = $("#lineage-chains");
    const stat = $("#lineage-stat");
    const select = $("#lineage-project");
    function paintProjects() {
      fill(select, el("option", { value: "", text: "全部项目" }),
        lineageProjects(key).map((p) => el("option", { value: p, text: p })));
      select.value = key;
    }
    paintProjects();
    let rel = Vault.rels.get(key);
    if (!rel) {
      stat.textContent = "";
      fill(box, el("li", { class: "skeleton", text: "正在描绘演变脉络…" }));
      const query = key ? `?project=${enc(key)}` : "";
      try {
        rel = await getJSON(`lineage${query}`);
      } catch (err) {
        if (visible()) fill(box, el("li", { class: "list-more", text: err.message }));
        return;
      }
    }
    if (!visible()) return;
    if (rel.index_error) toast("索引刷新失败", rel.index_error);
    else Vault.rels.set(key, rel);
    paintProjects();
    const { chains, nodes, related } = buildChains(rel);
    stat.textContent = `${chains.length} 条演变链 · ${nodes} 个节点 · ${related.length} 条关联`;
    box.replaceChildren();
    if (!chains.length && !related.length) {
      box.append(el("li", { class: "list-more", text: "这个范围内暂无演变或关联记录。" }));
    }
    for (const c of chains.slice(0, 80)) {
      const hidden = Math.max(0, c.older.length - 5);
      const shown = c.older.slice(-5);
      box.append(el("li", { class: "chain" },
        el("span", { class: "chain-project", title: c.final.project || "", text: c.final.project || "未归属项目" }),
        el("ol", { class: "chain-nodes" },
          hidden ? el("li", null, el("span", { class: "chain-date", text: `更早 ${hidden} 张` })) : null,
          [...shown, c.final].map((n) => el("li", null, el("a", {
            class: `chain-node${n === c.final ? " is-final" : ""}`, href: `#/vault/doc/${enc(n.id)}`, title: n.title,
          },
          el("span", { class: "chain-title", text: n.title || n.id }),
          el("span", { class: "chain-date", text: `${dashDate(n.date)}${n === c.final ? " · 定型" : n.status === "superseded" ? " · 旧卡" : ""}` })))))));
    }
    if (chains.length > 80) box.append(el("li", { class: "list-more", text: `其余 ${chains.length - 80} 条可按项目筛选查看。` }));
    if (related.length) box.append(el("li", null,
      el("h2", { class: "section-title", text: "关联记忆" }),
      el("ul", { class: "related lineage-links" }, related.slice(0, 40).map(([source, target]) => el("li", null,
        el("a", { href: `#/vault/doc/${enc(source.id)}`, text: source.title || source.id }),
        el("span", { class: "meta", "aria-hidden": "true", text: "↔" }),
        el("a", { href: `#/vault/doc/${enc(target.id)}`, text: target.title || target.id })))),
      related.length > 40 ? el("p", { class: "meta", text: "仅列出前 40 条关联，可按项目筛选。" }) : null));
  }

  function paintVaultBar() {
    for (const b of $$("#vault-cats .seg-item, #vault-mode .mode-item")) {
      const pressed = b.dataset.cat === Vault.cat || b.dataset.mode === Vault.mode;
      b.classList.toggle("is-active", pressed);
      b.setAttribute("aria-pressed", String(pressed));
    }
    $("#vault-list-mode").hidden = Vault.mode !== "list";
    $("#vault-lineage-mode").hidden = Vault.mode !== "lineage";
    $("#vault-cats").classList.toggle("is-muted", Vault.mode !== "list");
  }

  let vaultSearchTimer = 0;

  async function showVault(parts, recheck = null) {
    clearTimeout(vaultSearchTimer);
    Vault.q = $("#vault-q").value.trim();
    const my = ++Vault.routeSeq;
    const ref = parts[0] === "doc" ? parts[1] : null;
    if (parts[0] === "lineage") {
      Vault.mode = "lineage";
      Vault.project = parts[1] || "";
    } else {
      Vault.mode = "list";
      if (ref) Vault.selected = ref;
    }
    paintVaultBar();
    await ready;
    if (my !== Vault.routeSeq || currentRoom !== "vault") return;
    const ov = state.overview;
    if (ov) $("#vault-q").placeholder = `搜索 ${num(ov.counts.active)} 条记忆或冷库…`;
    if (Vault.mode === "lineage") { await showLineage(); return; }
    const items = await loadVaultList();
    if (my !== Vault.routeSeq || currentRoom !== "vault") return;
    if (recheck?.q && recheck.q === Vault.q && recheck.cat === Vault.cat) {
      recheck.summary = correctionSearchSummary(recheck, items);
    }
    const target = ref || Vault.selected || Vault.items[0]?.id;
    if (!target) {
      fill($("#vault-detail"), el("div", { class: "reader-empty", text: "选择左侧一条记忆，在这里静读。" }));
      return;
    }
    await openDoc(target);
    if (ref && my === Vault.routeSeq && currentRoom === "vault") {
      const reader = $("#vault-detail");
      const top = reader.getBoundingClientRect().top;
      if (top < $(".room-bar").getBoundingClientRect().bottom || top >= window.innerHeight) {
        reader.scrollIntoView({ block: "start" });
      }
    }
  }

  function browseVault() {
    clearTimeout(vaultSearchTimer);
    Vault.selected = null;
    if (location.hash !== "#/vault") location.hash = "#/vault";
    else showVault([]);
  }

  $$("#vault-cats .seg-item").forEach((b) => b.addEventListener("click", () => {
    Vault.cat = b.dataset.cat;
    browseVault();
  }));
  $$("#vault-mode .mode-item").forEach((b) => b.addEventListener("click", () => {
    location.hash = b.dataset.mode === "lineage" ? `#/vault/lineage${Vault.project ? `/${enc(Vault.project)}` : ""}` : (Vault.selected ? `#/vault/doc/${enc(Vault.selected)}` : "#/vault");
  }));
  $("#lineage-project").addEventListener("change", (e) => {
    location.hash = e.target.value ? `#/vault/lineage/${enc(e.target.value)}` : "#/vault/lineage";
  });
  $("#vault-q").addEventListener("input", () => {
    clearTimeout(vaultSearchTimer);
    vaultSearchTimer = setTimeout(() => {
      if (currentRoom === "vault" && Vault.mode === "list") browseVault();
    }, 220);
  });

  // =====================================================================
  //  静室 · 提案
  // =====================================================================
  const Prop = { editing: false, drafts: new Map(), later: new Set(), diffView: false, selected: null, writing: false, reader: null,
    error: null, actionError: null, refreshSeq: 0, needsRefresh: false, refreshing: false, syncFiles: new Set() };
  const pendingProposals = () => state.proposals;
  const proposalsError = () => state.overview?.proposals_error || Prop.error;

  function proposalQueue() {
    const pending = pendingProposals();
    const deferred = new Map(pending.filter((p) => Prop.later.has(p.proposal_id)).map((p) => [p.proposal_id, p]));
    return [...pending.filter((p) => !deferred.has(p.proposal_id)), ...Array.from(Prop.later, (id) => deferred.get(id)).filter(Boolean)];
  }

  function lineDiff(before, after) {
    const split = (text) => text ? text.replace(/\r\n?/g, "\n").replace(/\n$/, "").split("\n") : [];
    const oldLines = split(before);
    const newLines = split(after);
    // 核心正文通常很短，限制大段粘贴时的比较开销和节点数量。
    if (oldLines.length + newLines.length > 10_000) return null;
    let start = 0;
    let endOld = oldLines.length;
    let endNew = newLines.length;
    while (start < endOld && start < endNew && oldLines[start] === newLines[start]) start++;
    while (endOld > start && endNew > start && oldLines[endOld - 1] === newLines[endNew - 1]) {
      endOld--;
      endNew--;
    }
    const height = endOld - start;
    const width = endNew - start + 1;
    if ((height + 1) * width > 2_000_000) return null;
    const rows = oldLines.slice(0, start).map((line) => ["same", line]);
    const lcs = new Uint32Array((height + 1) * width);
    for (let i = height - 1; i >= 0; i--) {
      for (let j = width - 2; j >= 0; j--) {
        const k = i * width + j;
        lcs[k] = oldLines[start + i] === newLines[start + j] ? lcs[k + width + 1] + 1 : Math.max(lcs[k + width], lcs[k + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < height || j < width - 1) {
      const k = i * width + j;
      if (i < height && j < width - 1 && oldLines[start + i] === newLines[start + j]) {
        rows.push(["same", oldLines[start + i]]);
        i++;
        j++;
      } else if (i < height && (j === width - 1 || lcs[k + width] >= lcs[k + 1])) {
        rows.push(["removed", oldLines[start + i++]]);
      } else {
        rows.push(["added", newLines[start + j++]]);
      }
    }
    for (const line of oldLines.slice(endOld)) rows.push(["same", line]);
    return rows;
  }
  const proposalSyncPending = (p) => p.mode === "rewrite" && Prop.syncFiles.has(p.target_file);

  function invalidateProposalsForCore(file) {
    if (!pendingProposals().some((p) => p.target_file === file)) return;
    Prop.syncFiles.add(file);
    Prop.needsRefresh = true;
  }

  function syncProposalCounts() {
    const n = pendingProposals().length;
    for (const node of $$('[data-bind="proposal-count"]')) node.textContent = n ? ` ${two(n)}` : "";
    for (const node of $$('[data-bind="proposal-count-paren"]')) node.textContent = n ? ` (${two(n)})` : "";
    Sky.setData({ proposals: pendingProposals(), proposalsError: proposalsError() });
  }

  function showProposals(parts, animate = true) {
    const items = proposalQueue();
    const side = $("#proposal-list");
    const reader = $("#proposal-reader");
    let p = items.find((entry) => entry.proposal_id === (parts[0] || Prop.selected)) || items[0];
    const stale = Boolean(p?.stale);
    const sameSelection = p?.proposal_id === Prop.selected;
    const previousCurrent = !animate && sameSelection ? $(".proposal-current", reader) : null;
    if (!sameSelection || stale) Prop.editing = false;
    if (!sameSelection) Prop.diffView = false;
    Prop.selected = p?.proposal_id || null;

    fill(side, ...(items.length ? items.map((it) => el("li", null, el("a", {
      class: `side-item${it === p ? " is-active" : ""}${it.stale ? " is-stale" : ""}`,
      href: `#/proposals/${enc(it.proposal_id)}`, "aria-current": it === p ? "true" : null,
    },
    el("span", { class: "side-title", text: it.title }),
    el("span", { class: "side-meta" }, [it.target_file, dashDate(it.created_at), it.source_agent].filter(Boolean).join(" · "),
      it.stale ? el("span", { class: "proposal-stale-label", text: "已过期" }) : null,
      Prop.later.has(it.proposal_id) ? el("span", { class: "proposal-later-label", text: "稍后看" }) : null))))
      : [el("li", { class: "side-group", text: proposalsError() ? "待审读取异常" : "暂无待审" })]));

    if (!animate && sameSelection && Prop.editing && Prop.reader?.updateEditor) {
      Prop.reader.updateEditor(p);
      return;
    }
    Prop.reader = null;

    if (!p) {
      fill(reader, el("div", { class: `reader-empty${animate ? " proposal-enter" : ""}` }, proposalsError() ? [
        "暂时无法读取待审提案。", el("span", { class: "meta", text: proposalsError() }),
        el("button", { type: "button", class: "btn-text", text: "重新加载", on: { click: () => refreshProposals() } }),
      ] : "暂无待审核心提案。"));
      return;
    }

    const rewrite = p.mode === "rewrite";
    const body = el("div", { class: "proposal-body" });
    let editor = null;
    const status = el("p", { class: "action-error", role: "alert" });
    const actionError = () => Prop.actionError?.id === p.proposal_id && !(stale && Prop.actionError.action === "approve")
      ? Prop.actionError.message : "";
    status.textContent = actionError();
    const editedLabel = rewrite ? "编辑后的精简全文" : "编辑后并入的内容";
    const modeLabel = rewrite ? el("span", { class: "proposal-rewrite" }) : null;
    let currentChars = p.current_chars;
    const paintMode = () => {
      if (modeLabel) {
        const suggestedChars = editor ? charCount(editor.value) : p.suggested_chars;
        modeLabel.textContent = `整篇精简替换 · ${num(currentChars)} → ${num(suggestedChars)} 字`;
      }
    };
    if (Prop.editing) {
      const ta = el("textarea", { class: "editor", id: "proposal-edit", spellcheck: "false", "aria-label": editedLabel });
      ta.value = Prop.drafts.get(p.proposal_id) ?? (p.suggested_markdown || "");
      ta.rows = Math.max(10, ta.value.split("\n").length + 2);
      ta.addEventListener("input", () => {
        Prop.drafts.set(p.proposal_id, ta.value);
        paintMode();
        if (rewrite && Prop.diffView) {
          clearTimeout(diffTimer);
          diffTimer = setTimeout(paintDiff, 120);
        }
      });
      editor = ta;
      body.append(ta);
    } else {
      body.append(el("div", { class: "prose" }, renderMarkdown(p.suggested_markdown || "（提案没有附带建议内容）")));
    }

    async function finish(action) {
      if (Prop.writing || (action === "approve" && (stale || proposalSyncPending(p)))) return;
      if (action === "reject" && !window.confirm("拒绝后，这条提案将结束审阅并移出待审列表。确定拒绝？")) return;
      const content = editor?.value.trim();
      if (action === "approve" && editor && !content) {
        status.textContent = "编辑后的提案内容不能为空。";
        editor.focus();
        return;
      }
      Prop.writing = true;
      // 写入前已发出的查询不能覆盖写入结果，结束后补发。
      Prop.needsRefresh ||= Prop.refreshing;
      Prop.refreshing = false;
      Prop.refreshSeq++;
      Prop.actionError = null;
      status.textContent = "";
      paintControls();
      const originalHash = location.hash;
      let succeeded = false;
      try {
        const path = `/api/proposals/${enc(p.proposal_id)}/${action}`;
        const result = await postJSON(path, action === "approve" && editor ? { content } : {});
        succeeded = true;
        state.proposals = state.proposals.filter((entry) => entry.proposal_id !== p.proposal_id);
        Prop.drafts.delete(p.proposal_id);
        Prop.later.delete(p.proposal_id);
        if (action === "approve") {
          invalidateProposalsForCore(p.target_file);
          if (!Core.drafts.has(p.target_file)) Core.cache.delete(p.target_file);
          Vault.docs.clear();
        }
        if (Prop.selected === p.proposal_id) {
          Prop.selected = null;
          Prop.editing = false;
        }
        syncProposalCounts();
        toast(result.message);
        refreshOverview().catch(() => {});
        if (currentRoom === "proposals" && location.hash === originalHash && originalHash !== "#/proposals") {
          history.replaceState(null, "", "#/proposals");
        }
      } catch (err) {
        if (action === "approve") {
          Prop.needsRefresh = true;
          // 审批响应丢失时，目标正文也可能已经更新。
          invalidateProposalsForCore(p.target_file);
        }
        Prop.actionError = { id: p.proposal_id, action, message: err.message };
        status.textContent = err.message;
        if (!status.isConnected) toast("审批未完成", err.message, true);
      } finally {
        Prop.writing = false;
        paintControls();
        if (currentRoom === "proposals") Prop.reader?.paintControls();
      }
      if (currentRoom === "proposals" && (succeeded || !status.isConnected)) showProposals([], false);
      if (Prop.needsRefresh) await refreshProposals(false, true);
    }

    const approveLabel = rewrite ? "同意替换核心" : "同意并入核心";
    const confirmLabel = rewrite ? "确认编辑后替换" : "确认编辑后并入";
    const editLabel = rewrite ? "编辑后替换" : "编辑后并入";
    const approve = el("button", { type: "button", class: stale ? "btn-text" : "btn-line",
      text: Prop.editing ? confirmLabel : approveLabel });
    approve.addEventListener("click", () => finish("approve"));
    const edit = el("button", { type: "button", class: `btn-text${Prop.editing ? " is-on" : ""}`,
      text: Prop.editing ? "取消编辑" : editLabel });
    edit.addEventListener("click", () => {
      if (stale || Prop.writing || proposalSyncPending(p)) return;
      if (Prop.editing) Prop.drafts.delete(p.proposal_id);
      Prop.editing = !Prop.editing;
      showProposals([]);
      if (Prop.editing) $("#proposal-edit")?.focus();
    });
    const reject = el("button", { type: "button", class: stale ? "btn-line proposal-reject" : "btn-text proposal-reject",
      text: "拒绝此提案" });
    reject.addEventListener("click", () => finish("reject"));
    const later = el("button", { type: "button", class: "btn-text", text: "稍后看",
      title: "移到待审列表末尾，继续看下一条", on: { click: () => {
        if (Prop.writing) return;
        const queue = proposalQueue();
        const index = queue.findIndex((entry) => entry.proposal_id === p.proposal_id);
        if (index < 0 || queue.length < 2) return;
        const next = queue[(index + 1) % queue.length];
        Prop.later.delete(p.proposal_id);
        Prop.later.add(p.proposal_id);
        location.hash = `#/proposals/${enc(next.proposal_id)}`;
      } } });
    const syncMessage = el("span", { role: "status" });
    const retry = el("button", { type: "button", class: "btn-text", text: "重新加载",
      on: { click: () => refreshProposals(false, true) } });
    const syncNotice = el("div", { class: "proposal-sync-notice" }, syncMessage, retry);
    function paintControls() {
      const pending = proposalSyncPending(p);
      const blocked = stale || pending;
      for (const button of [approve, edit]) {
        button.disabled = blocked || Prop.writing;
        if (button.disabled) button.setAttribute("aria-disabled", "true");
        else button.removeAttribute("aria-disabled");
      }
      later.hidden = pendingProposals().length < 2;
      setBusy(editor ? [reject, later, editor] : [reject, later], Prop.writing);
      syncNotice.hidden = !pending || stale;
      const failed = pending && !Prop.refreshing && Boolean(Prop.error);
      const message = failed ? "暂时无法校验最新核心正文。请重新加载后再审批。" : "正在校验最新核心正文…";
      if (syncMessage.textContent !== message) syncMessage.textContent = message;
      retry.hidden = !failed;
      retry.disabled = Prop.writing;
    }
    paintControls();

    paintMode();
    const current = el("div", { class: "prose proposal-current" }, previousCurrent
      ? Array.from(previousCurrent.childNodes) : el("p", { class: "meta", text: "正在读取核心档案…" }));
    const left = el("section", null,
      el("h2", { class: "section-title", text: rewrite && !stale ? "当前核心档案（替换前）" : "当前核心档案" }), current);
    const right = el("section", null,
      el("h2", { class: "section-title", text: Prop.editing ? editedLabel : rewrite ? "精简后全文预览" : "建议并入内容" }), body);
    const comparison = el("div", { class: "proposal-comparison" }, left, right);
    const diff = rewrite ? el("div", { class: "proposal-diff", id: "proposal-diff", hidden: true }) : null;
    const sides = rewrite ? comparisonButton("并排对照", false) : null;
    const lines = rewrite ? comparisonButton("逐行差异", true) : null;
    let currentText = null;
    let currentFailed = false;
    let diffTimer = 0;
    function comparisonButton(text, diffView) {
      return el("button", { type: "button", class: "mode-item", text, on: { click: () => {
        Prop.diffView = diffView;
        paintComparison();
      } } });
    }
    function paintComparison() {
      if (!rewrite) return;
      const showDiff = Prop.diffView;
      for (const [button, active] of [[sides, !showDiff], [lines, showDiff]]) {
        button.setAttribute("aria-pressed", String(active));
        button.classList.toggle("is-active", active);
      }
      comparison.hidden = showDiff && !editor;
      comparison.classList.toggle("is-diff", showDiff);
      left.hidden = showDiff;
      diff.hidden = !showDiff;
      if (showDiff) paintDiff();
    }
    function paintDiff() {
      if (diff.hidden) return;
      if (currentText === null) {
        fill(diff, el("p", { class: "meta", text: currentFailed ? "当前核心档案暂时无法读取。" : "正在读取核心档案…" }));
        return;
      }
      const draft = editor?.value ?? Prop.drafts.get(p.proposal_id);
      const rows = lineDiff(currentText, draft ?? p.suggested_markdown ?? "");
      if (!rows) {
        fill(diff, el("p", { class: "meta", text: "文本较长，请切回并排对照查看全文。" }));
        return;
      }
      fill(diff,
        draft != null && !editor ? el("p", { class: "meta", text: "按未提交的编辑草稿比较" }) : null,
        rows.some(([kind]) => kind !== "same") ? null : el("p", { class: "meta", text: "两份正文没有行级差异。" }),
        el("ul", { class: "diff-lines", "aria-label": "逐行差异" }, rows.map(([kind, text]) =>
          el("li", { class: `diff-line is-${kind}` },
            el("span", { class: "diff-sign", text: kind === "removed" ? "-" : kind === "added" ? "+" : " " }),
            el("span", { text })))));
    }
    let currentSeq = 0;
    function readCurrent() {
      const seq = ++currentSeq;
      currentText = null;
      currentFailed = false;
      if (rewrite && Prop.diffView) paintDiff();
      getJSON(`core/${enc(p.target_file)}`).then((data) => {
        if (seq !== currentSeq) return;
        currentText = data.body ?? "";
        currentChars = data.body_chars;
        paintMode();
        fill(current, renderMarkdown(currentText || "（当前档案为空）"));
        if (rewrite && Prop.diffView) paintDiff();
      }).catch(() => {
        if (seq !== currentSeq) return;
        currentFailed = true;
        fill(current, el("p", { class: "meta", text: "当前核心档案暂时无法读取。" }));
        if (rewrite && Prop.diffView) paintDiff();
      });
    }
    paintComparison();
    readCurrent();
    Prop.reader = { paintControls, updateEditor: editor && ((latest) => {
      if (p !== latest) {
        p = latest;
        currentChars = p.current_chars;
        paintMode();
        readCurrent();
      }
      const message = actionError();
      if (status.textContent !== message) status.textContent = message;
      paintControls();
    }) };

    const draft = stale ? Prop.drafts.get(p.proposal_id) : null;
    const preserved = draft != null ? el("textarea", { class: "editor", id: "proposal-preserved-draft",
      readonly: true, spellcheck: "false", rows: 5 }) : null;
    if (preserved) preserved.value = draft;

    fill(reader, el("div", { class: animate ? "proposal-enter" : null },
      metaLine([
        `目标 ${p.target_file || "—"}`,
        String(p.created_at || "").slice(0, 10),
        p.source_agent ? `来自 ${p.source_agent}` : null,
        modeLabel,
      ]),
      el("h1", { text: p.title }),
      el("hr", { class: "reader-rule" }),
      el("blockquote", { class: "evidence prose" }, el("span", { class: "evidence-label", text: "原因与证据" }), renderMarkdown(p.reason || "（未附原因）")),
      stale ? el("p", { class: "proposal-stale-notice", role: "status",
        text: p.stale_reason?.replace("暂不采纳", "拒绝此提案") || "核心档案正文已变化，原精简基准已过期，请拒绝此提案并重新生成。" }) : null,
      syncNotice,
      preserved ? el("div", { class: "proposal-draft" },
        el("label", { for: preserved.id, text: "未提交的编辑草稿（可选中复制）" }), preserved) : null,
      rewrite ? el("div", { class: "mode-switch proposal-view-switch", role: "group", "aria-label": "差异对照视图" }, sides, lines) : null,
      comparison,
      diff,
      el("div", { class: "actions proposal-actions" }, stale ? reject : approve, edit, later, stale ? null : reject, stale ? approve : null),
      status,
    ));
  }

  async function refreshProposals(reportError = false, quiet = false) {
    if (Prop.writing) {
      Prop.needsRefresh = true;
      if (currentRoom === "proposals") Prop.reader?.paintControls();
      return;
    }
    const seq = ++Prop.refreshSeq;
    Prop.refreshing = true;
    if (currentRoom === "proposals") Prop.reader?.paintControls();
    try {
      const { proposals } = await getJSON("proposals");
      if (seq !== Prop.refreshSeq) return;
      state.proposals = proposals || [];
      const ids = new Set(state.proposals.map((p) => p.proposal_id));
      for (const id of Prop.drafts.keys()) if (!ids.has(id)) Prop.drafts.delete(id);
      for (const id of Prop.later) if (!ids.has(id)) Prop.later.delete(id);
      Prop.error = null;
      Prop.needsRefresh = false;
      Prop.syncFiles.clear();
      syncProposalCounts();
    } catch (err) {
      if (seq !== Prop.refreshSeq) return;
      Prop.error = err.message;
      syncProposalCounts();
      if (reportError) throw err;
    } finally {
      if (seq === Prop.refreshSeq) {
        Prop.refreshing = false;
        if (currentRoom === "proposals") {
          if (quiet && Prop.error && Prop.reader) Prop.reader.paintControls();
          else showProposals([], !quiet);
        }
      }
    }
  }

  // =====================================================================
  //  静室 · 侧写（四份核心档案编辑）
  // =====================================================================
  const Core = { cache: new Map(), drafts: new Map(), writing: new Set(), selected: "profile.md", seq: 0 };

  function paintCoreList() {
    const side = $("#core-list");
    const core = (state.overview && state.overview.core) || [];
    fill(side, ...CORE_META.map((m) => {
      const hit = core.find((c) => c.file === m.file);
      const cached = Core.cache.get(m.file);
      const draft = Core.drafts.get(m.file);
      const chars = draft != null ? charCount(draft) : cached ? cached.body_chars : hit ? hit.chars : null;
      return el("li", null, el("a", { class: `side-item${m.file === Core.selected ? " is-active" : ""}`, href: `#/profile/${m.file}` },
        el("span", { class: "side-title", text: `${m.label}${draft != null ? " ·" : ""}` }),
        el("span", { class: "side-meta", text: `${m.file}${chars != null ? ` · ${num(chars)} 字` : ""}` })));
    }));
  }

  async function showProfile(parts) {
    if (parts[0] && CORE_META.some((m) => m.file === parts[0])) Core.selected = parts[0];
    const file = Core.selected;
    const meta = CORE_META.find((m) => m.file === file);
    await ready;
    paintCoreList();
    const box = $("#core-editor");
    const my = ++Core.seq;
    let data = Core.cache.get(file);
    if (!data) {
      fill(box, el("p", { class: "skeleton", text: "正在打开核心档案…" }));
      try {
        data = await getJSON(`core/${enc(file)}`);
      } catch (err) {
        if (my === Core.seq) fill(box, el("div", { class: "reader-empty" }, "核心档案暂时打不开。", el("span", { class: "meta", text: err.message })));
        return;
      }
      if (my !== Core.seq || Core.selected !== file) return;
      Core.cache.set(file, data);
      paintCoreList();
    }

    const budget = el("span", { id: "core-budget", class: "core-budget" });
    const ta = el("textarea", { class: "editor", spellcheck: "false", "aria-label": `编辑 ${meta.label}`, "aria-describedby": budget.id });
    ta.value = Core.drafts.has(file) ? Core.drafts.get(file) : data.body || "";
    const status = el("p", { class: "editor-status" });
    const feedback = el("p", { class: "action-error", role: "alert" });
    const save = el("button", { type: "button", class: "btn-line", text: "保存档案" });
    const revert = el("button", { type: "button", class: "btn-text", text: "撤销修改" });
    const reload = el("button", { type: "button", class: "btn-text", text: "载入最新版本", hidden: true });
    const refresh = () => {
      const dirty = ta.value !== (data.body || "");
      const busy = Core.writing.has(file);
      const readOnly = data.frontmatter_error || !data.content_hash;
      const chars = dirty ? charCount(ta.value) : data.body_chars;
      const limit = data.bootstrap_limit;
      const over = chars > limit;
      budget.classList.toggle("is-over", over);
      budget.textContent = `${num(chars)} / ${num(limit)} 字${over ? " · 超出开场注入预算，尾部会被截断" : ""}`;
      status.classList.toggle("is-dirty", dirty);
      status.textContent = readOnly ? "档案元信息需要修复，当前仅供阅读。" : dirty ? "已修改 · 未保存" : "与记忆仓一致";
      ta.readOnly = readOnly;
      ta.disabled = busy;
      save.disabled = !dirty || busy || readOnly || !reload.hidden;
      revert.disabled = !dirty || busy;
    };
    ta.addEventListener("input", () => {
      if (ta.value === (data.body || "")) Core.drafts.delete(file);
      else Core.drafts.set(file, ta.value);
      refresh();
      paintCoreList();
    });
    revert.addEventListener("click", () => {
      ta.value = data.body || "";
      Core.drafts.delete(file);
      refresh();
      paintCoreList();
      toast("已撤销本地修改");
    });
    reload.addEventListener("click", () => {
      if (Core.drafts.has(file) && !window.confirm("载入记忆仓中的最新版本？本页未保存的改动会被丢弃。")) return;
      Core.cache.delete(file);
      Core.drafts.delete(file);
      showProfile([file]);
    });
    save.addEventListener("click", async () => {
      if (Core.writing.has(file) || !data.content_hash) return;
      const body = ta.value.replace(/\r\n?/g, "\n").trim();
      if (!body) { feedback.textContent = "正文不能为空。"; return; }
      feedback.textContent = "";
      Core.writing.add(file);
      refresh();
      try {
        const saved = await requestJSON(`/api/core/${enc(file)}`, "PUT", { body, content_hash: data.content_hash });
        const chars = charCount(body);
        data = { ...data, body, body_chars: chars, over_budget: chars > data.bootstrap_limit,
          updated_at: saved.updated_at || data.updated_at, content_hash: saved.content_hash || data.content_hash };
        Core.cache.set(file, data);
        Core.drafts.delete(file);
        ta.value = body;
        invalidateProposalsForCore(file);
        if (Prop.needsRefresh) refreshProposals(false, true);
        toast(saved.message);
        refreshOverview().catch(() => {});
      } catch (err) {
        feedback.textContent = err.message;
        if (err.status === 409 && err.message.includes("重新载入")) reload.hidden = false;
        if (!feedback.isConnected) toast("档案未保存", err.message, true);
      } finally {
        Core.writing.delete(file);
        refresh();
        if (currentRoom === "profile") {
          if (Core.selected === file && !ta.isConnected) showProfile([file]);
          else paintCoreList();
        }
      }
    });
    refresh();

    fill(box,
      metaLine(["核心档案", `core/${file}`, `更新于 ${stamp(data.updated_at)}`, data.title ? `「${data.title}」` : null, budget]),
      el("h1", { text: meta.label }),
      el("hr", { class: "reader-rule" }),
      ta,
      status,
      feedback,
      el("div", { class: "actions" }, save, revert, reload),
    );
  }

  // =====================================================================
  //  静室 · 晨报、周报、月报
  // =====================================================================
  const Rep = { cache: new Map(), selected: null, seq: 0 };
  const repKey = (r) => `${r.date}/${r.kind}`;

  function extractPeriodReport(content) {
    const cover = /覆盖日期[：:]\s*(\d{4}-\d{2}-\d{2})\s*至\s*(\d{4}-\d{2}-\d{2})/.exec(content || "");
    const sec = /##\s*本[周月]主线\s*\n+([^\n#][^\n]*)/.exec(content || "");
    const para = sec ? sec[1] : (String(content || "").split("\n").find((l) => l.trim() && !/^[#\-*>|]/.test(l.trim())) || "");
    const first = para.split(/(?<=。)/)[0] || para;
    return { summary: first.trim(), coverage: cover ? `${dotDate(cover[1])} – ${dotDate(cover[2])}` : "",
      dates: cover ? [cover[1], cover[2]] : [] };
  }

  function activateReportLinks(refs, seq) {
    // 同一份报告里的重复引用只查一次，切走后停止发起新请求。
    const entries = refs.entries();
    const current = () => seq === Rep.seq && currentRoom === "reports";
    async function check() {
      for (const [ref, links] of entries) {
        if (!current()) return;
        const data = await getJSON(`doc?id=${enc(ref)}`).catch(() => null);
        if (!data?.doc || !current()) continue;
        for (const { fallback, label } of links) fallback.replaceWith(memLink(ref, label));
      }
    }
    check();
    check();
  }

  async function showReports(parts) {
    await ready;
    const side = $("#report-list");
    const reader = $("#report-reader");
    const reports = state.reports;
    if (parts[0] && parts[1]) Rep.selected = `${parts[0]}/${parts[1]}`;
    const cur = reports.find((r) => repKey(r) === Rep.selected) || reports[0];
    if (cur) Rep.selected = repKey(cur);

    fill(side, ...(reports.length ? reports.map((r) => el("li", null, el("a", {
      class: `side-item${r === cur ? " is-active" : ""}${r.kind === "daily" ? " is-cool" : ""}`, href: `#/reports/${r.date}/${r.kind}`,
    },
    el("span", { class: "side-title", text: `${dotDate(r.date)}  ${REPORT_KIND[r.kind].title}` }),
    el("span", { class: "side-meta", text: `${REPORT_KIND[r.kind].label} · ${kb(r.bytes)}` })))) : [el("li", { class: "side-group", text: "暂无报告" })]));

    if (!cur) {
      fill(reader, el("div", { class: "reader-empty", text: state.reportsError || "暂无做梦晨报。" }));
      return;
    }
    const key = repKey(cur);
    const my = ++Rep.seq;
    let content = Rep.cache.get(key);
    if (content == null) {
      fill(reader, el("p", { class: "skeleton", text: "正在展开长文…" }));
      try {
        content = (await getJSON(`report?date=${enc(cur.date)}&kind=${enc(cur.kind)}`)).content || "";
      } catch (err) {
        if (my === Rep.seq) fill(reader, el("div", { class: "reader-empty" }, "这份报告暂时打不开。", el("span", { class: "meta", text: err.message })));
        return;
      }
      if (my !== Rep.seq) return;
      Rep.cache.set(key, content);
    }
    const lines = content.split("\n");
    const h1Index = lines.findIndex((l) => /^#\s+/.test(l));
    const title = h1Index >= 0 ? lines[h1Index].replace(/^#\s+/, "").trim() : cur.title;
    const body = h1Index >= 0 ? lines.filter((_, i) => i !== h1Index).join("\n") : content;
    const periodic = cur.kind !== "daily";
    const summary = periodic ? extractPeriodReport(content) : null;
    const refs = new Map();
    fill(reader,
      metaLine([
        el("span", { class: periodic ? "warm" : "cool", text: periodic ? REPORT_KIND[cur.kind].label : REPORT_KIND.daily.title }),
        cur.date,
        summary?.coverage ? `覆盖 ${summary.coverage}` : null,
        kb(cur.bytes),
      ]),
      el("h1", { text: title }),
      el("hr", { class: "reader-rule" }),
      el("div", { class: "prose" }, renderMarkdown(body, refs)),
    );
    activateReportLinks(refs, my);
  }

  // =====================================================================
  //  静室 · 体检
  // =====================================================================
  function stateTag(kind, text) {
    return el("span", { class: `state state-${kind}`, text });
  }

  function embeddingHealth(embedding) {
    const { enabled, provider, model, embedded_count: cached, total_docs: total } = embedding || {};
    const mode = { local: "本地离线 ONNX", "openai-compatible": "兼容接口" }[provider] || "—";
    const validCounts = Number.isFinite(cached) && cached >= 0 && Number.isFinite(total) && total >= 0;
    const percent = validCounts && total > 0 ? cached / total * 100 : 0;
    const coverage = validCounts && Number.isFinite(percent)
      ? `${num(cached)} / ${num(total)}（${Number(percent.toFixed(1))}%）`
      : "—";
    const command = el("code", { text: "personal-memory embed" });
    const hint = !embedding ? "当前服务未提供向量状态。"
      : !enabled ? ["启用后可运行 ", command, " 构建索引。"]
        : !validCounts ? null
          : cached < total ? ["运行 ", command, " 补齐向量索引。"]
            : total === 0 ? "暂无已索引文档。" : null;

    return el("section", { class: "embedding-health", "aria-labelledby": "embedding-health-heading" },
      el("div", { class: "embedding-head" },
        el("h2", { class: "section-title", id: "embedding-health-heading", text: "语义混合检索" }),
        stateTag(enabled ? "ok" : "warn", enabled ? "已开启" : "未开启")),
      el("dl", { class: "embedding-details" },
        el("div", null, el("dt", { text: "后端" }), el("dd", { text: mode })),
        el("div", null, el("dt", { text: "模型" }), el("dd", { text: model || "—" })),
        el("div", null, el("dt", { text: "向量覆盖率" }), el("dd", { text: coverage }))),
      hint ? el("p", { class: "embedding-hint" }, hint) : null);
  }

  function telemetryHealthCard(health) {
    const h = health || {};
    const badgeMap = {
      active: ["ok", "运行中"],
      started_no_calls: ["ok", "已启动待调用"],
      uninitialized: ["warn", "未初始化"],
      flush_error: ["err", "写入异常"],
    };
    const [kind, label] = badgeMap[h.state] || ["warn", "未知"];
    const calls = Number.isFinite(h.call_count) ? num(h.call_count) : "—";
    const errDrop = `${num(h.error_count || 0)} / ${num(h.dropped_count || 0)}`;
    const hint = h.state === "flush_error" || h.last_error_code
      ? `最近错误码：${h.last_error_code || "unknown"}`
      : h.state === "started_no_calls" ? "服务已就绪，尚无工具调用记录。"
        : h.state === "uninitialized" ? "尚未检测到新版 MCP 启动记录。"
          : !health ? "当前服务未提供黑匣子健康状态。" : null;

    return el("section", { class: "embedding-health", "aria-labelledby": "telemetry-health-heading" },
      el("div", { class: "embedding-head" },
        el("h2", { class: "section-title", id: "telemetry-health-heading", text: "MCP 调用黑匣子" }),
        stateTag(kind, label)),
      el("dl", { class: "embedding-details" },
        el("div", null, el("dt", { text: "加载版本" }), el("dd", { text: h.loaded_version || "—" })),
        el("div", null, el("dt", { text: "最近见过" }), el("dd", { text: h.last_seen_at ? stamp(h.last_seen_at) : "—" })),
        el("div", null, el("dt", { text: "累计记录" }), el("dd", { text: calls })),
        el("div", null, el("dt", { text: "异常 / 丢弃" }), el("dd", { text: errDrop }))),
      hint ? el("p", { class: "embedding-hint" }, hint) : null);
  }

  function wechatSyncHealthCard(sync) {
    const s = sync || {};
    const badgeMap = {
      ok: ["ok", "正常"],
      stale_hint: ["warn", "建议刷新"],
      pending_harvest: ["warn", "待收割"],
      disabled: ["warn", "未开启"],
      never_run: ["warn", "未运行"],
      auth_required: ["err", "需重新授权"],
      no_whitelist_match: ["warn", "无名单命中"],
      error: ["err", "同步异常"],
    };
    const [kind, label] = badgeMap[s.state] || ["warn", "未知"];
    const hint = s.hint || (s.last_error_code ? `最近错误码：${s.last_error_code}` : !sync ? "当前服务未提供微信同步状态。" : null);

    return el("section", { class: "embedding-health", "aria-labelledby": "wechat-sync-health-heading" },
      el("div", { class: "embedding-head" },
        el("h2", { class: "section-title", id: "wechat-sync-health-heading", text: "微信同步新鲜度" }),
        stateTag(kind, label)),
      el("dl", { class: "embedding-details" },
        el("div", null, el("dt", { text: "最近连接" }), el("dd", { text: s.last_connected_at ? stamp(s.last_connected_at) : "—" })),
        el("div", null, el("dt", { text: "源端最新消息" }), el("dd", { text: s.source_latest_message_at ? stamp(s.source_latest_message_at) : "—" })),
        el("div", null, el("dt", { text: "上次拉到新消息" }), el("dd", { text: s.last_new_message_at ? stamp(s.last_new_message_at) : "—" }))),
      hint ? el("p", { class: "embedding-hint" }, hint) : null);
  }

  function renderHealth() {
    const box = $("#health-reader");
    const ov = state.overview;
    if (!ov) {
      fill(box, el("div", { class: "reader-empty" }, "体检数据暂时读取不到。",
        el("button", { type: "button", class: "btn-text", text: "重试刷新", on: { click: (event) => refreshHealth(event.currentTarget) } })));
      return;
    }
    const gw = ov.gateway || {};
    const gwKind = gw.state === "ok" ? "ok" : gw.state === "disabled" ? "warn" : "err";
    const bf = ov.backfill || { remaining: 0, processed: 0, done_ratio: 0 };
    const totalBf = (bf.remaining || 0) + (bf.processed || 0);
    const refresh = el("button", { type: "button", class: "btn-text", text: "刷新", on: { click: (event) => refreshHealth(event.currentTarget) } });
    const statusTag = (s) => (s === "success" ? stateTag("ok", "成功") : s === "partial" ? stateTag("warn", "部分完成") : stateTag("err", s || "未知"));

    fill(box,
      el("div", { class: "health-head" },
        el("div", null,
          metaLine(["系统体检", `生成于 ${stamp(ov.generated_at)}`, ov.index_error ? el("span", { class: "warm", text: "索引异常" }) : "索引正常"]),
          el("h1", { text: "静默体检" })),
        refresh),
      el("div", { class: "health-grid" },
        el("div", { class: "stat" }, el("span", { class: "stat-label", text: "本机 Magpie 网关" }),
          el("span", { class: "stat-value" }, stateTag(gwKind, gw.state === "ok" ? "正常" : gw.state === "disabled" ? "未探测" : "异常")),
          el("span", { class: "stat-sub", text: gw.latency_ms != null ? `延迟 ${gw.latency_ms} ms · ${gw.model_count ?? "—"} 个模型` : gw.message || "" })),
        el("div", { class: "stat" }, el("span", { class: "stat-label", text: "活跃记忆" }),
          el("span", { class: "stat-value", text: num(ov.counts.active) }),
          el("span", { class: "stat-sub", text: `冷库 ${num(ov.counts.archive)} · 索引 ${num(ov.index && ov.index.total)}` })),
        el("div", { class: "stat" }, el("span", { class: "stat-label", text: "待整理碎片" }),
          el("span", { class: "stat-value", text: num(ov.counts.inbox_pending) }),
          el("span", { class: "stat-sub", text: "等待下一次做梦消化" })),
        el("div", { class: "stat" }, el("span", { class: "stat-label", text: "待审提案" }),
          el("span", { class: "stat-value" }, proposalsError() ? stateTag("warn", "待审读取异常") : two(pendingProposals().length)),
          el("span", { class: "stat-sub", text: proposalsError() || (pendingProposals().length ? "前往提案静室审阅" : "已清零") }))),

      embeddingHealth(ov.embedding),
      telemetryHealthCard(ov.telemetry_health),
      wechatSyncHealthCard(ov.wechat_sync_health),

      el("h2", { class: "section-title", text: "历史倒序回溯" }),
      el("div", { class: "progress-row" },
        el("progress", { max: String(Math.max(1, totalBf)), value: String(bf.processed || 0), "aria-label": "历史回溯进度" }),
        el("span", { class: "num", text: `${Math.round((bf.done_ratio || 0) * 100)}%` })),
      el("p", { class: "meta", text: `已处理 ${num(bf.processed)} 份 · 剩余 ${num(bf.remaining)} 份（按天倒序消化）` }),

      el("h2", { class: "section-title", text: "四端收割" }),
      el("table", { class: "ledger" },
        el("thead", null, el("tr", null, el("th", { text: "来源" }), el("th", { text: "最后收割" }), el("th", { text: "日志数" }))),
        el("tbody", null, (ov.harvest || []).map((h) => el("tr", null,
          el("td", { text: h.source_agent }), el("td", { text: stamp(h.last_time) }), el("td", { text: num(h.files) }))))),

      el("h2", { class: "section-title", text: "最近日梦运行" }),
      el("table", { class: "ledger" },
        el("thead", null, el("tr", null, ["开始时间", "状态", "消化 / 新建 / 更新", "提案", "Token", "耗时"].map((t) => el("th", { text: t })))),
        el("tbody", null, (ov.dream_runs || []).slice(0, 8).map((r) => el("tr", null,
          el("td", null, stamp(r.started_at), r.error_message ? el("span", { class: "err", text: r.error_message }) : null),
          el("td", null, statusTag(r.status)),
          el("td", { text: `${r.inbox_consumed} / ${r.docs_created} / ${r.docs_updated}` }),
          el("td", { text: String(r.proposals_count) }),
          el("td", { text: num(r.tokens_used) }),
          el("td", { text: r.duration_seconds != null ? `${r.duration_seconds} s` : "—" }))))),
      el("h2", { class: "section-title", text: "周梦与月梦记录" }),
      periodRecords(),
    );
  }

  function periodRecords() {
    const records = state.reports.filter((report) => report.kind !== "daily");
    if (!records.length) return el("p", { class: "meta", text: state.reportsError || "暂无周梦或月梦记录。" });
    return el("ul", { class: "related" }, records.map((report) => el("li", null,
      el("a", { class: "related-item", href: `#/reports/${repKey(report)}` }, report.title,
        el("span", { class: "meta", text: report.date })))));
  }

  async function refreshHealth(button) {
    button.disabled = true;
    try {
      const results = await Promise.allSettled([refreshOverview(), refreshReports(), refreshProposals(true)]);
      const failure = results.find((result) => result.status === "rejected");
      if (failure) throw failure.reason;
      if (currentRoom === "health") renderHealth();
      toast("体检数据已刷新");
    } catch (err) {
      toast("刷新失败", err.message, true);
      if (currentRoom === "health") renderHealth();
    } finally {
      button.disabled = false;
    }
  }

  // =====================================================================
  //  路由：星海 ⇄ 静室
  // =====================================================================
  const ROOMS = ["vault", "proposals", "profile", "reports", "health"];
  const ROOM_TITLES = { vault: "库藏", proposals: "提案", profile: "侧写", reports: "晨报", health: "体检" };
  let currentRoom = null;

  function enterSky() {
    currentRoom = null;
    document.body.classList.remove("is-room");
    document.body.classList.add("is-sky");
    $("#room").hidden = true;
    $("#sky").inert = false;
    document.title = "个人记忆工作台";
    Sky.clearFocus();
    Sky.start();
  }

  function enterRoom(room, parts) {
    Sky.stop(); // 进入静室立即暂停星流动画
    Search.close();
    const changed = room !== currentRoom;
    currentRoom = room;
    if (changed && room === "vault") {
      Vault.loadedKey = null;
      Vault.docs.clear();
      Vault.rels.clear();
    }
    document.body.classList.remove("is-sky");
    document.body.classList.add("is-room");
    $("#room").hidden = false;
    $("#sky").inert = true;
    document.title = `${ROOM_TITLES[room]} · 个人记忆工作台`;
    for (const tab of $$(".room-tab")) {
      const on = tab.dataset.room === room;
      tab.classList.toggle("is-active", on);
      if (on) tab.setAttribute("aria-current", "page");
      else tab.removeAttribute("aria-current");
    }
    for (const view of $$(".room-view")) view.hidden = view.dataset.view !== room;
    if (changed) window.scrollTo(0, 0);
    const hash = location.hash;
    const run = {
      vault: () => showVault(parts),
      proposals: async () => {
        await ready;
        if (currentRoom !== "proposals") return;
        if (changed) {
          for (const p of pendingProposals()) if (p.mode === "rewrite") Prop.syncFiles.add(p.target_file);
          refreshProposals(false, true);
        }
        if (location.hash === hash) showProposals(parts);
      },
      profile: () => showProfile(parts),
      reports: () => showReports(parts),
      health: async () => { await ready; renderHealth(); },
    }[room];
    Promise.resolve(run()).catch((err) => toast("页面读取失败", err.message));
  }

  function route() {
    const raw = location.hash.replace(/^#\/?/, "");
    const parts = raw.split("/").filter(Boolean).map((s) => { try { return decodeURIComponent(s); } catch (_) { return s; } });
    if (parts[0] === "core" && parts.length === 2 && CORE_META.some((m) => m.file === parts[1])) {
      enterRoom("profile", parts.slice(1));
    } else if (ROOMS.includes(parts[0])) enterRoom(parts[0], parts.slice(1));
    else enterSky();
  }

  $("#room-back").addEventListener("click", () => { location.hash = "#/"; });

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    const typing = t?.matches?.("input, textarea, select") || t?.isContentEditable;
    const interactive = typing || t?.closest?.("button, a[href], summary, [role='button'], [role='link'], [role='textbox'], [role='combobox']");
    if (e.key === "/" && !interactive) {
      e.preventDefault();
      if (!currentRoom) {
        Sky.skipIntro();
        Search.focus();
      } else if (currentRoom === "vault" && Vault.mode === "list") $("#vault-q").focus();
      else { location.hash = "#/"; requestAnimationFrame(() => Search.focus()); }
    } else if (e.key === "Escape") {
      if (!currentRoom) {
        const skipped = Sky.skipIntro();
        if (skipped && t?.id !== "sky-search-input") {
          e.preventDefault();
          e.stopPropagation();
        }
      } else if (!typing) location.hash = "#/";
      else if (t.id === "vault-q") t.blur();
    } else if (!currentRoom && (e.key === " " || e.key === "Enter") && !interactive && Sky.skipIntro()) {
      e.preventDefault();
    }
  }, true);

  window.addEventListener("hashchange", route);

  // =====================================================================
  //  页面数据与首页日期跨度
  // =====================================================================
  function paintRange() {
    const days = state.overview?.daily_range;
    const dates = [days?.first, days?.last, ...state.reports.map((report) => report.date),
      ...Object.values(state.periodReports).flatMap((report) => report.dates)].filter(Boolean).sort();
    $("#sky-range").textContent = dates.length ? `${dotDate(dates[0])} ··· ${dotDate(dates.at(-1))}` : "— ··· —";
  }

  let overviewSeq = 0;
  async function refreshOverview() {
    const my = ++overviewSeq;
    const { overview: o } = await getJSON("overview");
    if (my !== overviewSeq) return;
    state.overview = o;
    Sky.setData({ active: o.counts.active, backfill: o.backfill.remaining, inbox: o.counts.inbox_pending,
      archive: o.counts.archive, projects: o.project_total ?? o.projects?.length ?? 0, core: o.core, proposalsError: proposalsError() });
    paintRange();
  }

  async function refreshReports() {
    try {
      state.reports = (await getJSON("reports")).reports || [];
      state.reportsError = null;
    } catch (err) {
      state.reportsError = err.message;
      throw err;
    }
    Rep.cache.clear();
    state.periodReports = {};
    Sky.setData({ reports: state.reports, periodReports: state.periodReports });
    paintRange();
    for (const kind of ["weekly", "monthly"]) {
      const latest = state.reports.find((report) => report.kind === kind);
      if (!latest) continue;
      getJSON(`report?date=${enc(latest.date)}&kind=${kind}`).then(({ content }) => {
        if (!state.reports.includes(latest)) return;
        const key = repKey(latest);
        Rep.cache.set(key, content);
        state.periodReports[key] = extractPeriodReport(content);
        Sky.setData({ periodReports: state.periodReports });
        paintRange();
      }).catch(() => { /* 打开报告时会重新读取并显示接口错误。 */ });
    }
  }

  Sky.resize();
  const ready = Promise.allSettled([refreshOverview(), refreshProposals(), refreshReports()]);
  route();
})();
