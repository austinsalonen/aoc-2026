/* Tiny stepper framework for SVG walkthroughs.  No dependencies.
 *
 *   Anim(el, {
 *     code:  ["line", ...],                      // optional asm listing shown beside the canvas
 *     steps: [{ cap: "caption", lines: [3,4], draw(ctx) }, ...],
 *     setup(ctx)                                 // optional: builds static parts once; ctx.svg is the root
 *     vb: "0 0 W H"                              // viewBox
 *   })
 *
 * Each step's draw(ctx) runs with ctx.step set; it may create elements once
 * and toggle classes on later steps.  ctx.g is a <g> emptied before each draw
 * for per-step scratch drawing; everything else persists.
 */
(function () {
  const NS = 'http://www.w3.org/2000/svg';

  function el(tag, attrs, ...kids) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) {
      if (k === 'class') e.setAttribute('class', attrs[k]);
      else if (k === 'text') e.textContent = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    for (const k of kids) if (k) e.appendChild(k);
    return e;
  }
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === 'class') e.className = attrs[k];
      else if (k === 'text') e.textContent = attrs[k];
      else if (k === 'html') e.innerHTML = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    for (const k of kids) if (k) e.appendChild(typeof k === 'string' ? document.createTextNode(k) : k);
    return e;
  }

  /* A row of cells (lanes).  Returns {g, cells:[{g,rect,text}], set(i, text, cls)} */
  function cells(parent, { x, y, n, w, h = 22, gap = 2, cls = '', label, labelX, vals = [], font }) {
    const g = el('g', { class: 'cells' });
    parent.appendChild(g);
    const out = [];
    for (let i = 0; i < n; i++) {
      const cx = x + i * (w + gap);
      const cg = el('g', { class: 'cell ' + cls });
      const r = el('rect', { x: cx, y, width: w, height: h, rx: 3 });
      const t = el('text', { x: cx + w / 2, y: y + h / 2, text: vals[i] == null ? '' : String(vals[i]) });
      if (font) t.setAttribute('font-size', font);
      cg.appendChild(r); cg.appendChild(t); g.appendChild(cg);
      out.push({ g: cg, rect: r, text: t, x: cx, cx: cx + w / 2, y, w, h });
    }
    if (label) g.appendChild(el('text', { class: 'lbl m', x: labelX == null ? x - 8 : labelX, y: y + h / 2 + 4, 'text-anchor': 'end', text: label }));
    return {
      g, cells: out,
      set(i, text, cls) {
        const c = out[i]; if (!c) return;
        if (text != null) c.text.textContent = String(text);
        if (cls != null) c.g.setAttribute('class', 'cell ' + cls);
      },
      cls(c) { for (const k of out) k.g.setAttribute('class', 'cell ' + c); },
      vals(arr, cls) { arr.forEach((v, i) => this.set(i, v, cls)); },
      show(b) { g.setAttribute('class', 'cells' + (b === false ? ' hide' : '')); }
    };
  }

  function arrow(parent, x1, y1, x2, y2, cls = '') {
    const p = el('path', { class: 'arrow ' + cls, d: `M${x1} ${y1} L${x2} ${y2}` });
    parent.appendChild(p); return p;
  }
  function text(parent, x, y, s, cls = 'lbl', extra) {
    const t = el('text', Object.assign({ class: cls, x, y, text: s }, extra || {}));
    parent.appendChild(t); return t;
  }
  function brace(parent, x1, x2, y, label, cls = 'note') {
    const g = el('g');
    g.appendChild(el('path', { class: 'arrow', style: 'marker-end:none', d: `M${x1} ${y} L${x1} ${y + 5} L${x2} ${y + 5} L${x2} ${y}` }));
    g.appendChild(el('text', { class: cls, x: (x1 + x2) / 2, y: y + 18, 'text-anchor': 'middle', text: label }));
    parent.appendChild(g); return g;
  }

  function highlightAsm(line) {
    // very small tokenizer: comments after '#', mnemonics first word, numbers
    const i = line.indexOf('#');
    let code = i >= 0 ? line.slice(0, i) : line, cm = i >= 0 ? line.slice(i) : '';
    const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    return esc(code) + (cm ? `<span class="cm">${esc(cm)}</span>` : '');
  }

  function Anim(root, spec) {
    if (typeof root === 'string') root = document.getElementById(root);
    root.classList.add('anim');
    if (!spec.code) root.classList.add('nocode');
    const stage = h('div', { class: 'stage' });
    const canvas = h('div', { class: 'canvas' });
    const svg = el('svg', { viewBox: spec.vb || '0 0 720 300', xmlns: NS });
    const defs = el('defs');
    defs.innerHTML = `<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="context-stroke"/></marker>`;
    svg.appendChild(defs);
    canvas.appendChild(svg);
    stage.appendChild(canvas);
    let codeLines = [];
    if (spec.code) {
      const code = h('div', { class: 'code' });
      spec.code.forEach((l, i) => { const d = h('div', { html: highlightAsm(l) || ' ' }); code.appendChild(d); codeLines.push(d); });
      stage.appendChild(code);
    }
    root.appendChild(stage);

    const bar = h('div', { class: 'bar' });
    const bPrev = h('button', { text: '‹', title: 'previous step' });
    const bPlay = h('button', { class: 'play', text: 'Play' });
    const bNext = h('button', { text: '›', title: 'next step' });
    const cap = h('div', { class: 'cap' });
    const pos = h('span', { class: 'pos' });
    const range = h('input', { type: 'range', min: 0, max: spec.steps.length - 1, value: 0 });
    bar.append(bPrev, bPlay, bNext, cap, pos, range);
    root.appendChild(bar);

    const persist = el('g', { class: 'persist' });
    const scratch = el('g', { class: 'scratch' });
    svg.append(persist, scratch);
    const ctx = { svg, g: scratch, p: persist, el, cells, arrow, text, brace, step: 0, state: {}, root };
    if (spec.setup) spec.setup(ctx);

    let cur = -1, timer = null;
    function show(i, dir) {
      i = Math.max(0, Math.min(spec.steps.length - 1, i));
      // Steps are written incrementally: to jump backwards, replay from 0.
      if (i < cur || cur < 0 || dir === 'reset') {
        scratch.replaceChildren(); persist.replaceChildren(); ctx.state = {};
        if (spec.setup) spec.setup(ctx);
        cur = -1;
      }
      for (let k = cur + 1; k <= i; k++) {
        scratch.replaceChildren();
        ctx.step = k; spec.steps[k].draw(ctx, k === i);
      }
      cur = i;
      const st = spec.steps[i];
      cap.innerHTML = st.cap || '';
      pos.textContent = `${i + 1} / ${spec.steps.length}`;
      range.value = i;
      codeLines.forEach((d, n) => d.classList.toggle('hl', !!(st.lines && st.lines.includes(n + 1))));
      const hl = codeLines.find(d => d.classList.contains('hl'));
      if (hl) { const c = hl.parentElement; c.scrollTop = Math.max(0, hl.offsetTop - c.clientHeight / 2); }   // scroll the pane, never the page
    }
    function stop() { if (timer) clearInterval(timer); timer = null; bPlay.textContent = 'Play'; }
    function play() {
      if (timer) return stop();
      bPlay.textContent = 'Pause';
      if (cur >= spec.steps.length - 1) show(0, 'reset');
      timer = setInterval(() => {
        if (cur >= spec.steps.length - 1) return stop();
        show(cur + 1);
      }, spec.ms || 1800);
    }
    bPrev.onclick = () => { stop(); show(cur - 1); };
    bNext.onclick = () => { stop(); show(cur + 1); };
    bPlay.onclick = play;
    range.oninput = () => { stop(); show(+range.value); };
    root.tabIndex = 0;
    root.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight') { stop(); show(cur + 1); e.preventDefault(); }
      if (e.key === 'ArrowLeft') { stop(); show(cur - 1); e.preventDefault(); }
      if (e.key === ' ') { play(); e.preventDefault(); }
    });
    // ?step=N (or #step=N) opens every animation on the page at step N: handy for links and screenshots
    const m = /[?#&]step=(\d+)/.exec(location.search + location.hash);
    show(m ? +m[1] : 0, 'reset');
    return { show, play, stop };
  }

  window.Anim = Anim;
  window.SV = { el, h, cells, arrow, text, brace };
  // helpers for formatting
  window.hex = (v, w = 2) => '0x' + v.toString(16).toUpperCase().padStart(w, '0');
  window.bits = (v, w) => v.toString(2).padStart(w, '0');
})();
