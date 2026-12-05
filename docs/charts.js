/* Charts for the project page. Plain SVG, no library.
   Numbers come from the paper's tables and reports/ (bootstrap, CMC logs, deployment cost). */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var REDUCE = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var C = { navy: "#0b1d45", blue: "#17357a", blueSoft: "#8fa3cc", gold: "#c9a227", goldMark: "#a8820f", goldInk: "#8a6a05", line: "#dce2ec", muted: "#5b6886" };

  /* ---------------- data ---------------- */
  var BACKBONES = [ // mAP per benchmark, mean of 3 seeds (paper Table 5)
    { name: "Strong Baseline", short: "SBS", def: { market: 67.4, msmt: 15.5, duke: 52.5, occ: 26.9, avg: 40.6 }, arc: { market: 69.8, msmt: 23.5, duke: 56.9, occ: 28.9, avg: 44.8 } },
    { name: "OSNet", short: "OSNet", def: { market: 69.3, msmt: 21.5, duke: 56.3, occ: 27.3, avg: 43.6 }, arc: { market: 64.7, msmt: 23.0, duke: 54.4, occ: 25.9, avg: 42.0 } },
    { name: "ConvNeXt-S", short: "ConvNeXt-S", def: { market: 59.0, msmt: 13.7, duke: 51.5, occ: 25.2, avg: 37.4 }, arc: { market: 61.9, msmt: 15.3, duke: 55.1, occ: 27.7, avg: 40.0 } }
  ];
  var MARGINS = [ // average mAP at m = 0.25, 0.35, 0.5, and the default loss
    { name: "Strong Baseline", m: [41.6, 44.8, 43.7], def: 40.6 },
    { name: "OSNet", m: [38.3, 42.0, 43.0], def: 43.6 },
    { name: "ConvNeXt-S", m: [37.4, 40.0, 37.4], def: 37.4 }
  ];
  var SLOPE = [ // [label, validation rank, benchmark rank, avg mAP, family]
    ["SphereFace2 + T", 1, 5, 36.7, "sf2"], ["SphereFace2", 2, 7, 35.4, "sf2"],
    ["ArcFace + T", 3, 2, 44.3, "arc"], ["ArcFace", 4, 1, 44.8, "arc"],
    ["Sub-center + T", 5, 3, 42.1, ""], ["Linear softmax", 6, 6, 36.2, ""],
    ["Linear + T", 7, 8, 33.9, ""], ["Sub-center ArcFace", 8, 4, 40.6, ""]
  ];
  var FOREST = [ // [label, delta, ci_lo, ci_hi, seed+query lo, hi]; group headers have a null delta
    ["ArcFace vs. default loss", null],
    ["Strong Baseline", 4.25, 3.95, 4.55, 3.45, 5.04],
    ["OSNet", -1.61, -1.86, -1.35, -1.96, -1.24],
    ["ConvNeXt-S", 2.61, 2.33, 2.89, 1.55, 3.98],
    ["Strong Baseline, both + triplet", 3.77, 3.51, 4.03, 2.99, 4.55],
    ["Adding triplet loss (Strong Baseline)", null],
    ["Linear softmax", -2.30, -2.49, -2.12, -2.65, -1.96],
    ["ArcFace", -0.48, -0.63, -0.33, -0.82, -0.12],
    ["Sub-center ArcFace", 1.56, 1.39, 1.74, 0.95, 2.23],
    ["SphereFace2", 1.28, 1.06, 1.49, -0.50, 3.70]
  ];
  var CMC = {"B2":{"market1501":{"m":[87.84,91.45,92.97,94.02,94.71,95.32,95.71,96.09,96.41,96.59,96.73,96.97,97.21,97.41,97.54,97.61,97.7,97.78,97.9,97.97],"s":[0.25,0.29,0.17,0.23,0.15,0.32,0.25,0.09,0.14,0.08,0.1,0.06,0.05,0.1,0.12,0.14,0.16,0.15,0.15,0.1]},"msmt17":{"m":[49.29,55.3,58.71,61.1,63.04,64.68,66.01,67.03,67.96,68.82,69.53,70.29,70.87,71.45,71.97,72.56,73.06,73.54,73.98,74.35],"s":[0.52,0.6,0.78,0.65,0.62,0.73,0.67,0.74,0.73,0.66,0.66,0.63,0.61,0.66,0.65,0.57,0.53,0.53,0.57,0.57]},"dukemtmc":{"m":[73.38,79.1,81.84,83.78,85.04,85.88,86.61,87.4,88.08,88.42,88.93,89.45,89.75,90.01,90.28,90.53,90.69,90.95,91.13,91.26],"s":[0.55,0.52,0.26,0.14,0.3,0.19,0.26,0.19,0.14,0.23,0.25,0.25,0.22,0.25,0.29,0.39,0.39,0.43,0.41,0.27]},"occludedduke":{"m":[37.13,43.45,47.1,49.46,51.4,53.05,54.56,55.81,56.89,57.75,58.66,59.41,60.17,60.89,61.55,62.17,62.68,63.2,63.62,64.03],"s":[0.62,0.54,0.2,0.18,0.47,0.61,0.71,0.6,0.59,0.7,0.82,0.89,1.01,1.05,1.03,0.94,1.07,1.2,1.14,1.23]}},"R0":{"market1501":{"m":[86.69,90.65,92.54,93.76,94.56,95.31,95.76,96.19,96.39,96.61,96.83,97.06,97.25,97.33,97.44,97.65,97.81,97.87,97.96,98.07],"s":[0.6,0.4,0.33,0.32,0.21,0.21,0.3,0.24,0.31,0.3,0.18,0.19,0.28,0.29,0.27,0.18,0.17,0.15,0.12,0.11]},"msmt17":{"m":[37.54,44.36,48.47,51.3,53.5,55.4,56.88,58.27,59.5,60.6,61.64,62.58,63.33,64.06,64.76,65.3,65.99,66.56,66.99,67.48],"s":[0.4,0.52,0.77,0.79,0.7,0.72,0.71,0.73,0.65,0.58,0.65,0.7,0.64,0.57,0.6,0.62,0.7,0.61,0.58,0.51]},"dukemtmc":{"m":[71.17,76.97,79.79,81.54,83.47,84.52,85.56,86.21,86.74,87.24,87.75,88.21,88.52,88.78,88.96,89.24,89.48,89.68,89.93,90.26],"s":[1.15,0.74,0.74,0.86,0.44,0.62,0.32,0.26,0.5,0.45,0.51,0.53,0.42,0.51,0.55,0.37,0.38,0.43,0.45,0.47]},"occludedduke":{"m":[36.23,43.86,47.95,50.77,52.94,54.57,56.09,57.35,58.24,59.19,59.92,60.68,61.3,62.02,62.62,63.2,63.68,64.27,64.72,65.17],"s":[1.23,0.84,1.1,0.95,0.71,0.87,0.84,0.95,1.18,1.49,1.64,1.72,1.85,1.99,2.15,2.01,1.89,1.62,1.56,1.44]}}}; // reports/paper_figs/cmc_from_logs.json: B2 = ArcFace, R0 = default, mean/std over 3 seeds
  var COST = [ // deployed params (M), avg mAP default / ArcFace, GPU throughput (img/s)
    { name: "Strong Baseline", p: 23.54, def: 40.6, arc: 44.8, tput: 1002, lat: 8.9 },
    { name: "OSNet", p: 1.91, def: 43.6, arc: 42.0, tput: 1462, lat: 12.7 },
    { name: "ConvNeXt-S", p: 49.45, def: 37.4, arc: 40.0, tput: 657, lat: 11.0 }
  ];

  /* ---------------- helpers ---------------- */
  function el(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function scale(d0, d1, r0, r1) {
    var f = function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); };
    f.d = [d0, d1]; return f;
  }
  function fmt(v, signed) { var s = v.toFixed(1); return signed && v > 0 ? "+" + s : s.replace("-", "−"); }
  function fmt2(v) { var s = Math.abs(v).toFixed(2); return (v < 0 ? "−" : "+") + s; }
  function ticks(lo, hi, step) { var t = []; for (var v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) t.push(+v.toFixed(4)); return t; }

  var tip = document.getElementById("tip");
  function showTip(html, cx, cy) {
    tip.innerHTML = html;
    tip.classList.add("on");
    var r = tip.getBoundingClientRect(), pad = 12;
    var x = cx + 14, y = cy - r.height - 10;
    if (x + r.width > window.innerWidth - pad) x = cx - r.width - 14;
    if (y < pad) y = cy + 16;
    tip.style.left = (x + window.scrollX) + "px";
    tip.style.top = (y + window.scrollY) + "px";
  }
  function hideTip() { tip.classList.remove("on"); }

  function mount(id, draw) {
    var fig = document.getElementById(id); if (!fig) return;
    var box = fig.querySelector(".svgbox"), lastW = 0;
    function render() {
      var w = Math.round(box.clientWidth); if (!w || w === lastW) return; lastW = w;
      box.innerHTML = ""; draw(box, w, fig);
    }
    render();
    if (window.ResizeObserver) new ResizeObserver(render).observe(box); else window.addEventListener("resize", render);
    return function () { lastW = 0; render(); };
  }
  function svgFor(box, w, h, label) {
    var s = el("svg", { viewBox: "0 0 " + w + " " + h, width: w, height: h, role: "img", "aria-label": label }, box);
    return s;
  }
  function tween(from, to, ms, step) {
    if (REDUCE || ms <= 0) { step(1); return; }
    var t0 = performance.now();
    (function f(now) {
      var p = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(2, -10 * p);
      step(p >= 1 ? 1 : e);
      if (p < 1) requestAnimationFrame(f);
    })(t0);
  }

  /* ---------------- 1. dumbbell: default -> ArcFace per backbone ---------------- */
  (function () {
    var key = "avg", prev = null, svgRefs = null;
    var LABELS = { avg: "Average", market: "Market-1501", msmt: "MSMT17", duke: "DukeMTMC-reID", occ: "Occluded-Duke" };
    function domain(k) {
      var vs = []; BACKBONES.forEach(function (b) { vs.push(b.def[k], b.arc[k]); });
      var lo = Math.min.apply(0, vs), hi = Math.max.apply(0, vs), span = Math.max(4, hi - lo);
      return [Math.floor(lo - span * 0.18), Math.ceil(hi + span * 0.18)];
    }
    function draw(box, w) {
      var narrow = w < 520, L = narrow ? 92 : 132, R = narrow ? 46 : 64, rowH = 68, top = 22, h = top + rowH * 3 + 34;
      var s = svgFor(box, w, h, "mAP for the default loss and ArcFace on each backbone");
      var gGrid = el("g", { "class": "grid" }, s), gAxis = el("g", { "class": "axis" }, s);
      var rows = BACKBONES.map(function (b, i) {
        var y = top + rowH * i + rowH / 2, g = el("g", {}, s);
        el("text", { x: 0, y: y + 4.5, "class": "lab" }, g, b.name);
        var ln = el("line", { y1: y, y2: y, stroke: C.goldMark, "stroke-width": 2.5 }, g);
        var head = el("path", { fill: C.goldMark }, g);
        var dDef = el("circle", { cy: y, r: 7.5, fill: "#fff", stroke: C.blue, "stroke-width": 2.5 }, g);
        var dArc = el("circle", { cy: y, r: 7.5, fill: C.goldMark }, g);
        var tDef = el("text", { y: y - 15, "text-anchor": "middle", "class": "val blue" }, g);
        var tArc = el("text", { y: y - 15, "text-anchor": "middle", "class": "val gold" }, g);
        var tDelta = el("text", { x: w, y: y + 4.5, "text-anchor": "end", "class": "val" }, g);
        var hit = el("rect", { x: 0, y: y - rowH / 2, width: w, height: rowH, "class": "hit" }, g);
        hit.addEventListener("pointermove", function (e) {
          var d = b.arc[key] - b.def[key];
          showTip("<b>" + b.name + "</b>, " + LABELS[key] + "<br>Default loss <span class='num'>" + b.def[key].toFixed(1) + "</span> &rarr; ArcFace <span class='num'>" + b.arc[key].toFixed(1) + "</span> (<span class='num'>" + fmt(d, true) + "</span>)", e.clientX, e.clientY);
        });
        hit.addEventListener("pointerleave", hideTip);
        return { b: b, y: y, ln: ln, head: head, dDef: dDef, dArc: dArc, tDef: tDef, tArc: tArc, tDelta: tDelta };
      });
      svgRefs = { s: s, w: w, L: L, R: R, h: h, gGrid: gGrid, gAxis: gAxis, rows: rows };
      place(1, null);
    }
    function place(p, from) {
      var r = svgRefs, dom = domain(key), d0 = from ? from.dom : dom;
      var lo = d0[0] + (dom[0] - d0[0]) * p, hi = d0[1] + (dom[1] - d0[1]) * p;
      var x = scale(lo, hi, r.L, r.w - r.R);
      r.gGrid.innerHTML = ""; r.gAxis.innerHTML = "";
      var step = (hi - lo) > 24 ? 10 : (hi - lo) > 10 ? 5 : 2;
      ticks(lo, hi, step).forEach(function (t) {
        el("line", { x1: x(t), x2: x(t), y1: 8, y2: r.h - 26 }, r.gGrid);
        el("text", { x: x(t), y: r.h - 8, "text-anchor": "middle" }, r.gAxis, t);
      });
      r.rows.forEach(function (row, i) {
        var a0 = from ? from.v[i][0] : row.b.def[key], b0 = from ? from.v[i][1] : row.b.arc[key];
        var va = a0 + (row.b.def[key] - a0) * p, vb = b0 + (row.b.arc[key] - b0) * p;
        var xa = x(va), xb = x(vb), dir = xb >= xa ? 1 : -1, gap = 11;
        var x1 = xa + dir * 9, x2 = xb - dir * gap;
        if ((x2 - x1) * dir < 2) x2 = x1 + dir * 2;
        row.ln.setAttribute("x1", x1); row.ln.setAttribute("x2", x2);
        row.head.setAttribute("d", "M" + (xb - dir * 9.5) + "," + row.y + " l" + (-dir * 8) + ",-5 v10 z");
        row.dDef.setAttribute("cx", xa); row.dArc.setAttribute("cx", xb);
        var close = Math.abs(xb - xa) < 46;
        row.tDef.setAttribute("x", xa + (close ? -dir * 14 : 0)); row.tDef.textContent = va.toFixed(1);
        row.tArc.setAttribute("x", xb + (close ? dir * 14 : 0)); row.tArc.textContent = vb.toFixed(1);
        var d = row.b.arc[key] - row.b.def[key];
        row.tDelta.textContent = fmt(d, true);
        row.tDelta.setAttribute("class", "val " + (d >= 0 ? "gold" : "blue"));
      });
    }
    mount("chart-dumbbell", draw);
    var fig = document.getElementById("chart-dumbbell");
    fig.querySelectorAll(".seg button").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (btn.dataset.k === key) return;
        var from = { dom: domain(key), v: BACKBONES.map(function (b) { return [b.def[key], b.arc[key]]; }) };
        fig.querySelectorAll(".seg button").forEach(function (o) { o.setAttribute("aria-pressed", String(o === btn)); });
        key = btn.dataset.k;
        tween(0, 1, 520, function (p) { place(p, from); });
      });
    });
  })();

  /* ---------------- 2. margins: small multiples ---------------- */
  mount("chart-margins", function (box, w) {
    var cols = w < 560 ? 1 : 3, gapX = 28, pw = (w - gapX * (cols - 1)) / cols, ph = 210, gapY = 26;
    var rows = Math.ceil(3 / cols), h = rows * ph + (rows - 1) * gapY;
    var s = svgFor(box, w, h, "Average mAP of ArcFace at three margins on each backbone, with the default loss for reference");
    var MS = [0.25, 0.35, 0.5];
    MARGINS.forEach(function (b, i) {
      var ox = (i % cols) * (pw + gapX), oy = Math.floor(i / cols) * (ph + gapY);
      var g = el("g", { transform: "translate(" + ox + "," + oy + ")" }, s);
      var L = 30, Rr = 14, T = 34, B = 30;
      var x = scale(0.22, 0.53, L, pw - Rr), y = scale(35, 46.5, ph - B, T);
      el("text", { x: 0, y: 14, "class": "ptitle" }, g, b.name);
      var grid = el("g", { "class": "grid" }, g), ax = el("g", { "class": "axis" }, g);
      [36, 40, 44].forEach(function (t) { el("line", { x1: L, x2: pw - Rr, y1: y(t), y2: y(t) }, grid); el("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end" }, ax, t); });
      MS.forEach(function (m) { el("text", { x: x(m), y: ph - 8, "text-anchor": "middle" }, ax, m.toFixed(2)); });
      el("line", { x1: L, x2: pw - Rr, y1: y(b.def), y2: y(b.def), stroke: C.blue, "stroke-width": 2, "stroke-dasharray": "5 4" }, g);
      // place "default x" where no point or point label sits: try right/left, below/above the line
      var dy = y(b.def), lw = 78;
      // occupied: each point with its value label above it, plus samples along the line
      var occupied = MS.map(function (m, k) { var cx = x(m), cy = y(b.m[k]); return [cx - 20, cy - 28, cx + 20, cy + 9]; });
      for (var sk = 0; sk < 2; sk++) for (var st = 0; st <= 1; st += 0.05) {
        var sx = x(MS[sk]) + (x(MS[sk + 1]) - x(MS[sk])) * st, sy = y(b.m[sk]) + (y(b.m[sk + 1]) - y(b.m[sk])) * st;
        occupied.push([sx - 2, sy - 2, sx + 2, sy + 2]);
      }
      var spot = null;
      [["default " + b.def.toFixed(1), lw], [b.def.toFixed(1), 30]].some(function (v) {
        var cands = [];
        [pw - Rr - v[1], L + 4, (L + pw - Rr - v[1]) / 2].forEach(function (cxx) { cands.push([cxx, dy + 5], [cxx, dy - 19]); });
        var ok = cands.filter(function (c) {
          return !occupied.some(function (o) { return c[0] < o[2] && c[0] + v[1] > o[0] && c[1] < o[3] && c[1] + 14 > o[1]; });
        })[0];
        if (ok) spot = [ok[0], ok[1], v[0]];
        return !!ok;
      });
      if (!spot) spot = [L + 4, dy - 19, b.def.toFixed(1)];
      el("text", { x: spot[0], y: spot[1] + 11, "class": "val blue" }, g, spot[2]);
      el("path", { d: MS.map(function (m, k) { return (k ? "L" : "M") + x(m) + "," + y(b.m[k]); }).join(" "), fill: "none", stroke: C.goldMark, "stroke-width": 2.5, "stroke-linejoin": "round" }, g);
      var best = b.m.indexOf(Math.max.apply(0, b.m));
      MS.forEach(function (m, k) {
        var cx = x(m), cy = y(b.m[k]);
        if (k === best) el("circle", { cx: cx, cy: cy, r: 10, fill: "none", stroke: C.goldMark, "stroke-width": 1.2, opacity: 0.6 }, g);
        el("circle", { cx: cx, cy: cy, r: 5.5, fill: C.goldMark, stroke: "#fff", "stroke-width": 2 }, g);
        var below = b.def > b.m[k] && y(b.def) - cy > -4 && y(b.def) - cy < 22;
        el("text", { x: cx, y: below ? cy + 22 : cy - 14, "text-anchor": "middle", "class": "val" + (k === best ? " gold" : "") }, g, b.m[k].toFixed(1));
        var hit = el("circle", { cx: cx, cy: cy, r: 16, "class": "hit" }, g);
        hit.addEventListener("pointermove", function (e) {
          var d = b.m[k] - b.def;
          showTip("<b>" + b.name + "</b>, ArcFace m = " + m.toFixed(2) + "<br>mAP <span class='num'>" + b.m[k].toFixed(1) + "</span>, " + fmt(d, true) + " vs. default", e.clientX, e.clientY);
        });
        hit.addEventListener("pointerleave", hideTip);
      });
      el("text", { x: (L + pw - Rr) / 2, y: ph + 6, "text-anchor": "middle", "class": "tick", opacity: 0 }, g, "");
    });
  });

  /* ---------------- 3. slope: validation rank vs benchmark rank ---------------- */
  mount("chart-slope", function (box, w) {
    var narrow = w < 520, lw = narrow ? 108 : 150, x1 = lw + 12, x2 = w - (narrow ? 150 : 200), top = 40, step = 38, h = top + step * 7 + 22;
    var s = svgFor(box, w, h, "Validation rank against unseen-benchmark rank for the eight loss configurations");
    var ax = el("g", { "class": "axis" }, s);
    el("text", { x: x1, y: 14, "text-anchor": "middle" }, ax, "VALIDATION");
    el("text", { x: x2, y: 14, "text-anchor": "middle" }, ax, "BENCHMARKS");
    var y = function (r) { return top + (r - 1) * step; };
    var groups = [];
    SLOPE.slice().sort(function (a, b) { return (a[4] ? 1 : 0) - (b[4] ? 1 : 0); }).forEach(function (r) {
      var col = r[4] === "arc" ? C.goldMark : r[4] === "sf2" ? C.blue : "#b4bdcc";
      var cls = r[4] === "arc" ? "gold" : r[4] === "sf2" ? "blue" : "muted";
      var g = el("g", {}, s);
      el("line", { x1: x1, y1: y(r[1]), x2: x2, y2: y(r[2]), stroke: col, "stroke-width": r[4] ? 2.6 : 1.6 }, g);
      el("circle", { cx: x1, cy: y(r[1]), r: 5, fill: col }, g);
      el("circle", { cx: x2, cy: y(r[2]), r: 5, fill: col }, g);
      el("text", { x: x1 - 14, y: y(r[1]) + 4.5, "text-anchor": "end", "class": "lab " + cls }, g, (narrow ? r[0].replace("Sub-center ArcFace", "Sub-center") : r[0]));
      el("text", { x: x2 + 14, y: y(r[2]) + 4.5, "class": "lab " + cls }, g, (narrow ? r[0].replace("Sub-center ArcFace", "Sub-center").replace("Linear softmax", "Linear") : r[0]));
      el("text", { x: w, y: y(r[2]) + 4.5, "text-anchor": "end", "class": "val" + (r[4] === "arc" ? " gold" : r[4] === "sf2" ? " blue" : "") }, g, r[3].toFixed(1));
      var hit = el("path", { d: "M" + (x1 - lw) + "," + (y(r[1]) - 12) + " L" + x1 + "," + (y(r[1]) - 12) + " L" + x2 + "," + (y(r[2]) - 12) + " L" + w + "," + (y(r[2]) - 12) + " L" + w + "," + (y(r[2]) + 12) + " L" + x2 + "," + (y(r[2]) + 12) + " L" + x1 + "," + (y(r[1]) + 12) + " L" + (x1 - lw) + "," + (y(r[1]) + 12) + "Z", "class": "hit" }, g);
      hit.addEventListener("pointerenter", function () { groups.forEach(function (o) { if (o !== g) o.classList.add("dim"); }); });
      hit.addEventListener("pointermove", function (e) { showTip("<b>" + r[0] + "</b><br>Validation rank <span class='num'>" + r[1] + "</span> &rarr; benchmark rank <span class='num'>" + r[2] + "</span><br>Average mAP <span class='num'>" + r[3].toFixed(1) + "</span>", e.clientX, e.clientY); });
      hit.addEventListener("pointerleave", function () { groups.forEach(function (o) { o.classList.remove("dim"); }); hideTip(); });
      groups.push(g);
    });
    el("text", { x: w, y: 14, "text-anchor": "end" }, ax, "mAP");
  });

  /* ---------------- 4. forest plot ---------------- */
  mount("chart-forest", function (box, w) {
    var narrow = w < 560, L = narrow ? 150 : 230, R = 56, rowH = 30, top = 8, h = top + rowH * FOREST.length + 34;
    var s = svgFor(box, w, h, "Paired-bootstrap differences in average mAP with 95% intervals");
    var x = scale(-3, 5.5, L, w - R);
    var grid = el("g", { "class": "grid" }, s), ax = el("g", { "class": "axis" }, s);
    [-2, 0, 2, 4].forEach(function (t) { el("line", { x1: x(t), x2: x(t), y1: top, y2: h - 26 }, grid); el("text", { x: x(t), y: h - 8, "text-anchor": "middle" }, ax, t === 0 ? "0" : fmt(t, true)); });
    el("line", { x1: x(0), x2: x(0), y1: top, y2: h - 26, "class": "zero" }, s);
    var gi = -1;
    FOREST.forEach(function (r, i) {
      var y = top + rowH * i + rowH / 2;
      if (r[1] === null) { gi++; el("text", { x: 0, y: y + 5, "class": "ptitle" }, s, narrow ? r[0].replace(" (Strong Baseline)", "") : r[0]); return; }
      var col = gi === 0 ? C.goldMark : C.blue;
      var g = el("g", {}, s);
      el("text", { x: 12, y: y + 4.5, "class": "lab" }, g, narrow ? r[0].replace("Strong Baseline, both + triplet", "SBS, both + T").replace("Sub-center ArcFace", "Sub-center") : r[0]);
      el("line", { x1: x(r[4]), x2: x(r[5]), y1: y, y2: y, stroke: col, "stroke-width": 1.6 }, g);
      el("line", { x1: x(r[2]), x2: x(r[3]), y1: y, y2: y, stroke: col, "stroke-width": 7, "stroke-linecap": "round" }, g);
      el("circle", { cx: x(r[1]), cy: y, r: 4.6, fill: "#fff", stroke: col, "stroke-width": 2 }, g);
      el("text", { x: w, y: y + 4.5, "text-anchor": "end", "class": "val" + (r[4] < 0 && r[5] > 0 ? "" : gi === 0 ? " gold" : " blue") }, g, fmt2(r[1]));
      var hit = el("rect", { x: 0, y: y - rowH / 2, width: w, height: rowH, "class": "hit" }, g);
      hit.addEventListener("pointermove", function (e) {
        var crosses = r[4] < 0 && r[5] > 0;
        showTip("<b>" + r[0] + "</b><br>&Delta; mAP <span class='num'>" + fmt2(r[1]) + "</span><br>queries [<span class='num'>" + r[2].toFixed(2) + ", " + r[3].toFixed(2) + "</span>]<br>queries + seeds [<span class='num'>" + r[4].toFixed(2) + ", " + r[5].toFixed(2) + "</span>]" + (crosses ? "<br>crosses zero: uncertain" : ""), e.clientX, e.clientY);
      });
      hit.addEventListener("pointerleave", hideTip);
    });
  });

  /* ---------------- 5. CMC small multiples ---------------- */
  mount("chart-cmc", function (box, w) {
    var DS = [["market1501", "Market-1501"], ["msmt17", "MSMT17"], ["dukemtmc", "DukeMTMC-reID"], ["occludedduke", "Occluded-Duke"]];
    var cols = w < 560 ? 1 : 2, gapX = 30, gapY = 26, pw = (w - gapX * (cols - 1)) / cols, ph = 200;
    var h = Math.ceil(4 / cols) * (ph + gapY) - gapY;
    var s = svgFor(box, w, h, "Cumulative match curves for ArcFace and the default loss on four benchmarks");
    DS.forEach(function (ds, i) {
      var ox = (i % cols) * (pw + gapX), oy = Math.floor(i / cols) * (ph + gapY);
      var g = el("g", { transform: "translate(" + ox + "," + oy + ")" }, s);
      var a = CMC.B2[ds[0]], b = CMC.R0[ds[0]];
      var lo = Math.floor(Math.min(a.m[0] - a.s[0], b.m[0] - b.s[0]) / 5) * 5, hi = Math.min(100, Math.ceil(Math.max(a.m[19], b.m[19]) / 5) * 5);
      var L = 32, Rr = 8, T = 28, B = 26;
      var x = scale(1, 20, L, pw - Rr), y = scale(lo, hi, ph - B, T);
      el("text", { x: 0, y: 14, "class": "ptitle" }, g, ds[1]);
      var grid = el("g", { "class": "grid" }, g), ax = el("g", { "class": "axis" }, g);
      ticks(lo, hi, (hi - lo) > 30 ? 10 : 5).forEach(function (t) { el("line", { x1: L, x2: pw - Rr, y1: y(t), y2: y(t) }, grid); el("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end" }, ax, t); });
      [1, 5, 10, 15, 20].forEach(function (t) { el("text", { x: x(t), y: ph - 6, "text-anchor": "middle" }, ax, t); });
      function band(c, col) {
        var up = c.m.map(function (v, k) { return x(k + 1) + "," + y(Math.min(100, v + c.s[k])); });
        var dn = c.m.map(function (v, k) { return x(k + 1) + "," + y(v - c.s[k]); }).reverse();
        el("polygon", { points: up.concat(dn).join(" "), fill: col, opacity: 0.16 }, g);
      }
      function line(c, col, dash) { el("polyline", { points: c.m.map(function (v, k) { return x(k + 1) + "," + y(v); }).join(" "), fill: "none", stroke: col, "stroke-width": 2.2, "stroke-dasharray": dash || "none", "stroke-linejoin": "round" }, g); }
      band(b, C.blue); band(a, C.goldMark); line(b, C.blue); line(a, C.goldMark);
      var cross = el("line", { y1: T - 4, y2: ph - B, stroke: C.navy, "stroke-width": 1, opacity: 0 }, g);
      var pa = el("circle", { r: 4.5, fill: C.goldMark, stroke: "#fff", "stroke-width": 1.5, opacity: 0 }, g);
      var pb = el("circle", { r: 4.5, fill: "#fff", stroke: C.blue, "stroke-width": 2, opacity: 0 }, g);
      var hit = el("rect", { x: L, y: T - 6, width: pw - Rr - L, height: ph - B - T + 6, "class": "hit" }, g);
      hit.addEventListener("pointermove", function (e) {
        var r = hit.getBoundingClientRect(), fx = (e.clientX - r.left) / r.width;
        var k = Math.max(0, Math.min(19, Math.round(fx * 19))), xx = x(k + 1);
        cross.setAttribute("x1", xx); cross.setAttribute("x2", xx); cross.setAttribute("opacity", 0.35);
        pa.setAttribute("cx", xx); pa.setAttribute("cy", y(a.m[k])); pa.setAttribute("opacity", 1);
        pb.setAttribute("cx", xx); pb.setAttribute("cy", y(b.m[k])); pb.setAttribute("opacity", 1);
        showTip("<b>" + ds[1] + "</b>, Rank-" + (k + 1) + "<br>ArcFace <span class='num'>" + a.m[k].toFixed(1) + "%</span><br>Default loss <span class='num'>" + b.m[k].toFixed(1) + "%</span>", e.clientX, e.clientY);
      });
      hit.addEventListener("pointerleave", function () { [cross, pa, pb].forEach(function (o) { o.setAttribute("opacity", 0); }); hideTip(); });
    });
  });

  /* ---------------- 6. accuracy vs deployed parameters ---------------- */
  mount("chart-cost", function (box, w) {
    var narrow = w < 520, L = 38, R = narrow ? 18 : 30, T = 16, B = 40, h = narrow ? 300 : 340;
    var s = svgFor(box, w, h, "Average mAP against deployed parameters for three backbones and two losses");
    var lx = function (p) { return Math.log10(p); };
    var x = scale(lx(1.2), lx(80), L, w - R), y = scale(35.5, 46.5, h - B, T);
    var grid = el("g", { "class": "grid" }, s), ax = el("g", { "class": "axis" }, s);
    [36, 38, 40, 42, 44, 46].forEach(function (t) { el("line", { x1: L, x2: w - R, y1: y(t), y2: y(t) }, grid); el("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end" }, ax, t); });
    [2, 5, 10, 20, 50].forEach(function (t) { el("line", { x1: x(lx(t)), x2: x(lx(t)), y1: T, y2: h - B }, grid); el("text", { x: x(lx(t)), y: h - B + 18, "text-anchor": "middle" }, ax, t + "M"); });
    el("text", { x: (L + w - R) / 2, y: h - 4, "text-anchor": "middle", "class": "tick" }, s, "deployed parameters");
    COST.forEach(function (c) {
      var cx = x(lx(c.p)), ya = y(c.def), yb = y(c.arc), dir = yb < ya ? -1 : 1;
      el("line", { x1: cx, x2: cx, y1: ya + dir * 10, y2: yb - dir * 13, stroke: C.goldMark, "stroke-width": 2.2 }, s);
      el("path", { d: "M" + cx + "," + (yb - dir * 9) + " l-5," + (-dir * 8) + " h10 z", fill: C.goldMark }, s);
      el("circle", { cx: cx, cy: ya, r: 7.5, fill: "#fff", stroke: C.blue, "stroke-width": 2.5 }, s);
      el("circle", { cx: cx, cy: yb, r: 7.5, fill: C.goldMark }, s);
      var right = cx < (L + w - R) * 0.62;
      var anchor = right ? "start" : "end", ox = right ? 14 : -14;
      // backbone name above the higher point; values beside each point
      var nameW = c.name.length * 7.6, nx = Math.min(Math.max(cx, L + nameW / 2), w - R - nameW / 2);
      var ny = Math.min(ya, yb) - 17;
      var blocked = COST.some(function (o) {
        if (o === c) return false;
        var ox2 = x(lx(o.p)), top = y(Math.max(o.def, o.arc)) - 32, bot = y(Math.min(o.def, o.arc)) + 10;
        return ox2 + 40 > nx - nameW / 2 && ox2 - 40 < nx + nameW / 2 && ny > top && ny - 12 < bot;
      });
      if (blocked) ny = Math.max(ya, yb) + 28;
      el("text", { x: nx, y: ny, "text-anchor": "middle", "class": "ptitle" }, s, c.name);
      el("text", { x: cx + ox, y: yb + 4.5, "text-anchor": anchor, "class": "val gold" }, s, c.arc.toFixed(1));
      el("text", { x: cx + ox, y: ya + 4.5, "text-anchor": anchor, "class": "val blue" }, s, c.def.toFixed(1));
      [[ya, "Default loss", c.def], [yb, "ArcFace", c.arc]].forEach(function (pt) {
        var hit = el("circle", { cx: cx, cy: pt[0], r: 15, "class": "hit" }, s);
        hit.addEventListener("pointermove", function (e) {
          showTip("<b>" + c.name + "</b>, " + pt[1] + "<br>mAP <span class='num'>" + pt[2].toFixed(1) + "</span><br><span class='num'>" + c.p.toFixed(1) + "M</span> deployed parameters<br><span class='num'>" + c.tput + "</span> img/s, <span class='num'>" + c.lat + " ms</span> at batch 1", e.clientX, e.clientY);
        });
        hit.addEventListener("pointerleave", hideTip);
      });
    });
  });
})();

/* Owl mascot: pupils follow the pointer. */
(function () {
  'use strict';
  var owl = document.getElementById('owl');
  if (!owl) return;
  var pupils = owl.querySelectorAll('.pupil'), svg = owl.querySelector('svg'), px = null, py = null, queued = false;
  function look() {
    queued = false;
    var r = svg.getBoundingClientRect(), k = r.width / 120;
    pupils.forEach(function (p) {
      var ex = r.left + (+p.dataset.cx) * k, ey = r.top + (+p.dataset.cy) * k;
      var dx = px - ex, dy = py - ey, d = Math.hypot(dx, dy) || 1, m = Math.min(5.5, d / 40);
      p.style.transform = 'translate(' + (dx / d * m).toFixed(2) + 'px,' + (dy / d * m).toFixed(2) + 'px)';
    });
  }
  window.addEventListener('pointermove', function (e) {
    px = e.clientX; py = e.clientY;
    if (!queued) { queued = true; requestAnimationFrame(look); }
  }, { passive: true });
})();
