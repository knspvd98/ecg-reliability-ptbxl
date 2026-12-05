/* Hairline isometric 3-channel ECG lead stack for workbench empty state.
   Follows Hairline geometry: 2:1 isometric projection, rounded prism hulls,
   single-stroke highlight (sil / lo / hi), static rest-pose hit testing,
   damped spring motion, and zero animation when settled or reduced motion. */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const r2 = (n) => Math.round(n * 100) / 100;
  const poly = (pts) => "M" + pts.map(([x, y]) => `${r2(x)},${r2(y)}`).join("L") + "Z";
  const openPath = (pts) => (pts.length ? "M" + pts.map(([x, y]) => `${r2(x)},${r2(y)}`).join("L") : "");

  function mk(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, String(v));
    if (parent) parent.appendChild(el);
    return el;
  }

  function rrect(x0, y0, x1, y1, r, n) {
    const rx = Math.min(r, (x1 - x0) / 2, (y1 - y0) / 2);
    const corners = [
      [x1 - rx, y1 - rx, 0, Math.PI / 2],
      [x0 + rx, y1 - rx, Math.PI / 2, Math.PI],
      [x0 + rx, y0 + rx, Math.PI, Math.PI * 1.5],
      [x1 - rx, y0 + rx, Math.PI * 1.5, Math.PI * 2],
    ];
    const pts = [];
    for (const [cx, cy, a0, a1] of corners) {
      for (let i = 0; i <= n; i++) {
        const a = a0 + ((a1 - a0) * i) / n;
        pts.push({ u: cx + rx * Math.cos(a), v: cy + rx * Math.sin(a), nu: Math.cos(a), nv: Math.sin(a) });
      }
    }
    return pts;
  }

  function hull(pts) {
    const s = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [];
    for (const p of s) {
      while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop();
      lo.push(p);
    }
    const hi = [];
    for (let i = s.length - 1; i >= 0; i--) {
      const p = s[i];
      while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop();
      hi.push(p);
    }
    lo.pop();
    hi.pop();
    return lo.concat(hi);
  }

  function proj(scale, cx, cy) {
    const c = Math.SQRT1_2;
    return (x, y, z) => [cx + (x - y) * c * scale, cy + ((x + y) * c * 0.5 - z) * scale];
  }

  function prism(P, ring, inner, z0, z1) {
    const bot = ring.map((q) => P(q.u, q.v, z0));
    const top = ring.map((q) => P(q.u, q.v, z1));
    const front = inner.filter((q) => q.nu + q.nv > 0.05).map((q) => P(q.u, q.v, z1));
    return { sil: poly(hull(bot.concat(top))), crease: openPath(front) };
  }

  // Stylized PQRST deflection along local x in [-42, 42]
  const PQRST = [
    [-40, 0], [-28, 0], [-23, 2.2], [-18, 0],
    [-11, 0], [-7, -2.5], [-2, 13], [3, -4.5], [7, 0],
    [15, 0], [21, 3.8], [28, 0], [40, 0],
  ];

  window.mountECGHairline = function mountECGHairline(host) {
    if (!host || host.dataset.mounted === "1") return;
    host.dataset.mounted = "1";

    const stage = document.createElement("div");
    stage.className = "ecg-hairline-stage";
    const svg = mk("svg", { viewBox: "0 0 400 280", width: "240", height: "168" }, stage);
    const readout = document.createElement("div");
    readout.className = "ecg-hairline-readout";
    readout.textContent = "lead II · standby";
    host.replaceChildren(stage, readout);

    const P = proj(1.75, 200, 152);
    const g = mk("g", {}, svg);

    // Base instrument tray
    const trayOut = rrect(-62, -52, 62, 52, 10, 5);
    const trayIn = rrect(-58, -48, 58, 48, 8, 5);
    const trayP = prism(P, trayOut, trayIn, -8, 0);
    mk("path", { d: trayP.sil, class: "sil" }, g);
    mk("path", { d: trayP.crease, class: "lo" }, g);

    // Subtle calibration grid lines
    const gridD = [-26, 0, 26].map((y) => openPath([P(-50, y, 0.4), P(50, y, 0.4)])).join(" ");
    mk("path", { d: gridD, class: "dash" }, g);

    // Three lead strips ordered back-to-front by y
    const leads = [
      { name: "lead I · 25 mm/s", y0: -40, y1: -18, restZ: 3, amp: 0.72 },
      { name: "lead II · 25 mm/s", y0: -11, y1: 11, restZ: 9, amp: 1.0 },
      { name: "lead V2 · 25 mm/s", y0: 18, y1: 40, restZ: 3, amp: 0.82 },
    ].map((spec) => {
      const outer = rrect(-48, spec.y0, 48, spec.y1, 5, 4);
      const inner = rrect(-45.5, spec.y0 + 2, 45.5, spec.y1 - 2, 3.5, 4);
      const grp = mk("g", {}, g);
      const sil = mk("path", { class: "sil" }, grp);
      const cr = mk("path", { class: "lo" }, grp);
      const trace = mk("path", { class: "trace" }, grp);
      const dot = mk("circle", { r: "2", class: "dot off" }, grp);
      const ym = (spec.y0 + spec.y1) / 2;
      return {
        ...spec,
        outer,
        inner,
        ym,
        sil,
        cr,
        trace,
        dot,
        restCenter: P(0, ym, spec.restZ + 6),
        z: spec.restZ,
        v: 0,
        target: spec.restZ,
      };
    });

    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let active = -1;
    let raf = 0;
    let lastTs = 0;

    function render() {
      leads.forEach((l, i) => {
        const h = 6;
        const p = prism(P, l.outer, l.inner, l.z, l.z + h);
        l.sil.setAttribute("d", p.sil);
        l.cr.setAttribute("d", p.crease);
        const isHi = active === i || (active === -1 && i === 1);
        l.sil.classList.toggle("hi", isHi);
        l.trace.classList.toggle("hi", isHi);
        const tracePts = PQRST.map(([tx, ty]) => P(tx, l.ym - ty * 0.48 * l.amp, l.z + h + 0.5));
        l.trace.setAttribute("d", openPath(tracePts));
        const [dx, dy] = P(-40, l.ym, l.z + h + 0.5);
        l.dot.setAttribute("cx", String(r2(dx)));
        l.dot.setAttribute("cy", String(r2(dy)));
        l.dot.setAttribute("class", isHi ? "dot" : "dot off");
      });
    }

    function step(ts) {
      raf = 0;
      const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
      lastTs = ts;
      let moving = false;
      for (const l of leads) {
        if (reduced) {
          l.z = l.target;
          l.v = 0;
        } else {
          const a = 100 * (l.target - l.z) - 18 * l.v;
          l.v += a * dt;
          l.z += l.v * dt;
          if (Math.abs(l.target - l.z) > 0.08 || Math.abs(l.v) > 0.08) moving = true;
          else {
            l.z = l.target;
            l.v = 0;
          }
        }
      }
      render();
      if (moving) raf = requestAnimationFrame(step);
      else lastTs = 0;
    }

    function setHover(idx) {
      if (idx === active) return;
      active = idx;
      leads.forEach((l, i) => {
        l.target = i === idx ? l.restZ + 12 : l.restZ;
      });
      readout.textContent = idx < 0 ? "lead II · standby" : leads[idx].name;
      if (!raf) raf = requestAnimationFrame(step);
    }

    stage.addEventListener("pointermove", (e) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const vx = ((e.clientX - rect.left) / rect.width) * 400;
      const vy = ((e.clientY - rect.top) / rect.height) * 280;
      let best = -1;
      let bestDist = 48;
      leads.forEach((l, i) => {
        const d = Math.hypot(vx - l.restCenter[0], vy - l.restCenter[1]);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      });
      setHover(best);
    });
    stage.addEventListener("pointerleave", () => setHover(-1));
    render();
  };
})();
