// damage-spotter: the maths around the model (tiles, stitching, buildings, exports). Classic script, no DOM, so Node
// tests can load it.
(function (root) {
  "use strict";
  const TILE = 1024, OVERLAP = 128; // xBD images are 1024 px, scored whole in testing; bigger images are cut into overlapping
                                    // tiles, and each tile keeps its middle
  const TRAIN_MPP = 0.5;            // xBD imagery is about 0.5 m per pixel (Gupta et al., CVPR Workshops 2019)
  const MAX_SIDE = 4096;            // bigger images take too long and too much memory in a browser tab
  const ceil32 = (n) => Math.max(32, Math.ceil(n / 32) * 32);

  // How much to resize an image so it reaches the model at about 0.5 m per pixel. 1 without a resolution.
  function scaleFor(mpp) {
    if (!(mpp > 0) || !isFinite(mpp)) return 1;
    return Math.max(0.25, Math.min(4, mpp / TRAIN_MPP));
  }

  // The working size: how much to resize the images before the scan. size "auto" uses the resolution if given (else
  // the image as it is); a number makes the longest side that many pixels. Anything over MAX_SIDE is shrunk to fit,
  // never refused. Returns { s, shrunk }.
  function workScale(W, H, mpp, size = "auto") {
    const L = Math.max(W, H);
    let s = size === "auto" || !(size > 0) ? scaleFor(mpp) : Math.min(2, size / L);
    const shrunk = L * s > MAX_SIDE;
    if (shrunk) s = MAX_SIDE / L;
    return { s, shrunk };
  }

  // Tile start positions along one axis of length N: every TILE - OVERLAP, the last one pinned to the edge.
  function positions(N, size = TILE, overlap = OVERLAP) {
    if (N <= size) return [0];
    const out = [], step = size - overlap;
    for (let p = 0; p + size < N; p += step) out.push(p);
    const e = N - size; if (out[out.length - 1] !== e) out.push(e);
    return out;
  }
  // Where each tile's result is written: from the middle of its overlap with the tile before to the middle of its
  // overlap with the tile after, so every pixel is written exactly once, by the tile that sees most around it.
  function bounds(ps, N, size = TILE) {
    return ps.map((p, i) => [i === 0 ? 0 : Math.ceil((ps[i - 1] + size + p) / 2), i === ps.length - 1 ? N : Math.ceil((p + size + ps[i + 1]) / 2)]);
  }
  // Tiles covering a W x H image: x, y, w, h (the part of the image), pw, ph (the model's input size, padded to a
  // multiple of 32), and the region [wx0, wx1) x [wy0, wy1) the tile's result is written to.
  function tiles(W, H, size = TILE) {
    const xs = positions(W, size), ys = positions(H, size), bx = bounds(xs, W, size), by = bounds(ys, H, size), out = [];
    ys.forEach((y, j) => xs.forEach((x, i) => {
      const w = Math.min(size, W), h = Math.min(size, H);
      out.push({ x, y, w, h, pw: ceil32(w), ph: ceil32(h), wx0: bx[i][0], wx1: bx[i][1], wy0: by[j][0], wy1: by[j][1] });
    }));
    return out;
  }

  // RGBA pixels (pw x ph, the image at the top left, black padding) -> Float32 NCHW, values 0..1
  function toTensorData(rgba, n) {
    const d = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { d[i] = rgba[i * 4] / 255; d[n + i] = rgba[i * 4 + 1] / 255; d[2 * n + i] = rgba[i * 4 + 2] / 255; }
    return d;
  }

  // Write one tile's logits [5, ph, pw] into the whole image's class map (0 background, 1-4 damage) and confidence
  // map (the chosen class's softmax probability, 0-255), only inside the tile's own region.
  function writeTile(logits, t, W, cls, conf, C = 5) {
    const n = t.pw * t.ph;
    for (let y = t.wy0; y < t.wy1; y++) for (let x = t.wx0; x < t.wx1; x++) {
      const i = (y - t.y) * t.pw + (x - t.x); let best = 0, bv = logits[i], sum = 0;
      for (let c = 1; c < C; c++) { const v = logits[c * n + i]; if (v > bv) { bv = v; best = c; } }
      for (let c = 0; c < C; c++) sum += Math.exp(logits[c * n + i] - bv);
      const o = y * W + x; cls[o] = best; conf[o] = Math.round(255 / sum);
    }
  }

  // Buildings: connected groups of building pixels (4-neighbours). Each gets the damage level most of its pixels have,
  // that level's share of its pixels, its mean confidence, area, box and centre. Groups under minPx pixels are dropped.
  function buildings(cls, conf, W, H, minPx = 20) {
    const lab = new Int32Array(W * H), out = [], stack = new Int32Array(W * H);
    for (let s = 0; s < W * H; s++) {
      if (!cls[s] || lab[s]) continue;
      const id = out.length + 1, n = [0, 0, 0, 0, 0], cs = [0, 0, 0, 0, 0];
      let top = 0, x1 = W, y1 = H, x2 = 0, y2 = 0, sx = 0, sy = 0, area = 0;
      stack[top++] = s; lab[s] = id;
      while (top) {
        const p = stack[--top], x = p % W, y = (p - x) / W;
        n[cls[p]]++; cs[cls[p]] += conf[p]; area++; sx += x; sy += y;
        if (x < x1) x1 = x; if (x > x2) x2 = x; if (y < y1) y1 = y; if (y > y2) y2 = y;
        if (x > 0 && cls[p - 1] && !lab[p - 1]) { lab[p - 1] = id; stack[top++] = p - 1; }
        if (x < W - 1 && cls[p + 1] && !lab[p + 1]) { lab[p + 1] = id; stack[top++] = p + 1; }
        if (y > 0 && cls[p - W] && !lab[p - W]) { lab[p - W] = id; stack[top++] = p - W; }
        if (y < H - 1 && cls[p + W] && !lab[p + W]) { lab[p + W] = id; stack[top++] = p + W; }
      }
      let c = 1; for (let k = 2; k <= 4; k++) if (n[k] > n[c] || (n[k] === n[c] && k > c)) c = k;   // ties go to the worse level
      out.push({ id, c, share: n[c] / area, conf: cs[c] / n[c] / 255, area, x1, y1, x2: x2 + 1, y2: y2 + 1, cx: sx / area + 0.5, cy: sy / area + 0.5,   // pixel centres
        mix: n.slice(1).map((v) => v / area) });
    }
    return { list: out.filter((b) => b.area >= minPx), labels: lab };
  }

  const counts = (list) => [1, 2, 3, 4].map((c) => list.filter((b) => b.c === c).length);
  // Share of all building pixels at each damage level (1-4). Unlike counts, this doesn't depend on telling touching
  // buildings apart.
  function areaShares(cls) {
    const n = [0, 0, 0, 0, 0]; for (let i = 0; i < cls.length; i++) n[cls[i]]++;
    const b = n[1] + n[2] + n[3] + n[4]; return [1, 2, 3, 4].map((c) => (b ? n[c] / b : 0));
  }

  // One plain record per building, for the downloads. scale: working pixels per original pixel; mpp: metres per
  // original pixel (0 if unknown). names(c) gives the label shown on the page.
  function records(list, W, H, scale, mpp, names) {
    const k = 1 / scale, m2 = mpp > 0 ? (mpp * k) ** 2 : 0;   // square metres per working pixel
    return list.map((b, i) => ({
      number: i + 1, damage: names(b.c), share_of_pixels: +b.share.toFixed(2), confidence: +b.conf.toFixed(2),
      area_px: Math.round(b.area * k * k), area_m2: m2 ? Math.round(b.area * m2) : "",
      x1: Math.round(b.x1 * k), y1: Math.round(b.y1 * k), x2: Math.round(b.x2 * k), y2: Math.round(b.y2 * k),
      centre_x_pct: +((b.cx * k) / W * 100).toFixed(1), centre_y_pct: +((b.cy * k) / H * 100).toFixed(1),
    }));
  }
  function toCSV(rows) {
    if (!rows.length) return "";
    const cols = Object.keys(rows[0]), q = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
    return [cols.join(","), ...rows.map((r) => cols.map((c) => q(r[c])).join(","))].join("\n") + "\n";
  }
  // Positions as "X%,Y%,text" for the osint-visuals graphics skills (for example before-after's --mark).
  const marks = (rows) => rows.map((r) => `--mark "${r.centre_x_pct}%,${r.centre_y_pct}%,${r.number} ${r.damage.replace(/"/g, "'")}"`);

  root.DS = Object.assign(root.DS || {}, { TILE, OVERLAP, TRAIN_MPP, MAX_SIDE, ceil32, scaleFor, workScale, positions, bounds, tiles, toTensorData, writeTile, buildings, counts, areaShares, records, toCSV, marks });
})(typeof window !== "undefined" ? window : globalThis);
