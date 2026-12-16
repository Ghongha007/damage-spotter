// damage-spotter page. Plain script: labels.js, damage.js, ONNX Runtime Web.
(function () {
  "use strict";
  const K = window.DS_CLASSES, M = window.DS_MODEL, EX = window.DS_EXAMPLES, $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let session = null, view = "map", scanned = null, truth = null;
  const img = { pre: null, post: null }, names = { pre: "before", post: "after" };
  let res = null;   // { W, H, s, Ww, Hw, cls, conf, list, shares, overlay (canvas at working size) }
  const auto = { off: false };   // tests can turn the automatic scan off

  if (M.bytes) $("mb").textContent = `about ${Math.round(M.bytes / 1e6)} MB`;
  $("loadModel").textContent = `Load the model (${$("mb").textContent})`;
  const f2 = (x) => x.toFixed(2);
  $("accuracy").textContent = `Measured on xBD's official test set (${M.test.pairs} image pairs) with the xView2 challenge's ` +
    `formula: overall ${f2(M.test.score)} (the challenge winners' best single model scored 0.79, their 12-model ensemble ` +
    `0.80). Finding buildings: ${f2(M.test.loc_f1)}. Damage levels (F1): ${K.slice(1).map((k, i) => `${k.n.toLowerCase()} ` +
    `${f2(M.test.per_class[i])}`).join(", ")}. The smaller 8-bit version used here scored ${M.int8.score.toFixed(3)} against the ` +
    `full model's ${M.int8.full_score.toFixed(3)} on ${M.int8.pairs} of those pairs, and gave the same answer on ` +
    `${M.int8.same_pixels_pct}% of pixels.`;
  const E = M.eaton;
  $("realworld").textContent = `Tested on a disaster it had never seen: the Eaton fire in Los Angeles (January 2025), with ` +
    `Maxar images from 1 and 14 January, against CAL FIRE's house-by-house inspections of ${E.structures.toLocaleString("en")} ` +
    `structures in central Altadena. Where it found a building, it told destroyed from undamaged correctly ` +
    `${E.found_accuracy_pct}% of the time, and marked ${E.false_destroyed} of ${E.undamaged.toLocaleString("en")} undamaged ` +
    `structures as destroyed. It found no building at ${E.missed_destroyed_pct}% of destroyed and ${E.missed_undamaged_pct}% ` +
    `of undamaged structures (burned to the ground, or under trees), and called almost all partly damaged ones undamaged. ` +
    `A wildfire is the easiest case: expect less on hurricanes and floods.`;
  $("scale").textContent = K.slice(1).map((k) => `${k.n.toLowerCase()}: ${k.help}`).join("; ") + ".";
  $("legend").innerHTML = K.slice(1).map((k) => `<span class="key" style="background:${k.col}"></span>${esc(k.n)}`).join(" ");

  function status(t, kind = "") { $("status").textContent = t; $("status").className = "status " + kind; }
  const mpp = () => { const v = parseFloat($("mpp").value); return v > 0 && v < 50 ? v : 0; };
  const size = () => { const v = $("size").value; return v === "auto" ? "auto" : +v; };
  const setting = () => `${mpp() || ""}|${size()}`;   // a new resolution or size needs a new scan

  // ---- model: download once, keep in the browser's cache where allowed
  async function loadModel() {
    $("loadModel").disabled = true; $("prog").hidden = false;
    try {
      ort.env.wasm.numThreads = 1;   // no cross-origin isolation here, so one thread
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      let cache = null, cached = null;
      try { cache = await caches.open("damage-spotter-" + M.revision); cached = await cache.match(M.url); } catch (_) { cache = null; }
      let buf;
      if (cached) { status("Loading the model from this browser's cache…"); buf = new Uint8Array(await cached.arrayBuffer()); }
      else {
        status("Downloading the model…");
        const r = await fetch(M.url); if (!r.ok) throw new Error("download failed: " + r.status);
        const total = +r.headers.get("content-length") || M.bytes, reader = r.body.getReader(), parts = []; let got = 0;
        for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length;
          $("prog").value = got / total; status(`Downloading the model: ${Math.round(got / 1e6)} of ${Math.round(total / 1e6)} MB…`); }
        buf = new Uint8Array(got); let p = 0; for (const x of parts) { buf.set(x, p); p += x.length; }
        if (cache) { try { await cache.put(M.url, new Response(buf)); } catch (_) { /* storage not allowed here: fine */ } }
      }
      status("Starting the model…");
      session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
      $("pre").disabled = $("post").disabled = false; $("prog").hidden = true; $("loadModel").textContent = "Model loaded";
      status("Ready. Choose the before and after images.", "ok"); if (ready()) run();
    } catch (e) { $("loadModel").disabled = false; $("prog").hidden = true; status("Couldn't load the model: " + e.message + ". Check your connection and try again.", "err"); }
  }

  // ---- drawing: the after image (or the before image) with the damage colours on top
  const cv = $("photo"), cx = cv.getContext("2d");
  function draw() {
    const base = view === "pre" ? img.pre : img.post || img.pre; if (!base) return;
    const W = img.pre ? img.pre.naturalWidth : base.naturalWidth, H = img.pre ? img.pre.naturalHeight : base.naturalHeight;
    const maxW = cv.parentElement.clientWidth || 600, k = Math.min(1, maxW / W);
    cv.width = Math.round(W * k); cv.height = Math.round(H * k);
    cx.drawImage(base, 0, 0, cv.width, cv.height);
    if (view === "map" && res) { cx.globalAlpha = $("alpha").value / 100; cx.imageSmoothingEnabled = false; cx.drawImage(res.overlay, 0, 0, cv.width, cv.height); cx.globalAlpha = 1; }
  }
  function overlayCanvas(cls, Ww, Hw) {
    const c = document.createElement("canvas"); c.width = Ww; c.height = Hw;
    const g = c.getContext("2d"), d = g.createImageData(Ww, Hw), rgb = K.map((k) => k.col ? [1, 3, 5].map((i) => parseInt(k.col.slice(i, i + 2), 16)) : null);
    for (let i = 0; i < cls.length; i++) { const q = rgb[cls[i]]; if (q) { d.data[i * 4] = q[0]; d.data[i * 4 + 1] = q[1]; d.data[i * 4 + 2] = q[2]; d.data[i * 4 + 3] = 255; } }
    g.putImageData(d, 0, 0); return c;
  }

  // ---- results list
  function list() {
    const n = DS.counts(res.list), total = res.list.length, hurt = n[2] + n[3], sh = res.shares;
    $("out").hidden = false;
    $("summary").textContent = total ? `Below: the share of all building area at each level. The model also found ${total} separate ` +
      `building patches (${n.map((v, i) => `${v} ${K[i + 1].n.toLowerCase()}`).join(", ")}). Where buildings touch, several merge into ` +
      `one patch, so in dense areas those counts are too low: rely on the shares and the map.`
      : "No buildings found. Check that both images show the same place, sharp and top-down, at about 0.3 to 0.8 m per pixel.";
    $("tally").innerHTML = total ? K.slice(1).map((k, i) => `<li><span class="key" style="background:${k.col}"></span><b>${Math.round(sh[i] * 100)}%</b> ${esc(k.n.toLowerCase())}</li>`).join("") : "";
    $("truth").textContent = truth ? `xBD's own labels for this pair (buildings outlined by people): ${K.slice(1).map((k, i) => `${truth[i]} ${k.n.toLowerCase()}`).join(", ")}.` : "";
    $("dlPng").disabled = $("dlCsv").disabled = $("dlJson").disabled = !total; $("cpMarks").disabled = !hurt;
    $("rescan").hidden = !(res && setting() !== scanned);
  }

  // ---- downloads
  function save(blob, ext) {
    const a = document.createElement("a"), base = names.post.replace(/\.[^.]+$/, "") || "after";
    a.href = URL.createObjectURL(blob); a.download = `${base}-damage-spotter.${ext}`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  const label = (c) => K[c].n;
  const rows = () => DS.records(res.list, res.W, res.H, res.s, mpp(), label);
  function pngExport() {
    const k = Math.min(1, 8000 / Math.max(res.W, res.H)), W = Math.round(res.W * k), H = Math.round(res.H * k);
    const band = Math.max(22, Math.round(W / 45)), c = document.createElement("canvas"); c.width = W; c.height = H + band;
    const g = c.getContext("2d"); g.drawImage(img.post, 0, 0, W, H);
    g.globalAlpha = $("alpha").value / 100 || 0.55; g.imageSmoothingEnabled = false; g.drawImage(res.overlay, 0, 0, W, H); g.globalAlpha = 1;
    g.fillStyle = "#111"; g.fillRect(0, H, W, band); g.font = `${Math.round(band * 0.5)}px system-ui, sans-serif`;
    let x = band * 0.4; const y = H + band * 0.68;
    for (const kk of K.slice(1)) { g.fillStyle = kk.col; g.fillRect(x, y - band * 0.38, band * 0.4, band * 0.4); x += band * 0.55;
      g.fillStyle = "#e5e7eb"; g.fillText(kk.n, x, y); x += g.measureText(kk.n).width + band * 0.6; }
    g.fillText("· damage-spotter by OSINT JOURNO: AI model leads, not a damage assessment.", x, y);
    c.toBlob((b) => save(b, "png"), "image/png");
  }
  function jsonExport() {
    const n = DS.counts(res.list), out = { tool: "damage-spotter (OSINT JOURNO)", model: M.url, model_revision: M.revision,
      made: new Date().toISOString(), before_image: names.pre, after_image: names.post, image_size_px: [res.W, res.H],
      resolution_m_per_px: mpp() || null, resized_by: res.s,
      building_area_share: Object.fromEntries(K.slice(1).map((k, i) => [k.n.toLowerCase(), +res.shares[i].toFixed(3)])),
      building_patches: Object.fromEntries(K.slice(1).map((k, i) => [k.n.toLowerCase(), n[i]])),
      note: "AI model leads, not a damage assessment. Trained on natural disasters only (xBD), never conflict. Minor and major damage are the least reliable levels. A building here is a connected patch of building pixels; in dense areas touching buildings merge, so patch counts undercount there. Use the area shares. Confirm every building in the images and from other sources.",
      buildings: rows() };
    save(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }), "json");
  }
  async function copyMarks() {
    const r = rows().filter((x) => x.damage === K[3].n || x.damage === K[4].n), t = DS.marks(r).join(" ");
    try { await navigator.clipboard.writeText(t); $("copied").textContent = `Copied ${r.length} positions. Paste after the osint-visuals command.`; }
    catch (_) { $("copied").textContent = t; }
  }

  // ---- the scan: both images resized to the working size, cut into tiles, each pair of tiles through the model
  function canvasOf(im, W, H) { const c = document.createElement("canvas"); c.width = W; c.height = H;
    const g = c.getContext("2d", { willReadFrequently: true }); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high"; g.drawImage(im, 0, 0, W, H); return g; }
  async function run() {
    if (!session || !img.pre || !img.post) return;
    const W = img.pre.naturalWidth, H = img.pre.naturalHeight, { s } = DS.workScale(W, H, mpp(), size()), Ww = Math.round(W * s), Hw = Math.round(H * s);
    $("go").disabled = true; $("rescan").hidden = true;
    const A = canvasOf(img.pre, Ww, Hw), B = canvasOf(img.post, Ww, Hw), T = DS.tiles(Ww, Hw);
    const cls = new Uint8Array(Ww * Hw), conf = new Uint8Array(Ww * Hw), t0 = performance.now();
    const tc = document.createElement("canvas"), tg = tc.getContext("2d", { willReadFrequently: true });
    const tensor = (src, t) => { tc.width = t.pw; tc.height = t.ph; tg.fillStyle = "#000"; tg.fillRect(0, 0, t.pw, t.ph);
      tg.putImageData(src.getImageData(t.x, t.y, t.w, t.h), 0, 0);
      return new ort.Tensor("float32", DS.toTensorData(tg.getImageData(0, 0, t.pw, t.ph).data, t.pw * t.ph), [1, 3, t.ph, t.pw]); };
    try {
      for (let i = 0; i < T.length; i++) {
        const t = T[i], left = i ? Math.round(((performance.now() - t0) / i) * (T.length - i) / 1000) : null;
        status(T.length > 1 ? `Comparing part ${i + 1} of ${T.length}…${left != null ? ` about ${left} s left` : ""}` : "Comparing the two images…");
        await new Promise((r) => setTimeout(r, 30));   // let the page repaint
        const out = await session.run({ pre: tensor(A, t), post: tensor(B, t) });
        DS.writeTile(out.logits.data, t, Ww, cls, conf);
      }
      const { list: L } = DS.buildings(cls, conf, Ww, Hw, 20);
      res = { W, H, s, Ww, Hw, cls, conf, list: L, shares: DS.areaShares(cls), overlay: overlayCanvas(cls, Ww, Hw) }; scanned = setting();
      status(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s${T.length > 1 ? ` (${T.length} parts)` : ""}.`, "ok");
      view = "map"; setView(); list();
    } catch (e) { status("Something went wrong: " + e.message, "err"); }
    ready();
  }

  function info() {
    if (!img.pre) { $("info").textContent = ""; return; }
    const W = img.pre.naturalWidth, H = img.pre.naturalHeight, { s, shrunk } = DS.workScale(W, H, mpp(), size());
    const Ww = Math.round(W * s), Hw = Math.round(H * s), n = DS.tiles(Ww, Hw).length;
    let t = `${W} × ${H} px`;
    if (shrunk) t += `: too big to scan at that size, so it is shrunk to ${Ww} × ${Hw}`;
    else if (s !== 1) t += `, scanned at ${Ww} × ${Hw}${size() === "auto" ? ` for ${mpp()} m per pixel` : ""}`;
    t += `${n > 1 ? `, in ${n} parts (about ${Math.max(1, Math.round(n * 11 / 60))} min)` : ""}.`;
    if (img.post) {
      const a = W / H, b = img.post.naturalWidth / img.post.naturalHeight;
      if (Math.abs(a / b - 1) > 0.02) t += ` The after image has a different shape (${img.post.naturalWidth} × ${img.post.naturalHeight}): it will be stretched, so check that both show the same area.`;
      else if (img.post.naturalWidth !== W) t += ` The after image is ${img.post.naturalWidth} × ${img.post.naturalHeight} px: it will be resized to match.`;
    }
    $("info").textContent = t;
  }
  // The button is only for when the scan can't start by itself (images chosen before the model was loaded, or a failed
  // run): once both images and the model are there the scan runs on its own, and after it the button hides.
  function ready() { const can = !!(session && img.pre && img.post); $("go").disabled = !can; $("go").hidden = !!res || !can; return can; }

  function useFile(which, f, keepTruth) {
    if (!f || !f.type.startsWith("image/")) return Promise.resolve();
    return new Promise((done) => {
      const im = new Image();
      im.onload = () => {
        img[which] = im; names[which] = f.name || which; $(which + "Name").textContent = f.name || which;
        if (!keepTruth) truth = null;
        res = null; scanned = null; $("out").hidden = true; $("stage").hidden = false;
        view = which === "pre" && !img.post ? "pre" : "post"; setView(); info(); if (ready() && !auto.off) run(); done();
      };
      im.onerror = () => { status("That file couldn't be read as an image.", "err"); done(); };
      im.src = URL.createObjectURL(f);
    });
  }
  function setView() {
    for (const b of document.querySelectorAll("[data-view]")) b.classList.toggle("on", b.dataset.view === view);
    document.querySelector('[data-view="map"]').disabled = !res; draw();
  }

  async function example(e) {
    if (!session) await loadModel();
    if (!session) return;
    $("mpp").value = "";   // xBD's own resolution, which the model was trained on
    const get = async (side) => new File([await (await fetch(`examples/${e.id}_${side}.jpg`)).blob()], `${e.id}_${side}.jpg`, { type: "image/jpeg" });
    truth = e.truth; img.post = null; await useFile("pre", await get("pre"), true); await useFile("post", await get("post"), true);
  }
  $("examples").innerHTML = EX.map((e, i) => `<button type="button" data-ex="${i}">${esc(e.title)}</button>`).join("");
  $("examples").addEventListener("click", (ev) => { const b = ev.target.closest("[data-ex]"); if (b) example(EX[+b.dataset.ex]); });
  $("loadModel").addEventListener("click", loadModel);
  $("go").addEventListener("click", run);
  $("rescan").addEventListener("click", run);
  for (const w of ["pre", "post"]) {
    $(w).addEventListener("change", (e) => useFile(w, e.target.files[0]));
    const d = $(w === "pre" ? "dropPre" : "dropPost");
    d.addEventListener("dragover", (e) => { e.preventDefault(); d.classList.add("over"); });
    d.addEventListener("dragleave", () => d.classList.remove("over"));
    d.addEventListener("drop", (e) => { e.preventDefault(); d.classList.remove("over"); if (session) useFile(w, e.dataTransfer.files[0]); });
  }
  document.querySelector(".views").addEventListener("click", (e) => { const b = e.target.closest("[data-view]"); if (b && !b.disabled) { view = b.dataset.view; setView(); } });
  $("alpha").addEventListener("input", draw);
  $("mpp").addEventListener("input", () => { info(); if (res) list(); });
  $("size").addEventListener("change", () => { info(); if (res) list(); });
  $("dlPng").addEventListener("click", () => res && pngExport());
  $("dlCsv").addEventListener("click", () => res && save(new Blob([DS.toCSV(rows())], { type: "text/csv" }), "csv"));
  $("dlJson").addEventListener("click", () => res && jsonExport());
  $("cpMarks").addEventListener("click", () => res && copyMarks());
  window.addEventListener("resize", draw);
  window.DS_APP = { useFile, run, example, get res() { return res; }, get ready() { return !!session; }, loadModel };   // for tests
})();
