// node tests/damage.test.js : checks the tiling, stitching and building maths without a browser
const assert = require("assert"); require("../damage.js"); const D = globalThis.DS;
// one tile for small images, padded to a multiple of 32
assert.deepStrictEqual(D.tiles(500, 300).map((t) => [t.w, t.h, t.pw, t.ph, t.wx1, t.wy1]), [[500, 300, 512, 320, 500, 300]]);
assert.strictEqual(D.tiles(1024, 1024).length, 1);   // a whole xBD-sized image in one go
// every pixel of a big image is written exactly once, by a tile that contains it
for (const [W, H] of [[1024, 1024], [1300, 700], [1025, 2000], [4096, 3000], [600, 1100], [2100, 2100]]) {
  const hits = new Uint8Array(W * H);
  for (const t of D.tiles(W, H)) {
    assert(t.x + t.w <= W && t.y + t.h <= H && t.pw % 32 === 0 && t.ph % 32 === 0);
    assert(t.wx0 >= t.x && t.wx1 <= t.x + t.w && t.wy0 >= t.y && t.wy1 <= t.y + t.h, `region inside tile ${W}x${H}`);
    for (let y = t.wy0; y < t.wy1; y++) for (let x = t.wx0; x < t.wx1; x++) hits[y * W + x]++;
  }
  assert(hits.every((h) => h === 1), `coverage ${W}x${H}`);
}
assert.deepStrictEqual(D.positions(2000), [0, 896, 976]); assert.deepStrictEqual(D.positions(512, 512, 64), [0]);
// resolution: 0.5 m is the training resolution; 0.3 m imagery is shrunk, 1 m enlarged, within limits
assert.strictEqual(D.scaleFor(0), 1); assert.strictEqual(D.scaleFor(0.5), 1); assert.strictEqual(D.scaleFor(0.3), 0.6);
assert.strictEqual(D.workScale(9655, 5930, 0).s, 4096 / 9655); assert.ok(D.workScale(9655, 5930, 0).shrunk);
assert.strictEqual(D.workScale(9655, 5930, 0, 2048).s, 2048 / 9655); assert.ok(!D.workScale(9655, 5930, 0, 2048).shrunk);
assert.strictEqual(D.workScale(1024, 1024, 0.5).s, 1); assert.strictEqual(D.workScale(500, 400, 0, 4096).s, 2);
assert.strictEqual(D.scaleFor(1), 2); assert.strictEqual(D.scaleFor(0.05), 0.25); assert.strictEqual(D.scaleFor(9), 4);
// writeTile: a 32 x 32 tile where class 4 wins on the left half and class 0 on the right
const t = D.tiles(32, 32)[0], n = 32 * 32, lg = new Float32Array(5 * n);
for (let i = 0; i < n; i++) { if (i % 32 < 16) lg[4 * n + i] = 5; else lg[i] = 5; }
const cls = new Uint8Array(n), conf = new Uint8Array(n); D.writeTile(lg, t, 32, cls, conf);
assert.strictEqual(cls[0], 4); assert.strictEqual(cls[31], 0); assert(conf[0] > 240 && conf[0] <= 255);
// buildings: two separate blocks; the first mostly destroyed (4) with some major (3), the second no damage (1)
const W = 10, H = 6, c2 = new Uint8Array(W * H), f2 = new Uint8Array(W * H).fill(200);
for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) c2[y * W + x] = x === 2 ? 3 : 4;
for (let y = 3; y < 6; y++) for (let x = 6; x < 10; x++) c2[y * W + x] = 1;
const { list } = D.buildings(c2, f2, W, H, 1);
assert.strictEqual(list.length, 2); assert.strictEqual(list[0].c, 4); assert(Math.abs(list[0].share - 6 / 9) < 1e-9);
assert.strictEqual(list[1].c, 1); assert.strictEqual(list[1].area, 12); assert.deepStrictEqual([list[1].x1, list[1].y1, list[1].x2, list[1].y2], [6, 3, 10, 6]);
assert.deepStrictEqual(D.counts(list), [1, 0, 0, 1]);
const sh = D.areaShares(c2); assert.strictEqual(sh[0], 12 / 21); assert.strictEqual(sh[3], 6 / 21); assert.deepStrictEqual(D.areaShares(new Uint8Array(4)), [0, 0, 0, 0]);
assert.strictEqual(D.buildings(c2, f2, W, H, 10).list.length, 1);   // the 9-pixel group is under the minimum
// a tie between levels goes to the worse one
const c3 = new Uint8Array([2, 3]), r3 = D.buildings(c3, new Uint8Array([255, 255]), 2, 1, 1).list; assert.strictEqual(r3[0].c, 3);
// records: worked at half size (scale 0.5) of a 20 x 12 image at 0.5 m per pixel, so each working pixel is 1 m x 1 m
const rows = D.records(list, 20, 12, 0.5, 0.5, (c) => ["", "No damage", "Minor", "Major", "Destroyed, \"x\""][c]);
assert.strictEqual(rows[1].area_px, 48); assert.strictEqual(rows[1].area_m2, 12); assert.strictEqual(rows[1].x2, 20);
assert.strictEqual(rows[1].centre_x_pct, 80); assert.strictEqual(D.records(list, 20, 12, 0.5, 0, () => "x")[0].area_m2, "");
const csv = D.toCSV(rows).split("\n"); assert.strictEqual(csv[0].split(",")[0], "number"); assert(csv[1].includes('"Destroyed, ""x"""'));
assert.strictEqual(D.marks(rows)[0], `--mark "${rows[0].centre_x_pct}%,${rows[0].centre_y_pct}%,1 Destroyed, 'x'"`);
console.log("damage.js: all checks passed");
