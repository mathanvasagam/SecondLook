/* SecondLook control app (T247, C-63): the QR encoder of the dashboard (src/secondlook/watch/static/dash.js, T213), copied because the
   app is served from its own origin and loads no code from elsewhere. QR Code model 2, byte mode, level L, versions 1-10.
   window.LVQR.matrix(text) -> rows of booleans; window.LVQR.draw(canvas, text, scale) paints it with a 4-module quiet zone. */
"use strict";
(function () {
  function qrMatrix(text) {
    const bytes = Array.from(new TextEncoder().encode(String(text)));
    const ECC = [0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18], BLK = [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4];
    const rawModules = (v) => { let r = (16 * v + 128) * v + 64; if (v >= 2) { const n = Math.floor(v / 7) + 2; r -= (25 * n - 10) * n - 55; if (v >= 7) r -= 36; } return r; };
    let ver = 0, nData = 0;
    for (let v = 1; v <= 10 && !ver; v++) {
      nData = Math.floor(rawModules(v) / 8) - ECC[v] * BLK[v];
      if (4 + (v < 10 ? 8 : 16) + 8 * bytes.length <= nData * 8) ver = v;
    }
    if (!ver) throw new Error("text too long for the QR code");
    const bits = [];
    const put = (val, n) => { for (let i = n - 1; i >= 0; i--) bits.push((val >>> i) & 1); };
    put(4, 4); put(bytes.length, ver < 10 ? 8 : 16);
    for (const b of bytes) put(b, 8);
    put(0, Math.min(4, nData * 8 - bits.length));
    while (bits.length % 8) bits.push(0);
    for (let pad = 0xEC; bits.length < nData * 8; pad ^= 0xEC ^ 0x11) put(pad, 8);
    const data = [];
    for (let i = 0; i < bits.length; i += 8) data.push(parseInt(bits.slice(i, i + 8).join(""), 2));
    // Reed-Solomon over GF(256), polynomial 0x11D
    const exp = new Array(512), log = new Array(256);
    for (let i = 0, x = 1; i < 255; i++) { exp[i] = x; log[x] = i; x <<= 1; if (x & 0x100) x ^= 0x11D; }
    for (let i = 255; i < 512; i++) exp[i] = exp[i - 255];
    const gmul = (a, b) => (a && b ? exp[log[a] + log[b]] : 0);
    const eccLen = ECC[ver];
    let gen = [1];
    for (let i = 0; i < eccLen; i++) { const nx = new Array(gen.length + 1).fill(0); for (let j = 0; j < gen.length; j++) { nx[j] ^= gen[j]; nx[j + 1] ^= gmul(gen[j], exp[i]); } gen = nx; }
    const rs = (block) => {
      const res = new Array(eccLen).fill(0);
      for (const b of block) { const f = b ^ res.shift(); res.push(0); for (let i = 0; i < eccLen; i++) res[i] ^= gmul(gen[i + 1], f); }
      return res;
    };
    const nb = BLK[ver], rawCw = Math.floor(rawModules(ver) / 8), shortLen = Math.floor(rawCw / nb) - eccLen, nLong = rawCw % nb;
    const blocks = [], eccs = [];
    for (let i = 0, k = 0; i < nb; i++) { const len = shortLen + (i < nb - nLong ? 0 : 1); const d = data.slice(k, k + len); k += len; blocks.push(d); eccs.push(rs(d)); }
    const all = [];
    for (let i = 0; i <= shortLen; i++) blocks.forEach((b) => { if (i < b.length) all.push(b[i]); });
    for (let i = 0; i < eccLen; i++) eccs.forEach((e) => all.push(e[i]));
    // the matrix: function patterns first, then the codewords in the zigzag, then the best of the 8 masks
    const size = ver * 4 + 17;
    const mod = Array.from({ length: size }, () => new Array(size).fill(false)), fn = Array.from({ length: size }, () => new Array(size).fill(false));
    const set = (x, y, dark) => { mod[y][x] = dark; fn[y][x] = true; };
    for (let i = 0; i < size; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
    const finder = (cx, cy) => { for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const x = cx + dx, y = cy + dy; if (x >= 0 && y >= 0 && x < size && y < size) { const d = Math.max(Math.abs(dx), Math.abs(dy)); set(x, y, d !== 2 && d !== 4); } } };
    finder(3, 3); finder(size - 4, 3); finder(3, size - 4);
    if (ver > 1) {
      const n = Math.floor(ver / 7) + 2, step = Math.floor((ver * 8 + n * 3 + 5) / (n * 4 - 4)) * 2, pos = [6];
      for (let p = size - 7; pos.length < n; p -= step) pos.splice(1, 0, p);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        if ((i === 0 && j === 0) || (i === 0 && j === n - 1) || (i === n - 1 && j === 0)) continue;
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) set(pos[i] + dx, pos[j] + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1);
      }
    }
    const drawFormat = (mask) => {
      const dat = (1 << 3) | mask;      // level L = 01
      let rem = dat; for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >>> 9) * 0x537);
      const f = ((dat << 10) | rem) ^ 0x5412, bit = (i) => ((f >>> i) & 1) !== 0;
      for (let i = 0; i <= 5; i++) set(8, i, bit(i));
      set(8, 7, bit(6)); set(8, 8, bit(7)); set(7, 8, bit(8));
      for (let i = 9; i < 15; i++) set(14 - i, 8, bit(i));
      for (let i = 0; i < 8; i++) set(size - 1 - i, 8, bit(i));
      for (let i = 8; i < 15; i++) set(8, size - 15 + i, bit(i));
      set(8, size - 8, true);
    };
    if (ver >= 7) {
      let rem = ver; for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >>> 11) * 0x1F25);
      const v = (ver << 12) | rem;
      for (let i = 0; i < 18; i++) { const a = size - 11 + (i % 3), b = Math.floor(i / 3), dk = ((v >>> i) & 1) !== 0; set(a, b, dk); set(b, a, dk); }
    }
    drawFormat(0);
    for (let right = size - 1, k = 0; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let vert = 0; vert < size; vert++) for (let j = 0; j < 2; j++) {
        const x = right - j, y = ((right + 1) & 2) === 0 ? size - 1 - vert : vert;
        if (!fn[y][x] && k < all.length * 8) { mod[y][x] = ((all[k >>> 3] >>> (7 - (k & 7))) & 1) !== 0; k++; }
      }
    }
    const MASKS = [(x, y) => (x + y) % 2 === 0, (x, y) => y % 2 === 0, (x, y) => x % 3 === 0, (x, y) => (x + y) % 3 === 0,
      (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0, (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
      (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0, (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0];
    const applyMask = (mk) => { for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (!fn[y][x] && MASKS[mk](x, y)) mod[y][x] = !mod[y][x]; };
    const penalty = () => {
      let p = 0, dark = 0;
      for (let t = 0; t < 2; t++) for (let a = 0; a < size; a++) {
        let run = 1;
        for (let b = 1; b < size; b++) {
          const cur = t ? mod[b][a] : mod[a][b], prev = t ? mod[b - 1][a] : mod[a][b - 1];
          if (cur === prev) { run++; if (run === 5) p += 3; else if (run > 5) p++; } else run = 1;
        }
      }
      for (let y = 0; y < size - 1; y++) for (let x = 0; x < size - 1; x++) if (mod[y][x] === mod[y][x + 1] && mod[y][x] === mod[y + 1][x] && mod[y][x] === mod[y + 1][x + 1]) p += 3;
      for (const row of mod) for (const c of row) if (c) dark++;
      return p + Math.floor(Math.abs(dark * 20 - size * size * 10) / (size * size)) * 10;
    };
    let best = 0, bestP = Infinity;
    for (let mk = 0; mk < 8; mk++) { applyMask(mk); drawFormat(mk); const p = penalty(); if (p < bestP) { bestP = p; best = mk; } applyMask(mk); }
    applyMask(best); drawFormat(best);
    return mod;
  }
  function drawQr(cv, text, scale) {
    const m = qrMatrix(text), q = 4, n = m.length + 2 * q;
    cv.width = cv.height = n * scale;
    const g = cv.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height); g.fillStyle = "#000";
    for (let y = 0; y < m.length; y++) for (let x = 0; x < m.length; x++) if (m[y][x]) g.fillRect((x + q) * scale, (y + q) * scale, scale, scale);
  }
  window.LVQR = { matrix: qrMatrix, draw: drawQr };
})();
