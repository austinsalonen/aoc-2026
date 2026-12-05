/* Day 3 model: a JS mirror of the bitmaps in day03_simd.S, small enough to
 * draw.  Bits are kept in BigInt rows so the shifts match the assembly.
 *
 *   rows[y]        bit x          tree at (x,y)
 *   rtq[H-1-q]     bit p          tree with p = x+y, q = x-y   ("RTq", table bt)
 *   rtp[p]         bit q+H-1                                   ("RTp", table dt)
 *   hm[k]          bits >= k set
 *
 * For a tree A=(ax,ay) and a row cy >= ay:
 *   X = rtq[H-1-(ax-cy)] >> ay  &  rtp[ax+cy] >> (H-1-ay)  &  rows[cy]  &  hm[ax+1]
 * bit cx of X set  <=>  the square with diagonal A-(cx,cy) has all four corners.
 */
(function (exports) {
  function parse(text) {
    const lines = text.trim().split('\n');
    const H = lines.length, W = lines[0].length;
    const rows = Array.from({ length: H }, () => 0n);
    const rtq = Array.from({ length: W + H - 1 }, () => 0n);
    const rtp = Array.from({ length: W + H - 1 }, () => 0n);
    const trees = [];
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (lines[y][x] === '#') {
          trees.push({ x, y });
          rows[y] |= 1n << BigInt(x);
          rtq[H - 1 - x + y] |= 1n << BigInt(x + y);
          rtp[x + y] |= 1n << BigInt(x - y + H - 1);
        }
    return { W, H, rows, rtq, rtp, trees, lines };
  }

  /* All (tree, row) steps in the order the kernel visits them, with the three
   * operands and the result for each.  hits = [{cx, axis}] */
  function steps(g) {
    const { W, H, rows, rtq, rtp } = g;
    const out = [];
    const mask = (1n << BigInt(W + H)) - 1n;
    for (const a of g.trees) {
      const { x: ax, y: ay } = a;
      for (let cy = ay; cy < H; cy++) {
        const b = (rtq[H - 1 - ax + cy] >> BigInt(ay)) & mask;
        const d = (rtp[ax + cy] >> BigInt(H - 1 - ay)) & mask;
        const r = rows[cy];
        const hm = (mask << BigInt(ax + 1)) & mask;
        const x = b & d & r & hm;
        const hits = [];
        for (let cx = 0; cx < W + H; cx++)
          if ((x >> BigInt(cx)) & 1n) {
            const dx = cx - ax, dy = cy - ay;
            hits.push({
              cx, axis: dx === dy,
              corners: [[ax, ay], [(ax + cx - dy) / 2, (ay + cy + dx) / 2], [cx, cy], [(ax + cx + dy) / 2, (ay + cy - dx) / 2]]
            });
          }
        out.push({ a, cy, b, d, r, hm, x, hits });
      }
    }
    return out;
  }

  function solve(text) {
    const g = parse(text);
    let p1 = 0, p2 = 0;
    for (const s of steps(g)) for (const h of s.hits) { p2++; if (h.axis) p1++; }
    return [p1, p2];
  }

  /* brute force, for the self-test */
  function brute(text) {
    const lines = text.trim().split('\n');
    const set = new Set();
    lines.forEach((l, y) => [...l].forEach((c, x) => c === '#' && set.add(x + ',' + y)));
    const has = (x, y) => set.has(x + ',' + y);
    let p1 = 0, p2 = 0;
    for (const k of set) {
      const [x, y] = k.split(',').map(Number);
      for (const k2 of set) {
        const [x1, y1] = k2.split(',').map(Number);
        if (y1 < y || x1 <= x) continue;           // one oriented diagonal per square
        const dx = x1 - x, dy = y1 - y;
        if ((dx + dy) % 2) continue;
        const bx = (x + x1 - dy) / 2, by = (y + y1 + dx) / 2, ddx = (x + x1 + dy) / 2, ddy = (y + y1 - dx) / 2;
        if (has(bx, by) && has(ddx, ddy)) { p2++; if (dx === dy) p1++; }
      }
    }
    return [p1, p2];
  }

  exports.Day03 = { parse, steps, solve, brute };
})(typeof module !== 'undefined' ? module.exports : window);
