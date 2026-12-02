// Pixel primitives for the saloon. Everything is drawn on a 300x240 logical grid, shown at 4x.
export const W = 300, H = 240, SCALE = 4;

export const C = { ink:'#140c0a', wall:'#34201a', wallD:'#27170f', wallL:'#42291d', floor:'#22130d', rim:'#8a4f2a', rimL:'#b56f3a', rimD:'#5f3319',
  felt:'#1f6b4a', feltD:'#185539', feltL:'#2a8059', feltText:'#5fb58c', cream:'#f4e6c2', white:'#fff8e6', red:'#d2433a', redD:'#8f2a26', blue:'#3f6fc0', blueD:'#284a85',
  yellow:'#f2b632', steel:'#9fb3b8', steelD:'#6d8188', screen:'#cfe8c8', skin1:'#f0c090', skin2:'#c98b5e', skin3:'#9a5f3c', purple:'#8b62b0',
  grey:'#c9c4b8', brown:'#6b3f22', amber:'#ffb52e', glass:'#5fa37a', green:'#58c26a', black:'#000' };

let g = null;
export function useContext(ctx) { g = ctx; }
export const R = (x, y, w, h, c) => { g.fillStyle = c; g.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h)); };
export const B = (x, y, w, h, c) => { R(x - 1, y - 1, w + 2, h + 2, C.ink); R(x, y, w, h, c); };

export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, k) => a + (b - a) * k;
export const EASE = {
  lin: k => k,
  out: k => 1 - Math.pow(1 - k, 3),
  back: k => { const c = 1.9; return 1 + (c + 1) * Math.pow(k - 1, 3) + c * Math.pow(k - 1, 2); },
  inOut: k => k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2,
};

// 3x5 pixel font; M, N, W and a few signs are wider so they stay readable
const F = { A:'010101111101101', B:'110101110101110', C:'011100100100011', D:'110101101101110', E:'111100110100111', F:'111100110100100', G:'011100101101011', H:'101101111101101', I:'111010010010111', J:'001001001101010', K:'101101110101101', L:'100100100100111', M:'1000111011101011000110001', N:'10011101101110011001', O:'010101101101010', P:'110101110100100', Q:'010101101110011', R:'110101110101101', S:'011100010001110', T:'111010010010010', U:'101101101101111', V:'101101101101010', W:'1000110001101011101110001', X:'101101010101101', Y:'101101010010010', Z:'111001010100111',
  0:'111101101101111', 1:'010110010010111', 2:'110001010100111', 3:'110001010001110', 4:'101101111001001', 5:'111100110001110', 6:'011100111101111', 7:'111001010010010', 8:'111101111101111', 9:'111101111001110',
  '$':'0111010100011100010111110', '.':'000000000000010', ',':'000000000010100', '!':'010010010000010', '?':'110001010000010', '-':'000000111000000', "'":'010010000000000',
  ':':'000010000010000', '+':'000010111010000', '/':'001001010100100', '%':'101001010100101', '(':'001010010010001', ')':'100010010010100', '=':'000111000111000', '>':'100010001010100', '<':'001010100010001', '#':'101111101111101', '*':'000101010101000' };
const glyphW = ch => F[ch] ? F[ch].length / 5 : 3;
export function text(s, x, y, c) {
  s = String(s).toUpperCase(); x = Math.round(x); y = Math.round(y); g.fillStyle = c;
  for (const ch of s) { const b = F[ch], w = glyphW(ch); if (b) for (let i = 0; i < b.length; i++) if (b[i] === '1') g.fillRect(x + i % w, y + (i / w | 0), 1, 1); x += w + 1; }
}
export const tw = s => [...String(s).toUpperCase()].reduce((a, ch) => a + glyphW(ch) + 1, -1);
export const textC = (s, cx, y, c) => text(s, cx - tw(s) / 2, y, c);

// ---------- cards: 13 x 17, rank top-left, a 5-wide suit pip bottom-right ----------
export const CW = 13, CH = 17;
const PIPS = {
  h: ['01010', '11111', '11111', '01110', '00100'],
  d: ['00100', '01110', '11111', '01110', '00100'],
  s: ['00100', '01110', '11111', '11111', '00100', '01110'],
  c: ['01110', '01110', '11111', '11011', '00100', '01110'],
};
export function card(cx, cy, rank, suit, flip = 1, dim = false) {
  // flip 0 = back, 1 = face; the width squeezes through the middle of the turn
  const face = flip > .5, k = Math.abs(Math.cos(Math.PI * (1 - flip)));
  const w = Math.max(1, Math.round(CW * k)), h = CH;
  const x = Math.round(cx - w / 2), y = Math.round(cy - h / 2) - (flip > 0 && flip < 1 ? 2 : 0);
  R(x, y + 2, w + 1, h, 'rgba(0,0,0,.35)');
  B(x, y, w, h, face ? (dim ? '#b9b39c' : C.white) : C.red);
  if (w < 11) return;
  if (!face) {
    for (let i = 1; i < w - 1; i += 2) for (let j = 1; j < h - 1; j += 2) if ((i + j) % 4 === 2) R(x + i, y + j, 1, 1, C.redD);
    R(x + 1, y + 1, w - 2, 1, C.cream); R(x + 1, y + h - 2, w - 2, 1, C.cream); return;
  }
  const col = (suit === 'h' || suit === 'd') ? (dim ? C.redD : C.red) : C.ink;
  if (rank === 'T') { R(x + 2, y + 2, 1, 5, col); text('0', x + 4, y + 2, col); } else text(rank, x + 2, y + 2, col);
  const p = PIPS[suit]; if (!p) return;
  const px = x + w - 7, py = y + h - 2 - p.length;
  p.forEach((row, j) => [...row].forEach((b, i) => { if (b === '1') R(px + i, py + j, 1, 1, col); }));
}

// ---------- chips ----------
export const CHIP = { 100: C.red, 500: C.blue, 1000: C.yellow };
export function chipList(amount) {            // 1600 -> [1000, 500, 100], biggest at the bottom
  const out = [];
  for (const d of [1000, 500, 100]) while (amount >= d && out.length < 12) { out.push(d); amount -= d; }
  if (!out.length && amount > 0) out.push(100);
  return out;
}
export function chips(x, y, list) {
  list.forEach((d, i) => {
    const yy = y - i * 2, c = typeof d === 'string' ? d : CHIP[d];
    R(x - 4, yy, 9, 3, C.ink); R(x - 3, yy - 1, 7, 3, C.ink); R(x - 3, yy, 7, 2, c); R(x - 3, yy + 1, 7, 1, 'rgba(0,0,0,.3)');
    if (i === list.length - 1) { R(x - 1, yy, 1, 1, C.cream); R(x + 1, yy, 1, 1, C.cream); }
  });
}

export function plate(cx, y, name, sub, hot, off) {
  const w = Math.max(tw(name), tw(sub)) + 6, x = Math.round(cx - w / 2);
  R(x + 1, y + 1, w, 15, '#000'); B(x, y, w, 15, hot ? C.amber : C.ink);
  if (!hot) R(x, y, w, 1, C.brown);
  textC(name, cx, y + 2, hot ? C.ink : off ? C.brown : C.cream);
  textC(sub, cx, y + 9, hot ? C.redD : off ? C.brown : C.amber);
}

export function bubble(cx, cy, s, tailDx = 0) {
  let w = tw(s) + 8, x = Math.round(cx - w / 2); const y = Math.round(cy);
  x = clamp(x, 2, W - w - 2); cx = x + w / 2;
  B(x, y, w, 11, C.white);
  const tx = Math.round(clamp(cx + tailDx, x + 3, x + w - 6));
  R(tx - 1, y + 11, 4, 1, C.white); R(tx - 2, y + 11, 1, 2, C.ink); R(tx + 3, y + 11, 1, 1, C.ink);
  R(tx - 1, y + 12, 3, 1, C.white); R(tx + 2, y + 12, 1, 1, C.ink); R(tx - 1, y + 13, 2, 1, C.ink);
  text(s, x + 4, y + 3, C.ink);
}

// a thought: same box as a speech bubble, paler, with two loose dots instead of a tail
export function cloud(cx, cy, s, tailDx = 0) {
  let w = tw(s) + 8, x = Math.round(cx - w / 2); const y = Math.round(cy);
  x = clamp(x, 2, W - w - 2); cx = x + w / 2;
  B(x, y, w, 11, '#d9e2d2'); R(x - 1, y - 1, 1, 1, C.felt); R(x + w, y - 1, 1, 1, C.felt); R(x - 1, y + 11, 1, 1, C.felt); R(x + w, y + 11, 1, 1, C.felt);
  const tx = Math.round(clamp(cx + tailDx, x + 3, x + w - 6)), dir = Math.sign(tailDx) || 1;
  B(tx, y + 13, 3, 2, '#d9e2d2'); B(tx + dir * 3, y + 17, 2, 1, '#d9e2d2');
  text(s, x + 4, y + 3, '#3d4a44');
}

export function tag(cx, y, s, bg, fg) {
  const w = tw(s) + 4; B(Math.round(cx - w / 2), y, w, 7, bg); textC(s, cx, y + 1, fg);
}

// ---------- the room and the table (static: drawn once into a cache) ----------
export const TABLE = { TY: 56, TB: 212, TX: 150, HW: 142 };
export function room(payout) {
  R(0, 0, W, H, C.wall);
  for (let x = 0; x < W; x += 22) R(x, 0, 1, 62, C.wallD);
  for (let i = 0; i < 40; i++) R((i * 73) % W, (i * 29) % 60, 3, 1, C.wallL);
  R(0, 62, W, 2, C.rimD); R(0, 64, W, 176, C.floor);
  for (let y = 76; y < H; y += 14) R(0, y, W, 1, '#1a0e09');
  // shelf with bottles
  R(14, 30, 62, 2, C.rim); R(14, 32, 62, 1, C.ink);
  [[18, C.glass, 9], [26, C.amber, 12], [33, C.red, 8], [41, C.glass, 13], [49, C.blue, 10], [58, C.amber, 9], [66, C.glass, 12]].forEach(b => { R(b[0], 30 - b[2], 5, b[2], b[1]); R(b[0] + 1, 30 - b[2] - 3, 3, 3, b[1]); R(b[0] + 1, 30 - b[2] + 1, 1, b[2] - 2, 'rgba(255,255,255,.35)'); });
  // sign
  B(206, 22, 40, 17, C.cream); text('NO', 222, 24, C.ink); text('COUNTING', 210, 31, C.redD); R(225, 16, 1, 5, C.ink);
  // lamps
  for (const lx of [112, 188]) {
    R(lx, 0, 1, 8, C.ink); B(lx - 5, 8, 11, 4, C.amber); R(lx - 3, 12, 7, 2, '#fff3bf');
    for (let j = 0; j < 44; j += 2) { const hw = 7 + j * .9; for (let i = -hw; i < hw; i += 2) if (((i + j) / 2 | 0) % 2 === 0) R(lx + i, 14 + j, 2, 2, `rgba(255,200,90,${.07 * (1 - j / 60)})`); }
  }
  // table: flat edge at the top, round towards the players
  const { TY, TB, TX, HW } = TABLE, hwAt = (k, hw) => Math.round(hw * Math.sqrt(1 - Math.pow(k, 2.6)));
  for (let y = TY; y <= TB; y++) R(TX - hwAt((y - TY) / (TB - TY), HW) - 1, y + 3, hwAt((y - TY) / (TB - TY), HW) * 2 + 2, 1, 'rgba(0,0,0,.5)');
  for (let y = TY; y <= TB; y++) { const hw = hwAt((y - TY) / (TB - TY), HW); R(TX - hw - 1, y, hw * 2 + 2, 1, C.ink); R(TX - hw, y, hw * 2, 1, C.rim); }
  for (let y = TY + 1; y <= TB - 1; y++) { const hw = hwAt((y - TY) / (TB - TY), HW); R(TX - hw, y, 2, 1, C.rimL); if (y < TY + 3) R(TX - hw, y, hw * 2, 1, C.rimL); }
  for (let y = TY + 7; y <= TB - 8; y++) { const hw = hwAt((y - TY - 7) / (TB - TY - 15), HW - 9); R(TX - hw - 1, y, hw * 2 + 2, 1, C.rimD); R(TX - hw, y, hw * 2, 1, C.felt); }
  // light pools on the felt (dithered)
  for (let y = TY + 12; y < TB - 30; y += 2) for (let x = 40; x < 260; x += 2) {
    const d = Math.min(Math.hypot((x - 112) / 62, (y - 108) / 46), Math.hypot((x - 188) / 62, (y - 108) / 46));
    if (d < 1 && ((x / 2 + y / 2) % 2 === 0 || d < .55)) R(x, y, 2, 2, d < .55 && (x / 2 + y / 2) % 2 === 0 ? C.feltL : 'rgba(42,128,89,.55)');
  }
  textC('BLACKJACK PAYS ' + payout, 150, 94, C.feltText);
  // shoe + discard tray
  B(232, 70, 22, 14, C.brown); R(232, 70, 22, 2, C.rimL); B(228, 74, 5, 10, C.white); R(236, 75, 15, 1, C.ink); R(236, 79, 15, 1, C.ink);
  B(44, 71, 20, 13, C.brown);
  // dealer's chip rack
  chips(108, 70, [100, 100, 100, 100]); chips(119, 70, [500, 500, 500]); chips(181, 70, [1000, 1000, 1000, 1000, 1000]); chips(192, 70, [100, 100]);
}
export function vignette() {
  for (let y = 0; y < H; y += 4) for (let x = 0; x < W; x += 4) {
    const d = Math.hypot((x - 150) / 190, (y - 125) / 150);
    if (d > .86) R(x, y, 4, 4, `rgba(8,4,3,${Math.min(.5, (Math.floor((d - .86) * 10) + ((x + y) / 4 % 2 ? .5 : 0)) * .12)})`);
  }
}
