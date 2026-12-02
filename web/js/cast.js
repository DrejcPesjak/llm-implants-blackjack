// The cast. Each persona is data: a sprite, a temperament (its lines), and the kinds of player it suits.
// To add a character: write a sprite function (x = centre, y = bottom of the bust, f = frame, mood) and add an entry to CAST.
import { C, R, B, lerp } from './draw.js';

// mood: 'idle' | 'think' | 'joy' | 'mad'
function granny(x, y, f, mood) {
  const k = f % 4 < 2 ? 0 : 1, fast = mood === 'joy' ? (f % 2) : k;
  B(x - 4, y - 31, 8, 6, C.grey);
  B(x - 12, y - 10, 24, 10, C.purple);
  B(x - 7, y - 25, 14, 15, C.skin1);
  R(x - 7, y - 25, 14, 4, C.grey); R(x - 8, y - 23, 2, 6, C.grey); R(x + 6, y - 23, 2, 6, C.grey);
  R(x - 6, y - 19, 5, 4, C.ink); R(x + 1, y - 19, 5, 4, C.ink); R(x - 1, y - 18, 2, 1, C.ink);
  R(x - 5, y - 18, 3, 2, C.white); R(x + 2, y - 18, 3, 2, C.white);
  const look = mood === 'think' ? -1 : 0; R(x - 4, y - 17 + look, 1, 1, C.ink); R(x + 3, y - 17 + look, 1, 1, C.ink);
  if (mood === 'mad') { R(x - 2, y - 14, 4, 1, C.redD); R(x - 3, y - 13, 1, 1, C.redD); R(x + 2, y - 13, 1, 1, C.redD); R(x - 6, y - 21, 4, 1, C.ink); R(x + 2, y - 21, 4, 1, C.ink); }
  else { R(x - 2, y - 13, 4, 1, C.redD); R(x - 3, y - 14, 1, 1, C.redD); R(x + 2, y - 14, 1, 1, C.redD); }
  R(x - 6, y - 14, 2, 1, '#e79a86'); R(x + 4, y - 14, 2, 1, '#e79a86');
  B(x - 5, y - 5, 10, 5, C.red);
  for (let i = 0; i < 7; i++) { R(x - 8 + i * 2, y - 3 - i + fast * (i > 3 ? 1 : -1), 2, 1, C.cream); R(x + 7 - i * 2, y - 3 - i - fast * (i > 3 ? 1 : -1), 2, 1, C.cream); }
}

function dice(x, y, f, mood) {
  const mad = mood === 'mad', joy = mood === 'joy';
  x += mad && f % 2 ? 1 : 0; y += mad ? -1 : joy ? [0, -2, -3, -2][f % 4] : 1;
  B(x - 12, y - 10, 24, 10, C.yellow);
  [[-9, -7], [-3, -4], [4, -8], [9, -3], [0, -9]].forEach(p => R(x + p[0], y + p[1], 2, 2, C.red));
  B(x - 7, y - 25, 14, 15, C.skin2);
  R(x - 8, y - 27, 16, 5, C.ink);
  [[-8, -31], [-4, -33], [0, -31], [4, -34], [7, -30]].forEach((p, i) => R(x + p[0], y + p[1] - (mad && i % 2 ? 1 : 0), 2, 6, C.ink));
  if (mad) {
    R(x - 6, y - 20, 4, 4, C.white); R(x + 2, y - 20, 4, 4, C.white); R(x - 4, y - 19, 2, 2, C.ink); R(x + 4, y - 19, 2, 2, C.ink);
    R(x - 6, y - 22, 4, 1, C.ink); R(x - 3, y - 21, 2, 1, C.ink); R(x + 2, y - 22, 4, 1, C.ink); R(x + 1, y - 21, 2, 1, C.ink);
    R(x - 3, y - 14, 6, 3, C.ink); R(x - 2, y - 13, 4, 1, C.red);
    R(x - 13, y - 30, 2, 1, C.white); R(x - 15, y - 27, 2, 1, C.white); R(x + 11, y - 30, 2, 1, C.white); R(x + 13, y - 27, 2, 1, C.white);
  } else if (joy) {
    R(x - 5, y - 20, 3, 1, C.ink); R(x - 6, y - 19, 1, 1, C.ink); R(x - 2, y - 19, 1, 1, C.ink); R(x + 2, y - 20, 3, 1, C.ink); R(x + 1, y - 19, 1, 1, C.ink); R(x + 5, y - 19, 1, 1, C.ink);
    R(x - 3, y - 15, 6, 3, C.ink); R(x - 2, y - 15, 4, 1, C.white);
  } else {
    const up = mood === 'think' ? -1 : 0;
    R(x - 5, y - 18 + up, 3, 1, C.ink); R(x + 2, y - 18 + up, 3, 1, C.ink); R(x - 5, y - 21, 3, 1, C.ink); R(x + 2, y - 21, 3, 1, C.ink);
    R(x - 2, y - 13, 4, 1, C.ink); R(x - 3, y - 12, 1, 1, C.ink); R(x + 2, y - 12, 1, 1, C.ink);
    R(x + 8, y - 20 + (f % 6 < 3 ? 0 : 1), 2, 3, C.blue);
  }
}

// a tin robot with a screen for a face; `p` recolours it so several LLM seats look different
function robot(p) {
  return (x, y, f, mood) => {
    const joy = mood === 'joy', mad = mood === 'mad', think = mood === 'think';
    const hop = joy ? [0, -3, -5, -3][f % 4] : 0, y0 = y; y += hop;
    B(x - 11, y0 - 9, 22, 9, p.body); R(x - 11, y0 - 2, 22, 2, p.dark);
    R(x - 8, y0 - 6, 2, 2, C.ink); R(x + 6, y0 - 6, 2, 2, C.ink);
    B(x - 2, y - 12, 4, 3, p.dark);
    B(x - 4, y - 10, 3, 4, p.tie); B(x + 1, y - 10, 3, 4, p.tie); R(x - 1, y - 9, 2, 2, C.ink);
    const wig = joy ? [-1, 0, 1, 0][f % 4] : mad ? (f % 2 ? 1 : -1) : 0;
    R(x + wig, y - 33, 1, 5, C.ink);
    if (joy) R(x - 3 + wig, y - 38, 7, 7, 'rgba(242,182,50,.35)');
    B(x - 1 + wig, y - 36, 3, 3, joy ? C.yellow : mad ? C.red : think && f % 6 < 3 ? C.amber : C.cream);
    B(x - 10, y - 28, 20, 16, p.body); R(x - 10, y - 14, 20, 2, p.dark);
    B(x - 13, y - 23, 2, 6, p.dark); B(x + 11, y - 23, 2, 6, p.dark);
    B(x - 8, y - 26, 16, 11, joy ? '#fff3bf' : mad ? '#e8b4a8' : p.screen);
    if (joy) {
      [[-6, -21], [-5, -22], [-4, -23], [-3, -22], [-2, -21], [2, -21], [3, -22], [4, -23], [5, -22], [6, -21]].forEach(q => R(x + q[0] - (q[0] > 0 ? 1 : 0), y + q[1], 1, 1, C.ink));
      R(x - 4, y - 19, 8, 2, C.ink); R(x - 3, y - 17, 6, 1, C.ink); R(x - 2, y - 18, 4, 1, C.red);
      if (f % 4 < 2) { R(x - 16, y - 36, 2, 1, C.yellow); R(x + 14, y - 36, 2, 1, C.yellow); R(x - 6, y - 41, 1, 2, C.yellow); R(x + 6, y - 41, 1, 2, C.yellow); }
    } else if (mad) {   // x x and a zigzag mouth
      for (const ex of [-5, 3]) { R(x + ex, y - 24, 1, 1, C.ink); R(x + ex + 2, y - 24, 1, 1, C.ink); R(x + ex + 1, y - 23, 1, 1, C.ink); R(x + ex, y - 22, 1, 1, C.ink); R(x + ex + 2, y - 22, 1, 1, C.ink); }
      for (let i = 0; i < 8; i++) R(x - 4 + i, y - 18 - (i % 2), 1, 1, C.ink);
    } else if (think) {
      const d = (f >> 2) % 4; for (let i = 0; i < 3; i++) R(x - 5 + i * 4, y - 22 - (d === i ? 1 : 0), 2, 2, C.ink);
      R(x - 2, y - 18, 4, 1, C.ink);
    } else {
      const blink = f % 40 === 0;
      R(x - 5, y - 23 + (blink ? 2 : 0), 2, blink ? 1 : 3, C.ink); R(x + 3, y - 23 + (blink ? 2 : 0), 2, blink ? 1 : 3, C.ink);
      R(x - 2, y - 18, 4, 1, C.ink); R(x - 3, y - 19, 1, 1, C.ink); R(x + 2, y - 19, 1, 1, C.ink);
    }
  };
}

function sal(x, y, f, mood) {
  const brow = mood === 'mad' ? 2 : mood === 'think' ? 1 : 0, joy = mood === 'joy';
  y += joy ? [0, -1, -2, -1][f % 4] : 0;
  B(x - 13, y - 10, 26, 10, C.blue); R(x - 2, y - 10, 4, 4, C.cream);
  B(x - 8, y - 25, 16, 15, C.skin3);
  B(x - 9, y - 29, 18, 5, C.brown); B(x + 6, y - 26, 7, 2, C.brown);
  if (joy) { R(x - 6, y - 20, 4, 1, C.ink); R(x + 2, y - 20, 4, 1, C.ink); } else { R(x - 5, y - 20, 2, 2, C.ink); R(x + 3, y - 20, 2, 2, C.ink); }
  R(x - 6, y - 22 - brow, 4, 1, C.ink); R(x + 2, y - 22 - brow, 4, 1, C.ink);
  R(x - 6, y - 15, 12, 2, C.ink); R(x - 7, y - 14, 2, 2, C.ink); R(x + 5, y - 14, 2, 2, C.ink);
  if (mood === 'mad') R(x - 1, y - 12, 2, 2, C.ink);
  if (joy) R(x - 2, y - 13, 4, 1, C.white);
}

// the counter: tweed, round glasses, a pencil behind the ear, lips moving while he counts
function professor(x, y, f, mood) {
  const joy = mood === 'joy', mad = mood === 'mad';
  B(x - 12, y - 10, 24, 10, '#7a6a48'); R(x - 2, y - 10, 4, 6, C.cream); R(x - 1, y - 9, 2, 5, C.redD);
  for (let i = 0; i < 5; i++) { R(x - 10 + i * 5, y - 8 + (i % 2) * 3, 1, 1, '#5d5036'); }
  B(x - 7, y - 25, 14, 15, C.skin1);
  R(x - 8, y - 23, 2, 7, C.grey); R(x + 6, y - 23, 2, 7, C.grey); R(x - 5, y - 26, 10, 1, C.skin1);
  R(x + 7, y - 27, 1, 6, C.yellow); R(x + 7, y - 28, 1, 1, C.ink);
  B(x - 6, y - 20, 4, 4, C.white); B(x + 2, y - 20, 4, 4, C.white); R(x - 1, y - 19, 2, 1, C.ink);
  const ex = mood === 'think' ? ((f >> 2) % 2) : 1;
  R(x - 5 + ex, y - 19, 1, 2, C.ink); R(x + 3 + ex, y - 19, 1, 2, C.ink);
  if (joy) { R(x - 3, y - 14, 6, 1, C.ink); R(x - 2, y - 13, 4, 1, C.ink); }
  else if (mad) { R(x - 2, y - 13, 4, 1, C.ink); R(x - 3, y - 12, 1, 1, C.ink); R(x + 2, y - 12, 1, 1, C.ink); }
  else R(x - 2, y - 13, (f >> 1) % 3 === 0 ? 2 : 4, 1, C.ink);
}

export function stool(x, y, sign) {
  B(x - 9, y - 6, 18, 3, C.rim); R(x - 6, y - 3, 2, 6, C.ink); R(x + 4, y - 3, 2, 6, C.ink);
  if (sign) sign(x, y);
}

export function dealer(x, y, f, reach, peek) {
  B(x - 12, y - 12, 24, 12, C.cream);
  R(x - 8, y - 12, 16, 12, C.ink); R(x - 2, y - 12, 4, 6, C.cream);
  R(x - 3, y - 11, 2, 3, C.red); R(x + 1, y - 11, 2, 3, C.red);
  B(x - 6, y - 27, 12, 15, C.skin1);
  R(x - 6, y - 27, 12, 3, C.brown); B(x - 8, y - 24, 16, 2, C.glass);
  const look = reach > .3 ? 1 : 0, down = peek ? 1 : 0, blink = f % 46 < 2 && !reach;
  R(x - 4, y - 20 + down, 3, 1, C.ink); R(x + 1, y - 20 + down, 3, 1, C.ink); if (!blink) { R(x - 3 + look, y - 19 + down, 1, 1, C.ink); R(x + 2 + look, y - 19 + down, 1, 1, C.ink); }
  R(x - 2, y - 15, 4, 1, C.ink);
  const hx = lerp(x + 14, x + 44, reach), hy = lerp(y - 2, y - 4, reach);
  if (reach > 0) for (const pass of [0, 1]) for (let i = 0; i <= 16; i++) { const k = i / 16, ax = lerp(x + 11, hx, k) - 1, ay = lerp(y - 8, hy, k) - 1 - Math.sin(k * Math.PI) * 3 * reach; pass ? R(ax, ay, 4, 4, C.cream) : R(ax - 1, ay - 1, 6, 6, C.ink); }
  B(hx, hy - 2, 4, 4, C.skin1);
}

const STEEL = { body: C.steel, dark: C.steelD, screen: C.screen, tie: C.red };
const COPPER = { body: '#c98a5a', dark: '#8f5b36', screen: '#f3e2b8', tie: C.blue };
const TEAL = { body: '#7fc3b4', dark: '#4f8f83', screen: '#e4f3d8', tie: C.yellow };

// lines by occasion; one is said now and then
export const CAST = {
  'Granny Wren': { sprite: granny, kinds: ['basic'], lines: { win: ['LOVELY.', 'THANK YOU, DEAR.'], lose: ['OH DEAR.', 'TUT TUT.'], bust: ['OH BOTHER.'], blackjack: ['WELL I NEVER!'] } },
  'Dice Moreno': { sprite: dice, kinds: ['random'], lines: { win: ['HA! SKILL!', 'TOLD YOU!'], lose: ['RIGGED!', 'OH, COME ON!'], bust: ['OH, COME ON!', 'NO NO NO!'], blackjack: ['YESSS!'] } },
  'Quentin': { sprite: robot(STEEL), kinds: ['llm'], lines: { win: ['AS COMPUTED.', 'BEEP.'], lose: ['RECALCULATING.', 'HM.'], bust: ['ERROR.'], blackjack: ['OPTIMAL!'] } },
  'Rusty': { sprite: robot(COPPER), kinds: ['llm'], lines: { win: ['CLANK!', 'NICE.'], lose: ['BZZT.', 'OUCH.'], bust: ['SPROING.'], blackjack: ['JACKPOT!'] } },
  'Ada': { sprite: robot(TEAL), kinds: ['llm'], lines: { win: ['EXPECTED.', 'GOOD.'], lose: ['NOTED.', 'VARIANCE.'], bust: ['OVERFLOW.'], blackjack: ['TWENTY-ONE!'] } },
  'Big Sal': { sprite: sal, kinds: ['basic'], lines: { win: ['BY THE BOOK.'], lose: ['IT HAPPENS.', 'EH.'], bust: ['EH.'], blackjack: ['THATS THE STUFF.'] } },
  'The Professor': { sprite: professor, kinds: ['counter'], lines: { win: ['AS EXPECTED.', 'PLUS EV.'], lose: ['VARIANCE.', 'LONG RUN...'], bust: ['HM.'], blackjack: ['QUITE.'] } },
};
const BY_KIND = { llm: ['Quentin', 'Rusty', 'Ada'], basic: ['Granny Wren', 'Big Sal'], random: ['Dice Moreno'], counter: ['The Professor'] };
export const KIND_TAG = { llm: 'LLM', basic: 'BAS', random: 'RND', counter: 'CNT', human: 'YOU' };

// Give every seat a persona: the configured name if it is in the cast, otherwise the next free one for its kind.
export function castSeats(seats) {
  const used = new Set(seats.map(s => s.persona).filter(n => CAST[n]));
  const out = {};
  for (const s of seats) {
    if (s.kind === 'human') { out[s.seat] = { name: s.persona || 'You', sprite: null, lines: {} }; continue; }
    let name = s.persona;
    let key = CAST[name] ? name : null;
    if (!key) {
      const pool = BY_KIND[s.kind] || BY_KIND.basic;
      key = pool.find(n => !used.has(n)) || pool[(s.seat - 1) % pool.length];
      used.add(key);
    }
    out[s.seat] = { name: name || key, sprite: CAST[key].sprite, lines: CAST[key].lines };
  }
  return out;
}
