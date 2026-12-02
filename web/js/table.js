// The table view: a state built from engine events, an event player that turns each event into motion, and the renderer.
// Events come from the websocket (live) or from a saved log (replay); this module does not care which.
import { W, H, SCALE, C, R, B, text, textC, tw, card, chips, chipList, plate, bubble, cloud, tag, room, vignette, useContext, clamp, lerp, EASE, CH } from './draw.js';
import { castSeats, dealer as drawDealer, stool, KIND_TAG } from './cast.js';

const seatPos = [[37, 147], [83, 190], [150, 203], [217, 190], [263, 147]];
const betPos = [[62, 133], [102, 159], [150, 170], [198, 159], [238, 133]];
const handPos = [[71, 106], [110, 132], [150, 141], [190, 132], [229, 106]];
const SHOE = [236, 79], DISCARD = [54, 77], RACK = [150, 70], DEALER = [150, 60];
const FPS = 14;
const VALUE = { 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, T: 10, J: 10, Q: 10, K: 10, A: 11 };
const HILO = { 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, T: -1, J: -1, Q: -1, K: -1, A: -1 };

export function handValue(cards) {
  let total = 0, aces = 0;
  for (const c of cards) { const v = VALUE[c[0]]; total += v; if (v === 11) aces++; }
  while (total > 21 && aces) { total -= 10; aces--; }
  return [total, aces > 0];
}
const hash = n => (Math.imul(n + 1, 2654435761) >>> 0);
const money = n => '$' + Math.round(n).toLocaleString('en-US');

export class TableView {
  constructor(canvas, hooks = {}) {
    this.cv = canvas; this.g = canvas.getContext('2d');
    canvas.width = W * SCALE; canvas.height = H * SCALE;
    this.hooks = hooks;
    this.bg = document.createElement('canvas'); this.bg.width = W * SCALE; this.bg.height = H * SCALE;
    this.speed = 1; this.paused = false; this.stepping = false; this.selected = null;
    this.lastFrame = -1;
    this.reset();
  }

  reset() {
    this.clock = 0; this.busyUntil = 0; this.queue = []; this.tweens = []; this.timers = [];
    this.seats = {}; this.order = []; this.rules = null; this.round = 0;
    this.dealer = { cards: [], tag: null, reach: 0, peek: 0 };
    this.count = { running: 0, seen: 0, shoe: 0, dealt: 0 };
    this.fly = []; this.floaters = []; this.banner = null; this.ended = false;
    this.paintBackground('3 TO 2');
  }

  paintBackground(payout) {
    const g = this.bg.getContext('2d'); g.setTransform(SCALE, 0, 0, SCALE, 0, 0); g.imageSmoothingEnabled = false;
    useContext(g); room(payout); useContext(this.g);
  }

  // ---------- time ----------
  push(ev) { this.queue.push(ev); }
  get instant() { return this.speed === Infinity; }
  get idle() { return !this.queue.length && this.clock >= this.busyUntil; }

  tick(dt) {
    if (this.instant && !this.paused) {
      this.flush();
      let n = 0;
      while (this.queue.length && n++ < 4000) this.apply(this.queue.shift(), false);
      return;
    }
    if (this.paused && !this.stepping) return;
    this.clock += dt * this.speed;
    this.runTweens();
    while (this.queue.length && this.clock >= this.busyUntil) {
      if (this.stepping === 'done') { this.stepping = false; return; }
      if (this.ponder(this.queue[0])) { this.busyUntil = this.clock + 1.3; continue; }
      const dur = this.apply(this.queue.shift(), true);
      this.busyUntil = this.clock + dur;
      if (this.stepping && dur > 0) this.stepping = 'done';
    }
    if (this.stepping === 'done' && this.clock >= this.busyUntil) this.stepping = false;
  }
  step() { if (this.paused && this.queue.length) this.stepping = true; }

  // In a replay the answer is already known. Show the seat thinking (with the end of its real thought) for a beat first.
  // Bets asked together think together. Returns true if a pause was started.
  ponder(ev) {
    if (!ev.llm || !ev.llm.thinking || ev._pondered) return false;
    const seat = this.seats[ev.seat]; if (!seat || seat.thinking) return false;
    for (const e of this.queue) {
      if (e.t !== ev.t || !e.llm || e.round !== ev.round) break;
      e._pondered = true;
      const s = this.seats[e.seat]; if (s) { s.thinking = true; s.thought = e.llm.thinking || ''; s.active = e.t === 'decision' ? e.hand : null; }
      if (ev.t === 'decision') break;
    }
    return true;
  }

  tween(obj, to, dur, ease = 'out', delay = 0) {
    if (!this.anim) { Object.assign(obj, to); return; }
    this.tweens.push({ obj, to, from: null, t0: this.clock + delay, dur, ease: EASE[ease] });
  }
  after(delay, fn) { if (!this.anim) fn(); else this.timers.push({ at: this.clock + delay, fn }); }
  runTweens() {
    this.tweens = this.tweens.filter(t => {
      if (this.clock < t.t0) return true;
      if (!t.from) { t.from = {}; for (const k in t.to) t.from[k] = t.obj[k]; }
      const k = t.dur > 0 ? clamp((this.clock - t.t0) / t.dur) : 1;
      for (const p in t.to) t.obj[p] = lerp(t.from[p], t.to[p], t.ease(k));
      return k < 1;
    });
    const due = this.timers.filter(t => this.clock >= t.at);
    this.timers = this.timers.filter(t => this.clock < t.at);
    due.forEach(t => t.fn());
  }
  flush() {            // finish every running motion at once (used by "instant" speed and by seeking)
    this.anim = false;
    for (let n = 0; n < 5 && (this.tweens.length || this.timers.length); n++) {
      const tw = this.tweens, tm = this.timers.sort((a, b) => a.at - b.at); this.tweens = []; this.timers = [];
      tw.forEach(t => Object.assign(t.obj, t.to)); tm.forEach(t => t.fn());
    }
    this.busyUntil = this.clock; this.floaters = []; this.fly = []; this.banner = null;
  }

  // ---------- layout ----------
  layoutHand(seat, anim = true) {
    const [hx, hy] = handPos[seat.n - 1], nH = seat.hands.length;
    seat.hands.forEach((h, hi) => {
      const n = h.cards.length, cx = hx + (nH > 1 ? (hi - (nH - 1) / 2) * 26 : 0);
      const off = n > 1 ? Math.min(nH > 1 ? 6 : 8, (nH > 1 ? 13 : 34) / (n - 1)) : 0;
      h.cx = cx; h.cy = hy;
      h.cards.forEach((c, i) => { c.tx = Math.round(cx + (i - (n - 1) / 2) * off); c.ty = hy + (i % 2); });
      const [bx, by] = betPos[seat.n - 1];
      h.stacks.forEach((s, si) => { s.tx = bx + (nH > 1 ? (hi - (nH - 1) / 2) * 20 : 0) + (h.stacks.length > 1 ? (si - .5) * 11 : 0); s.ty = by; });
    });
  }
  layoutDealer() {
    const n = this.dealer.cards.length, off = n > 1 ? Math.min(14, 60 / (n - 1)) : 0;
    this.dealer.cards.forEach((c, i) => { c.tx = Math.round(150 + (i - (n - 1) / 2) * off); c.ty = 81; });
  }
  settle(dur = .3) {   // move every card and stack to where the layout wants it
    const go = (o) => { if (o.x !== o.tx || o.y !== o.ty) this.tween(o, { x: o.tx, y: o.ty }, dur); };
    this.dealer.cards.forEach(go);
    for (const s of Object.values(this.seats)) for (const h of s.hands) { h.cards.forEach(go); h.stacks.forEach(go); }
  }
  newCard(code, from = SHOE) {
    return { rank: code ? code[0] : '', suit: code ? code[1] : '', code, x: from[0], y: from[1], tx: 0, ty: 0, flip: 0, arc: 0, dim: false };
  }
  see(code) { if (code) { this.count.running += HILO[code[0]]; this.count.seen++; } }
  get trueCount() { const left = this.count.shoe - this.count.seen; return left > 0 ? this.count.running / (left / 52) : 0; }

  say(seat, s, secs = 1.4) {
    if (!this.anim) return;
    for (const o of Object.values(this.seats)) if (Math.abs(o.n - seat.n) === 1) o.bubble = null;   // neighbours' bubbles would overlap
    seat.bubble = { text: String(s).toUpperCase().slice(0, 38), until: this.clock + secs };
  }
  mood(seat, m, secs = 2.2) { if (!this.anim) return; seat.mood = m; seat.moodUntil = this.clock + secs; }
  line(seat, occasion, ev, chance = 45) {
    const pool = seat.lines && seat.lines[occasion];
    if (!pool || !this.anim) return;
    const h = hash(ev.i ?? 0);
    if (h % 100 < chance) this.say(seat, pool[(h >>> 8) % pool.length], 1.8);
  }
  float(s, x, y, color) { if (this.anim) this.floaters.push({ text: s, x, y, color, t0: this.clock, dur: 1.5 }); }
  snd(name) { if (this.anim && this.hooks.sound) this.hooks.sound(name); }

  // ---------- events ----------
  apply(ev, anim) {
    this.anim = anim;
    const dur = this.handle(ev) || 0;
    if (this.hooks.onEvent) this.hooks.onEvent(ev, this);
    return dur;
  }

  handle(ev) {
    const seat = typeof ev.seat === 'number' ? this.seats[ev.seat] : null;
    switch (ev.t) {
      case 'session_start': {
        this.rules = ev.rules; this.ended = false;
        const cast = castSeats(ev.seats);
        this.seats = {}; this.order = ev.seats.map(s => s.seat);
        for (const s of ev.seats) this.seats[s.seat] = { n: s.seat, kind: s.kind, cfg: s, ...cast[s.seat], bankroll: ev.rules.starting_bankroll, hands: [], mood: 'idle', moodUntil: 0, bubble: null, thinking: false, out: false, sat: false, ins: 0 };
        const p = ev.rules.blackjack_payout;
        this.paintBackground(p === 1.5 ? '3 TO 2' : p === 1.2 ? '6 TO 5' : `${p} TO 1`);
        return 0;
      }
      case 'shuffle': {
        this.count = { running: 0, seen: 0, shoe: ev.shoe_size, dealt: 0 };
        if (!this.anim) return 0;
        this.banner = { text: 'SHUFFLE', until: this.clock + 1.5 }; this.snd('shuffle');
        for (let i = 0; i < 9; i++) { const c = { x: DISCARD[0], y: DISCARD[1], arc: 0, lift: 14 }; this.fly.push(c); this.tween(c, { x: SHOE[0], y: SHOE[1], arc: 1 }, .55, 'inOut', i * .1); this.after(i * .1 + .56, () => { this.fly = this.fly.filter(o => o !== c); }); }
        return 1.6;
      }
      case 'round_start': {
        this.round = ev.round; this.clearTable();
        for (const [n, b] of Object.entries(ev.bankrolls)) if (this.seats[n]) this.seats[n].bankroll = b;
        return .25;
      }
      case 'bet': {
        seat.thinking = false; seat.thought = ''; seat.sat = ev.amount === 0;
        if (!ev.amount) { if (this.anim) this.float('SITS OUT', seatPos[seat.n - 1][0], seatPos[seat.n - 1][1] - 44, C.cream); return .12; }
        const [sx, sy] = seatPos[seat.n - 1];
        seat.hands = [{ cards: [], bet: ev.amount, stacks: [{ x: sx, y: sy - 16, list: chipList(ev.amount), amount: ev.amount }], end: null, outcome: null }];
        seat.bankroll -= ev.amount;
        this.layoutHand(seat); this.settle(.4); this.snd('chip');
        return .22;
      }
      case 'burn': {
        ev.cards.forEach(c => { this.see(c); this.count.dealt++; });
        if (this.anim) { this.banner = { text: 'NOBODY BETS', until: this.clock + 1 }; this.snd('card'); }
        return .9;
      }
      case 'deal': {
        const c = this.newCard(ev.card); this.count.dealt++; if (ev.face_up) this.see(ev.card);
        if (ev.to === 'dealer') { this.dealer.cards.push(c); this.layoutDealer(); }
        else { const s = this.seats[ev.to], h = s.hands[ev.hand]; if (!h) return 0; h.cards.push(c); this.layoutHand(s); }
        this.settle(.3);
        c.x = SHOE[0]; c.y = SHOE[1];
        this.tweens = this.tweens.filter(t => t.obj !== c);
        this.tween(c, { x: c.tx, y: c.ty, arc: 1 }, .36, 'out');
        if (ev.face_up) { this.tween(c, { flip: 1 }, .2, 'lin', .3); this.after(.34, () => this.snd('flip')); }
        if (this.anim) { this.dealer.reach = 0; this.tween(this.dealer, { reach: 1 }, .12); this.tween(this.dealer, { reach: 0 }, .2, 'out', .16); }
        this.snd('card');
        return .4;
      }
      case 'insurance': {
        seat.thinking = false; seat.thought = '';
        if (!ev.taken) return .08;
        seat.ins = seat.hands[0].bet / 2; seat.bankroll -= seat.ins;
        this.say(seat, 'INSURANCE.'); this.snd('chip');
        return .7;
      }
      case 'peek': {
        if (this.anim) { this.dealer.peek = 1; this.after(.6, () => { this.dealer.peek = 0; }); this.snd('flip'); }
        return .8;
      }
      case 'decision': {
        seat.thinking = false; seat.thought = ''; const h = seat.hands[ev.hand]; if (!h) return 0;
        this.say(seat, ev.choice + '.', 1.2); this.snd(ev.choice === 'stand' ? 'knock' : ev.choice === 'hit' ? 'tap' : 'chip');
        if (ev.choice === 'double') {
          const [sx, sy] = seatPos[seat.n - 1];
          seat.bankroll -= h.bet; h.stacks.push({ x: sx + 10, y: sy - 16, list: chipList(h.bet), amount: h.bet }); h.bet *= 2;
          this.layoutHand(seat); this.settle(.45); return .75;
        }
        if (ev.choice === 'split') {
          const [sx, sy] = seatPos[seat.n - 1];
          seat.bankroll -= h.bet;
          const a = { cards: [h.cards[0]], bet: h.bet, stacks: h.stacks, end: null, outcome: null };
          const b = { cards: [h.cards[1]], bet: h.bet, stacks: [{ x: sx + 10, y: sy - 16, list: chipList(h.bet), amount: h.bet }], end: null, outcome: null };
          seat.hands.splice(ev.hand, 1, a, b);
          this.layoutHand(seat); this.settle(.45); return .9;
        }
        return .55;
      }
      case 'hand_end': {
        if (ev.seat === 'dealer') {
          this.dealer.tag = ev.reason === 'bust' ? 'BUST' : String(ev.total);
          if (ev.reason === 'bust') { this.snd('dealerbust'); return .7; }
          return .45;
        }
        const h = seat.hands[ev.hand]; if (!h) return 0;
        const bust = ev.reason === 'bust' || ev.total > 21;      // a doubled hand that went over arrives as 'double'
        h.end = bust ? 'bust' : ev.reason;
        if (bust) { h.cards.forEach(c => { c.dim = true; }); this.mood(seat, 'mad', 2.6); this.line(seat, 'bust', ev, 60); this.snd('bust'); return .8; }
        if (ev.reason === 'blackjack') { this.mood(seat, 'joy', 3); this.line(seat, 'blackjack', ev, 80); this.snd('blackjack'); return .9; }
        return ev.reason === '21' ? .35 : .1;
      }
      case 'reveal': {
        const c = this.dealer.cards[1]; if (!c) return 0;
        c.rank = ev.card[0]; c.suit = ev.card[1]; c.code = ev.card; this.see(ev.card);
        this.tween(c, { flip: 1 }, .3, 'lin', .15); this.after(.2, () => this.snd('flip'));
        return .8;
      }
      case 'payout': {
        if (ev.hand === null || ev.hand === undefined) {
          seat.bankroll += seat.ins + ev.delta;
          if (ev.outcome === 'insurance') { this.float('+' + ev.delta + ' INS', betPos[seat.n - 1][0], betPos[seat.n - 1][1] - 16, C.green); this.snd('win'); return .5; }
          return .05;
        }
        const h = seat.hands[ev.hand]; if (!h) return 0;
        h.outcome = ev.outcome; seat.bankroll += h.bet + ev.delta;
        const [sx, sy] = seatPos[seat.n - 1], x = h.stacks[0] ? h.stacks[0].tx : betPos[seat.n - 1][0], y = betPos[seat.n - 1][1] - 14;
        if (ev.delta > 0) {
          this.float('+' + ev.delta, x, y, C.green);
          const paid = { x: RACK[0], y: RACK[1], tx: x + 9, ty: betPos[seat.n - 1][1], list: chipList(ev.delta), amount: ev.delta };
          if (this.anim) { h.stacks.push(paid); this.tween(paid, { x: paid.tx, y: paid.ty }, .3); }
          this.after(.45, () => h.stacks.forEach(s => this.tween(s, { x: sx, y: sy - 14 }, .3, 'inOut')));
          this.after(.8, () => { h.stacks = []; });
          if (seat.mood !== 'joy') this.mood(seat, 'joy', 2.2);
          if (ev.outcome !== 'blackjack') this.line(seat, 'win', ev, 30);
          this.snd('win');
        } else if (ev.delta < 0) {
          this.float(String(ev.delta), x, y, C.red);
          h.stacks.forEach(s => this.tween(s, { x: RACK[0], y: RACK[1] }, .35, 'inOut'));
          this.after(.4, () => { h.stacks = []; });
          if (h.end !== 'bust') { this.mood(seat, 'mad', 2); this.line(seat, 'lose', ev, 30); }
          this.snd('lose');
        } else {
          this.float('PUSH', x, y, C.cream);
          h.stacks.forEach(s => this.tween(s, { x: sx, y: sy - 14 }, .35, 'inOut'));
          this.after(.4, () => { h.stacks = []; });
        }
        return .5;
      }
      case 'round_end': {
        for (const [n, b] of Object.entries(ev.bankrolls)) if (this.seats[n]) this.seats[n].bankroll = b;
        if (this.hooks.ack) this.hooks.ack(ev.round);
        const all = [...this.dealer.cards]; for (const s of Object.values(this.seats)) for (const h of s.hands) all.push(...h.cards);
        if (this.anim && all.length) {
          all.forEach((c, i) => { this.tween(c, { flip: 0 }, .15, 'lin', .9); this.tween(c, { x: DISCARD[0], y: DISCARD[1] }, .4, 'inOut', 1 + i * .015); });
          this.after(1.05, () => this.snd('sweep'));
        }
        this.after(1.75, () => this.clearTable());
        return 1.85;
      }
      case 'seat_out': { seat.out = true; this.say(seat, "I'M OUT.", 2); return .9; }
      case 'talk': { this.say(seat, ev.text, 2.6); return 1.6; }
      case 'asking': {
        for (const a of ev.seats) { const s = this.seats[a.seat]; if (s) { s.thinking = true; s.active = a.kind === 'play' ? a.hand : null; } }
        if (this.hooks.onAsk) this.hooks.onAsk(ev);
        return 0;
      }
      case 'thought_delta': { if (seat && ev.phase === 'thinking') seat.thought = ((seat.thought || '') + ev.text).slice(-80); return 0; }
      case 'session_end': { this.ended = true; return 0; }
      default: return 0;
    }
  }

  clearTable() {
    this.dealer.cards = []; this.dealer.tag = null;
    for (const s of Object.values(this.seats)) { s.hands = []; s.ins = 0; s.sat = false; }
  }

  // ---------- drawing ----------
  seatAt(px, py) {
    let best = null, bd = 30;
    for (const n of this.order) { const [x, y] = seatPos[n - 1], d = Math.hypot(px - x, py - (y - 8)); if (d < bd) { bd = d; best = n; } }
    return best;
  }

  render(now) {
    const f = Math.floor(now * FPS);
    if (f === this.lastFrame) return;
    this.lastFrame = f;
    const g = this.g; g.setTransform(1, 0, 0, 1, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(this.bg, 0, 0);
    g.setTransform(SCALE, 0, 0, SCALE, 0, 0); useContext(g);
    const t = this.clock;

    // chalkboard, shoe gauge, discard pile
    B(80, 40, 25, 17, '#23302b'); R(80, 40, 25, 1, C.brown); R(80, 56, 25, 1, C.brown);
    textC('ROUND', 92.5, 43, '#9fb8ad'); textC(this.round || '-', 92.5, 50, C.white);
    const cnt = this.count, left = cnt.shoe ? 1 - cnt.dealt / cnt.shoe : 0;
    B(258, 70, 3, 14, C.ink); R(258, 70 + Math.round(14 * (1 - left)), 3, Math.round(14 * left), C.cream);
    if (this.rules) R(257, 70 + Math.round(14 * this.rules.penetration), 5, 1, C.yellow);
    if (cnt.dealt > 0) B(47, 69 - Math.min(4, cnt.dealt / 20 | 0), 13, 9 + Math.min(4, cnt.dealt / 20 | 0), C.red);

    // bet spots
    betPos.forEach((p, i) => {
      R(p[0] - 7, p[1] - 3, 14, 7, C.feltD); R(p[0] - 5, p[1] - 4, 10, 9, C.feltD);
      const s = this.seats[i + 1];
      if (s && s.thinking && f % 8 < 4) { R(p[0] - 5, p[1] - 4, 10, 1, C.cream); R(p[0] - 5, p[1] + 4, 10, 1, C.cream); }
    });

    drawDealer(DEALER[0], DEALER[1], f, this.dealer.reach, this.dealer.peek);
    const drawCard = c => card(c.x, c.y - Math.sin(Math.PI * clamp(c.arc)) * 5, c.rank, c.suit, c.flip, c.dim);
    this.dealer.cards.forEach((c, i) => { if (i === 1 && this.dealer.peek) card(c.x, c.y - 3, '', '', 0); else drawCard(c); });
    if (this.dealer.cards.length) {
      const up = this.dealer.cards.filter(c => c.flip >= 1 && c.code), x = this.dealer.cards[0].tx - 16;
      if (this.dealer.tag === 'BUST') tag(x - 2, 78, 'BUST', C.red, C.white);
      else if (up.length >= 2) tag(x, 78, handValue(up.map(c => c.code))[0], C.ink, C.cream);
    }

    // hands and chips
    for (const n of this.order) {
      const s = this.seats[n];
      for (const h of s.hands) {
        h.stacks.forEach(st => chips(st.x, st.y, st.list));
        h.cards.forEach(drawCard);
        const up = h.cards.filter(c => c.flip >= 1);
        if (up.length >= 2 || h.end) {
          const [tot, soft] = handValue(up.map(c => c.code)), y = h.cy - CH / 2 - 10;
          if (h.end === 'bust') tag(h.cx, y, 'BUST', C.red, C.white);
          else if (h.end === 'blackjack') tag(h.cx, y - (t % 1 < .5 ? 1 : 0), 'BLACKJACK', C.yellow, C.ink);
          else if (tot === 21) tag(h.cx, y, '21', C.yellow, C.ink);
          else tag(h.cx, y, (soft && !h.end ? 'S' : '') + tot, C.ink, C.cream);
        }
        if (s.thinking && s.active === s.hands.indexOf(h) && s.hands.length > 1 && f % 8 < 5) R(h.cx - 9, h.cy + CH / 2 + 2, 18, 2, C.yellow);
        if (h.stacks.length && !h.outcome) textC(h.bet, h.stacks.reduce((a, st) => a + st.x, 0) / h.stacks.length + [0, 5, 0, -5, 0][n - 1], betPos[n - 1][1] + 6, C.feltText);
      }
      if (s.ins) { const [bx, by] = betPos[n - 1]; tag(bx, by - 14, 'INS', C.blue, C.white); }
    }
    this.fly.forEach(c => card(c.x, c.y - Math.sin(Math.PI * clamp(c.arc)) * (c.lift || 5), '', '', 0));

    // players, back row first
    const rows = [...this.order].sort((a, b) => seatPos[a - 1][1] - seatPos[b - 1][1]);
    for (const n of rows) {
      const s = this.seats[n], [x, y] = seatPos[n - 1];
      const m = s.thinking ? 'think' : t < s.moodUntil ? s.mood : 'idle';
      if (s.out) { stool(x, y); continue; }
      if (!s.sprite) stool(x, y, (sx, sy) => { B(sx - 13, sy - 20, 26, 13, C.cream); text('YOUR', sx - 7, sy - 19, C.ink); text('SEAT', sx - 7, sy - 13, C.redD); });
      else s.sprite(x, y, f, m);
      if (m === 'think' && s.kind !== 'llm' && s.sprite) { const d = (f >> 2) % 4; for (let i = 0; i < 3; i++) R(x + 12 + i * 4, y - 34 - (d === i ? 1 : 0), 2, 2, C.cream); }
    }
    for (const n of this.order) {
      const s = this.seats[n], [x, y] = seatPos[n - 1];
      plate(x, y + 2, s.name, s.out ? 'BROKE' : money(s.bankroll) + ' ' + (KIND_TAG[s.kind] || ''), this.selected === n, s.out);
    }
    // several seats may think at once: their thoughts take turns, so the clouds never pile up
    const thinkers = this.order.filter(n => this.seats[n].thinking && this.seats[n].thought);
    const showing = thinkers.length ? thinkers[Math.floor(now / 1.6) % thinkers.length] : null;
    for (const n of this.order) {
      const s = this.seats[n], [x, y] = seatPos[n - 1];
      // where a seat's words go: [dx, dy, tail dx], chosen so they do not cover anybody's cards
      const [dx, dy, tail] = [[4, -62, 0], [38, -38, -14], [20, -53, -18], [-38, -38, 14], [-4, -62, 0]][n - 1];
      if (s.thinking && s.thought && n === showing) {
        const words = s.thought.replace(/\s+/g, ' ').trim().toUpperCase().replace(/[^A-Z0-9 .,!?'$+:=()\/%-]/g, '');
        cloud(x + dx, y + dy, words.slice(-17).replace(/^\S*\s/, '') + (f % 6 < 3 ? '.' : ' '), tail);
      } else if (s.bubble && t < s.bubble.until) bubble(x + dx, y + dy, s.bubble.text, tail);
    }
    this.floaters = this.floaters.filter(fl => t < fl.t0 + fl.dur);
    for (const fl of this.floaters) { const k = (t - fl.t0) / fl.dur, w = tw(fl.text) + 4, y = fl.y - Math.round(k * 9); B(Math.round(fl.x - w / 2), y, w, 7, C.ink); textC(fl.text, fl.x, y + 1, fl.color); }
    if (this.banner && t < this.banner.until) { const w = tw(this.banner.text) + 12; B(150 - w / 2, 108, w, 11, C.cream); textC(this.banner.text, 150, 111, C.ink); }
    if (this.ended && this.idle) { B(105, 106, 90, 15, C.ink); R(105, 106, 90, 1, C.amber); textC('TABLE CLOSED', 150, 111, C.amber); }
    vignette();
  }
}
