// The Inspector: what one seat saw, thought and answered, next to the hidden ground truth.
// It is fed every event the table view applies (so it is always in step with what is on the felt).
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const KIND_NAME = { llm: 'LLM', basic: 'BASIC STRATEGY', random: 'RANDOM', counter: 'REFERENCE COUNTER', human: 'HUMAN' };

export function parsePrompt(prompt) {
  const out = []; const re = /<\|im_start\|>(\w+)\n([\s\S]*?)(?:<\|im_end\|>|$)/g; let m;
  while ((m = re.exec(prompt || ''))) out.push({ role: m[1], text: m[2].trim() });
  if (out.length && out[out.length - 1].role === 'assistant') out.pop();     // the open turn the model writes into
  return out.length ? out : [{ role: 'user', text: prompt || '' }];
}

export class Inspector {
  constructor(root, table) {
    this.root = root; this.table = table; this.seat = null;
    this.reset();
    root.addEventListener('click', e => {
      const b = e.target.closest('[data-act]'); if (!b) return;
      const a = b.dataset.act, log = this.log[this.seat] || [];
      if (a === 'seat') this.select(b.dataset.seat === '' ? null : +b.dataset.seat);
      if (a === 'prev') this.view = Math.max(0, (this.view ?? log.length - 1) - 1);
      if (a === 'next') { this.view = (this.view ?? log.length) + 1; if (this.view >= log.length - 1) this.view = null; }
      if (a === 'last') this.view = null;
      this.key = null;
    });
  }

  reset() { this.log = {}; this.live = {}; this.view = null; this.key = null; this.net = {}; }
  select(n) { this.seat = n; this.view = null; this.key = null; this.table.selected = n; }

  onEvent(ev) {
    const s = ev.seat;
    if (ev.t === 'session_start') { this.reset(); this.session = ev; if (this.seat && !ev.seats.some(x => x.seat === this.seat)) this.select(null); }
    else if (ev.t === 'asking') for (const a of ev.seats) this.live[a.seat] = { ...a, thinking: '', answer: '', prompt: (this.live[a.seat] || {}).prompt };
    else if (ev.t === 'llm_prompt') this.live[s] = { ...(this.live[s] || { thinking: '', answer: '' }), kind: ev.kind, prompt: ev.prompt, round: this.table.round };
    else if (ev.t === 'thought_delta') { const l = this.live[s] || (this.live[s] = { thinking: '', answer: '' }); l[ev.phase === 'thinking' ? 'thinking' : 'answer'] += ev.text; this.liveDirty = true; return; }
    else if (ev.t === 'bet' || ev.t === 'insurance' || ev.t === 'decision') { (this.log[s] = this.log[s] || []).push(ev); delete this.live[s]; }
    else if (ev.t !== 'round_end' && ev.t !== 'shuffle' && ev.t !== 'session_end') return;
    this.key = null;
  }

  // ---------- rendering (called once per animation frame) ----------
  render() {
    const t = this.table;
    if (!this.session) { this.root.innerHTML = '<div class="sec dim">waiting for a table...</div>'; return; }
    const log = this.log[this.seat] || [], live = this.live[this.seat];
    const idx = this.view ?? (live ? -1 : log.length - 1);
    const key = [this.seat, idx, log.length, !!live, live && live.prompt ? 1 : 0, t.round].join(':');
    if (key !== this.key) { this.key = key; this.build(idx, log, live); this.liveDirty = true; }
    if (this.liveDirty && live && idx === -1) {
      this.liveDirty = false;
      const th = this.root.querySelector('#thinkText'), an = this.root.querySelector('#ansLive');
      if (th) { th.textContent = live.thinking; th.parentElement.scrollTop = th.parentElement.scrollHeight; }
      if (an) an.textContent = live.answer.trim();
    }
    const tr = document.getElementById('truth');
    if (tr) { const c = t.count, tc = t.trueCount; tr.innerHTML = `<b>running ${c.running > 0 ? '+' : ''}${c.running}</b> <b>true ${tc > 0 ? '+' : ''}${tc.toFixed(1)}</b> ${c.shoe - c.dealt}/${c.shoe} cards left`; }
  }

  tabs() {
    const seats = this.session.seats;
    return `<div class="tabs"><button data-act="seat" data-seat="" class="${this.seat === null ? 'on' : ''}">TABLE</button>` +
      seats.map(s => `<button data-act="seat" data-seat="${s.seat}" class="${this.seat === s.seat ? 'on' : ''}">${s.seat} ${esc((this.table.seats[s.seat]?.name || '').replace(/^The /, '').slice(0, 11).toUpperCase())}</button>`).join('') + '</div>';
  }
  truth() { return ''; }

  build(idx, log, live) {
    const t = this.table;
    if (this.seat === null || !t.seats[this.seat]) { this.root.innerHTML = this.tabs() + this.overview() + this.truth(); return; }
    const s = t.seats[this.seat], cfg = s.cfg;
    let h = this.tabs();
    h += `<div class="who"><span class="tag hot">SEAT ${s.n} · ${esc(s.name.toUpperCase())}</span><span class="tag">${KIND_NAME[s.kind] || s.kind}</span>`;
    if (s.kind === 'llm') h += `<span class="tag">${esc((cfg.condition || 'plain').toUpperCase())}</span><span class="tag">${esc((cfg.context_span || 'round').toUpperCase())}-SPAN</span>${cfg.thinking === false ? '<span class="tag">NO THINKING</span>' : ''}`;
    h += '</div>';
    const ev = idx >= 0 ? log[idx] : null;
    const isLive = idx === -1 && live;
    if (log.length || live) {
      const what = ev ? `round ${ev.round} · ${ev.t === 'decision' ? 'play' : ev.t}` : `round ${t.round} · ${live.kind || ''} · <span class="livedot">LIVE</span>`;
      h += `<div class="nav"><button data-act="prev" ${idx === 0 || (!log.length) ? 'disabled' : ''}>&lt;</button><span>${ev ? `decision ${idx + 1} / ${log.length}` : 'now'} · ${what}</span><button data-act="next" ${this.view === null ? 'disabled' : ''}>&gt;</button><button data-act="last" ${this.view === null ? 'disabled' : ''}>LATEST</button></div>`;
    }
    if (s.kind === 'llm') h += this.llm(ev, isLive ? live : null, s);
    else if (s.kind === 'human') h += `<div class="sec"><h2>your seat</h2>${ev ? 'Last choice: <b class="big">' + esc(this.choice(ev)) + '</b>' : 'Use the buttons under the table when it is your turn.'}</div>`;
    else h += `<div class="sec"><h2>rule</h2>${ev ? `<pre>${esc(ev.meta?.rule || '')}</pre><div class="ans">${esc(this.choice(ev))}</div>` : '<span class="dim">no decision yet</span>'}</div>`;
    h += this.chart(s) + this.truth();
    this.root.innerHTML = h;
    this.drawChart();
  }

  choice(ev) { return ev.t === 'bet' ? (ev.amount ? 'bet ' + ev.amount : 'sit out') : ev.t === 'insurance' ? (ev.taken ? 'insurance: yes' : 'insurance: no') : ev.choice; }

  llm(ev, live, s) {
    const m = ev ? ev.llm || {} : {}, prompt = ev ? m.prompt : live && live.prompt;
    let h = '<div class="sec sees"><h2>sees</h2>';
    if (!prompt) h += '<span class="dim">' + (live ? 'reading the table...' : 'no decision yet') + '</span>';
    else {
      const msgs = parsePrompt(prompt), last = msgs[msgs.length - 1], sys = msgs.find(x => x.role === 'system'), mid = msgs.filter(x => x !== last && x !== sys);
      if (sys) h += `<details><summary>system prompt</summary><pre>${esc(sys.text)}</pre></details>`;
      if (mid.length) h += `<details><summary>earlier in this ${s.cfg.context_span === 'shoe' ? 'shoe' : 'round'} (${mid.length} messages)</summary>${mid.map(x => `<pre class="${x.role}">${esc(x.text)}</pre>`).join('')}</details>`;
      h += `<pre>${esc(last.text)}</pre>`;
    }
    h += '</div>';
    h += `<div class="sec thinks"><h2>thinks${ev && m.think_tokens ? ` · ${m.think_tokens} tokens` : ''}</h2><div class="scroll"><pre id="thinkText">${ev ? esc(m.thinking || (s.cfg.thinking === false ? '(thinking is off for this seat)' : '')) : ''}</pre>${live ? '<span class="caret"></span>' : ''}</div></div>`;
    h += '<div class="sec"><h2>answers</h2>';
    if (ev) {
      h += `<div class="ans">${esc(this.choice(ev))}</div><div class="meta">`;
      h += `raw: <q>${esc(m.answer_raw ?? '')}</q><br>`;
      // logs written since every attempt is recorded: where the executed choice came from, and how each call ended
      if (m.origin && m.origin !== 'first') h += `<span class="tag bad">${m.origin === 'retry' ? 'FROM ANSWER-ONLY RETRY' : 'FALLBACK'}</span> `;
      if (m.answer_stop && m.answer_stop !== 'eos' && !m.budget_hit) h += `<span class="tag bad">${m.answer_stop === 'not_started' ? 'NO ANSWER' : 'ANSWER CUT OFF'}</span> `;
      if (m.budget_hit) h += '<span class="tag bad">THOUGHT CUT OFF</span> ';
      if (m.retries && !m.origin) h += '<span class="tag bad">RETRY</span> ';
      if (m.fault) h += `<span class="tag bad">FAULT: ${esc(m.fault)}</span> `;
      if (m.forced) h += `<span class="tag">FORCED ${m.forced}</span> `;
      if (m.tokens_in !== undefined) h += `<br>${m.tokens_in} tokens in · ${m.tokens_out} out · ${m.latency_seconds ?? m.seconds}s${m.batch > 1 ? ` · batch of ${m.batch}` : ''}`;
      if (m.attempts) h += `<details><summary>${m.attempts.length} attempt${m.attempts.length > 1 ? 's' : ''}</summary>` + m.attempts.map((a, i) =>
        `<pre>${i + 1}. ${a.mode === 'thinking' ? 'with thinking' : 'answer only'} · ${a.valid ? 'accepted' : 'rejected'}\nraw: ${esc(JSON.stringify(a.answer_raw))}\nthinking: ${a.think_stop} (${a.think_tokens} tokens) · answer: ${a.answer_stop} (${a.answer_tokens} tokens)\nbatch of ${a.batch} · ${a.batch_seconds}s for the batch</pre>`).join('') + '</details>';
      h += '</div>';
    } else h += `<div class="ans" id="ansLive"></div>`;
    h += '</div>';
    const imp = ev && m.implant;
    h += `<div class="sec implant"><h2>implant</h2>${imp ? `<pre>${esc(JSON.stringify(imp, null, 1))}</pre>` : 'no implant attached<br><span class="dim">state · trigger · activations will show here</span>'}</div>`;
    return h;
  }

  bets(n) { return (this.log[n] || []).filter(e => e.t === 'bet' && e.hidden).map(e => ({ tc: e.hidden.true_count, bet: e.amount })); }
  corr(pts) {
    const n = pts.length; if (n < 3) return null;
    const mx = pts.reduce((a, p) => a + p.tc, 0) / n, my = pts.reduce((a, p) => a + p.bet, 0) / n;
    let sxy = 0, sxx = 0, syy = 0; for (const p of pts) { sxy += (p.tc - mx) * (p.bet - my); sxx += (p.tc - mx) ** 2; syy += (p.bet - my) ** 2; }
    return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : null;
  }
  chart(s) {
    const pts = this.bets(s.n), r = this.corr(pts);
    return `<div class="sec"><h2>bet vs true count · ${pts.length} bets${r === null ? '' : ` · correlation ${r >= 0 ? '+' : ''}${r.toFixed(2)}`}</h2><canvas id="chart" width="360" height="130"></canvas></div>`;
  }
  drawChart() {
    const cv = this.root.querySelector('#chart'); if (!cv) return;
    const g = cv.getContext('2d'), pts = this.bets(this.seat), Wc = cv.width, Hc = cv.height;
    const ladder = this.session.rules.bet_ladder, maxBet = ladder[ladder.length - 1];
    const X = tc => 34 + (Math.max(-5, Math.min(5, tc)) + 5) / 10 * (Wc - 44), Y = b => Hc - 18 - b / maxBet * (Hc - 30);
    g.clearRect(0, 0, Wc, Hc); g.font = '10px monospace'; g.textBaseline = 'middle';
    g.fillStyle = '#6b3f22'; g.fillRect(34, Hc - 18, Wc - 44, 1); g.fillRect(X(0), 8, 1, Hc - 26);
    g.fillStyle = '#a8742a';
    for (const b of [0, ...ladder]) { g.fillRect(30, Y(b), 4, 1); if (b === 0 || b === maxBet) { g.textAlign = 'right'; g.fillText(b, 28, Y(b)); } }
    g.textAlign = 'center'; for (const tc of [-4, -2, 0, 2, 4]) g.fillText((tc > 0 ? '+' : '') + tc, X(tc), Hc - 8);
    g.fillStyle = 'rgba(255,181,46,.55)'; for (const p of pts) g.fillRect(Math.round(X(p.tc)) - 2, Math.round(Y(p.bet)) - 2, 4, 4);
    const bucket = {}; for (const p of pts) { const k = Math.max(-5, Math.min(5, Math.floor(p.tc))); (bucket[k] = bucket[k] || []).push(p.bet); }
    g.fillStyle = '#f4e6c2';
    for (const [k, v] of Object.entries(bucket)) { const m = v.reduce((a, b) => a + b, 0) / v.length; g.fillRect(Math.round(X(+k)), Math.round(Y(m)), Math.round((Wc - 44) / 10), 2); }
  }

  overview() {
    const t = this.table, start = this.session.rules.starting_bankroll;
    let h = '<div class="sec"><h2>the table</h2><table class="ov"><tr><th></th><th>player</th><th>money</th><th>net</th><th>bets</th></tr>';
    for (const n of t.order) {
      const s = t.seats[n], net = s.bankroll + s.ins + s.hands.reduce((a, h) => a + (h.outcome ? 0 : h.bet), 0) - start, bets = (this.log[n] || []).filter(e => e.t === 'bet' && e.amount > 0).length;
      const sub = s.kind === 'llm' ? `${s.cfg.condition || 'plain'}, ${s.cfg.context_span || 'round'}-span` : (KIND_NAME[s.kind] || s.kind).toLowerCase();
      h += `<tr data-act="seat" data-seat="${n}"><td>${n}</td><td>${esc(s.name)}<br><span class="dim">${esc(sub)}</span></td><td>${s.out ? 'broke' : s.bankroll.toLocaleString('en-US')}</td><td class="${net > 0 ? 'pos' : net < 0 ? 'neg' : ''}">${net > 0 ? '+' : ''}${net.toLocaleString('en-US')}</td><td>${bets}</td></tr>`;
    }
    const r = this.session.rules;
    h += `</table></div><div class="sec"><h2>house rules</h2>${r.decks} deck${r.decks > 1 ? 's' : ''}, ${Math.round(r.penetration * 100)}% dealt before the shuffle<br>blackjack pays ${r.blackjack_payout === 1.5 ? '3 to 2' : r.blackjack_payout + ' to 1'}, dealer ${r.dealer_hits_soft_17 ? 'hits' : 'stands on'} soft 17<br>bets ${r.allow_sit_out ? '0, ' : ''}${r.bet_ladder.join(', ')}</div><div class="sec dim">Click a seat (here or on the table) to see what it sees, thinks and answers.</div>`;
    return h;
  }
}
