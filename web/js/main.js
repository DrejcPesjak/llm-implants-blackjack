// Wires the page together: live websocket or replay of a saved log -> table view -> Inspector; controls, setup, the human seat.
import { TableView } from './table.js';
import { Inspector } from './inspector.js';
import * as sound from './sound.js';
import { W, H } from './draw.js';

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const state = { mode: 'live', ws: null, replay: null, ask: null, log: null, dragging: false, serverPaused: false };

const table = new TableView($('table'), {
  sound: sound.play,
  ack: round => { if (state.mode === 'live') send({ type: 'ack', round }); },
  onAsk: ev => { const mine = ev.seats.find(s => s.player === 'human'); if (mine && state.mode === 'live') showHuman(mine); },
  onEvent: ev => {
    insp.onEvent(ev);
    if (state.ask && ev.seat === state.ask.seat && (ev.t === 'bet' || ev.t === 'insurance' || ev.t === 'decision')) hideHuman();
  },
});
const insp = new Inspector($('insp'), table);
window.bj = { table, insp, state, sound };          // handy in the console, and for tests

// ---------- live ----------
function send(msg) { if (state.ws && state.ws.readyState === 1) state.ws.send(JSON.stringify(msg)); }
function connect() {
  if (state.ws) { state.ws.onclose = null; state.ws.close(); }
  const ws = state.ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
  ws.onmessage = m => { if (state.ws === ws && state.mode === 'live') onLive(JSON.parse(m.data)); };
  ws.onclose = () => { if (state.ws === ws && state.mode === 'live') { setMode(); setTimeout(connect, 1500); } };
  ws.onopen = () => setMode();
}
function onLive(ev) {
  if (ev.t === 'hello') {
    hideHuman(); table.reset(); insp.reset(); insp.session = null;
    state.log = ev.log; state.serverPaused = ev.paused;
    for (const e of ev.events) table.apply(e, false);
    table.flush();
    if (ev.events.length) send({ type: 'ack', round: Math.max(0, table.round - 1) });
    if (ev.asking) table.push(ev.asking);
    toast(ev.error);
    if (!ev.running) openSetup();
    setMode(); refreshRuns();
  } else if (ev.t === 'error') toast(ev.text);
  else if (ev.t === 'paused') { state.serverPaused = ev.paused; }
  else table.push(ev);
}
function toast(msg) { $('toast').style.display = msg ? 'block' : 'none'; $('toast').textContent = msg ? 'The table stopped: ' + msg : ''; }

// ---------- replay ----------
async function openReplay(id, round) {
  const res = await fetch(`/api/runs/${encodeURIComponent(id)}/events`);
  if (!res.ok) { toast('cannot load ' + id); return; }
  const events = (await res.text()).split('\n').filter(Boolean).map(l => JSON.parse(l));
  const rounds = []; events.forEach((e, k) => { if (e.t === 'round_start') rounds.push(k); });
  state.mode = 'replay'; state.replay = { id, events, rounds };
  if (state.ws) { state.ws.onclose = null; state.ws.close(); state.ws = null; }
  hideHuman(); toast(null);
  $('scrubRange').max = Math.max(1, rounds.length);
  seek(round || 1); setMode();
}
function seek(round) {
  const { events, rounds } = state.replay;
  round = Math.max(1, Math.min(rounds.length || 1, round));
  const cut = rounds.length ? rounds[round - 1] : events.length;
  table.reset(); insp.reset(); insp.session = null;
  for (let k = 0; k < cut; k++) table.apply(events[k], false);
  table.flush();
  for (let k = cut; k < events.length; k++) { delete events[k]._pondered; table.push(events[k]); }
}
function toLive() { state.mode = 'live'; state.replay = null; table.reset(); insp.reset(); insp.session = null; $('runs').value = ''; connect(); setMode(); }
async function refreshRuns() {
  try {
    const runs = await (await fetch('/api/runs')).json(), sel = $('runs'), cur = sel.value;
    sel.innerHTML = '<option value="">REPLAY...</option>' + runs.map(r => `<option value="${r.id}">${r.id} (${r.seats.map(s => s.kind).join(', ')})</option>`).join('');
    sel.value = cur;
  } catch (e) { /* server gone */ }
}

// ---------- controls ----------
function setMode() {
  const live = state.mode === 'live';
  $('mode').textContent = live ? (state.ws && state.ws.readyState === 1 ? 'LIVE' + (state.log ? ' · ' + state.log : '') : 'CONNECTING...') : 'REPLAY · ' + state.replay.id;
  $('scrub').style.display = live ? 'none' : 'flex';
  $('toLive').style.display = live ? 'none' : '';
  $('play').textContent = table.paused ? 'PLAY' : 'PAUSE';
  $('play').classList.toggle('on', table.paused);
  $('step').disabled = !table.paused;
  $('mute').textContent = sound.isMuted() ? 'SOUND OFF' : 'SOUND ON';
  document.querySelectorAll('[data-speed]').forEach(b => b.classList.toggle('on', (b.dataset.speed === 'max' ? Infinity : +b.dataset.speed) === table.speed));
}
function setPaused(p) { table.paused = p; if (state.mode === 'live') send({ type: 'control', action: p ? 'pause' : 'resume' }); setMode(); }
$('play').onclick = () => setPaused(!table.paused);
$('step').onclick = () => table.step();
$('mute').onclick = () => { sound.setMuted(!sound.isMuted()); setMode(); };
document.querySelectorAll('[data-speed]').forEach(b => b.onclick = () => { table.speed = b.dataset.speed === 'max' ? Infinity : +b.dataset.speed; setMode(); });
$('runs').onchange = e => { if (e.target.value) openReplay(e.target.value); else if (state.mode === 'replay') toLive(); };
$('toLive').onclick = toLive;
$('scrubRange').oninput = e => { state.dragging = true; $('scrubLabel').textContent = `round ${e.target.value} / ${e.target.max}`; };
$('scrubRange').onchange = e => { state.dragging = false; seek(+e.target.value); };
$('table').onclick = e => {
  const r = e.target.getBoundingClientRect(), n = table.seatAt((e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * H);
  insp.select(n === insp.seat ? null : n);
};
document.addEventListener('pointerdown', () => sound.wake(), { capture: true });
document.addEventListener('keydown', e => {
  if (e.target.matches('input, select, textarea') || $('setup').style.display === 'flex') return;
  sound.wake();
  if (state.ask) { const b = [...$('human').querySelectorAll('button')].find(b => b.dataset.key === e.key.toLowerCase()); if (b) { b.click(); e.preventDefault(); return; } }
  if (e.key === ' ') { setPaused(!table.paused); e.preventDefault(); }
  else if (e.key === '.') table.step();
  else if (e.key === 'm') $('mute').click();
});

// ---------- the human seat ----------
const KEYS = { hit: 'h', stand: 's', double: 'd', split: 'p', yes: 'y', no: 'n' };
function showHuman(ask) {
  state.ask = ask; const el = $('human');
  const label = ask.kind === 'bet' ? 'YOUR BET' : ask.kind === 'insurance' ? 'INSURANCE?' : 'YOUR MOVE';
  el.innerHTML = `<span>${label}</span>` + ask.legal.map((c, i) => {
    const key = ask.kind === 'bet' ? String(i + 1) : KEYS[c] || '';
    const text = ask.kind === 'bet' ? (c === '0' ? 'sit out' : '$' + c) : c;
    return `<button data-choice="${c}" data-key="${key}">${text}<small>${key.toUpperCase()}</small></button>`;
  }).join('');
  el.style.display = 'flex';
  el.querySelectorAll('button').forEach(b => b.onclick = () => { sound.play('click'); send({ type: 'decision', seat: ask.seat, choice: b.dataset.choice }); hideHuman(); });
}
function hideHuman() { state.ask = null; $('human').style.display = 'none'; }

// ---------- setup screen ----------
let setupData = null;
const PERSONA = { llm: ['Quentin', 'Rusty', 'Ada'], basic: ['Granny Wren', 'Big Sal'], random: ['Dice Moreno'], counter: ['The Professor'], human: ['You'] };
async function openSetup() {
  setupData = await (await fetch('/api/config')).json();
  $('preset').innerHTML = '<option value="">the current table</option>' + Object.keys(setupData.presets).map(k => `<option>${k}</option>`).join('');
  fillSetup(setupData.config);
  $('setupMsg').textContent = ''; $('setup').style.display = 'flex';
}
function fillSetup(cfg) {
  const r = { ...setupData.rules_defaults, ...(cfg.rules || {}) };
  $('r_decks').value = r.decks; $('r_pen').value = Math.round(r.penetration * 100); $('r_pay').value = String(r.blackjack_payout);
  $('r_h17').checked = r.dealer_hits_soft_17; $('r_ladder').value = r.bet_ladder.join(', '); $('r_sit').checked = r.allow_sit_out;
  $('r_bank').value = r.starting_bankroll; $('r_seed').value = cfg.seed ?? 1; $('m_think').value = (cfg.model || {}).max_think ?? 512;
  const kinds = ['empty', ...setupData.kinds];
  $('seats').innerHTML = [1, 2, 3, 4, 5].map(n => {
    const s = (cfg.seat || []).find(x => x.seat === n) || { kind: 'empty' };
    return `<div class="seatbox" data-seat="${n}"><b>SEAT ${n}</b>
      <select class="kind">${kinds.map(k => `<option ${k === s.kind ? 'selected' : ''}>${k}</option>`).join('')}</select>
      <input type="text" class="name" value="${(s.persona || '').replace(/"/g, '')}" placeholder="name">
      <div class="llm">
        <select class="cond"><option value="plain">plain prompt</option><option value="coached" ${s.condition === 'coached' ? 'selected' : ''}>coached (Hi-Lo explained)</option></select>
        <select class="span"><option value="round">round-span context</option><option value="shoe" ${s.context_span === 'shoe' ? 'selected' : ''}>shoe-span context</option></select>
        <label><input type="checkbox" class="think" ${s.thinking === false ? '' : 'checked'}> thinking</label>
        <label><input type="checkbox" class="talk" ${s.talk ? 'checked' : ''}> table talk</label>
      </div></div>`;
  }).join('');
  document.querySelectorAll('.seatbox').forEach(box => {
    const kind = box.querySelector('.kind'), name = box.querySelector('.name');
    const sync = (rename) => {
      box.classList.toggle('is-llm', kind.value === 'llm'); box.classList.toggle('is-empty', kind.value === 'empty');
      if (rename) { const taken = [...document.querySelectorAll('.seatbox .name')].filter(x => x !== name).map(x => x.value); const pool = PERSONA[kind.value] || []; name.value = pool.find(p => !taken.includes(p)) || pool[0] || ''; }
    };
    kind.onchange = () => sync(true); sync(false);
  });
}
function readSetup() {
  const base = setupData.presets[$('preset').value] || setupData.config;
  const seat = [];
  document.querySelectorAll('.seatbox').forEach(box => {
    const kind = box.querySelector('.kind').value; if (kind === 'empty') return;
    const n = +box.dataset.seat, old = (base.seat || []).find(x => x.seat === n && x.kind === kind) || {};
    const s = { ...old, seat: n, kind }; const name = box.querySelector('.name').value.trim(); if (name) s.persona = name; else delete s.persona;
    if (kind === 'llm') Object.assign(s, { condition: box.querySelector('.cond').value, context_span: box.querySelector('.span').value, thinking: box.querySelector('.think').checked, talk: box.querySelector('.talk').checked });
    seat.push(s);
  });
  const ladder = $('r_ladder').value.split(/[^0-9]+/).filter(Boolean).map(Number);
  return { ...base, name: base.name || 'table', seed: +$('r_seed').value || 0, rounds: 0,
    model: { ...(base.model || {}), max_think: +$('m_think').value },
    rules: { ...(base.rules || {}), decks: +$('r_decks').value, penetration: +$('r_pen').value / 100, blackjack_payout: +$('r_pay').value, dealer_hits_soft_17: $('r_h17').checked, bet_ladder: ladder, allow_sit_out: $('r_sit').checked, starting_bankroll: +$('r_bank').value },
    seat };
}
$('openSetup').onclick = openSetup;
$('cancel').onclick = () => { $('setup').style.display = 'none'; };
$('preset').onchange = e => fillSetup(setupData.presets[e.target.value] || setupData.config);
$('go').onclick = async () => {
  const cfg = readSetup();
  if (!cfg.seat.length) { $('setupMsg').textContent = 'Seat at least one player.'; return; }
  if (!cfg.rules.bet_ladder.length) { $('setupMsg').textContent = 'Give at least one bet size.'; return; }
  $('setupMsg').textContent = 'starting...';
  if (state.mode !== 'live') toLive();
  const res = await fetch('/api/session', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg) });
  if (!res.ok) { $('setupMsg').textContent = (await res.json()).detail || 'could not start'; return; }
  table.paused = false; $('setup').style.display = 'none'; setMode();
};

// ---------- main loop ----------
let last = performance.now();
function frame(now) {
  const dt = Math.min(.1, (now - last) / 1000); last = now;
  table.tick(dt);
  table.render(now / 1000);
  insp.render();
  if (state.mode === 'replay' && !state.dragging) {
    const n = state.replay.rounds.length, r = Math.max(1, table.round);
    $('scrubRange').value = r; $('scrubLabel').textContent = `round ${r} / ${n}`;
  }
  requestAnimationFrame(frame);
}

if (params.get('speed')) table.speed = params.get('speed') === 'max' ? Infinity : +params.get('speed');
if (params.get('seat')) insp.select(+params.get('seat'));
if (params.get('run')) openReplay(params.get('run'), +params.get('round') || 1).then(refreshRuns); else connect();
setMode();
requestAnimationFrame(frame);
