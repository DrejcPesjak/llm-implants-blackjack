// Synthesised sound: nothing is loaded. Created on the first click (browsers require it); mute is remembered.
let ac = null, master = null, tone = null;
let muted = localStorage.getItem('bj-muted') === '1';

export const isMuted = () => muted;
export function setMuted(m) { muted = m; localStorage.setItem('bj-muted', m ? '1' : '0'); if (master) master.gain.value = m ? 0 : 1; }

export function wake() {
  if (ac) { if (ac.state === 'suspended') ac.resume(); return; }
  const AC = window.AudioContext || window.webkitAudioContext; if (!AC) return;
  ac = new AC(); master = ac.createGain(); master.gain.value = muted ? 0 : 1; master.connect(ac.destination);
  // room tone: low filtered noise that slowly breathes
  const src = ac.createBufferSource(); src.buffer = noiseBuffer(4); src.loop = true;
  const lp = ac.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 260;
  tone = ac.createGain(); tone.gain.value = .05;
  const lfo = ac.createOscillator(), lg = ac.createGain(); lfo.frequency.value = .08; lg.gain.value = .015; lfo.connect(lg); lg.connect(tone.gain); lfo.start();
  src.connect(lp); lp.connect(tone); tone.connect(master); src.start();
}

let nbuf = null;
function noiseBuffer(sec) {
  const b = ac.createBuffer(1, ac.sampleRate * sec, ac.sampleRate), d = b.getChannelData(0);
  let last = 0; for (let i = 0; i < d.length; i++) { const w = Math.random() * 2 - 1; last = (last + .04 * w) / 1.04; d[i] = sec > 1 ? last * 6 : w; }
  return b;
}
function noise(at, dur, freq, q, gain, type = 'bandpass', sweepTo) {
  nbuf = nbuf || noiseBuffer(.5);
  const s = ac.createBufferSource(); s.buffer = nbuf;
  const f = ac.createBiquadFilter(); f.type = type; f.frequency.setValueAtTime(freq, at); f.Q.value = q;
  if (sweepTo) f.frequency.exponentialRampToValueAtTime(sweepTo, at + dur);
  const g = ac.createGain(); g.gain.setValueAtTime(gain, at); g.gain.exponentialRampToValueAtTime(.001, at + dur);
  s.connect(f); f.connect(g); g.connect(master); s.start(at, Math.random() * .3, dur + .02);
}
function blip(at, freq, dur, gain, type = 'sine', slideTo) {
  const o = ac.createOscillator(), g = ac.createGain(); o.type = type; o.frequency.setValueAtTime(freq, at);
  if (slideTo) o.frequency.exponentialRampToValueAtTime(slideTo, at + dur);
  g.gain.setValueAtTime(gain, at); g.gain.exponentialRampToValueAtTime(.001, at + dur);
  o.connect(g); g.connect(master); o.start(at); o.stop(at + dur + .02);
}

const SOUNDS = {
  card: t => noise(t, .11, 3200, 1.2, .22, 'bandpass', 1400),
  flip: t => { noise(t, .035, 2400, 2, .25); blip(t, 900, .03, .05, 'triangle'); },
  chip: t => { blip(t, 2300, .05, .12, 'triangle'); blip(t + .045, 3100, .06, .1, 'triangle'); noise(t, .03, 5000, 3, .08); },
  tap: t => { blip(t, 190, .05, .25, 'sine', 120); blip(t + .11, 190, .05, .2, 'sine', 120); },
  knock: t => { noise(t, .09, 700, 1, .2, 'bandpass', 300); },
  sweep: t => noise(t, .4, 1800, .8, .16, 'bandpass', 600),
  shuffle: t => { for (let i = 0; i < 22; i++) noise(t + i * .028 + (i > 10 ? .35 : 0), .03, 2600 + (i % 3) * 500, 2, .14); noise(t + 1.05, .25, 2200, .7, .15, 'bandpass', 900); },
  win: t => { blip(t, 660, .09, .12, 'square'); blip(t + .09, 990, .14, .12, 'square'); },
  lose: t => { blip(t, 300, .22, .1, 'square', 170); },
  bust: t => { blip(t, 330, .12, .12, 'sawtooth', 220); blip(t + .13, 220, .25, .12, 'sawtooth', 110); },
  dealerbust: t => { [523, 659, 784].forEach((f, i) => blip(t + i * .07, f, .12, .09, 'square')); },
  blackjack: t => { [523, 659, 784, 1047, 1319].forEach((f, i) => blip(t + i * .075, f, .16, .1, 'square')); },
  click: t => blip(t, 1200, .03, .08, 'square'),
};
export function play(name) {
  if (!ac || muted || ac.state !== 'running') return;
  const fn = SOUNDS[name]; if (fn) fn(ac.currentTime + .005);
}
