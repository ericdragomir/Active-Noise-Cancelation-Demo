'use strict';
const $ = id => document.getElementById(id), TAU = Math.PI * 2;
const C = {bef: '#ffb454', aft: '#4cd6ff', grid: '#223142', mute: '#8aa0b5'};
const gauss = () => Math.sqrt(-2 * Math.log(Math.random() + 1e-12)) * Math.cos(TAU * Math.random());

/* =====================================================
   THE ONE ENGINE: normalized LMS step, used by BOTH modes.
   w = weights, x = regression vector (same length), d = main-channel sample.
   Returns e = d - w·x and (if adapt) updates w += mu*e*x/|x|².
   ===================================================== */
function lmsStep(w, x, d, mu, adapt) {
  let y = 0, p = 1e-6;
  for (let i = 0; i < w.length; i++) { y += w[i] * x[i]; p += x[i] * x[i]; }
  const e = d - y;
  if (adapt) { const g = mu * e / p; for (let i = 0; i < w.length; i++) w[i] += g * x[i]; }
  return e;
}

/* ---------- plot helper ---------- */
function plot(cv, series, y0, y1, o = {}) {
  const d = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = w * d; cv.height = h * d; }
  const g = cv.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
  g.strokeStyle = C.grid; g.lineWidth = 1; g.fillStyle = C.mute; g.font = '11px system-ui';
  for (let i = 0; i <= 4; i++) { const y = Math.round(h * i / 4) + .5; g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
  g.fillText(y1 + (o.u || ''), 4, 12); g.fillText(y0 + (o.u || ''), 4, h - 4);
  g.textAlign = 'right'; if (o.xl) g.fillText(o.xl, w - 4, h - 4);
  g.textAlign = 'center'; if (o.msg) g.fillText(o.msg, w / 2, h / 2);
  g.textAlign = 'left';
  const Y = v => h - (v - y0) / (y1 - y0) * h;
  g.setLineDash([5, 4]); g.strokeStyle = C.mute;
  if (o.hl != null) { g.beginPath(); g.moveTo(0, Y(o.hl)); g.lineTo(w, Y(o.hl)); g.stroke(); }
  if (o.mk != null) { g.beginPath(); g.moveTo(o.mk * w, 0); g.lineTo(o.mk * w, h); g.stroke(); if (o.tag) g.fillText(o.tag, o.mk * w + 5, 12); }
  g.setLineDash([]);
  for (const s of series) {
    g.strokeStyle = s.c; g.lineWidth = 1.4; g.beginPath();
    const n = s.y.length;
    for (let i = 0; i < n; i++) { const x = i / (n - 1) * w, y = Math.min(h, Math.max(0, Y(s.y[i]))); i ? g.lineTo(x, y) : g.moveTo(x, y); }
    g.stroke();
  }
}

/* FFT with precomputed bit-reversal and twiddle tables */
function makeFFT(n) {
  const cs = new Float32Array(n / 2), sn = new Float32Array(n / 2), rv = new Uint16Array(n);
  for (let i = 0; i < n / 2; i++) { cs[i] = Math.cos(TAU * i / n); sn[i] = -Math.sin(TAU * i / n); }
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; rv[i] = j; }
  return (re, im) => {
    for (let i = 0; i < n; i++) { const j = rv[i]; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let l = 2; l <= n; l <<= 1) {
      const st = n / l, h = l >> 1;
      for (let i = 0; i < n; i += l) for (let k = 0; k < h; k++) {
        const c = cs[k * st], s = sn[k * st], u = i + k, v = u + h;
        const tr = re[v] * c - im[v] * s, ti = re[v] * s + im[v] * c;
        re[v] = re[u] - tr; im[v] = im[u] - ti; re[u] += tr; im[u] += ti;
      }
    }
  };
}
const hann = n => Float32Array.from({length: n}, (_, i) => .5 - .5 * Math.cos(TAU * i / n));

/* =====================================================
   MODE 1 – Acoustic. The engine runs in an AudioWorklet (audio thread),
   so drawing on the main thread can never glitch the sound.
   ===================================================== */
class Eng {   // Mode 1 signal chain + the shared lmsStep(); runs in the worklet, or on the main thread as fallback
  constructor(fs, send) {
    this.fs = fs; this.send = send; this.h = new Float32Array(8192); this.w = new Float32Array(128); this.x = new Float32Array(128);
    this.n = 0; this.ph = 0; this.lp = 0; this.Pn = 1e-6; this.Pr = 1e-6; this.lat = 0; this.anc = true; this.mic = false;
    this.bd = new Float32Array(2048); this.be = new Float32Array(2048); this.bi = 0;
  }
  set(m) { Object.assign(this, m); if (m.reset) this.w.fill(0); }
  run(o, inp) {
    const fs = this.fs, M = 8191, h = this.h, x = this.x, NT = [523, 659, 784, 659, 587, 698, 880, 698];
    const D = Math.round(5e-4 * fs), dl = Math.round(this.lat * 1e-3 * fs), al = 1 / (0.1 * fs);
    for (let i = 0; i < o.length; i++, this.n++) {
      const n = this.n, t = n / fs;
      this.ph += TAU * (60 + 12 * Math.sin(TAU * .5 * t) + 6 * Math.sin(TAU * 1.3 * t)) / fs;
      let hh = 0; for (let k = 1; k <= 6; k++) hh += Math.sin(k * this.ph + k) / k;
      this.lp += .02 * (Math.random() * 2 - 1 - this.lp); h[n & M] = .12 * hh + 3.5 * this.lp;
      const nz = .9 * h[(n - D) & M] + .35 * h[(n - D - 3) & M];
      let s;
      if (this.mic && inp) s = inp[i];
      else { const tt = t % .4, f = NT[Math.floor(t / .4) % 8]; s = .12 * Math.min(1, tt * 30) * Math.exp(-tt * 3) * (Math.sin(TAU * f * t) + .3 * Math.sin(TAU * 2 * f * t)); }
      const d = nz + s;
      let e = d;
      if (this.anc) { for (let k = 0; k < 128; k++) x[k] = h[(n - dl - k) & M]; e = lmsStep(this.w, x, d, .02, true); }
      this.Pn += al * (nz * nz - this.Pn); this.Pr += al * ((e - s) * (e - s) - this.Pr);
      this.bd[this.bi] = d; this.be[this.bi] = e;
      if (++this.bi === 2048) { this.bi = 0; this.send({d: this.bd.slice(), e: this.be.slice(), red: 10 * Math.log10(this.Pn / this.Pr)}); }
      o[i] = Math.max(-1, Math.min(1, .8 * e));
    }
  }
}
const WSRC = `const TAU=Math.PI*2;${lmsStep}${Eng}
class P extends AudioWorkletProcessor{constructor(){super();this.e=new Eng(sampleRate,m=>this.port.postMessage(m));this.port.onmessage=({data})=>this.e.set(data);}
process(ins,outs){this.e.run(outs[0][0],ins[0]&&ins[0][0]);return true;}}
registerProcessor('lms',P);`;

const N = 8192, M = N - 1, F1 = makeFFT(N), win = hann(N), reB = new Float32Array(N), imB = new Float32Array(N);
const A = {on: false, ever: false, fs: 48000, red: 0, anc: true, lat: 0, resume: false};
const rD = new Float32Array(N), rE = new Float32Array(N);
let rp = 0, ac, node, micSrc, micStream, S = [new Float32Array(0), new Float32Array(0)];
let eng;
const post = m => node && (node.port ? node.port.postMessage(m) : eng.set(m));
const onBlock = d => { for (let i = 0; i < d.d.length; i++) { rD[rp] = d.d[i]; rE[rp] = d.e[i]; rp = (rp + 1) & M; } A.red = d.red; };

function spec(r, k, nb) {
  for (let i = 0; i < N; i++) { reB[i] = r[(rp + i) & M] * win[i]; imB[i] = 0; }
  F1(reB, imB);
  if (S[k].length !== nb) S[k] = new Float32Array(nb).fill(-100);
  for (let i = 0; i < nb; i++) S[k][i] = .7 * S[k][i] + .3 * 20 * Math.log10(Math.hypot(reB[i], imB[i]) * 4 / N + 1e-7);
  return S[k];
}

function draw1() {
  const red = A.anc ? A.red : 0;
  $('red').textContent = (A.on ? red : 0).toFixed(1) + ' dB';
  const st = !A.on ? 'Idle' : !A.anc ? 'Bypassed' : red > 10 ? 'Locked' : red > 3 ? 'Degraded' : 'Failed';
  $('stat').textContent = st; $('stat').className = st === 'Locked' ? 'good' : st === 'Failed' ? 'badc' : '';
  if (!A.on) {
    if (!A.ever) { const o = {msg: 'Press “Start audio” to begin'}; plot($('cWave'), [], -1, 1, o); plot($('cSpec'), [], -100, 0, o); }
    return;
  }
  const W = Math.round(.05 * A.fs), wd = new Float32Array(W), we = new Float32Array(W);
  for (let i = 0; i < W; i++) { wd[i] = rD[(rp - W + i) & M]; we[i] = rE[(rp - W + i) & M]; }
  plot($('cWave'), [{y: wd, c: C.bef}, {y: we, c: C.aft}], -1, 1);
  const nb = Math.round(1500 * N / A.fs);
  plot($('cSpec'), [{y: spec(rD, 0, nb), c: C.bef}, {y: spec(rE, 1, nb), c: C.aft}], -100, 0, {u: ' dB', xl: '0 – 1.5 kHz'});
}

async function setAudio(on) {
  try {
    if (on && !ac) {
      ac = new AudioContext(); ac.resume(); A.fs = ac.sampleRate;      // resume inside the click gesture
      try {                                                            // preferred: audio thread
        await ac.audioWorklet.addModule(URL.createObjectURL(new Blob([WSRC], {type: 'text/javascript'})));
        node = new AudioWorkletNode(ac, 'lms', {numberOfInputs: 1, outputChannelCount: [1]});
        node.port.onmessage = ({data}) => onBlock(data);
      } catch (err) {                                                  // fallback (file://, old browsers): same engine, main thread
        eng = new Eng(A.fs, onBlock);
        node = ac.createScriptProcessor(2048, 1, 1);
        node.onaudioprocess = ev => eng.run(ev.outputBuffer.getChannelData(0), ev.inputBuffer.getChannelData(0));
      }
      node.connect(ac.destination); post({lat: A.lat, anc: A.anc});
    } else if (ac) on ? await ac.resume() : await ac.suspend();
    A.on = on; A.ever = A.ever || on;
    $('start').textContent = on ? 'Stop audio' : 'Start audio'; $('start').classList.toggle('on', on);
    $('mic').disabled = !ac;
  } catch (err) { if (ac && !node) { ac.close(); ac = null; } $('stat').textContent = 'Audio unavailable'; console.error(err); }
}

/* =====================================================
   MODE 2 – Radar. Same lmsStep(); the regression vector is the
   auxiliary channels' recent samples instead of the engine history.
   ===================================================== */
const R = {K: 512, T: 300, L: 4, O: 16, on: false, jsr: 30, mu: 0.05, pi: null, po: null,
           w: new Float32Array(4), sp: [new Float32Array(257).fill(-60), new Float32Array(257).fill(-60)]};
const rst = () => { R.w.fill(0); R.pi = R.po = null; };
const ar = len => { const a = new Float32Array(len); let p = 0; for (let i = 0; i < len; i++) a[i] = p = .9 * p + .436 * gauss(); return a; };
const F2 = makeFFT(512), win2 = hann(512), re2 = new Float32Array(512), im2 = new Float32Array(512);

function env(x) {   // 3-bin peak hold, in dB: keeps the pulse visible and tames the log-noise "grass"
  const o = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++)
    o[i] = 20 * Math.log10(Math.max(Math.abs(x[i]), Math.abs(x[i - 1] || 0), Math.abs(x[i + 1] || 0)) + 1e-4);
  return o;
}
function panel(cv, x, col) {
  const d = env(x); let s = 0, c = 0;
  for (let i = 0; i < R.K; i++) if (Math.abs(i - R.T) > 6) { s += x[i] * x[i]; c++; }
  const thr = 10 * Math.log10(s / c) + 12;            // 12 dB above the interference level
  plot(cv, [{y: d, c: col}], -40, 60, {hl: thr, mk: R.T / (R.K - 1), tag: 'target', u: ' dB', xl: 'range bin →'});
  return d[R.T] > thr;
}
function rspec(x, k) {
  for (let i = 0; i < 512; i++) { re2[i] = x[i] * win2[i]; im2[i] = 0; }
  F2(re2, im2);
  for (let i = 0; i <= 256; i++) R.sp[k][i] = .8 * R.sp[k][i] + .2 * 20 * Math.log10(Math.hypot(re2[i], im2[i]) * 4 / 512 + 1e-6);
  return R.sp[k];
}

function radar() {
  const {K, T, L, O} = R, Aj = 10 ** (R.jsr / 20), J = ar(K + O);
  const m = new Float32Array(K), e = new Float32Array(K), tg = new Float32Array(K), ax = new Float32Array(K + L), xv = new Float32Array(L);
  for (let i = 0; i < K; i++) {                      // main channel: target + jammer (via sidelobe, 2 bins late) + thermal noise
    tg[i] = Math.exp(-(((i - T) / 1.5) ** 2));
    m[i] = tg[i] + Aj * J[i + O - 2] + .05 * gauss();
  }
  for (let q = 0; q < K + L; q++) ax[q] = Aj * .9 * J[q + O - L] + .05 * gauss();   // auxiliary: jammer only
  let si = 0, so = 0;
  for (let i = 0; i < K; i++) {
    for (let k = 0; k < L; k++) xv[k] = ax[i + L - k];
    const v = lmsStep(R.w, xv, m[i], R.mu, R.on); e[i] = v;
    si += (m[i] - tg[i]) ** 2; so += (v - tg[i]) ** 2;
  }
  R.pi = R.pi == null ? si / K : .7 * R.pi + .3 * si / K;
  R.po = R.po == null ? so / K : .7 * R.po + .3 * so / K;
  const sin = -10 * Math.log10(R.pi), sout = -10 * Math.log10(R.po);
  $('sIn').textContent = sin.toFixed(1) + ' dB'; $('sOut').textContent = sout.toFixed(1) + ' dB';
  $('sImp').textContent = (sout - sin).toFixed(1) + ' dB';
  panel($('cR1'), m, C.bef);
  const found = panel($('cR2'), e, C.aft);
  $('det').textContent = found ? 'Detected' : 'Hidden'; $('det').className = found ? 'good' : 'badc';
  plot($('cR3'), [{y: rspec(m, 0), c: C.bef}, {y: rspec(e, 1), c: C.aft}], -60, 50, {u: ' dB', xl: 'normalized frequency 0 → 0.5'});
}

/* ---------- UI wiring ---------- */
let mode = 1, last = 0;
const slow = matchMedia('(prefers-reduced-motion: reduce)').matches;
function loop(ts) {
  requestAnimationFrame(loop);
  if (ts - last < (mode === 1 ? 33 : slow ? 500 : 66)) return;
  last = ts; mode === 1 ? draw1() : radar();
}
const tog = (id, txt, f) => {
  const b = $(id);
  b.onclick = () => { const s = !b.classList.contains('on'); b.classList.toggle('on', s); b.textContent = txt + (s ? 'ON' : 'OFF'); f(s); };
};
tog('anc', 'ANC: ', s => { A.anc = s; post({anc: s, reset: true}); });   // OFF bypasses and clears the filter
tog('rOn', 'Canceller: ', s => { R.on = s; rst(); });
$('start').onclick = () => setAudio(!A.on);
$('lat').oninput = e => { A.lat = +e.target.value; $('latv').textContent = A.lat.toFixed(2) + ' ms'; post({lat: A.lat}); };
$('brk').onclick = () => { $('lat').value = A.lat ? 0 : 2; $('lat').oninput({target: $('lat')}); };
$('mic').onchange = async e => {
  try {
    if (e.target.checked) {
      micStream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false}});
      micSrc = ac.createMediaStreamSource(micStream); micSrc.connect(node); post({mic: true});
    } else { post({mic: false}); micSrc && micSrc.disconnect(); micStream && micStream.getTracks().forEach(t => t.stop()); }
  } catch (err) { e.target.checked = false; post({mic: false}); }
};
$('rJsr').oninput = e => { R.jsr = +e.target.value; $('rJv').textContent = R.jsr + ' dB'; };
document.querySelectorAll('.tab').forEach(b => b.onclick = () => {
  mode = +b.dataset.m;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t === b));
  $('m1').classList.toggle('hide', mode !== 1); $('m2').classList.toggle('hide', mode !== 2);
  if (mode === 2 && A.on) { A.resume = true; setAudio(false); }
  else if (mode === 1 && A.resume) { A.resume = false; setAudio(true); }
});
requestAnimationFrame(loop);