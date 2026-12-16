/* Webcam -> events -> spiking network -> gesture -> action. Everything runs in the page. */
(() => {
  const $ = id => document.getElementById(id);
  const { Engine, STEPS } = SNN;
  const CLASSES = ['Hand clap', 'Right hand wave', 'Left hand wave', 'Right arm clockwise', 'Right arm counter-clockwise',
    'Left arm clockwise', 'Left arm counter-clockwise', 'Arm roll', 'Air drums', 'Air guitar', 'Other gesture'];
  const WIN_MS = 500, STEP_MS = WIN_MS / STEPS, MIN_EVENTS = 1500, HISTORY = 3;
  const ACTIONS = { none: 'Do nothing', next: 'Next slide', prev: 'Previous slide',
    'media-play': 'Play or pause music', 'media-next': 'Next track', 'media-prev': 'Previous track' };

  const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };
  let taught = load('snn-gestures', []);           // [{ name, samples: [[512 numbers], ...] }]
  let bindings = load('snn-bindings', {});         // gesture name -> action id
  let engine = null, stream = null, raf = 0, helper = false;
  let ref = null, steps = null, winStart = 0, lastFrame = 0, recent = [], recording = null;
  let fileUrl = null, guide = null;

  // ---------------------------------------------------------------- model
  async function loadModel() {
    if (engine) return;
    const get = async f => { const r = await fetch('model/' + f); if (!r.ok) throw new Error(f + ' ' + r.status); return r.arrayBuffer(); };
    const [w, r] = await Promise.all([get('weights.bin'), get('readout.bin')]);
    engine = new Engine(new Int8Array(w), new Float32Array(r));
  }

  // ---------------------------------------------------------------- camera -> events
  const grab = document.createElement('canvas'); grab.width = grab.height = 128;
  const gctx = grab.getContext('2d', { willReadFrequently: true });
  const vctx = $('view').getContext('2d');
  const img = vctx.createImageData(128, 128);
  const glow = new Float32Array(16384), pol = new Uint8Array(16384);
  const lut = Float32Array.from({ length: 256 }, (_, i) => Math.log(i + 12));

  function newWindow(now) { steps = Array.from({ length: STEPS }, () => []); winStart = now; }

  function frame(now) {
    raf = requestAnimationFrame(frame);
    const v = $('video');
    if (v.readyState < 2 || now - lastFrame < 30) return;
    const prevFrame = lastFrame; lastFrame = now;
    const side = Math.min(v.videoWidth, v.videoHeight);
    gctx.drawImage(v, (v.videoWidth - side) / 2, (v.videoHeight - side) / 2, side, side, 0, 0, 128, 128);
    const d = gctx.getImageData(0, 0, 128, 128).data;
    const first = !ref;
    if (first) ref = new Float32Array(16384);
    const thr = $('sens').value / 100;
    // Events from one camera frame are spread over the 10 ms steps that the frame covered.
    const s1 = Math.min(STEPS - 1, Math.max(0, Math.floor((now - winStart) / STEP_MS)));
    const s0 = Math.min(s1, Math.max(0, Math.floor((prevFrame - winStart) / STEP_MS)));
    for (let i = 0, j = 0; i < 16384; i++, j += 4) {
      const l = lut[(d[j] * 77 + d[j + 1] * 150 + d[j + 2] * 29) >> 8];
      if (first) { ref[i] = l; continue; }
      glow[i] *= .55;
      const diff = l - ref[i], n = Math.min(3, Math.floor(Math.abs(diff) / thr));
      if (!n) continue;
      const p = diff > 0 ? 1 : 0;
      ref[i] += (p ? 1 : -1) * n * thr;
      glow[i] = 1; pol[i] = p;
      for (let e = 0; e < n; e++) steps[s0 + Math.floor(Math.random() * (s1 - s0 + 1))].push(p * 16384 + i);
    }
    const o = img.data;
    for (let i = 0, j = 0; i < 16384; i++, j += 4) {
      const a = glow[i], on = pol[i];
      o[j] = 5 + ((on ? 255 : 61) - 5) * a; o[j + 1] = 7 + ((on ? 178 : 123) - 7) * a; o[j + 2] = 11 + ((on ? 36 : 255) - 11) * a; o[j + 3] = 255;
    }
    vctx.putImageData(img, 0, 0);
    if (now - winStart >= WIN_MS) { const done = steps; newWindow(now); onWindow(done); }
  }

  // ---------------------------------------------------------------- events -> gesture
  const rows = Array.from({ length: 4 }, () => {
    const el = document.createElement('div');
    el.className = 'prob';
    el.innerHTML = '<div class="l"><span></span><span></span></div><div class="t"><div class="f"></div></div>';
    $('probs').appendChild(el);
    return { el, name: el.querySelectorAll('span')[0], pct: el.querySelectorAll('span')[1], fill: el.querySelector('.f') };
  });

  const ready = () => taught.filter(g => g.samples.length);
  const custom = () => ready().length >= 2;
  const labels = () => custom() ? ready().map(g => g.name) : CLASSES;

  function unit(f) {
    let n = 0; for (const x of f) n += x * x;
    n = Math.sqrt(n) || 1;
    return Array.from(f, x => x / n);
  }
  function classify(f) {
    if (!custom()) return engine.probs(f);
    // Nearest recorded examples by cosine similarity (mean of each gesture's two best matches).
    const u = unit(f);
    const sims = ready().map(g => {
      const s = g.samples.map(x => x.reduce((a, v, i) => a + v * u[i], 0)).sort((a, b) => b - a).slice(0, 2);
      return s.reduce((a, b) => a + b, 0) / s.length;
    });
    const top = Math.max(...sims), e = sims.map(s => Math.exp((s - top) * 25)), z = e.reduce((a, b) => a + b, 0);
    return e.map(x => x / z);
  }

  function onWindow(win) {
    const events = win.reduce((a, s) => a + s.length, 0);
    const t0 = performance.now();
    const out = events >= MIN_EVENTS ? engine.window(win) : null;
    $('sEvents').textContent = events.toLocaleString('en-US');
    $('sTime').textContent = out ? Math.max(1, Math.round(performance.now() - t0)) + ' ms' : '-';
    if (recording) { if (out && recording.live) recording.features.push(out.features); return; }
    if (!out) { recent = []; show(null); return; }
    recent.push(classify(out.features));
    if (recent.length > HISTORY) recent.shift();
    show(recent[0].map((_, i) => recent.reduce((a, p) => a + p[i], 0) / recent.length));
  }

  let streak = { name: null, n: 0 }, latched = null;
  function show(p) {
    const names = labels();
    $('modeNote').textContent = custom()
      ? 'Recognising the gestures you taught it.'
      : 'Using the 11 built-in gestures, learned from a real event camera. Expect mistakes on a webcam, or teach it your own.';
    if (!p) {
      $('guess').textContent = 'Waiting for movement';
      rows.forEach(r => r.el.hidden = true);
      streak = { name: null, n: 0 }; latched = null;
      return;
    }
    const order = p.map((x, i) => [x, i]).sort((a, b) => b[0] - a[0]);
    const [conf, best] = order[0];
    $('guess').textContent = conf < .4 ? 'Not sure yet' : names[best];
    rows.forEach((r, k) => {
      r.el.hidden = k >= order.length;
      if (r.el.hidden) return;
      const [x, i] = order[k];
      r.name.textContent = names[i]; r.pct.textContent = Math.round(x * 100) + '%';
      r.fill.style.transform = 'scaleX(' + x + ')';
    });
    const name = conf >= .55 ? names[best] : null;
    streak = { name, n: name && name === streak.name ? streak.n + 1 : (name ? 1 : 0) };
    // One action per gesture: it has to stop, or change to another gesture, before it can fire again.
    if (streak.n >= 2 && name !== latched && $('armed').checked) {
      const action = bindings[name] || 'none';
      if (action !== 'none') { act(action, name); latched = name; }
    }
  }

  // ---------------------------------------------------------------- actions
  const SLIDES = ['Wave at me', 'This slide changed because you moved', 'A spiking neural network is watching',
    'It only looks at pixels that change', 'Teach it a gesture of your own'];
  let slide = 0;
  function go(d) {
    slide = (slide + d + SLIDES.length) % SLIDES.length;
    $('slide').textContent = SLIDES[slide];
    $('slideNo').textContent = (slide + 1) + ' of ' + SLIDES.length;
  }
  async function act(action, name) {
    const say = (t, bad) => { $('status').className = 'verdict ' + (bad ? 'no' : 'ok'); $('status').textContent = t; };
    if (action === 'next' || action === 'prev') go(action === 'next' ? 1 : -1);
    if (!helper) {
      if (action.startsWith('media')) return say('Music controls need the helper running on your computer. See the Control tab.', true);
      return say(name + ': ' + ACTIONS[action].toLowerCase());
    }
    try {
      const r = await fetch('/gesture-action', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action }) });
      if (!r.ok) throw new Error(r.status);
      say(name + ': ' + ACTIONS[action].toLowerCase());
    } catch { say('The helper did not respond. Check that it is still running.', true); }
  }

  function renderBindings() {
    $('bindings').replaceChildren(...labels().map(name => {
      const li = document.createElement('li'), span = document.createElement('span'), sel = document.createElement('select');
      span.className = 'name'; span.textContent = name;
      sel.setAttribute('aria-label', 'Action for ' + name);
      for (const [id, text] of Object.entries(ACTIONS)) sel.add(new Option(text, id, false, (bindings[name] || 'none') === id));
      sel.onchange = () => { bindings[name] = sel.value; save('snn-bindings', bindings); };
      li.append(span, sel); return li;
    }));
  }

  // ---------------------------------------------------------------- teaching
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const teachSay = (t, cls = '') => { $('teachStatus').className = 'verdict ' + cls; $('teachStatus').textContent = t; };

  async function record(g) {
    if (!stream) { teachSay('Turn on the camera first.', 'no'); return false; }
    if (recording) return false;
    recording = { live: false, features: [] }; renderTeach();
    for (const n of [3, 2, 1]) { teachSay(g.name + ' in ' + n); await sleep(700); }
    teachSay('Go. Keep doing ' + g.name.toLowerCase() + '.', 'ok');
    newWindow(performance.now()); recording.live = true;
    await sleep(2150);
    const fs = recording.features; recording = null; recent = [];
    const still = g.name.trim().toLowerCase() === 'nothing';
    if (!fs.length && !still) { renderTeach(); teachSay('I did not see enough movement. Try again, or raise the sensitivity by dragging it left.', 'no'); return false; }
    if (!fs.length) { renderTeach(); teachSay('That was completely still, which is already ignored. No need to record it.', 'ok'); return false; }
    const mean = Array.from(fs[0], (_, i) => fs.reduce((a, f) => a + f[i], 0) / fs.length);
    g.samples.push(unit(mean).map(x => Math.round(x * 1e4) / 1e4));
    save('snn-gestures', taught); renderTeach(); renderBindings();
    teachSay('Saved. ' + g.name + ' has ' + g.samples.length + (g.samples.length === 1 ? ' recording.' : ' recordings.'), 'ok');
    return true;
  }

  // ---------------------------------------------------------------- guided setup
  const LESSONS = [['Wave', 'Wave one hand from side to side.'], ['Clap', 'Clap your hands in front of you, a few times.']];
  const INTRO = $('guideText').textContent;
  async function guided() {
    if (guide) { guide.cancelled = true; return; }
    if (recording) return;
    const run = guide = { cancelled: false };
    const say = t => { $('guideText').textContent = t; };
    $('guideBtn').textContent = 'Cancel';
    let outcome = INTRO;
    try {
      if (!stream) { say('First, turn on the camera. Allow it when your browser asks.'); await start(); }
      if (!stream) { outcome = 'I could not open the camera. ' + $('camMsg').textContent; return; }
      for (const [name, how] of LESSONS) {
        let g = taught.find(x => x.name.toLowerCase() === name.toLowerCase());
        if (!g) { g = { name, samples: [] }; taught.push(g); save('snn-gestures', taught); renderTeach(); }
        let got = 0, misses = 0;
        while (got < 3) {
          if (run.cancelled) { outcome = 'Stopped. You can start again any time.'; return; }
          if (!stream) { outcome = 'The camera was turned off. Press the button to start again.'; return; }
          say(how + ' (' + (got + 1) + ' of 3)');
          await sleep(1500);
          if (run.cancelled || !stream) continue;
          if (await record(g)) { got++; misses = 0; }
          else if (++misses === 3) { outcome = 'I am not seeing you move. Check that your hands are in the square and there is some light, then try again.'; return; }
          await sleep(700);
        }
      }
      outcome = 'All set. Now wave or clap and watch it guess.';
      teachSay('');
      $('tab-watch').click();
      $('status').className = 'verdict ok'; $('status').textContent = outcome;
    } finally {
      guide = null; say(outcome); $('guideBtn').textContent = 'Set it up with me';
    }
  }

  function renderTeach() {
    $('gestures').replaceChildren(...taught.map(g => {
      const li = document.createElement('li');
      const name = document.createElement('span'); name.className = 'name'; name.textContent = g.name;
      const count = document.createElement('span'); count.className = 'count';
      count.textContent = g.samples.length + (g.samples.length === 1 ? ' recording' : ' recordings');
      const rec = document.createElement('button'); rec.type = 'button'; rec.className = 'ghost'; rec.textContent = 'Record'; rec.disabled = !!recording;
      rec.onclick = () => record(g);
      const del = document.createElement('button'); del.type = 'button'; del.className = 'ghost'; del.textContent = 'Delete'; del.disabled = !!recording;
      del.onclick = () => {
        if (g.samples.length && !confirm('Delete ' + g.name + ' and its recordings?')) return;
        taught = taught.filter(x => x !== g); recent = [];
        save('snn-gestures', taught); renderTeach(); renderBindings(); teachSay('');
      };
      li.append(name, count, rec, del); return li;
    }));
  }

  // ---------------------------------------------------------------- wiring
  async function start(file) {
    const msg = $('camMsg');
    if (!file && !navigator.mediaDevices?.getUserMedia) { msg.textContent = 'This browser cannot open a camera here. Open the page over https or on localhost.'; return; }
    $('camBtn').disabled = true; msg.textContent = 'Loading the network (8 MB)...';
    try { await loadModel(); }
    catch { msg.textContent = 'The network could not be downloaded. Check your connection and try again.'; $('camBtn').disabled = false; return; }
    const v = $('video');
    if (file) {
      fileUrl = URL.createObjectURL(file);
      v.srcObject = null; v.src = fileUrl; v.loop = true;
      try { await v.play(); }
      catch {
        URL.revokeObjectURL(fileUrl); fileUrl = null; v.removeAttribute('src');
        msg.textContent = 'That video could not be opened. Try an MP4 or WebM file.'; $('camBtn').disabled = false; return;
      }
      stream = { getTracks: () => [] };
      v.parentElement.classList.add('file');
    } else {
      msg.textContent = 'Waiting for camera permission...';
      try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false }); }
      catch (e) {
        msg.textContent = e.name === 'NotAllowedError' ? 'Camera access was blocked. Allow it from the address bar, then try again.' : 'No camera could be opened. Check that one is connected and not in use by another app.';
        $('camBtn').disabled = false; return;
      }
      v.srcObject = stream; await v.play();
    }
    ref = null; recent = []; lastFrame = performance.now(); newWindow(lastFrame);
    $('start').hidden = true; $('under').hidden = false; $('status').textContent = '';
    show(null);
    raf = requestAnimationFrame(frame);
  }
  function stop() {
    cancelAnimationFrame(raf);
    stream?.getTracks().forEach(t => t.stop()); stream = null;
    const v = $('video');
    v.pause(); v.srcObject = null; v.removeAttribute('src'); v.load();
    if (fileUrl) { URL.revokeObjectURL(fileUrl); fileUrl = null; }
    v.parentElement.classList.remove('file'); glow.fill(0);
    vctx.clearRect(0, 0, 128, 128);
    $('start').hidden = false; $('under').hidden = true; $('camBtn').disabled = false;
    $('camMsg').textContent = 'Stand back so your head and arms fit in the square.';
    $('guess').textContent = 'Camera is off'; rows.forEach(r => r.el.hidden = true);
  }

  $('camBtn').onclick = () => start();
  $('fileBtn').onclick = () => $('file').click();
  $('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) start(f); };
  $('guideBtn').onclick = guided;
  $('stop').onclick = stop;
  $('showVideo').onchange = e => $('video').classList.toggle('show', e.target.checked);
  $('prev').onclick = () => go(-1);
  $('next').onclick = () => go(1);
  $('addForm').onsubmit = e => {
    e.preventDefault();
    const name = $('gName').value.trim();
    if (!name) return teachSay('Type a name for the gesture first.', 'no');
    if (taught.some(g => g.name.toLowerCase() === name.toLowerCase())) return teachSay('You already have a gesture called ' + name + '.', 'no');
    taught.push({ name, samples: [] }); $('gName').value = '';
    save('snn-gestures', taught); renderTeach(); teachSay('');
  };

  const tabs = ['watch', 'teach', 'control'];
  tabs.forEach(id => $('tab-' + id).onclick = () => tabs.forEach(o => {
    $('tab-' + o).setAttribute('aria-selected', o === id); $('p-' + o).hidden = o !== id;
  }));

  const root = document.documentElement;
  const paintTheme = () => {
    const dark = root.dataset.theme === 'dark';
    $('theme').textContent = dark ? 'Light theme' : 'Dark theme';
    document.querySelector('meta[name="theme-color"]').content = dark ? '#131820' : '#DDE2E9';
  };
  $('theme').onclick = () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch { /* private mode */ }
    paintTheme();
  };

  const local = ['localhost', '127.0.0.1'].includes(location.hostname);
  const note = () => $('helperNote').textContent = helper
    ? 'The helper is running, so music controls press the real media keys on this computer.'
    : 'Slides work right here. To control music on a Windows laptop, run python tools/gesture_remote.py from the project folder and open the address it prints.';
  if (local) fetch('/gesture-action').then(r => r.ok ? r.json() : null).then(j => { helper = !!j?.helper; note(); }).catch(() => {});

  paintTheme(); note(); go(0); renderTeach(); renderBindings(); rows.forEach(r => r.el.hidden = true);
})();
