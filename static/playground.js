'use strict';

const pad = $('pad');
const ctx = pad.getContext('2d');
const pixels = $('pixels').getContext('2d');
const alphabet = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'];
let samples = {};
let sample = null;
let strokes = [];
let history = [];
let activePointer = null;
let color = document.querySelector('.swatch[aria-pressed=true]');
let scores = null;
let byLetter = false;
let revision = 0;
let timeout;
let controller;

function remember() {
  history.push({sample, strokes});
  if (history.length > 100) history.shift();
}

function setControls() {
  const empty = !sample && !strokes.length;
  $('clear').disabled = empty;
  $('undo').disabled = !history.length;
  $('hint').hidden = !empty;
  document.querySelectorAll('.sample').forEach(btn => {
    btn.setAttribute('aria-pressed', btn.dataset.letter === sample);
  });
}

function pathData(curve) {
  return 'M' + curve.slice(0, 2).join(' ') + 'Q' + curve.slice(2).join(' ');
}

function paint() {
  const width = pad.clientWidth, height = pad.clientHeight;
  ctx.setTransform(pad.width / width, 0, 0, pad.height / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = getComputedStyle(color).backgroundColor;
  ctx.lineJoin = ctx.lineCap = 'round';
  if (sample) {
    const side = Math.min(width, height) * .80;
    ctx.save();
    ctx.translate((width - side) / 2, (height - side) / 2);
    ctx.scale(side / 100, side / 100);
    ctx.lineWidth = Number($('size').value) * .45;
    for (const curve of samples[sample]) ctx.stroke(new Path2D(pathData(curve)));
    ctx.restore();
  }
  for (const {points, size} of strokes) {
    ctx.lineWidth = size;
    ctx.beginPath();
    const [firstX, firstY] = points[0];
    ctx.moveTo(firstX * width, firstY * height);
    // Midpoint interpolation smooths noisy mouse and stylus samples.
    for (let i = 1; i < points.length - 1; i++) {
      const [x, y] = points[i], [nx, ny] = points[i + 1];
      ctx.quadraticCurveTo(x * width, y * height, (x + nx) * width / 2, (y + ny) * height / 2);
    }
    const [x, y] = points.at(-1);
    ctx.lineTo(x * width + .01, y * height);
    ctx.stroke();
  }
}

new ResizeObserver(() => {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  pad.width = Math.round(pad.clientWidth * ratio);
  pad.height = Math.round(pad.clientHeight * ratio);
  paint();
  if (activePointer === null && (sample || strokes.length)) schedule(120);
}).observe($('board'));
window.addEventListener('themechange', paint);

function addPoint(event) {
  const rect = pad.getBoundingClientRect();
  const points = strokes.at(-1).points;
  points.push([(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]);
}

pad.addEventListener('pointerdown', event => {
  if (event.button !== 0 || activePointer !== null) return;
  event.preventDefault();
  activePointer = event.pointerId;
  try {
    pad.setPointerCapture(activePointer);
  } catch (error) {
    // A pointer can already be released by the time a queued event is delivered.
    if (error.name !== 'NotFoundError') throw error;
  }
  cancelRequest();
  remember();
  sample = null;
  strokes = [...strokes, {size: Number($('size').value), points: []}];
  addPoint(event);
  setControls();
  paint();
});
pad.addEventListener('pointermove', event => {
  if (event.pointerId !== activePointer) return;
  const events = event.getCoalescedEvents?.();
  if (events?.length) events.forEach(addPoint);
  else addPoint(event);
  paint();
});
function endStroke(event) {
  if (event.pointerId !== activePointer) return;
  if (event.type === 'pointerup') addPoint(event);
  activePointer = null;
  paint();
  schedule(185);
}
for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) pad.addEventListener(event, endStroke);

function refresh() {
  activePointer = null;
  paint();
  setControls();
  if (sample || strokes.length) schedule(0);
  else {
    cancelRequest();
    present(null);
  }
}
function choose(letter, record = true) {
  if (record) remember();
  sample = letter;
  strokes = [];
  refresh();
}
$('undo').addEventListener('click', () => {
  if (!history.length) return;
  ({sample, strokes} = history.pop());
  refresh();
});
$('clear').addEventListener('click', () => choose(null));
document.addEventListener('keydown', event => {
  if (document.querySelector('dialog[open]')) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
    event.preventDefault();
    $('undo').click();
  }
});
$('size').addEventListener('input', event => {
  const slider = event.target;
  $('px').textContent = slider.value + ' px';
  slider.style.setProperty('--pct', ((slider.value - slider.min) / (slider.max - slider.min)) * 100 + '%');
  if (sample) { paint(); schedule(150); }
});
document.querySelectorAll('.swatch').forEach(btn => btn.addEventListener('click', () => {
  color.setAttribute('aria-pressed', 'false');
  color = btn;
  color.setAttribute('aria-pressed', 'true');
  paint();
}));

function cancelRequest() {
  revision++;
  clearTimeout(timeout);
  controller?.abort();
}
function schedule(delay) {
  cancelRequest();
  const current = revision;
  timeout = setTimeout(async () => {
    // Only the transparent raster is sent. No path, label or sample ID leaves the UI.
    const surface = document.createElement('canvas');
    const scale = 448 / Math.max(pad.width, pad.height);
    surface.width = Math.round(pad.width * scale);
    surface.height = Math.round(pad.height * scale);
    surface.getContext('2d').drawImage(pad, 0, 0, surface.width, surface.height);
    const png = await new Promise(resolve => surface.toBlob(resolve, 'image/png'));
    if (current !== revision) return;
    controller = new AbortController();
    try {
      const response = await fetch('/api/predict', {
        method: 'POST', headers: {'Content-Type':'image/png'}, body: png, signal: controller.signal
      });
      const data = await response.json();
      if (current !== revision) return;
      setStatus(true);
      if (!response.ok) { present(null, data.error); return; }
      present(data);
    } catch (e) {
      if (current !== revision || e.name === 'AbortError') return;
      setStatus(false);
      present(null, 'Could not reach LetterLab. Restart the local app and try again.');
    }
  }, delay);
}

function format(value) {
  if (value === null) return '–';
  const pct = 100 * value;
  if (pct > 0 && pct < .01) return '<0.01%';
  if (pct > 99.995 && pct < 100) return '>99.99%';
  return pct.toFixed(pct < 1 || pct >= 99.95 ? 2 : 1) + '%';
}
function present(data, message = '') {
  $('error').hidden = !message;
  $('error').textContent = message;
  $('letter').textContent = data?.letter ?? '–';
  $('confidence').textContent = format(data?.confidence ?? null);
  scores = data?.probabilities ?? null;
  pixels.clearRect(0, 0, 28, 28);
  if (data) {
    const image = pixels.createImageData(28, 28);
    data.pixels.flat().forEach((v, i) => image.data.set([255, 255, 255, v], 4 * i));
    pixels.putImageData(image, 0, 0);
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      $('letter').animate([{opacity:.5, transform:'translateY(3px)'}, {opacity:1, transform:'none'}], {duration:220});
    }
  }
  renderBars(false, Boolean(data));
}

function bars(container, letters, winner, reset) {
  if (!container.childElementCount) {
    for (const _ of letters) {
      const row = document.createElement('div');
      row.className = 'bar';
      row.innerHTML = '<b></b><div class="track"><div class="fill"></div></div><span></span>';
      container.append(row);
    }
  }
  letters.forEach((c, i) => {
    const row = container.children[i];
    const value = scores?.[c] ?? null;
    row.querySelector('b').textContent = c;
    row.classList.toggle('best', winner === c);
    row.querySelector('span').textContent = format(value);
    row.title = value === null ? 'Waiting for a drawing' : c + ' · ' + (value * 100).toPrecision(5) + '%';
    const fill = row.querySelector('.fill');
    if (reset) {
      fill.style.transition = 'none';
      fill.style.transform = 'scaleX(0)';
    }
    fill.dataset.target = value || 0;
  });
  if (reset) void container.offsetWidth;
  container.querySelectorAll('.fill').forEach(fill => {
    fill.style.transition = '';
    fill.style.transform = 'scaleX(' + fill.dataset.target + ')';
  });
}
function renderBars(reset = false, animateTop = false) {
  const ranked = scores ? [...alphabet].sort((a,b) => scores[b] - scores[a]) : alphabet;
  const winner = scores ? ranked[0] : '';
  bars($('top-five'), ranked.slice(0, 5), winner, animateTop);
  bars($('all-bars'), byLetter ? alphabet : ranked, winner, reset);
}
$('probabilities').addEventListener('opened', () => renderBars(true));
for (const id of ['alpha','rank']) $(id).addEventListener('click', () => {
  byLetter = id === 'alpha';
  $('alpha').setAttribute('aria-pressed', byLetter);
  $('rank').setAttribute('aria-pressed', !byLetter);
  renderBars(true);
});

// Draw a high-DPI mesh of gently diverging dotted curves behind the result.
const wave = $('waves');
new ResizeObserver(() => {
  const g = wave.getContext('2d');
  wave.width = wave.clientWidth * 2;
  wave.height = wave.clientHeight * 2;
  g.scale(wave.width / 540, wave.height / 180);
  for (let row = 0; row < 26; row++) {
    const r = row / 25;
    for (let step = 0; step < 105; step++) {
      const x = 65 + step * 5.8 - r * 80;
      const y = 139 + r * 97 - 67 * Math.exp(-(((x-335-100*r)/83)**2))
        - 130 * Math.exp(-(((x-575+12*r)/96)**2)) + 16 * Math.sin(x/59 + 6*r);
      const fade = 1 - .85 * Math.exp(-(((x-470)/60)**2 + ((y-143)/28)**2));
      const opacity = Math.max(0, Math.min(.53, (x-110)/565)) * (.25 + .75*(1-r)) * fade;
      g.fillStyle = 'rgba(255,255,255,' + opacity + ')';
      g.beginPath(); g.arc(x, y, 1.13 - .4*r, 0, Math.PI*2); g.fill();
    }
  }
}).observe(wave);

async function loadSamples() {
  try {
    const response = await fetch('/static/samples.json');
    samples = await response.json();
    for (const letter of alphabet) {
      const btn = document.createElement('button');
      btn.className = 'sample';
      btn.dataset.letter = letter;
      btn.setAttribute('aria-label', 'Load sample ' + letter);
      btn.title = 'Sample ' + letter;
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('viewBox','-5 -5 110 110');
      svg.setAttribute('aria-hidden','true');
      const mark = document.createElementNS(svg.namespaceURI, 'path');
      mark.setAttribute('d', samples[letter].map(pathData).join(' '));
      mark.setAttribute('fill', 'none');
      mark.setAttribute('stroke', 'currentColor');
      mark.setAttribute('stroke-width', '8.5');
      mark.setAttribute('stroke-linecap', 'round');
      mark.setAttribute('stroke-linejoin', 'round');
      svg.append(mark);
      btn.append(svg);
      btn.addEventListener('click', () => choose(letter));
      $('samples').append(btn);
    }
    if (!strokes.length && !history.length) {
      history.push({sample:null, strokes:[]});
      choose('A', false);
    } else setControls();
  } catch {
    $('error').hidden = false;
    $('error').textContent = 'Samples could not load. Refresh the page to try again.';
  }
}
present(null);
loadSamples();
