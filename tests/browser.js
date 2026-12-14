'use strict';
const frame = document.querySelector('iframe');
const statusLine = document.querySelector('#out');
const get = selector => frame.contentDocument.querySelector(selector);
const button = selector => get(selector).click();

function assert(condition, message) {
  if (!condition) throw new Error(message);
}
async function until(predicate, message) {
  const start = performance.now();
  while (!predicate()) {
    assert(performance.now() - start < 8000, message);
    await new Promise(resolve => setTimeout(resolve, 40));
  }
}
function drawLine(type, x1, y1, x2, y2) {
  const pad = get('#pad');
  const rect = pad.getBoundingClientRect();
  const emit = (event, fraction) => pad.dispatchEvent(new PointerEvent(event, {
    pointerId:5, pointerType:type, isPrimary:true, bubbles:true, cancelable:true, button:0,
    clientX: rect.left + rect.width/2 + (x1 + (x2-x1)*fraction)*rect.height,
    clientY: rect.top + (y1 + (y2-y1)*fraction)*rect.height
  }));
  emit('pointerdown', 0);
  for (let i=1; i<=20; i++) emit('pointermove', i/20);
  emit('pointerup', 1);
}

async function check() {
  const predicted = c => get('#letter')?.textContent === c;
  await until(() => predicted('A'), 'Initial prediction missing');
  assert(frame.contentDocument.querySelectorAll('.sample').length === 26, 'Expected 26 samples');
  for (const letter of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    statusLine.textContent = 'Checking sample ' + letter;
    button('#clear');
    assert(predicted('–'), 'Clear failed');
    button('[data-letter="' + letter + '"]');
    await until(() => predicted(letter), 'Wrong prediction for ' + letter);
    assert(get('#top-five .best b').textContent === letter, 'Top probability differs from prediction');
    const alpha = get('#pixels').getContext('2d').getImageData(0,0,28,28).data;
    assert(alpha.some((v,i) => i%4 === 3 && v > 0), 'Empty pixel preview');
  }
  button('[data-modal="probabilities"]');
  button('#alpha');
  const all = [...frame.contentDocument.querySelectorAll('#all-bars .bar')];
  assert(all.map(row => row.querySelector('b').textContent).join('') === 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'Bad A–Z order');
  const total = all.reduce((sum, row) => sum + Number(row.querySelector('.fill').dataset.target), 0);
  assert(Math.abs(total-1) < .00001, 'Probabilities do not sum to one');
  button('#probabilities [data-close]');
  button('.how');
  assert(get('#how').open, 'Help did not open');
  button('#how [data-close]');
  button('#theme');
  assert(get('html').dataset.theme === 'dark', 'Theme failed');
  button('#theme');
  button('#clear');
  button('#undo');
  await until(() => predicted('Z'), 'Undo after clear failed');
  button('[data-color="blue"]');
  for (const kind of ['touch','mouse','pen']) {
    button('#clear');
    drawLine(kind, -.27, .18, .27, .82);
    drawLine(kind, .27, .18, -.27, .82);
    await until(() => predicted('X'), kind + ' freehand X failed');
    button('#undo');
    await until(() => !predicted('X'), 'Undo stroke failed');
  }
  button('[data-letter="B"]');
  button('[data-letter="R"]');
  button('[data-letter="W"]');
  await until(() => predicted('W'), 'Newest drawing lost');
  frame.style.width = '375px';
  await until(() => get('body').clientWidth <= 375, 'Phone layout missing');
  assert(get('body').scrollWidth <= get('html').clientWidth, 'Horizontal page overflow');
  button('nav a[href="/insights"]');
  await until(() => get('#mistakes button'), 'Insights page missing');
  assert(frame.contentDocument.querySelectorAll('[role="gridcell"]').length === 676, 'Incomplete matrix');
  button('#mistakes button');
  assert(get('.chosen')?.title.includes('predicted'), 'Matrix selection failed');
  const data = await (await fetch('/api/metrics')).json();
  assert(get('.metric strong').textContent === (data.accuracy * 100).toFixed(2) + '%', 'Incorrect test accuracy');
  assert(get('body').scrollWidth <= get('html').clientWidth, 'Insights page overflow');
  return 'PASS · 26 samples, pixel preview, scores, modals, theme, undo, clear, synthetic touch/mouse/pen strokes, rapid changes, mobile layout and insights';
}

async function finish(passed, message) {
  statusLine.textContent = message;
  await fetch('/result', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({passed,message})});
}
check().then(message => finish(true, message), error => finish(false, 'FAIL · ' + error.message));
