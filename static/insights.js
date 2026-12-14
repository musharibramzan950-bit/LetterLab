'use strict';

function matrixView(stats) {
  const grid = $('matrix');
  const m = stats.confusion_matrix;
  const abc = [...stats.classes];
  const totals = m.map(row => row.reduce((s,v) => s+v, 0));
  const buttons = [];
  const errors = [];
  let selected;

  function inspect(i, j, focus = false) {
    if (selected) {
      selected.tabIndex = -1;
      selected.classList.remove('chosen');
    }
    selected = buttons[i][j];
    selected.tabIndex = 0;
    selected.classList.add('chosen');
    if (focus) selected.focus();
    const count = m[i][j];
    $('detail').textContent = abc[i] + ' → ' + abc[j] + '  ·  ' + count.toLocaleString('en-US') +
      ' of ' + totals[i].toLocaleString('en-US') + '  (' + (count / totals[i] * 100).toFixed(2) + '%)';
  }

  for (let i = -1; i < 26; i++) {
    const row = document.createElement('div');
    row.setAttribute('role', 'row');
    buttons[i] = [];
    for (let j = -1; j < 26; j++) {
      if (i < 0 || j < 0) {
        const heading = document.createElement('span');
        heading.textContent = abc[Math.max(i,j)] || '';
        heading.setAttribute('role', i < 0 ? 'columnheader' : 'rowheader');
        row.append(heading);
        continue;
      }
      const cell = document.createElement('button');
      const count = m[i][j];
      const rate = count / totals[i];
      cell.setAttribute('role','gridcell');
      cell.title = 'Actual ' + abc[i] + ', predicted ' + abc[j] + ': ' + count + ' (' + (100 * rate).toFixed(2) + '%)';
      cell.setAttribute('aria-label', cell.title);
      cell.style.setProperty('--heat', (100 * Math.pow(rate, .42)).toFixed(2) + '%');
      cell.tabIndex = -1;
      cell.addEventListener('click', () => inspect(i, j));
      cell.addEventListener('keydown', event => {
        const direction = {ArrowUp:[-1,0], ArrowDown:[1,0], ArrowLeft:[0,-1], ArrowRight:[0,1]}[event.key];
        if (!direction) return;
        event.preventDefault();
        const clamp = n => Math.max(0, Math.min(25, n));
        inspect(clamp(i+direction[0]), clamp(j+direction[1]), true);
      });
      buttons[i][j] = cell;
      row.append(cell);
      if (i !== j && count) errors.push({i, j, count});
    }
    grid.append(row);
  }
  inspect(0, 0);
  errors.sort((a,b) => b.count - a.count);
  for (const {i,j,count} of errors.slice(0,4)) {
    const button = document.createElement('button');
    const label = document.createElement('span');
    label.textContent = abc[i] + '  →  ' + abc[j];
    button.append(label, count + ' cases');
    button.addEventListener('click', () => {
      inspect(i, j, true);
      selected.scrollIntoView({block:'center', inline:'center'});
    });
    $('mistakes').append(button);
  }
  const csv = [['Actual / Predicted', ...abc], ...m.map((row,i) => [abc[i],...row])];
  $('csv').href = URL.createObjectURL(new Blob([csv.map(row => row.join(',')).join('\r\n')], {type:'text/csv'}));
}

function drawCurve(history) {
  const chart = $('curve');
  const scores = history.map(h => h.accuracy * 100);
  const floor = Math.floor(Math.min(...scores) - .1);
  const ceil = Math.ceil(Math.max(...scores) + .1);
  const x = i => 46 + 280 * i / Math.max(1, scores.length - 1);
  const y = score => 108 - 92*(score - floor)/(ceil - floor);
  const add = (name, attrs, parent = chart) => {
    const element = document.createElementNS(chart.namespaceURI, name);
    for (const key in attrs) element.setAttribute(key, attrs[key]);
    parent.append(element);
    return element;
  };
  for (let value = floor; value <= ceil; value += Math.ceil((ceil - floor)/4)) {
    add('line', {x1:42, x2:330, y1:y(value), y2:y(value), stroke:'var(--line)'});
    add('text', {x:3, y:y(value)+4}).textContent = value + '%';
  }
  const points = scores.map((v,i) => x(i) + ',' + y(v)).join(' ');
  add('polygon', {points:'46,108 ' + points + ' ' + x(scores.length-1) + ',108', fill:'var(--lavender)'});
  add('polyline', {points, stroke:'var(--purple)', 'stroke-width':2.4, fill:'none', 'stroke-linejoin':'round'});
  scores.forEach((v,i) => {
    const dot = add('circle', {cx:x(i),cy:y(v),r:3,fill:'var(--purple)'});
    add('title', {}, dot).textContent = 'Epoch ' + (i+1) + ' · ' + v.toFixed(2) + '%';
    if (i === 0 || (i+1) % 6 === 0) add('text', {x:x(i)-4, y:129}).textContent = i+1;
  });
}

fetch('/api/metrics').then(response => response.json()).then(stats => {
  matrixView(stats);
  drawCurve(stats.history);
}).catch(() => {
  setStatus(false);
  $('detail').textContent = 'Could not load the evaluation. Reload to try again.';
});
