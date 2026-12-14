'use strict';

const $ = id => document.getElementById(id);
const theme = $('theme');
function updateTheme() {
  const dark = document.documentElement.dataset.theme === 'dark';
  theme.title = 'Switch to ' + (dark ? 'light' : 'dark') + ' mode';
  theme.setAttribute('aria-label', theme.title);
}
theme.addEventListener('click', () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('letterlab-theme', root.dataset.theme); } catch {}
  updateTheme();
  window.dispatchEvent(new Event('themechange'));
});
updateTheme();

document.querySelectorAll('[data-modal]').forEach(button => {
  button.addEventListener('click', () => {
    const modal = $(button.dataset.modal);
    modal.showModal();
    modal.scrollTop = 0;
    modal.dispatchEvent(new Event('opened'));
  });
});
document.querySelectorAll('dialog').forEach(modal => {
  modal.querySelector('[data-close]').addEventListener('click', () => modal.close());
  modal.addEventListener('click', event => {
    const rect = modal.getBoundingClientRect();
    if (event.target === modal && (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom)) modal.close();
  });
});

function setStatus(ready) {
  $('status').classList.toggle('offline', !ready);
  $('status').querySelector('span').textContent = ready ? 'Model ready' : 'Disconnected';
}
async function checkHealth() {
  try {
    const response = await fetch('/api/health', {cache: 'no-store'});
    setStatus(response.ok && (await response.json()).ready);
  } catch { setStatus(false); }
}
window.addEventListener('focus', checkHealth);
setInterval(() => { if (!document.hidden) checkHealth(); }, 30000);
