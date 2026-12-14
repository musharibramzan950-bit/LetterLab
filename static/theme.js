try {
  if (localStorage.getItem('letterlab-theme') === 'dark') document.documentElement.dataset.theme = 'dark';
} catch { /* Storage can be disabled. The toggle still works for this page. */ }
