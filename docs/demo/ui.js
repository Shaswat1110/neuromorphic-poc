/* Shared by the demo pages: theme default, color palette switcher, scroll animations. */
(() => {
  const root = document.documentElement;
  const get = k => { try { return localStorage.getItem(k); } catch { return null; } };
  const set = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };
  // Light unless the visitor has chosen dark themselves.
  root.dataset.theme = get('theme') === 'dark' ? 'dark' : 'light';
  const PALETTES = { ocean: ['#1D5BD8', '#0E7490'], sunset: ['#C2410C', '#9A5B00'], forest: ['#0B7A55', '#3F6F12'] };
  root.dataset.accent = get('accent') in PALETTES ? get('accent') : 'ocean';

  document.addEventListener('DOMContentLoaded', () => {
    const links = document.querySelector('.top .links');
    if (links) {
      const box = document.createElement('span');
      box.className = 'palette'; box.setAttribute('role', 'group'); box.setAttribute('aria-label', 'Color palette');
      for (const [name, [a, b]] of Object.entries(PALETTES)) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.style.setProperty('--a', a); btn.style.setProperty('--b', b);
        btn.title = name[0].toUpperCase() + name.slice(1);
        btn.setAttribute('aria-label', btn.title + ' colors');
        btn.setAttribute('aria-pressed', root.dataset.accent === name);
        btn.onclick = () => {
          root.dataset.accent = name; set('accent', name);
          [...box.children].forEach(x => x.setAttribute('aria-pressed', x === btn));
        };
        box.appendChild(btn);
      }
      links.appendChild(box);
    }

    if (!('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (!e.isIntersecting) return;
      e.target.classList.add('in'); io.unobserve(e.target);
    }), { rootMargin: '0px 0px -8% 0px' });
    document.querySelectorAll('section.block > *, footer').forEach(el => {
      el.classList.add('pop');
      if (el.parentElement.matches('section.block') && el.previousElementSibling) el.style.setProperty('--d', '80ms');
      io.observe(el);
    });
  });
})();
