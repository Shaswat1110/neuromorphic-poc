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

    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const BTN = '.ghost, .solid, .chips button, .transport button';

    // Flood: start the color at the point where the cursor crossed into the button.
    document.addEventListener('pointerover', e => {
      const b = e.target.closest?.(BTN);
      if (!b || b.contains(e.relatedTarget)) return;
      const r = b.getBoundingClientRect(), w = b.offsetWidth, h = b.offsetHeight;
      b.style.setProperty('--x', (e.clientX - r.left) * w / r.width + 'px');
      b.style.setProperty('--y', (e.clientY - r.top) * h / r.height + 'px');
      b.style.setProperty('--size', Math.hypot(w, h) * 3.1 + 'px');
    });

    // Click: a ripple from the point that was pressed.
    document.addEventListener('pointerdown', e => {
      const b = e.target.closest?.(BTN);
      if (calm || !b || b.disabled) return;
      const r = b.getBoundingClientRect(), size = Math.hypot(r.width, r.height) * 2;
      const s = document.createElement('span');
      s.className = 'ripple'; s.setAttribute('aria-hidden', 'true');
      Object.assign(s.style, { width: size + 'px', height: size + 'px',
        left: e.clientX - r.left - size / 2 + 'px', top: e.clientY - r.top - size / 2 + 'px' });
      b.appendChild(s);
      const done = () => s.remove();
      s.animate([{ transform: 'scale(0.05)', opacity: .35 }, { transform: 'scale(1)', opacity: 0 }],
        { duration: 550, easing: 'cubic-bezier(0.23, 1, 0.32, 1)' }).onfinish = done;
      setTimeout(done, 900);
    });

    // Scroll progress line and back-to-top button.
    const bar = document.createElement('div');
    bar.className = 'progress'; bar.setAttribute('aria-hidden', 'true');
    const top = document.createElement('button');
    top.className = 'to-top'; top.type = 'button'; top.textContent = 'Back to top';
    top.onclick = () => scrollTo({ top: 0, behavior: calm ? 'auto' : 'smooth' });
    document.body.append(bar, top);
    const onScroll = () => {
      const max = root.scrollHeight - innerHeight;
      bar.style.transform = 'scaleX(' + (max > 0 ? Math.min(1, scrollY / max) : 0) + ')';
      top.classList.toggle('show', scrollY > 600);
    };
    addEventListener('scroll', onScroll, { passive: true }); onScroll();

    // The network's guess gives a small bump when it changes its mind.
    const guess = document.getElementById('guess');
    if (guess && !calm) {
      let last = guess.textContent;
      new MutationObserver(() => {
        if (guess.textContent === last) return;
        last = guess.textContent;
        guess.animate([{ opacity: .2, transform: 'translateY(6px)' }, { opacity: 1, transform: 'none' }],
          { duration: 260, easing: 'cubic-bezier(0.23, 1, 0.32, 1)' });
      }).observe(guess, { childList: true, characterData: true, subtree: true });
    }

    // Confetti when a quiz answer is right.
    const verdict = document.getElementById('verdict');
    if (verdict && !calm) {
      let was = false;
      new MutationObserver(() => {
        const won = verdict.textContent.startsWith('You got it');
        if (won && !was) {
          const r = verdict.getBoundingClientRect(), colors = ['#FFB224', '#3D7BFF', '#0E7490', '#C2410C', '#0B7A55'];
          for (let i = 0; i < 36; i++) {
            const c = document.createElement('i');
            c.className = 'confetti'; c.setAttribute('aria-hidden', 'true');
            Object.assign(c.style, { left: r.left + 60 + 'px', top: r.top + 'px', background: colors[i % 5] });
            document.body.appendChild(c);
            const dx = (Math.random() - .5) * 420, up = 90 + Math.random() * 190;
            c.animate([
              { transform: 'translate(0, 0) rotate(0deg)', opacity: 1 },
              { transform: `translate(${dx * .6}px, ${-up}px) rotate(${Math.random() * 360}deg)`, opacity: 1, offset: .4 },
              { transform: `translate(${dx}px, ${160 + Math.random() * 160}px) rotate(${Math.random() * 900}deg)`, opacity: 0 }
            ], { duration: 1100 + Math.random() * 500, easing: 'cubic-bezier(0.23, 1, 0.32, 1)' }).onfinish = () => c.remove();
            setTimeout(() => c.remove(), 2200);
          }
        }
        was = won;
      }).observe(verdict, { childList: true, characterData: true, subtree: true });
    }

    if (!('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(entries => entries.forEach(e => {
      if (!e.isIntersecting) return;
      e.target.classList.add('in'); io.unobserve(e.target);
      // Numbers next to the bars count up as they appear.
      if (!calm) e.target.querySelectorAll('.bar .l span:last-child').forEach(el => {
        const m = /^([\d.]+)(.*)$/.exec(el.textContent);
        if (!m) return;
        const end = parseFloat(m[1]), final = el.textContent, t0 = performance.now();
        const step = now => {
          const p = Math.min(1, (now - t0) / 900);
          el.textContent = p < 1 ? (end * (1 - Math.pow(1 - p, 3))).toFixed(1) + m[2] : final;
          if (p < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
        setTimeout(() => { el.textContent = final; }, 1200);
      });
    }), { rootMargin: '0px 0px -8% 0px' });
    document.querySelectorAll('section.block > *, footer').forEach(el => {
      el.classList.add('pop');
      if (el.parentElement.matches('section.block') && el.previousElementSibling) el.style.setProperty('--d', '80ms');
      io.observe(el);
    });
  });
})();
