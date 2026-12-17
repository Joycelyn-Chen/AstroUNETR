(function () {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];

  /* top bar + current section */
  const bar = $('.topbar');
  const links = $$('.topbar nav a');
  const onScroll = () => {
    bar.classList.toggle('is-solid', window.scrollY > 40);
    let cur = null;
    links.forEach(a => { const s = $(a.getAttribute('href')); if (s && s.getBoundingClientRect().top < 140) cur = a; });
    links.forEach(a => a.classList.toggle('is-current', a === cur));
  };
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  /* tabs */
  $$('[data-tabs]').forEach(group => {
    const tabs = $$('[role=tab]', group);
    const select = tab => {
      tabs.forEach(t => {
        const on = t === tab;
        t.setAttribute('aria-selected', on);
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
      });
    };
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => select(t));
      t.addEventListener('keydown', e => {
        const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!d) return;
        const n = tabs[(i + d + tabs.length) % tabs.length];
        select(n); n.focus();
      });
    });
  });

  /* time-step players */
  $$('.player').forEach(el => {
    const img = $('img', el), range = $('input', el), out = $('output', el), btn = $('button', el);
    const frames = el.dataset.frames.split(',');
    const times = el.dataset.times.split(',');
    let timer = null;
    const show = i => {
      img.src = frames[i]; range.value = i; out.textContent = `t = ${times[i]} Myr`;
      img.alt = `${el.dataset.alt} at t = ${times[i]} Myr`;
    };
    const stop = () => { clearInterval(timer); timer = null; btn.textContent = '▶ Play'; };
    range.max = frames.length - 1;
    range.addEventListener('input', () => { stop(); show(+range.value); });
    btn.addEventListener('click', () => {
      if (timer) return stop();
      frames.forEach(f => { new Image().src = f; });
      btn.textContent = '❚❚ Pause';
      timer = setInterval(() => {
        if (el.offsetParent === null) return stop();
        show((+range.value + 1) % frames.length);
      }, +el.dataset.speed);
    });
    show(0);
  });

  /* full-size figure viewer */
  const dlg = $('#lightbox'), big = $('img', dlg);
  $$('figure.zoom img').forEach(img => {
    img.tabIndex = 0;
    const open = () => { big.src = img.src; big.alt = img.alt; dlg.classList.remove('actual'); dlg.showModal(); };
    img.addEventListener('click', open);
    img.addEventListener('keydown', e => { if (e.key === 'Enter') open(); });
  });
  big.addEventListener('click', () => dlg.classList.toggle('actual'));
  $('button', dlg).addEventListener('click', () => dlg.close());
  dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });

  /* copy BibTeX */
  $('#copy').addEventListener('click', async e => {
    const b = e.currentTarget;
    try { await navigator.clipboard.writeText($('#bib').textContent); b.textContent = 'Copied ✓'; }
    catch { b.textContent = 'Select and copy manually'; }
    setTimeout(() => b.textContent = 'Copy', 1800);
  });

  /* 3D: hero backdrop and explorer */
  const fail = (canvas, err) => { console.warn(err); canvas.closest('.stage, .hero').classList.add('no-gl'); };
  const hero = $('#hero-canvas');
  createCloud(hero, { offx: 0, zoom: 1.5, gasAlpha: 0.3, sn: false }).catch(e => fail(hero, e));

  const view = $('#explorer-canvas');
  createCloud(view, { interactive: true, spin: false, gasAlpha: 1, sb: false, sn: false, highlight: false }).then(cloud => {
    const s = cloud.state, home = { yaw: s.yaw, pitch: s.pitch, zoom: s.zoom };
    ['gas', 'sb', 'sn', 'highlight', 'spin'].forEach(k => {
      const box = $(`#t-${k}`);
      box.checked = s[k];
      box.addEventListener('change', () => { s[k] = box.checked; cloud.redraw(); });
    });
    const preset = p => {
      Object.assign(s, { gas: p === 'input', sb: p === 'output', gasAlpha: 1 });
      $('#t-gas').checked = s.gas; $('#t-sb').checked = s.sb; $('#gas-alpha').value = 1;
      $$('[data-view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === p));
      cloud.redraw();
    };
    $$('[data-view]').forEach(b => b.addEventListener('click', () => preset(b.dataset.view)));
    view.addEventListener('pointerdown', () => $('#t-spin').checked = false);
    $('#gas-alpha').addEventListener('input', e => { s.gasAlpha = +e.target.value; cloud.redraw(); });
    $('#zoom').addEventListener('input', e => { s.zoom = +e.target.value; cloud.redraw(); });
    view.addEventListener('keydown', e => {
      const k = { ArrowLeft: ['yaw', -0.1], ArrowRight: ['yaw', 0.1], ArrowUp: ['pitch', -0.1], ArrowDown: ['pitch', 0.1] }[e.key];
      if (!k) return;
      e.preventDefault(); s[k[0]] += k[1]; cloud.redraw();
    });
    $('#reset').addEventListener('click', () => { Object.assign(s, home); $('#zoom').value = s.zoom; cloud.redraw(); });
  }).catch(e => fail(view, e));
})();
