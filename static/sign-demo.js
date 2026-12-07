'use strict';

document.addEventListener('DOMContentLoaded', () => {
  const alphabet = 'ABCDEFGHIJKLMNÑOPQRSTUVWXYZ';
  const joints = [[0,1], [1,2], [2,3], [3,4], [0,5], [5,6], [6,7], [7,8],
    [5,9], [9,10], [10,11], [11,12], [9,13], [13,14], [14,15], [15,16],
    [13,17], [17,18], [18,19], [19,20], [17,0]];
  const canvas = $('demo-canvas');
  const ctx = canvas.getContext('2d');
  const play = $('demo-play');
  const progress = $('demo-progress');
  const status = $('demo-status');
  let catalog, loading, playlist = [], index = 0, elapsed = 0;
  let raf = null, previousTime = null, finished = false;
  let letterButtons = [];
  const fps = () => catalog?.fps || 10;
  const duration = clip => Math.max(1000, (clip.frames.length - 1) * 1000 / fps() + 500);

  function draw() {
    const {width, height} = canvas;
    ctx.clearRect(0, 0, width, height);
    const clip = playlist[index]?.clip;
    if (!clip) return;
    const end = duration(clip);
    progress.value = Math.min(elapsed / end, 1);
    if (elapsed > end) return;
    const frame = Math.min(elapsed * fps() / 1000, clip.frames.length - 1);
    const left = Math.floor(frame), right = Math.ceil(frame);
    const scale = Math.min(width, height) * .76;
    for (const [side, hand] of clip.frames[left].entries()) {
      if (!hand) continue;
      const next = clip.frames[right][side] || hand;
      const points = hand.map(([x, y], i) => [
        width / 2 + scale * (x + (next[i][0] - x) * (frame - left)),
        height / 2 + scale * (y + (next[i][1] - y) * (frame - left)),
      ]);
      ctx.strokeStyle = side === 0 ? '#ffc6a5' : '#b7dcff';
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = 6;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (const [a, b] of joints) {
        ctx.moveTo(...points[a]);
        ctx.lineTo(...points[b]);
      }
      ctx.stroke();
      for (const point of points) {
        ctx.beginPath();
        ctx.arc(...point, 5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }

  function pause() {
    if (raf !== null) cancelAnimationFrame(raf);
    raf = previousTime = null;
    play.textContent = finished ? 'Repetir' : 'Reproducir';
  }

  function updateSelection() {
    const {label, clip, wordBreak} = playlist[index];
    $('demo-current').textContent = label;
    $('demo-position').textContent = playlist.length > 1 ? `${index + 1} de ${playlist.length}` : '';
    letterButtons.forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.sign === label));
    });
    const source = $('demo-source');
    source.replaceChildren();
    if (clip.source) {
      const link = document.createElement('a');
      link.href = clip.source.url;
      link.textContent = clip.source.credit;
      const license = document.createElement('a');
      license.href = clip.source.license;
      license.textContent = 'CC BY-SA 4.0';
      source.append(link, ' · ', license, '. ', clip.source.changes);
    }
    source.hidden = !clip.source;
    if (wordBreak) $('demo-position').textContent += ' · Nueva palabra';
    draw();
  }

  function tick(now) {
    elapsed += previousTime === null ? 0 : Math.min(now - previousTime, 100) * Number($('demo-speed').value);
    previousTime = now;
    const current = playlist[index];
    const next = playlist[index + 1];
    const end = duration(current.clip);
    // A visible break lets the viewer distinguish consecutive identical letters.
    const gap = next?.wordBreak ? 400 : next?.label === current.label ? 230 : 0;
    if (elapsed >= end + gap) {
      if (index + 1 === playlist.length) {
        elapsed = end;
        finished = true;
        pause();
        draw();
        return;
      }
      index++;
      elapsed = 0;
      updateSelection();
    }
    draw();
    raf = requestAnimationFrame(tick);
  }

  function start() {
    if (!playlist.length || raf !== null) return;
    play.textContent = 'Pausar';
    raf = requestAnimationFrame(tick);
  }

  function usePlaylist(items) {
    pause();
    playlist = items;
    index = elapsed = 0;
    finished = false;
    play.disabled = progress.disabled = $('demo-restart').disabled = false;
    play.textContent = 'Reproducir';
    updateSelection();
  }

  play.addEventListener('click', () => {
    if (raf !== null) return pause();
    if (finished) usePlaylist(playlist);
    start();
  });
  $('demo-restart').addEventListener('click', () => usePlaylist(playlist));
  progress.addEventListener('input', () => {
    pause();
    finished = false;
    play.textContent = 'Reproducir';
    elapsed = Number(progress.value) * duration(playlist[index].clip);
    draw();
  });
  $('demo-spell').addEventListener('submit', event => {
    event.preventDefault();
    if (!catalog) return;
    const words = $('demo-text').value.toLocaleUpperCase('es-MX').normalize('NFD')
      .replace(/[\u0300\u0301\u0302\u0308]/g, '').normalize('NFC')
      .split(/[^\p{L}\p{N}]+/u).filter(Boolean);
    const items = words.flatMap((word, wordIndex) => [...word].map((label, i) => (
      {label, clip: alphabet.includes(label) ? catalog.clips[label] : undefined, wordBreak: wordIndex > 0 && i === 0}
    )));
    const missing = [...new Set(items.filter(item => !item.clip).map(item => item.label))];
    if (!items.length || missing.length) {
      status.textContent = missing.length
        ? `Sin demostración para ${missing.join(', ')}. Usa las letras del abecedario.`
        : 'Escribe al menos una letra.';
      return;
    }
    status.textContent = `Deletreo de ${words.join(' ')}.`;
    usePlaylist(items);
    start();
  });

  function signButton(label) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.dataset.sign = label;
    button.className = 'secondary';
    button.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-label', label.length === 1 ? `Letra ${label}` : label);
    button.disabled = !Object.hasOwn(catalog.clips, label);
    button.addEventListener('click', () => {
      status.textContent = '';
      usePlaylist([{label, clip: catalog.clips[label]}]);
      start();
    });
    return button;
  }

  async function load() {
    if (loading || catalog) return;
    loading = true;
    try {
      const response = await fetch('/static/sign-demo.json');
      if (!response.ok) throw new Error('Catálogo no disponible');
      catalog = await response.json();
      letterButtons = [...alphabet].map(signButton);
      $('demo-letters').replaceChildren(...letterButtons);
      const vocabulary = Object.keys(catalog.clips).filter(label => ![...alphabet].includes(label));
      $('demo-extra').hidden = !vocabulary.length;
      $('demo-vocabulary').replaceChildren(...vocabulary.map(signButton));
      $('demo-submit').disabled = false;
      status.textContent = '';
    } catch {
      catalog = null;
      status.textContent = 'No se pudieron cargar las demostraciones. Vuelve a abrir esta sección para reintentar.';
    } finally {
      loading = false;
    }
  }

  function updateView() {
    if (!$('view-sign-demo').hidden) load();
    else pause();
  }
  window.addEventListener('sena:view', updateView);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pause();
  });
  updateView();
});
