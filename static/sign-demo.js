'use strict';

const demoAlphabet = 'ABCDEFGHIJKLMNÑOPQRSTUVWXYZ';
const demoExamples = ['Hola, yo quiero comer', 'Bien, gracias', 'No, gracias', 'Te quiero'];
const demoWords = text => text.normalize('NFC').toLocaleLowerCase('es-MX').match(/[\p{L}\p{N}]+/gu) || [];

function composeSignPhrase(text, clips) {
  const catalog = new Map();
  let longest = 0;
  for (const [label, clip] of Object.entries(clips)) {
    if ([...demoAlphabet].includes(label)) continue;
    for (const name of [label, ...(clip.aliases || [])]) {
      const words = demoWords(name);
      catalog.set(words.join(' '), {label, clip});
      longest = Math.max(longest, words.length);
    }
  }
  const items = [], missing = new Set();
  // Do not match a multiword entry across separate sentences.
  for (const sentence of text.split(/[.!?;\n]+/)) {
    const words = demoWords(sentence);
    const plans = new Array(words.length + 1);
    plans[words.length] = {items: [], missing: []};
    for (let start = words.length - 1; start >= 0; start--) {
      const rest = plans[start + 1];
      let best = {items: rest.items, missing: [words[start], ...rest.missing]};
      for (let end = Math.min(words.length, start + longest); end > start; end--) {
        const match = catalog.get(words.slice(start, end).join(' '));
        if (!match) continue;
        const tail = plans[end];
        const candidate = {items: [match, ...tail.items], missing: tail.missing};
        if (candidate.missing.length < best.missing.length ||
            (candidate.missing.length === best.missing.length && candidate.items.length < best.items.length)) {
          best = candidate;
        }
      }
      plans[start] = best;
    }
    items.push(...plans[0].items);
    plans[0].missing.forEach(word => missing.add(word));
  }
  return {items, missing: [...missing]};
}

if (typeof module !== 'undefined') module.exports = {composeSignPhrase};
if (typeof document !== 'undefined') document.addEventListener('DOMContentLoaded', () => {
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
  let signButtons = [], sequenceButtons = [];
  const fps = clip => clip.fps || catalog.fps;
  const duration = clip => Math.max(1000, (clip.frames.length - 1) * 1000 / fps(clip) + 350);

  function draw() {
    const {width, height} = canvas;
    ctx.clearRect(0, 0, width, height);
    const clip = playlist[index]?.clip;
    if (!clip) return;
    const end = duration(clip);
    progress.value = Math.min(elapsed / end, 1);
    if (elapsed > end) return;
    const frame = Math.min(elapsed * fps(clip) / 1000, clip.frames.length - 1);
    const left = Math.floor(frame), right = Math.ceil(frame);
    const scale = Math.min(width, height) * .76;
    const project = ([x, y], [nextX, nextY]) => [
      width / 2 + scale * (x + (nextX - x) * (frame - left)),
      height / 2 + scale * (y + (nextY - y) * (frame - left)),
    ];
    if (clip.body) {
      const body = clip.body[left].map((point, i) =>
        point && project(point, clip.body[right][i] || point));
      ctx.strokeStyle = '#a7b2c3';
      ctx.lineWidth = 5;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (const [a, b] of [[1,2], [1,3], [2,4], [3,5], [4,6]]) {
        if (!body[a] || !body[b]) continue;
        ctx.moveTo(...body[a]);
        ctx.lineTo(...body[b]);
      }
      ctx.stroke();
      if (body[0]) {
        ctx.beginPath();
        ctx.arc(...body[0], 25, 0, 2 * Math.PI);
        ctx.stroke();
      }
    }
    for (const [side, hand] of clip.frames[left].entries()) {
      if (!hand) continue;
      const next = clip.frames[right][side] || hand;
      const points = hand.map((point, i) => project(point, next[i]));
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
    const {label, clip} = playlist[index];
    $('demo-current').textContent = label;
    $('demo-position').textContent = playlist.length > 1 ? `${index + 1} de ${playlist.length}` : '';
    signButtons.forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.sign === label));
    });
    sequenceButtons.forEach((button, step) => {
      if (step === index) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
    const source = $('demo-source');
    source.replaceChildren();
    if (clip.source) {
      const link = document.createElement('a');
      link.href = clip.source.url;
      link.textContent = clip.source.credit;
      const license = document.createElement('a');
      license.href = clip.source.license;
      license.textContent = clip.source.licenseName || 'CC BY-SA 4.0';
      source.append(link, ' · ', license, '. ', clip.source.changes);
    }
    source.hidden = !clip.source;
    draw();
  }

  function tick(now) {
    elapsed += previousTime === null ? 0 : Math.min(now - previousTime, 100) * Number($('demo-speed').value);
    previousTime = now;
    const current = playlist[index];
    const next = playlist[index + 1];
    const end = duration(current.clip);
    // Keep adjacent gestures visually distinct.
    const gap = next ? 230 : 0;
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
    const sequence = $('demo-sequence');
    sequenceButtons = items.length > 1 ? items.map(({label}, step) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'secondary';
      button.textContent = label;
      button.addEventListener('click', () => {
        const playing = raf !== null;
        pause();
        finished = false;
        index = step;
        elapsed = 0;
        play.textContent = 'Reproducir';
        updateSelection();
        if (playing) start();
      });
      return button;
    }) : [];
    sequence.replaceChildren(...sequenceButtons.map(button => {
      const item = document.createElement('li');
      item.append(button);
      return item;
    }));
    sequence.hidden = !sequenceButtons.length;
    play.disabled = progress.disabled = $('demo-restart').disabled = !items.length;
    play.textContent = 'Reproducir';
    if (items.length) {
      updateSelection();
    } else {
      $('demo-current').textContent = 'Elige una seña';
      $('demo-position').textContent = '';
      $('demo-source').hidden = true;
      progress.value = 0;
      signButtons.forEach(button => button.setAttribute('aria-pressed', 'false'));
      draw();
    }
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
  function playPhrase(value) {
    if (!catalog) return;
    const {items, missing} = composeSignPhrase(value, catalog.clips);
    if (!items.length || missing.length) {
      usePlaylist([]);
      status.textContent = missing.length
        ? `Faltan señas para «${missing.join('», «')}». Prueba una frase del vocabulario disponible.`
        : 'Escribe una palabra o frase.';
      return;
    }
    status.textContent = '';
    usePlaylist(items);
    start();
  }
  $('demo-phrase').addEventListener('submit', event => {
    event.preventDefault();
    playPhrase($('demo-text').value);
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
      const letters = [...demoAlphabet].map(signButton);
      $('demo-letters').replaceChildren(...letters);
      const vocabulary = Object.keys(catalog.clips).filter(label => ![...demoAlphabet].includes(label))
        .sort((a, b) => a.localeCompare(b, 'es-MX'));
      $('demo-extra').hidden = !vocabulary.length;
      const vocabularyButtons = vocabulary.map(signButton);
      $('demo-vocabulary').replaceChildren(...vocabularyButtons);
      signButtons = [...letters, ...vocabularyButtons];
      $('demo-examples').replaceChildren(...demoExamples
        .filter(example => !composeSignPhrase(example, catalog.clips).missing.length)
        .map(example => {
          const button = document.createElement('button');
          button.type = 'button';
          button.className = 'secondary';
          button.textContent = example;
          button.addEventListener('click', () => {
            $('demo-text').value = example;
            playPhrase(example);
          });
          return button;
        }));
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
