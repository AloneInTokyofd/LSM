'use strict';
// Modo «Presentación LIA» (Configuración → Modo de confirmación): señas de la frase.
const SENA_PRESENTATION_SIGNS = ['Hola', 'Nosotros', 'L', 'I', 'A', 'Esto', 'Para', 'Ustedes'];
const $ = (id) => document.getElementById(id);
let state,
  language = 'lsm',
  mode = 'test',
  session = null,
  stream = null;
let generation = 0,
  timer = null,
  countdown = false,
  recording = false,
  frameReady = false;
const trialDiagnostics = new Map();
let history = [],
  lastSpoken = null,
  lastConfirmationId = null,
  checks = 0,
  correct = 0,
  lastJobState = '';
let stateRequest = null;
let selectedDraft = null,
  displayedDraft = null,
  savingDraft = false;
let selectedLetter = null,
  addingAlphabet = false;
const batch = new ContinuousCapture();

let batchPause = 3;
let cameraStarting = false,
  cameraListing = false;
let snapshotBusy = false;
let deletingRecordings = false,
  adminLanguage = null,
  displayedModelKey = null;
const profile = () => state?.profiles.find((p) => p.id === language);

// Muestra o limpia una notificación general, indicando si es un error.
function notice(message, error = false) {
  $('notice').textContent = message;
  $('notice').className = error ? 'error' : '';
  $('notice').hidden = !message;
}
// Envía JSON a la API con el CSRF actual y convierte errores HTTP en mensajes utilizables.
async function api(path, body, preparingRetries = 8) {
  const options =
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-LSM-Token': state?.token || '' },
          body: JSON.stringify(body),
        };
  // Un fetch sin plazo deja la cámara esperando para siempre ante un motor bloqueado.
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const deadline = controller ? setTimeout(() => controller.abort(), path === '/api/session' ? 90000 : 60000) : null;
  if (controller) options.signal = controller.signal;
  let response, data;
  try {
    response = await fetch(path, options);
    try {
      data = await response.json();
    } catch (error) {
      if (response.ok) throw error;
      data = {};
    }
  } catch (error) {
    // Un fallo de transporte es recuperable; un error HTTP o JSON inválido no lo es.
    if (controller?.signal.aborted) {
      const timeout = new Error(path === '/api/frame'
        ? 'El servidor tardó demasiado. Reintenta conectar la detección desde la vista previa.'
        : 'El servidor tardó demasiado. La operación podría seguir en curso; revisa su estado antes de repetirla.');
      timeout.requestTimeout = true;
      throw timeout;
    }
    if (error.name === 'TypeError' || error.name === 'NetworkError') {
      error.networkFailure = true;
    }
    throw error;
  } finally {
    if (deadline !== null) clearTimeout(deadline);
  }
  if (!response.ok) {
    if (response.status === 401 && typeof recoverAccess === 'function') recoverAccess();
    if (response.status === 404 && path.startsWith('/api/admin/')) {
      throw new Error(
        'El servidor activo es una versión anterior sin administración. Detén web_app.py con Ctrl+C, vuelve a ejecutarlo y recarga la página.',
      );
    }
    // El servidor rechaza sin procesar mientras carga el modelo: reintentar es seguro.
    if (response.status === 503 && ['model_preparing', 'server_busy'].includes(data?.code) && preparingRetries > 0) {
      if (typeof notice === 'function') notice(data.code === 'server_busy' ? 'El motor está ocupado. Esperando sin abrir otra cámara…' : 'Cargando el modelo… la detección empezará en unos segundos.');
      await new Promise((resolve) => setTimeout(resolve, 2500));
      return api(path, body, preparingRetries - 1);
    }
    const error = new Error(data?.error || `El servidor no pudo completar la solicitud (HTTP ${response.status}).`);
    error.status = response.status;
    error.code = data?.code;
    throw error;
  }
  return data;
}
// Crea una opción de selector usando texto seguro, sin interpretar HTML.
function makeOption(value, text) {
  const element = document.createElement('option');
  element.value = value;
  element.textContent = text;
  return element;
}
// Actualiza vocabulario, controles y estados habilitados según cámara, perfil y operaciones en curso.
function render() {
  const p = profile();
  if (!p) return;
  const modelKey = `${language}:${p.model?.created_at || 'disabled'}`;
  if (displayedModelKey !== modelKey) {
    displayedModelKey = modelKey;
    clearHistory();
  }
  $('languages').replaceChildren();
  for (const item of state.profiles) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'language-button';
    button.setAttribute('aria-current', String(item.id === language));
    const code = document.createElement('span');
    code.className = 'lang-code';
    code.textContent = item.code;
    const copy = document.createElement('span');
    copy.className = 'lang-copy';
    copy.textContent = item.written;
    const region = document.createElement('small');
    region.textContent = item.region;
    copy.append(region);
    const dot = document.createElement('span');
    dot.className = 'ready-dot' + (item.model ? ' ready' : '');
    dot.title = item.model ? 'Modelo entrenado' : 'Sin modelo';
    button.append(code, copy, dot);
    button.addEventListener('click', () => selectLanguage(item.id));
    $('languages').append(button);
  }
  $('breadcrumb').textContent = p.code;
  $('language-name').textContent = p.name;
  $('language-detail').textContent = `${p.region} · Texto de salida en ${p.written.toLowerCase()}`;
  $('output-language').textContent = p.written.toUpperCase();
  $('model-badge').textContent = p.model
    ? 'Modelo entrenado'
    : p.model_error
      ? 'Modelo no disponible'
      : 'Necesita entrenamiento';
  $('model-badge').className = 'badge' + (p.model ? ' ready' : '');
  $('legacy-note').hidden = !state.legacy_model;
  const drafts = p.drafts || [];
  if (!drafts.some((d) => d.id === selectedDraft)) selectedDraft = drafts[0]?.id || null;
  const draftKey = `${language}:${selectedDraft || ''}`;
  if (draftKey !== displayedDraft) {
    $('sign-name').value = selectedLetter || '';
    displayedDraft = draftKey;
  }
  $('name-capture').hidden = !selectedDraft;
  $('draft-language').textContent =
    `Esta grabación pertenece a ${p.code} · ${p.name}. Se conservará pendiente hasta que la guardes o descartes.`;
  $('draft-picker').replaceChildren(
    ...drafts.map((d) => makeOption(d.id, new Date(d.created_at * 1000).toLocaleString())),
  );
  if (selectedDraft) $('draft-picker').value = selectedDraft;
  $('draft-picker').hidden = drafts.length < 2;
  $('draft-picker-label').hidden = drafts.length < 2;
  $('sign-suggestions').replaceChildren(
    ...p.labels.map((item) => makeOption(item.text, item.text)),
  );
  const expected = $('expected-label').value;
  $('expected-label').replaceChildren(
    makeOption('', 'Sin seña esperada'),
    ...(p.model?.labels || []).map((item) => makeOption(item.id, item.text)),
  );
  if (p.model?.labels.some((x) => x.id === expected)) $('expected-label').value = expected;
  $('sample-list').replaceChildren();
  for (const item of p.labels) {
    const row = document.createElement('div');
    row.className = 'sample-row' + (item.samples >= state.minimum_samples ? ' enough' : '');
    const label = document.createElement('span');
    label.textContent = item.text;
    row.dataset.label = item.id;
    row.setAttribute("role", "button");
    row.tabIndex = 0;
    row.setAttribute(
      "aria-label",
      `${item.text}: ${item.samples} reales y ${item.synthetic_samples || 0} sintéticas`,
    );
    row.setAttribute("aria-pressed", String(selectedLetter === item.text));
    const count = document.createElement("strong");
    count.className = "sample-real-count";
    count.textContent = item.samples;
    const generated = document.createElement("span");
    generated.className = "sample-generated-count";
    generated.textContent = item.synthetic_samples || 0;
    const status = document.createElement("small");
    status.className = "pending-label";
    status.textContent = p.model?.labels.some((x) => x.id === item.id)
      ? "En el modelo"
      : item.samples >= state.minimum_samples
        ? "Lista para entrenar"
        : "Pendiente";
    if (item.invalid) status.textContent += ` · ${item.invalid} inválidas`;
    label.append(status);
    row.append(label, count, generated);
    const select = () => {
      if (typeof productSelectDataset === "function")
        productSelectDataset(item);
    };
    row.addEventListener("click", select);
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        select();
      }
    });
    $('sample-list').append(row);
  }
  const populated = selectedTrainingClasses(p);
  const eligible =
    populated.length >= 2 && populated.every((x) => x.samples >= state.minimum_samples);
  const busy = state.job?.state === 'running';
  renderAdmin();
  const capturing = recording || countdown || batch.active;
  $('train-model').disabled = !eligible || busy || capturing || savingDraft;
  $('train-reason').textContent = busy
    ? 'Hay un entrenamiento en curso. Puedes seguir viendo su avance.'
    : capturing
      ? 'Termina la grabación o la tanda para poder entrenar.'
      : savingDraft
        ? 'Espera a que se guarden las tomas.'
        : eligible
          ? `Se entrenarán ${populated.length} señas de ${p.code} con sus tomas guardadas.`
          : `Selecciona al menos 2 señas con ${state.minimum_samples} ejemplos guardados cada una.`;
  $('train-drafts').hidden = drafts.length === 0;
  $('train-draft-count').textContent = drafts.length === 1
    ? 'Una toma pendiente quedará fuera del entrenamiento.'
    : `${drafts.length} tomas pendientes quedarán fuera del entrenamiento.`;
  $('start-camera').disabled = busy || cameraStarting;
  const cameraTraining = $('camera-training-status');
  cameraTraining.hidden = !busy;
  const cameraTrainingMessage = busy
    ? 'El entrenamiento está en curso. La cámara se habilitará automáticamente cuando termine.'
    : '';
  if (cameraTraining.textContent !== cameraTrainingMessage) cameraTraining.textContent = cameraTrainingMessage;
  $('camera-training-link').hidden = !busy || !state.user?.studio_admin;

  $('camera-device').disabled = busy || cameraStarting || savingDraft;
  $('refresh-cameras').disabled = cameraListing || cameraStarting;
  $('record').disabled =
    !stream ||
    !frameReady ||
    countdown ||
    recording ||
    batch.active ||
    busy ||
    !!selectedDraft ||
    savingDraft;
  $('save-capture').disabled = savingDraft || busy || batch.active;
  $('discard-capture').disabled = savingDraft || batch.active;
  $('save-all-captures').hidden = drafts.length < 2;
  $('save-all-description').hidden = drafts.length < 2;
  $('save-all-captures').disabled = savingDraft || busy || batch.active;
  $('save-all-captures').textContent = savingDraft ? 'Guardando…' : `Guardar las ${drafts.length} tomas con este nombre`;
  $('sign-name').disabled = savingDraft || busy || batch.active;
  $('draft-picker').disabled = batch.active;
  $('start-batch').disabled =
    !stream || !frameReady || countdown || recording || batch.active || savingDraft || busy;
  $('capture-countdown').disabled = recording || countdown || batch.active;
  $('take-snapshot').disabled = !stream || !frameReady || snapshotBusy || !$('snapshot-mode').checked;
  $('stop-batch').disabled = !batch.active;
  $('pause-batch').disabled = !batch.active || (batch.paused && (recording || countdown));
  $('pause-batch').textContent = batch.paused ? 'Continuar tanda' : 'Pausar tanda';
  $('batch-limit').disabled = batch.active;
  $('batch-pause').disabled = batch.active;
  renderBatchCounter();
  $('batch-status').textContent = batch.active
    ? batch.paused
      ? (recording ? 'Terminando la toma actual antes de pausar…' : `Tanda pausada · ${batch.count}/${batch.limit} tomas completas. Pulsa Continuar tanda.`)
      : 'Repite la seña después de cada cuenta atrás.'
    : batch.count
      ? 'Ponles nombre en Grabaciones pendientes.'
      : 'Elige cuántas tomas quieres y empieza la tanda.';
  $('expected-label').disabled = !p.model;
  if (!stream && !history.length) resetResult();
  const unsupported = p.model?.labels.filter((_, index) =>
    p.model.decision_policy?.classes?.[index]?.supported === false,
  ) || [];
  $('recognition-vocabulary').textContent = p.model
    ? `Vocabulario del modelo · ${p.model.labels.map(label => label.text).join(', ')}.` +
      (unsupported.length ? ` Aún sin validación suficiente para confirmar ${unsupported.map(label => label.text).join(', ')}.` : '')
    : 'Este perfil todavía no tiene señas aprendidas.';
  const summary = $('model-summary');
  summary.replaceChildren();
  if (p.model && state.user?.studio_admin) {
    const model = p.model;
    const metrics = document.createElement("dl");
    metrics.className = "model-overview-metrics";
    const percent = (value) =>
      Number.isFinite(value) ? (100 * value).toFixed(1) + " %" : "Sin dato";
    const finalEpoch = model.history?.at(-1);
    for (const [label, value] of [
      ["Señas", model.labels.length],
      ["Prueba reservada", percent(model.test_accuracy)],
      ["Última época · validación", percent(finalEpoch?.val_accuracy)],
      ["Épocas registradas", model.history?.length || "Sin dato"],
      ["Ejemplos de prueba", model.split?.test ?? "Sin dato"],
      [
        "Última pérdida · validación",
        Number.isFinite(finalEpoch?.val_loss)
          ? finalEpoch.val_loss.toFixed(3)
          : "Sin dato",
      ],
    ]) {
      const entry = document.createElement("div");
      const term = document.createElement("dt");
      term.textContent = label;
      const definition = document.createElement("dd");
      definition.textContent = value;
      entry.append(term, definition);
      metrics.append(entry);
    }
    summary.append(metrics);
    const note = document.createElement("p");
    note.className = "help";
    note.textContent =
      model.evaluation_note ||
      "Consulta la evaluación y su separación de datos antes de interpretar los resultados.";
    summary.append(note);
    const learned = new Set(model.labels.map((label) => label.id));
    const untrained = p.labels.filter(
      (label) => label.samples > 0 && !learned.has(label.id),
    );
    if (untrained.length) {
      const warning = document.createElement("details");
      warning.className = "disclosure model-warning";
      const title = document.createElement("summary");
      title.textContent = `${untrained.length} señas con tomas todavía no están en el modelo`;
      const text = document.createElement("p");
      text.className = "help";
      text.textContent = `Aún no aprendió: ${untrained.map((label) => label.text).join(", ")}. Inclúyelas en un nuevo entrenamiento antes de probarlas.`;
      warning.append(title, text);
      summary.append(warning);
    }
  } else if (!p.model) {
    summary.textContent =
      p.model_error ||
      `Este perfil está preparado para aprender. Todavía no tiene un modelo de ${p.code}; activar la cámara no generará detecciones inventadas.`;
  }
  $('model-metrics').replaceChildren();
  if (p.model?.validation_by_class) {
    for (const item of p.model.validation_by_class) {
      const row = document.createElement('p');
      row.textContent = `${item.text} · Validación: recuperación ${(100 * item.recall).toFixed(0)}%, cobertura ${(100 * item.coverage).toFixed(0)}%, precisión confirmada ${item.precision == null ? 'sin confirmaciones' : (100 * item.precision).toFixed(0) + '%'}.`;
      $('model-metrics').append(row);
    }
  }
  if (p.model?.report) {
    const title = document.createElement('h3');
    title.textContent = 'Resultados por seña en la prueba reservada';
    $('model-metrics').append(title);
    for (const label of p.model.labels) {
      const metric = p.model.report[label.id] || p.model.report[label.text];
      if (!metric) continue;
      const row = document.createElement('p');
      row.textContent = `${label.text}: precisión ${(100 * metric.precision).toFixed(1)}% · recuperación ${(100 * metric.recall).toFixed(1)}% · F1 ${(100 * metric['f1-score']).toFixed(1)}% · ${metric.support} ejemplos`;
      $('model-metrics').append(row);
    }
    const decision = p.model.test_decisions;
    const comparison = p.model.model_comparison;
    if (comparison?.previous_validation) {
      const row = document.createElement('p');
      row.textContent = `Comparación en validación: modelo anterior ${(100 * comparison.previous_validation.accuracy).toFixed(1)}% de aciertos; versión actual ${(100 * comparison.candidate_validation.accuracy).toFixed(1)}%. ${comparison.note}`;
      $('model-metrics').append(row);
    }
    if (decision) {
      const row = document.createElement('p');
      row.textContent = `Predicciones aceptadas con el filtro: ${decision.accepted} de ${decision.evaluated}. Aciertos entre las aceptadas: ${decision.accepted_accuracy === null ? 'sin predicciones aceptadas' : (100 * decision.accepted_accuracy).toFixed(1) + '%'}. Las demás se rechazan como dudosas.`;
      $('model-metrics').append(row);
    }
    if (!p.model.preprocessing) {
      const row = document.createElement('p');
      row.textContent =
        'Modelo anterior: reúne al menos 30 ejemplos por palabra o letra (recomendado: 30–60) y reentrena para aplicar la normalización y el entrenamiento mejorado.';
      $('model-metrics').append(row);
    }
  }
  renderAlphabet();
  if (typeof renderVocabulary === 'function') renderVocabulary();
  renderJob();
  if (typeof renderStudio === 'function') renderStudio();
  if (typeof renderTeam === 'function') renderTeam();
}
// Dibuja los símbolos y su progreso y permite elegir una letra para nombrar la siguiente toma.
function renderAlphabet() {
  const p = profile(),
    alphabet = p.alphabet;
  // El perfil de frases no tiene abecedario.
  $('alphabet-panel').hidden = !alphabet && !!p.catalog;
  if (!alphabet) return;
  $('alphabet-title').textContent = `${alphabet.title} · ${p.code}`;
  $('alphabet-note').textContent = alphabet.note;
  $('alphabet-count').textContent = `${alphabet.symbols.length} entradas básicas`;
  const registered = alphabet.symbols.filter((x) => x.label_id).length;
  const trained = alphabet.symbols.filter((x) => x.trained).length;
  $('alphabet-progress').textContent =
    `${registered} / ${alphabet.symbols.length} añadidas al vocabulario · ${trained} incluidas en el modelo. Pulsa una letra para grabar sus ejemplos.`;
  const busy = addingAlphabet || batch.active || state.job?.state === 'running';
  $('add-alphabet').disabled = busy || registered === alphabet.symbols.length;
  $('add-alphabet').textContent =
    registered === alphabet.symbols.length ? 'Abecedario añadido' : 'Añadir todo el abecedario';
  $('add-all-alphabets').disabled = busy;
  $('add-alphabet-extras').disabled = busy || alphabet.extras.every((x) => x.label_id);
  $('alphabet-extras').hidden = !alphabet.extras.length;
  const buildGrid = (id, entries) => {
    $(id).replaceChildren();
    for (const entry of entries) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'letter-tile' + (entry.trained ? ' trained' : '');
      button.setAttribute('aria-pressed', String(selectedLetter === entry.symbol));
      button.setAttribute(
        'aria-label',
        `${entry.symbol}: ${entry.samples} ejemplos${entry.trained ? ', incluida en el modelo' : ''}`,
      );
      button.disabled = recording || countdown || savingDraft || batch.active;
      const symbol = document.createElement('span');
      symbol.textContent = entry.symbol;
      const count = document.createElement('small');
      count.textContent = `${entry.samples} / ${state.minimum_samples}`;
      button.append(symbol, count);
      button.addEventListener('click', () => {
        selectedLetter = entry.symbol;
        if (selectedDraft) $('sign-name').value = entry.symbol;
        renderAlphabet();
        if (typeof renderVocabulary === 'function') renderVocabulary();
        if (selectedDraft) {
          $('name-capture').scrollIntoView({ behavior: 'smooth', block: 'center' });
          $('sign-name').focus({ preventScroll: true });
        } else $('camera-workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      $(id).append(button);
    }
  };
  buildGrid('alphabet-grid', alphabet.symbols);
  buildGrid('alphabet-extra-grid', alphabet.extras);
  $('alphabet-selection').textContent = selectedLetter
    ? `Seleccionada: ${selectedLetter} · ${p.code}. Al terminar la captura, confirma ese nombre y guarda el ejemplo.`
    : 'Selecciona una letra para preparar su nombre al terminar la grabación.';
  $('clear-alphabet-selection').hidden = !selectedLetter;
  $('alphabet-source').hidden = !alphabet.source;
  if (alphabet.source) $('alphabet-source').href = alphabet.source;
}
// Solicita registrar símbolos del perfil LSM, sin crear ejemplos ficticios.
async function addAlphabet(scope, extras = false) {
  if (addingAlphabet) return;
  const chosenLanguage = language;
  addingAlphabet = true;
  renderAlphabet();
  try {
    const result = await api('/api/alphabet', { language: chosenLanguage, scope, extras });
    await refresh();
    const added = result.results
      ? result.results.reduce((total, item) => total + item.added, 0)
      : result.added;
    notice(
      `${added} letras o caracteres añadidos al vocabulario español. Ahora puedes grabar ejemplos y entrenarlos.`,
    );
  } catch (error) {
    notice(error.message, true);
  } finally {
    addingAlphabet = false;
    renderAlphabet();
  }
}

// Muestra estado, época y métricas del trabajo real de entrenamiento.
function renderJob() {
  const job = state.job;
  const versionStatus = $('model-version-pending');
  const savingModel = job?.language === language && job.state === 'running';
  const versionMessage = savingModel
    ? job.epoch >= job.epochs
      ? 'Las épocas terminaron. Seña está evaluando el modelo y lo añadirá a esta lista al guardar los resultados.'
      : `Entrenamiento en curso · ${job.epoch || 0} de ${job.epochs} épocas completadas. La versión aparecerá después de la evaluación.`
    : '';
  versionStatus.hidden = !savingModel;
  if (versionStatus.textContent !== versionMessage) versionStatus.textContent = versionMessage;
  $('job-panel').hidden = !job;
  if (!job) return;
  const code = state.profiles.find((p) => p.id === job.language)?.code || '';
  $('job-title').textContent =
    job.state === 'completed'
      ? job.activated === false
        ? `${code} · Versión guardada sin activar`
        : `${code} · Modelo listo para probar`
      : job.state === 'failed'
        ? `${code} · El entrenamiento no se completó`
        : `${code} · Época ${job.epoch || 0} de ${job.epochs || '…'}`;
  const weak = (job.result?.validation_by_class || []).filter(item =>
    item.recall < .6 || item.accepted < 2 || (item.precision || 0) < .9 || item.coverage < .25);
  $('job-description').textContent = (job.message || '') +
    (weak.length ? ` Necesitan revisión: ${weak.map(item => item.text).join(', ')}.` : '') +
    (job.data_warning ? ` ${job.data_warning}` : '');
  $('job-progress').max = job.epochs || 40;
  $('job-progress').value = job.state === 'completed' ? job.epochs || 40 : job.epoch || 0;
  $('job-metrics').textContent = job.result
    ? `Prueba reservada: ${(100 * job.result.test_accuracy).toFixed(1)}% de aciertos`
    : job.metrics
      ? `Validación: ${(100 * (job.metrics.val_accuracy || 0)).toFixed(1)}% · F1: ${job.metrics.val_macro_f1 == null ? '—' : (100 * job.metrics.val_macro_f1).toFixed(1) + '%'} · Peor letra: ${job.metrics.val_min_recall == null ? '—' : (100 * job.metrics.val_min_recall).toFixed(1) + '%'} · Pérdida: ${(job.metrics.val_loss || 0).toFixed(3)}`
      : 'Preparando el modelo…';
  const fingerprint = `${job.id}:${job.state}`;
  if (lastJobState && fingerprint !== lastJobState && job.state === 'completed') {
    if (job.language === language && typeof loadVersions === 'function' && currentView === 'training') {
      void loadVersions();
    }
    notice(
      job.activated === false
        ? job.message
        : 'Entrenamiento terminado. Abre “Probar modelo” y activa la cámara para comprobarlo.',
    );
  }
  if (lastJobState && fingerprint !== lastJobState && job.state === 'failed')
    notice(job.message, true);
  lastJobState = fingerprint;
}
// Reutiliza la consulta de estado en curso y solo vuelve a dibujar cuando cambian sus datos.
async function refresh() {
  if (stateRequest) return stateRequest;
  const accountIdentity = typeof accountState !== 'undefined' ? accountState?.user?.id : null;
  stateRequest = api('/api/state')
    .then((data) => {
      if (typeof accountState !== 'undefined' && accountIdentity !== accountState?.user?.id) return;
      // Un solo espacio LSM, también al conectar con un servidor anterior.
      data.profiles = data.profiles.filter(item => item.id === 'lsm');
      const changed = JSON.stringify(data) !== JSON.stringify(state);
      state = data;
      if (changed) render();
    })
    .finally(() => {
      stateRequest = null;
    });
  return stateRequest;
}
// Detiene la cámara, cambia el perfil y limpia estados que no deben cruzarse entre lenguas.
async function selectLanguage(id) {
  if (id === language) return;
  await stopCamera();
  language = id;
  localStorage.setItem('sena-profile', id);
  selectedLetter = null;
  batch.count = 0;
  clearHistory();
  notice('');
  render();
  if (typeof loadVersions === 'function' && currentView === 'training') await loadVersions();
}
// Traduce los modos históricos a las vistas actuales del estudio.
async function selectMode(next) {
  return navigateStudio(
    next === 'train' ? 'dataset' : next === 'guide' ? 'settings' : 'recognition',
  );
}
// Restaura el panel de reconocimiento sin inventar candidatos o confianza.
function resetResult() {
  $('result-word').textContent = profile()?.model ? 'Esperando una seña.' : 'Sin modelo activo.';
  $('result-description').textContent = profile()?.model
    ? 'Activa la cámara y realiza una de las señas entrenadas.'
    : 'Primero necesitas un modelo entrenado para esta lengua.';
  $('confidence').textContent = '—';
  $('confidence-progress').value = 0;
  $('stability').textContent = 'Esperando una secuencia';
}
// Actualiza opciones de borrado y sus requisitos según vocabulario, operación y permisos.
function renderAdmin() {
  const p = profile();
  const previous = adminLanguage === language ? $('admin-label').value : '';
  if (adminLanguage !== language) {
    $('admin-password').value = '';
    $('admin-confirm').checked = false;
    $('admin-message').textContent = '';
  }
  adminLanguage = language;
  const available = p.labels.filter((item) => item.samples + item.invalid > 0);
  $('admin-label').replaceChildren(
    makeOption('', 'Selecciona una palabra o letra'),
    ...available.map((item) =>
      makeOption(item.id, `${item.text} · ${item.samples + item.invalid} grabaciones`),
    ),
  );
  if (available.some((item) => item.id === previous)) $('admin-label').value = previous;
  else $('admin-confirm').checked = false;
  const selected = available.find((item) => item.id === $('admin-label').value);
  $('admin-target').textContent = selected
    ? `${p.code} · ${selected.text}: se retirarán ${selected.samples + selected.invalid} grabaciones del conjunto de entrenamiento.`
    : `${p.code} · Elige la palabra o letra cuyos ejemplos quieres borrar.`;
  const blocked =
    deletingRecordings || state.job?.state === 'running' || recording || countdown || batch.active;
  $('admin-label').disabled = blocked;
  $('admin-password').disabled = blocked;
  $('admin-confirm').disabled = blocked;
  $('admin-delete').disabled = blocked || !selected;
}
// Envía el borrado administrativo confirmado y actualiza el estado después de archivar ejemplos.
async function deleteRecordings(event) {
  event.preventDefault();
  if (deletingRecordings) return;
  const selectedLanguage = language,
    label = $('admin-label').value;
  const password = $('admin-password').value,
    confirmed = $('admin-confirm').checked;
  if (!label || !password || !confirmed) return;
  deletingRecordings = true;
  $('admin-password').value = '';
  renderAdmin();
  try {
    await stopCamera();
    const result = await api('/api/admin/delete-recordings', {
      language: selectedLanguage,
      label,
      password,
      confirmed,
    });
    if (language === selectedLanguage) {
      $('admin-confirm').checked = false;
      $('admin-message').textContent =
        `Se retiraron ${result.deleted} grabaciones. Se conservaron en la carpeta de recuperación. ${result.model_invalidated ? 'El modelo anterior se desactivó para que no siga reconociendo la seña borrada. Reentrena con los ejemplos restantes.' : 'Los ejemplos de esta seña no pertenecían al modelo activo.'}`;
    }
    await refresh();
  } catch (error) {
    if (language === selectedLanguage) $('admin-message').textContent = error.message;
  } finally {
    deletingRecordings = false;
    render();
  }
}
// Enumera cámaras disponibles y conserva la selección si el dispositivo sigue conectado.
async function refreshCameras() {
  if (cameraListing) return;
  cameraListing = true;
  $('refresh-cameras').disabled = true;
  try {
    if (!navigator.mediaDevices?.enumerateDevices)
      throw new Error(
        'Este navegador no permite consultar las cámaras. Usa la dirección local y permite el acceso a la cámara.',
      );
    const selected = $('camera-device').value;
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter(
      (device) => device.kind === 'videoinput',
    );
    const active = stream?.getVideoTracks()[0]?.getSettings().deviceId;
    $('camera-device').replaceChildren(
      makeOption('', 'Cámara predeterminada'),
      ...devices.map((device, index) =>
        makeOption(device.deviceId, device.label || `Cámara ${index + 1}`),
      ),
    );
    const choice = active || selected;
    if (devices.some((device) => device.deviceId === choice)) $('camera-device').value = choice;
    $('camera-device-status').textContent = devices.length
      ? `${devices.length} cámara(s) disponible(s). ${devices.some((device) => !device.label) ? 'Activa la cámara para mostrar sus nombres.' : 'Selecciona la que quieras usar.'}`
      : 'No hay cámaras visibles para el navegador. Conecta una cámara y permite el acceso.';
    if (active && !devices.some((device) => device.deviceId === active)) {
      await stopCamera();
      notice('La cámara activa se desconectó. Selecciona otra y actívala.', true);
    }
  } catch (error) {
    $('camera-device-status').textContent = error.message;
  } finally {
    cameraListing = false;
    $('refresh-cameras').disabled = cameraStarting;
  }
}
// Solicita permiso, abre la cámara seleccionada y crea su sesión de procesamiento en el servidor.
async function startCamera() {
  if (session || cameraStarting) return;
  if (state?.job?.state === 'running') {
    notice('Espera a que termine el entrenamiento para activar la cámara.', true);
    return;
  }
  if (!$('shared-camera-consent').checked) {
    const dialog = $('camera-consent-dialog');
    $('camera-consent-description').textContent = state?.user?.local
      ? 'Seña procesará las imágenes de tu cámara en esta computadora. Las imágenes no se guardan.'
      : 'Seña enviará imágenes de tu cámara al servidor para reconocer las señas. Las imágenes no se guardan.';
    if (!dialog.open) dialog.showModal();
    return;
  }
  notice('');
  cameraStarting = true;
  $('start-camera').disabled = true;
  $('camera-device').disabled = true;
  const mark = ++generation;
  let previewReady = !!stream;
  const video = $('camera');
  $('retry-camera-connection').hidden = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('La cámara necesita HTTPS o localhost. Abre la dirección segura de Seña.');
    }
    const deviceId = $('camera-device').value;
    if (!stream) {
      const acquired = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }),
        },
        audio: false,
      });
      if (mark !== generation) {
        acquired.getTracks().forEach((track) => track.stop());
        return;
      }
      stream = acquired;
      acquired.getVideoTracks()[0].addEventListener(
        'ended',
        () => {
          if (stream === acquired) {
            void stopCamera();
            notice('La cámara se desconectó. Selecciona otra cámara.', true);
          }
        },
        { once: true },
      );
      video.muted = true;
      video.playsInline = true;
      video.srcObject = stream;
      video.hidden = false;
      $('camera-placeholder').hidden = true;
      $('stop-camera').disabled = false;
      $('camera-state').textContent = 'Abriendo video…';
      let playbackTimeout;
      try {
        await Promise.race([
          video.play(),
          new Promise((_, reject) => {
            playbackTimeout = setTimeout(() => reject(new Error(
              'El navegador no entregó video. Prueba con otra cámara en Configuración.',
            )), 8000);
          }),
        ]);
      } finally {
        clearTimeout(playbackTimeout);
      }
      if (mark !== generation) return;
      previewReady = true;
    }
    $('camera-state').textContent = 'Conectando con el servidor…';
    $('hands-status').textContent = 'Preparando la detección…';
    $('capture-instruction').textContent = 'La vista previa está activa. Conectando la detección.';
    if (!state?.token && typeof bootstrapAccounts === 'function') await bootstrapAccounts();
    const camera = deviceId ? await cameraFingerprint(deviceId) : '';
    if (mark !== generation) return;
    const payload = {
      language,
      participant: $('capture-participant').value.trim(),
      camera,
      quality_gate: true,
      shared_consent: $('shared-camera-consent').checked,
    };
    const openingToken = state?.token;
    const openingUser = state?.user?.id;
    let created;
    try {
      created = await api('/api/session', payload);
    } catch (error) {
      if (error.code !== 'csrf_mismatch' || mark !== generation) throw error;
      // El servidor rechazó la solicitud antes de crear la sesión de cámara.
      await refresh();
      if (mark !== generation) return;
      if (!state?.token || state.token === openingToken || state.user?.id !== openingUser) throw error;
      created = await api('/api/session', {
        ...payload,
        shared_consent: $('shared-camera-consent').checked,
      });
    }
    if (mark !== generation) {
      await api('/api/close', { session: created.session });
      return;
    }
    session = created.session;
    $('camera-state').textContent = 'Preparando detección…';
    $('capture-instruction').textContent =
      mode === 'train'
        ? 'Pulsa “Grabar una seña”. Le pondrás nombre al terminar.'
        : profile()?.model
          ? 'Realiza una seña dentro del encuadre.'
          : 'Vista previa · Esta lengua todavía no tiene modelo.';
    // Batería, ahorro de energía u OneDrive: avisar por qué esta PC puede ir lenta.
    const slow = state?.performance_warnings || [];
    notice(slow.length ? `Puede ir lento: ${slow.join(' ')}` : '');
    sendFrame(mark);
    await refreshCameras();
  } catch (error) {
    if (mark !== generation) return;
    if (previewReady && !session) {
      $('camera-state').textContent = 'Vista previa · sin detección';
      $('capture-instruction').textContent = 'La cámara está encendida. Reintenta conectar la detección.';
      $('retry-camera-connection').hidden = false;
      $('hands-status').textContent = error.message;
      notice(`No se pudo conectar la detección. ${error.message}`, true);
      return;
    }
    await stopCamera();
    const reason = {
      NotAllowedError: 'Permite la cámara para este sitio y para tu navegador en los ajustes del dispositivo.',
      OverconstrainedError: 'La cámara seleccionada no está disponible. Elige otra en Configuración.',
      NotFoundError: 'No se encontró una cámara disponible. Revisa la cámara en Configuración.',
      NotReadableError: 'No se pudo abrir la cámara. Cierra otras aplicaciones o pestañas que puedan estar usándola.',
      AbortError: 'El navegador interrumpió la apertura de la cámara. Vuelve a intentarlo.',
    };
    notice(reason[error.name] || error.message || 'No se pudo reproducir el video de la cámara.', true);
  } finally {
    cameraStarting = false;
    render();
  }
}
// Cancela cuentas atrás y tandas, apaga pistas y libera la sesión de cámara remota.
async function stopCamera() {
  if (typeof resetAccessibleSpeech === 'function') resetAccessibleSpeech();
  const consentDialog = $('camera-consent-dialog');
  if (consentDialog.open) consentDialog.close();
  if (typeof resetSpellingPause === 'function') resetSpellingPause();
  clearHandRig();
  batch.stop();
  ++generation;
  clearTimeout(timer);
  countdown = false;
  recording = false;
  frameReady = false;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  $('camera').srcObject = null;
  $('camera').hidden = true;
  $('camera-placeholder').hidden = false;
  if ($('quality-message'))
    $('quality-message').textContent = 'Activa la cámara para comprobar el encuadre.';
  $('stop-camera').disabled = true;
  $('retry-camera-connection').hidden = true;
  $('record').disabled = true;
  $('record').textContent = 'Grabar una seña';
  $('camera-state').textContent = 'Cámara apagada';
  $('capture-instruction').textContent = 'La cámara se activa solo cuando tú lo decides.';
  $('frame-progress').value = 0;
  $('frame-counter').textContent = '0 / 30';
  $('hands-status').textContent = 'Tu mano derecha aparecerá a la derecha.';
  const previous = session;
  session = null;
  if (previous) {
    try {
      await api('/api/close', { session: previous });
    } catch (_) {}
  }
  if (state) render();
}
// Detección en el dispositivo: carga MediaPipe la primera vez (mientras tanto se
// usa el servidor) y, si falla, vuelve al servidor sin interrumpir la cámara.
let localTrackingAverage = 0;
let localTrackingFrames = 0;
// Promedio de lo que tarda el servidor cuando detecta las manos él mismo.
let serverTrackingAverage = 0;
let serverTrackingFrames = 0;
// Computadora lenta: si el servidor tarda más que esto por cuadro (≈7 cuadros/s),
// en «Automática» la detección de manos pasa al navegador (usa la tarjeta gráfica).
const SERVER_SLOW_MS = 130;
async function localTrackingFrame(canvas) {
  if (!senaLocalTracker.ready) {
    if (!senaLocalTracker.loading && !senaLocalTracker.failed) {
      $('local-tracking-status').textContent = 'Preparando la detección en este dispositivo…';
      senaLocalTracker.load().then(ok => {
        $('local-tracking-status').textContent = ok
          ? 'Detección en este dispositivo activa: solo viajan los puntos de las manos.'
          : `No se pudo detectar en este dispositivo (${senaLocalTracker.failed?.message || 'error'}); se usa el servidor.`;
      });
    }
    return null;
  }
  try {
    const local = await senaLocalTracker.detect(canvas, canvas.width, canvas.height);
    localTrackingAverage = localTrackingAverage ? .8 * localTrackingAverage + .2 * local.ms : local.ms;
    localTrackingFrames += 1;
    // En equipos muy lentos, el modelo ligero del cuerpo (las manos no cambian).
    senaLocalTracker.setLight(localTrackingAverage > 120);
    // Celular de gama baja: si aun con el modelo ligero tarda más de 250 ms por
    // fotograma, el servidor (≈80 ms) da más fotogramas por segundo. Solo en «Automática».
    // Si se conoce lo que tarda el servidor, gana el más rápido de los dos.
    const limit = serverTrackingAverage ? Math.max(serverTrackingAverage, 120) : 250;
    // Muy lento (más del triple): volver al servidor tras 3 cuadros; si no, tras 12.
    const needed = localTrackingAverage > 3 * limit ? 3 : 12;
    if (SenaLocalTracker.preference() === 'auto' && localTrackingFrames >= needed && localTrackingAverage > limit) {
      senaLocalTracker.failed = new Error('este dispositivo tarda demasiado');
      $('local-tracking-status').textContent = `Este dispositivo tarda ${Math.round(localTrackingAverage)} ms por fotograma; se usa el servidor para detectar.`;
    }
    return local;
  } catch (error) {
    senaLocalTracker.failed = error;
    $('local-tracking-status').textContent = 'La detección en este dispositivo falló; se usa el servidor.';
    return null;
  }
}
// Captura un fotograma conservando proporción y calidad, lo procesa y programa el siguiente sin solapar envíos.
async function sendFrame(mark, failures = 0, waitingSince = null) {
  if (!stream || mark !== generation || !session) return;
  const started = performance.now();
  try {
    const video = $('camera');
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      if (started - (waitingSince ?? started) >= 8000)
        throw new Error('La cámara está abierta, pero el navegador no está entregando video. Prueba otra cámara en Configuración.');
      timer = setTimeout(() => sendFrame(mark, failures, waitingSince ?? started), 100);
      return;
    }
    const canvas = $('frame-canvas');
    const scale = Math.min(640 / video.videoWidth, 480 / video.videoHeight, 1);
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    const payload = {
      session,
      confirmation_ack: lastConfirmationId,
      expected_label: $('expected-label').value || null,
      show_hand_rig: $('show-hand-rig').checked,
      mode: mode === 'test' && $('snapshot-mode').checked ? 'preview' : mode,
      // Equilibrado por omisión: en la simulación con 6 personas, Sensible confirmó 2–5 señas
      // más pero se equivocó en 4–6 más (precisión 94 % → 90 %); en las grabaciones reales
      // solo añadió «D» equivocadas. Sensible sigue disponible en Configuración.
      sensitive: (localStorage.getItem('sena-confirmation') || 'balanced') === 'sensitive',
      strict: localStorage.getItem('sena-confirmation') === 'strict',
      // Presentación LIA: el modelo solo elige entre las señas de la frase (Y se omite).
      vocabulary: localStorage.getItem('sena-confirmation') === 'presentation' ? SENA_PRESENTATION_SIGNS : null,
      // Un ejercicio de Matemáticas espera un número: el servidor usa el modelo de números.
      math: typeof mathReadingActive === 'function' && mathReadingActive(),
    };
    payload.lia_presentation = typeof currentView !== 'undefined' && currentView === 'translator'
      && payload.mode === 'test' && $('lia-presentation-mode')?.checked === true;
    // Celulares y equipos modestos: la mano se detecta aquí y solo viajan los puntos.
    const local = !payload.lia_presentation && mode === 'test' && !$('snapshot-mode').checked && typeof SenaLocalTracker !== 'undefined'
      && SenaLocalTracker.wanted() ? await localTrackingFrame(canvas) : null;
    if (local) {
      payload.points = local.points;
      payload.client_tracking_ms = Math.round(local.ms);
    } else {
      payload.image = canvas.toDataURL('image/jpeg', 0.82).split(',')[1];
    }
    const result = await api('/api/frame', payload);
    if (mark !== generation) return;
    if (failures) notice('Conexión recuperada.');
    drawHandRig(result.hand_rig, canvas.width, canvas.height, result.body_rig);
    const quality = result.quality;
    if (quality) {
      $('quality-status').dataset.quality = quality.usable ? 'good' : 'poor';
      $('quality-message').textContent = quality.message;
    }
    // Total del navegador y, aparte, lo que tardó el servidor: si el total es mucho
    // mayor, el cuello de botella está en el navegador o en la red, no en el modelo.
    const serverMs = result.timings_ms?.total;
    if (!local && serverMs != null && mode === 'test' && typeof SenaLocalTracker !== 'undefined') {
      serverTrackingAverage = serverTrackingAverage ? .85 * serverTrackingAverage + .15 * serverMs : serverMs;
      serverTrackingFrames += 1;
      if (SenaLocalTracker.preference() === 'auto' && !SenaLocalTracker.promoted && !senaLocalTracker.failed
          && serverTrackingFrames >= 20 && serverTrackingAverage > SERVER_SLOW_MS) {
        SenaLocalTracker.promoted = true;
        $('local-tracking-status').textContent = `El servidor tarda ${Math.round(serverTrackingAverage)} ms por fotograma; la detección de manos pasa a este equipo.`;
      }
    }
    const handsMs = local ? null : (result.timings_ms?.tracking ?? 0) + (result.timings_ms?.recovery ?? 0);
    $('frame-latency').textContent = `${Math.round(performance.now() - started)} ms`
      + (local ? ` · manos en este equipo ${Math.round(local.ms)} ms` : '')
      + (serverMs != null ? ` · servidor ${Math.round(serverMs)} ms` + (handsMs ? ` (manos ${Math.round(handsMs)})` : '') : '')
      + (result.light_mode && !local ? ' · modo rápido' : '');
    if (result.phase === 'capture-interrupted') {
      recording = false;
      countdown = false;
      batch.stop();
      $('capture-instruction').textContent = result.capture_error;
      notice(result.capture_error, true);
      render();
    }
    if (result.phase === 'waiting-for-hands')
      $('capture-instruction').textContent = 'Esperando buen encuadre para iniciar la toma…';
    if (!frameReady) {
      frameReady = true;
      render();
    }
    $('camera-state').textContent = result.phase === 'tracking-gap' ? 'Recuperando seguimiento…'
      : result.hands ? (quality?.usable ? (result.tracking_recovered ? 'Seguimiento recuperado' : 'Manos visibles') : 'Revisando encuadre')
        : 'Buscando manos';
    $('hands-status').textContent = result.hands
      ? 'Manos detectadas · Mantén el movimiento natural.'
      : 'Encuadra la mano que hace la seña, incluida la muñeca.';
    const count = recording ? result.captured : result.buffer;
    $('frame-progress').max = state.sequence_length;
    $('frame-progress').value = count;
    $('frame-counter').textContent = `${count} / ${state.sequence_length}`;
    if (result.draft_id) {
      selectedDraft = result.draft_id;
      recording = false;
      if (batch.active) {
        const serial = batch.serial;
        const progress = batch.complete(result.draft_id, serial);
        renderBatchCounter();
        if (progress && !progress.done && batch.current(serial)) {
          if (mark !== generation) return;
          notice(
            `La siguiente toma empieza en ${batchPause} segundos.`,
          );
          void recordExample(true, serial);
        } else if (progress && !progress.done && batch.paused) {
          await refresh();
          notice(`Tanda pausada. Conservas ${batch.count}/${batch.limit} tomas completas.`);
        } else {
          await stopCamera();
          await refresh();
          notice(
            'Tanda completa. Ponles nombre en Grabaciones pendientes.',
          );
          $('name-capture').scrollIntoView({ behavior: 'smooth', block: 'center' });
          $('sign-name').focus({ preventScroll: true });
          return;
        }
      } else {
        await stopCamera();
        await refresh();
        notice(
          result.capture_warning ||
            'Grabación completa. Escribe qué significa y pulsa “Guardar e integrar”.',
        );
        $('name-capture').scrollIntoView({ behavior: 'smooth', block: 'center' });
        $('sign-name').focus({ preventScroll: true });
        return;
      }
    }
    const spelling = typeof currentView !== 'undefined' && currentView === 'deletreo';
    if (mode === 'test' && !$('snapshot-mode').checked && (spelling || !result.inference_skipped || result.confirmed)) showPrediction(result);
  } catch (error) {
    if (mark !== generation) return;
    // No reenviar la misma imagen ni reintentar capturas: el servidor podría
    // haber recibido el fotograma aunque se haya perdido su respuesta.
    if (error.networkFailure && !recording && !countdown && !batch.active && failures < 3) {
      frameReady = false;
      if (typeof resetSpellingPause === 'function') resetSpellingPause();
      clearHandRig();
      $('camera-state').textContent = 'Reconectando…';
      notice(`Se interrumpió la conexión. Reintentando ${failures + 1}/3…`, true);
      timer = setTimeout(() => sendFrame(mark, failures + 1), 500 * (failures + 1));
      return;
    }
    if ((error.status >= 500 || error.requestTimeout) && !recording && !countdown && !batch.active) {
      const previous = session;
      session = null;
      frameReady = false;
      clearHandRig();
      $('camera-state').textContent = 'Vista previa · sin detección';
      $('capture-instruction').textContent = 'La cámara está encendida. Reintenta conectar la detección.';
      $('retry-camera-connection').hidden = false;
      notice(`La detección se detuvo. ${error.message}`, true);
      render();
      try { await api('/api/close', {session: previous}); } catch (_) {}
      return;
    }
    notice(error.networkFailure
      ? 'Se perdió la conexión con el servidor. Vuelve a activar la cámara.'
      : error.message, true);
    // Cerrar la sesión también descarta cualquier captura parcial en el servidor.
    await stopCamera();
    return;
  }
  if (mark === generation)
    timer = setTimeout(
      () => sendFrame(mark),
      Math.max(0, 1000 / state.target_fps - (performance.now() - started)),
    );
}
// Presenta aceptación o rechazo y añade solamente confirmaciones estables al historial y la voz.
function showPrediction(result) {
  if (!profile().model) {
    resetResult();
    return;
  }
  if (typeof currentView !== 'undefined' && currentView === 'deletreo') {
    showSpellingPrediction(result);
    return;
  }
  if (result.phase === 'tracking-gap') return;
  if (!result.lia_presentation && typeof handleAccessibleSpeech === 'function') handleAccessibleSpeech(result);
  const trial = $('expected-label').value;
  if (trial && !result.inference_skipped && (result.rejection_code || result.candidate)) {
    const proposed = result.alternatives?.[0]?.text || result.candidate?.text || '—';
    const outcome = result.rejection_code || result.phase;
    const key = JSON.stringify([trial, proposed, outcome]);
    const row = trialDiagnostics.get(key) || {
      expected: profile().model.labels.find(l => l.id === trial)?.text || trial,
      proposed, outcome, windows: 0,
    };
    row.windows++;
    trialDiagnostics.set(key,row);
    $('download').disabled = false;
  }
  // Regla: nunca mostrar «la seña más parecida». Las coincidencias quedan solo
  // como diagnóstico para administración; el público ve la seña confirmada o
  // «Seña no encontrada».
  const adminView = typeof state !== 'undefined' && state?.user?.studio_admin;
  renderAlternatives(adminView ? (result.alternatives || []) : []);
  const visibleProposal = result.candidate || result.confirmed;
  $('confidence').textContent = visibleProposal && !result.lia_presentation ? `${(100 * result.confidence).toFixed(1)}%` : '—';
  $('confidence-progress').value = visibleProposal && !result.lia_presentation ? 100 * result.confidence : 0;
  $('stability').textContent = result.lia_presentation ? 'Ensayo de la frase completa' : `${result.stability} / ${result.stability_required || 5} confirmaciones estables`;
  // Sin coincidencia clara se dice «Seña no encontrada», nunca la seña más
  // parecida. Se espera ≈1 s (8 ventanas seguidas): a mitad de una seña es
  // normal que algunas ventanas aún no coincidan.
  const unmatched = result.hands && !result.candidate && !result.confirmed && (result.proposed_candidate || result.rejection_code);
  showPrediction.unmatched = unmatched ? (showPrediction.unmatched || 0) + 1 : 0;
  if (result.candidate || result.confirmed) {
    // Frase de varias señas esperando a que termine: no se muestra como confirmada
    // (todavía no se lee en voz alta ni entra a la conversación).
    const phraseWaiting = !result.confirmed && result.phrase_wait != null;
    $('result-word').textContent = (result.confirmed || result.phase === 'held')
      ? (result.confirmed || result.candidate).text
      : phraseWaiting ? `«${result.candidate.text}» en curso…`
      : (result.stability >= 2 ? sessionConfirmedText(result) : 'Observando el gesto…');
    $('result-description').textContent =
      result.rejection_reason ||
      (result.confirmed
        ? (result.math ? 'Número confirmado.' : 'Seña confirmada y añadida a tu sesión.')
        : result.phase === 'held'
          ? 'Puedes hacer otra seña sin retirar la mano.'
        : 'Coincidencia provisional. Esperando estabilidad para confirmar.');
  } else {
    $('result-word').textContent = result.hands
      ? (showPrediction.unmatched >= 8 ? 'Seña no encontrada' : 'Observando el gesto…')
      : 'Esperando tus manos…';
    $('result-description').textContent =
      result.rejection_reason || 'Haz una seña del vocabulario entrenado y espera la confirmación.';
  }
  if (result.confirmed && (!result.confirmation_id || result.confirmation_id !== lastConfirmationId)) {
    if (result.confirmation_id) lastConfirmationId = result.confirmation_id;
    const expected = $('expected-label').value;
    if (expected) {
      checks++;
      if (expected === result.confirmed.id) correct++;
    }
    history.push({
      ...result.confirmed,
      confidence: result.confirmed_confidence ?? result.confidence,
      expected,
      time: new Date().toISOString(),
    });
    if (typeof animateUI === 'function') animateUI($('result-word'), 400);
    lastSpoken = result.confirmed.text;
    $('speak').disabled = !('speechSynthesis' in window);
    // En conversación continua la voz lee la frase completa al cerrarla (configurable).
    const speakEachSign = typeof transcriptSpeaksEachSign !== 'function' || transcriptSpeaksEachSign();
    if ('speechSynthesis' in window && speakEachSign && typeof handleAccessibleSpeech !== 'function') speak();
    // Las respuestas de Matemáticas no se agregan a la conversación.
    if (result.lia_presentation) {
      if (typeof transcriptAddSign === 'function' && typeof transcriptFinish === 'function') {
        transcriptFinish();
        transcriptAddSign(result.confirmed, null);
        transcriptFinish(result.confirmed.text);
      }
    } else if (result.math) { /* solo el ejercicio */ }
    else if (typeof transcriptAddSign === 'function') transcriptAddSign(result.confirmed, result.confirmed_confidence ?? result.confidence);
    else if (typeof publishRecognizedSign === 'function') void publishRecognizedSign(result.confirmed.text, result.confirmed_confidence ?? result.confidence);
    renderHistory();
    // Avisa a otras partes (retos de Aprendizaje) sin acoplarlas al reconocimiento.
    if (typeof document !== 'undefined' && typeof CustomEvent === 'function')
      document.dispatchEvent(new CustomEvent('sena:confirmed', { detail: result.confirmed }));
  }
}
// Dibuja las confirmaciones y actualiza aciertos comprobados y exportación de sesión.
function renderHistory() {
  $('history').replaceChildren();
  for (const item of history.slice(-12)) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = item.text;
    $('history').append(chip);
  }
  $('history-empty').hidden = history.length > 0;
  $('practice-score').textContent = `${correct} / ${checks} aciertos`;
  $('download').disabled = !history.length && !trialDiagnostics.size;
}
// Limpia historial, estadísticas locales y resultado visible de reconocimiento.
function clearHistory() {
  trialDiagnostics.clear();
  history = [];
  checks = correct = 0;
  lastSpoken = null;
  $('speak').disabled = true;
  renderHistory();
  resetResult();
}
// Espera la preparación elegida y solicita una toma completa, comprobando cancelaciones de tanda.
async function recordExample(automatic = false, serial = null) {
  if (
    !stream ||
    !frameReady ||
    recording ||
    countdown ||
    (automatic ? !batch.current(serial) : selectedDraft || batch.active)
  )
    return;
  countdown = true;
  render();
  const mark = generation;
  try {
    for (let n = automatic ? batchPause : Number($('capture-countdown').value); n > 0; n--) {
      if (mark !== generation || (automatic && !batch.current(serial))) return;
      $('record').textContent = `Prepárate… ${n}`;
      $('capture-instruction').textContent = `La grabación empieza en ${n}…`;
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    if (mark !== generation || (automatic && !batch.current(serial))) return;
    await api('/api/capture', {
      session,
      consecutive: automatic,
      batch_id: automatic ? `batch-${batch.serial}` : '',
    });
    if (mark !== generation || (automatic && !batch.active)) return;
    recording = true;
    $('record').textContent = 'Grabando…';
    $('capture-instruction').textContent = (profile()?.frame_stride || 1) > 1
      ? 'Haz la frase completa ahora (≈6 s) y vuelve a bajar las manos.'
      : 'Haz la seña completa ahora.';
  } catch (error) {
    notice(error.message, true);
    if (automatic) await stopCamera();
  } finally {
    if (mark === generation) {
      countdown = false;
      render();
    }
  }
}
// Muestra completas/objetivo en la cámara y mantiene su etiqueta accesible.
function renderBatchCounter() {
  const visible = mode === 'train' && batch.limit > 0 && (batch.active || batch.count > 0);
  const counter = $('batch-counter');
  counter.hidden = !visible;
  counter.textContent = `${batch.count}/${batch.limit}`;
  counter.setAttribute('aria-label', `${batch.count} de ${batch.limit} tomas completas`);
  $('camera-state').hidden = visible;
}
// Valida tamaño y pausa y comienza la primera captura de una tanda consecutiva.
async function startContinuous() {
  if (!stream || !frameReady || recording || countdown || batch.active || savingDraft) return;
  try {
    const pause = Number($('batch-pause').value);
    if (!Number.isInteger(pause) || pause < 1 || pause > 10)
      throw new Error('Elige una pausa de 1 a 10 segundos.');
    batchPause = pause;
    const serial = batch.start(Number($('batch-limit').value));
    renderBatchCounter();
    notice(
      'Tanda iniciada. Repite la seña después de cada cuenta atrás; podrás nombrar las tomas al terminar.',
    );
    await recordExample(true, serial);
  } catch (error) {
    notice(error.message, true);
  } finally {
    render();
  }
}
// Pausa entre tomas o al terminar la actual y reanuda conservando el progreso.
async function toggleContinuousPause() {
  if (!batch.active) return;
  if (batch.paused) {
    if (recording || countdown) return;
    const serial = batch.resume();
    render();
    notice('Tanda reanudada. Prepárate para la siguiente toma.');
    await recordExample(true, serial);
  } else {
    batch.pause();
    render();
    notice(recording
      ? 'La toma actual terminará y la tanda quedará pausada.'
      : `Tanda pausada. Conservas ${batch.count}/${batch.limit} tomas completas.`);
  }
}
// Cierra la cámara y conserva las tomas completas pendientes de nombrar.
async function stopContinuous() {
  await stopCamera();
  await refresh();
  notice(
    'Tanda detenida. Ponles nombre en Grabaciones pendientes; la toma incompleta se descartó.',
  );
}
// Integra una toma pendiente con su significado en el vocabulario del perfil seleccionado.
async function saveNamedCapture(event) {
  event.preventDefault();
  if (!selectedDraft || savingDraft) return;
  const name = $('sign-name').value.trim();
  if (!name) return notice('Escribe el nombre o significado de la seña.', true);
  const capturedLanguage = language,
    draft = selectedDraft;
  savingDraft = true;
  render();
  try {
    const result = await api('/api/capture/save', {
      language: capturedLanguage,
      draft_id: draft,
      name,
    });
    selectedDraft = null;
    await refresh();
    if (language === capturedLanguage)
      notice(
        `“${result.label.text}” se integró al vocabulario de ${profile().code}. Puedes grabar más ejemplos con ese nombre y actualizar el modelo al completar los requisitos.`,
      );
  } catch (error) {
    notice(error.message, true);
  } finally {
    savingDraft = false;
    render();
  }
}
// Conserva una lista fija para no incluir tomas que lleguen durante el guardado.
async function saveAllCaptures() {
  if (savingDraft || batch.active || state.job?.state === 'running') return;
  const name = $('sign-name').value.trim();
  if (!name) return notice('Escribe la palabra o letra para estas tomas.', true);
  const capturedLanguage = language;
  const drafts = [...(profile().drafts || [])];
  if (!drafts.length || !$('name-capture').reportValidity()) return;
  savingDraft = true;
  let saved = 0;
  render();
  try {
    for (const draft of drafts) {
      await api('/api/capture/save', {language: capturedLanguage, draft_id: draft.id, name});
      saved++;
      $('save-all-captures').textContent = `Guardando ${saved}/${drafts.length}…`;
    }
    await refresh();
    notice(`Se guardaron ${saved} tomas en “${name}”.`);
  } catch (error) {
    await refresh().catch(() => {});
    if (language === capturedLanguage) $('sign-name').value = name;
    notice(`Se guardaron ${saved} de ${drafts.length} en “${name}”. Las restantes siguen pendientes. ${error.message}`, true);
  } finally {
    savingDraft = false;
    render();
  }
}
// Retira una toma pendiente sin incorporarla al entrenamiento.
async function discardCapture() {
  if (!selectedDraft || savingDraft) return;
  savingDraft = true;
  render();
  try {
    await api('/api/capture/discard', { language, draft_id: selectedDraft });
    selectedDraft = null;
    await refresh();
    notice('Grabación descartada. Ya puedes activar la cámara y repetirla.');
  } catch (error) {
    notice(error.message, true);
  } finally {
    savingDraft = false;
    render();
  }
}

// Cierra la cámara y solicita entrenar las clases y estrategia elegidas.
async function trainModel() {
  const epochs = Number($('epochs').value);
  if (!Number.isInteger(epochs) || epochs < 5 || epochs > 200)
    return notice('Elige entre 5 y 200 épocas.', true);
  $('train-model').disabled = true;
  try {
    await stopCamera();
    await api('/api/train', {
      language,
      epochs,
      labels: selectedTrainingClasses(profile()).map((x) => x.id),
      strategy: $('training-strategy').value,
      synthetic_mode: $('training-data-mode').value,
      synthetic_ratio: Number($('training-synthetic-ratio').value) || 1,
    });
    notice(
      'Entrenamiento iniciado. El progreso aparecerá debajo; puedes dejar esta página abierta.',
    );
    await refresh();
  } catch (error) {
    notice(error.message, true);
    render();
  }
}
const automaticSpeech = new SenaSpeechQueue(window.speechSynthesis, window.SpeechSynthesisUtterance,
  error => {
    const message = senaSpeechErrorMessage(error);
    notice(message, true);
    if ($('voice-test-status')) $('voice-test-status').textContent = message;
  });
senaUnlockSpeech(automaticSpeech);
// Configuración → Audio → «Probar voz»: comprueba el sonido sin hacer una seña.
function testVoice() {
  if (!window.speechSynthesis) {
    $('voice-test-status').textContent = 'Este navegador no tiene voz. Usa Chrome o Edge actualizados.';
    return;
  }
  automaticSpeech.enqueue('Hola, la voz de Seña funciona.', profile()?.locale || 'es-MX');
  const voice = automaticSpeech.lastVoice;
  const off = $('transcript-voice')?.value === 'off' ? ' Ojo: «Leer en voz alta» está en «No leer», así que las señas no se leerán.' : '';
  $('voice-test-status').textContent = (voice
    ? `Probando con la voz «${voice.name}»${voice.localService ? '' : ' (en línea: necesita internet)'}. Si no escuchas nada, sube el volumen.`
    : 'Probando con la voz predeterminada del navegador. Si no escuchas nada, sube el volumen o instala una voz en español.') + off;
}
$('voice-test')?.addEventListener('click', testVoice);
// Añade la última confirmación a la cola de voz con el idioma del perfil.
function speak() {
  if (lastSpoken) automaticSpeech.enqueue(lastSpoken, profile().locale);
}
$('start-camera').addEventListener('click', startCamera);
$('retry-camera-connection').addEventListener('click', startCamera);
$('camera-consent-cancel').addEventListener('click', () => $('camera-consent-dialog').close());
$('camera-consent-accept').addEventListener('click', () => {
  $('shared-camera-consent').checked = true;
  $('camera-consent-dialog').close();
  void startCamera();
});
$('admin-delete-form').addEventListener('submit', deleteRecordings);
$('admin-label').addEventListener('change', () => {
  $('admin-confirm').checked = false;
  $('admin-message').textContent = '';
  renderAdmin();
});
$('refresh-cameras').addEventListener('click', refreshCameras);
$('camera-device').addEventListener('change', async () => {
  if (stream) {
    await stopCamera();
    await startCamera();
  }
});
if (navigator.mediaDevices?.addEventListener)
  navigator.mediaDevices.addEventListener('devicechange', refreshCameras);
refreshCameras();
$('stop-camera').addEventListener('click', stopCamera);
$('record').addEventListener('click', () => recordExample());
$('start-batch').addEventListener('click', startContinuous);
$('stop-batch').addEventListener('click', stopContinuous);
$('pause-batch').addEventListener('click', toggleContinuousPause);
// Usa Espacio para pausar o continuar Dataset sin interferir con escritura, diálogos ni otras vistas.
function capturePauseShortcut(event) {
  if (event.code !== 'Space' || event.repeat || event.defaultPrevented ||
      event.ctrlKey || event.altKey || event.metaKey || event.shiftKey ||
      currentView !== 'dataset' || !batch.active || document.querySelector('dialog[open]')) return;
  if (event.target?.closest('input, textarea, select, button, a, [contenteditable]:not([contenteditable="false"]), [role="textbox"]')) return;
  event.preventDefault();
  void toggleContinuousPause();
}
document.addEventListener('keydown', capturePauseShortcut);
$('add-alphabet').addEventListener('click', () => addAlphabet('language'));
$('add-all-alphabets').addEventListener('click', () => addAlphabet('all'));
$('add-alphabet-extras').addEventListener('click', () => addAlphabet('language', true));
$('clear-alphabet-selection').addEventListener('click', () => {
  selectedLetter = null;
  renderAlphabet();
  if (typeof renderVocabulary === 'function') renderVocabulary();
});
$('name-capture').addEventListener('submit', saveNamedCapture);
$('discard-capture').addEventListener('click', discardCapture);
$('save-all-captures').addEventListener('click', saveAllCaptures);
$('draft-picker').addEventListener('change', () => {
  selectedDraft = $('draft-picker').value;
  render();
});
$('train-model').addEventListener('click', trainModel);
$('clear-history').addEventListener('click', async () => {
  clearHistory();
  if (session) {
    try {
      await api('/api/reset', { session });
    } catch (e) {
      notice(e.message, true);
    }
  }
});
$('speak').addEventListener('click', speak);
$('download').addEventListener('click', () => {
  const blob = new Blob(
    [
      JSON.stringify(
        { language, name: profile().name, records: history, checked: checks, correct, diagnostics: [...trialDiagnostics.values()] },
        null,
        2,
      ),
    ],
    { type: 'application/json' },
  );
  const url = URL.createObjectURL(blob),
    link = document.createElement('a');
  link.href = url;
  link.download = `sesion-${language}-${Date.now()}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
for (const tab of document.querySelectorAll('[data-mode]'))
  tab.addEventListener('click', () => selectMode(tab.dataset.mode));
document.addEventListener('visibilitychange', () => {
  if (document.hidden && stream) stopCamera();
});
window.addEventListener('pagehide', () => {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (session) void fetch('/api/close', {
    method: 'POST', keepalive: true,
    headers: {'Content-Type': 'application/json', 'X-LSM-Token': state?.token || ''},
    body: JSON.stringify({session}),
  }).catch(() => {});
});
window.addEventListener('DOMContentLoaded', () => {
  bootstrapAccounts().catch(error => notice(error.message, true));
  setInterval(() => {
    if (accountState?.user && !stream && !cameraStarting) refresh().catch(error => notice(error.message, true));
  }, 4000);
});

// The server detects the mirrored image; do not mirror these coordinates again.
const handRigEdges = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
  [13,17],[0,17],[17,18],[18,19],[19,20]];
const bodyRigEdges = [[7,2],[2,0],[0,5],[5,8],[11,12],[11,23],[12,24],[23,24]];
let handRigExpiry;
const HAND_RIG_HOLD_MS = 850;
// Borra el dibujo y cancela su vencimiento para no dejar puntos antiguos sobre la cámara.
function clearHandRig() {
  clearTimeout(handRigExpiry);
  const canvas = $('hand-rig');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  canvas.hidden = true;
}
// El rig es transparente: nunca tapa el video en vivo con una foto antigua.
function drawHandRig(hands, width, height, body = {}) {
  if (!$('show-hand-rig').checked || !stream) {
    clearHandRig();
    return;
  }
  const canvas = $('hand-rig');
  const visibleHands = (hands || []).filter(hand =>
    hand.length === 21 && hand.every(p => p.length === 2 && p.every(Number.isFinite)));
  const visibleBody = Object.fromEntries(Object.entries(body || {}).filter(([, point]) =>
    Array.isArray(point) && point.length === 2 && point.every(Number.isFinite)));
  if (!visibleHands.length && !Object.keys(visibleBody).length) {
    // Mantén el último dibujo brevemente, con menos intensidad. No renueves
    // el vencimiento hasta recibir puntos nuevos de la cámara.
    if (!canvas.hidden) canvas.style.opacity = '.45';
    return;
  }
  clearTimeout(handRigExpiry);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  canvas.hidden = false;
  canvas.style.opacity = '1';
  ctx.lineWidth = 2; ctx.strokeStyle = canvas.dataset?.stroke || '#efb08b'; ctx.fillStyle = '#ffffff';
  ctx.shadowColor = '#172139'; ctx.shadowBlur = 3;
  function drawPoints(points, edges, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (const [a, b] of edges) {
      if (!points[a] || !points[b]) continue;
      ctx.moveTo(points[a][0] * width, points[a][1] * height);
      ctx.lineTo(points[b][0] * width, points[b][1] * height);
    }
    ctx.stroke();
    for (const [x, y] of Object.values(points)) {
      ctx.beginPath();
      ctx.arc(x * width, y * height, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  drawPoints(visibleBody, bodyRigEdges, '#9dd8e9');
  for (const hand of visibleHands) {
    drawPoints(hand, handRigEdges, canvas.dataset?.stroke || '#efb08b');
  }
  handRigExpiry = setTimeout(() => {
    clearHandRig();
    if (stream) $('camera-state').textContent = 'Esperando nueva detección…';
  }, HAND_RIG_HOLD_MS);
}
// Activa o desactiva el rig y conserva la preferencia visual en el navegador.
function setHandRig(enabled, persist = true) {
  $('show-hand-rig').checked = enabled;
  const toggle = $('camera-rig-toggle');
  toggle.setAttribute('aria-pressed', String(enabled));
  toggle.setAttribute('aria-label', enabled ? 'Ocultar rig de cabeza, torso y manos' : 'Mostrar rig de cabeza, torso y manos');
  toggle.textContent = enabled ? 'Rig · activo' : 'Rig · apagado';
  clearHandRig();
  if (persist) {
    try { localStorage.setItem('sena.hand-rig', String(enabled)); } catch (_) {}
  }
}
let savedHandRig = false;
try { savedHandRig = localStorage.getItem('sena.hand-rig') === 'true'; } catch (_) {}
setHandRig(savedHandRig, false);
$('show-hand-rig').addEventListener('change', () => setHandRig($('show-hand-rig').checked));
$('camera-rig-toggle').addEventListener('click', () => setHandRig(!$('show-hand-rig').checked));


// Captura una imagen en memoria y muestra comparación experimental o rechazo, sin probabilidad inventada.
async function takeSnapshot() {
  if (!stream || !session || snapshotBusy || !$('snapshot-mode').checked) return;
  const video = $('camera'), canvas = $('snapshot-preview');
  if (!video.videoWidth || !video.videoHeight) return;
  const mark = generation;
  const scale = Math.min(640/video.videoWidth,480/video.videoHeight,1);
  canvas.width = Math.round(video.videoWidth*scale); canvas.height = Math.round(video.videoHeight*scale);
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  canvas.hidden = false;
  const image = canvas.toDataURL('image/jpeg',.82).split(',')[1];
  snapshotBusy = true; render();
  $('snapshot-result').textContent = 'Comparando la foto con las formas aprendidas…';
  try {
    const result = await api('/api/snapshot',{session,image});
    if (mark !== generation) return;
    $('confidence').textContent = '—'; $('confidence-progress').value = 0;
    $('stability').textContent = 'Foto experimental · sin probabilidad temporal';
    if (result.accepted) {
      $('result-word').textContent = result.label.text;
      $('result-description').textContent = result.note;
      $('snapshot-result').textContent = `${result.label.text} · referencia de validación: ${result.validation_support} grabaciones. Resultado experimental.`;
      history.push({...result.label, method:'snapshot-hand-shape-v1', confidence:null, expected:'', time:new Date().toISOString()});
      renderHistory();
      lastSpoken = result.label.text;
      $('speak').disabled = !('speechSynthesis' in window);
      automaticSpeech.enqueue(lastSpoken,profile().locale);
      if (typeof publishRecognizedSign === 'function') void publishRecognizedSign(lastSpoken,null);
    } else {
      $('result-word').textContent = 'Seña no encontrada';
      $('snapshot-result').textContent = result.reason;
      $('result-description').textContent = result.reason;
    }
  } catch (error) { $('snapshot-result').textContent = error.message; }
  finally { snapshotBusy = false; render(); }
}
$('take-snapshot').addEventListener('click',takeSnapshot);
$('snapshot-mode').addEventListener('change',async()=>{
  $('snapshot-preview').hidden = true;
  resetResult();render();
  if (session && mode === 'test') {
    try { await api('/api/reset',{session}); } catch(error) { notice(error.message,true); }
  }
});

// Preferencia de detección de manos (automática, en el dispositivo o en el servidor).
if ($('local-tracking')) {
  $('local-tracking').value = typeof SenaLocalTracker !== 'undefined' ? SenaLocalTracker.preference() : 'off';
  $('local-tracking').addEventListener('change', () => {
    try { localStorage.setItem('sena-local-tracking', $('local-tracking').value); } catch (_) {}
  });
}
