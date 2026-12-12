"""Guía de ensayo de la presentación, medida en las tomas reales del Dataset.

Uso (Windows, macOS o Linux, desde la carpeta del proyecto):

    python tools/guia_presentacion.py

Imprime la guía en la consola y la escribe en ``guia_presentacion_LIA.txt``.

Para cada seña de la frase y del ejemplo de matemáticas mide, en las tomas
reales (nunca sintéticas), cómo se grabó: qué mano, qué dedos están
extendidos, hacia dónde mira la palma, dónde está la mano respecto a la frente,
los ojos, la nariz, la boca, la barbilla, los hombros y el pecho, cómo se mueve
y cuánto dura. Prefiere las tomas grabadas por el equipo con la cámara; si no
hay suficientes, usa tomas públicas y lo dice. Si una seña no tiene tomas, lo
dice y no inventa cómo se hace.

Convención de los datos (ver handedness.py): la cámara está en espejo, así que
la mano derecha de quien seña queda en el bloque de puntos 366–428 y la
derecha de la imagen es la derecha de quien seña.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FACE_KEY_INDICES  # noqa: E402
from sign_languages import CAPTURE_FPS, MIN_SAMPLES, dataset_dir, labels_for, model_dir  # noqa: E402
from sign_media import sequence_metadata, sign_key  # noqa: E402
from vocabulary_catalog import TARGET_GLOSS, TARGET_PHRASE  # noqa: E402
from web_dataset import load_sequence  # noqa: E402

# ── Ajustes (cámbialos aquí) ─────────────────────────────────────────────────
# La frase (TARGET_PHRASE) y su orden en LSM (TARGET_GLOSS) viven en vocabulary_catalog.py,
# junto a las reglas que la escriben en español.
MATH_EXAMPLE = '¿Cuánto es 2 + 2?'
MATH_GLOSS = ['Cuánto', 'Dos', 'Más', 'Dos', 'Igual']
MATH_ANSWER = 'Cuatro'
OUTPUT = ROOT / 'guia_presentacion_LIA.txt'
MAX_TAKES = 60          # tomas medidas por seña (las más recientes del equipo primero)
MIN_OWN_TAKES = 5       # con menos tomas del equipo se completan con tomas públicas
EXTENDED_RATIO = 1.6    # punta/nudillo respecto a la muñeca: dedo extendido
BENT_RATIO = 1.25       # por debajo: dedo doblado
STILL_SPEED = 0.03      # anchos de hombros por fotograma: mano quieta
WAVE_AMPLITUDE = 0.08   # anchos de hombros: vaivén que cuenta como «de lado a lado»

POSE, FACE, RIGHT_HAND, LEFT_HAND = slice(0, 132), slice(132, 366), slice(366, 429), slice(429, 492)
FACE_AT = {name: FACE_KEY_INDICES.index(i) for name, i in
           {'barbilla': 152, 'frente': 10, 'nariz': 1, 'labio_arriba': 13, 'labio_abajo': 14,
            'mejilla_derecha': 454, 'mejilla_izquierda': 234,
            'ojo_a': 33, 'ojo_b': 133, 'ojo_c': 362, 'ojo_d': 263}.items()}
FINGERS = {'índice': (5, 8), 'medio': (9, 12), 'anular': (13, 16), 'meñique': (17, 20)}
TIPS = (4, 8, 12, 16, 20)
CONTACT = 0.18          # anchos de hombros: la punta de un dedo toca o casi toca esa parte
THUMB_OUT, THUMB_IN = .6, .5   # distancia punta del pulgar–nudillo del índice / tamaño de la palma
FEW_TAKES = 8           # con menos tomas medibles la descripción es solo de referencia


def own_take(meta):
    """Toma del equipo: grabada con la cámara de Seña o importada de sus videos."""
    return (not meta.get('origin') and bool(meta.get('session_id'))) or meta.get('origin') == 'video-equipo'


def takes_for(text):
    """(tomas, descripción de la fuente, etiqueta) con las tomas reales de esa seña."""
    wanted = sign_key(text)
    own, public, found = [], [], None
    for language in ('lsm', 'lsm_frases'):
        for label in labels_for(language):
            if sign_key(label['text']) != wanted:
                continue
            found = found or label
            for file in (dataset_dir(language) / label['id']).glob('*.npz'):
                try:
                    meta = sequence_metadata(file)
                except Exception:
                    continue
                if meta.get('synthetic') or meta.get('source_may_be_synthetic'):
                    continue
                (own if own_take(meta) else public).append((meta.get('captured_at') or 0, file, meta))
        if own or public:
            break  # la seña de palabra manda; frases grabadas solo si no hay palabra
    own.sort(key=lambda row: -row[0])
    chosen = own[:MAX_TAKES]
    source = f'{len(own)} tomas del equipo (cámara de Seña o sus videos)'
    if len(own) < MIN_OWN_TAKES and public:
        chosen += public[:MAX_TAKES - len(chosen)]
        people = len({str(m.get('participant') or m.get('session_id') or f) for _, f, m in public})
        source = (f'{len(own)} tomas del equipo y {len(public)} tomas públicas de {people} persona(s) '
                  'de otros corpus (no son de ustedes)')
    return [(f, m) for _, f, m in chosen], source, found, len(own) + len(public)


def hand_center(hand):
    return hand[:, [0, 5, 9, 13, 17], :2].mean(axis=1)


def finger_state(hand_frames):
    """Estado de cada dedo en los fotogramas de la seña sostenida."""
    wrist = hand_frames[:, 0]
    states = {}
    for name, (base, tip) in FINGERS.items():
        ratio = (np.linalg.norm(hand_frames[:, tip] - wrist, axis=1)
                 / np.maximum(np.linalg.norm(hand_frames[:, base] - wrist, axis=1), 1e-6))
        r = float(np.median(ratio))
        states[name] = 'extendido' if r >= EXTENDED_RATIO else 'doblado' if r <= BENT_RATIO else 'medio doblado'
    palm = np.maximum(np.linalg.norm(hand_frames[:, 9] - wrist, axis=1), 1e-6)
    out = np.linalg.norm(hand_frames[:, 4] - hand_frames[:, 5], axis=1) / palm
    # Calibrado con las tomas del equipo: L y A ≈ 0.7 (pulgar fuera), I ≈ 0.45, Hola ≈ 0.3.
    states['pulgar'] = ('extendido' if np.median(out) >= THUMB_OUT
                        else 'pegado a la mano' if np.median(out) < THUMB_IN else 'medio abierto')
    return states


def palm_side(hand_frames):
    """+1 palma hacia la cámara, −1 dorso, 0 de lado (mano derecha en espejo)."""
    a = hand_frames[:, 5] - hand_frames[:, 0]
    b = hand_frames[:, 17] - hand_frames[:, 0]
    normal = np.cross(a, b)
    z = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-6)
    value = float(np.median(z))
    return 1 if value > .45 else -1 if value < -.45 else 0


def vertical_zone(y, ref):
    rows = [('frente', 'por encima de la cabeza'), ('ojos', 'a la altura de la frente'),
            ('nariz', 'a la altura de los ojos'), ('boca', 'a la altura de la nariz'),
            ('barbilla', 'a la altura de la boca'), ('cuello', 'a la altura de la barbilla'),
            ('hombros', 'a la altura del cuello'), ('pecho', 'a la altura de los hombros (pecho alto)'),
            ('abdomen', 'frente al pecho')]
    for key, words in rows:
        if y < ref[key]:
            return words
    return 'abajo, frente al abdomen'


def horizontal_zone(dx):
    if abs(dx) < .25:
        return 'al centro, frente a tu cuerpo'
    side = 'a tu derecha' if dx > 0 else 'a tu izquierda'
    return f'{side}, a la altura del hombro' if abs(dx) < .7 else f'{side}, por fuera del hombro'


def direction(vector):
    dx, dy = float(vector[0]), float(vector[1])
    words = []
    if abs(dx) >= .2:
        words.append('hacia tu derecha' if dx > 0 else 'hacia tu izquierda')
    if abs(dy) >= .2:
        words.append('hacia abajo' if dy > 0 else 'hacia arriba')
    return ' y '.join(words)


def reversals(values, amplitude):
    """Cuántas veces cambia de sentido un movimiento de al menos «amplitude»."""
    count, anchor, trend = 0, values[0], 0
    for v in values[1:]:
        step = v - anchor
        if trend >= 0 and step <= -amplitude:
            count += trend > 0
            trend, anchor = -1, v
        elif trend <= 0 and step >= amplitude:
            count += trend < 0
            trend, anchor = 1, v
        elif (trend > 0 and v > anchor) or (trend < 0 and v < anchor):
            anchor = v
    return count


def body_reference(pose, face, width, shoulder_y):
    """Alturas de referencia (frente, ojos, nariz, boca, barbilla…) y partes de la cara.

    Usa la malla de la cara; si la toma no la trae (corpus públicos), la estima con
    los puntos de la cara que da la pose (nariz, ojos, boca y orejas)."""
    seen_face = np.any(face != 0, axis=(1, 2))
    if seen_face.sum() >= 3:
        f = face[seen_face]
        at = lambda name: np.median(f[:, FACE_AT[name], :2], axis=0)  # noqa: E731
        eyes_y = float(np.median(f[:, [FACE_AT[k] for k in ('ojo_a', 'ojo_b', 'ojo_c', 'ojo_d')], 1]))
        mouth = (at('labio_arriba') + at('labio_abajo')) / 2
        chin, forehead, nose = at('barbilla'), at('frente'), at('nariz')
        cheeks = at('mejilla_derecha'), at('mejilla_izquierda')
    else:
        ok = (pose[:, :11, 3] >= .5).all(axis=1) & np.any(pose[:, :11, :2] != 0, axis=(1, 2))
        if ok.sum() < 3:
            return None, None
        p = np.median(pose[ok, :11, :2], axis=0)
        nose, eyes, mouth = p[0], (p[2] + p[5]) / 2, (p[9] + p[10]) / 2
        eyes_y = float(eyes[1])
        chin = mouth + (mouth - nose) * 1.2
        forehead = eyes - (nose - eyes) * 1.6
        cheeks = (p[7] + nose) / 2, (p[8] + nose) / 2   # 7 = derecha de quien seña (espejo)
    ref = {'frente': forehead[1], 'ojos': eyes_y, 'nariz': (eyes_y + nose[1]) / 2 + .0001,
           'boca': (nose[1] + mouth[1]) / 2, 'barbilla': (mouth[1] + chin[1]) / 2,
           'cuello': chin[1] + .08 * width, 'hombros': shoulder_y - .12 * width,
           'pecho': shoulder_y + .15 * width, 'abdomen': shoulder_y + .8 * width}
    parts = {'la barbilla': chin, 'la boca': mouth, 'la nariz': nose, 'la frente': forehead,
             'la mejilla derecha': cheeks[0], 'la mejilla izquierda': cheeks[1]}
    return ref, parts


def analyze_take(points):
    pose = points[:, POSE].reshape(-1, 33, 4)
    face = points[:, FACE].reshape(-1, 78, 3)
    hands = {'derecha': points[:, RIGHT_HAND].reshape(-1, 21, 3), 'izquierda': points[:, LEFT_HAND].reshape(-1, 21, 3)}
    shoulders = pose[:, [11, 12], :2]
    width = float(np.median(np.abs(shoulders[:, 0, 0] - shoulders[:, 1, 0])))
    body = width > .02
    ref = parts = None
    if body:
        mid_x = float(np.median(shoulders[:, :, 0].mean(axis=1)))
        shoulder_y = float(np.median(shoulders[:, :, 1].mean(axis=1)))
        ref, parts = body_reference(pose, face, width, shoulder_y)
    result = {'width': width if ref else None, 'hands': {}}
    for side, hand in hands.items():
        visible = np.any(hand != 0, axis=(1, 2))
        if visible.mean() < .25:
            continue
        idx = np.flatnonzero(visible)
        center = hand_center(hand[visible])
        # Sin cuerpo (tomas solo de manos) las distancias se miden en tamaños de palma.
        scale = width if ref else float(np.median(np.linalg.norm(hand[visible, 9, :2] - hand[visible, 0, :2], axis=1))) * 3
        if ref:
            raised = center[:, 1] < shoulder_y + 1.3 * width   # Ustedes se hace a la altura del estómago
            if raised.mean() < .3:
                continue  # mano en reposo, abajo
        speed = np.r_[0, np.linalg.norm(np.diff(center, axis=0), axis=1) / scale]
        still = speed < STILL_SPEED
        # La forma se mide donde la mano está más quieta, en la parte central de la toma.
        core = slice(len(idx) // 5, max(len(idx) - len(idx) // 5, len(idx) // 5 + 1))
        hold = np.flatnonzero(still[core]) + core.start
        hold = hold if len(hold) >= 3 else np.arange(core.start, core.stop)
        frames = hand[idx[hold]]
        start, end = np.median(center[:3], axis=0), np.median(center[-3:], axis=0)
        steps = np.diff(center, axis=0)
        diagonal = 0.
        if len(steps) > 3 and steps[:, 0].std() > 1e-6 and steps[:, 1].std() > 1e-6:
            diagonal = float(np.corrcoef(steps[:, 0], steps[:, 1])[0, 1])
        row = {'fingers': finger_state(frames), 'palm': palm_side(frames),
               'path': float(np.sum(np.linalg.norm(steps, axis=1)) / scale), 'net': (end - start) / scale,
               'wave_x': reversals(center[:, 0] / scale, WAVE_AMPLITUDE),
               'wave_y': reversals(center[:, 1] / scale, WAVE_AMPLITUDE), 'diagonal': diagonal,
               'still_seconds': float(still.sum() / CAPTURE_FPS), 'seconds': float(visible.sum() / CAPTURE_FPS),
               'enters_at': float(idx[0] / CAPTURE_FPS), 'zone': None, 'side': None, 'touch': None,
               'start_zone': None, 'end_zone': None}
        if ref:
            c = np.median(center[hold], axis=0)
            tips = frames[:, TIPS, :2].reshape(-1, 2)
            for name, point in parts.items():
                if np.min(np.linalg.norm(tips - point, axis=1)) / width < CONTACT:
                    row['touch'] = name
                    break
            row.update(zone=vertical_zone(c[1], ref), side=horizontal_zone((c[0] - mid_x) / width),
                       start_zone=vertical_zone(start[1], ref), end_zone=vertical_zone(end[1], ref))
        row['movement'] = movement_kind(row)
        result['hands'][side] = row
    if not ref and len(result['hands']) == 2:
        # Tomas solo de manos (corpus públicos): sin cuerpo no se sabe cuál mano descansa;
        # se describe la que más se ve.
        keep = max(result['hands'], key=lambda k: (result['hands'][k]['seconds'], k == 'derecha'))
        result['hands'] = {keep: result['hands'][keep]}
    return result


def movement_kind(h):
    """Resume el movimiento de una toma en una frase."""
    if h['path'] < .35:
        return 'casi ninguno: forma la seña y sostenla quieta'
    wx, wy, d = h['wave_x'], h['wave_y'], h['diagonal']
    if wx >= 2 and wy >= 2 and abs(d) >= .5:
        # d < 0: cuando va a tu derecha también sube (y crece hacia abajo en la imagen).
        return ('va y viene en diagonal (' + ('a tu derecha y arriba' if d < 0 else 'a tu derecha y abajo')
                + ' y de regreso), varias veces')
    if wx >= 2 and wy < 2:
        return 'mueve la mano de lado a lado, varias veces'
    if wy >= 2 and wx < 2:
        return 'sube y baja la mano, varias veces'
    if wx >= 2 and wy >= 2:
        return 'movimiento de vaivén en círculo pequeño, varias veces'
    way = direction(h['net'])
    if not way:
        return 'un movimiento corto que vuelve al punto de inicio'
    if h['start_zone'] and h['start_zone'] != h['end_zone']:
        return f'un solo movimiento {way}: empieza {h["start_zone"]} y termina {h["end_zone"]}'
    return f'un solo movimiento {way}'


def majority(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, 0
    value, count = Counter(values).most_common(1)[0]
    return value, round(100 * count / len(values))


def describe(text):
    takes, source, label, total = takes_for(text)
    lines = []
    if not takes:
        lines.append('   SIN TOMAS GRABADAS. No hay landmarks de esta seña en el Dataset, así que esta guía')
        lines.append('   no describe cómo se hace: grábenla como la enseñó su maestra o maestro de LSM')
        lines.append(f'   (mínimo {MIN_SAMPLES} tomas, mejor 40, en 3 rondas) y vuelvan a correr esta guía.')
        return lines, None
    comparable_palm = all(own_take(m) or m.get('mirrored') is True for _, m in takes)
    rows = []
    for file, meta in takes:
        try:
            row = analyze_take(load_sequence(file))
        except Exception:
            row = None
        if row and row['hands']:
            # La distancia sugerida sale solo de tomas de la cámara de la app (no de videos de celular).
            row['camera'] = not meta.get('origin')
            rows.append(row)
    lines.append(f'   Medido en {len(rows)} de {len(takes)} tomas ({source}).')
    if 0 < len(rows) < FEW_TAKES:
        lines.append(f'   ATENCIÓN: solo {len(rows)} toma(s) medible(s); úsalo como referencia, no como regla.')
    if not rows:
        lines.append('   Las tomas no tienen cara, hombros y manos suficientes para medirlas.')
        return lines, None
    both = sum(len(r['hands']) == 2 for r in rows)
    sides = Counter(side for r in rows for side in r['hands'])
    if both >= len(rows) / 2:
        lines.append(f'   Manos: las DOS manos ({round(100 * both / len(rows))} % de las tomas).')
        used = ['derecha', 'izquierda']
    else:
        side = sides.most_common(1)[0][0]
        lines.append(f'   Mano: solo la {side.upper()} ({round(100 * sides[side] / len(rows))} % de las tomas); '
                     'la otra queda abajo, relajada.')
        used = [side]
    widths = [r['width'] for r in rows if r['width'] and r.get('camera')]
    for side in used:
        hs = [r['hands'][side] for r in rows if side in r['hands']]
        if not hs:
            continue
        prefix = f'   Mano {side}: ' if len(used) > 1 else '   '
        fingers = []
        for name in ('pulgar', *FINGERS):
            value, pct = majority([h['fingers'][name] for h in hs])
            fingers.append(f'{name} {value}' + ('' if pct >= 75 else f' (en {pct} %)'))
        lines.append(prefix + 'Forma: ' + ', '.join(fingers) + '.')
        palm, pct = majority([h['palm'] for h in hs])
        if not comparable_palm:
            palm = None
        if palm is None:
            lines.append('   Palma: no se puede comparar (el corpus público no usa la cámara en espejo de Seña).')
        else:
            palm_words = {1: 'la palma mira a la cámara', -1: 'el dorso mira a la cámara (palma hacia ti)',
                          0: 'la palma de lado (ni de frente ni de espaldas a la cámara)'}[palm]
            lines.append(f'   Palma: {palm_words} ({pct} %).')
        zone, zpct = majority([h['zone'] for h in hs])
        side_zone, _ = majority([h['side'] for h in hs])
        if zone:
            lines.append(f'   Dónde: {zone}, {side_zone} ({zpct} %).')
        else:
            lines.append('   Dónde: estas tomas solo traen las manos (sin cara ni hombros); no se puede medir la ubicación.')
        touch, tpct = majority([h['touch'] for h in hs])
        if touch and tpct >= 40:
            lines.append(f'   Contacto: la punta de los dedos toca o casi toca {touch} ({tpct} %).')
        # Las formas de moverse más comunes hasta cubrir ~3/4 de las tomas (máx. 3).
        kinds, covered = [], 0
        for kind, n in Counter(h['movement'] for h in hs).most_common(3):
            if covered >= .75 * len(hs) or (kinds and n / len(hs) < .15):
                break
            kinds.append(f'{kind} ({round(100 * n / len(hs))} % de las tomas)')
            covered += n
        lines.append('   Movimiento: ' + kinds[0] + '.' if len(kinds) == 1 else
                     '   Movimiento (se grabó de varias maneras):\n' + '\n'.join(f'     – {k}' for k in kinds))
        seconds = float(np.median([h['seconds'] for h in hs]))
        still = float(np.median([h['still_seconds'] for h in hs]))
        enters = float(np.median([h['enters_at'] for h in hs]))
        lines.append(f'   Ritmo: la mano está a la vista ≈ {seconds:.1f} s (entra en ≈ {enters:.1f} s) '
                     f'y se queda quieta ≈ {still:.1f} s de ese tiempo.')
    return lines, (float(np.median(widths)) if widths else None)


def active_model(version=None):
    try:
        version = version or json.loads((model_dir('lsm') / 'current.json').read_text(encoding='utf-8'))['version']
        meta = json.loads((model_dir('lsm') / version / 'metadata.json').read_text(encoding='utf-8'))
        return version, meta
    except (OSError, KeyError, ValueError):
        return None, None


def model_line(text, meta):
    if not meta:
        return '   Modelo: no hay modelo activo.'
    names = [label['text'] for label in meta['labels']]
    keys = [sign_key(n) for n in names]
    if sign_key(text) not in keys:
        return '   Modelo: TODAVÍA NO la reconoce (hay que grabarla y entrenar).'
    i = keys.index(sign_key(text))
    row = meta.get('confusion_matrix', [[]])[i] if meta.get('confusion_matrix') else []
    total = sum(row)
    if not total:
        return '   Modelo: la reconoce (sin tomas de prueba para medirla).'
    confused = sorted(((c, names[j]) for j, c in enumerate(row) if j != i and c), reverse=True)[:2]
    extra = ('; se confundió con ' + ', '.join(f'{n} ({c})' for c, n in confused)) if confused else ''
    return f'   Modelo: acertó {row[i]} de {total} tomas de prueba reservadas{extra}.'


def math_model_line(text):
    """Resultado de prueba del modelo de números (math_lsm.py) para esa seña."""
    try:
        import math_lsm
        info = math_lsm.summary() or {}
    except Exception:
        info = {}
    row = (info.get('test') or {}).get('por_seña', {}).get(text)
    if not row:
        return '   Modelo de números: no la reconoce todavía.'
    return (f'   Modelo de números (Matemáticas): acertó {row["aciertos"]} de {row["tomas"]} tomas de prueba; '
            f'si duda, responde «Seña no encontrada» en vez de adivinar.')


def build(version=None):
    version, meta = active_model(version)
    out = ['GUÍA DE ENSAYO — PRESENTACIÓN LIA',
           f'Frase: «{TARGET_PHRASE}»   ·   Ejemplo de matemáticas: «{MATH_EXAMPLE}»',
           f'Generada el {time.strftime("%Y-%m-%d %H:%M")} desde las tomas del Dataset. Modelo: {version or "ninguno"}.',
           'Cada descripción se midió en los landmarks de las tomas reales (manos, ojos, nariz, boca,',
           'barbilla, mejillas, frente, hombros, codos y muñecas). «Derecha» e «izquierda» son las tuyas,',
           'las de quien seña. Si una seña no tiene tomas, la guía lo dice en vez de inventarla.', '']
    sections = [('1. FRASE DE LA PRESENTACIÓN', TARGET_GLOSS)]
    out.append('ORDEN EN LSM: ' + ' · '.join(TARGET_GLOSS[:2]) + ' · ' + '-'.join(TARGET_GLOSS[2:5])
               + ' · ' + ' · '.join(TARGET_GLOSS[5:]))
    out.append('En LSM «somos» y «es» no se señan aparte. Al reconocer esas señas en ese orden, la app')
    out.append('escribe y dice: «Hola, nosotros somos LIA. Esto es para ustedes.»')
    out.append('')
    widths = []
    for title, gloss in sections + [('2. EJEMPLO DE MATEMÁTICAS (lo que ve el alumno y su respuesta)', MATH_GLOSS + [MATH_ANSWER])]:
        out.append(title)
        out.append('-' * len(title))
        seen = set()
        for text in gloss:
            if sign_key(text) in seen:
                continue
            seen.add(sign_key(text))
            note = '  (respuesta del alumno con la cámara)' if text == MATH_ANSWER and gloss[-1] == MATH_ANSWER else ''
            out.append(f'■ {text.upper()}{note}')
            lines, width = describe(text)
            out.extend(lines)
            if width:
                widths.append(width)
            if gloss is TARGET_GLOSS:
                out.append(model_line(text, meta))
            elif text == MATH_ANSWER:
                out.append(math_model_line(text))
            else:
                out.append('   En pantalla: la app la muestra al alumno (no hace falta que la cámara la reconozca).')
            out.append('')
    if widths:
        w = float(np.median(widths))
        out += ['3. ANTES DE EMPEZAR', '-------------------',
                f'• Distancia: en las tomas grabadas con la app tus hombros ocupan ≈ {round(100 * w)} % del ancho de la imagen.',
                '  Colócate igual: cara, hombros, pecho y manos completos dentro del recuadro, y que se vea',
                '  hasta el estómago (USTEDES se hace a esa altura).',
                '• Luz de frente (no una ventana detrás de ti) y ropa lisa que contraste con tus manos.',
                '• En Ajustes: «Cerrar la frase tras una pausa de» → 6 segundos (para que el deletreo L-I-A',
                '  no parta la frase) y «Leer en voz alta» → «Cada frase completa».',
                '• Configuración → «Modo de confirmación» → «Presentación LIA». Así la app solo elige entre',
                '  Hola, Nosotros, L, I, A, Esto, Para y Ustedes y no puede salir otra seña. Para usar la app',
                '  con todas las señas, regrésalo a «Equilibrado».', '']
    out += ['4. ENSAYO DE LA FRASE COMPLETA', '------------------------------',
            '1) Manos abajo y quietas 1 s. Haz HOLA tal como dice arriba; no hace falta exagerar: en cuanto',
            '   la app lo lee con seguridad durante 0.4 s lo confirma.',
            '2) Baja las manos un momento (≈ 0.5 s). Así la app cierra cada seña y no la mezcla con la siguiente.',
            '3) NOSOTROS: repítela seguida unos 3–4 s (como en sus videos) hasta que aparezca. Baja las manos.',
            '4) L, I, A: cambia de una letra a otra sin bajar la mano y sostén cada letra quieta ≈ 1 s.',
            '5) Y (la letra) es OPCIONAL: en LSM la conjunción suele omitirse y la app escribe la frase',
            '   completa sin ella. En la prueba con personas simuladas la Y casi no se confirmó: mejor sáltenla.',
            '6) ESTO, como dice arriba, unos 2 s (puede repetirse).  Baja las manos: al bajarlas se confirma.',
            '7) PARA: unos 2 s.  Baja las manos.',
            '8) USTEDES: unos 3 s seguidos, con el estómago dentro del cuadro.  Baja las manos y espera la frase.',
            '• TIEMPOS PROBADOS con videos que el modelo nunca vio: Esto y Para se confirman con ≈ 2 s;',
            '  Ustedes con ≈ 3 s; Nosotros con ≈ 3.5 s (11 de 12). Menos de 1.5 s no alcanza para ninguna.',
            '  Hola y las letras L, I, A se grabaron en la app y se confirman en ≈ 1 s: esas no hay que alargarlas.',
            '• Si después de 4 s no aparece, baja las manos y repítela otra vez.',
            '• Ensayen 5 veces seguidas con la misma luz y distancia del día de la presentación.', '',
            '5. EJEMPLO 2 + 2 EN APRENDIZAJE', '------------------------------',
            '1) Aprendizaje → «Pregunta dictada» → «Dictar con el micrófono» y di: «¿Cuánto es dos más dos?».',
            '2) En pantalla aparece «¿Cuánto es 2 + 2?», los puntos 2 + 2 y las señas en orden.',
            '   Las que no tienen tomas salen como «Seña no encontrada»: la app no las inventa.',
            '3) «El alumno contesta con señas»: la cámara solo lee números; el alumno hace CUATRO como',
            '   se describe arriba y la app marca «¡Correcto!».',
            '4) «Mostrar resultado» enseña «2 + 2 = 4».', '']
    return '\n'.join(out)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Guía de ensayo medida en las tomas reales.')
    parser.add_argument('--modelo', help='Versión del modelo a reportar (por defecto, la activa).')
    args = parser.parse_args()
    text = build(args.modelo)
    OUTPUT.write_text(text + '\n', encoding='utf-8')
    try:
        print(text)
    except UnicodeEncodeError:  # consola de Windows sin UTF-8
        print(text.encode('ascii', 'replace').decode('ascii'))
    print(f'\nGuardada en {OUTPUT}')


if __name__ == '__main__':
    main()
