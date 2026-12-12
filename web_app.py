"""Página local para recopilar ejemplos, entrenar y probar el modelo de LSM. Ejecución local: .venv/bin/python web_app.pyz Acceso HTTPS temporal: .venv/bin/python web_app.py --quick-tunnel
"""
from __future__ import annotations
import argparse
import base64
import errno
import hashlib
from importlib import import_module
from collections import deque
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import uuid

from platform_runtime import configure_cpu_runtime
configure_cpu_runtime()

try:
    import numpy as np
except ImportError as error:
    if __name__ != '__main__':
        raise
    command = 'py -3.11 iniciar.py' if os.name == 'nt' else 'python3.11 iniciar.py'
    raise SystemExit(f'No se pudo cargar NumPy: {error}. Abre Seña con {command}.') from None
from config import BASE_DIR, FEATURE_DIM, SEQUENCE_LENGTH, CONFIDENCE_THRESHOLD, STABILITY_FRAMES, COOLDOWN_SECONDS
STABILITY_TOLERATED_MISSES = int(os.environ.get('SENA_TOLERATED_MISSES', '1'))
# Vía opcional de confirmación «k de n»: la misma seña aceptada en k de las
# últimas n ventanas, sin ninguna otra aceptada. Con el modelo 67a0e578 confirmó
# más señas correctas pero también algunas erróneas en las tomas de prueba
# (C→B, J→I, Q→Ñ), así que está apagada. Actívala con SENA_RECENT_VOTES=4.
RECENT_WINDOWS = int(os.environ.get('SENA_RECENT_WINDOWS', '6'))
RECENT_VOTES = int(os.environ.get('SENA_RECENT_VOTES', '0'))
# Ventana por tiempo: el modelo se entrenó con 30 fotogramas a 10 fps (3 s).
# Si la computadora procesa menos cuadros por segundo (seguimiento difícil,
# CPU lenta), contar 30 cuadros cubría hasta 9 s y tardaba lo mismo en llenarse.
# Ahora la ventana siempre cubre el mismo tiempo, remuestreada a 10 fps.
TIMED_WINDOW = os.environ.get('SENA_TIMED_WINDOW', '1') != '0'
# Por debajo de esto los cuadros están demasiado separados para reconstruir
# el movimiento de una toma; se graba como antes (contando cuadros) y se avisa.
MIN_CAPTURE_FPS = 3.
# Al señar a velocidad natural la mano se desenfoca y MediaPipe la pierde unos
# cuadros. Antes, más de 2 cuadros sin mano (o 0.55 s) borraban la ventana y, con
# una frase real («Hola, ¿cómo estás?»), la ventana nunca llegaba a llenarse.
# Ahora una pérdida de hasta HAND_GAP_SECONDS no borra nada: el cuadro se guarda
# sin mano y la mano se reconstruye entre los cuadros donde sí se vio.
HAND_GAP_SECONDS = float(os.environ.get('SENA_HAND_GAP', '1.0'))
# Ventana mínima para intentar reconocer (segundos de manos visibles). El resto
# de la ventana de 3 s se rellena sosteniendo la primera postura, igual que las
# variantes de seña rápida del entrenamiento. 0 = esperar la ventana completa.
# Solo para modelos entrenados con variantes de seña rápida (metadata
# «speed_augmentation»); con los anteriores se espera la ventana completa.
MIN_WINDOW_SECONDS = float(os.environ.get('SENA_MIN_WINDOW', '1.5'))
# Palabras y frases con modelos SIN variantes rápidas: esos modelos esperaban la
# ventana completa (3 s de manos visibles). Un «Hola» a velocidad natural dura
# ~1.5 s y la persona baja las manos: la ventana se borraba sin llenarse y Hola
# no se confirmaba nunca (0 de 52 tomas). Desde 1 s de manos se intenta leer,
# pero SOLO se aceptan palabras y frases; una letra (J, H…) al inicio de su
# movimiento se parece a otra (I, G), así que las letras esperan la ventana
# completa como antes. 0 = desactivado.
WORD_MIN_WINDOW_SECONDS = float(os.environ.get('SENA_WORD_MIN_WINDOW', '1.0'))
# Modo rápido para computadoras lentas. Con ~550 ms por cuadro la app ve menos
# de 2 cuadros por segundo y un saludo (la mano va y viene ~2 veces por segundo)
# ni siquiera se alcanza a ver. Si el procesamiento promedio supera este límite,
# se omite lo que no es indispensable: afinar con detectores extra una mano que
# MediaPipe ya encontró y los reintentos de ventanas rechazadas. Se sale del
# modo cuando el promedio baja de LIGHT_MODE_EXIT_MS. 0 = nunca.
LIGHT_MODE_MS = float(os.environ.get('SENA_LIGHT_MS', '150'))
LIGHT_MODE_EXIT_MS = LIGHT_MODE_MS * .4
# En modo rápido, los intentos de recuperar una mano perdida (detector de manos en
# todo el cuadro, girado y sin girar) se hacen como máximo cada este número de
# segundos. Medido con videos reales: eran ≈14 ms por cuadro en promedio y picos
# de 45 ms que se sentían como tirones. 0 = en cada cuadro, como en modo normal.
LIGHT_RECOVERY_SECONDS = float(os.environ.get('SENA_LIGHT_RECOVERY', '0.3'))
# Zurdos: si la mano que señala es la otra, la ventana se refleja antes de leerla
# (handedness.py). SENA_HANDEDNESS=0 lo desactiva para comparar.
HANDEDNESS = os.environ.get('SENA_HANDEDNESS', '1') != '0'
# Recordar la mano de las últimas señas de una mano para leer las de dos manos
# (zurdas y diestras). SENA_HAND_MEMORY=0 lo desactiva para comparar.
HAND_MEMORY = os.environ.get('SENA_HAND_MEMORY', '1') != '0'
# X, Z y No se entrenaron con la otra mano: si se rechazan, se prueban reflejadas.
OTHER_LAYOUT = os.environ.get('SENA_OTHER_LAYOUT', '1') != '0'
# Nosotros, Esto, Para y Ustedes se grabaron (videos del equipo) repitiéndolas sin parar
# durante 3 s. Hechas una sola vez (1–2 s) la ventana no se parece a esas tomas y se
# rechazaban. Si una ventana se rechaza, su último tramo con manos se repite ida y
# vuelta hasta llenar la ventana; solo se acepta si el modelo ve una de ESTAS señas y
# pasa todos los filtros. SENA_REPEATED_SIGNS= (vacío) lo desactiva.
REPEATED_SIGNS = frozenset(text.strip().casefold() for text in
                           os.environ.get('SENA_REPEATED_SIGNS', 'nosotros,esto,para,ustedes').split(',')
                           if text.strip())
REPEATED_MIN_FRAMES = int(os.environ.get('SENA_REPEATED_MIN_FRAMES', '8'))   # ≥ 0.8 s con manos
# Esas mismas señas se confirman al bajar las manos si ya tenían estas lecturas aceptadas seguidas.
RELEASE_READINGS = int(os.environ.get('SENA_RELEASE_READINGS', '3'))
HANDS = ((366, 429), (429, 492))


def vocabulary_mask(metadata, vocabulary):
    """Clases permitidas (por texto) para el modo presentación; None si no hay lista."""
    if not isinstance(vocabulary, list) or not vocabulary:
        return None
    wanted = {str(text).strip().casefold() for text in vocabulary[:40] if str(text).strip()}
    mask = np.array([label['text'].casefold() in wanted for label in metadata['labels']])
    return mask if mask.any() else None


def restrict(probabilities, mask):
    """Probabilidades solo entre las clases permitidas (las demás quedan en 0)."""
    if mask is None:
        return probabilities
    kept = np.where(mask, np.asarray(probabilities, np.float64), 0.)
    total = kept.sum()
    return (kept / total).astype(np.float32) if total > 0 else np.asarray(probabilities)


def repeated_window(points, minimum=REPEATED_MIN_FRAMES, gap=2, observed=None):
    """Último tramo con manos de la ventana, repetido ida y vuelta hasta llenarla.

    `observed`: fotogramas realmente vistos al final (al empezar, la ventana se rellena
    repitiendo el primero; ese relleno no cuenta como seña). Termina en el fotograma más
    reciente del tramo. None si el tramo es muy corto o si ya ocupa casi toda la ventana
    (entonces la ventana normal basta)."""
    points = np.asarray(points, np.float32)
    seen = points if not observed or observed >= len(points) else points[-int(observed):]
    present = np.flatnonzero(np.any(seen[:, 366:492] != 0, axis=1))
    if not len(present):
        return None
    end = start = int(present[-1])
    for i in present[::-1][1:]:
        if start - int(i) > gap + 1:
            break
        start = int(i)
    run = seen[start:end + 1]
    if len(run) < max(minimum, 3) or len(run) >= len(points) - 4:
        return None
    sequence, backwards = run, True
    while len(sequence) < len(points):
        piece = run[::-1] if backwards else run
        sequence = np.concatenate([piece[:-1], sequence])
        backwards = not backwards
    return sequence[-len(points):].copy()


def fill_hand_gaps(frames, times, max_gap=HAND_GAP_SECONDS):
    """Interpola cada mano en huecos cortos entre dos cuadros donde sí se vio.

    No inventa manos: un hueco al principio, al final o más largo que
    ``max_gap`` se deja vacío, y una mano que nunca se vio sigue en cero.
    """
    frames = np.array(frames, dtype=np.float32, copy=True)
    times = np.asarray(times, dtype=np.float64)
    for start, end in HANDS:
        seen = np.flatnonzero(np.any(frames[:, start:end] != 0, axis=1))
        for before, after in zip(seen[:-1], seen[1:]):
            if after - before < 2 or times[after] - times[before] > max_gap:
                continue
            span = times[after] - times[before]
            for index in range(before + 1, after):
                weight = (times[index] - times[before]) / max(span, 1e-9)
                frames[index, start:end] = (1 - weight) * frames[before, start:end] + weight * frames[after, start:end]
    return frames


def timed_history(frames, times, step):
    """Remuestrea fotogramas con marca de tiempo a intervalos fijos de ``step`` s.

    Termina en el fotograma más reciente. Cada región (pose, cara, manos) se
    interpola linealmente solo si está presente en ambos vecinos; si falta en
    uno, se usa el vecino más cercano en el tiempo, sin inventar una mano que no
    se vio. Con fotogramas ya espaciados a ``step`` devuelve los mismos puntos.
    """
    frames = np.asarray(frames, dtype=np.float32)
    times = np.asarray(times, dtype=np.float64)
    if len(frames) == 0:
        return frames
    count = int(np.floor((times[-1] - times[0]) / step + 1e-6)) + 1
    targets = times[-1] - step * np.arange(count)[::-1]
    after = np.clip(np.searchsorted(times, targets - 1e-6), 0, len(times) - 1)
    before = np.clip(after - 1, 0, len(times) - 1)
    exact = np.abs(times[after] - targets) < 1e-3
    before = np.where(exact, after, before)
    span = np.maximum(times[after] - times[before], 1e-9)
    weight = np.where(exact | (after == before), 1., (targets - times[before]) / span)
    result = np.empty((count, frames.shape[1]), dtype=np.float32)
    bounds = ((0, 132), (132, 366), (366, 429), (429, 492))
    for row, (b, a, w) in enumerate(zip(before, after, weight)):
        for start, end in bounds:
            first, second = frames[b, start:end], frames[a, start:end]
            if w >= 1. or b == a:
                result[row, start:end] = second
            elif np.any(first) and np.any(second):
                result[row, start:end] = (1 - w) * first + w * second
            else:
                result[row, start:end] = second if w >= .5 else first
    return result
from sign_languages import LANGUAGES, WEB_DATA, MIN_SAMPLES, RECOMMENDED_SAMPLES, CAPTURE_FPS, language_info, labels_for, validate_label, model_dir, pipeline_spec, frame_stride
from recognition_features import prepare_sequence, feature_dimension, hand_guard_accept, temporal_guard_accept, augment_viewpoints
from web_dataset import inventory, stored_sample_counts, read_dataset, save_draft, pending_drafts, commit_draft, discard_draft, archive_label
from admin_auth import AdminGuard, TEAM_CONFIG
from accounts import Accounts
import team_access
from process_status import process_alive
from rig_overlay import upper_body_rig
from posture_vote import apply_vote, load_vote
from recognition_analysis import temperature_probabilities
from recognition_decision import decision_details
from capture_quality import landmark_quality, image_quality, sequence_quality, hand_image_quality
from studio_services import predict as model_predict
from studio_services import versions, activate_latest_version, recent_activity, dataset_operation, load_inference_model, _metadata_summary as metadata_summary

from alphabets import alphabet_status, add_alphabet, add_all_alphabets
from vocabulary_catalog import catalog_status, add_category, phrasebook


MEDIAPIPE_FILES = {
    'holistic.js': 'text/javascript; charset=utf-8',
    'holistic_solution_packed_assets_loader.js': 'text/javascript; charset=utf-8',
    'holistic_solution_simd_wasm_bin.js': 'text/javascript; charset=utf-8',
    'holistic_solution_wasm_bin.js': 'text/javascript; charset=utf-8',
    'holistic_solution_simd_wasm_bin.wasm': 'application/wasm',
    'holistic_solution_wasm_bin.wasm': 'application/wasm',
    'holistic_solution_packed_assets.data': 'application/octet-stream',
    'holistic.binarypb': 'application/octet-stream',
    'pose_landmark_full.tflite': 'application/octet-stream',
    'pose_landmark_lite.tflite': 'application/octet-stream',
}
QUICK_TUNNEL_URL = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com', re.IGNORECASE)


def start_quick_tunnel(port):
    """Abre un túnel HTTPS temporal a localhost y devuelve su proceso y URL."""
    executable = shutil.which('cloudflared')
    if not executable:
        raise RuntimeError('No encuentro cloudflared. Instálalo o inicia Seña solo en modo local.')
    process = subprocess.Popen(
        [executable, 'tunnel', '--url', f'http://127.0.0.1:{port}', '--no-autoupdate'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = queue.Queue()

    def read_output():
        for line in process.stdout:
            lines.put(line.rstrip())

    threading.Thread(target=read_output, daemon=True).start()
    deadline = time.monotonic() + 45
    recent = deque(maxlen=8)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('cloudflared terminó antes de crear el enlace. ' + ' | '.join(recent))
        try:
            line = lines.get(timeout=0.25)
        except queue.Empty:
            continue
        if line:
            print(f'[cloudflared] {line}', flush=True)
            recent.append(line)
            match = QUICK_TUNNEL_URL.search(line)
            if match:
                return process, match.group(0)
    process.terminate()
    raise RuntimeError('No se obtuvo un enlace temporal de Cloudflare en 45 segundos. ' + ' | '.join(recent))

def lan_address():
    """IP de esta PC en la red Wi-Fi (no envía paquetes: solo elige la interfaz de salida)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(('10.255.255.255', 1))
            address = probe.getsockname()[0]
        except OSError:
            address = socket.gethostbyname(socket.gethostname())
    if address.startswith('127.'):
        raise RuntimeError('No encuentro la red Wi-Fi de esta PC. Conéctala a la misma red que los celulares.')
    return address


def lan_certificate(address, folder=None):
    """Certificado autofirmado para https://<IP de la PC>; se renueva si cambia la IP o caduca pronto."""
    folder = Path(folder or WEB_DATA / 'cache' / 'lan-https')
    cert, key, marker = folder / 'cert.pem', folder / 'key.pem', folder / 'ip.txt'
    fresh = cert.exists() and key.exists() and marker.exists() and time.time() - cert.stat().st_mtime < 20 * 86400
    if fresh and marker.read_text(encoding='utf-8').strip() == address:
        return cert, key
    folder.mkdir(parents=True, exist_ok=True)
    try:
        import datetime
        import ipaddress
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        private = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'Sena en la red local')])
        now = datetime.datetime.now(datetime.timezone.utc)
        certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                       .public_key(private.public_key()).serial_number(x509.random_serial_number())
                       .not_valid_before(now - datetime.timedelta(hours=1)).not_valid_after(now + datetime.timedelta(days=30))
                       .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(address))]), critical=False)
                       .sign(private, hashes.SHA256()))
        key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                              serialization.NoEncryption()))
        cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    except ImportError:
        openssl = shutil.which('openssl')
        if not openssl:
            raise RuntimeError('Para --lan instala cryptography: .venv/bin/python -m pip install cryptography '
                               '(en Windows: .venv\\Scripts\\python -m pip install cryptography).')
        subprocess.run([openssl, 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:prime256v1', '-nodes',
                        '-keyout', str(key), '-out', str(cert), '-days', '30', '-subj', '/CN=Sena en la red local',
                        '-addext', f'subjectAltName=IP:{address}'], check=True, capture_output=True)
    try:
        key.chmod(0o600)
    except OSError:
        pass
    marker.write_text(address, encoding='utf-8')
    return cert, key


def enable_lan_https(server, cert, key):
    """Sirve HTTPS; el saludo TLS ocurre en el hilo de cada petición, no en el que acepta conexiones."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(str(cert), str(key))
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)


ROOT = Path(BASE_DIR)
TOKEN = secrets.token_urlsafe(32)
ACCOUNTS = Accounts(WEB_DATA / "accounts" / "team.sqlite3")


# Valida el manifiesto activo, la lengua, el pipeline y los archivos del modelo antes de cargarlo.
@lru_cache(maxsize=4)
def public_model_metadata(path, modified, size):
    """Retiene solo los campos de la vista pública, sin guardar referencias pesadas."""
    full = json.loads(path.read_text(encoding='utf-8'))
    summary = {key: full[key] for key in (
        'language', 'pipeline', 'labels', 'created_at', 'preprocessing',
    ) if key in full}
    classes = (full.get('decision_policy') or {}).get('classes', {})
    summary['decision_policy'] = {'classes': {
        index: {'supported': row.get('supported')} for index, row in classes.items()
    }}
    return summary


def model_metadata(language, *, public=False, summary=False):
    directory = model_dir(language)
    manifest = directory / 'current.json'
    if not manifest.exists():
        return None
    selection = json.loads(manifest.read_text(encoding='utf-8'))
    if selection.get('requires_retraining'):
        return None
    version = selection['version']
    if not isinstance(version, str) or len(version) != 32 or any(c not in '0123456789abcdef' for c in version):
        raise ValueError('La versión del modelo es inválida.')
    path = directory / version
    metadata_path = path / 'metadata.json'
    if public:
        stat = metadata_path.stat()
        meta = public_model_metadata(metadata_path, stat.st_mtime_ns, stat.st_size)
    elif summary:
        # Sin guardas pesadas y en caché: /api/state no relee decenas de MB cada vez.
        meta = dict(metadata_summary(metadata_path))
    else:
        meta = json.loads(metadata_path.read_text(encoding='utf-8'))
    if meta['language'] != language or meta['pipeline'] != pipeline_spec():
        raise ValueError('El modelo no corresponde a esta lengua o a la configuración de captura actual.')
    feature_dimension(meta.get('preprocessing'))
    if not (path / 'model.keras').is_file() or len(meta['labels']) < 2:
        raise ValueError('Faltan el modelo o sus etiquetas.')
    return path, meta


# Conserva detectores, buffers, procedencia y estado de una cámara; no representa una cuenta de usuario.
class Session:
    # Inicializa una cámara con sus detectores diferidos y contadores de seguimiento.
    def __init__(self, language):
        self.language = language
        self.owner_id = None
        self.holistic = None
        self.detail_regions = {}
        self.processing_ms = 0.
        self.light_mode = False
        self.detail_detectors = {}
        self.detail_crops = {}
        self.inverted_detector = None
        self.inverted_until = 0.
        self.hand_detector = None
        self.snapshot_detector = None
        self.touched = time.monotonic()
        self.last_frame = 0.0
        self.last_hand_seen = 0.0
        self.hand_recovery_after = 0.0
        self.pose_recovery_after = 0.0
        self.pending_confirmation = None
        self.capture = None
        self.provenance = {}
        self.quality_gate = False
        # Bounded, in-memory metadata only: never images or landmarks.
        self.recognition_trace = deque(maxlen=120)
        # Mano de las últimas señas de una sola mano confirmadas (handedness.py): sirve
        # para leer las señas de dos manos de una persona zurda. No se borra con reset().
        self.hand_sides = deque(maxlen=6)
        self.window_side = None
        self.reset()

    # Vacía la secuencia y sus votos de reconocimiento sin cerrar la cámara ni borrar tomas guardadas.
    def reset(self):
        # Las frases guardan 1 de cada «stride» fotogramas: el buffer cubre el mismo tiempo.
        self.lia_presentation = None
        self.stride = frame_stride(self.language)
        self.frames = deque(maxlen=(SEQUENCE_LENGTH + SEQUENCE_LENGTH//2) * self.stride)
        self.frame_times = deque(maxlen=self.frames.maxlen)
        self.probabilities = deque(maxlen=5)
        self.stable_label = None
        self.stable_count = 0
        self.stable_misses = 0
        self.release_candidate = None
        self.recent_decisions = deque(maxlen=RECENT_WINDOWS)
        self.last_confirmed = None
        self.cooldown = 0
        self.no_hands = 0
        self.tracking_gap_start = None
        self.tracking_gap_frames = 0
        self.gesture_confirmed = False
        self.last_inference = 0
        self.last_model = None
        self.confirmed_tail = None
        self.pending_phrase = None      # frase estable que espera terminar (phrase_gate.py)
        self.pending_confidence = 0.

    def update_recognition_tracking(self, hands, usable, now):
        """Tolera hasta dos cuadros malos sin añadir puntos antiguos al modelo."""
        self.no_hands = 0 if hands else self.no_hands + 1
        if not usable:
            if self.tracking_gap_start is None:
                self.tracking_gap_start = now
            self.tracking_gap_frames += 1
        if self.tracking_gap_start is not None:
            expired = (now - self.tracking_gap_start >= HAND_GAP_SECONDS if TIMED_WINDOW and HAND_GAP_SECONDS > 0
                       else self.tracking_gap_frames > 2 or now - self.tracking_gap_start >= .55)
            if expired:
                self.frames.clear()
                self.frame_times.clear()
                self.probabilities.clear()
                self.stable_label = None
                self.stable_count = 0
                self.recent_decisions.clear()
            if self.no_hands >= 5:
                self.gesture_confirmed = False
                self.last_confirmed = None
            if usable:
                self.tracking_gap_start = None
                self.tracking_gap_frames = 0
            elif not expired and self.frames:
                return 'tracking-gap'
        return 'observing' if usable else 'quality-rejected'

    # Libera los detectores de video e imagen independientes de esta sesión.
    def close(self):
        for detector in self.detail_detectors.values():
            detector.close()
        if self.inverted_detector is not None:
            self.inverted_detector.close()
        if self.hand_detector is not None:
            self.hand_detector.close()
        if self.snapshot_detector is not None:
            self.snapshot_detector.close()
        if self.holistic is not None:
            self.holistic.close()


# Coordina cámaras, modelos, salas temporales, administración y entrenamiento del servidor.
class Runtime:
    # Crea el bloqueo compartido, las cachés y los registros en memoria del servidor.
    def __init__(self):
        self.lock = threading.RLock()
        self.startup_models_ready = threading.Event()
        self.startup_models_ready.set()
        self.sessions = {}
        self.conversations = {}
        self.models = {}
        self.model_signatures = {}
        self.snapshot_models = {}
        self.process = None
        self.job_id = None
        self.math_process = None
        self.recovered_training_checked = False
        self.recovered_training_pid = None
        self.admin = AdminGuard(WEB_DATA / 'admin' / 'auth.json', default_config=TEAM_CONFIG)

    # Abre una sala temporal con llaves separadas y genera su QR local cuando existe origen móvil HTTPS.
    def create_conversation(self, language, phone_origin):
        language_info(language)
        now = time.monotonic()
        for key, room in list(self.conversations.items()):
            if now >= room['expires']:
                self.close_conversation(key)
        if len(self.conversations) >= 8:
            oldest = min(self.conversations, key=lambda key: self.conversations[key]['created'])
            self.close_conversation(oldest)
        identifier = secrets.token_hex(12)
        desktop_key = secrets.token_urlsafe(32)
        phone_key = secrets.token_urlsafe(32)
        room = {'id': identifier, 'language': language, 'desktop_key': desktop_key,
                'phone_key': phone_key, 'created': now, 'expires': now + 3600,
                'phone_session': None, 'messages': [], 'next_message': 1, 'sign_drafts': {}}
        self.conversations[identifier] = room
        phone_url = f"{phone_origin}/phone/{identifier}/{phone_key}" if phone_origin else None
        qr = None
        if phone_url:
            import cv2
            matrix = cv2.QRCodeEncoder_create().encode(phone_url)
            matrix = cv2.copyMakeBorder(matrix, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            matrix = cv2.resize(matrix, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            ok, encoded = cv2.imencode('.png', matrix)
            if not ok:
                self.conversations.pop(identifier, None)
                raise ValueError('No se pudo generar el código QR.')
            qr = base64.b64encode(encoded.tobytes()).decode('ascii')
        return {'room': identifier, 'desktop_key': desktop_key, 'phone_url': phone_url,
                'qr_png': qr, 'expires_in': 3600, 'messages': [], 'phone_connected': False}

    # Valida la llave del participante y elimina salas vencidas antes de permitir su uso.
    def conversation(self, identifier, key, side):
        room = self.conversations.get(str(identifier or ''))
        key_name = 'desktop_key' if side == 'desktop' else 'phone_key'
        if room and time.monotonic() >= room['expires']:
            self.close_conversation(room['id'])
            room = None
        if (not room or not isinstance(key, str)
                or not secrets.compare_digest(room[key_name], key)):
            raise ValueError('El enlace de conversación venció o dejó de ser válido. Crea uno nuevo.')
        return room

    # Normaliza y añade un mensaje al historial acotado en memoria de la sala.
    def conversation_message(self, room, sender, text, kind='text', confidence=None):
        message = ' '.join(str(text or '').split())
        if not message or len(message) > 300:
            raise ValueError('Escribe un mensaje de 1 a 300 caracteres.')
        if kind not in ('text', 'sign'):
            raise ValueError('Tipo de mensaje no válido.')
        item = {'id': room['next_message'], 'sender': sender, 'text': message,
                'kind': kind, 'confidence': confidence, 'created_at': time.time()}
        room['next_message'] += 1
        room['messages'].append(item)
        room['messages'] = room['messages'][-80:]
        return item

    # Publica cada borrador que lleva cuatro segundos sin una seña confirmada nueva.
    def flush_sign_drafts(self, room):
        now = time.monotonic()
        for side, draft in list(room['sign_drafts'].items()):
            if now - draft['updated'] >= 4:
                self.conversation_message(room, draft['sender'], draft['text'], 'sign',
                                          sum(draft['confidence']) / len(draft['confidence']) if draft['confidence'] else None)
                del room['sign_drafts'][side]

    # Acumula letras o palabras por participante y reinicia la pausa de envío automático.
    def append_conversation_sign(self, room, side, text, confidence):
        self.flush_sign_drafts(room)
        text = ' '.join(str(text or '').split())
        if not text or len(text) > 300:
            raise ValueError('La seña reconocida no tiene un texto válido.')
        drafts = room['sign_drafts']
        draft = drafts.get(side)
        separator = '' if draft and draft['last_letter'] and len(text) == 1 else ' '
        combined = draft['text'] + separator + text if draft else text
        if len(combined) > 300:
            self.conversation_message(room, draft['sender'], draft['text'], 'sign',
                                      sum(draft['confidence']) / len(draft['confidence']) if draft['confidence'] else None)
            draft = None
            combined = text
        new_score = [] if confidence is None else [float(confidence)]
        scores = draft['confidence'] + new_score if draft else new_score
        drafts[side] = {'text': combined, 'updated': time.monotonic(), 'confidence': scores,
                        'last_letter': len(text) == 1, 'sender': 'Señas' if side == 'phone' else 'Computadora'}

    # Publica borradores vencidos y devuelve mensajes, conexión y tiempo restante de una sala.
    def conversation_state(self, room):
        self.flush_sign_drafts(room)
        return {'messages': room['messages'][-80:], 'phone_connected': room['phone_session'] in self.sessions,
                'expires_in': max(0, int(room['expires'] - time.monotonic())),
                'language': room['language'], 'locale': language_info(room['language'])['locale'],
                'sign_drafts': {side: draft['text'] for side, draft in room['sign_drafts'].items()},
                'sign_pause_seconds': 4}

    # Revoca la sala y libera la cámara del teléfono asociada.
    def close_conversation(self, identifier):
        room = self.conversations.pop(identifier, None)
        if room and room.get('phone_session'):
            item = self.sessions.pop(room['phone_session'], None)
            if item:
                item.close()

    # Atiende mensajes, cámara y fotos del teléfono limitados a la sala autorizada por su llave.
    def phone_request(self, route, payload):
        room = self.conversation(payload.get('room'), payload.get('key'), 'phone')
        if route == '/api/phone/state':
            return self.conversation_state(room)
        if route == '/api/phone/message':
            self.conversation_message(room, 'Teléfono', payload.get('text'))
            return self.conversation_state(room)
        if route == '/api/phone/join':
            if self.training():
                raise ValueError('Espera a que termine el entrenamiento para probar señas.')
            sid = room.get('phone_session')
            if sid in self.sessions:
                return {'joined': True, 'session': sid, **self.conversation_state(room)}
            if not self.load_model(room['language']):
                raise ValueError('Este perfil aún no tiene un modelo entrenado para reconocer señas.')
            sid = self.new_session(room['language'], 'Teléfono', 'móvil', quality_gate=True)
            room['phone_session'] = sid
            self.session(sid).owner_id = 'phone:' + room['id']
            return {'joined': True, 'session': sid, **self.conversation_state(room)}
        if route == '/api/phone/snapshot':
            sid = room.get('phone_session')
            if sid not in self.sessions:
                raise ValueError('Activa la cámara del teléfono antes de tomar la foto.')
            result = self.analyze_snapshot(sid, payload.get('image'))
            if result.get('accepted'):
                self.append_conversation_sign(room, 'phone', result['label']['text'], None)
            result['conversation'] = self.conversation_state(room)
            return result
        if route == '/api/phone/frame':
            sid = room.get('phone_session')
            if sid not in self.sessions:
                raise ValueError('Activa la cámara del teléfono para empezar.')
            result = self.frame({'session': sid, 'image': payload.get('image'), 'mode': 'preview' if payload.get('snapshot_mode') is True else 'test'})
            if result.get('confirmed'):
                self.append_conversation_sign(room, 'phone', result['confirmed'].get('text'), result.get('confidence'))
            result['conversation'] = self.conversation_state(room)
            return result
        if route == '/api/phone/leave':
            sid = room.get('phone_session')
            if sid:
                item = self.sessions.pop(sid, None)
                if item:
                    item.close()
                room['phone_session'] = None
            return {'left': True, **self.conversation_state(room)}
        raise ValueError('Acción de teléfono desconocida.')

    # Desactiva un modelo que contiene una clase modificada para evitar reconocer datos retirados.
    def invalidate_label_model(self, language, label):
        manifest = model_dir(language) / 'current.json'
        if not manifest.is_file():
            return False
        selection = json.loads(manifest.read_text(encoding='utf-8'))
        version = selection['version']
        if not isinstance(version, str) or len(version) != 32 or any(c not in '0123456789abcdef' for c in version):
            raise ValueError('La versión del modelo es inválida.')
        metadata = json.loads((manifest.parent / version / 'metadata.json').read_text(encoding='utf-8'))
        if label not in {item['id'] for item in metadata['labels']}:
            return False
        selection['requires_retraining'] = True
        selection['reason'] = 'Se borraron ejemplos de una seña entrenada. Reentrena para actualizar el vocabulario; el modelo anterior está desactivado.'
        temporary = manifest.with_suffix('.tmp')
        temporary.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, manifest)
        self.models.pop(language, None)
        for item in self.sessions.values():
            if item.language == language:
                item.reset()
        return True

    # Verifica administración y confirmación antes de archivar los ejemplos de una etiqueta.
    def delete_recordings(self, payload):
        self.admin.verify(payload.get('password'))
        if payload.get('confirmed') is not True:
            raise ValueError('Confirma que quieres borrar todos los ejemplos de esta palabra o letra.')
        if self.training() or any(item.capture for item in self.sessions.values()):
            raise ValueError('Detén las grabaciones y espera a que termine el entrenamiento antes de borrar ejemplos.')
        language, label = payload.get('language'), payload.get('label')
        # Desactivar primero: ni siquiera un fallo de archivo debe dejar
        # disponible una clase cuya eliminación ya se ha autorizado.
        validate_label(language, label)
        invalidated = self.invalidate_label_model(language, label)
        result = archive_label(language, label)
        result['model_invalidated'] = invalidated
        for item in self.sessions.values():
            if item.language == language:
                item.reset()
        return result

    # Recupera sesiones inactivas y abre una cámara con perfil y procedencia independientes.
    def new_session(self, language, participant="", camera="", quality_gate=False):
        language_info(language)
        now = time.monotonic()
        for key, item in list(self.sessions.items()):
            if now - item.touched >= 15:
                item.close()
                del self.sessions[key]
        if len(self.sessions) >= 4:
            raise ValueError('Ya hay cuatro sesiones abiertas. Detén una cámara y vuelve a intentarlo.')
        identifier = uuid.uuid4().hex
        self.sessions[identifier] = Session(language)
        self.sessions[identifier].quality_gate = quality_gate is True
        self.sessions[identifier].provenance = {'session_id': identifier, 'participant': str(participant or '')[:80], 'camera': str(camera or '')[:80]}
        return identifier

    # Valida una sesión de cámara y renueva su marca de actividad.
    def session(self, identifier):
        if identifier not in self.sessions:
            raise ValueError('La sesión terminó. Detén y vuelve a activar la cámara.')
        item = self.sessions[identifier]
        item.touched = time.monotonic()
        return item

    # Comprueba límites y operaciones pendientes y prepara una secuencia nueva para grabar.
    def start_capture(self, identifier, consecutive=False, batch_id=""):
        if not isinstance(consecutive, bool):
            raise ValueError('La opción de grabación consecutiva no es válida.')
        item = self.session(identifier)
        pending = pending_drafts(item.language)
        if item.owner_id:
            pending = [d for d in pending if team_access.draft_owner(item.language, d['id']) == item.owner_id]
        if pending and not consecutive:
            raise ValueError('Pon nombre o descarta la grabación pendiente antes de hacer otra, o usa una tanda consecutiva.')
        if len(pending) >= 100:
            raise ValueError('Hay 100 tomas pendientes en esta lengua. Nombra y guarda algunas antes de continuar.')
        if self.training() or item.capture:
            raise ValueError('Termina la operación actual antes de grabar otra secuencia.')
        item.reset()
        item.capture = {'points': [], 'hands': 0, 'quality_bad': 0, 'wait_frames': 0}
        item.provenance['batch_id'] = str(batch_id or '')[:80]
        return {'capturing': True}

    # Lee el progreso del entrenamiento y detecta trabajos cuyo proceso se interrumpió.
    def job(self):
        if not self.job_id:
            previous = sorted((WEB_DATA / 'jobs').glob('*.json'), key=lambda p:p.stat().st_mtime, reverse=True)
            if not previous:
                return None
            self.job_id = previous[0].stem
        path = WEB_DATA / 'jobs' / f'{self.job_id}.json'
        state = {'id': self.job_id, 'state': 'running', 'message': 'Preparando entrenamiento…', 'epoch': 0}
        if path.exists():
            state = json.loads(path.read_text(encoding='utf-8'))
        if state.get('state') == 'running' and self.process is None:
            pid = state.get('pid')
            if not process_alive(pid):
                state.update(state='failed', message='El entrenamiento se interrumpió. Los modelos anteriores siguen guardados.')
        if self.process is not None and self.process.poll() is not None and state['state'] == 'running':
            state.update(state='failed', message='El proceso terminó antes de completar el modelo. Revisa web_data/jobs/' + self.job_id + '.log')
        if 'result' in state:
            state['result'] = {k: v for k, v in state['result'].items() if k not in ('posture_vote', 'hand_guard', 'temporal_guard', 'split_hashes', 'split_groups')}
        return state

    # Comprueba si sigue vivo un entrenamiento iniciado o recuperado después de reiniciar.
    def training(self):
        if self.process is not None:
            return self.process.poll() is None
        if not self.recovered_training_checked:
            self.recovered_training_checked = True
            status = self.job() or {}
            if status.get('state') == 'running':
                self.recovered_training_pid = status.get('pid')
        if isinstance(self.recovered_training_pid, int):
            if process_alive(self.recovered_training_pid):
                return True
            self.recovered_training_pid = None
        return False

    # Reúne perfiles, vocabularios, ejemplos, modelos, actividad y trabajo para la interfaz.
    def state(self, *, include_studio=True):
        profiles = []
        for info in LANGUAGES:
            rows = (inventory if include_studio else stored_sample_counts)(info['id'])
            if include_studio:
                from synthetic_dataset import with_synthetic_counts
                rows = with_synthetic_counts(info['id'], rows)
            metadata = None
            error = None
            try:
                result = model_metadata(info['id'], public=not include_studio, summary=include_studio)
                metadata = {k: v for k, v in result[1].items() if k not in ('posture_vote', 'hand_guard', 'temporal_guard', 'split_hashes', 'split_groups')} if result else None
                if not result:
                    manifest = model_dir(info['id']) / 'current.json'
                    if manifest.is_file():
                        selection = json.loads(manifest.read_text(encoding='utf-8'))
                        if selection.get('requires_retraining'):
                            error = selection.get('reason', 'Reentrena el modelo tras borrar ejemplos.')
            except (ValueError, KeyError, OSError) as exc:
                error = str(exc)
            profiles.append({**info, 'labels': rows, 'model': metadata, 'model_error': error, 'drafts': pending_drafts(info['id']) if include_studio else [], 'alphabet': alphabet_status(info['id'], rows, metadata) if include_studio else None,
                             'catalog': catalog_status(info['id'], rows, metadata) if include_studio else None,
                             'phrasebook': phrasebook(info['id'])})
        old_model = ROOT / 'models' / 'lsm_model.h5'
        return {'profiles': profiles, 'minimum_samples': MIN_SAMPLES, 'recommended_samples': RECOMMENDED_SAMPLES, 'sequence_length': SEQUENCE_LENGTH,
                'target_fps': CAPTURE_FPS, 'token': TOKEN, 'job': self.job() if include_studio else None,
                'legacy_model': old_model.is_file(), 'activity': recent_activity() if include_studio else [], 'api_version': 2,
                'performance_warnings': self.performance_warnings(),
                'math_model': self.math_model_state(include_studio)}

    # Modelo de números del módulo de Matemáticas (math_lsm.py): resumen y entrenamiento.
    def math_model_state(self, include_studio):
        import math_lsm
        info = math_lsm.summary()
        result = {'labels': info['labels'], 'version': info['version']} if info else None
        if include_studio:
            result = {**(info or {}), 'available': bool(info), 'training': self.math_training()}
            if math_lsm.LOG_PATH.is_file():
                lines = math_lsm.LOG_PATH.read_text(encoding='utf-8', errors='replace').splitlines()
                result['log'] = lines[-8:]
        return result

    def math_training(self):
        return self.math_process is not None and self.math_process.poll() is None

    def start_math_training(self):
        """Genera variaciones y entrena en otro proceso: la cámara y la interfaz siguen libres."""
        import math_lsm
        if self.math_training() or self.training():
            raise ValueError('Ya hay un entrenamiento en curso.')
        math_lsm.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        math_lsm.LOG_PATH.write_text('', encoding='utf-8')
        env = os.environ.copy()
        env.update(TF_CPP_MIN_LOG_LEVEL='2', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
        self.math_process = subprocess.Popen(
            [sys.executable, '-u', str(ROOT / 'math_lsm.py'), '--generar', '--comparar', '--registro', str(math_lsm.LOG_PATH)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {'started': True}

    # Ahorro de energía, batería u OneDrive: avisos que explican por qué una PC va lenta.
    def performance_warnings(self):
        now = time.monotonic()
        cached = getattr(self, '_performance_warnings', None)
        if cached and now - cached[0] < 30:
            return cached[1]
        from platform_runtime import performance_warnings
        try:
            warnings = performance_warnings(ROOT)
        except Exception:   # Un aviso nunca debe impedir usar la app.
            warnings = []
        self._performance_warnings = (now, warnings)
        return warnings

    # Prepara el comparador de fotos con referencias entrenadas y grabaciones únicas de validación congelada.
    def prepare_snapshot(self, language):
        from snapshot_recognition import build_snapshot
        from web_dataset import load_sequence
        from sign_languages import dataset_dir
        bundle = model_metadata(language)
        if not bundle:
            raise ValueError('Primero necesitas un modelo activo para esta lengua.')
        directory, metadata = bundle
        signature = self.model_signature(language, directory)
        cached = self.snapshot_models.get(language)
        if cached and cached[0] == signature:
            return cached[1]
        split = metadata.get('split_hashes', {})
        reserved = set(split.get('validation', [])) - set(split.get('train', [])) - set(split.get('test', []))
        frames, targets, seen = [], [], set()
        for i, label in enumerate(metadata['labels']):
            for path in sorted((dataset_dir(language) / label['id']).glob('*.npz')):
                try:
                    points = load_sequence(path)
                except (ValueError, KeyError, OSError):
                    continue
                fingerprint = hashlib.sha256(points.tobytes()).hexdigest()
                if fingerprint in reserved and fingerprint not in seen:
                    seen.add(fingerprint)
                    # One real central observation per recording. Frames from
                    # one video are not counted as independent validations.
                    frame = points[len(points)//2]
                    if landmark_quality(frame)['usable']:
                        frames.append(frame); targets.append(i)
        result = build_snapshot(metadata, frames, targets)
        self.snapshot_models[language] = (signature, result)
        return result

    # Crea bajo demanda el detector independiente usado por fotos y recuperación del seguimiento.
    def image_detector(self, item):
        if item.snapshot_detector is None:
            import mediapipe as mp
            item.snapshot_detector = mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=1,
                                                                   min_detection_confidence=.5)
        return item.snapshot_detector

    def refine_downward_hand(self, item, image, result):
        """Refina dedos en un recorte local, conservando orientación y lateralidad."""
        import cv2
        from types import SimpleNamespace
        from utils import extract_keypoints
        height, width = image.shape[:2]
        now = time.monotonic()
        for side in ('left_hand_landmarks', 'right_hand_landmarks'):
            hand = getattr(result, side, None)
            previous = item.detail_regions.get(side)
            if previous and (now-previous['time'] > .35 or previous['image_size'] != (width,height)):
                item.detail_regions.pop(side,None)
                previous = None
            if hand is None:
                if not previous:
                    continue
                hand = previous['seed']
            xy = np.array([(p.x*width,p.y*height) for p in hand.landmark])
            axis = xy[9] - xy[0]
            inverted = bool(axis[1] >= max(8, .4 * np.linalg.norm(axis)))
            low, high = xy.min(axis=0), xy.max(axis=0)
            size = min(height, width, int(np.ceil(1.9 * max(high-low))))
            if size < 32:
                continue
            center = (low+high)/2
            if previous:
                # Seguir la muñeca actual sin arrastrar las puntas antiguas.
                predicted_center = previous['center'] + xy[0] - previous['wrist']
                center = .75 * predicted_center + .25 * center
                size = int(round(.8 * previous['size'] + .2 * size))
            size = min(size,height,width)
            x,y = np.clip((center-size/2).astype(int), 0, [width-size,height-size])
            # Si el recorte suavizado dejaría dedos fuera, usar el encuadre actual.
            if np.any(low < [x,y]) or np.any(high > [x+size,y+size]):
                size = min(height,width,max(32,int(np.ceil(1.9*max(high-low)))))
                center = (low+high)/2
                x,y = np.clip((center-size/2).astype(int),0,[width-size,height-size])
            # Un recorte fijo permite que Hands siga la misma palma entre
            # cuadros. No alternar dos manos dentro de un único tracker.
            from capture_quality import stable_hand_crop
            crop = stable_hand_crop(xy, (int(x), int(y), int(size)),
                                    item.detail_crops.get((side, inverted)), (width, height), now)
            x, y, size = crop[:3]
            old_crop = item.detail_crops.get((side, inverted))
            detector_key = (side, inverted)
            detector = item.detail_detectors.get(detector_key)
            if detector is None:
                import mediapipe as mp
                detector = mp.solutions.hands.Hands(static_image_mode=False,
                    max_num_hands=1, model_complexity=1)
                item.detail_detectors[detector_key] = detector
            elif old_crop is None or crop[:3] != old_crop[:3] or now-old_crop[3] > .35:
                # Cambió el sistema local de coordenadas: descartar el ROI
                # interno del tracker antes de procesar la imagen actual.
                detector.reset()
            item.detail_crops[detector_key] = crop
            roi = image[y:y+size,x:x+size]
            rgb = cv2.cvtColor(cv2.rotate(roi,cv2.ROTATE_180) if inverted else roi,cv2.COLOR_BGR2RGB)
            found = detector.process(rgb).multi_hand_landmarks
            if not found:
                continue
            candidate = found[0]
            for point in candidate.landmark:
                point.x = (x+(1-point.x if inverted else point.x)*size)/width
                point.y = (y+(1-point.y if inverted else point.y)*size)/height
                point.z *= size/width
            wrist = candidate.landmark[0]
            if np.linalg.norm([wrist.x*width-xy[0,0],wrist.y*height-xy[0,1]]) > .18*size:
                continue
            # Comparar solo detecciones del cuadro actual, nunca contra una
            # postura antigua: la mano puede moverse libremente entre cuadros.
            if getattr(result, side, None) is not None:
                from capture_quality import consistent_palm
                candidate_xy = np.array([(p.x*width, p.y*height) for p in candidate.landmark])
                if not consistent_palm(xy, candidate_xy):
                    continue
            fields = {k:getattr(result,k) for k in ('pose_landmarks','face_landmarks','left_hand_landmarks','right_hand_landmarks')}
            fields[side] = candidate
            refined = SimpleNamespace(**fields)
            if landmark_quality(extract_keypoints(refined))['usable']:
                # Guardar solo el encuadre de una detección actual. Nunca devolver
                # puntos viejos cuando la nueva imagen no contiene una mano.
                item.detail_regions[side] = dict(time=now,center=np.array([x+size/2,y+size/2]),
                    wrist=np.array([wrist.x*width,wrist.y*height]),size=size,
                    seed=candidate,image_size=(width,height))
                result = refined
        return result

    # Reintenta una pérdida reciente sobre la misma imagen, con frecuencia acotada y sin inventar puntos.
    def recover_hand_tracking(self, item, mirrored, result, now):
        from utils import hands_detected, mediapipe_detection, extract_keypoints
        if hands_detected(result) and landmark_quality(extract_keypoints(result))['usable']:
            item.last_hand_seen = now
            if getattr(item, 'light_mode', False):
                return result, False
            refined = self.refine_downward_hand(item, mirrored, result)
            return refined, refined is not result
        light = getattr(item, 'light_mode', False)
        if light and LIGHT_RECOVERY_SECONDS > 0:
            if now < getattr(item, 'light_recovery_after', 0.):
                return result, False
            item.light_recovery_after = now + LIGHT_RECOVERY_SECONDS
        if item.detail_regions:
            recovered = self.refine_downward_hand(item, mirrored, result)
            if recovered is not result:
                item.last_hand_seen = now
                return recovered, True
        # Durante un giro Holistic puede perder la mano aunque siga viendo
        # la muñeca. Hands busca la palma directamente en el fotograma actual.
        pose = getattr(result, 'pose_landmarks', None)
        if hasattr(result, 'left_hand_landmarks'):
            if now < item.hand_recovery_after:
                return result, False
            import cv2
            import mediapipe as mp
            from types import SimpleNamespace
            rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
            height, width = mirrored.shape[:2]
            slots = {}
            # Cada detector mantiene su propio seguimiento en una orientación fija.
            # Si el giro funcionó, probarlo primero en los siguientes fotogramas.
            prefer_inverted = now < item.inverted_until
            for inverted in (prefer_inverted, not prefer_inverted):
                attr = 'inverted_detector' if inverted else 'hand_detector'
                detector = getattr(item, attr)
                if detector is None:
                    detector = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1)
                    setattr(item, attr, detector)
                detection = detector.process(cv2.rotate(rgb, cv2.ROTATE_180) if inverted else rgb)
                labels = getattr(detection, 'multi_handedness', None) or ()
                for index, hand in enumerate(detection.multi_hand_landmarks or ()):
                    if inverted:
                        # Deshacer la rotación en x/y; z está referido a la muñeca.
                        for point in hand.landmark:
                            point.x, point.y = 1. - point.x, 1. - point.y
                    wrist = hand.landmark[0]
                    distances = sorted((np.hypot(wrist.x - pose.landmark[i].x,
                                                  (wrist.y - pose.landmark[i].y) * height / width), side)
                                       for i, side in ((15, 'left'), (16, 'right'))
                                       if pose and pose.landmark[i].visibility >= .5)
                    if distances:
                        distance, side = distances[0]
                        if len(distances) > 1 and distances[1][0] - distance < .025:
                            continue
                    if not distances or distance > .15:
                        if index >= len(labels) or not labels[index].classification:
                            continue
                        label = labels[index].classification[0]
                        side = label.label.lower()
                        if label.score < .9 or side not in ('left', 'right'):
                            continue
                        if any(visible_side == side for _, visible_side in distances):
                            continue
                        distance = 1 - label.score
                    if side not in slots or distance < slots[side][0]:
                        slots[side] = (distance, hand)
                if slots:
                    item.inverted_until = now + .8 if inverted else 0.
                    break
            if slots:
                recovered = SimpleNamespace(pose_landmarks=pose, face_landmarks=result.face_landmarks,
                    left_hand_landmarks=slots['left'][1] if 'left' in slots else result.left_hand_landmarks,
                    right_hand_landmarks=slots['right'][1] if 'right' in slots else result.right_hand_landmarks)
                if landmark_quality(extract_keypoints(recovered))['usable']:
                    item.last_hand_seen = now
                    return self.refine_downward_hand(item, mirrored, recovered), True
            # Reintentar en el próximo cuadro durante una toma o pérdida reciente.
            item.hand_recovery_after = now if item.capture or now-item.last_hand_seen < .8 else now + .10
        if not item.last_hand_seen or now-item.last_hand_seen > .8 or now < item.pose_recovery_after:
            return result, False
        item.pose_recovery_after = now + 1.
        _, recovered = mediapipe_detection(mirrored, self.image_detector(item))
        if not hands_detected(recovered) or not landmark_quality(extract_keypoints(recovered))['usable']:
            return result, False
        item.last_hand_seen = now
        # A successful independent re-detection can reinitialize a stuck tracker.
        if item.holistic is not None:
            item.holistic.close()
            item.holistic = None
        return recovered, True

    # Valida una imagen, detecta su postura de forma independiente y ejecuta la comparación experimental.
    def analyze_snapshot(self, identifier, encoded):
        import cv2
        from snapshot_recognition import classify_snapshot
        from utils import mediapipe_detection, extract_keypoints
        item = self.session(identifier)
        if self.training() or item.capture:
            raise ValueError('Termina la captura o el entrenamiento antes de comparar una foto.')
        if not isinstance(encoded, str) or len(encoded) > 1500000:
            raise ValueError('Imagen demasiado grande.')
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError('Imagen inválida.') from exc
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] > 1080 or image.shape[1] > 1920:
            raise ValueError('Imagen inválida o demasiado grande.')
        mirrored = cv2.flip(image, 1)
        from image_enhance import enhance
        _, result = mediapipe_detection(enhance(mirrored)[0], self.image_detector(item))
        points = extract_keypoints(result)
        quality = landmark_quality(points)
        warnings = hand_image_quality(mirrored, points)['warnings']
        if not quality['usable'] or warnings:
            return {'accepted':False,'label':None,'alternatives':[], 'reason':warnings[0] if warnings else quality['message']}
        return classify_snapshot(points, self.prepare_snapshot(item.language))

    # Obtiene firmas de manifiesto, metadatos y pesos para invalidar la caché cuando cambian.
    def model_signature(self, language, directory):
        paths = (model_dir(language) / 'current.json', directory / 'metadata.json', directory / 'model.keras')
        if (directory / 'geometry_forest.npz').is_file():
            paths += (directory / 'geometry_forest.npz',)
        return tuple((st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) for st in (path.stat() for path in paths))

    # Reutiliza un modelo sin cambios o valida y carga pesos y filtros compatibles desde disco.
    def load_model(self, language):
        cached = self.models.get(language)
        if cached and language in self.model_signatures:
            try:
                if self.model_signature(language, cached[0]) == self.model_signatures[language]:
                    return cached[1:]
            except OSError:
                pass  # A removed/replaced artifact must pass full validation.
        bundle = model_metadata(language)
        if not bundle:
            return None
        directory, meta = bundle
        cached = self.models.get(language)
        if not cached or cached[0] != directory or language in self.model_signatures:
            import tensorflow as tf
            model = load_inference_model(directory / 'model.keras')
            if tuple(model.input_shape[1:]) != (SEQUENCE_LENGTH, feature_dimension(meta.get('preprocessing'))) or model.output_shape[-1] != len(meta['labels']):
                raise ValueError('Las dimensiones del modelo no coinciden con sus metadatos.')
            # Reutilizar el grafo de inferencia evita ejecutar cada paso LSTM
            # desde Python en cada fotograma. El objeto conserva su API Keras.
            model.call = tf.function(model.call, reduce_retracing=True)
            for guard_name in ('hand_guard', 'temporal_guard'):
                for item in (meta.get(guard_name) or {}).get('classes', []):
                    item['references'] = np.asarray(item['references'], dtype=np.float32)
            if meta.get('posture_vote'):
                meta['posture_vote'] = load_vote(meta['posture_vote'],directory)
            self.models[language] = directory, model, meta
        self.model_signatures[language] = self.model_signature(language, directory)
        return self.models[language][1:]

    def retry_longer_motion(self, history, model, metadata, strict):
        """Recover a truncated gesture only when two longer views agree."""
        from motion_features import longer_motion_windows
        moving = set((metadata.get('motion_profile') or {}).get('moving_classes', []))
        if not moving:
            return None
        windows = longer_motion_windows(history, SEQUENCE_LENGTH)
        if not windows:
            return None
        prepared = np.stack([prepare_sequence(w, metadata.get('preprocessing')) for w in windows])
        probabilities = model_predict(model, prepared)
        probabilities = temperature_probabilities(probabilities, metadata.get('temperature', 1.))
        probabilities = apply_vote(prepared, probabilities, metadata.get('posture_vote'), raw=np.stack(windows))
        winners = probabilities.argmax(axis=1)
        if winners[0] not in moving or not np.all(winners == winners[0]):
            return None
        verdicts = [decision_details(w, p, metadata, strict=strict,
                        test_mode=metadata.get('recognition_runtime') != 'general-temporal-v1')
                    for w,p in zip(windows, probabilities)]
        if not all(v['accepted'] for v in verdicts):
            return None
        # Return the weaker accepted view, never a synthetic averaged score.
        index = int(np.argmin(probabilities[:, winners[0]]))
        return probabilities[index], verdicts[index]

    def retry_segmented_motion(self, history, model, metadata, strict):
        from recognition_runtime import segment_windows
        moving = set((metadata.get('motion_profile') or {}).get('moving_classes', []))
        if not moving:
            return None
        windows = segment_windows(history)
        if len(windows) != 2:
            return None
        prepared = np.stack([prepare_sequence(w, metadata.get('preprocessing')) for w in windows])
        probabilities = temperature_probabilities(model_predict(model, prepared), metadata.get('temperature', 1.))
        probabilities = apply_vote(prepared, probabilities, metadata.get('posture_vote'), raw=np.stack(windows))
        winners = probabilities.argmax(axis=1)
        if winners[0] not in moving or not np.all(winners == winners[0]):
            return None
        verdicts = [decision_details(w, p, metadata, strict=strict, test_mode=False)
                    for w, p in zip(windows, probabilities)]
        if not all(v['accepted'] for v in verdicts):
            return None
        weakest = int(np.argmin(probabilities[:, winners[0]]))
        return probabilities[weakest], verdicts[weakest]

    def retry_viewpoint(self, points, probabilities, model, metadata, strict):
        """Reevalúa una ventana rechazada bajo dos variaciones leves de cámara."""
        original_index = int(np.argmax(probabilities))
        policy = (metadata.get('decision_policy') or {}).get('classes', {})
        if policy.get(str(original_index), {}).get('supported') is False:
            # A repeated inference cannot change calibration support. Avoid
            # two extra model evaluations on every frame of a blocked class.
            return None
        views, _ = augment_viewpoints(points[None], np.array([0]))
        prepared = np.stack([prepare_sequence(view, metadata.get('preprocessing')) for view in views[1:]])
        variants = model_predict(model, prepared)
        variants = temperature_probabilities(variants, metadata.get('temperature', 1.))
        variants = apply_vote(prepared, variants, metadata.get('posture_vote'), raw=np.stack(views[1:]))
        consensus = (probabilities + variants.sum(axis=0)) / 3
        original_index = int(np.argmax(probabilities))
        if consensus.argmax() != original_index or not np.all(variants.argmax(axis=1) == original_index):
            return None
        verdict = decision_details(points, consensus, metadata, strict=strict,
            test_mode=metadata.get('recognition_runtime') != 'general-temporal-v1')
        return (consensus, verdict) if verdict['accepted'] else None

    def retry_other_layout(self, points, model, metadata, strict):
        """Una sola mano y rechazada: prueba la otra mano solo para X, Z y No (handedness.py)."""
        from handedness import OTHER_LAYOUT_TEXTS, clear_side, mirror
        if clear_side(points) is None:
            return None
        flipped = mirror(points)
        prepared = prepare_sequence(flipped, metadata.get('preprocessing'))[None]
        probs = model_predict(model, prepared)
        probs = temperature_probabilities(probs, metadata.get('temperature', 1.))
        probs = apply_vote(prepared, probs, metadata.get('posture_vote'), raw=flipped[None])[0]
        if metadata['labels'][int(np.argmax(probs))]['text'].casefold() not in OTHER_LAYOUT_TEXTS:
            return None
        verdict = decision_details(flipped, probs, metadata, strict=strict,
                                   test_mode=metadata.get('recognition_runtime') != 'general-temporal-v1')
        return (probs, verdict, flipped) if verdict['accepted'] else None

    def retry_repeated_sign(self, points, model, metadata, strict, observed=None):
        """Seña hecha una sola vez: la lee como las tomas repetidas (solo REPEATED_SIGNS)."""
        tiled = repeated_window(points, observed=observed)
        if tiled is None:
            return None
        prepared = prepare_sequence(tiled, metadata.get('preprocessing'))[None]
        probs = model_predict(model, prepared)
        probs = temperature_probabilities(probs, metadata.get('temperature', 1.))
        probs = apply_vote(prepared, probs, metadata.get('posture_vote'), raw=tiled[None])[0]
        if metadata['labels'][int(np.argmax(probs))]['text'].casefold() not in REPEATED_SIGNS:
            return None
        verdict = decision_details(tiled, probs, metadata, strict=strict,
                                   test_mode=metadata.get('recognition_runtime') != 'general-temporal-v1')
        return (probs, verdict) if verdict['accepted'] else None

    def retry_i_with_other_hand(self, points, model, metadata, strict):
        """Verifica I en la otra mano solo después de un rechazo normal."""
        from motion_features import motion_summary
        from recognition_features import regions, hand_descriptor, nearest_distance

        labels = metadata['labels']
        index = next((i for i, label in enumerate(labels) if label['text'].casefold() == 'i'), None)
        guard = metadata.get('hand_guard') or {}
        if index is None or guard.get('version') != 'finger-contrast-v2':
            return None
        left, right = regions(points)[-2:]
        if np.any(left) or np.mean(np.any(right, axis=(1,2))) < .9:
            return None
        if motion_summary(points)['extent'] > .12:
            return None

        reflected = points.copy()
        pose, face, left, right = regions(reflected)
        for region in (pose, face, left, right):
            region[...,0] = np.where(np.any(region[...,:3] != 0,axis=-1),1-region[...,0],0)
        left[:], right[:] = right.copy(), left.copy()
        for a,b in zip(range(11,33,2),range(12,33,2)):
            pose[:,[a,b]] = pose[:,[b,a]]

        descriptor = hand_descriptor(reflected, True, guard.get('descriptor_version'))
        distances = [nearest_distance(descriptor,row['references']) for row in guard['classes']]
        own = distances[index]
        competitors = [distance for j,distance in enumerate(distances) if j != index]
        if not competitors or own > .7 * guard['classes'][index]['max_distance'] or own > .8 * min(competitors):
            return None

        prepared = prepare_sequence(reflected,metadata.get('preprocessing'))
        probabilities = model_predict(model, prepared[None,...])[0]
        probabilities = temperature_probabilities(probabilities,metadata.get('temperature',1.))
        probabilities = apply_vote(prepared,probabilities,metadata.get('posture_vote'),raw=reflected)
        if probabilities.argmax() != index or probabilities[index] < (.95 if strict else .90):
            return None
        verdict = decision_details(reflected,probabilities,metadata,strict=strict,test_mode=True)
        return (probabilities,verdict) if verdict['accepted'] else None

    # Procesa un fotograma: seguimiento, calidad, captura o inferencia con filtros y confirmación temporal.
    def frame(self, payload):
        if 'confirmation_ack' not in payload:
            return self._frame(payload)
        session = self.session(payload.get('session'))
        pending = session.pending_confirmation
        if pending and payload.get('confirmation_ack') == pending['confirmation_id']:
            session.pending_confirmation = None
        result = self._frame(payload)
        if result.get('confirmed'):
            session.pending_confirmation = {
                'confirmation_id': uuid.uuid4().hex,
                'confirmed': result['confirmed'],
                'confirmed_confidence': result['confidence'],
            }
        if session.pending_confirmation:
            result.update(session.pending_confirmation)
        return result

    def _frame(self, payload):
        # El intervalo de transporte excluye TODO el trabajo local: inicializar
        # MediaPipe, cargar el modelo, inferir y escribir la toma en disco.
        session = self.session(payload.get('session'))
        started = time.perf_counter()
        try:
            result = self._process_frame(payload)
            total = (time.perf_counter()-started)*1000
            result.setdefault('timings_ms', {})['total'] = round(total, 2)
            result['latency_ms'] = round(total)
            session.processing_ms = total if not session.processing_ms else .8 * session.processing_ms + .2 * total
            if LIGHT_MODE_MS > 0:
                if not session.light_mode and session.processing_ms > LIGHT_MODE_MS:
                    session.light_mode = True
                elif session.light_mode and session.processing_ms < LIGHT_MODE_EXIT_MS:
                    session.light_mode = False
            result['light_mode'] = session.light_mode
            return result
        finally:
            session.last_frame = time.monotonic()

    def _process_points(self, session, payload, now):
        """Puntos ya detectados en el dispositivo (celular o computadora modesta).

        El navegador corre el mismo MediaPipe Holistic sobre la imagen en espejo y
        envía los 492 valores con el mismo orden que ``extract_keypoints``. Así el
        servidor no decodifica imágenes ni corre MediaPipe: solo reconoce.
        """
        stage = time.perf_counter()
        values = payload.get('points')
        if not isinstance(values, list) or len(values) != 492:
            raise ValueError('Los puntos deben ser 492 valores.')
        try:
            points = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError('Puntos no válidos.') from exc
        if not np.all(np.isfinite(points)) or np.any(np.abs(points) > 10):
            raise ValueError('Puntos fuera de rango.')
        hands = bool(np.any(points[366:492] != 0))
        gap = now - session.last_frame if session.last_frame else 0
        interrupted = gap > 1.0 and session.capture is not None
        if gap > 1.0:
            session.reset()
            session.capture = None
        client_ms = payload.get('client_tracking_ms')
        output = {'hands': hands, 'tracking_recovered': False, 'local_tracking': True,
                  'buffer': min(len(session.frames) // session.stride, SEQUENCE_LENGTH), 'captured': 0, 'draft_id': None,
                  'candidate': None, 'confirmed': None, 'confidence': 0, 'stability': 0,
                  'stability_required': STABILITY_FRAMES, 'rejection_reason': None, 'rejection_code': None}
        if payload.get('show_hand_rig') is True:
            pose = points[:132].reshape(33, 4)
            from rig_overlay import UPPER_BODY_INDICES
            output['body_rig'] = {int(i): [round(float(pose[i, 0]), 5), round(float(pose[i, 1]), 5)]
                                  for i in UPPER_BODY_INDICES
                                  if pose[i, 3] >= .5 and 0 <= pose[i, 0] <= 1 and 0 <= pose[i, 1] <= 1}
            output['hand_rig'] = [[[round(float(x), 5), round(float(y), 5)] for x, y, _ in hand.reshape(21, 3)]
                                  for hand in (points[366:429], points[429:492]) if np.any(hand)]
        quality = landmark_quality(points)
        quality['warnings'] = []
        quality['image_scope'] = 'device'
        output.update(quality=quality, phase='waiting', alternatives=[], latency_ms=0)
        output['timings_ms'] = {'decode': 0., 'tracking': round(float(client_ms), 2) if isinstance(client_ms, (int, float)) else 0.,
                                'quality': round((time.perf_counter() - stage) * 1000, 2)}
        if interrupted:
            output.update(phase='capture-interrupted', capture_error=
                'La toma se interrumpió entre fotogramas y no se guardó. La cámara sigue activa; vuelve a grabar la seña completa.')
            return output
        if session.capture is not None:
            raise ValueError('Para grabar tomas del dataset usa la cámara de la computadora (detección en el servidor).')
        return self.recognize(session, points, hands, quality, output, now, payload)

    def _process_frame(self, payload):
        now = time.monotonic()
        if self.training():
            raise ValueError('Espera a que termine el entrenamiento antes de usar la cámara.')
        session = self.session(payload.get('session'))
        if payload.get('points') is not None:
            return self._process_points(session, payload, now)
        import cv2
        from utils import mediapipe_detection, extract_keypoints, hands_detected
        stage = time.perf_counter()
        encoded = payload.get('image', '')
        if not isinstance(encoded, str) or len(encoded) > 1500000:
            raise ValueError('Fotograma demasiado grande.')
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError('Fotograma no válido.') from exc
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[0] > 1080 or image.shape[1] > 1920:
            raise ValueError('Envía una imagen JPEG de hasta 1920 × 1080.')
        decode_ms = (time.perf_counter()-stage)*1000
        gap = now - session.last_frame if session.last_frame else 0
        interrupted = gap > 1.0 and session.capture is not None
        if gap > 1.0:
            session.reset()
            session.capture = None
        if session.holistic is None:
            import mediapipe as mp
            session.holistic = mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=.5, min_tracking_confidence=.5)
        stage = time.perf_counter()
        mirrored = cv2.flip(image, 1)
        # Poca luz: el detector recibe la imagen aclarada; los
        # avisos de luz siguen midiendo la imagen original (image_enhance.py).
        from image_enhance import enhance
        detected, light_fix = enhance(mirrored)
        _, results = mediapipe_detection(detected, session.holistic)
        tracking_ms = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        results, recovered = self.recover_hand_tracking(session, detected, results, now)
        points = extract_keypoints(results)
        hands = hands_detected(results)
        recovery_ms = (time.perf_counter()-stage)*1000
        stage = time.perf_counter()
        output = {'hands': hands, 'tracking_recovered': recovered, 'light_fix': light_fix, 'buffer': min(len(session.frames) // session.stride, SEQUENCE_LENGTH), 'captured': 0, 'draft_id': None,
                  'candidate': None, 'confirmed': None, 'confidence': 0, 'stability': 0,
                  'stability_required': STABILITY_FRAMES, 'rejection_reason': None, 'rejection_code': None}
        if payload.get('show_hand_rig') is True:
            output['body_rig'] = upper_body_rig(getattr(results, 'pose_landmarks', None))
            output['hand_rig'] = [
                [[round(float(p.x), 5), round(float(p.y), 5)] for p in hand.landmark]
                for hand in (results.left_hand_landmarks, results.right_hand_landmarks)
                if hand is not None
            ]
        quality = landmark_quality(points)
        visual = hand_image_quality(mirrored, points)
        quality['warnings'] = visual['warnings']
        quality['image_scope'] = visual['scope']
        output.update(quality=quality, phase='waiting', alternatives=[], latency_ms=0)
        output['timings_ms'] = {'decode': round(decode_ms, 2), 'tracking': round(tracking_ms, 2),
                                'recovery': round(recovery_ms, 2),
                                'quality': round((time.perf_counter()-stage)*1000, 2)}
        if interrupted:
            # La toma parcial no se guarda ni se reinicia a espaldas del usuario.
            # Mantener el visor permite repetirla sin volver a abrir la cámara.
            output.update(phase='capture-interrupted', capture_error=
                'La toma se interrumpió entre fotogramas y no se guardó. La cámara sigue activa; vuelve a grabar la seña completa.')
            return output
        if session.quality_gate and visual['warnings']:
            quality['usable'] = False
            quality['message'] = visual['warnings'][0]
        if session.capture is not None:
            capture = session.capture
            if session.quality_gate and not capture['points'] and not quality['usable']:
                capture['wait_frames'] += 1
                output['phase'] = 'waiting-for-hands'
                if capture['wait_frames'] >= 50:
                    session.capture = None
                    raise ValueError('No se pudo iniciar una toma válida. Revisa la luz y el encuadre y vuelve a grabar.')
                return output
            output['phase'] = 'capturing'
            if TIMED_WINDOW:
                # La toma cubre siempre el mismo tiempo (3 s; 6 s en frases),
                # remuestreada a 10 fps. Antes contaba cuadros: en una computadora
                # lenta una toma de 3 s duraba 6–10 s y el movimiento quedaba
                # guardado a otra velocidad que el resto, lo que confunde al
                # modelo justo en las señas con movimiento y en las frases.
                step = session.stride / CAPTURE_FPS
                capture.setdefault('times', []).append(now)
                capture['quality_bad'] = capture.get('quality_bad', 0) + int(not quality['usable'])
                capture['points'].append(points)
                capture['hands'] += int(hands)
                received = len(capture['points'])
                span = capture['times'][-1] - capture['times'][0]
                fps = (received - 1) / span if span > 0 else None
                sparse = fps is not None and fps < MIN_CAPTURE_FPS
                if sparse:
                    # Demasiado pocos cuadros para reconstruir el movimiento:
                    # se conserva el conteo de cuadros y se avisa.
                    output['captured'] = len(capture['points'][::session.stride])
                else:
                    output['captured'] = min(int(span / step + 1e-6) + 1, SEQUENCE_LENGTH)
                if output['captured'] < SEQUENCE_LENGTH:
                    return output
                if sparse:
                    sequence = capture['points'][::session.stride][:SEQUENCE_LENGTH]
                    output['capture_warning'] = (f'La computadora procesó solo {fps:.1f} cuadros por segundo; '
                                                 'esta toma puede quedar más lenta que las demás.')
                else:
                    sequence = timed_history(capture['points'], capture['times'], step)[-SEQUENCE_LENGTH:]
                provenance = {**(session.provenance or {}), 'capture_fps': round(fps, 2) if fps else None}
            else:
                capture['seen'] = capture.get('seen', 0) + 1
                if (capture['seen'] - 1) % session.stride:
                    # Perfil de frases: este fotograma solo marca el paso del tiempo.
                    output['captured'] = len(capture['points'])
                    return output
                capture['quality_bad'] = capture.get('quality_bad', 0) + int(not quality['usable'])
                capture['points'].append(points)
                capture['hands'] += int(hands)
                output['captured'] = len(capture['points'])
                if len(capture['points']) < SEQUENCE_LENGTH:
                    return output
                received, sequence, provenance = SEQUENCE_LENGTH, capture['points'], session.provenance
            session.capture = None
            if capture['hands'] < received * .8:
                raise ValueError('Las manos no fueron visibles en suficientes fotogramas. Repite la seña.')
            if session.quality_gate and capture['quality_bad'] > received * .2:
                raise ValueError('La toma perdió calidad o parte de las manos. Repite con buena luz y los dedos dentro del encuadre.')
            if session.quality_gate and sequence_quality(sequence)['boundary_warning']:
                output['capture_warning'] = ' '.join(filter(None, [output.get('capture_warning'),
                    'La toma terminó con movimiento. Revisa que la seña esté completa antes de integrarla.']))
            output['draft_id'] = save_draft(session.language, sequence, provenance)
            session.reset()
            return output
        if payload.get('mode') != 'test':
            return output
        if payload.get('lia_presentation') is True:
            return self.recognize(session, points, hands, quality, output, now, payload,
                                  image_aspect=image.shape[1] / image.shape[0])
        return self.recognize(session, points, hands, quality, output, now, payload)

    # Reconoce a partir de los puntos de un fotograma: buffer, modelo, filtros y estabilidad.
    # Separado de la cámara para poder reproducir tomas grabadas y medir la confirmación.
    def recognize(self, session, points, hands, quality, output, now, payload, image_aspect=None):
        if payload.get('lia_presentation') is True and session.language == 'lsm' and image_aspect:
            from lia_presentation import Presentation
            if session.lia_presentation is None:
                session.reset()
                session.lia_presentation = Presentation()
            result = session.lia_presentation.step(points, now, image_aspect)
            output.update(lia_presentation=True, **result)
            return output
        if session.lia_presentation is not None:
            session.reset()
        started = time.perf_counter()
        math_bundle = None
        if payload.get('math') is True:
            import math_lsm
            math_bundle = math_lsm.load_model()
        if math_bundle is not None:
            # Matemáticas: solo números, con su propio modelo y «Seña no encontrada».
            if getattr(session, 'math_reading', None) is None:
                session.math_reading = math_lsm.MathReading()
                session.reset()
            usable = bool(hands) and (quality.get('usable') or not session.quality_gate)
            output.update(session.math_reading.step(points, usable, quality.get('message'), now, math_bundle))
            result = output
        else:
            if getattr(session, 'math_reading', None) is not None:
                session.math_reading = None
                session.reset()
            result = self._recognize(session, points, hands, quality, output, now, payload)
        result['recognition_state'] = ('no_hands' if not hands else
            'low_quality' if not quality.get('usable') else 'confirmed' if result.get('confirmed') else
            'accepted' if result.get('candidate') else 'unknown' if result.get('rejection_code') == 'hand' else
            'uncertain' if result.get('rejection_code') else 'warming_up')
        result.setdefault('timings_ms', {})['recognition'] = round((time.perf_counter()-started)*1000, 2)
        result['latency_ms'] = round(result['timings_ms']['recognition'])
        session.recognition_trace.append({
            'at': round(now, 3), 'hands': bool(hands), 'usable': bool(quality.get('usable')),
            'phase': result.get('phase'), 'code': result.get('rejection_code'),
            'candidate': (result.get('candidate') or result.get('proposed_candidate') or {}).get('id'),
            'confirmed': (result.get('confirmed') or {}).get('id'),
            'confidence': float(result.get('confidence', 0)), 'stability': result.get('stability', 0),
            'expected': payload['expected_label'][:80] if isinstance(payload.get('expected_label'), str) else None,
            'alternatives': result.get('alternatives', []),
            'window': result.get('temporal_window', 'standard'), 'timings_ms': dict(result['timings_ms'])})
        return result

    def _recognize(self, session, points, hands, quality, output, now, payload):
        usable = hands and (quality['usable'] or not session.quality_gate)
        tracking_phase = session.update_recognition_tracking(hands, usable, now)
        if not usable:
            from phrase_gate import hands_released, released_phrase
            if getattr(session, 'pending_phrase', None) and hands_released(session, now, tracking_phase):
                # La persona bajó las manos al terminar la frase: se confirma ahora.
                label = released_phrase(session, now)
                if label is not None:
                    output.update(phase='confirmed', confirmed=label, candidate=label,
                                  confidence=session.pending_confidence)
                    session.gesture_confirmed = True
                    session.last_confirmed = label['id']
                    session.cooldown = now + COOLDOWN_SECONDS
                    # El gesto terminó: la siguiente seña (aunque sea la misma frase) empieza de cero.
                    session.stable_label = None
                    session.stable_count = 0
                    session.stable_since_label = None
                    session.recent_decisions.clear()
                    return output
            candidate = getattr(session, 'release_candidate', None)
            if candidate and hands_released(session, now, tracking_phase):
                # Nosotros, Esto, Para o Ustedes hecha una sola vez: ya se leyó bien varias
                # veces seguidas y la persona bajó las manos antes de completar la estabilidad.
                session.release_candidate = None
                label = candidate['label']
                repeated = session.gesture_confirmed and session.last_confirmed == label['id']
                if candidate['count'] >= RELEASE_READINGS and not repeated and now >= session.cooldown:
                    output.update(phase='confirmed', confirmed=label, candidate=label,
                                  confidence=candidate['confidence'], accepted_by='released')
                    session.gesture_confirmed = True
                    session.last_confirmed = label['id']
                    session.cooldown = now + COOLDOWN_SECONDS
                    session.stable_label = None
                    session.stable_count = 0
                    session.stable_since_label = None
                    session.recent_decisions.clear()
                    return output
            if TIMED_WINDOW and HAND_GAP_SECONDS > 0 and tracking_phase == 'tracking-gap':
                # Se conserva el tiempo y el cuerpo; la mano se reconstruye después.
                blank = np.array(points, dtype=np.float32, copy=True)
                blank[366:492] = 0
                session.frames.append(blank)
                session.frame_times.append(now)
            output['buffer'] = min(len(session.frames) // session.stride, SEQUENCE_LENGTH)
            output['phase'] = tracking_phase
            output['rejection_code'] = 'capture_quality'
            output['rejection_reason'] = quality['message']
            return output
        session.frames.append(points)
        session.frame_times.append(now)
        step = session.stride / CAPTURE_FPS
        if TIMED_WINDOW:
            covered = int((session.frame_times[-1] - session.frame_times[0]) / step + 1e-6) + 1
            output['buffer'] = min(covered, SEQUENCE_LENGTH)
            bundle = self.load_model(session.language)
            minimum = SEQUENCE_LENGTH
            words_only = False
            if MIN_WINDOW_SECONDS > 0 and bundle and bundle[1].get('speed_augmentation'):
                minimum = min(SEQUENCE_LENGTH, int(round(MIN_WINDOW_SECONDS / step)) + 1)
            elif WORD_MIN_WINDOW_SECONDS > 0 and bundle and session.stride == 1:
                # Solo el perfil de señas sueltas; las frases de ≈6 s esperan su ventana.
                minimum = min(SEQUENCE_LENGTH, int(round(WORD_MIN_WINDOW_SECONDS / step)) + 1)
                words_only = covered < SEQUENCE_LENGTH
            ready = covered >= minimum
        else:
            output['buffer'] = min(len(session.frames) // session.stride, SEQUENCE_LENGTH)
            ready = len(session.frames) >= SEQUENCE_LENGTH * session.stride
            bundle = self.load_model(session.language)
            words_only = False
        if not bundle or not ready:
            return output
        model, metadata = bundle
        stability_frames = max(1, int(metadata.get('stability_frames', STABILITY_FRAMES)))
        sensitive = payload.get('sensitive') is True and payload.get('strict') is not True
        if sensitive:
            metadata = {**metadata, 'live_sensitive': True}
            stability_frames = max(3, stability_frames - 1)
        output['stability_required'] = stability_frames
        model_identity = (metadata.get('version'), metadata.get('created_at'), sensitive, payload.get('strict') is True)
        if session.last_model != model_identity:
            session.probabilities.clear()
            session.stable_label = None
            session.stable_count = 0
            session.recent_decisions.clear()
            session.gesture_confirmed = False
            session.last_confirmed = None
            session.cooldown = 0
            session.last_inference = 0
            session.last_model = model_identity
        if now - session.last_inference < .10:
            output['phase'] = 'observing'
            output['inference_skipped'] = True
            return output
        session.last_inference = now
        # Mismo muestreo que la captura, terminando en el fotograma más reciente.
        if TIMED_WINDOW:
            history = timed_history(fill_hand_gaps(session.frames, session.frame_times),
                                    session.frame_times, step)
        else:
            history = np.stack(session.frames)[::-1][::session.stride][::-1]
        observed = len(history)
        if len(history) < SEQUENCE_LENGTH:
            history = np.concatenate([np.repeat(history[:1], SEQUENCE_LENGTH - len(history), 0), history])
        if HANDEDNESS:
            # Persona zurda: la ventana se refleja para leerla como las tomas de entrenamiento.
            from handedness import clear_side, mirror, should_mirror
            window = history[-SEQUENCE_LENGTH:]
            session.window_side = clear_side(window)
            if should_mirror(window, session.hand_sides, now, HAND_MEMORY):
                history = mirror(history)
                output['mirrored'] = True
        raw_sequence = history[-SEQUENCE_LENGTH:]
        stage = time.perf_counter()
        sequence = prepare_sequence(raw_sequence, metadata.get('preprocessing'))
        timings = output.setdefault('timings_ms', {})
        timings['features'] = round((time.perf_counter()-stage)*1000, 2)
        stage = time.perf_counter()
        probs = model_predict(model, sequence[None, ...])[0]
        probs = temperature_probabilities(probs, metadata.get('temperature', 1.))
        probs = apply_vote(sequence, probs, metadata.get('posture_vote'), raw=raw_sequence)
        # Modo presentación: solo se puede elegir entre las señas de la frase.
        allowed = vocabulary_mask(metadata, payload.get('vocabulary'))
        probs = restrict(probs, allowed)
        timings['inference'] = round((time.perf_counter()-stage)*1000, 2)
        stage = time.perf_counter()
        if metadata.get('decision_input') == 'single-window-v1':
            # Calibrate and decide on the same window. Consecutive accepted
            # windows below provide stability without mixing prior gestures.
            session.probabilities.clear()
        else:
            # Preserve the decision behavior of previously saved models.
            session.probabilities.append(probs)
            probs = np.mean(session.probabilities, axis=0)
        if words_only and len(metadata['labels'][int(np.argmax(probs))].get('text', '')) < 2:
            # Ventana parcial que parece una letra: esperar la ventana completa.
            output['phase'] = 'observing'
            return output
        strict = payload.get('strict') is True
        general = metadata.get('recognition_runtime') == 'general-temporal-v1'
        details = decision_details(raw_sequence, probs, metadata, strict=strict, test_mode=not general)
        main_reading = (probs, details, raw_sequence)
        timings['decision'] = round((time.perf_counter()-stage)*1000, 2)
        stage = time.perf_counter()
        from recognition_runtime import motion_retry_needed
        motion_retry = (not general or motion_retry_needed(probs, metadata)) and not session.light_mode
        # Un reintento puede reforzar la lectura original, pero un desacuerdo
        # entre manos/ángulos debe esperar una nueva ventana estable.
        original_index = int(np.argmax(probs))
        original_label = metadata['labels'][original_index]['text'].casefold()
        held_j = session.gesture_confirmed and any(
            label['id'] == session.last_confirmed and label['text'].casefold() == 'j'
            for label in metadata['labels']
        )
        if not general and not details['accepted'] and original_label == 'i' and not held_j and not session.light_mode:
            retry = self.retry_i_with_other_hand(raw_sequence, model, metadata, strict)
            if retry is not None and int(np.argmax(retry[0])) == original_index:
                probs, details = retry
        if general and motion_retry and not details['accepted']:
            retry = self.retry_segmented_motion(history, model, metadata, strict)
            if retry is not None:
                probs, details = retry
                output['temporal_window'] = 'segmented'
        if motion_retry and not details['accepted']:
            retry = self.retry_longer_motion(history, model, metadata, strict)
            if retry is not None:
                probs, details = retry
                output['temporal_window'] = 'extended'
        if not details['accepted'] and metadata.get('decision_input') == 'single-window-v1' and not session.light_mode:
            retry = self.retry_viewpoint(raw_sequence, probs, model, metadata, strict)
            if retry is not None:
                probs, details = retry
        if not details['accepted'] and HANDEDNESS and OTHER_LAYOUT and not session.light_mode:
            retry = self.retry_other_layout(raw_sequence, model, metadata, strict)
            if retry is not None:
                probs, details, raw_sequence = retry
                output['mirrored'] = not output.get('mirrored', False)
        if not details['accepted'] and REPEATED_SIGNS:
            retry = self.retry_repeated_sign(raw_sequence, model, metadata, strict, observed)
            if retry is not None:
                probs, details = retry
                output['temporal_window'] = 'repeated'
        if allowed is not None and not allowed[int(np.argmax(probs))]:
            # Un reintento propuso una seña fuera de la frase: se queda la lectura normal.
            probs, details, raw_sequence = main_reading
            output.pop('temporal_window', None)
        timings['retries'] = round((time.perf_counter()-stage)*1000, 2)
        index = int(np.argmax(probs))
        label = metadata['labels'][index]
        confidence = float(probs[index])
        output.update(candidate=label, confidence=confidence, phase='observing',
                      alternatives=[{**metadata['labels'][int(i)], 'confidence': float(probs[i])} for i in np.argsort(probs)[-3:][::-1]])
        if general and session.gesture_confirmed and label['id'] != session.last_confirmed:
            from recognition_runtime import held_motion
            previous_index = next((i for i, row in enumerate(metadata['labels']) if row['id'] == session.last_confirmed), -1)
            if held_motion(raw_sequence, session.confirmed_tail, previous_index, metadata):
                details = {'accepted': False, 'code': 'motion_hold',
                           'reason': 'Seña con movimiento ya confirmada. Inicia el siguiente gesto.'}
        from phrase_gate import accept_sustained, sustained
        from recognition_decision import evidence
        details = accept_sustained(details, label, sustained(session, label, confidence, now),
                                   lambda: evidence(raw_sequence, index, metadata, confidence))
        if details.get('sustained'):
            output['accepted_by'] = 'sustained'
        decision = details['accepted']
        session.recent_decisions.append((label['id'], bool(decision)))
        output['rejection_reason'] = details.get('reason')
        output['rejection_code'] = details.get('code')
        if not decision:
            # Keep the model proposal visible without treating it as accepted.
            output['proposed_candidate'] = label
            output['candidate'] = None
            if not output['rejection_reason']:
                output['rejection_reason'] = 'Seña ambigua. Mantén el gesto o vuelve a empezar.'
            output['phase'] = 'uncertain'
        from recognition_stability import update_stability
        update_stability(session, label['id'], decision, details.get('code'), STABILITY_TOLERATED_MISSES)
        immediate_test = not general and payload.get('mode') == 'test' and confidence >= .90 - 1e-7 and decision
        switching = session.gesture_confirmed and label['id'] != session.last_confirmed
        # A new sign can follow the previous one without a no-hands gap.
        # Isolated high-confidence frames are not stable gestures. Require
        # three observations even for the first sign; transitions retain the
        # stability requirement for the selected mode.
        required = max(3, stability_frames) if switching else (3 if immediate_test else max(3, stability_frames))
        if output.get('temporal_window') == 'repeated':
            # Seña hecha una sola vez: ya pasó todos los filtros; 3 lecturas seguidas bastan.
            required = 3
        output['stability_required'] = required
        if details.get('sustained') and session.stable_label == label['id']:
            # Ya lleva SUSTAIN_SECONDS segura y con la forma correcta: cuenta como estable.
            session.stable_count = max(session.stable_count, required)
        output['stability'] = min(session.stable_count, required) if session.stable_label == label['id'] else 0
        if decision and session.gesture_confirmed and label['id'] == session.last_confirmed:
            output['phase'] = 'held'
        votes = sum(accepted and identifier == label['id'] for identifier, accepted in session.recent_decisions)
        rivals = any(accepted and identifier != label['id'] for identifier, accepted in session.recent_decisions)
        output['recent_votes'] = votes
        ready = decision and (session.stable_count >= required or (0 < RECENT_VOTES <= votes and not rivals))
        from phrase_gate import phrase_ready, stable_since
        stable_since(session, now)
        if ready and not (session.gesture_confirmed and label['id'] == session.last_confirmed):
            complete, remaining = phrase_ready(session, label, now)
            if not complete:
                # Frase de varias señas: se espera a que termine (o a que baje las manos).
                ready = False
                previous = session.pending_phrase
                since = previous['since'] if previous and previous['label']['id'] == label['id'] else session.stable_since
                session.pending_phrase = {'label': label, 'since': since}
                session.pending_confidence = confidence
                output['phrase_wait'] = round(remaining, 2)
                output['stability'] = max(0, required - 1)
                output['rejection_reason'] = 'Frase en curso: termínala y baja las manos para confirmarla.'
        pending = session.pending_phrase
        if pending and decision and label['id'] != pending['label']['id']:
            # Otra seña ya se aceptó: la frase pendiente no se terminó.
            session.pending_phrase = None
        already = session.gesture_confirmed and session.last_confirmed == label['id']
        if decision and label['text'].casefold() in REPEATED_SIGNS and session.stable_label == label['id'] and not already:
            # Si baja las manos con ≥ RELEASE_READINGS lecturas aceptadas seguidas, se confirma.
            session.release_candidate = {'label': label, 'confidence': confidence, 'count': session.stable_count}
        elif decision or already:
            session.release_candidate = None
        if ready and (switching or (not session.gesture_confirmed and now >= session.cooldown)):
            session.release_candidate = None
            output['phase'] = 'confirmed'
            session.gesture_confirmed = True
            output['confirmed'] = label
            session.last_confirmed = label['id']
            session.pending_phrase = None
            if session.window_side:
                session.hand_sides.append((session.window_side, now))
            session.confirmed_tail = raw_sequence[-8:].copy()
            session.cooldown = now + COOLDOWN_SECONDS
        output['latency_ms'] = round((time.monotonic() - now) * 1000)
        return output

    # Valida clases, épocas y estado y lanza el entrenamiento en un proceso separado.
    def start_training(self, language, epochs, label_ids=None, strategy="baseline", synthetic_mode='real', synthetic_ratio=1.):
        language_info(language)
        from synthetic_batches import BATCHES
        if BATCHES.running():
            raise ValueError('Termina o cancela la generación por lotes antes de entrenar.')
        if synthetic_mode not in ('real', 'mixed', 'synthetic'):
            raise ValueError('Modo de datos desconocido.')
        try:
            synthetic_ratio = min(max(float(synthetic_ratio), .1), 5.)
        except (TypeError, ValueError):
            raise ValueError('La proporción de sintéticas debe ser un número entre 0.1 y 5.')
        if self.training():
            raise ValueError('Ya hay un entrenamiento en curso.')
        if strategy not in ('baseline', 'discriminative', 'contrastive', 'trajectory', 'robust', 'torso', 'adaptive'):
            raise ValueError('Estrategia de entrenamiento desconocida.')
        if not isinstance(epochs, int) or not 5 <= epochs <= 200:
            raise ValueError('Selecciona entre 5 y 200 épocas.')
        from web_train import retained_label_ids
        label_ids = retained_label_ids(language, label_ids)
        read_dataset(language, MIN_SAMPLES, label_ids)
        for session in self.sessions.values():
            if session.capture:
                raise ValueError('Termina o cancela la captura antes de entrenar.')
        self.job_id = uuid.uuid4().hex
        logs = WEB_DATA / 'jobs'
        logs.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env['MPLBACKEND'] = 'Agg'
        env['MPLCONFIGDIR'] = str(WEB_DATA / 'cache' / 'matplotlib')
        env['TF_CPP_MIN_LOG_LEVEL'] = '2'
        # En Windows la salida a archivo usaría cp1252: un «≈» o «→» cerraría el entrenamiento.
        env['PYTHONUTF8'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'
        selection_args = ['--labels', *label_ids] if label_ids is not None else []
        with (logs / f'{self.job_id}.log').open('w', encoding='utf-8') as output:
            self.process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'web_train.py'),
                                             '--language', language, '--epochs', str(epochs), '--job-id', self.job_id, '--strategy', strategy, *selection_args,
                                             '--synthetic-mode', synthetic_mode, '--synthetic-ratio', str(synthetic_ratio)],
                                            cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        return {'job_id': self.job_id}


RUNTIME = Runtime()


def synthetic_route(route, payload):
    """Generador de Dataset Sintético: las tareas pesadas corren en hilos propios."""
    from synthetic_jobs import STUDIO
    import synthetic_dataset
    language = payload.get('language')
    from synthetic_batches import BATCHES
    if route == '/api/synthetic/batch-options':
        return {'options': BATCHES.options(language)}
    if route == '/api/synthetic/batch-state':
        return BATCHES.state(language)
    if route == '/api/synthetic/batch-cancel':
        return BATCHES.cancel(language, payload.get('batch'))
    if route == '/api/synthetic/batch-start':
        if RUNTIME.training() or any(job['state'] == 'running' for job in STUDIO.jobs.values()):
            raise ValueError('Espera a que termine el entrenamiento o la generación individual.')
        bundle = RUNTIME.load_model(language)
        return BATCHES.start(language, payload.get('labels'), payload.get('count'),
            payload.get('level', 'equilibrado'), payload.get('seed', 42), bundle,
            payload.get('distance', True), payload.get('semantic_check', True), payload.get('scenarios', True))
    if route in ('/api/synthetic/generate', '/api/synthetic/clear') and BATCHES.running():
        raise ValueError('Termina o cancela el lote antes de iniciar otra generación o borrar sintéticas.')
    if route == '/api/synthetic/state':
        result = STUDIO.state(language, payload.get('job'), int(payload.get('start') or 0))
        result['stored'] = synthetic_dataset.inventory(language)
        return result
    if route == '/api/synthetic/dataset-options':
        from synthetic_seeds import seed_options
        bundle = model_metadata(language)
        return {'options': seed_options(bundle[1] if bundle else None, language)}
    if route == '/api/synthetic/dataset-source':
        if RUNTIME.training():
            raise ValueError('Espera a que termine el entrenamiento.')
        # Sin modelo activo también se puede: las señas con suficientes tomas
        # reales usan su toma más representativa.
        return STUDIO.add_dataset_source(language, payload.get('label_id'), RUNTIME.load_model(language))
    if route == '/api/synthetic/source':
        return STUDIO.add_source(language, payload.get('name'), payload.get('type'), payload.get('data'),
                                 payload.get('mirror', True), payload.get('frames'), payload.get('lighting', False))
    if route == '/api/synthetic/remove-source':
        return STUDIO.remove_source(payload.get('source'))
    if route == '/api/synthetic/generate':
        if RUNTIME.training():
            raise ValueError('Espera a que termine el entrenamiento.')
        bundle = RUNTIME.load_model(language) if payload.get('semantic_check', True) else None
        return STUDIO.start(language, payload.get('label'), payload.get('sources'), payload.get('count'),
                            payload.get('level', 'equilibrado'), payload.get('seed', 0), bundle, payload.get('scenarios', False), payload.get('distance', False))
    if route == '/api/synthetic/cancel':
        return STUDIO.cancel(payload.get('job'))
    if route == '/api/synthetic/review':
        return STUDIO.review(payload.get('job'), payload.get('index'), payload.get('action'))
    if route == '/api/synthetic/save':
        return STUDIO.save(payload.get('job'), payload.get('include_pending', True), payload.get('save_real', True),
                           payload.get('participant', ''))
    if route == '/api/synthetic/clear':
        if RUNTIME.training():
            raise ValueError('Espera a que termine el entrenamiento.')
        return {'removed': synthetic_dataset.clear(language, payload.get('label') or None)}
    raise ValueError('Ruta no encontrada.')


def check_camera_dependencies():
    """Comprueba que las librerías nativas puedan cargarse antes de abrir una sesión."""
    python = r'.\.venv\Scripts\python.exe' if os.name == 'nt' else '.venv/bin/python'
    for module, name in (('cv2', 'OpenCV'), ('mediapipe', 'MediaPipe')):
        try:
            import_module(module)
        except (ImportError, OSError) as error:
            raise ValueError(
                f'El Python de Seña no pudo cargar {name}: {error}. '
                f'Desde la carpeta LSM, ejecuta {python} -m pip install -r requirements.txt. '
                f'Reinicia con {python} web_app.py.'
            ) from error


class RuntimeBusyError(Exception):
    """La solicitud no empezó: otra operación sigue usando el motor."""


class RequestBodyTimeout(Exception):
    """El cliente no terminó de enviar el cuerpo HTTP."""


@contextmanager
def runtime_request_lock(runtime):
    # No acumular peticiones indefinidamente detrás de un detector lento.
    if not runtime.lock.acquire(timeout=2):
        raise RuntimeBusyError('El motor está ocupado. Espera unos segundos y reintenta.')
    try:
        yield
    finally:
        runtime.lock.release()


# Implementa las rutas HTTP, la entrega de recursos y los controles de origen y autorización.
class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True
    # Configura la conexión y el tiempo de espera antes de recibir peticiones HTTP.
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def handle_one_request(self):
        self._request_started = False
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # El navegador cerró la conexión; no es un fallo del modelo.
            self.close_connection = True

    def log_error(self, format, *args):
        if format == 'Request timed out: %r' and not self._request_started:
            # Conexión persistente o anticipada sin una petición pendiente.
            return
        super().log_error(format, *args)

    def read_body(self, length):
        try:
            body = self.rfile.read(length)
        except TimeoutError as error:
            raise RequestBodyTimeout('No se terminó de recibir la solicitud. Reintenta.') from error
        if len(body) != length:
            raise ValueError('Solicitud incompleta.')
        return body

    def engine_busy(self):
        return self.send_data(503, {'error': 'El motor está ocupado. Reintenta en unos segundos.',
                                    'code': 'server_busy'})

    # Registra solicitudes evitando ruido por fotogramas y exposición de llaves de salas en rutas.
    def log_message(self, format, *args):
        # Evitar una línea por cada fotograma.
        if not any(route in str(args) for route in ('/api/frame', '/api/phone/', '/phone/')):
            super().log_message(format, *args)

    # Envía JSON o bytes con longitud, cabeceras de seguridad y cierre ante errores HTTP.
    def send_data(self, status, data, content_type='application/json; charset=utf-8', cache=False):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        # Los modelos de MediaPipe (~38 MB) se guardan en el celular una sola vez.
        self.send_header('Cache-Control', 'public, max-age=604800, immutable' if cache and status == 200 else 'no-store')
        if status >= 400:
            self.close_connection = True
            self.send_header('Connection', 'close')
        if getattr(self, 'session_cookie', None):
            self.send_header('Set-Cookie', self.session_cookie)
            self.session_cookie = None
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Permissions-Policy', 'camera=(self), microphone=(self)')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; media-src 'self' blob: https://raw.githubusercontent.com; connect-src 'self'; frame-src https://www.youtube-nocookie.com; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def send_public_video(self, path):
        """Range streaming for an allowlisted public demonstration only."""
        size = path.stat().st_size
        start, end, status = 0, size-1, 200
        requested = self.headers.get('Range')
        if requested:
            import re
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested)
            if not match or not any(match.groups()):
                return self.send_data(416, {'error': 'Rango no válido.'})
            if match[1]:
                start = int(match[1]); end = min(int(match[2]) if match[2] else end, end)
            else:
                start = max(0, size-int(match[2]))
            if start > end or start >= size:
                self.send_response(416); self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0'); self.end_headers(); return
            status = 206
        self.send_response(status)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end-start+1))
        self.send_header('Cache-Control', 'private, max-age=3600')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if status == 206: self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(start); remaining = end-start+1
            while remaining:
                chunk = stream.read(min(65536, remaining))
                if not chunk: break
                self.wfile.write(chunk); remaining -= len(chunk)

    def reject_post_access(self, route, status, code, message):
        if route == '/api/session':
            self.log_message('Apertura de cámara rechazada: %s', code)
        return self.send_data(status, {'code': code, 'error': message})

    # Permite únicamente los Hosts configurados para la aplicación principal.
    def trusted_host(self):
        host = self.headers.get('Host', '')
        public = getattr(self.server, 'public_origin', None)
        return host == urlsplit(public).netloc if public else host in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

    # Comprueba Host y, en mutaciones, Origin exactos del acceso móvil HTTPS.
    def trusted_phone_host(self, origin=False):
        phone_origin = getattr(self.server, 'phone_origin', None)
        if not phone_origin or self.headers.get('Host', '') != urlsplit(phone_origin).netloc:
            return False
        return not origin or self.headers.get('Origin') == phone_origin

    # Entrega la aplicación, la página móvil autorizada, recursos permitidos y estado autenticado.
    def do_GET(self):
        self._request_started = True
        route = urlsplit(self.path).path
        phone_asset = route in {'/static/phone.js', '/static/speech.js', '/static/styles.css', '/static/vendor/manrope.woff2'} and self.trusted_phone_host()
        if not self.trusted_host() and not phone_asset and not (route.startswith('/phone/') and self.trusted_phone_host()):
            return self.send_data(403, {'error': 'Abre la dirección configurada para este servidor de Seña.'})
        if route.startswith('/phone/'):
            parts = route.strip('/').split('/')
            if (len(parts) != 3 or not self.trusted_phone_host()):
                return self.send_data(404, {'error': 'Enlace de teléfono no disponible.'})
            try:
                with runtime_request_lock(RUNTIME):
                    RUNTIME.conversation(parts[1], parts[2], 'phone')
            except RuntimeBusyError:
                return self.engine_busy()
            except ValueError:
                return self.send_data(410, 'Este enlace de conversación venció. Genera otro desde Seña.', 'text/plain; charset=utf-8')
            return self.send_data(200, (ROOT / 'static' / 'phone.html').read_bytes(), 'text/html; charset=utf-8')
        if route == '/api/auth/status':
            return self.send_data(200, team_access.status(self, ACCOUNTS))
        if route.startswith('/api/'):
            auth = team_access.authenticate(self, ACCOUNTS)
            if not auth:
                return self.send_data(401, {'error': 'Se perdió el acceso. Recarga la página e inténtalo de nuevo.'})
        if route == '/api/state':
            try:
                with runtime_request_lock(RUNTIME):
                    result = team_access.shared_state(RUNTIME, auth['user'], auth['csrf'])
            except RuntimeBusyError:
                return self.engine_busy()
            # No mantener el motor bloqueado mientras un cliente recibe el JSON.
            return self.send_data(200, result)
        if route.startswith('/api/translator/media/'):
            from sign_media import resolve_media
            try:
                return self.send_public_video(resolve_media(route.rsplit('/', 1)[-1]))
            except (ValueError, OSError):
                return self.send_data(404, {'error': 'Video no disponible.'})
        files = {'/': ('index.html', 'text/html; charset=utf-8'),
                 '/static/speech.js': ('speech.js', 'text/javascript; charset=utf-8'),
                 '/static/voice_sign.js': ('voice_sign.js', 'text/javascript; charset=utf-8'),
                 '/static/accounts.js': ('accounts.js', 'text/javascript; charset=utf-8'),
                 '/static/conversation.js': ('conversation.js', 'text/javascript; charset=utf-8'),
                 '/static/phone.js': ('phone.js', 'text/javascript; charset=utf-8'),
                 '/static/studio.js': ('studio.js', 'text/javascript; charset=utf-8'),
                 '/static/phrases.js': ('phrases.js', 'text/javascript; charset=utf-8'),
                 '/static/vocabulary.js': ('vocabulary.js', 'text/javascript; charset=utf-8'),
                 '/static/transcript.js': ('transcript.js', 'text/javascript; charset=utf-8'),
                 '/static/synthetic.js': ('synthetic.js', 'text/javascript; charset=utf-8'),
                 '/static/continuous.js': ('continuous.js', 'text/javascript; charset=utf-8'),
                 '/static/translator.js': ('translator.js', 'text/javascript; charset=utf-8'),
                 '/static/learning.js': ('learning.js', 'text/javascript; charset=utf-8'),
                 '/static/lessons.js': ('lessons.js', 'text/javascript; charset=utf-8'),
                 '/static/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                 '/static/local_tracking.js': ('local_tracking.js', 'text/javascript; charset=utf-8'),
                 '/static/styles.css': ('styles.css', 'text/css; charset=utf-8')}
        if route.startswith('/static/vendor/mediapipe-holistic/'):
            # MediaPipe Holistic para detectar las manos en el propio dispositivo.
            name = route.removeprefix('/static/vendor/mediapipe-holistic/')
            if name in MEDIAPIPE_FILES:
                return self.send_data(200, (ROOT / 'static' / 'vendor' / 'mediapipe-holistic' / name).read_bytes(),
                                      MEDIAPIPE_FILES[name], cache=True)
        if route.startswith('/static/vendor/'):
            name = route.removeprefix('/static/vendor/')
            if name in {'manrope.woff2','lucide.svg','manrope-latin.woff2'}:
                return self.send_data(200, (ROOT / 'static' / 'vendor' / name).read_bytes(), 'font/woff2' if name.endswith('.woff2') else 'image/svg+xml')
        if route not in files:
            return self.send_data(404, {'error': 'Recurso no encontrado.'})
        filename, mime = files[route]
        self.send_data(200, (ROOT / 'static' / filename).read_bytes(), mime)

    # Valida tamaño, JSON, origen, token y permisos antes de ejecutar cada operación de la API.
    def do_POST(self):
        self._request_started = True
        origin = self.headers.get('Origin')
        expected = {getattr(self.server, 'public_origin', None)} if getattr(self.server, 'public_origin', None) else {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
        route = urlsplit(self.path).path
        if route.startswith('/api/phone/'):
            if not self.trusted_phone_host(origin=True):
                return self.send_data(403, {'error': 'Origen de teléfono no autorizado.'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 2_000_000:
                    raise ValueError('Solicitud vacía o demasiado grande.')
                payload = json.loads(self.read_body(length))
                if not isinstance(payload, dict):
                    raise ValueError('Solicitud no válida.')
                with runtime_request_lock(RUNTIME):
                    result = RUNTIME.phone_request(route, payload)
                return self.send_data(200, result)
            except RuntimeBusyError:
                return self.engine_busy()
            except RequestBodyTimeout as exc:
                self.close_connection = True
                return self.send_data(408, {'error': str(exc), 'code': 'request_timeout'})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True
            except (ValueError, KeyError, TypeError) as exc:
                return self.send_data(400, {'error': str(exc)})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                return self.send_data(500, {'error': f'No se pudo completar la operación: {exc}'})
        auth = team_access.authenticate(self, ACCOUNTS, require_user=not route.startswith('/api/auth/'))
        if not auth:
            return self.reject_post_access(route, 401, 'access_expired',
                                           'Se perdió el acceso. Recarga la página e inténtalo de nuevo.')
        if not self.trusted_host() or (origin and origin not in expected):
            return self.reject_post_access(route, 403, 'unexpected_origin',
                                           'Abre la URL de Seña que aparece en la terminal directamente en tu navegador.')
        if not team_access.csrf_valid(self, auth):
            return self.reject_post_access(route, 403, 'csrf_mismatch',
                                           'El acceso de esta pestaña cambió. Recarga la página e inténtalo de nuevo.')
        try:
            length = int(self.headers.get('Content-Length', '0'))
            max_length = 48 * 1024 * 1024 if urlsplit(self.path).path in ('/api/dataset/import', '/api/synthetic/source') else 2000000
            if length <= 0 or length > max_length:
                raise ValueError('Solicitud vacía o demasiado grande.')
            payload = json.loads(self.read_body(length))
            if not isinstance(payload, dict):
                raise ValueError('Solicitud no válida.')
            route = urlsplit(self.path).path
            if route.startswith('/api/auth/'):
                return self.send_data(200, team_access.auth_post(self, route, payload, ACCOUNTS, RUNTIME, auth))
            if route == '/api/translator/catalog':
                # Public references need no model or camera lock. Building this
                # lazy index must not freeze recognition for another visitor.
                team_access.authorize(RUNTIME, auth['user'], route, payload)
                from sign_media import public_catalog
                return self.send_data(200, public_catalog())
            if route == '/api/translator/landmarks':
                # Voz a seña: una toma real de la seña para dibujarla. Lee un archivo; sin
                # bloquear el modelo ni la cámara de nadie.
                team_access.authorize(RUNTIME, auth['user'], route, payload)
                from sign_media import sign_landmarks
                text = payload.get('text')
                if not isinstance(text, str) or not 0 < len(text) <= 80:
                    return self.send_data(400, {'error': 'Indica la seña que quieres ver.'})
                try:
                    return self.send_data(200, sign_landmarks(text))
                except ValueError as error:
                    return self.send_data(404, {'error': str(error)})
            if route in ('/api/synthetic/batch-state', '/api/synthetic/batch-cancel'):
                # Estado/cancelación no esperan al bloqueo de una inferencia lenta.
                team_access.authorize(RUNTIME, auth['user'], route, payload)
                return self.send_data(200, synthetic_route(route, payload))
            if (route not in ('/api/admin/unlock', '/api/admin/lock', '/api/close', '/api/translator/catalog',
                              '/api/translator/landmarks')
                    and not RUNTIME.startup_models_ready.wait(timeout=10)):
                return self.send_data(503, {'error': 'El modelo aún se está preparando. Inténtalo en unos segundos.',
                                            'code': 'model_preparing'})
            if route == '/api/session' and payload.get('shared_consent') is True:
                check_camera_dependencies()
            with runtime_request_lock(RUNTIME):
                auth = team_access.authenticate(self, ACCOUNTS)
                if not auth:
                    return self.send_data(401, {'error': 'Se perdió el acceso. Recarga la página e inténtalo de nuevo.'})
                if route in ('/api/admin/unlock', '/api/admin/lock'):
                    result = team_access.studio_access_post(self, route, payload, ACCOUNTS, RUNTIME, auth)
                    return self.send_data(200, result)
                team_access.authorize(RUNTIME, auth['user'], route, payload)
                if route in ('/api/dataset/delete', '/api/dataset/move', '/api/admin/delete-recordings', '/api/models/activate'):
                    from synthetic_batches import BATCHES
                    if BATCHES.running():
                        raise ValueError('Termina o cancela el lote antes de cambiar modelos o modificar sus muestras base.')
                if route == '/api/conversation/create':
                    if payload.get('shared_consent') is not True:
                        raise ValueError('Confirma que los mensajes y las señas se compartirán en esta conversación temporal.')
                    result = RUNTIME.create_conversation(payload.get('language'), getattr(self.server, 'phone_origin', None))
                elif route == '/api/conversation/state':
                    room = RUNTIME.conversation(payload.get('room'), payload.get('key'), 'desktop')
                    result = RUNTIME.conversation_state(room)
                elif route == '/api/conversation/sign':
                    room = RUNTIME.conversation(payload.get('room'), payload.get('key'), 'desktop')
                    RUNTIME.append_conversation_sign(room, 'desktop', payload.get('text'), payload.get('confidence'))
                    result = RUNTIME.conversation_state(room)
                elif route == '/api/conversation/message':
                    room = RUNTIME.conversation(payload.get('room'), payload.get('key'), 'desktop')
                    RUNTIME.conversation_message(room, 'Computadora', payload.get('text'))
                    result = RUNTIME.conversation_state(room)
                elif route == '/api/conversation/close':
                    room = RUNTIME.conversation(payload.get('room'), payload.get('key'), 'desktop')
                    RUNTIME.close_conversation(room['id'])
                    result = {'closed': True}
                elif route == '/api/session':
                    result = {'session': RUNTIME.new_session(payload.get('language'), (str(payload.get('participant', '')).strip()[:80] if auth['user'].get('local') else 'user:' + auth['user']['id']), payload.get('camera'), payload.get('quality_gate'))}
                    item = RUNTIME.session(result['session'])
                    item.owner_id = auth['user']['id']
                    item.provenance['owner_id'] = auth['user']['id']
                elif route == '/api/close':
                    item = RUNTIME.sessions.pop(payload.get('session'), None)
                    if item:
                        item.close()
                    result = {'closed': True}
                elif route == '/api/reset':
                    item = RUNTIME.session(payload.get('session'))
                    item.reset()
                    item.capture = None
                    result = {'reset': True}
                elif route == '/api/recognition/diagnostics':
                    item = RUNTIME.session(payload.get('session'))
                    result = {'frames': list(item.recognition_trace), 'capacity': 120,
                              'contains_images': False, 'contains_landmarks': False}
                elif route == '/api/capture':
                    result = RUNTIME.start_capture(payload.get('session'), payload.get('consecutive', False), payload.get('batch_id'))
                elif route == '/api/vocabulary/category':
                    if RUNTIME.training():
                        raise ValueError('Espera a que termine el entrenamiento para añadir vocabulario.')
                    result = add_category(payload.get('language'), payload.get('category'))
                elif route == '/api/alphabet':
                    if RUNTIME.training():
                        raise ValueError('Espera a que termine el entrenamiento para añadir letras.')
                    if payload.get('scope') == 'all':
                        result = {'results': add_all_alphabets()}
                    else:
                        result = add_alphabet(payload.get('language'), payload.get('extras', False))
                elif route == '/api/capture/save':
                    if RUNTIME.training():
                        raise ValueError('Espera a que termine el entrenamiento para integrar otro ejemplo.')
                    result = commit_draft(payload.get('language'), payload.get('draft_id'), payload.get('name'))
                elif route == '/api/capture/discard':
                    discard_draft(payload.get('language'), payload.get('draft_id'))
                    result = {'discarded': True}
                elif route == '/api/snapshot':
                    result = RUNTIME.analyze_snapshot(payload.get('session'), payload.get('image')) 
                elif route == '/api/frame':
                    result = RUNTIME.frame(payload)
                elif route == '/api/admin/delete-recordings':
                    result = RUNTIME.delete_recordings(payload)
                elif route.startswith('/api/dataset/'):
                    result = dataset_operation(RUNTIME, route, payload)
                elif route == '/api/models/list':
                    result = {'versions': versions(payload.get('language'))}
                elif route == '/api/models/activate':
                    # Solo el administrador (authorize protege /api/models/). La versión se
                    # valida completa antes de cambiar el puntero activo.
                    if RUNTIME.training():
                        raise ValueError('Espera a que termine el entrenamiento para cambiar de versión.')
                    from studio_services import activate_version
                    result = activate_version(payload.get('language'), str(payload.get('version', '')))
                elif route == '/api/models/math-train':
                    result = RUNTIME.start_math_training()
                elif route == '/api/train':
                    result = RUNTIME.start_training(payload.get('language'), payload.get('epochs', 40), payload.get('labels'), payload.get('strategy', 'baseline'),
                                                    payload.get('synthetic_mode', 'real'), payload.get('synthetic_ratio', 1.))
                elif route.startswith('/api/synthetic/'):
                    result = synthetic_route(route, payload)
                else:
                    return self.send_data(404, {'error': 'Ruta no encontrada.'})
            self.send_data(200, result)
        except PermissionError as exc:
            self.send_data(403, {'error': str(exc)})
        except RuntimeBusyError:
            return self.engine_busy()
        except RequestBodyTimeout as exc:
            self.close_connection = True
            return self.send_data(408, {'error': str(exc), 'code': 'request_timeout'})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except (ValueError, KeyError, TypeError) as exc:
            self.send_data(400, {'error': str(exc)})
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.send_data(500, {'error': f'No se pudo completar la operación: {exc}'})


def prepare_startup_models(runtime):
    """Deja que la portada cargue mientras se comprueba el modelo más reciente."""
    try:
        if not runtime.training():
            from profile_unification import migrate_legacy_phrases
            merged = migrate_legacy_phrases()
            if not merged.get('cached') and (merged['real_added'] or merged['synthetic_added']):
                print(f"LSM unificado: {merged['real_added']} tomas reales y {merged['synthetic_added']} sintéticas incorporadas; originales conservados.", flush=True)
            for profile in LANGUAGES:
                selected = activate_latest_version(profile['id'])
                if selected:
                    print(f"Modelo activo de {profile['id']}: {selected}", flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"No se pudo preparar el modelo al arrancar: {error}", file=sys.stderr, flush=True)
    finally:
        runtime.startup_models_ready.set()


# Valida los argumentos de arranque, configura el servidor y libera detectores al cerrarlo.
def main():
    if sys.platform == 'win32':
        # Si la salida se redirige a un archivo, Windows usaría cp1252 y un «→» la cerraría.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(errors='replace')
            except (AttributeError, ValueError):
                pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--host', default='127.0.0.1', help='Escucha interna; usa un proxy HTTPS para acceso remoto.')
    parser.add_argument('--public-url', help='Origen HTTPS del proxy para el acceso público.')
    parser.add_argument('--phone-origin', help='Origen HTTPS para los enlaces temporales del teléfono; puede coincidir con --public-url.')
    parser.add_argument('--quick-tunnel', action='store_true', help='Crea una URL HTTPS temporal con cloudflared para compartir la app sin Tailscale.')
    parser.add_argument('--lan', action='store_true', help='HTTPS en la red Wi-Fi para que los celulares usen la cámara (certificado autofirmado).')
    parser.add_argument('--no-open', action='store_true', help='No abras el navegador automáticamente al iniciar.')
    args = parser.parse_args()
    lan_ip = None
    if args.lan:
        if args.quick_tunnel or args.public_url or args.phone_origin:
            parser.error('--lan crea su propio origen HTTPS; no lo combines con --quick-tunnel, --public-url ni --phone-origin.')
        try:
            lan_ip = lan_address()
        except (OSError, RuntimeError) as error:
            parser.error(str(error))
        args.host = '0.0.0.0'
        args.public_url = args.phone_origin = f'https://{lan_ip}:{args.port}'
    cache = WEB_DATA / 'cache' / 'matplotlib'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    if args.quick_tunnel and (args.public_url or args.phone_origin):
        parser.error('--quick-tunnel crea su propio origen; no lo combines con --public-url ni --phone-origin.')
    if args.quick_tunnel and args.host not in ('127.0.0.1', 'localhost', '::1'):
        parser.error('--quick-tunnel solo debe enlazar el servidor a localhost.')
    if args.public_url:
        parsed = urlsplit(args.public_url)
        if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.path not in ('', '/') or parsed.query or parsed.fragment:
            parser.error('--public-url debe ser un origen HTTPS sin ruta, credenciales ni parámetros.')
        args.public_url = 'https://' + parsed.netloc
    if args.phone_origin:
        parsed_phone = urlsplit(args.phone_origin)
        if parsed_phone.scheme != 'https' or not parsed_phone.hostname or parsed_phone.username or parsed_phone.password or parsed_phone.path not in ('', '/') or parsed_phone.query or parsed_phone.fragment:
            parser.error('--phone-origin debe ser un origen HTTPS sin ruta, credenciales ni parámetros.')
        args.phone_origin = 'https://' + parsed_phone.netloc
    if args.public_url and args.phone_origin and args.public_url != args.phone_origin:
        parser.error('Si combinas --public-url y --phone-origin, ambos deben usar el mismo origen HTTPS.')
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not args.public_url:
        parser.error('Para escuchar fuera de localhost configura --public-url y un proxy HTTPS.')
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE and getattr(error, 'winerror', None) != 10048:
            raise
        parser.exit(2,
            f'\nEl puerto {args.port} ya está ocupado. No se inició otra instancia.\n'
            f'Si Seña ya está abierta, entra a http://127.0.0.1:{args.port}\n'
            'Para reiniciarla, cierra la instancia anterior con Ctrl+C en su terminal.\n'
            'También puedes elegir otro puerto, por ejemplo:\n'
            f'  "{sys.executable}" web_app.py --port {8766 if args.port != 8766 else 8767}\n\n')
    tunnel = None
    if lan_ip:
        try:
            enable_lan_https(server, *lan_certificate(lan_ip))
        except (OSError, RuntimeError, ssl.SSLError, subprocess.CalledProcessError) as error:
            server.server_close()
            parser.error(f'No se pudo preparar HTTPS en la red local: {error}')
    try:
        if args.quick_tunnel:
            print('Creando enlace HTTPS temporal…', flush=True)
            tunnel, args.public_url = start_quick_tunnel(args.port)
            args.phone_origin = args.public_url
        server.public_origin = args.public_url
        server.phone_origin = args.phone_origin
        server.local_mode = not args.public_url
        server.local_csrf = secrets.token_urlsafe(32)
        address = args.public_url or f'http://127.0.0.1:{server.server_port}'
        print(f'\nPágina de Seña: {address}', flush=True)
        print('Modo: acceso público con administración protegida.' if args.public_url else 'Modo: solo esta computadora, sin inicio de sesión.', flush=True)
        from platform_runtime import performance_warnings
        for warning in performance_warnings(ROOT):
            print(f'Aviso de velocidad: {warning}', flush=True)
        if args.quick_tunnel:
            print('La URL es temporal y deja de funcionar al cerrar esta ventana. Compártela solo con quien corresponda.', flush=True)
        if lan_ip:
            print('Celulares: conéctalos a la MISMA red Wi-Fi y abre la dirección de arriba.', flush=True)
            print('La primera vez el navegador avisa «La conexión no es privada»: toca Configuración avanzada → Continuar.', flush=True)
            print('Si no carga, permite Python en el firewall (redes privadas) o usa el punto de acceso de esta PC.', flush=True)
        if not args.no_open:
            threading.Timer(0.6, webbrowser.open, args=(address,)).start()
        print('Ctrl+C para cerrar.\n', flush=True)
        RUNTIME.startup_models_ready.clear()
        threading.Thread(target=prepare_startup_models, args=(RUNTIME,),
                         name='seña-modelos', daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()
        with RUNTIME.lock:
            for item in RUNTIME.sessions.values():
                item.close()
        if RUNTIME.training():
            print('El entrenamiento continúa en su proceso. Consulta web_data/jobs/.')


if __name__ == '__main__':
    main()
