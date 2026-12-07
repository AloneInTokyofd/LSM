"""Export a public playback catalog from existing LSM recordings.

Run from the project with its Python environment. Optionally pass a folder with
the UABCS files X.mp4, Y.jpg, and Z.mp4 to include those three demonstrations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sign_languages import CAPTURE_FPS, dataset_dir
from web_dataset import load_sequence

ALPHABET = 'ABCDEFGHIJKLMNÑOPQRSTUVWXYZ'
ASSET = ROOT / 'static' / 'sign-demo.json'
UABCS = 'https://biblio.uabcs.mx/recursosedu/lsm/'


def hand_path(points):
    return points[:, 366:].reshape(-1, 2, 21, 3)[..., :2].copy()


def normalize_for_display(hands, aspect):
    hands = hands.copy()
    hands[..., 1] /= aspect
    visible = np.any(hands, axis=(-1, -2))
    coords = hands[visible].reshape(-1, 2)
    low, high = coords.min(axis=0), coords.max(axis=0)
    scale = max(float((high - low).max()), .001)
    center = (low + high) / 2
    return [[np.round(((hand - center) / scale).astype(float), 4).tolist() if present else None
             for hand, present in zip(frame, flags)] for frame, flags in zip(hands, visible)]


def representative_clip(paths, allowed):
    candidates, descriptors = [], []
    for path in sorted(paths):
        try:
            points = load_sequence(path)
        except (OSError, ValueError, KeyError):
            continue
        if hashlib.sha256(points.tobytes()).hexdigest() not in allowed:
            continue
        hands = hand_path(points)
        present = np.any(hands, axis=(-1, -2))
        if not np.all(present.any(axis=1)) or not np.any(present.all(axis=0)):
            continue
        active = hands[:, int(np.argmax(present.sum(axis=0)))]
        scale = np.median(np.linalg.norm(active[:, 9] - active[:, 0], axis=-1))
        if scale < .025:
            continue
        # Compare hand shape and travel in three time windows without changing playback.
        relative = (active - np.median(active[:, :1], axis=0)) / scale
        descriptor = np.stack([np.median(window, axis=0) for window in np.array_split(relative, 3)])
        descriptors.append(descriptor)
        candidates.append(hands)
    if not candidates:
        return None
    features = np.stack(descriptors)
    distance = np.abs(features - np.median(features, axis=0)).mean(axis=(1, 2, 3))
    return normalize_for_display(candidates[int(distance.argmin())], 4 / 3)


def external_clip(letter, directory):
    import cv2
    from synthetic_media import _sample_video, image_source

    filename = letter + ('.jpg' if letter == 'Y' else '.mp4')
    path = directory / filename
    if letter == 'Y':
        source = image_source(path.read_bytes(), 'lsm')
        width, height = source['size']
        hands = hand_path(source['sequence'])[0:1]
    else:
        video = cv2.VideoCapture(str(path))
        width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        video.release()
        frames, _, seen, _ = _sample_video(str(path), 1)
        first, last = np.flatnonzero(np.any(seen, axis=1))[[0, -1]]
        hands = hand_path(frames[first:last + 1])
        visible = np.any(hands, axis=(-1, -2))
        if len(hands) < 8 or visible.any(axis=1).mean() < .8:
            raise ValueError(f'{letter}: el video no ofrece suficiente seguimiento.')
        # Fill isolated gaps only within an observed trajectory of the same hand.
        for side in range(2):
            observed = np.flatnonzero(visible[:, side])
            for left, right in zip(observed, observed[1:]):
                if 1 < right - left <= 3:
                    for index in range(left + 1, right):
                        weight = (index - left) / (right - left)
                        hands[index, side] = (1 - weight) * hands[left, side] + weight * hands[right, side]
    return {
        'frames': normalize_for_display(hands, width / height),
        'source': {
            'url': UABCS + 'alfabeto/' + filename,
            'credit': 'Biblioteca UABCS · Estudiantes de Tecnología Educativa, 2025',
            'license': 'https://creativecommons.org/licenses/by-sa/4.0/',
            'changes': 'Extracción y normalización de puntos para una animación de manos.',
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path)
    args = parser.parse_args()
    models = ROOT / 'models' / 'lsm'
    version = json.loads((models / 'current.json').read_text())['version']
    model = json.loads((models / version / 'metadata.json').read_text())
    split = model['split_hashes']
    allowed = set(split['train']) - set(split['validation']) - set(split['test'])
    clips = {}
    for label in model['labels']:
        frames = representative_clip((dataset_dir('lsm') / label['id']).glob('*.npz'), allowed)
        if frames:
            clips[label['text']] = {'frames': frames}
    if args.references:
        for letter in 'XYZ':
            if letter not in clips:
                clips[letter] = external_clip(letter, args.references)
    missing = [letter for letter in ALPHABET if letter not in clips]
    print(f'{len(clips)} demostraciones. Letras pendientes: {", ".join(missing) or "ninguna"}')
    ASSET.write_text(json.dumps({'fps': CAPTURE_FPS, 'clips': clips}, ensure_ascii=False,
                                separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
