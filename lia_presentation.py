"""Optional full-phrase recognizer fitted to one labelled LIA demonstration."""

from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

TEXT = 'Hola, nosotros somos LIA. Esto es para ustedes.'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'lia_presentation.npz'
STEPS = 48
MAX_DISTANCE = .26
MIN_VISIBLE = .80


def describe(points, aspect):
    """Describe the dominant hand relative to the shoulders and to its own wrist."""
    hands = points[:, -126:].reshape(-1, 2, 21, 3)[..., :2].copy()
    seen = np.any(hands != 0, axis=(2, 3))
    side = int(np.argmax(seen.sum(axis=0)))
    hand = hands[:, side]
    shoulders = points[:, :132].reshape(-1, 33, 4)[:, [11, 12]]
    center = shoulders[:, :, :2].mean(axis=1)
    width = np.linalg.norm((shoulders[:, 0, :2] - shoulders[:, 1, :2]) * [aspect, 1], axis=1)
    visible = seen[:, side] & (width > .05) & np.all(shoulders[:, :, 3] >= .4, axis=1)
    if visible.mean() < MIN_VISIBLE:
        return None
    hand = hand[visible] * [aspect, 1]
    center = center[visible] * [aspect, 1]
    wrist = (hand[:, 0] - center) / width[visible, None]
    shape = hand[:, 1:] - hand[:, :1]
    palm = np.maximum(np.linalg.norm(shape[:, 8], axis=1), .01)
    shape /= palm[:, None, None]
    if side == 0:
        wrist[:, 0] *= -1
        shape[..., 0] *= -1
    return visible, np.column_stack((wrist, shape.reshape(len(hand), -1) / 4))


def signature(times, points, aspect):
    if len(times) < STEPS // 2:
        return None
    described = describe(points, aspect)
    if described is None:
        return None
    visible, features = described
    if np.max(np.diff(times[visible]), initial=0) > .7:
        return None
    samples = np.linspace(times[0], times[-1], STEPS)
    return np.stack([np.interp(samples, times[visible], feature)
                     for feature in features.T], axis=1).astype(np.float32)


def distance(reference, candidate):
    """Align small changes in signing speed while preserving beginning and end."""
    costs = np.linalg.norm(reference[:, None] - candidate[None, :], axis=2)
    scores = np.full((STEPS + 1, STEPS + 1), np.inf)
    scores[0, 0] = 0.
    for i in range(1, STEPS + 1):
        for j in range(max(1, i - 6), min(STEPS, i + 6) + 1):
            scores[i, j] = costs[i-1, j-1] + min(
                scores[i-1, j-1], scores[i-1, j] + .08, scores[i, j-1] + .08)
    return float(scores[-1, -1] / STEPS)


@lru_cache(maxsize=1)
def load_template():
    with np.load(MODEL_PATH, allow_pickle=False) as data:
        return data['signature'], float(data['duration'])


class Presentation:
    def __init__(self):
        self.frames = deque(maxlen=360)
        self.next_check = 0.
        self.confirmed = False

    def step(self, points, now, aspect):
        if self.confirmed:
            return {'phase': 'held', 'inference_skipped': True}
        if not self.frames and not np.any(points[-126:]):
            return {}
        self.frames.append((now, points))
        if now < self.next_check:
            return {}
        self.next_check = now + .075
        reference, duration = load_template()
        while self.frames and self.frames[0][0] < now - 1.3 * duration:
            self.frames.popleft()
        if now - self.frames[0][0] < .80 * duration:
            return {}
        times = np.array([t for t, _ in self.frames])
        frames = np.stack([p for _, p in self.frames])
        for ratio in (1., .85, 1.15):
            target = now - ratio * duration
            if target < times[0] - .12:
                continue
            start = int(np.argmin(abs(times - target)))
            candidate = signature(times[start:], frames[start:], aspect)
            if candidate is not None and distance(reference, candidate) <= MAX_DISTANCE:
                self.confirmed = True
                label = {'id': 'lia-presentation', 'text': TEXT, 'meaning': TEXT}
                return {'phase': 'confirmed', 'confirmed': label, 'candidate': label}
        return {}
