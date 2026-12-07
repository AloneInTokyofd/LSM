"""Add isolated LSM word demonstrations from Zenodo record 23744039.

Pass its DataSet_5_SIGNERS.zip as the only argument. This updates the playback
catalog and can be run after exporting the demonstrations from Seña's Dataset.
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np

ASSET = Path(__file__).resolve().parents[1] / 'static' / 'sign-demo.json'
SOURCE = {
    'url': 'https://doi.org/10.5281/zenodo.23744039',
    'credit': 'Rafael Becerra Aguayo y Auria Lucia Jiménez Gutiérrez',
    'license': 'https://creativecommons.org/licenses/by/4.0/',
    'licenseName': 'CC BY 4.0',
    'changes': 'Adaptación a un avatar 2D con manos, hombros y brazos.',
}
LABELS = {'como': 'Cómo', 'cuando': 'Cuándo', 'donde': 'Dónde', 'el': 'Él',
          'perdon': 'Perdón', 'si': 'Sí', 'tu': 'Tú'}
ALIASES = {'querer': ['quiero'], 'saber': ['sé'], 'tener': ['tengo']}


def read_clip(archive, member):
    raw = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
    if raw.shape != (150, 153) or not np.isfinite(raw).all():
        return None
    frames = raw[np.any(raw != 0, axis=1)].reshape(-1, 51, 3)[..., :2]
    hands = frames[:, :42].reshape(-1, 2, 21, 2)
    visible = np.any(hands, axis=(2, 3))
    seen = np.flatnonzero(visible.any(axis=1))
    if len(seen) < 15:
        return None
    active = slice(seen[0], seen[-1] + 1)
    hands, visible, pose = hands[active].copy(), visible[active], frames[active, 42:]
    if not np.any(pose[:, 2:4], axis=2).all():
        return None

    coverage = visible.any(axis=1).mean()
    if coverage < .95:
        return None
    # Restore brief tracking gaps within the same hand trajectory.
    for side in range(2):
        frames_seen = np.flatnonzero(visible[:, side])
        for left, right in zip(frames_seen, frames_seen[1:]):
            if 1 < right - left <= 4:
                for step in range(left + 1, right):
                    weight = (step - left) / (right - left)
                    hands[step, side] = (1 - weight) * hands[left, side] + weight * hands[right, side]
    if not np.any(hands, axis=(2, 3)).any(axis=1).all():
        return None

    # Same scale and chest reference across clips. Keep the hand's position
    # relative to the face and torso instead of centering on the moving hand.
    def point(p):
        xy = (float(p[0]) / 2.8, (float(p[1]) * 9 / 16 - .25) / 2.8)
        return [round(value, 4) for value in xy]

    last = len(hands) - 1
    sample = np.unique(np.r_[np.arange(0, last, 2), last])
    body = [[point(eyes.mean(axis=0)) if np.any(eyes) else None,
             *(point(joint) if np.any(joint) else None for joint in row[2:8])]
            for row in pose[sample] for eyes in [row[:2]]]
    frames = [[list(map(point, hand)) if np.any(hand) else None for hand in row]
              for row in hands[sample]]

    # Prefer clear recordings from one signer, with stable tracking.
    jumps = np.linalg.norm(np.diff(hands[:, :, 0], axis=0), axis=-1)
    continuity = visible[1:] & visible[:-1]
    jitter = np.quantile(jumps[continuity], .9) if np.any(continuity) else 1.
    clipped = sum(abs(value) > .58 for frame in frames for hand in frame if hand
                  for joint in hand for value in joint)
    score = (clipped == 0, member.filename.startswith('Interprete_05/'),
             float(coverage) - float(jitter) / 2)
    return score, {'frames': frames, 'body': body, 'fps': 15,
                   'source': {**SOURCE, 'sample': member.filename}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    candidates = defaultdict(list)
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if len(path.parts) != 3 or not re.fullmatch(r'.+_\d+\.npy', path.name):
                continue
            if member.file_size > 100_000:
                continue
            entry = read_clip(archive, member)
            if entry:
                candidates[path.parent.name].append(entry)

    data = json.loads(ASSET.read_text(encoding='utf-8'))
    for word, options in sorted(candidates.items()):
        _, clip = max(options, key=lambda option: option[0])
        label = LABELS.get(word, word.capitalize())
        if word in ALIASES:
            clip['aliases'] = ALIASES[word]
        data['clips'][label] = clip
    ASSET.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n',
                     encoding='utf-8')
    print(f'{len(candidates)} señas de palabras incorporadas.')


if __name__ == '__main__':
    main()
