"""Señas grabadas repitiéndose (Nosotros, Esto, Para, Ustedes): ventana repetida."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web_app import REPEATED_SIGNS, repeated_window  # noqa: E402


def window(start, stop):
    points = np.zeros((30, 492), np.float32)
    points[start:stop, 366:429] = np.arange(start, stop)[:, None]
    return points


class RepeatedWindowTest(unittest.TestCase):
    def test_default_signs(self):
        self.assertEqual(REPEATED_SIGNS, {'nosotros', 'esto', 'para', 'ustedes'})

    def test_short_run_is_mirrored_back_and_forth_and_ends_on_latest_frame(self):
        tiled = repeated_window(window(18, 30))
        values = tiled[:, 366].astype(int).tolist()
        self.assertEqual(len(values), 30)
        self.assertEqual(values[-12:], list(range(18, 30)))
        self.assertEqual(values[-13], 19)                       # antes venía de regreso: 29…19, 18…29
        self.assertTrue(all(abs(a - b) == 1 for a, b in zip(values, values[1:])))

    def test_full_or_tiny_runs_are_left_to_the_normal_window(self):
        self.assertIsNone(repeated_window(window(2, 30)))      # ya llena la ventana
        self.assertIsNone(repeated_window(window(25, 30)))     # 0.5 s: muy poco
        self.assertIsNone(repeated_window(np.zeros((30, 492), np.float32)))

    def test_padding_at_start_is_not_counted_as_sign(self):
        # Al empezar, la ventana se rellena repitiendo el primer fotograma visto.
        points = window(0, 30)
        tiled = repeated_window(points, observed=12)
        self.assertIsNotNone(tiled)
        self.assertEqual(tiled[-12:, 366].astype(int).tolist(), list(range(18, 30)))



class PresentationVocabularyTest(unittest.TestCase):
    def test_only_phrase_signs_can_win(self):
        from web_app import restrict, vocabulary_mask
        meta = {'labels': [{'text': t} for t in ('Hola', 'S', 'Esto', 'Gracias')]}
        mask = vocabulary_mask(meta, ['hola', 'Esto'])
        self.assertEqual(mask.tolist(), [True, False, True, False])
        probs = restrict(np.array([.2, .5, .2, .1], np.float32), mask)
        self.assertAlmostEqual(float(probs.sum()), 1., places=5)
        self.assertEqual(int(probs.argmax()) in (0, 2), True)
        self.assertEqual(float(probs[1]), 0.)
        self.assertIsNone(vocabulary_mask(meta, None))
        self.assertIsNone(vocabulary_mask(meta, ['Nada']))
if __name__ == '__main__':
    unittest.main()
