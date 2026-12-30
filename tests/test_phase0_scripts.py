"""The suffix-audit rule and the listener power simulation used in phase 0."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments'


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SuffixRule(unittest.TestCase):
    def setUp(self):
        self.flagged = load('make_suffix_audit').flagged

    def test_spoken_to_written_locative_is_flagged(self):
        for pair in (('veetla', 'veettil'), ('adhula', 'adhil'), ('kaalaila', 'kaalaiyil')):
            self.assertTrue(self.flagged(*pair), pair)

    def test_other_changes_are_not_flagged(self):
        # reverse direction, different stem, short word, plain spelling change
        for pair in (('veettil', 'veetla'), ('nerla', 'veettil'), ('ila', 'ilil'), ('veetla', 'veettla')):
            self.assertFalse(self.flagged(*pair), pair)


class PowerSimulation(unittest.TestCase):
    def setUp(self):
        module = load('simulate_listener_power')
        module.STUDIES = 300
        self.power = module.power

    def test_no_difference_is_rarely_called_a_win(self):
        self.assertLess(self.power(np.random.default_rng(1), 40, 4, 0.5, 0.3, 0.05, 0.7), 0.05)

    def test_more_groups_give_more_power(self):
        small, large = (self.power(np.random.default_rng(1), n, 4, 0.6, 0.3, 0.05, 0.7) for n in (20, 100))
        self.assertGreater(large, small + 0.2)


if __name__ == '__main__':
    unittest.main()
