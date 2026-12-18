"""Small CPU fixtures for the Ctrl + See report. No private inputs are needed."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from visual_planning.ctrlsee.candidates import Bank, contrasts
from visual_planning.ctrlsee.comparison import exchange
from visual_planning.ctrlsee.controls import exchange_cell
from visual_planning.ctrlsee.records import check_hashes, read, run, sha
from visual_planning.ctrlsee.report import search_counts, verify_bundle
from visual_planning.ctrlsee.scoring import choose, displace, grouped, pusher_choice, squared_terms
from visual_planning.ctrlsee.statistics import Bootstrap, rank_agreement


class StatisticsTests(unittest.TestCase):
    def test_bootstrap_keeps_unequal_source_sizes(self):
        draw = Bootstrap.from_sources([2, 2, 9], draws=100)
        np.testing.assert_array_equal(draw.sizes, 2 * draw.counts[:, 0] + draw.counts[:, 1])
        expected = np.percentile(100 * draw.counts[:, 1] / draw.sizes, [2.5, 97.5])
        np.testing.assert_allclose(draw.interval([0, 0, 1]), expected)
        result = draw.paired([1, 0, 0], [0, 1, 1])
        self.assertEqual((result["gain"], result["loss"]), (2, 1))

    def test_pairs_require_binary_aligned_observations(self):
        draw = Bootstrap.from_sources([0, 1])
        for a, b in (([1, 2], [0, 1]), ([1], [1, 0]), ([0, 0.5], [1, 1])):
            with self.assertRaises(ValueError):
                draw.paired(a, b)

    def test_spearman_ties_and_undefined_rows(self):
        x = np.array([[1, 1, 2], [0, 0, 0]])
        measured = rank_agreement(x, np.array([[1, 2, 3], [1, 2, 3]]))
        self.assertAlmostEqual(measured[0], np.sqrt(0.75))
        self.assertTrue(np.isnan(measured[1]))

    def test_reject_negative_discordant_count(self):
        # All four margins would balance if the invalid negative count were allowed.
        row = SimpleNamespace(model="fixture", n=10, cem=4, rm=2, broken=1, fixed=-1)
        with self.assertRaises(ValueError):
            search_counts(row)

    def test_model_contrasts_require_same_sources(self):
        left = Bank(np.arange(2), np.array([1, 2]), np.ones((2, 62)), np.zeros((2, 3, 62, 5)))
        right = Bank(left.scenes, np.array([2, 1]), left.labels, left.costs)
        with self.assertRaises(AssertionError):
            list(contrasts({"PL": left, "PC": right}))


class DecisionTests(unittest.TestCase):
    def test_native_then_index_for_equal_scores(self):
        chosen = choose(np.array([[1, 1, 1], [1, 1, 2]]), np.array([[4, 2, 2], [2, 4, 0]]))
        np.testing.assert_array_equal(chosen, [1, 0])

    def test_matched_slots_do_not_depend_on_order(self):
        goal = np.zeros((5, 128))
        goal[:4, 0] = np.arange(4)
        prediction = goal[[2, 3, 0, 1, 4]][None]
        prediction[0, 4, [0, 2, 4]] = [1, 2, 3]
        parts = grouped(squared_terms(prediction, goal, np.eye(128)))
        np.testing.assert_allclose(parts, [[0, 1 / 128, 4 / 128, 9 / 128]])

    def test_stationary_and_mirrored_commands(self):
        commands = np.zeros((3, 25, 2))
        commands[1:, 0, 0] = [1, -1]
        motion = displace(commands)
        np.testing.assert_array_equal(motion[0], [0, 0])
        np.testing.assert_allclose(motion[1], -motion[2])
        self.assertGreater(motion[1, 0], 0)

    def test_flat_native_cost_and_multiple_targets(self):
        motion = np.array([[[0, 0], [10, 0]]])
        goals = np.array([[[8, 0], [1, 0]]])
        np.testing.assert_array_equal(pusher_choice(np.ones((1, 2)), motion, goals), [[1, 0]])

    def test_mean_swap_preserves_zero_and_original_bank(self):
        cost = np.arange(34, dtype=float)
        cost[33] = -1
        bank = dict(src=2, official=np.zeros(34, bool), lewm=cost, cjepa=cost, shared=cost)
        donor = {name: np.copy(value) for name, value in bank.items()}
        donor["lewm"][32] = -2
        donor["official"][32:] = True
        row = exchange_cell(7, bank, donor, "LC")
        self.assertEqual((row["lewm"], row["cjepa"], row["gap"]), (1, 0, -1))
        self.assertFalse(bank["official"].any())
        self.assertEqual(cost[32], 32)
        donor["src"] = 3
        with self.assertRaises(ValueError):
            exchange_cell(7, bank, donor, "LC")

    def test_exchange_rejects_missing_cells(self):
        with self.assertRaises(ValueError):
            exchange(pd.DataFrame([dict(scene=0, pair="CC")]))


class IntegrityTests(unittest.TestCase):
    def test_corrupt_input_fails_even_with_optimization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "row"
            data.write_bytes(b"original")
            expected = {"row": sha(data)}
            data.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_hashes(root, expected)

    def test_incomplete_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "MANIFEST.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify_bundle(root)

    def test_failed_run_is_recorded_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "trial"
            with self.assertRaisesRegex(ValueError, "invalid input"):
                with run(out, "test"):
                    raise ValueError("invalid input")
            self.assertEqual(read(out / "run.json")["status"], "failed")
            with self.assertRaises(FileExistsError):
                with run(out, "test"):
                    self.fail("Reused an existing directory")


if __name__ == "__main__":
    unittest.main()
