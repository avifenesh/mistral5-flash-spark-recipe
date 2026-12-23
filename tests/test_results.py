import copy
import json
import unittest
from pathlib import Path

from tools import results


class ResultTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "measurements/benchmark.json"
        self.data = json.loads(path.read_bytes())

    def test_summary(self):
        rates = results.calculate(self.data)
        self.assertAlmostEqual(rates["short"]["tuned"]["tps"], 39.3382437458)
        self.assertAlmostEqual(rates["8k"]["tuned"]["first_ms"], 3099.771896)
        self.assertAlmostEqual(rates["65k"]["tuned"]["tps"], 40.776267664)
        self.assertAlmostEqual(rates["reference"]["read_fraction"], 0.8234092122)
        self.assertAlmostEqual(rates["reference"]["nominal_fraction"], 0.7129342562)

    def test_timing_intervals(self):
        for length in ("short", "8k"):
            self.assertEqual(results.check_intervals(self.data["timing"][length]), 20_000)
        self.data["timing"]["8k"]["paired_95_percent"]["decode_factor"][2] += 0.1
        with self.assertRaisesRegex(ValueError, "decode_factor"):
            results.check_intervals(self.data["timing"]["8k"])

    def test_inconsistent_prompt_totals(self):
        self.data["timing"]["8k"]["tuned"]["prompt_totals"]["decode_ns"][0] += 1
        with self.assertRaises(ValueError):
            results.calculate(self.data)

    def test_partial_or_corrupt(self):
        for key in ("short", "8k", "65k"):
            data = copy.deepcopy(self.data)
            data["timing"][key]["original"]["trials"].pop()
            with self.assertRaises(ValueError):
                results.calculate(data)
        self.data["timing"]["short"]["tuned"]["trials"][1]["intervals"] += 1
        with self.assertRaises(ValueError):
            results.calculate(self.data)


if __name__ == "__main__":
    unittest.main()
