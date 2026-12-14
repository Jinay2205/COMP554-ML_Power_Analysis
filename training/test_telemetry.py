"""Small deterministic checks for units, sample clipping and missing data."""
import unittest
from run_experiment import HEADER, parse_power_block, integrate


class TelemetryTests(unittest.TestCase):
    def test_units_and_energy(self):
        s = parse_power_block(["CPU Power: 1500 mW", "GPU Power: 2 W",
                               "Combined Power (CPU + GPU + ANE): 3500 mW"], 1, .5)
        self.assertEqual(s["cpu_gpu_w"], 3.5)
        self.assertEqual(s["combined_w"], 3.5)
        self.assertAlmostEqual(integrate([s], .5, 1, "cpu_gpu_w")["energy_j"], 1.75)

    def test_clip_no_double_count_and_no_fill(self):
        ss = [{"start_s": 0, "end_s": 1, "gpu_w": 10},
              {"start_s": .9, "end_s": 2, "gpu_w": 20}]
        m = integrate(ss, .5, 2.5, "gpu_w")
        self.assertEqual(m["energy_j"], 25)
        self.assertEqual(m["coverage"], .75)
        self.assertIsNone(integrate(ss, .5, 2.5, "cpu_w")["energy_j"])

    def test_header(self):
        h = "*** Sampled system activity (Sat Dec 12 12:00:00 2026 -0600) (500.12ms elapsed) ***"
        self.assertEqual(float(HEADER.match(h)[1]), 500.12)


if __name__ == "__main__":
    unittest.main()
