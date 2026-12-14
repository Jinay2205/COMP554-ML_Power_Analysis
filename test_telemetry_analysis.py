import unittest
from telemetry_analysis import attach_gpu_activity, weighted_activity


class ActivityTests(unittest.TestCase):
    def test_busy_weighting_excludes_idle_frequency(self):
        samples=[{'start_s':0.,'end_s':1.,'gpu_active_residency_pct':0.,'gpu_active_frequency_mhz':0.},
                 {'start_s':1.,'end_s':2.,'gpu_active_residency_pct':50.,'gpu_active_frequency_mhz':1600.}]
        result=weighted_activity(samples,0.,2.)
        self.assertEqual(result['gpu_active_residency_pct'],25.)
        self.assertEqual(result['gpu_active_frequency_mhz'],1600.)

    def test_clipping_and_idle(self):
        samples=[{'start_s':0.,'end_s':1.,'gpu_active_residency_pct':100.,'gpu_active_frequency_mhz':1000.},
                 {'start_s':.9,'end_s':2.,'gpu_active_residency_pct':50.,'gpu_active_frequency_mhz':1500.}]
        result=weighted_activity(samples,.5,2.)
        self.assertAlmostEqual(result['gpu_active_residency_pct'],100/1.5)
        self.assertEqual(result['gpu_active_frequency_mhz'],1250.)

    def test_alignment_and_parse(self):
        raw='*** Sampled system activity (test) (500.00ms elapsed) ***\nGPU HW active frequency: 1200 MHz\nGPU HW active residency: 20.00%\n'
        result=attach_gpu_activity(raw,[{'start_s':0.,'end_s':.5,'elapsed_s':.5}])
        self.assertEqual(result[0]['gpu_active_residency_pct'],20.)
        with self.assertRaises(AssertionError):
            attach_gpu_activity(raw,[{'start_s':0.,'end_s':.5,'elapsed_s':.1}])


if __name__=='__main__':
    unittest.main()
