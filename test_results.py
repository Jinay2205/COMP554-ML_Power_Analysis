"""Regression checks for the observed rankings and measured-data advisor."""
import csv
from pathlib import Path
import unittest
from advisor import recommend

ROOT=Path(__file__).resolve().parent


class ResultTests(unittest.TestCase):
    def test_dataset_dependent_batch_preference(self):
        with (ROOT/'analysis'/'configuration_summary.csv').open() as f:rows=list(csv.DictReader(f))
        preferences={d:[int(min((r for r in rows if r['dataset']==d and int(r['width'])==w),key=lambda r:float(r['median_energy_j']))['batch_size']) for w in [128,512,2048]] for d in ['mnist','fashion_mnist']}
        self.assertEqual(preferences,{'mnist':[512,128,512],'fashion_mnist':[512,128,128]})

    def test_unrestricted_lookup(self):
        for dataset in ['mnist','fashion_mnist']:
            result=recommend(dataset)
            self.assertEqual((result['width'],result['batch_size']),(128,512))
            self.assertEqual(result['seed_blocks'],3)

    def test_constraint_changes_supported_recommendation(self):
        self.assertEqual(recommend('mnist',512)['batch_size'],128)
        self.assertEqual(recommend('mnist',512,.30)['batch_size'],512)

    def test_empty_feasible_set(self):
        self.assertEqual(recommend('mnist',None,.20)['status'],'no_supported_recommendation')


if __name__=='__main__':
    unittest.main()
