"""Local unit tests: python experiments/test_dataset_utils.py"""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from dataset_utils import parse_filename,scan_dataset
from benchmark_split_sounds import validate_cache,LAYERS,HIDDEN_SIZE,TEMPORAL_SEGMENTS,N_SPLITS

class DatasetTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_filename('S01_a_orig.wav'),('s01','a','orig','singles'))
        self.assertEqual(parse_filename('S01_ak_noisy_gauss.wav'),('s01','ak','noisy_gauss','pairs'))
    def test_invalid(self):
        for name in ('s_a.wav','s__orig.wav','s_abc_orig.wav','s_z_orig.wav','s_a_unknown.wav','s_a_orig.mp3'):
            with self.subTest(name=name), self.assertRaises(ValueError): parse_filename(name)
    def test_missing_original(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'s_a_fast.wav').touch()
            with self.assertRaises(ValueError): scan_dataset(p)
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for i in range(N_SPLITS):
                for label in ('a','ak'): (p/f's{i}_{label}_orig.wav').touch()
            entries=scan_dataset(p)
            data={}
            for cat,dim in [('singles',HIDDEN_SIZE),('pairs',HIDDEN_SIZE*TEMPORAL_SEGMENTS)]:
                rows=[r for r in entries if r[4]==cat]
                data[cat]={'X':{l:np.zeros((len(rows),dim),dtype=np.float32) for l in LAYERS},'y':np.array([r[2] for r in rows]),'groups':np.array([r[1] for r in rows])}
            validate_cache(data,entries)
            data['pairs']['X'][LAYERS[0]][0,0]=np.nan
            with self.assertRaises(ValueError): validate_cache(data,entries)

if __name__=='__main__': unittest.main()
