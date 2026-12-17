"""Fast independent protocol and data-leakage safeguards (stdlib unittest)."""
import json,unittest
import numpy as np
from pathlib import Path
from final_runner import CFG,CFG_SHA,MANIFEST,DATASETS,METHODS,CLASSIFIERS,k_adapter,load,outer_folds,verify_files
from final_preprocessing import fit_fold
from final_analysis import holm,cliffs_delta

class ProtocolTest(unittest.TestCase):
    def test_layout_and_k(self):
        self.assertEqual((len(DATASETS),len(METHODS),len(CLASSIFIERS)),(18,13,3))
        self.assertEqual(CFG['min_class_count'],5)
        for name,d in DATASETS.items():
            k=d['matched_k_grid'];self.assertEqual(len(k),3)
            self.assertEqual(k,sorted(set(k)))
            self.assertTrue(min(k)>0)
    def test_all_data_sha256(self):
        self.assertTrue(verify_files(full=True))
    def test_fold_no_leakage(self):
        for ds in ('Hayes','Abalone','Ecoli','Leaf','Heart','SRBCT'):
            z=load(ds)
            for tr,te in outer_folds(z):
                self.assertFalse(set(tr)&set(te))
                self.assertGreaterEqual(min(np.bincount(z.y[tr])),3)
    def test_identifier_and_category(self):
        for ds,column in [('Hayes','a'),('Leaf','a'),('Ecoli','SequenceName')]:
            z=load(ds);self.assertNotIn(column,z.X.columns)
        z=load('Abalone');self.assertIn('Sex',z.X.columns)
        tr,te=outer_folds(z)[0]; f=fit_fold(z,tr,te)
        self.assertGreaterEqual(sum(n.startswith('Sex==') for n in f.names),2)
    def test_no_feature_transform_fit_on_test(self):
        z=load('Abalone');tr,te=outer_folds(z)[0]
        orig=fit_fold(z,tr,te)
        after=z.X.copy();after.loc[te,'Length']=1e8
        try:
            z.X=after
            mutated=fit_fold(z,tr,te)
        finally:z.X=after # disposable object, no persistence
        np.testing.assert_allclose(orig.train_scaled,mutated.train_scaled)
        self.assertFalse(np.allclose(orig.test_scaled,mutated.test_scaled))
    def test_exact_k_deterministic_with_ties(self):
        per={'0':[2,3,5,8],'1':[3,7,5,9]}
        for k in (1,2,3,4):
            a=k_adapter(per,k);b=k_adapter(per,k)
            self.assertEqual(a,b);self.assertEqual(len(set(a)),k)
        self.assertRaises(ValueError,k_adapter,per,20)
    def test_holm(self):
        ans=holm([.01,.04,.03]);self.assertEqual([round(x,3) for x in ans],[.03,.06,.06])
    def test_cliffs(self):
        self.assertEqual(cliffs_delta([1,2],[3,4]),-1.0)
        self.assertEqual(cliffs_delta([4,5],[1,2]),1.0)

if __name__=='__main__':unittest.main(verbosity=2)
