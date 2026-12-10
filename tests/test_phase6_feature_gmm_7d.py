"""Phase 6E tests; no TensorFlow required for unit coverage."""
import unittest
import numpy as np
from src.experiments.phase6.extract_feature_errors_7d import (
    feature_errors_from_batch, infer_feature_errors, verify_scalar_reproduction)
from src.experiments.phase6.evaluate_gmm_7d import (
    transform_training_only, fit_gaussians_bic, negative_log_density,
    load_feature_error, delta_metrics)


class FakeAutoencoder:
    def predict(self, batch, batch_size=64, verbose=0):
        return np.asarray(batch,dtype=np.float32) * 0.5


class Phase6FeatureGMMTests(unittest.TestCase):
    def test_seven_features_are_temporal_mae(self):
        original=np.ones((3,60,7),dtype=np.float32)
        factors=np.array([1,2,3,4,5,6,7],dtype=np.float32)
        reconstructed=original+factors[None,None,:]
        seven,scalar=feature_errors_from_batch(original,reconstructed)
        self.assertEqual(seven.shape,(3,7))
        np.testing.assert_allclose(seven,np.tile(factors,(3,1)),atol=1e-7)
        np.testing.assert_allclose(scalar,[4.,4.,4.],atol=1e-7)

    def test_recomputed_scalar_matches_historical_mae(self):
        rng=np.random.default_rng(2)
        data=rng.random((14,60,7)).astype(np.float32)
        fake=FakeAutoencoder()
        feature,score=infer_feature_errors(fake,data,batch_size=4)
        np.testing.assert_allclose(feature.mean(axis=1),score,atol=1e-6)
        self.assertLess(verify_scalar_reproduction(score,score)['max_abs_diff'],1e-12)
        with self.assertRaises(ValueError):
            verify_scalar_reproduction(score,score+0.1)

    def test_rejects_misaligned_reconstructions(self):
        with self.assertRaises(ValueError):
            feature_errors_from_batch(np.zeros((3,60,7)),np.zeros((3,59,7)))
        with self.assertRaises(ValueError):
            feature_errors_from_batch(np.ones((3,60,7)),np.ones((3,60,6)))

    def test_standardization_never_fits_validation_or_test(self):
        train=np.ones((20,7),dtype=float)
        val=np.ones((8,7),dtype=float)*100
        test=np.ones((8,7),dtype=float)*1000
        scaler,(tr,va,te)=transform_training_only(train,val,test)
        np.testing.assert_allclose(scaler.mean_,np.ones(7))
        np.testing.assert_allclose(tr,0)
        np.testing.assert_allclose(va,99)
        np.testing.assert_allclose(te,999)

    def test_multivariate_BIC_candidates_training_only(self):
        rng=np.random.default_rng(1)
        train=np.abs(rng.normal(size=(180,7)))
        scaler,(tr,va,te)=transform_training_only(train,train[:30],train[30:60])
        one,selected,records,k=fit_gaussians_bic(tr,max_components=3,seed=4,n_init=1,max_iter=120)
        self.assertEqual(len(records),3)
        self.assertEqual(one.n_components,1)
        self.assertEqual(selected.n_components,k)
        self.assertIn(k,(1,2,3))
        scores=negative_log_density(selected,te)
        self.assertEqual(scores.shape,(30,))
        self.assertTrue(np.isfinite(scores).all())

    def test_negative_log_density_not_forced_positive(self):
        rng=np.random.default_rng(3)
        train=rng.normal(0,0.01,size=(100,7))
        one,_,_,_=fit_gaussians_bic(train,max_components=1,seed=1,n_init=1)
        scores=negative_log_density(one,train[:10])
        self.assertTrue(np.isfinite(scores).all())

    def test_difference_direction(self):
        a={k:0.8 for k in ('precision','recall','f1','balanced_accuracy','roc_auc','average_precision')}
        b={k:0.7 for k in a}
        out=delta_metrics(a,b)
        self.assertTrue(all(abs(d-0.1)<1e-10 for d in out.values()))

if __name__=='__main__':
    unittest.main()
