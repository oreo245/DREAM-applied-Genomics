"""Channel, scale and holdout-safe preprocessing tests; no pretrained claims."""
import unittest
import numpy as np
from md_cell_diff.proticelli_preprocessing import (SpatialTransform, references_to_native,
    target_to_native, prediction_to_dream, apply_shared_d4, REFERENCE_CHANNELS)

class PreprocessingTests(unittest.TestCase):
    def record(self):
        return {'microtubules_path':np.full((512,512),.1,dtype=np.float32),
            'nucleus_path':np.full((512,512),.3,dtype=np.float32),
            'er_path':np.full((512,512),.8,dtype=np.float32),
            'target_path':np.full((512,512),.9,dtype=np.float32)}

    def test_channel_sentinels_and_target_isolation(self):
        r=self.record();a,s=references_to_native(r)
        self.assertEqual(REFERENCE_CHANNELS,('microtubules','nucleus','er'))
        np.testing.assert_allclose(a[:,256,256],[-.8,-.4,.6],atol=1e-6)
        r['target_path']='this-file-must-never-be-opened'
        b,_=references_to_native(r)
        np.testing.assert_array_equal(a,b)

    def test_physical_extent_and_padding(self):
        s=SpatialTransform();self.assertEqual(s.resampled_hw,(452,452));self.assertEqual(s.padding_tblr,(30,30,30,30))
        a,_=references_to_native(self.record());self.assertTrue(np.all(a[:,:30]==-1));self.assertTrue(np.all(a[:,:,482:]==-1))
        self.assertTrue(s.to_dict()['full_original_grid_covered'])
        points=np.array([[0.,0.],[511.,511.],[250.125,200.25]])
        np.testing.assert_allclose(s.native_xy_to_source(s.source_xy_to_native(points)),points,atol=1e-12)

    def test_declared_spatial_roundtrip(self):
        s=SpatialTransform();r=SpatialTransform.from_dict(s.to_dict());self.assertEqual(s,r)
        altered=s.to_dict();altered['padding_tblr']=[29,31,30,30]
        with self.assertRaises(ValueError):SpatialTransform.from_dict(altered)
        with self.assertRaises(ValueError):SpatialTransform(source_um_per_px=.2)
        with self.assertRaises(ValueError):SpatialTransform(source_um_per_px=float('nan'))

    def test_prediction_scale_is_not_brightness_fitted(self):
        s=SpatialTransform();p=np.full((512,512),1.3,dtype=np.float32)
        result=prediction_to_dream(p,s)
        self.assertEqual(result.shape,(512,512));self.assertEqual(result.dtype,np.float32)
        np.testing.assert_allclose(result,1.3,atol=1e-6)
        self.assertGreater(float(result.max()),1.)

    def test_uint8_and_unit_ranges_match(self):
        r=self.record();raw=np.full((512,512),51,np.uint8);r['microtubules_path']=raw
        a,s=references_to_native(r);r['microtubules_path']=raw.astype(np.float32)/255
        b,_=references_to_native(r);np.testing.assert_array_equal(a,b)
        r['er_path']=np.full((512,512),2.,np.float32)
        with self.assertRaises(ValueError):references_to_native(r)

    def test_target_replication_left_to_vae_not_references(self):
        target=target_to_native(self.record(),SpatialTransform())
        self.assertEqual(target.shape,(1,512,512));np.testing.assert_allclose(target[:,256,256],[.8],atol=1e-6)

    def test_shared_d4_all_eight_no_intensity_change(self):
        a=np.arange(25,dtype=np.float32).reshape(1,5,5);ref=np.repeat(a,3,axis=0)
        outputs=[]
        for index in range(8):
            r,t,m=apply_shared_d4(ref,a,a>12,index=index)
            np.testing.assert_array_equal(r[0],t[0]);np.testing.assert_array_equal(m,t>12)
            np.testing.assert_array_equal(np.sort(t.ravel()),np.sort(a.ravel()));outputs.append(t.tobytes())
        self.assertEqual(len(set(outputs)),8)
        with self.assertRaises(ValueError):apply_shared_d4(ref,a,index=8)

    def test_full_coverage_border_signal(self):
        s=SpatialTransform();a=np.zeros((512,512),np.float32);a[:,0:4]=1
        record=self.record();record['microtubules_path']=a
        native,_=references_to_native(record);restored=prediction_to_dream((native[0]+1)/2,s)
        self.assertGreater(float(restored[:,0:4].mean()),.7)
        self.assertLess(float(restored[:,-4:].max()),.01)

if __name__=='__main__':unittest.main()
