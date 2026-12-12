import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gsplat_benchmark import load_views, camera, render, ssim_map, valid_windows, psnr


class BenchmarkTests(unittest.TestCase):
    def test_training_loader_never_opens_test_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'train.rgb').write_bytes(bytes(16*16*3))
            record = {'id': 'a', 'width': 16, 'height': 16, 'image': 'train.rgb', 'split': 'train'}
            (root/'capture.json').write_text(json.dumps({'convention': 'opencv-world-to-camera',
                'views': [record, {**record, 'id': 'b', 'image': 'deliberately-missing.rgb', 'split': 'test'}]}))
            self.assertEqual(len(load_views(root/'capture.json', 'train')), 1)

    def test_common_metrics_and_valid_window_domain(self):
        torch.manual_seed(4)
        x = torch.rand(1, 3, 20, 20)
        self.assertTrue(torch.allclose(ssim_map(x, x), torch.ones(10, 10), atol=1e-5))
        self.assertLess(float(ssim_map(x, 1-x).mean()), 0)
        mask = torch.ones(20, 20, dtype=torch.bool); mask[0, 0] = False
        self.assertEqual(int(valid_windows(mask).sum()), 99)
        self.assertAlmostEqual(psnr(3*.1**2, 3), 20)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA installation required')
    def test_gpu_projection_matches_known_integer_pixel_and_has_gradients(self):
        v = {'width': 32, 'height': 32, 'fx': 25., 'fy': 25., 'cx': 15.5, 'cy': 15.5,
             'R': [1,0,0,0,1,0,0,0,1], 't': [0,0,0]}
        # Camera depth 2 and image coordinate (12,19), derived independently.
        xyz = torch.tensor([[(12-15.5)*2/25, (19-15.5)*2/25, 2]], device='cuda', requires_grad=True)
        params = {'means': xyz, 'quats': torch.tensor([[1.,0,0,0]], device='cuda'),
                  'scales': torch.full((1,3), np.log(.06), device='cuda'),
                  'opacities': torch.full((1,), 2., device='cuda'),
                  'sh0': torch.zeros(1,1,3,device='cuda'), 'shN': torch.zeros(1,15,3,device='cuda')}
        _, k = camera(v, 'cuda'); self.assertEqual(float(k[0,0,2]), 16.)
        rgb, _, _ = render(params, v, 0)
        self.assertEqual(int(rgb[0,:,:,0].argmax()), 19*32+12)
        rgb[0,19,13].sum().backward()
        self.assertTrue(torch.isfinite(xyz.grad).all()); self.assertGreater(float(xyz.grad.abs().sum()), 0)


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
