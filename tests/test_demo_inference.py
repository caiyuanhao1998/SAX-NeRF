"""Exercise device selection and the demo ray renderer without scene downloads."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from demo.inference import inference_device, project


class DemoInferenceTest(unittest.TestCase):
    def test_device_tracks_visible_cuda(self):
        for available, expected in [(True, "cuda"), (False, "cpu")]:
            with self.subTest(available=available), patch.object(torch.cuda, "is_available", return_value=available):
                self.assertEqual(inference_device().type, expected)

    def render_cube(self, device):
        # A unit cube of constant density has a central ray integral of one.
        model = torch.nn.Linear(3, 1).to(device).eval()
        model.bound = 1.0
        torch.nn.init.zeros_(model.weight)
        torch.nn.init.ones_(model.bias)
        geo = SimpleNamespace(DSO=2., DSD=4., sDetector=np.ones(2), sVoxel=np.ones(3))
        options = dict(n_samples=8, n_fine=0, perturb=True, raw_noise_std=1., netchunk=4096)
        steps = []
        image, _ = project(model, None, options, geo, np.eye(3), 0, 0, 33, steps.append)
        self.assertEqual(image.shape, (33, 33))
        self.assertAlmostEqual(float(image[16, 16]), 1., places=5)
        self.assertEqual((steps[0], steps[-1]), (0., 1.))
        self.assertEqual(steps, sorted(steps))
        self.assertTrue(options["perturb"])
        return image

    def test_cpu_inference_does_not_require_cuda(self):
        with patch.object(torch.cuda, "synchronize", side_effect=AssertionError("unexpected CUDA call")):
            self.render_cube("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_cuda_projection_matches_cpu(self):
        np.testing.assert_allclose(self.render_cube("cuda"), self.render_cube("cpu"), atol=1e-5)
