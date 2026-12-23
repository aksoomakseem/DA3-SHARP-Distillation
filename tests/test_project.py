"""Offline checks using mathematical fixtures. No model files or scene data needed."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from src.assets import ROOT
from src.datasets.hypersim import view_frustum_mask
from src.losses.objective import loss_terms
from src.rendering.camera import cameras, dimensions, resize_k
from src.rendering.cpu import preview
from src.training.schedule import lr_at, order, steps_per_epoch


class Study(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/train.yaml").read_text())

    def test_schedule(self):
        self.assertEqual(steps_per_epoch(self.cfg), 5107)
        self.assertAlmostEqual(lr_at(self.cfg, 766), 1e-5)
        for step in (15321, 15322, 45963):
            self.assertEqual(lr_at(self.cfg, step), 2e-6)
        for e in (1, 3, 6, 9):
            a, b = [order(self.cfg, e, i) for i in (0, 1)]
            self.assertEqual(sorted(a + b), list(range(10214)))

    def test_camera_geometry(self):
        self.assertEqual(dimensions((1024, 768)), ((1176, 882), (1536, 1152)))
        self.assertEqual(dimensions((768, 1024)), ((882, 1176), (1152, 1536)))
        k, _, pose = cameras((1024, 768), "cpu", shift=0.1)
        resized = resize_k(k, (1024, 768), (1176, 882))
        self.assertEqual(resized[0, 2].item(), 588)
        self.assertAlmostEqual(pose[0, 3].item(), -0.1)
        depth = torch.ones(1, 1, 8, 8)
        self.assertTrue(
            view_frustum_mask(depth, depth, torch.eye(4), torch.eye(3), torch.eye(3)).all()
        )

    def test_depth_order(self):
        g = SimpleNamespace(
            means=torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]]]),
            rotations=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
            scales=torch.full((1, 2, 3), 0.01),
            opacities=torch.tensor([[0.5, 0.5]]),
            harmonics=torch.zeros((1, 2, 3, 9)),
        )
        k = torch.tensor([[10.0, 0.0, 4.5], [0.0, 10.0, 4.5], [0.0, 0.0, 1.0]])
        rgb, z, alpha = preview(g, torch.eye(4), k, (9, 9))
        self.assertAlmostEqual(alpha[0, 0, 4, 4].item(), 0.75)
        self.assertAlmostEqual(z[0, 0, 4, 4].item(), 4 / 3, places=5)
        self.assertTrue(np.allclose(rgb[0, :, 4, 4].numpy(), 0.375))

    def test_masked_objective(self):
        # Cheap stand-ins check loss wiring only. No network weights are used.
        rgb = torch.zeros(1, 3, 12, 12)
        valid = torch.ones(1, 1, 12, 12, dtype=torch.bool)
        valid[..., 0] = False
        z = torch.ones_like(valid, dtype=torch.float32)
        frame = SimpleNamespace(rgb=rgb, z=z, support=valid)
        pred = torch.full_like(rgb, 0.4, requires_grad=True)
        r = dict(x=pred, y=pred, ma=valid, mb=valid, ax=z * 0.9, ay=z * 0.8, zx=z, zy=z)

        def metric(x, y, **kwargs):
            return (x - y).abs().mean()

        terms = loss_terms(
            frame,
            frame,
            r,
            (rgb, z, valid, torch.zeros_like(valid)),
            SimpleNamespace(lpips=metric, dists=metric),
        )
        self.assertEqual(terms.keys(), self.cfg["loss"].keys())
        self.assertEqual(float(terms["outfrustum_alpha"]), 0.0)
        sum(terms.values()).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[..., 0] == 0).all())
        self.assertGreater(pred.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
