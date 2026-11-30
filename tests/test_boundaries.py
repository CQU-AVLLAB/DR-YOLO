"""Mechanism tests that catch incorrect prefix, routing, conflict and gradient behavior."""
import unittest
from dataclasses import replace
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parents[1] / '.ultralytics'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
import torch
from dr_yolo.boundary import prefix_boundary, route
from dr_yolo.config import BoundaryConfig
from dr_yolo.degradation import weather_views
from dr_yolo.loss import DualBoundaryLoss


class BoundaryTests(unittest.TestCase):
    def test_prefix_does_not_recover_after_failure(self):
        good = torch.tensor([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1]], dtype=torch.bool)
        self.assertEqual(prefix_boundary(good).tolist(), [-1, 0, 1, 2])

    def test_nearest_reference_and_censoring(self):
        cfg = BoundaryConfig()
        ref, weights, valid = route(torch.tensor([-1, 0, 1, 2]), 2, cfg)
        self.assertEqual(ref.tolist(), [0, 0, 1, 1])
        self.assertEqual(valid.tolist(), [False, False, True, True])
        torch.testing.assert_close(weights, torch.tensor([0., 0., 0.60653066, 0.1]))
        _, small, _ = route(torch.tensor([2]), 2, replace(cfg, censored_weight=0.01))
        self.assertAlmostEqual(float(small), 0.01, places=6)

    def test_warmup_and_ramp(self):
        cfg = BoundaryConfig()
        self.assertEqual([cfg.ramp(e) for e in (0, 2, 3, 7, 10)], [0., 0., .2, 1., 1.])

    def test_original_reference_ablation(self):
        cfg = replace(BoundaryConfig(), reference_mode='original')
        ref, _, _ = route(torch.tensor([1, 2]), 2, cfg)
        self.assertEqual(ref.tolist(), [0, 0])

    def example(self, conflict=False, empty=False):
        loss = object.__new__(DualBoundaryLoss)
        loss.config, loss.device = BoundaryConfig(), torch.device('cpu')
        loss.decode = lambda predictions: predictions
        # Three GT-associated anchors; object0 loses class reliability; object1 loses localization.
        truth = torch.tensor([[10., 10., 30., 30.], [40., 40., 60., 60.], [70., 70., 90., 90.]])
        base_logits = torch.tensor([[[4., -4.]] * 3])
        t0 = (base_logits, truth[None], torch.zeros(3, 2))
        t1_logits, t1_boxes = base_logits.clone(), truth[None].clone()
        t1_logits[0, 0] = torch.tensor([-4., 4.])
        t1_boxes[0, 1] += 100
        t1 = (t1_logits, t1_boxes, torch.zeros(3, 2))
        # Classification recovers at severity2, but prefix boundary must remain zero.
        t2 = (base_logits.clone(), t1_boxes.clone(), torch.zeros(3, 2))
        student_logits = torch.zeros(1, 3, 2, requires_grad=True)
        student_boxes = (truth[None] + 1).requires_grad_()
        student = (student_logits, student_boxes, torch.zeros(3, 2))
        labels = torch.zeros(1, 3, 1)
        targets = torch.cat((labels, truth[None]), -1)
        loss.targets = lambda batch, bs: targets[:, :0] if empty else targets
        calls = []

        def assign(scores, boxes, anchors, gt):
            idx = torch.tensor([[0, 1, 2]])
            if calls and conflict:
                idx[0, 2] = 0
            calls.append(True)
            return None, None, None, torch.ones(1, 3, dtype=torch.bool), idx

        loss.assign = assign
        batch = dict(img=torch.zeros(1, 3, 100, 100), dr_teacher=[t0, t1, t2], dr_level=2)
        return loss, student, batch, student_logits, student_boxes

    def test_separate_task_masks_and_actual_gradients(self):
        loss, student, batch, logits, boxes = self.example()
        cls, loc, stats = loss.auxiliary(student, batch)
        self.assertEqual(stats['cls_valid'], 2)
        self.assertEqual(stats['loc_valid'], 2)
        cls.backward(retain_graph=True)
        self.assertEqual(float(logits.grad[0, 0].abs().sum()), 0.)
        self.assertGreater(float(logits.grad[0, 1:].abs().sum()), 0.)
        loc.backward()
        self.assertEqual(float(boxes.grad[0, 1].abs().sum()), 0.)
        self.assertGreater(float(boxes.grad[0, [0, 2]].abs().sum()), 0.)
        self.assertGreater(float(cls), 0.)
        self.assertGreater(float(loc), 0.)

    def test_gt_conflict_skips_both_tasks(self):
        loss, student, batch, _, _ = self.example(conflict=True)
        cls, loc, stats = loss.auxiliary(student, batch)
        self.assertEqual((stats['cls_valid'], stats['loc_valid'], stats['gt_conflicts']), (1, 1, 1))

    def test_absolute_censor_weight_is_not_normalized_away(self):
        loss, student, batch, _, _ = self.example()
        a, b, _ = loss.auxiliary(student, batch)
        loss.config = replace(loss.config, censored_weight=0.01)
        c, d, _ = loss.auxiliary(student, batch)
        torch.testing.assert_close(c, a * 0.1)
        torch.testing.assert_close(d, b * 0.1)

    def test_empty_gt_is_differentiable_zero(self):
        loss, student, batch, logits, boxes = self.example(empty=True)
        cls, loc, stats = loss.auxiliary(student, batch)
        (cls + loc).backward()
        self.assertEqual(float(cls + loc), 0.)
        self.assertIsNotNone(logits.grad)
        self.assertIsNotNone(boxes.grad)

    def test_weather_preserves_coordinates_and_original(self):
        image = torch.rand(2, 3, 64, 96)
        for kind in ('haze', 'rain', 'lowlight'):
            views, _ = weather_views(image, (0., .35, .70), kind)
            self.assertIs(views[0], image)
            for view in views:
                self.assertEqual(view.shape, image.shape)
                self.assertTrue(bool(torch.isfinite(view).all()))
                self.assertTrue(bool(((view >= 0) & (view <= 1)).all()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
