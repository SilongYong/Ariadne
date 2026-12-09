import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Small CPU checks without downloading any research data."""
import unittest
import numpy as np
import torch
from common.datasets.dualkuka import DualKukaDataset, DualKukaEvalDataset
from common.datasets.robot import JointStateDataset6D
from common.planning.curves import SineNormalTrajectoryTorch
from common.planning import maze, yam, dualkuka
from common.models import Flow_L


class CoreTests(unittest.TestCase):
    def test_normalization_constant_joint_and_extra_columns(self):
        raw = np.array([[1, 2, 3, 4, 5, 6, 8, 9], [1, 4, 5, 6, 7, 8, 9, 10]], dtype=np.float32)
        for ds in (JointStateDataset6D(raw), DualKukaDataset(raw, dim=6)):
            self.assertEqual(tuple(ds.data.shape), (2, 6))
            self.assertTrue(torch.isfinite(ds.data).all())
            torch.testing.assert_close(ds.data * (ds.max-ds.min+ds.eps) + ds.min, torch.tensor(raw[:, :6]))

    def test_eval_preserves_environment_problem_order(self):
        raw = np.arange(3*4*2*12).reshape(3, 4, 2, 12)
        ds = DualKukaEvalDataset(raw, dim=12)
        self.assertEqual(len(ds), 12)
        np.testing.assert_array_equal(ds[5].numpy(), raw[1, 1])
        with self.assertRaises(ValueError):
            DualKukaEvalDataset(np.zeros((4, 3, 12)), dim=12)

    def test_straight_reference_endpoints_and_velocity(self):
        curve = SineNormalTrajectoryTorch(m=0, time_warp=True)
        x, y = torch.tensor([1., 2.]), torch.tensor([3., 5.])
        for t in [0., 0.2, 1.]:
            pos, vel, acc, _ = curve.pos_vel_acc(x, y, torch.tensor(t))
            torch.testing.assert_close(pos, (1-t)*x+t*y)
            torch.testing.assert_close(vel, y-x)
            torch.testing.assert_close(acc, torch.zeros(2))

    def test_all_planners_enforce_step_limit(self):
        for module, dim in [(maze, 2), (yam, 6), (dualkuka, 12)]:
            with self.subTest(domain=module.__name__), self.assertRaisesRegex(RuntimeError, 'exceeded'):
                module.FlowEditUCG_ours_maze_fix_arc_normal(Flow_L(dim=dim), torch.zeros(dim), torch.ones(dim), max_steps=0)


if __name__ == '__main__':
    unittest.main()
