import unittest
import numpy as np
from pixel_layers.patch_guard import guard


class TestPatchGuard(unittest.TestCase):
    def test_small_nearby_patch_completed(self):
        patch = np.zeros((64, 64), dtype=bool)
        support = np.zeros((64, 64), dtype=bool)
        patch[10:13, 10:13] = True
        support[11, 11] = True
        res = guard(patch, support, 11, 11)
        self.assertTrue(np.array_equal(res, patch))

    def test_large_unsupported_region_rejected(self):
        patch = np.zeros((64, 64), dtype=bool)
        support = np.zeros((64, 64), dtype=bool)
        patch[20, 10:40] = True
        support[20, 10] = True
        res = guard(patch, support, 10, 20)
        self.assertTrue(res[20, 10])
        self.assertTrue(res[20, 11])
        self.assertFalse(res[20, 15:].any())
        self.assertTrue(np.all(patch[res]))

    def test_no_gap_jumping(self):
        patch = np.zeros((64, 64), dtype=bool)
        support = np.zeros((64, 64), dtype=bool)
        patch[30:33, 10:13] = True
        patch[30:33, 14:17] = True
        support[30:33, 10:17] = True
        res = guard(patch, support, 11, 31)
        self.assertTrue(res[30:33, 10:13].all())
        self.assertFalse(res[30:33, 14:17].any())

    def test_seed_outside_and_no_inplace_mutation(self):
        patch = np.zeros((64, 64), dtype=bool)
        support = np.zeros((64, 64), dtype=bool)
        patch[5:8, 5:8] = True
        support[5:8, 5:8] = True
        p_orig = patch.copy()
        s_orig = support.copy()
        res_out = guard(patch, support, 0, 0)
        self.assertFalse(res_out.any())
        res_in = guard(patch, support, 6, 6)
        res_in[:] = False
        self.assertTrue(np.array_equal(patch, p_orig))
        self.assertTrue(np.array_equal(support, s_orig))


if __name__ == "__main__":
    unittest.main()
