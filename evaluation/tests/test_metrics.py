from pathlib import Path
import sys
import unittest

import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from metrics import compute_non_target_consistency, align_edited_image


class PixelMetricTests(unittest.TestCase):
    def test_masked_formulas(self):
        rng = np.random.default_rng(7)
        source = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
        edited = rng.integers(0, 256, source.shape, dtype=np.uint8)
        mask = rng.random(source.shape[:2]) > 0.4
        result = compute_non_target_consistency(source, edited, mask)
        mse = float(np.mean((source.astype(np.float32) -
                             edited.astype(np.float32))[mask] ** 2))
        self.assertAlmostEqual(result["psnr"], 10 * np.log10(255 ** 2 / mse))
        _, ssim_map = structural_similarity(source, edited, channel_axis=2,
                                            data_range=255, full=True)
        self.assertEqual(result["ssim"], float(ssim_map.mean(axis=2)[mask].mean()))
        self.assertEqual(set(result), {"mse", "psnr", "ssim"})

    def test_empty_and_identical(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        mask = np.ones((16, 16), dtype=bool)
        self.assertEqual(compute_non_target_consistency(image, image, mask)["ssim"], 1)
        self.assertEqual(compute_non_target_consistency(image, image, mask)["psnr"], float("inf"))
        self.assertEqual(compute_non_target_consistency(image, image, ~mask),
                         dict(mse=None, psnr=None, ssim=None))

    def test_alignment(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        aligned, resized = align_edited_image(
            image, np.zeros((32, 32, 3), dtype=np.uint8),
            aspect_ratio_tolerance=0.1)
        self.assertTrue(resized)
        self.assertEqual(aligned.shape, image.shape)
        with self.assertRaises(ValueError):
            align_edited_image(image, np.zeros((32, 16, 3), dtype=np.uint8),
                               aspect_ratio_tolerance=0.1)


if __name__ == "__main__":
    unittest.main()
