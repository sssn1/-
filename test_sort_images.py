import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from sort_images import (
    CategorySpec,
    SortConfig,
    load_config,
    parse_inline_labels,
    sort_images,
    write_report,
)


class FakeClassifier:
    """依據檔名關鍵字回傳固定分類結果，供離線單元測試使用。"""

    def predict_batch(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        for img in images:
            # 測試圖片透過單色 R 通道編碼預期類別
            r = img.getpixel((0, 0))[0]
            if r == 200:
                results.append(("風景與自然", 0.85))
            elif r == 100:
                results.append(("美食與飲料", 0.60))
            else:
                results.append(("風景與自然", 0.10))  # 低於門檻
        return results


def _create_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path)


class TestSortImages(unittest.TestCase):
    def test_parse_inline_labels(self) -> None:
        specs = parse_inline_labels(["貓=a cat,kitty", "狗:a dog", "bird"])
        self.assertEqual(
            specs,
            [
                CategorySpec("貓", ["a cat", "kitty"]),
                CategorySpec("狗", ["a dog"]),
                CategorySpec("bird", ["a photo of bird"]),
            ],
        )

    def test_load_default_config(self) -> None:
        cfg = load_config(Path(__file__).resolve().parent / "categories.yaml")
        self.assertEqual(cfg.model, "ViT-B-32")
        self.assertGreaterEqual(len(cfg.categories), 4)

    def test_dry_run_does_not_move_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            _create_image(src / "mountain.jpg", (200, 0, 0))
            cfg = SortConfig(
                model="ViT-B-32",
                pretrained="laion2b_s34b_b79k",
                min_confidence=0.25,
                unknown_folder="未分類",
                categories=[CategorySpec("風景與自然", ["landscape"])],
            )
            results = sort_images(src, src, cfg, FakeClassifier(), dry_run=True)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "dry_run")
            self.assertEqual(results[0].category, "風景與自然")
            self.assertTrue((src / "mountain.jpg").exists())
            self.assertFalse((src / "風景與自然").exists())

    def test_move_threshold_collision_and_corrupted_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            _create_image(src / "a.png", (200, 0, 0))
            _create_image(src / "b.png", (100, 0, 0))
            _create_image(src / "low.png", (10, 0, 0))
            # 先在目標資料夾放一個同名檔，驗證不會覆蓋
            _create_image(src / "風景與自然" / "a.png", (50, 50, 50))
            # 建立損壞的圖片檔案
            (src / "broken.jpg").write_bytes(b"not an image")

            cfg = SortConfig(
                model="ViT-B-32",
                pretrained="laion2b_s34b_b79k",
                min_confidence=0.25,
                unknown_folder="未分類",
                categories=[
                    CategorySpec("風景與自然", ["landscape"]),
                    CategorySpec("美食與飲料", ["food"]),
                ],
            )
            results = sort_images(src, src, cfg, FakeClassifier(), recursive=True, batch_size=2)

            self.assertFalse((src / "a.png").exists())
            self.assertTrue((src / "風景與自然" / "a.png").exists())
            self.assertTrue((src / "風景與自然" / "a_1.png").exists())
            self.assertTrue((src / "美食與飲料" / "b.png").exists())
            self.assertTrue((src / "未分類" / "low.png").exists())

            statuses = {r.source.name: r.status for r in results}
            self.assertEqual(statuses["broken.jpg"], "error")
            self.assertEqual(statuses["a.png"], "moved")

            report = Path(tmp) / "report.csv"
            write_report(report, results)
            with report.open("r", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 5)  # header + 4 results


if __name__ == "__main__":
    unittest.main()
