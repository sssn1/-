#!/usr/bin/env python3
"""使用本地 CLIP 模型自動辨識圖片內容並移動至對應分類資料夾。"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "categories.yaml"


@dataclass(frozen=True)
class CategorySpec:
    """單一分類的資料夾名稱與提示詞列表。"""

    folder_name: str
    prompts: list[str]


@dataclass(frozen=True)
class SortConfig:
    """歸類設定。"""

    model: str
    pretrained: str
    min_confidence: float
    unknown_folder: str
    categories: list[CategorySpec]


@dataclass(frozen=True)
class ClassificationResult:
    """單張圖片的分類與搬移結果。"""

    source: Path
    destination: Path | None
    category: str
    confidence: float
    status: str  # "moved", "copied", "dry_run", "error"
    error: str | None = None


def parse_inline_labels(raw_labels: list[str]) -> list[CategorySpec]:
    """解析命令列傳入的 --labels 參數。

    支援兩種格式：
    - "資料夾名稱=prompt1,prompt2" 或 "資料夾名稱:prompt1,prompt2"
    - "label"（資料夾名稱與提示詞相同）
    """
    specs: list[CategorySpec] = []
    for item in raw_labels:
        text = item.strip()
        if not text:
            continue
        sep = "=" if "=" in text else (":" if ":" in text else None)
        if sep:
            folder, raw_prompts = text.split(sep, 1)
            folder = folder.strip()
            prompts = [p.strip() for p in raw_prompts.split(",") if p.strip()]
            if not folder or not prompts:
                raise ValueError(f"無效的標籤格式：{item!r}")
            specs.append(CategorySpec(folder_name=folder, prompts=prompts))
        else:
            specs.append(CategorySpec(folder_name=text, prompts=[f"a photo of {text}"]))
    if not specs:
        raise ValueError("--labels 至少需要提供一個有效標籤。")
    return specs


def load_config(config_path: Path, inline_labels: list[str] | None = None) -> SortConfig:
    """從 YAML 載入設定，並可選擇以 --labels 覆蓋分類清單。"""
    data: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"設定檔格式錯誤，最外層必須為物件：{config_path}")
            data = loaded
    elif not inline_labels:
        raise FileNotFoundError(f"找不到設定檔：{config_path}")

    if inline_labels:
        categories = parse_inline_labels(inline_labels)
    else:
        raw_categories = data.get("categories")
        if not isinstance(raw_categories, dict) or not raw_categories:
            raise ValueError(f"設定檔缺少有效的 categories 欄位：{config_path}")
        categories = []
        for folder, prompts in raw_categories.items():
            folder_name = str(folder).strip()
            if isinstance(prompts, str):
                prompt_list = [prompts.strip()] if prompts.strip() else []
            elif isinstance(prompts, list):
                prompt_list = [str(p).strip() for p in prompts if str(p).strip()]
            else:
                raise ValueError(f"分類 {folder_name!r} 的提示詞格式必須為字串或清單。")
            if not folder_name or not prompt_list:
                raise ValueError(f"分類 {folder_name!r} 的名稱或提示詞不可為空。")
            categories.append(CategorySpec(folder_name=folder_name, prompts=prompt_list))

    return SortConfig(
        model=str(data.get("model", "ViT-B-32")),
        pretrained=str(data.get("pretrained", "laion2b_s34b_b79k")),
        min_confidence=float(data.get("min_confidence", 0.25)),
        unknown_folder=str(data.get("unknown_folder", "未分類")),
        categories=categories,
    )


class ClipClassifier:
    """封裝 OpenCLIP 模型以進行零樣本圖片分類。"""

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        categories: list[CategorySpec],
        device: str = "auto",
    ) -> None:
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError(
                "尚未安裝 open-clip-torch。請先執行：pip install -r requirements.txt"
            ) from exc

        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device
        self.device = torch.device(resolved_device)

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.categories = categories
        self.text_features = self._encode_categories(categories)

    @torch.inference_mode()
    def _encode_categories(self, categories: list[CategorySpec]) -> torch.Tensor:
        """將每個分類的多個提示詞編碼並正規化後取平均，提升分類穩定度。"""
        class_embeddings: list[torch.Tensor] = []
        for spec in categories:
            tokens = self.tokenizer(spec.prompts).to(self.device)
            text_emb = self.model.encode_text(tokens)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
            mean_emb = text_emb.mean(dim=0)
            mean_emb = mean_emb / mean_emb.norm()
            class_embeddings.append(mean_emb)
        return torch.stack(class_embeddings, dim=0)

    @torch.inference_mode()
    def predict_batch(self, images: list[Image.Image]) -> list[tuple[str, float]]:
        """對一批 PIL 圖片進行分類，回傳 (分類名稱, 信心分數) 清單。"""
        if not images:
            return []
        tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        image_features = self.model.encode_image(tensors)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        logits = 100.0 * image_features @ self.text_features.T
        probs = logits.softmax(dim=-1).cpu()

        results: list[tuple[str, float]] = []
        for row in probs:
            best_idx = int(row.argmax().item())
            results.append((self.categories[best_idx].folder_name, float(row[best_idx].item())))
        return results


def collect_images(
    source_dir: Path,
    recursive: bool,
    excluded_dirs: set[Path],
) -> list[Path]:
    """收集來源資料夾內的圖片檔案，略過目標分類資料夾以免重複處理。"""
    iterator = source_dir.rglob("*") if recursive else source_dir.iterdir()
    images: list[Path] = []
    resolved_excluded = {p.resolve() for p in excluded_dirs}

    for path in sorted(iterator):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        resolved_parent = path.parent.resolve()
        if any(
            resolved_parent == ex or ex in resolved_parent.parents
            for ex in resolved_excluded
        ):
            continue
        images.append(path)
    return images


def resolve_unique_destination(target_dir: Path, filename: str) -> Path:
    """若目標路徑已存在同名檔案，自動加上 _1、_2 後綴避免覆蓋。"""
    candidate = target_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = target_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def load_rgb_image(image_path: Path) -> Image.Image:
    """讀取圖片、套用 EXIF 旋轉修正並轉換為 RGB。"""
    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img)
        return transposed.convert("RGB")


def sort_images(
    source_dir: Path,
    output_dir: Path,
    config: SortConfig,
    classifier: Any,
    *,
    recursive: bool = False,
    dry_run: bool = False,
    copy_files: bool = False,
    batch_size: int = 16,
) -> list[ClassificationResult]:
    """執行圖片分類與移動（或預覽/複製）。"""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"來源資料夾不存在：{source_dir}")

    category_names = [c.folder_name for c in config.categories] + [config.unknown_folder]
    excluded_dirs = {output_dir / name for name in category_names}
    image_paths = collect_images(source_dir, recursive=recursive, excluded_dirs=excluded_dirs)

    if not image_paths:
        return []

    results: list[ClassificationResult] = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc="分類處理中", unit="batch"):
        batch_paths = image_paths[start : start + batch_size]
        valid_paths: list[Path] = []
        loaded_images: list[Image.Image] = []

        for path in batch_paths:
            try:
                loaded_images.append(load_rgb_image(path))
                valid_paths.append(path)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                results.append(
                    ClassificationResult(
                        source=path,
                        destination=None,
                        category="",
                        confidence=0.0,
                        status="error",
                        error=str(exc),
                    )
                )

        if not valid_paths:
            continue

        predictions = classifier.predict_batch(loaded_images)
        for path, (predicted_category, confidence) in zip(valid_paths, predictions):
            final_category = (
                predicted_category
                if confidence >= config.min_confidence
                else config.unknown_folder
            )
            target_dir = output_dir / final_category

            if dry_run:
                destination = target_dir / path.name
                results.append(
                    ClassificationResult(
                        source=path,
                        destination=destination,
                        category=final_category,
                        confidence=confidence,
                        status="dry_run",
                    )
                )
                continue

            target_dir.mkdir(parents=True, exist_ok=True)
            destination = resolve_unique_destination(target_dir, path.name)
            if copy_files:
                shutil.copy2(str(path), str(destination))
                status = "copied"
            else:
                shutil.move(str(path), str(destination))
                status = "moved"

            results.append(
                ClassificationResult(
                    source=path,
                    destination=destination,
                    category=final_category,
                    confidence=confidence,
                    status=status,
                )
            )

    return results


def write_report(report_path: Path, results: list[ClassificationResult]) -> None:
    """將分類結果寫出為 CSV 報表。"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "destination", "category", "confidence", "status", "error"])
        for r in results:
            writer.writerow(
                [
                    str(r.source),
                    str(r.destination) if r.destination else "",
                    r.category,
                    f"{r.confidence:.4f}",
                    r.status,
                    r.error or "",
                ]
            )


def print_summary(results: list[ClassificationResult], dry_run: bool) -> None:
    """在終端機印出歸類統計摘要。"""
    if not results:
        print("找不到任何支援格式的圖片檔案。")
        return

    counts = Counter(r.category for r in results if r.status != "error")
    errors = [r for r in results if r.status == "error"]

    mode_label = "預覽模式（未實際搬移檔案）" if dry_run else "完成歸類"
    print(f"\n=== {mode_label} ===")
    print(f"總計處理：{len(results)} 張圖片")
    for category, count in counts.most_common():
        print(f"  - {category}: {count} 張")

    if errors:
        print(f"讀取失敗：{len(errors)} 張")
        for err in errors:
            print(f"  ! {err.source.name}: {err.error}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用本地 CLIP AI 模型自動辨識圖片內容並移動至對應分類資料夾。"
    )
    parser.add_argument("source", type=Path, help="要整理的圖片來源資料夾路徑")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="分類後資料夾的輸出根目錄（預設與來源資料夾相同）",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"分類設定檔路徑（預設：{DEFAULT_CONFIG_PATH.name}）",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="直接指定分類標籤以覆蓋設定檔，例如：--labels '貓=a photo of a cat' '狗=a photo of a dog'",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help="覆蓋設定檔的最低信心分數門檻（0.0 ~ 1.0）",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="覆蓋 OpenCLIP 模型名稱（例如 ViT-B-32、ViT-L-14）",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="覆蓋預訓練權重名稱（例如 laion2b_s34b_b79k）",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="遞迴掃描子資料夾內的圖片",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只顯示分類結果與統計，不實際移動檔案",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="改為複製檔案而非移動（預設為直接移動）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="每批推論的圖片數量（預設：16）",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="推論運算裝置（預設：auto）",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="輸出詳細分類結果的 CSV 報表路徑",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    source_dir: Path = args.source.resolve()
    output_dir: Path = args.output.resolve() if args.output else source_dir

    config = load_config(args.config, inline_labels=args.labels)
    if args.threshold is not None or args.model is not None or args.pretrained is not None:
        config = SortConfig(
            model=args.model or config.model,
            pretrained=args.pretrained or config.pretrained,
            min_confidence=args.threshold if args.threshold is not None else config.min_confidence,
            unknown_folder=config.unknown_folder,
            categories=config.categories,
        )

    print(f"載入本地 CLIP 模型：{config.model} ({config.pretrained})...")
    classifier = ClipClassifier(
        model_name=config.model,
        pretrained=config.pretrained,
        categories=config.categories,
        device=args.device,
    )

    results = sort_images(
        source_dir=source_dir,
        output_dir=output_dir,
        config=config,
        classifier=classifier,
        recursive=args.recursive,
        dry_run=args.dry_run,
        copy_files=args.copy,
        batch_size=max(1, args.batch_size),
    )

    if args.dry_run:
        for r in results:
            if r.status == "dry_run":
                print(f"[預覽] {r.source.name} -> {r.category}/ ({r.confidence:.1%})")

    print_summary(results, dry_run=args.dry_run)

    if args.report:
        write_report(args.report, results)
        print(f"已輸出報表：{args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
