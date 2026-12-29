#!/usr/bin/env python3
"""將子資料夾內的圖片搬回來源根目錄，並刪除清空後的空資料夾。"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
SKIP_DIR_NAMES = {"__pycache__", ".git", ".venv", "venv"}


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


def file_sha256(path: Path) -> str:
    """計算檔案 SHA-256，用來判斷還原時是否為完全相同的重複副本。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_skip_dir(path: Path, root: Path) -> bool:
    """略過 __pycache__、隱藏資料夾等非分類目錄。"""
    rel_parts = path.relative_to(root).parts
    return any(part in SKIP_DIR_NAMES or part.startswith(".") for part in rel_parts)


def flatten_images(source_dir: Path, *, dry_run: bool = False) -> tuple[int, int]:
    """將子資料夾中的圖片搬回 source_dir 並移除空子資料夾。

    回傳：(搬移圖片數量, 刪除空資料夾數量)
    """
    if not source_dir.is_dir():
        raise FileNotFoundError(f"來源資料夾不存在：{source_dir}")

    resolved_root = source_dir.resolve()
    image_paths: list[Path] = []
    for path in sorted(resolved_root.rglob("*")):
        if not path.is_file():
            continue
        if path.parent.resolve() == resolved_root:
            continue
        if should_skip_dir(path.parent, resolved_root):
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image_paths.append(path)

    moved_count = 0
    dedup_count = 0
    for src in image_paths:
        base_dest = resolved_root / src.name
        is_duplicate = (
            base_dest.exists()
            and base_dest.stat().st_size == src.stat().st_size
            and file_sha256(base_dest) == file_sha256(src)
        )
        if dry_run:
            if is_duplicate:
                print(f"[預覽刪除重複副本] {src.relative_to(resolved_root)}（與 {base_dest.name} 相同）")
                dedup_count += 1
            else:
                print(f"[預覽] {src.relative_to(resolved_root)} -> {base_dest.name}")
                moved_count += 1
            continue

        if is_duplicate:
            src.unlink()
            print(f"[刪除重複副本] {src.relative_to(resolved_root)}（根目錄已存在相同 {base_dest.name}）")
            dedup_count += 1
            continue

        dest = resolve_unique_destination(resolved_root, src.name)
        shutil.move(str(src), str(dest))
        print(f"[還原] {src.relative_to(resolved_root)} -> {dest.name}")
        moved_count += 1

    # 由最深層子資料夾開始檢查並刪除空資料夾
    removed_dirs = 0
    subdirs = [
        p
        for p in resolved_root.rglob("*")
        if p.is_dir() and not should_skip_dir(p, resolved_root)
    ]
    subdirs.sort(key=lambda p: len(p.parts), reverse=True)

    for folder in subdirs:
        if any(folder.iterdir()):
            continue
        if dry_run:
            print(f"[預覽刪除空資料夾] {folder.relative_to(resolved_root)}/")
            removed_dirs += 1
        else:
            folder.rmdir()
            print(f"[已刪除空資料夾] {folder.relative_to(resolved_root)}/")
            removed_dirs += 1

    return moved_count, removed_dirs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="將子資料夾內的圖片搬回根目錄，並刪除清空後的空資料夾（方便還原重測）。"
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=Path("."),
        help="要還原的根資料夾路徑（預設為目前目錄）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只顯示預覽結果，不實際搬移檔案或刪除資料夾",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source_dir: Path = args.source.resolve()

    moved_count, removed_dirs = flatten_images(source_dir, dry_run=args.dry_run)
    mode_label = "預覽模式（未實際更動檔案）" if args.dry_run else "還原完成"
    print(f"\n=== {mode_label} ===")
    print(f"搬回圖片：{moved_count} 張")
    print(f"刪除空資料夾：{removed_dirs} 個")
    return 0


if __name__ == "__main__":
    sys.exit(main())
