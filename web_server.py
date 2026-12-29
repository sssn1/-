#!/usr/bin/env python3
"""提供本地網頁伺服器與 /api/images 端點，讓 index.html 即時同步資料夾內的圖片。"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import mimetypes
import os
import sys
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}
IGNORED_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules"}

# 確保常見圖片格式皆有正確的 MIME Type
mimetypes.add_type("image/webp", ".webp")


def load_report_metadata(base_dir: Path) -> dict[str, dict[str, Any]]:
    """若資料夾內有 sort_images.py 產生的 result.csv，讀取每張圖的分類與信心分數。"""
    report_path = base_dir / "result.csv"
    if not report_path.is_file():
        return {}

    metadata: dict[str, dict[str, Any]] = {}
    try:
        with report_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("status") == "error":
                    continue
                category = (row.get("category") or "").strip()
                try:
                    confidence = float(row.get("confidence") or "")
                except ValueError:
                    confidence = None

                for key_field in ("destination", "source"):
                    raw_path = (row.get(key_field) or "").strip()
                    if not raw_path:
                        continue
                    name = Path(raw_path).name
                    metadata[name] = {
                        "category": category,
                        "confidence": confidence,
                    }
    except OSError:
        return {}
    return metadata


def scan_folder_images(base_dir: Path) -> dict[str, Any]:
    """掃描資料夾根目錄與子資料夾中的所有圖片，回傳結構化清單。"""
    resolved_base = base_dir.resolve()
    report_meta = load_report_metadata(resolved_base)
    images: list[dict[str, Any]] = []

    for root, dirs, files in os.walk(resolved_base):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")
        )
        root_path = Path(root)
        rel_dir = root_path.relative_to(resolved_base)
        subfolder = "" if rel_dir == Path(".") else rel_dir.as_posix()

        for filename in sorted(files):
            file_path = root_path / filename
            if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            rel_path = file_path.relative_to(resolved_base).as_posix()
            size_kb = round(file_path.stat().st_size / 1024, 1)
            meta = report_meta.get(filename, {})

            if subfolder:
                category = subfolder.split("/", 1)[0]
                in_subfolder = True
            else:
                category = meta.get("category") or "根目錄（尚未歸類）"
                in_subfolder = False

            images.append(
                {
                    "id": rel_path,
                    "filename": filename,
                    "relPath": rel_path,
                    "url": "/" + urllib.parse.quote(rel_path),
                    "ext": file_path.suffix.lstrip(".").upper(),
                    "sizeKb": size_kb,
                    "subfolder": subfolder,
                    "inSubfolder": in_subfolder,
                    "category": category,
                    "confidence": meta.get("confidence"),
                }
            )

    return {
        "folderName": resolved_base.name,
        "folderPath": str(resolved_base),
        "total": len(images),
        "images": images,
    }


class GalleryRequestHandler(SimpleHTTPRequestHandler):
    """支援 /api/images 與靜態檔案服務的 HTTP Handler。"""

    def __init__(self, *args: Any, base_dir: Path, **kwargs: Any) -> None:
        self.base_dir = base_dir.resolve()
        super().__init__(*args, directory=str(self.base_dir), **kwargs)

    def end_headers(self) -> None:
        if self.path.startswith("/api/") or self.path in ("/", "/index.html"):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/images":
            payload = scan_folder_images(self.base_dir)
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        # 簡化終端機輸出，避免每次圖片載入洗版
        if args and isinstance(args[0], str) and "/api/images" in args[0]:
            super().log_message(format, *args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="啟動本地網頁伺服器，讓 index.html 自動同步顯示資料夾內的所有圖片。"
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="要展示與掃描的圖片資料夾（預設為腳本所在資料夾）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="監聽位址（預設：127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="連接埠（預設：8000）")
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="不要自動開啟瀏覽器",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base_dir = args.dir.resolve()
    if not base_dir.is_dir():
        print(f"找不到資料夾：{base_dir}", file=sys.stderr)
        return 1

    handler = functools.partial(GalleryRequestHandler, base_dir=base_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"

    print(f"資料夾路徑：{base_dir}")
    print(f"網頁展示位址：{url}")
    print("現在網頁會自動與資料夾圖片數量同步，按 Ctrl+C 可結束伺服器。")

    if not args.no_open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止本地網頁伺服器。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
