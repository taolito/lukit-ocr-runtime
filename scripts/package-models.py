#!/usr/bin/env python3
"""自动从公开可信上游拉取 PP-OCRv5 ONNX 模型与字典并重打包为 Lukit 标准 ocr-model 压缩包。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

USER_AGENT = "lukit-ocr-runtime-packager/1.0"

DEFAULT_MODEL_ID = "pp-ocrv5-zh-en-mobile"
DEFAULT_MODEL_FAMILY = "PP-OCRv5-mobile"
DEFAULT_UPSTREAM_TAG = "v3.4.0"

# 固定版本的公开上游镜像列表（按优先级依次回退）
UPSTREAM_FILES: dict[str, dict[str, Any]] = {
    "det.onnx": {
        "required": True,
        "min_bytes": 100_000,
        "urls": [
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_mobile_det.onnx",
            "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/ch_PP-OCRv5_mobile_det.onnx",
        ],
    },
    "rec.onnx": {
        "required": True,
        "min_bytes": 100_000,
        "urls": [
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile_infer.onnx",
            "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/ch_PP-OCRv5_rec_mobile_infer.onnx",
        ],
    },
    "dict.txt": {
        "required": True,
        "min_bytes": 1_000,
        "urls": [
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/paddle/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile_infer/ppocrv5_dict.txt",
            "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/ppocrv5_dict.txt",
        ],
    },
    "cls.onnx": {
        "required": False,
        "min_bytes": 50_000,
        "urls": [
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_infer.onnx",
        ],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_with_fallback(
    target_path: Path,
    urls: list[str],
    *,
    min_bytes: int,
    timeout: float = 120.0,
) -> str:
    """按顺序尝试镜像 URL，下载完成后验证最小字节数，返回成功命中的 URL。"""
    last_error = "未提供可用 URL"
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    for url in urls:
        print(f"[download] {target_path.name} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            size = tmp_path.stat().st_size
            if size < min_bytes:
                raise ValueError(f"下载文件体积过小（{size} < {min_bytes} bytes）")
            tmp_path.replace(target_path)
            print(f"[ok] {target_path.name} ({size} bytes)")
            return url
        except Exception as exc:  # noqa: BLE001
            last_error = f"{url}: {exc}"
            print(f"[warn] 镜像失败: {last_error}", file=sys.stderr)
            if tmp_path.exists():
                tmp_path.unlink()
    raise RuntimeError(f"无法下载 {target_path.name}，所有镜像均失败：{last_error}")


def validate_dict_file(dict_path: Path) -> int:
    text = dict_path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip() != ""]
    if len(lines) < 100:
        raise ValueError(f"字典文件行数异常过少：{len(lines)}")
    return len(lines)


def build_model_json(
    *,
    model_id: str,
    version: str,
    family: str,
    has_cls: bool,
    sources: dict[str, str],
) -> dict[str, Any]:
    return {
        "id": model_id,
        "version": version,
        "family": family,
        "det": "det.onnx",
        "rec": "rec.onnx",
        "cls": "cls.onnx" if has_cls else "",
        "dict": "dict.txt",
        "recImgHeight": 48,
        "detLimitSideLen": 960,
        "detThresh": 0.3,
        "detBoxThresh": 0.5,
        "detUnclipRatio": 1.6,
        "languages": ["zh-Hans", "zh-Hant", "en"],
        "upstream": {
            "provider": "RapidAI/RapidOCR",
            "tag": DEFAULT_UPSTREAM_TAG,
            "license": "Apache-2.0",
            "sources": sources,
        },
    }


def create_deterministic_zip(source_dir: Path, file_names: list[str], zip_path: Path) -> None:
    """以固定时间戳和有序文件列表生成可复现的根目录扁平 zip 包。"""
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(file_names):
            src = source_dir / name
            info = zipfile.ZipInfo(filename=name, date_time=fixed_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, src.read_bytes())


def package_models(
    *,
    version: str,
    out_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    family: str = DEFAULT_MODEL_FAMILY,
    local_dir: Path | None = None,
    timeout: float = 120.0,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir / "_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    included_files: list[str] = []
    sources: dict[str, str] = {}

    for filename, spec in UPSTREAM_FILES.items():
        dst = stage_dir / filename
        if local_dir is not None:
            candidate = local_dir / filename
            if candidate.is_file():
                dst.write_bytes(candidate.read_bytes())
                included_files.append(filename)
                sources[filename] = f"local:{candidate.name}"
                continue
            if spec["required"]:
                raise FileNotFoundError(f"本地目录缺少必需模型文件：{candidate}")
            continue

        try:
            hit_url = download_with_fallback(
                dst,
                spec["urls"],
                min_bytes=spec["min_bytes"],
                timeout=timeout,
            )
            included_files.append(filename)
            sources[filename] = hit_url
        except RuntimeError as exc:
            if spec["required"]:
                raise
            print(f"[warn] 可选模型 {filename} 下载失败，将跳过：{exc}", file=sys.stderr)

    dict_lines = validate_dict_file(stage_dir / "dict.txt")
    print(f"[ok] dict.txt 校验通过（有效字符行：{dict_lines}）")

    model_meta = build_model_json(
        model_id=model_id,
        version=version,
        family=family,
        has_cls=("cls.onnx" in included_files),
        sources=sources,
    )
    (stage_dir / "model.json").write_text(
        json.dumps(model_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    included_files.append("model.json")

    zip_name = f"{model_id}-{version}.zip"
    zip_path = out_dir / zip_name
    create_deterministic_zip(stage_dir, included_files, zip_path)

    digest = sha256_file(zip_path)
    size = zip_path.stat().st_size
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text(f"{digest}  {zip_name} ({size} bytes)\n", encoding="utf-8")

    print(f"[DONE] 打包完成: {zip_path.name} ({size} bytes)")
    print(f"[SHA256] {digest}")
    return zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="拉取并打包 PP-OCRv5 ONNX 模型包")
    parser.add_argument("--version", default="5.0.0", help="模型包 SemVer 版本号（默认 5.0.0）")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="模型包 ID")
    parser.add_argument("--out-dir", type=Path, default=Path("dist-models"), help="产物输出目录")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="可选：从本地目录读取 det.onnx/rec.onnx/dict.txt 进行离线打包测试",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="单文件下载超时秒数")
    args = parser.parse_args(argv)

    package_models(
        version=args.version.lstrip("v"),
        out_dir=args.out_dir,
        model_id=args.model_id,
        local_dir=args.local_dir,
        timeout=args.timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
