#!/usr/bin/env python3
"""按 models.json 声明式配置自动拉取上游 ONNX 模型与字典，批量打包并输出 models-manifest.json 与 SHA256SUMS.txt。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

USER_AGENT = "lukit-ocr-runtime-packager/2.0"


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
    expected_sha256: str | None = None,
    timeout: float = 180.0,
) -> str:
    """按顺序尝试镜像 URL，下载完成后校验体积与可选上游 SHA-256。"""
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
            if expected_sha256:
                actual = sha256_file(tmp_path)
                if actual.lower() != expected_sha256.lower():
                    raise ValueError(
                        f"上游 SHA-256 不匹配：期望 {expected_sha256}，实际 {actual}"
                    )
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


def create_deterministic_zip(source_dir: Path, file_names: list[str], zip_path: Path) -> None:
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(file_names):
            src = source_dir / name
            info = zipfile.ZipInfo(filename=name, date_time=fixed_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, src.read_bytes())


def package_single_model(
    spec: dict[str, Any],
    *,
    out_dir: Path,
    local_root: Path | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    model_id = str(spec["id"])
    version = str(spec["version"]).lstrip("v")
    family = str(spec["family"])
    preprocess = spec.get("preprocess", {})
    file_specs: dict[str, dict[str, Any]] = spec["files"]

    stage_dir = out_dir / "_stage" / model_id
    stage_dir.mkdir(parents=True, exist_ok=True)

    included_files: list[str] = []
    sources: dict[str, str] = {}

    for filename, fspec in file_specs.items():
        dst = stage_dir / filename
        required = bool(fspec.get("required", True))
        min_bytes = int(fspec.get("minBytes", 1))
        expected_sha = fspec.get("sha256")

        if local_root is not None:
            candidate = local_root / model_id / filename
            if not candidate.is_file():
                candidate = local_root / filename
            if candidate.is_file():
                dst.write_bytes(candidate.read_bytes())
                included_files.append(filename)
                sources[filename] = f"local:{candidate.name}"
                continue
            if required:
                raise FileNotFoundError(f"本地目录缺少必需模型文件：{candidate}")
            continue

        try:
            hit_url = download_with_fallback(
                dst,
                list(fspec.get("urls", [])),
                min_bytes=min_bytes,
                expected_sha256=expected_sha if isinstance(expected_sha, str) else None,
                timeout=timeout,
            )
            included_files.append(filename)
            sources[filename] = hit_url
        except RuntimeError as exc:
            if required:
                raise
            print(f"[warn] [{model_id}] 可选模型 {filename} 下载失败，将跳过：{exc}", file=sys.stderr)

    dict_lines = validate_dict_file(stage_dir / "dict.txt")
    print(f"[ok] [{model_id}] dict.txt 校验通过（有效字符行：{dict_lines}）")

    model_json: dict[str, Any] = {
        "id": model_id,
        "version": version,
        "family": family,
        "det": "det.onnx",
        "rec": "rec.onnx",
        "cls": "cls.onnx" if "cls.onnx" in included_files else "",
        "dict": "dict.txt",
        "recImgHeight": int(preprocess.get("recImgHeight", 48)),
        "detLimitSideLen": int(preprocess.get("detLimitSideLen", 736)),
        "detLimitType": str(preprocess.get("detLimitType", "min")),
        "detMean": list(preprocess.get("detMean", [0.5, 0.5, 0.5])),
        "detStd": list(preprocess.get("detStd", [0.5, 0.5, 0.5])),
        "detThresh": float(preprocess.get("detThresh", 0.3)),
        "detBoxThresh": float(preprocess.get("detBoxThresh", 0.5)),
        "detUnclipRatio": float(preprocess.get("detUnclipRatio", 1.6)),
        "languages": list(spec.get("languages", ["zh-Hans", "zh-Hant", "en"])),
        "upstream": {
            "provider": spec.get("upstreamProvider", "RapidAI/RapidOCR"),
            "tag": spec.get("upstreamTag", ""),
            "license": spec.get("license", "Apache-2.0"),
            "sources": sources,
        },
    }
    (stage_dir / "model.json").write_text(
        json.dumps(model_json, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    included_files.append("model.json")

    zip_name = f"{model_id}-{version}.zip"
    zip_path = out_dir / zip_name
    create_deterministic_zip(stage_dir, included_files, zip_path)

    digest = sha256_file(zip_path)
    size = zip_path.stat().st_size
    print(f"[DONE] [{model_id}] {zip_name} ({size} bytes) sha256={digest}")

    return {
        "id": model_id,
        "category": spec.get("category", "ocr-model"),
        "name": spec["name"],
        "version": version,
        "description": spec.get("description", ""),
        "platforms": [],
        "arches": [],
        "entryBinary": None,
        "meta": {
            "recommended": bool(spec.get("recommended", False)),
            "languages": list(spec.get("languages", [])),
            "modelFamily": family,
            "detModel": "det.onnx",
            "recModel": "rec.onnx",
            "dictFile": "dict.txt",
            "license": spec.get("license", "Apache-2.0"),
        },
        "file": {
            "name": zip_name,
            "sha256": digest,
            "sizeBytes": size,
            "extractZip": True,
        },
    }


def package_all(
    *,
    config_path: Path,
    out_dir: Path,
    only_ids: set[str] | None = None,
    local_root: Path | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    models = cfg.get("models", [])
    if not isinstance(models, list) or not models:
        raise ValueError(f"{config_path} 缺少非空 models 数组")

    selected = [
        m for m in models if not only_ids or str(m.get("id")) in only_ids
    ]
    if not selected:
        raise ValueError(f"未匹配到任何模型 ID：{sorted(only_ids or [])}")

    out_dir.mkdir(parents=True, exist_ok=True)
    packaged: list[dict[str, Any]] = []
    sum_lines: list[str] = []

    for spec in selected:
        entry = package_single_model(
            spec, out_dir=out_dir, local_root=local_root, timeout=timeout
        )
        packaged.append(entry)
        f = entry["file"]
        sum_lines.append(f"{f['sha256']}  {f['name']} ({f['sizeBytes']} bytes)")

    manifest = {
        "schemaVersion": 1,
        "packages": packaged,
    }
    (out_dir / "models-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按 models.json 批量拉取并打包 OCR ONNX 模型")
    parser.add_argument("--config", type=Path, default=Path("models.json"), help="模型声明配置文件路径")
    parser.add_argument("--out-dir", type=Path, default=Path("dist-models"), help="产物输出目录")
    parser.add_argument(
        "--only",
        default="",
        help="可选：仅打包指定模型 ID（逗号分隔，留空则打包全部）",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="可选：从本地目录读取模型文件进行离线打包测试",
    )
    parser.add_argument("--timeout", type=float, default=180.0, help="单文件下载超时秒数")
    args = parser.parse_args(argv)

    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} or None
    package_all(
        config_path=args.config,
        out_dir=args.out_dir,
        only_ids=only_ids,
        local_root=args.local_dir,
        timeout=args.timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
