# lukit-runtime-ocr

[Lukit](https://github.com/taolito/lukit) 独立按需下载的本地离线 OCR Sidecar 推理运行时（Protocol v1 NDJSON + PP-OCRv5 / PP-OCRv4 ONNX）。

## 核心特性

- **与 Lukit 主程序完全解耦**：通过 `lukit-store/runtimes.json` 按需下载至 `~/.lukit/runtimes/ocr-runtime/lukit-runtime-ocr/<version>/`，主安装包保持零重型推理依赖。
- **Protocol v1 NDJSON**：通过 `stdin/stdout` 单行 JSON 通信，读取宿主写入的零拷贝 `RGBA8` 临时帧，支持 `ping` / `info` / `recognize` / `shutdown`。
- **空闲 0 MB 内存**：由 Lukit 宿主空闲看门狗在超时后下发 `shutdown` 指令优雅退出，释放全部 ONNX Runtime 内存。
- **完整 PP-OCRv5 / PP-OCRv4 前后处理**：内置纯 Rust 双线性缩放、DBNet 连通域检测框提取与外扩、阅读顺序排序、可选 180° 方向分类及 CTC Greedy 解码（含时间步逐词边界框插值）。

## 本地构建与测试

```bash
# 1. 运行协议与前后处理单元测试（无需下载 ONNX Runtime 二进制）
cargo test

# 2. 构建带 ONNX Runtime 动态加载支持的正式发布版
cargo build --release --features ort-backend
```

运行时需将官方 `onnxruntime.dll`（Windows）/ `libonnxruntime.so`（Linux）/ `libonnxruntime.dylib`（macOS）放置在 `lukit-ocr-sidecar` 同目录。

## 命令行调用示例

```bash
lukit-ocr-sidecar --model-dir ./pp-ocrv5-zh-en-mobile --protocol-version 1
```

向 `stdin` 发送单行 JSON：

```json
{"id":1,"method":"ping","params":{}}
{"id":2,"method":"recognize","params":{"imagePath":"frame.rgba","pixelFormat":"rgba8","width":640,"height":320,"lang":"auto","returnWordBox":true,"skipCls":true}}
{"id":0,"method":"shutdown","params":{}}
```

## 发布流程

推送 `v*` 标签（如 `git tag v1.0.0 && git push origin v1.0.0`）后，GitHub Actions 将自动编译 Windows x64 `lukit-ocr-sidecar.exe`、打包官方 `onnxruntime.dll` 生成 `lukit-runtime-ocr-1.0.0-windows-x86_64.zip` 与 `SHA256SUMS.txt` 并发布至 GitHub Releases，随后将下载链接与 SHA-256 填入 `taolito/lukit-store/runtimes.json` 即可在 Lukit 设置页一键下载安装。
