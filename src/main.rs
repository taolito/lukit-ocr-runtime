#![cfg_attr(not(feature = "ort-backend"), allow(dead_code))]

mod engine;
mod protocol;

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use crate::engine::OcrEngine;
use crate::protocol::{RecognizeParams, SidecarRequest, SidecarResponse, PROTOCOL_VERSION};

struct CliArgs {
    model_dir: PathBuf,
    protocol_version: u32,
    threads: usize,
}

fn parse_cli_args() -> Result<CliArgs, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut protocol_version: u32 = PROTOCOL_VERSION;
    let mut threads: usize = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2);

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--model-dir 缺少目录路径参数".to_string())?;
                model_dir = Some(PathBuf::from(val));
            }
            "--protocol-version" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--protocol-version 缺少版本号参数".to_string())?;
                protocol_version = val
                    .parse::<u32>()
                    .map_err(|_| format!("无效的 --protocol-version 参数：{val}"))?;
            }
            "--threads" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--threads 缺少线程数参数".to_string())?;
                threads = val
                    .parse::<usize>()
                    .map_err(|_| format!("无效的 --threads 参数：{val}"))?
                    .clamp(1, 32);
            }
            "--version" | "-V" => {
                println!(
                    "lukit-ocr-sidecar {} (protocol v{}, backend: {})",
                    env!("CARGO_PKG_VERSION"),
                    PROTOCOL_VERSION,
                    OcrEngine::backend_name()
                );
                std::process::exit(0);
            }
            other => {
                return Err(format!("未知命令行参数：{other}"));
            }
        }
    }

    if protocol_version != PROTOCOL_VERSION {
        return Err(format!(
            "不支持的协议版本：{protocol_version}（当前仅支持 v{PROTOCOL_VERSION}）"
        ));
    }

    let model_dir = model_dir.ok_or_else(|| "必须提供 --model-dir <PATH> 参数".to_string())?;
    Ok(CliArgs {
        model_dir,
        protocol_version,
        threads,
    })
}

fn write_response<W: Write>(out: &mut W, resp: &SidecarResponse) -> io::Result<()> {
    let line = serde_json::to_string(resp).map_err(io::Error::other)?;
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

fn main() -> ExitCode {
    let cli = match parse_cli_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("[lukit-ocr-sidecar] 启动参数错误：{err}");
            return ExitCode::from(2);
        }
    };

    let mut engine = match OcrEngine::load(&cli.model_dir, cli.threads) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("[lukit-ocr-sidecar] 初始化 OCR 引擎失败：{err}");
            return ExitCode::from(3);
        }
    };

    eprintln!(
        "[lukit-ocr-sidecar] ready (protocol v{}, backend={}, threads={})",
        cli.protocol_version,
        OcrEngine::backend_name(),
        cli.threads
    );

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for raw_line in stdin.lock().lines() {
        let line = match raw_line {
            Ok(l) => l,
            Err(err) => {
                eprintln!("[lukit-ocr-sidecar] stdin 读取异常：{err}");
                break;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: SidecarRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let _ = write_response(
                    &mut out,
                    &SidecarResponse::err(0, format!("无效的 NDJSON 请求：{err}")),
                );
                continue;
            }
        };

        match req.method.as_str() {
            "shutdown" => {
                eprintln!("[lukit-ocr-sidecar] received shutdown, exiting cleanly");
                break;
            }
            "ping" | "info" => {
                let _ = write_response(&mut out, &SidecarResponse::ok(req.id, engine.info()));
            }
            "recognize" => {
                let resp = match serde_json::from_value::<RecognizeParams>(req.params) {
                    Ok(params) => match engine.recognize(&params) {
                        Ok(res) => match serde_json::to_value(res) {
                            Ok(val) => SidecarResponse::ok(req.id, val),
                            Err(e) => SidecarResponse::err(req.id, format!("序列化结果失败：{e}")),
                        },
                        Err(e) => SidecarResponse::err(req.id, e),
                    },
                    Err(e) => SidecarResponse::err(req.id, format!("解析 recognize 参数失败：{e}")),
                };
                if let Err(err) = write_response(&mut out, &resp) {
                    eprintln!("[lukit-ocr-sidecar] 写出响应失败：{err}");
                    break;
                }
            }
            other => {
                let _ = write_response(
                    &mut out,
                    &SidecarResponse::err(req.id, format!("未知方法：{other}")),
                );
            }
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::engine::{postprocess, preprocess};
    use super::protocol::DisplayRect;

    #[test]
    fn test_preprocess_det_aligns_to_32() {
        let rgba = vec![128u8; 100 * 50 * 4];
        let t = preprocess::preprocess_det(&rgba, 100, 50, 960, crate::engine::model_config::DetLimitType::Max, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
        assert_eq!(t.width % 32, 0);
        assert_eq!(t.height % 32, 0);
        assert_eq!(t.data.len(), 3 * t.width * t.height);
    }

    #[test]
    fn test_dbnet_box_extraction_and_reading_order() {
        let map_w = 64usize;
        let map_h = 64usize;
        let mut prob = vec![0.0f32; map_w * map_h];
        // 绘制两行高置信度文本块：第 2 行在下方，第 1 行在上方
        for y in 40..48 {
            for x in 10..40 {
                prob[y * map_w + x] = 0.92;
            }
        }
        for y in 10..18 {
            for x in 12..36 {
                prob[y * map_w + x] = 0.88;
            }
        }

        let boxes = postprocess::extract_text_boxes_from_prob_map(
            &prob, map_w, map_h, 128, 128, 0.5, 0.5, 0.3, 0.5, 1.5,
        );
        assert_eq!(boxes.len(), 2);
        // 阅读顺序：上方文本行在前
        assert!(boxes[0].y < boxes[1].y);
    }

    #[test]
    fn test_ctc_greedy_decode_and_word_boxes() {
        let dict = vec![
            "".to_string(),
            "L".to_string(),
            "u".to_string(),
            "k".to_string(),
            "i".to_string(),
            "t".to_string(),
        ];
        let num_classes = dict.len();
        // 时间步序列: [L, L, blank, u, k, i, t] -> "Lukit"
        let seq = [1usize, 1, 0, 2, 3, 4, 5];
        let mut probs = vec![0.01f32; seq.len() * num_classes];
        for (t, &cls) in seq.iter().enumerate() {
            probs[t * num_classes + cls] = 0.96;
        }
        let line_rect = DisplayRect {
            x: 10,
            y: 20,
            width: 140,
            height: 24,
        };
        let decoded = postprocess::decode_ctc_greedy(
            &probs,
            seq.len(),
            num_classes,
            &dict,
            line_rect,
            true,
        );
        assert_eq!(decoded.text, "Lukit");
        assert!(decoded.confidence > 0.95);
        assert_eq!(decoded.words.len(), 5);
        assert_eq!(decoded.words[0].text, "L");
        assert_eq!(decoded.words[4].text, "t");
        assert!(decoded.words[0].bounds.x < decoded.words[4].bounds.x);
    }
}
