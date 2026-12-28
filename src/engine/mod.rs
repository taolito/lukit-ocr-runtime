pub mod model_config;
pub mod postprocess;
pub mod preprocess;

use std::fs;
use std::path::{Path, PathBuf};

use crate::protocol::{OcrLine, OcrRecognizeResult, RecognizeParams};

use self::model_config::{load_char_dict, ModelConfig};

pub struct OcrEngine {
    model_dir: PathBuf,
    config: ModelConfig,
    dict: Vec<String>,
    #[cfg(feature = "ort-backend")]
    _env: ort::environment::Environment,
    #[cfg(feature = "ort-backend")]
    det_session: ort::session::Session,
    #[cfg(feature = "ort-backend")]
    rec_session: ort::session::Session,
    #[cfg(feature = "ort-backend")]
    cls_session: Option<ort::session::Session>,
}

impl OcrEngine {
    pub fn backend_name() -> &'static str {
        #[cfg(feature = "ort-backend")]
        {
            "onnxruntime-cpu"
        }
        #[cfg(not(feature = "ort-backend"))]
        {
            "skeleton-no-ort"
        }
    }

    pub fn load(model_dir: &Path, intra_threads: usize) -> Result<Self, String> {
        let config = ModelConfig::load_from_dir(model_dir)?;
        let dict_path = config.dict_path(model_dir);
        let dict = if dict_path.is_file() {
            load_char_dict(&dict_path)?
        } else {
            #[cfg(feature = "ort-backend")]
            {
                return Err(format!("模型目录缺少字典文件：{}", dict_path.display()));
            }
            #[cfg(not(feature = "ort-backend"))]
            {
                vec![String::new(), " ".to_string()]
            }
        };

        #[cfg(feature = "ort-backend")]
        {
            let det_path = config.det_path(model_dir);
            let rec_path = config.rec_path(model_dir);
            if !det_path.is_file() {
                return Err(format!("缺少检测模型：{}", det_path.display()));
            }
            if !rec_path.is_file() {
                return Err(format!("缺少识别模型：{}", rec_path.display()));
            }

            // 优先从当前可执行文件同目录加载 onnxruntime.dll / libonnxruntime.so
            let lib_name = if cfg!(target_os = "windows") {
                "onnxruntime.dll"
            } else if cfg!(target_os = "macos") {
                "libonnxruntime.dylib"
            } else {
                "libonnxruntime.so"
            };
            let local_lib = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join(lib_name)))
                .filter(|p| p.is_file());

            let env = if let Some(lib_path) = local_lib {
                ort::init_from(&lib_path)
                    .map_err(|e| format!("加载动态库失败（{}）：{e}", lib_path.display()))?
                    .with_name("lukit-ocr-sidecar")
                    .build()
                    .map_err(|e| format!("初始化 ORT Environment 失败：{e}"))?
            } else {
                ort::init_from(lib_name)
                    .map_err(|e| format!("加载系统 {lib_name} 失败：{e}"))?
                    .with_name("lukit-ocr-sidecar")
                    .build()
                    .map_err(|e| format!("初始化 ORT Environment 失败：{e}"))?
            };

            let build_session = |path: &Path| -> Result<ort::session::Session, String> {
                ort::session::Session::builder(&env)
                    .map_err(|e| format!("创建 ORT SessionBuilder 失败：{e}"))?
                    .with_intra_threads(intra_threads.max(1))
                    .map_err(|e| format!("配置 ORT 线程数失败：{e}"))?
                    .commit_from_file(path)
                    .map_err(|e| format!("加载 ONNX 模型失败（{}）：{e}", path.display()))
            };

            let det_session = build_session(&det_path)?;
            let rec_session = build_session(&rec_path)?;
            let cls_path = config.cls_path(model_dir);
            let cls_session = if cls_path.is_file() {
                Some(build_session(&cls_path)?)
            } else {
                None
            };

            Ok(Self {
                model_dir: model_dir.to_path_buf(),
                config,
                dict,
                _env: env,
                det_session,
                rec_session,
                cls_session,
            })
        }

        #[cfg(not(feature = "ort-backend"))]
        {
            let _ = intra_threads;
            Ok(Self {
                model_dir: model_dir.to_path_buf(),
                config,
                dict,
            })
        }
    }

    pub fn info(&self) -> serde_json::Value {
        serde_json::json!({
            "protocolVersion": crate::protocol::PROTOCOL_VERSION,
            "engine": "rapidocr",
            "backend": Self::backend_name(),
            "modelId": self.config.id,
            "modelVersion": self.config.version,
            "modelFamily": self.config.family,
            "modelDir": self.model_dir.to_string_lossy().to_string(),
            "dictSize": self.dict.len(),
        })
    }

    pub fn recognize(&mut self, params: &RecognizeParams) -> Result<OcrRecognizeResult, String> {
        if !params.pixel_format.eq_ignore_ascii_case("rgba8") {
            return Err(format!("暂不支持的像素格式：{}", params.pixel_format));
        }
        if params.width == 0 || params.height == 0 {
            return Err("图片尺寸无效（width/height 不能为 0）".into());
        }
        let expected_bytes = (params.width as usize)
            .checked_mul(params.height as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "图片尺寸溢出".to_string())?;

        let rgba = fs::read(&params.image_path)
            .map_err(|e| format!("读取 RGBA 临时帧失败（{}）：{e}", params.image_path))?;
        if rgba.len() < expected_bytes {
            return Err(format!(
                "RGBA 数据长度不足：期望 {} 字节，实际 {} 字节",
                expected_bytes,
                rgba.len()
            ));
        }

        self.recognize_rgba_bytes(
            &rgba[..expected_bytes],
            params.width,
            params.height,
            params.lang.as_deref(),
            params.return_word_box,
            params.skip_cls,
        )
    }

    #[cfg(feature = "ort-backend")]
    fn recognize_rgba_bytes(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        lang: Option<&str>,
        return_word_box: bool,
        skip_cls: bool,
    ) -> Result<OcrRecognizeResult, String> {
        use ort::value::Tensor;

        // 1. 文本检测（DBNet）
        let det_in = preprocess::preprocess_det(
            rgba,
            width,
            height,
            self.config.det_limit_side_len,
            self.config.det_limit_type,
            self.config.det_mean,
            self.config.det_std,
        );
        let det_tensor = Tensor::from_array((
            [1usize, 3, det_in.height, det_in.width],
            det_in.data,
        ))
        .map_err(|e| format!("构造检测输入张量失败：{e}"))?;

        let det_outputs = self
            .det_session
            .run(ort::inputs![det_tensor])
            .map_err(|e| format!("执行文本检测推理失败：{e}"))?;
        let (_, det_out_slice) = det_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("提取检测输出张量失败：{e}"))?;

        let boxes = postprocess::extract_text_boxes_from_prob_map(
            det_out_slice,
            det_in.width,
            det_in.height,
            width,
            height,
            det_in.scale_x,
            det_in.scale_y,
            self.config.det_thresh,
            self.config.det_box_thresh,
            self.config.det_unclip_ratio,
        );

        let mut lines_out = Vec::with_capacity(boxes.len());
        let mut full_lines_text = Vec::with_capacity(boxes.len());
        let mut conf_sum = 0.0f64;

        // 2. 逐行可选方向分类 + 文本识别（CRNN / SVTR-LCNet CTC）
        for rect in boxes {
            let mut rotate_180 = false;
            if !skip_cls {
                if let Some(cls_sess) = self.cls_session.as_mut() {
                    let cls_in = preprocess::preprocess_rec_crop(rgba, width, height, rect, 48, false);
                    if let Ok(cls_tensor) = Tensor::from_array((
                        [1usize, 3, cls_in.height, cls_in.width],
                        cls_in.data,
                    )) {
                        if let Ok(cls_out) = cls_sess.run(ort::inputs![cls_tensor]) {
                            if let Ok((_, scores)) = cls_out[0].try_extract_tensor::<f32>() {
                                if scores.len() >= 2 && scores[1] > 0.9 {
                                    rotate_180 = true;
                                }
                            }
                        }
                    }
                }
            }

            let rec_in = preprocess::preprocess_rec_crop(
                rgba,
                width,
                height,
                rect,
                self.config.rec_img_height,
                rotate_180,
            );
            let rec_tensor = Tensor::from_array((
                [1usize, 3, rec_in.height, rec_in.width],
                rec_in.data,
            ))
            .map_err(|e| format!("构造识别输入张量失败：{e}"))?;

            let rec_outputs = self
                .rec_session
                .run(ort::inputs![rec_tensor])
                .map_err(|e| format!("执行文本识别推理失败：{e}"))?;
            let (rec_shape, rec_slice) = rec_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("提取识别输出张量失败：{e}"))?;

            if rec_shape.len() < 3 {
                continue;
            }
            let time_steps = rec_shape[1] as usize;
            let num_classes = rec_shape[2] as usize;

            let decoded = postprocess::decode_ctc_greedy(
                rec_slice,
                time_steps,
                num_classes,
                &self.dict,
                rect,
                return_word_box,
            );
            if decoded.text.trim().is_empty() {
                continue;
            }
            conf_sum += decoded.confidence;
            full_lines_text.push(decoded.text.clone());
            lines_out.push(OcrLine {
                text: decoded.text,
                bounds: rect,
                confidence: Some(decoded.confidence),
                words: decoded.words,
            });
        }

        let avg_conf = if !lines_out.is_empty() {
            Some(conf_sum / lines_out.len() as f64)
        } else {
            None
        };

        Ok(OcrRecognizeResult {
            text: full_lines_text.join("\n"),
            language: lang.unwrap_or("zh-en").to_string(),
            text_angle: Some(0.0),
            width,
            height,
            confidence: avg_conf,
            lines: lines_out,
        })
    }

    #[cfg(not(feature = "ort-backend"))]
    fn recognize_rgba_bytes(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        lang: Option<&str>,
        _return_word_box: bool,
        _skip_cls: bool,
    ) -> Result<OcrRecognizeResult, String> {
        // 骨架模式仍验证预处理流水线可执行，再明确提示需启用 --features ort-backend 构建正式推理二进制
        let _det_in = preprocess::preprocess_det(
            rgba,
            width,
            height,
            self.config.det_limit_side_len,
            self.config.det_limit_type,
            self.config.det_mean,
            self.config.det_std,
        );
        let _ = (lang, &self.dict, &OcrLine {
            text: String::new(),
            bounds: crate::protocol::DisplayRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            confidence: None,
            words: Vec::new(),
        });
        Err("当前二进制未启用 ort-backend 特性，请使用 `cargo build --release --features ort-backend` 构建正式 ONNX 推理版本".into())
    }
}
