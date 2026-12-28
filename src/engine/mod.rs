pub mod model_config;
pub mod postprocess;
pub mod preprocess;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::protocol::{OcrLine, OcrRecognizeResult, RecognizeParams};

use self::model_config::{load_char_dict, ModelConfig};

/// 推理执行设备偏好
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionDevice {
    /// Windows 下优先 DirectML GPU，不可用时自动无缝回退 CPU
    Auto,
    /// 优先强制尝试 DirectML GPU，失败时回退 CPU
    DirectMl,
    /// 仅使用 CPU 推理
    Cpu,
}

impl ExecutionDevice {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "dml" | "directml" | "gpu" => Ok(Self::DirectMl),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!("不支持的 --device 参数：{other}（可选 auto | dml | cpu）")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DirectMl => "dml",
            Self::Cpu => "cpu",
        }
    }
}

/// OCR 引擎加载与推理配置
#[derive(Debug, Clone, Copy)]
pub struct EngineOptions {
    pub intra_threads: usize,
    pub device: ExecutionDevice,
    pub rec_batch_size: usize,
    pub det_max_side: u32,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            intra_threads: 4,
            device: ExecutionDevice::Auto,
            rec_batch_size: 8,
            det_max_side: preprocess::DEFAULT_DET_MAX_SIDE_CAP,
        }
    }
}

pub struct OcrEngine {
    model_dir: PathBuf,
    config: ModelConfig,
    dict: Vec<String>,
    options: EngineOptions,
    active_backend: &'static str,
    #[cfg(feature = "ort-backend")]
    env: ort::environment::Environment,
    #[cfg(feature = "ort-backend")]
    det_session: ort::session::Session,
    #[cfg(feature = "ort-backend")]
    rec_session: ort::session::Session,
    #[cfg(feature = "ort-backend")]
    det_uses_dml: bool,
    #[cfg(feature = "ort-backend")]
    rec_uses_dml: bool,
    #[cfg(feature = "ort-backend")]
    cls_path: PathBuf,
    #[cfg(feature = "ort-backend")]
    cls_loaded: bool,
    #[cfg(feature = "ort-backend")]
    cls_session: Option<ort::session::Session>,
}

impl OcrEngine {
    pub fn compiled_backend_name() -> &'static str {
        #[cfg(feature = "ort-backend")]
        {
            if cfg!(target_os = "windows") {
                "onnxruntime-directml-auto"
            } else {
                "onnxruntime-cpu"
            }
        }
        #[cfg(not(feature = "ort-backend"))]
        {
            "skeleton-no-ort"
        }
    }

    pub fn active_backend(&self) -> &'static str {
        self.active_backend
    }

    fn det_uses_dml_flag(&self) -> bool {
        #[cfg(feature = "ort-backend")]
        {
            self.det_uses_dml
        }
        #[cfg(not(feature = "ort-backend"))]
        {
            false
        }
    }

    fn rec_uses_dml_flag(&self) -> bool {
        #[cfg(feature = "ort-backend")]
        {
            self.rec_uses_dml
        }
        #[cfg(not(feature = "ort-backend"))]
        {
            false
        }
    }

    #[cfg(feature = "ort-backend")]
    fn build_cpu_session(
        env: &ort::environment::Environment,
        path: &Path,
        intra_threads: usize,
    ) -> Result<ort::session::Session, String> {
        use ort::session::builder::GraphOptimizationLevel;

        ort::session::Session::builder(env)
            .map_err(|e| format!("创建 ORT SessionBuilder 失败：{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("配置 ORT 图优化级别失败：{e}"))?
            .with_intra_threads(intra_threads.max(1))
            .map_err(|e| format!("配置 ORT intra 线程数失败：{e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("配置 ORT inter 线程数失败：{e}"))?
            .with_memory_pattern(true)
            .map_err(|e| format!("配置 ORT 内存模式失败：{e}"))?
            .commit_from_file(path)
            .map_err(|e| format!("加载 ONNX 模型失败（{}）：{e}", path.display()))
    }

    #[cfg(feature = "ort-backend")]
    fn build_session_with_device(
        env: &ort::environment::Environment,
        path: &Path,
        options: EngineOptions,
        stage_name: &str,
    ) -> Result<(ort::session::Session, bool), String> {
        #[cfg(target_os = "windows")]
        if options.device != ExecutionDevice::Cpu {
            use ort::ep::directml::PerformancePreference;
            use ort::session::builder::GraphOptimizationLevel;

            let dml_ep = ort::ep::DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build()
                .error_on_failure();

            // DirectML EP 官方强制要求关闭 memory pattern 并使用顺序执行（ORT_SEQUENTIAL）
            let dml_attempt: Result<ort::session::Session, ort::Error> = (|| {
                let mut builder = ort::session::Session::builder(env)?;
                builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)?;
                builder = builder.with_parallel_execution(false)?;
                builder = builder.with_memory_pattern(false)?;
                builder = builder.with_execution_providers([dml_ep])?;
                builder.commit_from_file(path)
            })();

            match dml_attempt {
                Ok(sess) => {
                    eprintln!(
                        "[lukit-ocr-sidecar] {stage_name} 已启用 DirectML GPU 加速（{}）",
                        path.file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("model.onnx")
                    );
                    return Ok((sess, true));
                }
                Err(err) => {
                    eprintln!(
                        "[lukit-ocr-sidecar] {stage_name} DirectML 初始化不可用，自动回退 CPU 推理：{err}"
                    );
                }
            }
        }

        #[cfg(not(target_os = "windows"))]
        if options.device == ExecutionDevice::DirectMl {
            eprintln!("[lukit-ocr-sidecar] {stage_name} 非 Windows 平台不支持 DirectML，回退 CPU 推理");
        }

        let cpu_sess = Self::build_cpu_session(env, path, options.intra_threads)?;
        Ok((cpu_sess, false))
    }

    pub fn load(model_dir: &Path, options: EngineOptions) -> Result<Self, String> {
        let load_started = Instant::now();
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

            let (det_session, det_uses_dml) =
                Self::build_session_with_device(&env, &det_path, options, "det")?;
            let (rec_session, rec_uses_dml) =
                Self::build_session_with_device(&env, &rec_path, options, "rec")?;

            // cls.onnx 改为按需懒加载：截图场景默认 skip_cls=true，避免冷启动白白加载方向分类模型
            let cls_path = config.cls_path(model_dir);
            let active_backend = if det_uses_dml || rec_uses_dml {
                "onnxruntime-directml"
            } else {
                "onnxruntime-cpu"
            };

            eprintln!(
                "[lukit-ocr-sidecar] engine loaded in {}ms (backend={}, det_dml={}, rec_dml={}, threads={}, batch={}, det_max_side={})",
                load_started.elapsed().as_millis(),
                active_backend,
                det_uses_dml,
                rec_uses_dml,
                options.intra_threads,
                options.rec_batch_size,
                options.det_max_side
            );

            Ok(Self {
                model_dir: model_dir.to_path_buf(),
                config,
                dict,
                options,
                active_backend,
                env,
                det_session,
                rec_session,
                det_uses_dml,
                rec_uses_dml,
                cls_path,
                cls_loaded: false,
                cls_session: None,
            })
        }

        #[cfg(not(feature = "ort-backend"))]
        {
            let _ = load_started;
            Ok(Self {
                model_dir: model_dir.to_path_buf(),
                config,
                dict,
                options,
                active_backend: "skeleton-no-ort",
            })
        }
    }

    pub fn info(&self) -> serde_json::Value {
        serde_json::json!({
            "protocolVersion": crate::protocol::PROTOCOL_VERSION,
            "engine": "rapidocr",
            "backend": self.active_backend,
            "detUsesDirectML": self.det_uses_dml_flag(),
            "recUsesDirectML": self.rec_uses_dml_flag(),
            "devicePreference": self.options.device.as_str(),
            "recBatchSize": self.options.rec_batch_size,
            "detMaxSide": self.options.det_max_side,
            "threads": self.options.intra_threads,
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
    fn ensure_cls_loaded(&mut self) {
        if self.cls_loaded {
            return;
        }
        self.cls_loaded = true;
        if !self.cls_path.is_file() {
            return;
        }
        // 方向分类模型极小且较少触发，直接在 CPU 上加载避免占用 DirectML 显存与编译开销
        match Self::build_cpu_session(&self.env, &self.cls_path, self.options.intra_threads) {
            Ok(sess) => {
                self.cls_session = Some(sess);
            }
            Err(err) => {
                eprintln!("[lukit-ocr-sidecar] 懒加载 cls 模型失败（已忽略）：{err}");
            }
        }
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

        let total_started = Instant::now();

        // 1. 文本检测（DBNet）
        let det_started = Instant::now();
        let det_in = preprocess::preprocess_det_with_cap(
            rgba,
            width,
            height,
            self.config.det_limit_side_len,
            self.config.det_limit_type,
            self.config.det_mean,
            self.config.det_std,
            self.options.det_max_side,
        );
        let det_tensor = Tensor::from_array((
            [1usize, 3, det_in.height, det_in.width],
            det_in.data,
        ))
        .map_err(|e| format!("构造检测输入张量失败：{e}"))?;

        let boxes = {
            let det_outputs = self
                .det_session
                .run(ort::inputs![det_tensor])
                .map_err(|e| format!("执行文本检测推理失败：{e}"))?;
            let (_, det_out_slice) = det_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("提取检测输出张量失败：{e}"))?;

            postprocess::extract_text_boxes_from_prob_map(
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
            )
        };
        let det_ms = det_started.elapsed().as_millis();

        if boxes.is_empty() {
            eprintln!(
                "[lukit-ocr-sidecar] recognize ok: backend={} boxes=0 det={}ms total={}ms",
                self.active_backend,
                det_ms,
                total_started.elapsed().as_millis()
            );
            return Ok(OcrRecognizeResult {
                text: String::new(),
                language: lang.unwrap_or("zh-en").to_string(),
                text_angle: Some(0.0),
                width,
                height,
                confidence: None,
                lines: Vec::new(),
            });
        }

        // 2. 可选方向分类（仅在 skip_cls == false 时懒加载并执行）
        let cls_started = Instant::now();
        let mut rotate_flags = vec![false; boxes.len()];
        if !skip_cls {
            self.ensure_cls_loaded();
            if let Some(cls_sess) = self.cls_session.as_mut() {
                for (idx, &rect) in boxes.iter().enumerate() {
                    let cls_in = preprocess::preprocess_rec_crop(rgba, width, height, rect, 48, false);
                    if let Ok(cls_tensor) = Tensor::from_array((
                        [1usize, 3, cls_in.height, cls_in.width],
                        cls_in.data,
                    )) {
                        if let Ok(cls_out) = cls_sess.run(ort::inputs![cls_tensor]) {
                            if let Ok((_, scores)) = cls_out[0].try_extract_tensor::<f32>() {
                                if scores.len() >= 2 && scores[1] > 0.9 {
                                    rotate_flags[idx] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let cls_ms = cls_started.elapsed().as_millis();

        // 3. 文本识别（按宽度排序 + mini-batch 打包 + 宽度分桶 + CTC 有效步长解码）
        let rec_started = Instant::now();
        let rec_h = self.config.rec_img_height;
        let mut order: Vec<(usize, usize)> = boxes
            .iter()
            .enumerate()
            .map(|(idx, &rect)| (idx, preprocess::calc_rec_crop_width(rect, width, height, rec_h)))
            .collect();
        order.sort_by_key(|&(_, est_w)| est_w);

        let batch_size = self.options.rec_batch_size.max(1);
        let mut decoded_by_idx: Vec<Option<OcrLine>> = vec![None; boxes.len()];
        let mut batch_count = 0usize;

        for chunk in order.chunks(batch_size) {
            batch_count += 1;
            let batch_items: Vec<(crate::protocol::DisplayRect, bool)> = chunk
                .iter()
                .map(|&(orig_idx, _)| (boxes[orig_idx], rotate_flags[orig_idx]))
                .collect();

            let rec_batch = preprocess::preprocess_rec_batch(
                rgba,
                width,
                height,
                &batch_items,
                rec_h,
                self.rec_uses_dml,
            );
            let rec_tensor = Tensor::from_array((
                [
                    rec_batch.batch_size,
                    3,
                    rec_batch.height,
                    rec_batch.padded_width,
                ],
                rec_batch.data,
            ))
            .map_err(|e| format!("构造批量识别输入张量失败：{e}"))?;

            let rec_outputs = self
                .rec_session
                .run(ort::inputs![rec_tensor])
                .map_err(|e| format!("执行批量文本识别推理失败：{e}"))?;
            let (rec_shape, rec_slice) = rec_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("提取批量识别输出张量失败：{e}"))?;

            if rec_shape.len() < 3 {
                continue;
            }
            let out_batch = rec_shape[0] as usize;
            let time_steps = rec_shape[1] as usize;
            let num_classes = rec_shape[2] as usize;
            let sample_elems = time_steps * num_classes;

            for (b, &(orig_idx, _)) in chunk.iter().enumerate() {
                if b >= out_batch {
                    break;
                }
                let start = b * sample_elems;
                let end = start + sample_elems;
                if end > rec_slice.len() {
                    break;
                }
                let sample_w = rec_batch.sample_widths[b];
                let valid_steps = if rec_batch.padded_width > 0 {
                    (((time_steps as f32) * (sample_w as f32 / rec_batch.padded_width as f32))
                        .ceil() as usize)
                        .clamp(1, time_steps)
                } else {
                    time_steps
                };

                let rect = boxes[orig_idx];
                let decoded = postprocess::decode_ctc_greedy_with_valid_steps(
                    &rec_slice[start..end],
                    time_steps,
                    valid_steps,
                    num_classes,
                    &self.dict,
                    rect,
                    return_word_box,
                );
                if decoded.text.trim().is_empty() {
                    continue;
                }
                decoded_by_idx[orig_idx] = Some(OcrLine {
                    text: decoded.text,
                    bounds: rect,
                    confidence: Some(decoded.confidence),
                    words: decoded.words,
                });
            }
        }
        let rec_ms = rec_started.elapsed().as_millis();

        let mut lines_out = Vec::with_capacity(boxes.len());
        let mut full_lines_text = Vec::with_capacity(boxes.len());
        let mut conf_sum = 0.0f64;

        for line in decoded_by_idx.into_iter().flatten() {
            if let Some(c) = line.confidence {
                conf_sum += c;
            }
            full_lines_text.push(line.text.clone());
            lines_out.push(line);
        }

        let avg_conf = if !lines_out.is_empty() {
            Some(conf_sum / lines_out.len() as f64)
        } else {
            None
        };

        eprintln!(
            "[lukit-ocr-sidecar] recognize ok: backend={} boxes={} batches={} det={}ms cls={}ms rec={}ms total={}ms (det_tensor={}x{})",
            self.active_backend,
            boxes.len(),
            batch_count,
            det_ms,
            cls_ms,
            rec_ms,
            total_started.elapsed().as_millis(),
            det_in.width,
            det_in.height
        );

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
        let _det_in = preprocess::preprocess_det_with_cap(
            rgba,
            width,
            height,
            self.config.det_limit_side_len,
            self.config.det_limit_type,
            self.config.det_mean,
            self.config.det_std,
            self.options.det_max_side,
        );
        let _ = (
            lang,
            &self.dict,
            &OcrLine {
                text: String::new(),
                bounds: crate::protocol::DisplayRect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 0,
                },
                confidence: None,
                words: Vec::new(),
            },
        );
        Err("当前二进制未启用 ort-backend 特性，请使用 `cargo build --release --features ort-backend` 构建正式 ONNX 推理版本".into())
    }
}
