use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DetLimitType {
    /// 长边不超过 detLimitSideLen（PP-OCRv4 / PP-OCRv5 默认）
    Max,
    /// 短边不小于 detLimitSideLen（PP-OCRv6 默认 736）
    Min,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelConfig {
    #[serde(default = "default_model_id")]
    pub id: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default = "default_family")]
    pub family: String,
    #[serde(default = "default_det")]
    pub det: String,
    #[serde(default = "default_rec")]
    pub rec: String,
    #[serde(default = "default_cls")]
    pub cls: String,
    #[serde(default = "default_dict")]
    pub dict: String,
    #[serde(default = "default_rec_img_height")]
    pub rec_img_height: u32,
    #[serde(default = "default_det_limit_side_len")]
    pub det_limit_side_len: u32,
    #[serde(default = "default_det_limit_type")]
    pub det_limit_type: DetLimitType,
    #[serde(default = "default_det_mean")]
    pub det_mean: [f32; 3],
    #[serde(default = "default_det_std")]
    pub det_std: [f32; 3],
    #[serde(default = "default_det_thresh")]
    pub det_thresh: f32,
    #[serde(default = "default_det_box_thresh")]
    pub det_box_thresh: f32,
    #[serde(default = "default_det_unclip_ratio")]
    pub det_unclip_ratio: f32,
    #[serde(default = "default_languages")]
    pub languages: Vec<String>,
}

fn default_model_id() -> String {
    "pp-ocrv6-small".to_string()
}
fn default_version() -> String {
    "6.0.0".to_string()
}
fn default_family() -> String {
    "PP-OCRv6-small".to_string()
}
fn default_det() -> String {
    "det.onnx".to_string()
}
fn default_rec() -> String {
    "rec.onnx".to_string()
}
fn default_cls() -> String {
    "cls.onnx".to_string()
}
fn default_dict() -> String {
    "dict.txt".to_string()
}
fn default_rec_img_height() -> u32 {
    48
}
fn default_det_limit_side_len() -> u32 {
    960
}
fn default_det_limit_type() -> DetLimitType {
    DetLimitType::Max
}
fn default_det_mean() -> [f32; 3] {
    [0.485, 0.456, 0.406]
}
fn default_det_std() -> [f32; 3] {
    [0.229, 0.224, 0.225]
}
fn default_det_thresh() -> f32 {
    0.3
}
fn default_det_box_thresh() -> f32 {
    0.5
}
fn default_det_unclip_ratio() -> f32 {
    1.6
}
fn default_languages() -> Vec<String> {
    vec!["zh-Hans".into(), "zh-Hant".into(), "en".into()]
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            id: default_model_id(),
            version: default_version(),
            family: default_family(),
            det: default_det(),
            rec: default_rec(),
            cls: default_cls(),
            dict: default_dict(),
            rec_img_height: default_rec_img_height(),
            det_limit_side_len: default_det_limit_side_len(),
            det_limit_type: default_det_limit_type(),
            det_mean: default_det_mean(),
            det_std: default_det_std(),
            det_thresh: default_det_thresh(),
            det_box_thresh: default_det_box_thresh(),
            det_unclip_ratio: default_det_unclip_ratio(),
            languages: default_languages(),
        }
    }
}

impl ModelConfig {
    /// 从模型目录加载 model.json（若不存在则回退标准默认文件名 det.onnx / rec.onnx / dict.txt）
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("model.json");
        if cfg_path.is_file() {
            let raw = fs::read_to_string(&cfg_path)
                .map_err(|e| format!("读取 model.json 失败：{e}"))?;
            serde_json::from_str::<ModelConfig>(&raw)
                .map_err(|e| format!("解析 model.json 失败：{e}"))
        } else {
            Ok(Self::default())
        }
    }

    pub fn det_path(&self, model_dir: &Path) -> PathBuf {
        model_dir.join(&self.det)
    }

    pub fn rec_path(&self, model_dir: &Path) -> PathBuf {
        model_dir.join(&self.rec)
    }

    pub fn cls_path(&self, model_dir: &Path) -> PathBuf {
        model_dir.join(&self.cls)
    }

    pub fn dict_path(&self, model_dir: &Path) -> PathBuf {
        model_dir.join(&self.dict)
    }
}

/// 加载 PP-OCR 识别字典（index 0 保留给 CTC blank，1..=N 为字典逐行字符，末尾追加空格）
pub fn load_char_dict(dict_path: &Path) -> Result<Vec<String>, String> {
    let raw = fs::read_to_string(dict_path)
        .map_err(|e| format!("读取识别字典失败（{}）：{e}", dict_path.display()))?;
    let mut dict = Vec::with_capacity(7000);
    dict.push(String::new()); // index 0 = CTC blank
    for line in raw.lines() {
        let ch = line.trim_end_matches('\r');
        dict.push(ch.to_string());
    }
    dict.push(" ".to_string());
    Ok(dict)
}
