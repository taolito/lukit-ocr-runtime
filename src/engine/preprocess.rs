use crate::engine::model_config::DetLimitType;
use crate::protocol::DisplayRect;

/// 准备好的 NCHW 浮点张量（batch = 1, channels = 3）
#[derive(Debug, Clone)]
pub struct Tensor3Chw {
    pub width: usize,
    pub height: usize,
    /// 按 [3, height, width] 扁平化排列的 RGB/BGR 归一化浮点数据
    pub data: Vec<f32>,
    /// 原始图到缩放后张量的缩放比例 (scale_x = resized_w / orig_w)
    pub scale_x: f32,
    pub scale_y: f32,
}

/// 双线性插值采样 RGBA8 像素并输出归一化 RGB f32 ([0.0, 1.0])
#[inline]
fn sample_rgba_bilinear(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    fx: f32,
    fy: f32,
) -> [f32; 3] {
    let x0 = (fx.floor() as isize).clamp(0, (src_w - 1) as isize) as usize;
    let y0 = (fy.floor() as isize).clamp(0, (src_h - 1) as isize) as usize;
    let x1 = (x0 + 1).min(src_w - 1);
    let y1 = (y0 + 1).min(src_h - 1);
    let dx = (fx - x0 as f32).clamp(0.0, 1.0);
    let dy = (fy - y0 as f32).clamp(0.0, 1.0);

    let w00 = (1.0 - dx) * (1.0 - dy);
    let w10 = dx * (1.0 - dy);
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    let i00 = (y0 * src_w + x0) * 4;
    let i10 = (y0 * src_w + x1) * 4;
    let i01 = (y1 * src_w + x0) * 4;
    let i11 = (y1 * src_w + x1) * 4;

    let r = (rgba[i00] as f32 * w00
        + rgba[i10] as f32 * w10
        + rgba[i01] as f32 * w01
        + rgba[i11] as f32 * w11)
        / 255.0;
    let g = (rgba[i00 + 1] as f32 * w00
        + rgba[i10 + 1] as f32 * w10
        + rgba[i01 + 1] as f32 * w01
        + rgba[i11 + 1] as f32 * w11)
        / 255.0;
    let b = (rgba[i00 + 2] as f32 * w00
        + rgba[i10 + 2] as f32 * w10
        + rgba[i01 + 2] as f32 * w01
        + rgba[i11 + 2] as f32 * w11)
        / 255.0;

    [r, g, b]
}

/// DBNet 文本检测预处理：
/// 1. 按 `limit_type` 执行缩放：
///    - `DetLimitType::Max`（PP-OCRv4/v5）：最长边不超过 `limit_side_len`（默认 960）
///    - `DetLimitType::Min`（PP-OCRv6）：短边不小于 `limit_side_len`（默认 736，且长边上限 4096 防 OOM）
/// 2. 宽高对齐至 32 的倍数（最小 32）
/// 3. 按模型声明的 `mean` / `std`（RGB 顺序）归一化并输出 BGR CHW
pub fn preprocess_det(
    rgba: &[u8],
    width: u32,
    height: u32,
    limit_side_len: u32,
    limit_type: DetLimitType,
    mean_rgb: [f32; 3],
    std_rgb: [f32; 3],
) -> Tensor3Chw {
    let orig_w = width as usize;
    let orig_h = height as usize;
    let limit = limit_side_len.max(32) as f32;

    let mut ratio = match limit_type {
        DetLimitType::Max => {
            let max_side = orig_w.max(orig_h) as f32;
            if max_side > limit {
                limit / max_side
            } else {
                1.0
            }
        }
        DetLimitType::Min => {
            let min_side = orig_w.min(orig_h) as f32;
            if min_side < limit {
                limit / min_side
            } else {
                1.0
            }
        }
    };

    // 防止极端长条截图在 Min 模式下放大导致内存激增
    const MAX_DIM_CAP: f32 = 4096.0;
    let projected_max = (orig_w.max(orig_h) as f32) * ratio;
    if projected_max > MAX_DIM_CAP {
        ratio = MAX_DIM_CAP / (orig_w.max(orig_h) as f32);
    }

    let mut dst_w = ((orig_w as f32 * ratio).round() as usize).max(32);
    let mut dst_h = ((orig_h as f32 * ratio).round() as usize).max(32);
    dst_w = ((dst_w + 15) / 32 * 32).max(32);
    dst_h = ((dst_h + 15) / 32 * 32).max(32);

    let plane = dst_w * dst_h;
    let mut data = vec![0.0f32; 3 * plane];

    let [mean_r, mean_g, mean_b] = mean_rgb;
    let [std_r, std_g, std_b] = std_rgb;

    let inv_scale_x = orig_w as f32 / dst_w as f32;
    let inv_scale_y = orig_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = (y as f32 + 0.5) * inv_scale_y - 0.5;
        let row_offset = y * dst_w;
        for x in 0..dst_w {
            let fx = (x as f32 + 0.5) * inv_scale_x - 0.5;
            let [r, g, b] = sample_rgba_bilinear(rgba, orig_w, orig_h, fx, fy);
            let idx = row_offset + x;
            data[idx] = (b - mean_b) / std_b;
            data[plane + idx] = (g - mean_g) / std_g;
            data[2 * plane + idx] = (r - mean_r) / std_r;
        }
    }

    Tensor3Chw {
        width: dst_w,
        height: dst_h,
        data,
        scale_x: dst_w as f32 / orig_w as f32,
        scale_y: dst_h as f32 / orig_h as f32,
    }
}

/// PP-OCRv4/v5/v6 文本行识别预处理：
/// 裁剪检测框区域并按比例缩放高度至 `target_height`（默认 48），像素归一化至 [-1, 1]（BGR CHW）
pub fn preprocess_rec_crop(
    rgba: &[u8],
    img_w: u32,
    img_h: u32,
    crop: DisplayRect,
    target_height: u32,
    rotate_180: bool,
) -> Tensor3Chw {
    let src_w = img_w as usize;
    let src_h = img_h as usize;
    let cx = crop.x.max(0) as usize;
    let cy = crop.y.max(0) as usize;
    let cw = (crop.width as usize).min(src_w.saturating_sub(cx)).max(1);
    let ch = (crop.height as usize).min(src_h.saturating_sub(cy)).max(1);

    let dst_h = target_height.max(16) as usize;
    let aspect = cw as f32 / ch as f32;
    let dst_w = ((dst_h as f32 * aspect).ceil() as usize).clamp(8, 2048);

    let plane = dst_w * dst_h;
    let mut data = vec![0.0f32; 3 * plane];

    for y in 0..dst_h {
        let local_y = if rotate_180 { dst_h - 1 - y } else { y };
        let fy = cy as f32 + ((local_y as f32 + 0.5) * (ch as f32 / dst_h as f32) - 0.5);
        let row_offset = y * dst_w;
        for x in 0..dst_w {
            let local_x = if rotate_180 { dst_w - 1 - x } else { x };
            let fx = cx as f32 + ((local_x as f32 + 0.5) * (cw as f32 / dst_w as f32) - 0.5);
            let [r, g, b] = sample_rgba_bilinear(rgba, src_w, src_h, fx, fy);
            let idx = row_offset + x;
            data[idx] = (b - 0.5) / 0.5;
            data[plane + idx] = (g - 0.5) / 0.5;
            data[2 * plane + idx] = (r - 0.5) / 0.5;
        }
    }

    Tensor3Chw {
        width: dst_w,
        height: dst_h,
        data,
        scale_x: dst_w as f32 / cw as f32,
        scale_y: dst_h as f32 / ch as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_min_mode_upscales_short_side_to_736() {
        let rgba = vec![128u8; 400 * 200 * 4];
        let tensor = preprocess_det(
            &rgba,
            400,
            200,
            736,
            DetLimitType::Min,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        );
        assert_eq!(tensor.height, 736);
        assert_eq!(tensor.width, 1472);
        assert_eq!(tensor.height % 32, 0);
        assert_eq!(tensor.width % 32, 0);
    }

    #[test]
    fn det_max_mode_downscales_long_side_to_960() {
        let rgba = vec![128u8; 1920 * 1080 * 4];
        let tensor = preprocess_det(
            &rgba,
            1920,
            1080,
            960,
            DetLimitType::Max,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        );
        assert_eq!(tensor.width, 960);
        assert_eq!(tensor.height, 544);
    }
}
