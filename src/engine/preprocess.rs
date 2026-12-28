use crate::engine::model_config::DetLimitType;
use crate::protocol::DisplayRect;

/// 桌面截图检测默认长边上限（避免 2K/4K 截图在 Min 模式下按原分辨率跑 DBNet）
pub const DEFAULT_DET_MAX_SIDE_CAP: u32 = 1536;

/// Min 模式下允许的最大放大倍率（避免单行小截图被放大 5~6 倍导致耗时暴涨）
pub const MAX_DET_UPSCALE_RATIO: f32 = 2.0;

/// 准备好的 NCHW 浮点张量（batch = 1, channels = 3）
#[derive(Debug, Clone)]
pub struct Tensor3Chw {
    pub width: usize,
    pub height: usize,
    /// 按 [3, height, width] 扁平化排列的 BGR 归一化浮点数据
    pub data: Vec<f32>,
    /// 原始图到缩放后张量的缩放比例 (scale_x = resized_w / orig_w)
    pub scale_x: f32,
    pub scale_y: f32,
}

/// 识别阶段批量张量（NCHW：[batch_size, 3, height, padded_width]）
#[derive(Debug, Clone)]
pub struct RecBatchTensor {
    pub batch_size: usize,
    pub height: usize,
    pub padded_width: usize,
    /// 每个样本未 padding 前的有效宽度（用于 CTC 有效时间步截断与字框坐标映射）
    pub sample_widths: Vec<usize>,
    /// 按 [batch_size, 3, height, padded_width] 扁平化排列，右侧零填充（对应 [-1, 1] 空间中的中性灰）
    pub data: Vec<f32>,
}

/// X 轴预计算双线性采样查找表条目
#[derive(Debug, Clone, Copy)]
struct BilinearXEntry {
    x0_off: usize,
    x1_off: usize,
    w0: f32,
    w1: f32,
}

/// 将识别宽度向上分桶，减少 DirectML 动态形状重编译开销并提升 CPU SIMD 内存对齐
pub fn bucket_rec_width(width: usize, for_directml: bool) -> usize {
    let w = width.clamp(8, 2048);
    if for_directml {
        const BUCKETS: &[usize] = &[
            64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1280, 1536, 2048,
        ];
        for &b in BUCKETS {
            if w <= b {
                return b;
            }
        }
        2048
    } else {
        // CPU 侧按 32 像素对齐即可，padding 浪费极小且利于向量化
        ((w + 31) / 32 * 32).min(2048)
    }
}

/// 计算单个文本行裁切图按目标高度缩放后的自然宽度
pub fn calc_rec_crop_width(
    crop: DisplayRect,
    img_w: u32,
    img_h: u32,
    target_height: u32,
) -> usize {
    let src_w = img_w as usize;
    let src_h = img_h as usize;
    let cx = crop.x.max(0) as usize;
    let cy = crop.y.max(0) as usize;
    let cw = (crop.width as usize).min(src_w.saturating_sub(cx)).max(1);
    let ch = (crop.height as usize).min(src_h.saturating_sub(cy)).max(1);
    let dst_h = target_height.max(16) as usize;
    let aspect = cw as f32 / ch as f32;
    ((dst_h as f32 * aspect).ceil() as usize).clamp(8, 2048)
}

/// DBNet 文本检测预处理（默认长边上限 `DEFAULT_DET_MAX_SIDE_CAP`）
pub fn preprocess_det(
    rgba: &[u8],
    width: u32,
    height: u32,
    limit_side_len: u32,
    limit_type: DetLimitType,
    mean_rgb: [f32; 3],
    std_rgb: [f32; 3],
) -> Tensor3Chw {
    preprocess_det_with_cap(
        rgba,
        width,
        height,
        limit_side_len,
        limit_type,
        mean_rgb,
        std_rgb,
        DEFAULT_DET_MAX_SIDE_CAP,
    )
}

/// DBNet 文本检测预处理（可指定长边上限 `max_side_cap`）：
/// 1. 按 `limit_type` 执行缩放：
///    - `DetLimitType::Max`（PP-OCRv4/v5）：最长边不超过 `limit_side_len`（默认 960）
///    - `DetLimitType::Min`（PP-OCRv6）：短边不小于 `limit_side_len`（默认 736，受 `MAX_DET_UPSCALE_RATIO` 与 `max_side_cap` 保护）
/// 2. 宽高对齐至 32 的倍数（最小 32）
/// 3. 预计算 X 轴双线性权重并将归一化融合为乘加，按 BGR CHW 输出
pub fn preprocess_det_with_cap(
    rgba: &[u8],
    width: u32,
    height: u32,
    limit_side_len: u32,
    limit_type: DetLimitType,
    mean_rgb: [f32; 3],
    std_rgb: [f32; 3],
    max_side_cap: u32,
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
                (limit / min_side).min(MAX_DET_UPSCALE_RATIO)
            } else {
                1.0
            }
        }
    };

    let cap = max_side_cap.clamp(320, 4096) as f32;
    let projected_max = (orig_w.max(orig_h) as f32) * ratio;
    if projected_max > cap {
        ratio = cap / (orig_w.max(orig_h) as f32);
    }

    let mut dst_w = ((orig_w as f32 * ratio).round() as usize).max(32);
    let mut dst_h = ((orig_h as f32 * ratio).round() as usize).max(32);
    dst_w = ((dst_w + 15) / 32 * 32).max(32);
    dst_h = ((dst_h + 15) / 32 * 32).max(32);

    let plane = dst_w * dst_h;
    let mut data = vec![0.0f32; 3 * plane];

    let [mean_r, mean_g, mean_b] = mean_rgb;
    let [std_r, std_g, std_b] = std_rgb;
    let scale_b = 1.0 / (255.0 * std_b);
    let scale_g = 1.0 / (255.0 * std_g);
    let scale_r = 1.0 / (255.0 * std_r);
    let bias_b = -mean_b / std_b;
    let bias_g = -mean_g / std_g;
    let bias_r = -mean_r / std_r;

    let inv_scale_x = orig_w as f32 / dst_w as f32;
    let inv_scale_y = orig_h as f32 / dst_h as f32;
    let max_x_idx = orig_w.saturating_sub(1);
    let max_y_idx = orig_h.saturating_sub(1);

    let mut x_lut = Vec::with_capacity(dst_w);
    for x in 0..dst_w {
        let fx = (x as f32 + 0.5) * inv_scale_x - 0.5;
        let x0 = (fx.floor() as isize).clamp(0, max_x_idx as isize) as usize;
        let x1 = (x0 + 1).min(max_x_idx);
        let dx = (fx - x0 as f32).clamp(0.0, 1.0);
        x_lut.push(BilinearXEntry {
            x0_off: x0 * 4,
            x1_off: x1 * 4,
            w0: 1.0 - dx,
            w1: dx,
        });
    }

    let row_stride = orig_w * 4;
    let (ch_b, rest) = data.split_at_mut(plane);
    let (ch_g, ch_r) = rest.split_at_mut(plane);

    for y in 0..dst_h {
        let fy = (y as f32 + 0.5) * inv_scale_y - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, max_y_idx as isize) as usize;
        let y1 = (y0 + 1).min(max_y_idx);
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - dy;
        let wy1 = dy;

        let row0 = &rgba[y0 * row_stride..(y0 + 1) * row_stride];
        let row1 = &rgba[y1 * row_stride..(y1 + 1) * row_stride];
        let dst_row = y * dst_w;

        for (x, entry) in x_lut.iter().enumerate() {
            let i0 = entry.x0_off;
            let i1 = entry.x1_off;
            let w00 = entry.w0 * wy0;
            let w10 = entry.w1 * wy0;
            let w01 = entry.w0 * wy1;
            let w11 = entry.w1 * wy1;

            let r = row0[i0] as f32 * w00
                + row0[i1] as f32 * w10
                + row1[i0] as f32 * w01
                + row1[i1] as f32 * w11;
            let g = row0[i0 + 1] as f32 * w00
                + row0[i1 + 1] as f32 * w10
                + row1[i0 + 1] as f32 * w01
                + row1[i1 + 1] as f32 * w11;
            let b = row0[i0 + 2] as f32 * w00
                + row0[i1 + 2] as f32 * w10
                + row1[i0 + 2] as f32 * w01
                + row1[i1 + 2] as f32 * w11;

            let idx = dst_row + x;
            ch_b[idx] = b * scale_b + bias_b;
            ch_g[idx] = g * scale_g + bias_g;
            ch_r[idx] = r * scale_r + bias_r;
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

/// 将单个文本行裁切并双线性缩放写入目标 `[3, dst_h, stride_w]` 缓冲区的左侧 `0..dst_w` 区域
fn fill_rec_crop_into_planes(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    crop: DisplayRect,
    dst_h: usize,
    dst_w: usize,
    stride_w: usize,
    rotate_180: bool,
    ch_b: &mut [f32],
    ch_g: &mut [f32],
    ch_r: &mut [f32],
) {
    let cx = crop.x.max(0) as usize;
    let cy = crop.y.max(0) as usize;
    let cw = (crop.width as usize).min(src_w.saturating_sub(cx)).max(1);
    let ch = (crop.height as usize).min(src_h.saturating_sub(cy)).max(1);

    let max_x_idx = src_w.saturating_sub(1);
    let max_y_idx = src_h.saturating_sub(1);
    let step_x = cw as f32 / dst_w as f32;
    let step_y = ch as f32 / dst_h as f32;

    // 融合归一化：(v / 255.0 - 0.5) / 0.5 == v * (2.0 / 255.0) - 1.0
    const REC_SCALE: f32 = 2.0 / 255.0;
    const REC_BIAS: f32 = -1.0;

    let mut x_lut = Vec::with_capacity(dst_w);
    for x in 0..dst_w {
        let local_x = if rotate_180 { dst_w - 1 - x } else { x };
        let fx = cx as f32 + ((local_x as f32 + 0.5) * step_x - 0.5);
        let x0 = (fx.floor() as isize).clamp(0, max_x_idx as isize) as usize;
        let x1 = (x0 + 1).min(max_x_idx);
        let dx = (fx - x0 as f32).clamp(0.0, 1.0);
        x_lut.push(BilinearXEntry {
            x0_off: x0 * 4,
            x1_off: x1 * 4,
            w0: 1.0 - dx,
            w1: dx,
        });
    }

    let row_stride = src_w * 4;
    for y in 0..dst_h {
        let local_y = if rotate_180 { dst_h - 1 - y } else { y };
        let fy = cy as f32 + ((local_y as f32 + 0.5) * step_y - 0.5);
        let y0 = (fy.floor() as isize).clamp(0, max_y_idx as isize) as usize;
        let y1 = (y0 + 1).min(max_y_idx);
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - dy;
        let wy1 = dy;

        let row0 = &rgba[y0 * row_stride..(y0 + 1) * row_stride];
        let row1 = &rgba[y1 * row_stride..(y1 + 1) * row_stride];
        let dst_row = y * stride_w;

        for (x, entry) in x_lut.iter().enumerate() {
            let i0 = entry.x0_off;
            let i1 = entry.x1_off;
            let w00 = entry.w0 * wy0;
            let w10 = entry.w1 * wy0;
            let w01 = entry.w0 * wy1;
            let w11 = entry.w1 * wy1;

            let r = row0[i0] as f32 * w00
                + row0[i1] as f32 * w10
                + row1[i0] as f32 * w01
                + row1[i1] as f32 * w11;
            let g = row0[i0 + 1] as f32 * w00
                + row0[i1 + 1] as f32 * w10
                + row1[i0 + 1] as f32 * w01
                + row1[i1 + 1] as f32 * w11;
            let b = row0[i0 + 2] as f32 * w00
                + row0[i1 + 2] as f32 * w10
                + row1[i0 + 2] as f32 * w01
                + row1[i1 + 2] as f32 * w11;

            let idx = dst_row + x;
            ch_b[idx] = b * REC_SCALE + REC_BIAS;
            ch_g[idx] = g * REC_SCALE + REC_BIAS;
            ch_r[idx] = r * REC_SCALE + REC_BIAS;
        }
    }
}

/// PP-OCRv4/v5/v6 单行文本识别预处理：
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
    let dst_w = calc_rec_crop_width(crop, img_w, img_h, target_height);

    let plane = dst_w * dst_h;
    let mut data = vec![0.0f32; 3 * plane];
    let (ch_b, rest) = data.split_at_mut(plane);
    let (ch_g, ch_r) = rest.split_at_mut(plane);

    fill_rec_crop_into_planes(
        rgba,
        src_w,
        src_h,
        crop,
        dst_h,
        dst_w,
        dst_w,
        rotate_180,
        ch_b,
        ch_g,
        ch_r,
    );

    Tensor3Chw {
        width: dst_w,
        height: dst_h,
        data,
        scale_x: dst_w as f32 / cw as f32,
        scale_y: dst_h as f32 / ch as f32,
    }
}

/// PP-OCRv4/v5/v6 批量文本行识别预处理：
/// 将多行文本框打包为单个 `[B, 3, target_height, padded_width]` 张量，右侧零填充
pub fn preprocess_rec_batch(
    rgba: &[u8],
    img_w: u32,
    img_h: u32,
    items: &[(DisplayRect, bool)],
    target_height: u32,
    for_directml: bool,
) -> RecBatchTensor {
    let dst_h = target_height.max(16) as usize;
    if items.is_empty() {
        return RecBatchTensor {
            batch_size: 0,
            height: dst_h,
            padded_width: 0,
            sample_widths: Vec::new(),
            data: Vec::new(),
        };
    }

    let sample_widths: Vec<usize> = items
        .iter()
        .map(|(rect, _)| calc_rec_crop_width(*rect, img_w, img_h, target_height))
        .collect();
    let max_w = sample_widths.iter().copied().max().unwrap_or(32);
    let padded_width = bucket_rec_width(max_w, for_directml);

    let batch_size = items.len();
    let plane = dst_h * padded_width;
    let sample_stride = 3 * plane;
    let mut data = vec![0.0f32; batch_size * sample_stride];

    let src_w = img_w as usize;
    let src_h = img_h as usize;

    for (b, (&(rect, rotate_180), &sample_w)) in items.iter().zip(sample_widths.iter()).enumerate() {
        let sample_slice = &mut data[b * sample_stride..(b + 1) * sample_stride];
        let (ch_b, rest) = sample_slice.split_at_mut(plane);
        let (ch_g, ch_r) = rest.split_at_mut(plane);
        fill_rec_crop_into_planes(
            rgba,
            src_w,
            src_h,
            rect,
            dst_h,
            sample_w,
            padded_width,
            rotate_180,
            ch_b,
            ch_g,
            ch_r,
        );
    }

    RecBatchTensor {
        batch_size,
        height: dst_h,
        padded_width,
        sample_widths,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_min_mode_respects_upscale_ratio_and_alignment() {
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
        // 400x200 在 2x 上限保护下放大到 800x400 -> 32 对齐 800x416（不再暴涨到 1472x736）
        assert_eq!(tensor.width, 800);
        assert_eq!(tensor.height, 384);
        assert_eq!(tensor.height % 32, 0);
        assert_eq!(tensor.width % 32, 0);
    }

    #[test]
    fn det_min_mode_caps_4k_screenshot_to_default_max_side() {
        let rgba = vec![128u8; 3840 * 2160 * 4];
        let tensor = preprocess_det(
            &rgba,
            3840,
            2160,
            736,
            DetLimitType::Min,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        );
        assert_eq!(tensor.width, 1536);
        assert_eq!(tensor.height, 864);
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

    #[test]
    fn rec_batch_packs_and_zero_pads_samples() {
        let rgba = vec![255u8; 400 * 200 * 4];
        let items = vec![
            (
                DisplayRect {
                    x: 10,
                    y: 10,
                    width: 100,
                    height: 24,
                },
                false,
            ),
            (
                DisplayRect {
                    x: 10,
                    y: 50,
                    width: 220,
                    height: 24,
                },
                false,
            ),
        ];
        let batch = preprocess_rec_batch(&rgba, 400, 200, &items, 48, true);
        assert_eq!(batch.batch_size, 2);
        assert_eq!(batch.height, 48);
        assert_eq!(batch.sample_widths, vec![200, 440]);
        assert_eq!(batch.padded_width, 512);
        assert_eq!(batch.data.len(), 2 * 3 * 48 * 512);

        // 样本 0 有效列为白色（+1.0），右侧 padding 列应为 0.0
        assert!((batch.data[0] - 1.0).abs() < 1e-4);
        assert!((batch.data[200] - 0.0).abs() < 1e-6);
    }
}
