use std::collections::VecDeque;

use crate::protocol::{DisplayRect, OcrWord};

/// DBNet 检测后处理：
/// 1. 按 `thresh` 二值化概率图
/// 2. 4 邻域连通域提取文本行外接矩形并计算区域平均置信度（过滤 `< box_thresh` 的噪声）
/// 3. 按 `unclip_ratio` 对框做适当外扩并映射回原图物理像素坐标
/// 4. 按阅读顺序（自上而下、同行自左向右）排序
pub fn extract_text_boxes_from_prob_map(
    prob_map: &[f32],
    map_w: usize,
    map_h: usize,
    orig_w: u32,
    orig_h: u32,
    scale_x: f32,
    scale_y: f32,
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
) -> Vec<DisplayRect> {
    if map_w == 0 || map_h == 0 || prob_map.len() < map_w * map_h {
        return Vec::new();
    }

    let mut visited = vec![0u8; map_w * map_h];
    let mut queue = VecDeque::with_capacity(256);
    let mut boxes = Vec::new();

    for y in 0..map_h {
        let row_off = y * map_w;
        for x in 0..map_w {
            let start = row_off + x;
            if visited[start] != 0 || prob_map[start] <= thresh {
                continue;
            }
            visited[start] = 1;
            queue.push_back((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut score_sum = 0.0f64;
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let idx = cy * map_w + cx;
                score_sum += prob_map[idx] as f64;
                count += 1;
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                if cx > 0 {
                    let nidx = idx - 1;
                    if visited[nidx] == 0 && prob_map[nidx] > thresh {
                        visited[nidx] = 1;
                        queue.push_back((cx - 1, cy));
                    }
                }
                if cx + 1 < map_w {
                    let nidx = idx + 1;
                    if visited[nidx] == 0 && prob_map[nidx] > thresh {
                        visited[nidx] = 1;
                        queue.push_back((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let nidx = idx - map_w;
                    if visited[nidx] == 0 && prob_map[nidx] > thresh {
                        visited[nidx] = 1;
                        queue.push_back((cx, cy - 1));
                    }
                }
                if cy + 1 < map_h {
                    let nidx = idx + map_w;
                    if visited[nidx] == 0 && prob_map[nidx] > thresh {
                        visited[nidx] = 1;
                        queue.push_back((cx, cy + 1));
                    }
                }
            }

            if count < 6 {
                continue;
            }
            let mean_score = (score_sum / count as f64) as f32;
            if mean_score < box_thresh {
                continue;
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            // DBNet 近似外扩距离：d = area * unclip_ratio / perimeter
            let expand = ((bw * bh) * unclip_ratio / (2.0 * (bw + bh)).max(1.0))
                .clamp(1.0, bh * 0.65);

            let exp_x0 = ((min_x as f32 - expand) / scale_x).floor().max(0.0) as i32;
            let exp_y0 = ((min_y as f32 - expand) / scale_y).floor().max(0.0) as i32;
            let exp_x1 = ((max_x as f32 + 1.0 + expand) / scale_x)
                .ceil()
                .min(orig_w as f32) as i32;
            let exp_y1 = ((max_y as f32 + 1.0 + expand) / scale_y)
                .ceil()
                .min(orig_h as f32) as i32;

            let w = (exp_x1 - exp_x0).max(0) as u32;
            let h = (exp_y1 - exp_y0).max(0) as u32;
            if w >= 4 && h >= 4 {
                boxes.push(DisplayRect {
                    x: exp_x0,
                    y: exp_y0,
                    width: w,
                    height: h,
                });
            }
        }
    }

    // 阅读顺序排序：Y 轴误差在半行高以内视为同一行，按 X 从左到右排
    boxes.sort_by(|a, b| {
        let line_tol = (a.height.min(b.height) as i32 / 2).max(8);
        if (a.y - b.y).abs() <= line_tol {
            a.x.cmp(&b.x)
        } else {
            a.y.cmp(&b.y)
        }
    });

    boxes
}

#[derive(Debug, Clone)]
pub struct DecodedLine {
    pub text: String,
    pub confidence: f64,
    pub words: Vec<OcrWord>,
}

/// CTC Greedy 解码器（完整时间步）
pub fn decode_ctc_greedy(
    probs: &[f32],
    time_steps: usize,
    num_classes: usize,
    dict: &[String],
    line_bounds: DisplayRect,
    return_word_box: bool,
) -> DecodedLine {
    decode_ctc_greedy_with_valid_steps(
        probs,
        time_steps,
        time_steps,
        num_classes,
        dict,
        line_bounds,
        return_word_box,
    )
}

/// CTC Greedy 解码器（支持批处理右填充场景下的 `valid_steps` 截断与准确字框映射）：
/// 输入 `[time_steps, num_classes]` 的概率分布，仅在 `0..valid_steps` 内去重并过滤 blank(0)，
/// 同时按有效时间步比例映射逐字符坐标框。
pub fn decode_ctc_greedy_with_valid_steps(
    probs: &[f32],
    time_steps: usize,
    valid_steps: usize,
    num_classes: usize,
    dict: &[String],
    line_bounds: DisplayRect,
    return_word_box: bool,
) -> DecodedLine {
    let steps = valid_steps.min(time_steps);
    if steps == 0 || num_classes == 0 || probs.len() < time_steps * num_classes {
        return DecodedLine {
            text: String::new(),
            confidence: 0.0,
            words: Vec::new(),
        };
    }

    let mut text = String::new();
    let mut conf_sum = 0.0f64;
    let mut token_count = 0usize;
    let mut prev_idx = 0usize;
    let mut char_spans: Vec<(String, usize, usize)> = Vec::new();

    for t in 0..steps {
        let row = &probs[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }

        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch) = dict.get(best_idx) {
                if !ch.is_empty() {
                    text.push_str(ch);
                    conf_sum += best_val.clamp(0.0, 1.0) as f64;
                    token_count += 1;
                    if return_word_box {
                        char_spans.push((ch.clone(), t, t + 1));
                    }
                }
            }
        }
        prev_idx = best_idx;
    }

    let confidence = if token_count > 0 {
        conf_sum / token_count as f64
    } else {
        0.0
    };

    let words = if return_word_box && !char_spans.is_empty() {
        let step_w = line_bounds.width as f64 / steps as f64;
        char_spans
            .into_iter()
            .map(|(ch, t0, t1)| {
                let wx = line_bounds.x + (t0 as f64 * step_w).floor() as i32;
                let ww = (((t1 - t0) as f64 * step_w).ceil() as u32).max(1);
                OcrWord {
                    text: ch,
                    bounds: DisplayRect {
                        x: wx,
                        y: line_bounds.y,
                        width: ww,
                        height: line_bounds.height,
                    },
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    DecodedLine {
        text,
        confidence,
        words,
    }
}
