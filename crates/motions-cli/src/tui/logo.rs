//! Renders the embedded `motions` logo as crisp half-block terminal art (`▀`).
//!
//! Each terminal cell packs two vertical pixels (top in `fg`, bottom in `bg`),
//! composited cleanly onto the panel background so the transparent PNG logo
//! looks sharp in TrueColor and Ansi256 terminals, with a clean ASCII/Unicode
//! wordmark fallback when `NO_COLOR` is set or space is tiny.

use image::imageops::FilterType;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use super::theme::{ColorMode, rgb_to_ansi256};

const FALLBACK_WORDMARK: [&str; 6] = [
    "  /\\    /\\  ",
    " /  \\  /  \\ ",
    "/ /\\ \\/ /\\ \\",
    "\\/  \\__/  \\/",
    "  motions   ",
    "  ── lab ── ",
];

/// Renders the embedded `assets/logo.png` into `height_rows` lines at most `width_cols` wide.
pub fn render_logo_lines(
    width_cols: u16,
    height_rows: u16,
    bg_rgb: (u8, u8, u8),
    mode: ColorMode,
) -> Vec<Line<'static>> {
    if mode == ColorMode::NoColor || width_cols < 8 || height_rows < 4 {
        return render_fallback_wordmark(height_rows);
    }

    let Some((png_bytes, _)) = motions_workbench::embedded::lookup_ui_asset("assets/logo.png")
    else {
        return render_fallback_wordmark(height_rows);
    };
    let Ok(decoded) = image::load_from_memory(png_bytes) else {
        return render_fallback_wordmark(height_rows);
    };
    let rgba = decoded.to_rgba8();
    if rgba.width() == 0 || rgba.height() == 0 {
        return render_fallback_wordmark(height_rows);
    }

    // Preserve aspect ratio inside (width_cols × height_rows*2) pixel box.
    let box_w = width_cols as f64;
    let box_h = (height_rows as f64) * 2.0;
    let img_aspect = rgba.width() as f64 / rgba.height() as f64;
    let (mut target_w, mut target_h) = if box_w / box_h > img_aspect {
        ((box_h * img_aspect).round() as u32, box_h as u32)
    } else {
        (box_w as u32, (box_w / img_aspect).round() as u32)
    };
    target_w = target_w.clamp(1, width_cols as u32);
    // Keep pixel height even so every row pairs two pixels cleanly.
    target_h = target_h.clamp(2, (height_rows as u32) * 2);
    if target_h % 2 == 1 {
        target_h = (target_h + 1).min((height_rows as u32) * 2);
    }

    let resized = image::imageops::resize(&rgba, target_w, target_h, FilterType::Lanczos3);
    let pad_left = (width_cols as u32).saturating_sub(target_w) / 2;
    let row_count = target_h / 2;
    let pad_top = (height_rows as u32).saturating_sub(row_count) / 2;
    let bg_color = to_term_color(bg_rgb, mode);

    let mut lines = Vec::with_capacity(height_rows as usize);
    for _ in 0..pad_top {
        lines.push(Line::from(Span::styled(
            " ".repeat(width_cols as usize),
            Style::default().bg(bg_color),
        )));
    }

    for row in 0..row_count {
        let y_top = row * 2;
        let y_bot = y_top + 1;
        let mut spans = Vec::with_capacity(target_w as usize + 2);
        if pad_left > 0 {
            spans.push(Span::styled(
                " ".repeat(pad_left as usize),
                Style::default().bg(bg_color),
            ));
        }
        for x in 0..target_w {
            let p_top = resized.get_pixel(x, y_top).0;
            let p_bot = resized.get_pixel(x, y_bot).0;
            if p_top[3] < 12 && p_bot[3] < 12 {
                spans.push(Span::styled(" ", Style::default().bg(bg_color)));
            } else {
                let top_rgb = composite_over(p_top, bg_rgb);
                let bot_rgb = composite_over(p_bot, bg_rgb);
                let fg = to_term_color(top_rgb, mode);
                let bg = to_term_color(bot_rgb, mode);
                spans.push(Span::styled("▀", Style::default().fg(fg).bg(bg)));
            }
        }
        let used = pad_left + target_w;
        if used < width_cols as u32 {
            spans.push(Span::styled(
                " ".repeat((width_cols as u32 - used) as usize),
                Style::default().bg(bg_color),
            ));
        }
        lines.push(Line::from(spans));
    }

    while lines.len() < height_rows as usize {
        lines.push(Line::from(Span::styled(
            " ".repeat(width_cols as usize),
            Style::default().bg(bg_color),
        )));
    }
    lines
}

fn composite_over(px: [u8; 4], bg: (u8, u8, u8)) -> (u8, u8, u8) {
    let a = px[3] as u16;
    let inv = 255 - a;
    let blend = |fg: u8, b: u8| ((fg as u16 * a + b as u16 * inv) / 255) as u8;
    (blend(px[0], bg.0), blend(px[1], bg.1), blend(px[2], bg.2))
}

fn to_term_color(rgb: (u8, u8, u8), mode: ColorMode) -> Color {
    match mode {
        ColorMode::TrueColor => Color::Rgb(rgb.0, rgb.1, rgb.2),
        ColorMode::Ansi256 => Color::Indexed(rgb_to_ansi256(rgb.0, rgb.1, rgb.2)),
        ColorMode::NoColor => Color::Reset,
    }
}

fn render_fallback_wordmark(height_rows: u16) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = FALLBACK_WORDMARK
        .iter()
        .take(height_rows as usize)
        .map(|row| {
            Line::from(Span::styled(
                (*row).to_string(),
                Style::default().add_modifier(Modifier::BOLD),
            ))
        })
        .collect();
    while lines.len() < height_rows as usize {
        lines.push(Line::from(""));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_embedded_logo_in_all_color_modes() {
        for mode in [ColorMode::TrueColor, ColorMode::Ansi256, ColorMode::NoColor] {
            let lines = render_logo_lines(22, 8, (0x1e, 0x1c, 0x1a), mode);
            assert_eq!(lines.len(), 8, "mode={mode:?}");
            let has_content = lines
                .iter()
                .any(|l| l.spans.iter().any(|s| !s.content.trim().is_empty()));
            assert!(has_content, "expected non-blank logo output in {mode:?}");
        }
        let tc = render_logo_lines(22, 8, (0x1e, 0x1c, 0x1a), ColorMode::TrueColor);
        let has_half_block = tc
            .iter()
            .any(|l| l.spans.iter().any(|s| s.content.contains('▀')));
        assert!(
            has_half_block,
            "TrueColor logo should use half-block glyphs"
        );
    }
}
