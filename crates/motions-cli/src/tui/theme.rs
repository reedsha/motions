//! Color palette and terminal capability detection matching `DESIGN.md`.

use ratatui::style::Color;

/// Terminal color capability detected once at TUI startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    TrueColor,
    Ansi256,
    NoColor,
}

impl ColorMode {
    /// Detects the best supported color mode from environment variables.
    pub fn detect() -> Self {
        if std::env::var_os("NO_COLOR").is_some() {
            return Self::NoColor;
        }
        let colorterm = std::env::var("COLORTERM")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let term = std::env::var("TERM")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let term_prog = std::env::var("TERM_PROGRAM")
            .unwrap_or_default()
            .to_ascii_lowercase();

        if colorterm.contains("truecolor")
            || colorterm.contains("24bit")
            || std::env::var_os("WT_SESSION").is_some()
            || matches!(
                term_prog.as_str(),
                "iterm.app" | "wezterm" | "vscode" | "ghostty" | "alacritty"
            )
            || term.contains("direct")
            || term.contains("kitty")
            || term.contains("alacritty")
        {
            Self::TrueColor
        } else {
            Self::Ansi256
        }
    }
}

/// Converts an RGB triple into the nearest xterm-256 palette index.
pub fn rgb_to_ansi256(r: u8, g: u8, b: u8) -> u8 {
    // Check grayscale ramp when channels are close.
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    if max_c - min_c < 10 {
        if r < 8 {
            return 16;
        }
        if r > 248 {
            return 231;
        }
        return 232 + (((r as u16 - 8) * 24) / 247).min(23) as u8;
    }
    let to_cube = |v: u8| ((v as u16 * 5 + 127) / 255) as u8;
    16 + 36 * to_cube(r) + 6 * to_cube(g) + to_cube(b)
}

/// Dark Clinical Gait Studio palette tokens (`DESIGN.md`).
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub mode: ColorMode,
}

impl Theme {
    pub fn new(mode: ColorMode) -> Self {
        Self { mode }
    }

    pub fn color(&self, r: u8, g: u8, b: u8) -> Color {
        match self.mode {
            ColorMode::TrueColor => Color::Rgb(r, g, b),
            ColorMode::Ansi256 => Color::Indexed(rgb_to_ansi256(r, g, b)),
            ColorMode::NoColor => Color::Reset,
        }
    }

    pub fn bg_shell(&self) -> Color {
        self.color(0x12, 0x11, 0x10)
    }
    pub fn bg_shell_rgb(&self) -> (u8, u8, u8) {
        (0x12, 0x11, 0x10)
    }
    pub fn bg_ground(&self) -> Color {
        self.color(0x17, 0x16, 0x14)
    }
    pub fn bg_panel(&self) -> Color {
        self.color(0x1e, 0x1c, 0x1a)
    }
    pub fn bg_panel_rgb(&self) -> (u8, u8, u8) {
        (0x1e, 0x1c, 0x1a)
    }
    pub fn bg_well(&self) -> Color {
        self.color(0x26, 0x24, 0x21)
    }
    pub fn bg_accent_tint(&self) -> Color {
        self.color(0x2d, 0x19, 0x08)
    }
    pub fn border_subtle(&self) -> Color {
        self.color(0x33, 0x2f, 0x2a)
    }
    pub fn border_strong(&self) -> Color {
        self.color(0x4d, 0x47, 0x40)
    }
    pub fn ink_primary(&self) -> Color {
        self.color(0xf2, 0xed, 0xe6)
    }
    pub fn ink_secondary(&self) -> Color {
        self.color(0xb5, 0xae, 0xa4)
    }
    pub fn ink_on_accent(&self) -> Color {
        self.color(0xff, 0xff, 0xff)
    }
    pub fn accent_primary(&self) -> Color {
        self.color(0x8b, 0x40, 0x00)
    }
    pub fn accent_bright(&self) -> Color {
        self.color(0xdf, 0x82, 0x2c)
    }
    pub fn accent_ink(&self) -> Color {
        self.color(0xf4, 0xb2, 0x72)
    }
    pub fn pass(&self) -> Color {
        self.color(0x72, 0xe3, 0xa8)
    }
    pub fn caution(&self) -> Color {
        self.color(0xf8, 0xd4, 0x77)
    }
    pub fn alert(&self) -> Color {
        self.color(0xfc, 0xa5, 0xa0)
    }
}
