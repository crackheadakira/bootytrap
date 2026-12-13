//! The title's own settings (runtime/core/title_settings.h): the members of its settings block, set in the settings
//! file's [game] table by their path without "system." (generated from runtime/core/title_settings_block.h). Unset
//! ones keep the game's preset; the game's own changes are written back into [game] by the runtime. They apply at boot.

use crate::switches;
use std::{collections::BTreeMap, io, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameKind {
    Bool,
    U16,
    I32,
    U32,
    F32,
    Enum,
}

#[derive(Debug)]
pub struct GameField {
    /// Dotted, as in the game's settings XML.
    pub path: &'static str,
    pub kind: GameKind,
    /// An enumeration's named values.
    pub values: &'static [(&'static str, i32)],
    /// No title code reads it (docs/title_settings.md): setting it does nothing.
    pub unread: bool,
}

include!(concat!(env!("OUT_DIR"), "/game_fields.rs"));

pub const TABLE: &str = "game";

impl GameField {
    /// The UI plane's members, which the runtime sets itself (title_settings.cpp `managed`).
    pub fn managed(&self) -> bool {
        self.path.starts_with("system.video.uiResolution") || self.path == "system.video.uiOverlay"
    }

    /// Its key in [game].
    pub fn key(&self) -> &'static str {
        self.path.strip_prefix("system.").unwrap_or(self.path)
    }

    /// The section it belongs to: "graphics", "advancedGraphics", "video", "profile.display", ...
    pub fn section(&self) -> &'static str {
        let key = self.key();
        let end = if key.starts_with("profile.") { 2 } else { 1 };
        let mut dots = key.match_indices('.').map(|(i, _)| i);
        dots.nth(end - 1).map_or(key, |i| &key[..i])
    }

    /// The member's name made readable: "directionalShadowQuality" -> "Directional shadow quality".
    pub fn label(&self) -> String {
        let name: Vec<char> = self.key()[self.section().len()..].trim_start_matches('.').chars().collect();
        let mut out = String::new();
        for (i, &c) in name.iter().enumerate() {
            let prev_upper = i > 0 && name[i - 1].is_ascii_uppercase();
            let next_lower = name.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if c == '.' {
                out.push_str(" › ");
            } else if c.is_ascii_uppercase() && i > 0 && !out.ends_with(' ') && !(prev_upper && !next_lower) {
                // a new word; a run of capitals (LOD, TAA) is one word, kept as written
                out.push(' ');
                let acronym = next_lower && !prev_upper && name.get(i + 2).is_some_and(|n| n.is_ascii_uppercase());
                out.push(if acronym || !next_lower { c } else { c.to_ascii_lowercase() });
            } else if i == 0 {
                out.push(c.to_ascii_uppercase());
            } else {
                out.push(c);
            }
        }
        out
    }

    /// The TOML text for a value, checked against the member's type.
    pub fn toml_value(&self, text: &str) -> io::Result<String> {
        let bad = |what: &str| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("{}: {what}, got {text:?}", self.key()))
        };
        match self.kind {
            GameKind::Bool => match text.to_ascii_lowercase().as_str() {
                "true" | "on" | "1" => Ok("true".into()),
                "false" | "off" | "0" => Ok("false".into()),
                _ => Err(bad("expected on or off")),
            },
            GameKind::U16 => text.parse::<u16>().map(|_| text.into()).map_err(|_| bad("expected 0 to 65535")),
            GameKind::U32 => text.parse::<u32>().map(|_| text.into()).map_err(|_| bad("expected an unsigned integer")),
            GameKind::I32 => text.parse::<i32>().map(|_| text.into()).map_err(|_| bad("expected an integer")),
            GameKind::F32 => text.parse::<f32>().map(|_| text.into()).map_err(|_| bad("expected a number")),
            GameKind::Enum => {
                if let Some((name, _)) = self.values.iter().find(|(n, _)| n.eq_ignore_ascii_case(text)) {
                    Ok(switches::quote(name))
                } else if text.parse::<i32>().is_ok() {
                    Ok(text.into())
                } else {
                    Err(bad("expected one of its values"))
                }
            }
        }
    }
}

/// The fields a user may set (the runtime's own UI-plane members left out).
pub fn fields() -> impl Iterator<Item = &'static GameField> {
    GAME_FIELDS.iter().filter(|f| !f.managed())
}

/// What [game] sets now, by lower-cased key, as written.
pub fn saved_values(path: &Path) -> io::Result<BTreeMap<String, String>> {
    switches::table_values(path, TABLE)
}

/// Sets a field in [game] (None: back to the game's preset).
pub fn save_value(path: &Path, field: &GameField, value: Option<&str>) -> io::Result<()> {
    let value = value.map(|v| field.toml_value(v)).transpose()?;
    switches::save_in_table(path, TABLE, field.key(), value.as_deref())
}
