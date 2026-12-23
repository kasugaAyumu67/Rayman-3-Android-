//! How windy each level is (`assets/wind.toml`, then `rework/wind.toml`).
//!
//! * `strength` 0 to 1: how hard the wind blows. 0 is no wind at all (indoors,
//!   caves, machines); 0.3 a breeze; 0.6 steady wind on open heath; 0.85 a
//!   storm on a summit.
//! * `turbulence` 0 to 1: how varied it is. Low is a steady wind in one
//!   direction; high swirls: gusts come more often, from changing directions,
//!   with eddies, and the main direction wanders further.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

const BUILTIN: &str = include_str!("../assets/wind.toml");

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Climate {
    pub strength: f32,
    pub turbulence: f32,
}

impl Climate {
    pub const DEFAULT: Climate = Climate { strength: 0.3, turbulence: 0.5 };

    fn clamped(strength: f32, turbulence: f32) -> Climate {
        Climate { strength: strength.clamp(0.0, 1.0), turbulence: turbulence.clamp(0.0, 1.0) }
    }
}

#[derive(Deserialize, Default)]
struct File {
    default: Option<Values>,
    #[serde(default)]
    level: Vec<Entry>,
}

#[derive(Deserialize)]
struct Values {
    strength: Option<f32>,
    turbulence: Option<f32>,
}

#[derive(Deserialize)]
struct Entry {
    /// One level or several that share a climate.
    #[serde(default)]
    levels: Vec<String>,
    strength: Option<f32>,
    turbulence: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct Climates {
    default: Climate,
    by_level: HashMap<String, Climate>,
}

impl Climates {
    /// The built-in table with the rework folder's file on top (missing is
    /// fine; a broken file is reported and skipped).
    pub fn load(user_file: &Path) -> Climates {
        let mut out = Climates { default: Climate::DEFAULT, by_level: HashMap::new() };
        out.add(BUILTIN, "built-in wind.toml");
        if let Ok(text) = std::fs::read_to_string(user_file) {
            out.add(&text, &user_file.display().to_string());
        }
        out
    }

    fn add(&mut self, text: &str, source: &str) {
        let file: File = match toml::from_str(text) {
            Ok(f) => f,
            Err(e) => {
                log::warn!("{source}: {e}");
                return;
            }
        };
        if let Some(d) = file.default {
            self.default = Climate::clamped(d.strength.unwrap_or(self.default.strength), d.turbulence.unwrap_or(self.default.turbulence));
        }
        for e in file.level {
            let climate = Climate::clamped(e.strength.unwrap_or(self.default.strength), e.turbulence.unwrap_or(self.default.turbulence));
            for level in e.levels {
                self.by_level.insert(level.to_ascii_lowercase(), climate);
            }
        }
    }

    /// The climate of a level (any case).
    pub fn for_level(&self, name: &str) -> Climate {
        self.by_level.get(&name.to_ascii_lowercase()).copied().unwrap_or(self.default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_level_of_the_game_has_an_entry() {
        // the game's level list (fix.lvl); a level added to the game without a
        // climate would silently get the default
        let levels = "intro_10 intro_15 intro_17 intro_20 menu_00 sk8_00 wood_11 wood_10 wood_19 wood_50 menu_10 sk8_10 swamp_60 swamp_82 swamp_81 \
            swamp_83 swamp_50 swamp_51 moor_00 moor_30 moor_60 moor_19 menu_20 sk8_20 knaar_10 knaar_20 knaar_30 knaar_45 knaar_60 knaar_69 \
            knaar_70 menu_30 flash_20 flash_30 flash_10 sea_10 mount_50 mount_4x fact_40 fact_50 fact_55 fact_34 fact_22 tower_10 tower_20 \
            tower_30 tower_40 lept_15 toudi_00 ten_map crush raz_map sentinel snipe_00 ballmap ship_map commando bonustxt staff endgame menumap";
        let c = Climates::load(Path::new("/nonexistent"));
        let listed: std::collections::HashSet<_> = c.by_level.keys().cloned().collect();
        let missing: Vec<_> = levels.split_whitespace().filter(|l| !listed.contains(*l)).collect();
        assert!(missing.is_empty(), "no climate for {missing:?}");
        assert_eq!(c.for_level("Wood_10"), c.for_level("wood_10"));
    }

    #[test]
    fn climates_stay_in_range_and_user_entries_win() {
        let mut c = Climates::load(Path::new("/nonexistent"));
        assert!(c.for_level("mount_4x").strength > c.for_level("wood_10").strength);
        assert_eq!(c.for_level("fact_22").strength, 0.0);
        c.add("[[level]]\nlevels = ['Wood_10']\nstrength = 3.0\nturbulence = 0.1\n", "test");
        assert_eq!(c.for_level("wood_10"), Climate { strength: 1.0, turbulence: 0.1 });
        assert_eq!(c.for_level("no_such_level"), Climate::DEFAULT);
    }
}
