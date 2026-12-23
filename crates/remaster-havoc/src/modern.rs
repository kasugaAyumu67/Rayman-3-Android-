//! Modern looks for the game's materials (`assets/materials.toml`, then
//! `rework/materials.toml`), matched by the texture on a material's first
//! layer. Each entry names a kind of modern surface and its parameters.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

const BUILTIN: &str = include_str!("../assets/materials.toml");

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterLook {
    /// How far one sees into the water, in game units.
    pub clarity: f32,
    /// Wave strength, 0..1.
    pub waves: f32,
    /// The water's colour (gamma space); `None` takes the original texture's.
    pub color: Option<[f32; 3]>,
    /// Opaque bubbling toxic acid (e.g. Desert of the Knaaren acid pools, Bégoniax's cauldron).
    pub acid: bool,
    /// Glowing bubbling molten lava (e.g. Hoodlum Headquarters / Factory levels).
    pub lava: bool,
    /// Vertical enchanted liquid-mirror portal (e.g. Bégoniax's mirror in `Swamp_60`).
    pub portal: bool,
    /// Solid translucent alpine glacier ice (e.g. `mount_50` frozen river & icefall).
    pub glacier: bool,
}

/// A plant that moves in the wind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoliageLook {
    /// How far it bends in the wind: 0 stands still, 1 is a bush or grass,
    /// less for big stiff things such as fir trees.
    pub sway: f32,
    /// How much the leaves shake in the wind (rustling), 0 to 2.
    pub flutter: f32,
    /// Hangs from above (roots, vines): bends from its top, not its base.
    pub hanging: bool,
}

/// Which points of a piece of cloth are fixed (see `render/cloth.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClothPins {
    /// Where it touches other geometry: the pole, the post, the rail, the ground.
    Contact,
    /// Where it touches other geometry, and its highest points: for banners
    /// and curtains that hang from their upper edge.
    Top,
}

/// Cloth that the wind moves: flags, banners, tents, curtains.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClothLook {
    /// How stiff the fabric is, 0..1: low flutters and folds, high is a tarp.
    pub stiffness: f32,
    /// How strongly it is pulled back to the shape the artists gave it, 0..1.
    pub hold: f32,
    /// How much the wind moves it: 0 not at all, 1 normal, light fabric more.
    pub wind: f32,
    pub pins: ClothPins,
    /// How close to other geometry (game units) counts as touching it.
    pub reach: f32,
}

/// Glassy faceted crystal/gem with sharp specular, Fresnel reflections,
/// internal facet fire, and screen-space refraction with dispersion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrystalLook {
    /// Index of refraction (e.g. 1.55..2.4; controls Fresnel and refraction bend).
    pub ior: f32,
    /// Glassy transparency in facet centers (0 = opaque, 1 = clear glass).
    pub transparency: f32,
    /// Chromatic dispersion across refracted RGB channels (0..1).
    pub dispersion: f32,
    /// Specular highlight intensity multiplier.
    pub specular: f32,
    /// Clear cut-diamond glass mode (high-IOR chromatic refraction + sparkling
    /// diamond fire on semi-invisible platforms such as `Flash_30` mirror puzzles).
    pub diamond: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassLook {
    /// Index of refraction (e.g. 1.48..1.60 for antique crown glass).
    pub ior: f32,
    /// Transparency of glass panes (0 = opaque stained glass, 1 = clear wavy glass).
    pub transparency: f32,
    /// Strength of antique bumpy / rippled church-window normal distortion (0..1.5).
    pub bump: f32,
    /// Specular highlight intensity multiplier across glass ripples.
    pub specular: f32,
    /// Spatial frequency of the glass ripples (higher = tighter hammered dimples).
    pub scale: f32,
    /// Industrial glass imperfections (0 = clean stained glass, 1 = Factory blown tubes
    /// with ripples, trapped air bubbles, micro-scratches, grime & frosted condensation).
    pub imperfections: f32,
}

/// *Half-Life: Alyx*–style sloshing liquid-in-glass shader (powerup cans,
/// Bégoniax potion flasks, Hoodboomer bottles, and glowing glass vials).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquidGlassLook {
    /// Liquid transmission tint (gamma RGB); `None` derives vivid hue from texture.
    pub color: Option<[f32; 3]>,
    /// Meniscus foam highlight tint (gamma RGB).
    pub foam_color: [f32; 3],
    /// Fill fraction (`0.1..0.95`, e.g. `0.64`).
    pub fill: f32,
    /// Glass shell IOR (`1.33..1.65`).
    pub ior: f32,
    /// Spring-pendulum slosh responsiveness multiplier (`0..2`).
    pub wobble: f32,
}

/// Iridescent soap/oil-film glassy bubble with chromatic RGB dispersion,
/// swirling thin-film rainbow interference, and crisp Fresnel highlights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleLook {
    /// Index of refraction for screen-space lensing (e.g. 1.33..1.45).
    pub ior: f32,
    /// Iridescent oil-film rainbow intensity (0..2).
    pub iridescence: f32,
    /// Chromatic RGB dispersion strength across refracted background (0..1).
    pub dispersion: f32,
    /// Specular highlight intensity multiplier.
    pub specular: f32,
    /// Hoodsorcerer arcane shield mode: faster iridescence swirl + vertical energy ripples.
    pub arcane: bool,
    /// Spatial scale for world-space soap-film swirls (`1.0` default for 2u sorcerer
    /// bubbles; `~0.11` for giant 25u boss domes like `lept_15` Reflux's repel barrier).
    pub world_scale: f32,
}

/// Expanding 3D refractive shockwave blast shell (`crystal.wgsl` mode 6) for
/// `lept_15` floor missile/bomb detonations and boss shield bounce ripples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShockwaveLook {
    /// Optical lensing strength (`1.0` default).
    pub strength: f32,
    /// Chromatic RGB dispersion across the shock crest (`0..1`).
    pub dispersion: f32,
}

/// Multi-color glowing refractive arcane magic-wall shield (`crystal.wgsl` mode 7)
/// for Reflux's concentric rune shields (`charact/shield.gf`, `charact/shield_l15.gf`,
/// `sfx/shlid.gf`) and Knaaren golden barrier walls (`knagrott/kna_bouclier.gf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuneShieldLook {
    /// True for vertical curtain barrier (`knagrott/kna_bouclier.gf`), false for concentric ring shields.
    pub curtain: bool,
}

/// Gleaming reflective metallic 24k gold (e.g. Teensie Highway / Fairy Council crowns).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoldLook {
    /// Metallic gold reflectance tint F0 (gamma space).
    pub color: [f32; 3],
    /// Surface mirror polish (0..1; higher = sharper reflections & tighter highlights).
    pub polish: f32,
    /// Specular glint intensity multiplier.
    pub specular: f32,
}

/// Procedural translucent cave cobwebs replacing legacy broken multiply banners
/// (e.g. `knagrott/kna_spider_mul_effect.gf` in Desert of the Knaaren).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CobwebLook {
    /// Overall thread & gossamer veil density multiplier (0..2).
    pub density: f32,
    /// Gentle cave-draft sway amplitude (0..2).
    pub sway: f32,
}

/// Physically inspired modern surface response in `level.wgsl`: steep Parallax
/// Occlusion Mapping (POM), Subsurface Scattering (SSS), wet/glossy sheen,
/// interactive snow/sand/mud heightfield deformation, and micro-facet snow sparkle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceLook {
    /// Steep POM displacement depth in UV space (`0.0` = off, typical `0.02..0.045`).
    pub pom: f32,
    /// Subsurface translucency intensity (`0.0..1.5`; e.g. mushrooms, leaves, slimes, snow).
    pub sss: f32,
    /// Subsurface transmission tint (gamma RGB).
    pub sss_color: [f32; 3],
    /// Built-in surface wetness / glossy sheen (`0.0..1.0`).
    pub wetness: f32,
    /// Interactive snow/sand/mud heightfield deformability (`0.0` = rigid, `1.0` = deep powder snow).
    pub deform: f32,
    /// View-dependent micro-facet snow/ice crystal sparkle (`0.0..1.5`).
    pub sparkle: f32,
}

/// 3D instanced shell-textured turf, moss, or plush velvet carpet rendered over
/// upward-facing static triangles (`render/shells.rs`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellLook {
    /// Max blade/pile extrusion height in game units (`0.06` velvet, `0.34..0.46` grass).
    pub height: f32,
    /// World-space blade clump density (higher = finer grass/pile).
    pub density: f32,
    /// Blade tip taper exponent (`0.8..2.2`).
    pub taper: f32,
    /// Wind sway amplitude multiplier (`0.0` = stiff velvet, `0.25..0.5` = grass).
    pub sway: f32,
    /// Plush velvet/carpet pile mode (fine isotropic fibers + Charlie velvet sheen).
    pub velvet: bool,
    /// Sunlit tip tint multiplier (RGB).
    pub tip_tint: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModernLook {
    Water(WaterLook),
    Foliage(FoliageLook),
    Cloth(ClothLook),
    Crystal(CrystalLook),
    Glass(GlassLook),
    Bubble(BubbleLook),
    Shockwave(ShockwaveLook),
    RuneShield(RuneShieldLook),
    Gold(GoldLook),
    Cobweb(CobwebLook),
    Surface(SurfaceLook),
    LiquidGlass(LiquidGlassLook),
    Shell(ShellLook),
}

#[derive(Deserialize)]
struct File {
    #[serde(default)]
    material: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    texture: String,
    kind: String,
    clarity: Option<f32>,
    waves: Option<f32>,
    color: Option<String>,
    acid: Option<bool>,
    lava: Option<bool>,
    portal: Option<bool>,
    glacier: Option<bool>,
    sway: Option<f32>,
    flutter: Option<f32>,
    hanging: Option<bool>,
    stiffness: Option<f32>,
    hold: Option<f32>,
    wind: Option<f32>,
    pin: Option<String>,
    reach: Option<f32>,
    ior: Option<f32>,
    transparency: Option<f32>,
    dispersion: Option<f32>,
    specular: Option<f32>,
    bump: Option<f32>,
    scale: Option<f32>,
    iridescence: Option<f32>,
    arcane: Option<bool>,
    polish: Option<f32>,
    density: Option<f32>,
    pom: Option<f32>,
    sss: Option<f32>,
    wetness: Option<f32>,
    imperfections: Option<f32>,
    foam_color: Option<String>,
    fill: Option<f32>,
    wobble: Option<f32>,
    deform: Option<f32>,
    sparkle: Option<f32>,
    height: Option<f32>,
    taper: Option<f32>,
    velvet: Option<bool>,
}

#[derive(Debug, Clone, Default)]
pub struct ModernMaterials {
    by_texture: HashMap<String, ModernLook>,
}

impl ModernMaterials {
    /// The built-in table, with the rework folder's file on top (missing is
    /// fine; a broken file is reported and skipped).
    pub fn load(user_file: &Path) -> ModernMaterials {
        let mut out = ModernMaterials::default();
        out.add(BUILTIN, "built-in materials.toml");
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
        for e in file.material {
            let look = match e.kind.as_str() {
                "water" => ModernLook::Water(WaterLook {
                    clarity: e.clarity.unwrap_or(3.0).max(0.05),
                    waves: e.waves.unwrap_or(0.5).clamp(0.0, 1.0),
                    color: e.color.as_deref().and_then(parse_color),
                    acid: e.acid.unwrap_or(false),
                    lava: e.lava.unwrap_or(false),
                    portal: e.portal.unwrap_or(false),
                    glacier: e.glacier.unwrap_or(false),
                }),
                "foliage" => ModernLook::Foliage(FoliageLook {
                    sway: e.sway.unwrap_or(0.6).clamp(0.0, 2.0),
                    flutter: e.flutter.unwrap_or(0.8).clamp(0.0, 2.0),
                    hanging: e.hanging.unwrap_or(false),
                }),
                "cloth" => {
                    let pins = match e.pin.as_deref().unwrap_or("contact") {
                        "contact" => ClothPins::Contact,
                        "top" => ClothPins::Top,
                        other => {
                            log::warn!("{source}: {}: unknown pin rule {other:?} (contact or top)", e.texture);
                            continue;
                        }
                    };
                    ModernLook::Cloth(ClothLook {
                        stiffness: e.stiffness.unwrap_or(0.5).clamp(0.0, 1.0),
                        hold: e.hold.unwrap_or(0.35).clamp(0.0, 1.0),
                        wind: e.wind.unwrap_or(1.0).clamp(0.0, 3.0),
                        pins,
                        reach: e.reach.unwrap_or(0.4).clamp(0.0, 5.0),
                    })
                }
                "crystal" => ModernLook::Crystal(CrystalLook {
                    ior: e.ior.unwrap_or(1.75).clamp(1.05, 2.6),
                    transparency: e.transparency.unwrap_or(0.32).clamp(0.0, 0.95),
                    dispersion: e.dispersion.unwrap_or(0.35).clamp(0.0, 1.0),
                    specular: e.specular.unwrap_or(1.5).clamp(0.0, 4.0),
                    diamond: false,
                }),
                "glass" => ModernLook::Glass(GlassLook {
                    ior: e.ior.unwrap_or(1.52).clamp(1.05, 2.2),
                    transparency: e.transparency.unwrap_or(0.42).clamp(0.0, 0.95),
                    bump: e.bump.unwrap_or(0.38).clamp(0.0, 1.5),
                    specular: e.specular.unwrap_or(1.25).clamp(0.0, 4.0),
                    scale: e.scale.unwrap_or(2.2).clamp(0.25, 16.0),
                    imperfections: e.imperfections.unwrap_or(0.0).clamp(0.0, 1.5),
                }),
                "liquid_glass" => ModernLook::LiquidGlass(LiquidGlassLook {
                    color: e.color.as_deref().and_then(parse_color),
                    foam_color: e.foam_color.as_deref().and_then(parse_color).unwrap_or([0.92, 0.98, 1.0]),
                    fill: e.fill.unwrap_or(0.64).clamp(0.1, 0.95),
                    ior: e.ior.unwrap_or(1.48).clamp(1.05, 2.0),
                    wobble: e.wobble.unwrap_or(1.0).clamp(0.0, 2.5),
                }),
                "bubble" => ModernLook::Bubble(BubbleLook {
                    ior: e.ior.unwrap_or(1.36).clamp(1.05, 2.0),
                    iridescence: e.iridescence.unwrap_or(1.15).clamp(0.0, 2.0),
                    dispersion: e.dispersion.unwrap_or(0.65).clamp(0.0, 1.0),
                    specular: e.specular.unwrap_or(1.65).clamp(0.0, 4.0),
                    arcane: e.arcane.unwrap_or(false),
                    world_scale: 1.0,
                }),
                "rune_shield" => ModernLook::RuneShield(RuneShieldLook {
                    curtain: e.arcane.unwrap_or(false),
                }),
                "gold" => ModernLook::Gold(GoldLook {
                    color: e.color.as_deref().and_then(parse_color).unwrap_or([1.0, 0.82, 0.28]),
                    polish: e.polish.unwrap_or(0.88).clamp(0.0, 1.0),
                    specular: e.specular.unwrap_or(1.65).clamp(0.0, 4.0),
                }),
                "cobweb" => ModernLook::Cobweb(CobwebLook {
                    density: e.density.unwrap_or(1.0).clamp(0.1, 2.5),
                    sway: e.sway.unwrap_or(1.0).clamp(0.0, 2.5),
                }),
                "surface" => ModernLook::Surface(SurfaceLook {
                    pom: e.pom.unwrap_or(0.03).clamp(0.0, 0.08),
                    sss: e.sss.unwrap_or(0.0).clamp(0.0, 1.5),
                    sss_color: e.color.as_deref().and_then(parse_color).unwrap_or([0.85, 0.92, 0.35]),
                    wetness: e.wetness.unwrap_or(0.0).clamp(0.0, 1.0),
                    deform: e.deform.unwrap_or(0.0).clamp(0.0, 1.5),
                    sparkle: e.sparkle.unwrap_or(0.0).clamp(0.0, 1.5),
                }),
                "shell" => ModernLook::Shell(ShellLook {
                    height: e.height.unwrap_or(0.36).clamp(0.03, 1.2),
                    density: e.density.unwrap_or(24.0).clamp(4.0, 160.0),
                    taper: e.taper.unwrap_or(1.25).clamp(0.4, 3.0),
                    sway: e.sway.unwrap_or(0.28).clamp(0.0, 1.5),
                    velvet: e.velvet.unwrap_or(false),
                    tip_tint: e.color.as_deref().and_then(parse_color).unwrap_or([1.14, 1.20, 0.88]),
                }),
                other => {
                    log::warn!("{source}: {}: unknown kind {other:?}", e.texture);
                    continue;
                }
            };
            self.by_texture.insert(e.texture.to_ascii_lowercase().replace('\\', "/"), look);
        }
    }

    /// The modern look for a texture path (`maraisbego/mar_eau2.gf`).
    pub fn get(&self, texture: &str) -> Option<ModernLook> {
        self.by_texture.get(texture).copied()
    }
}

fn parse_color(s: &str) -> Option<[f32; 3]> {
    let hex = s.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(hex, 16).ok()?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8].map(|c| c as f32 / 255.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_table_parses() {
        let m = ModernMaterials::load(Path::new("/nonexistent"));
        assert!(matches!(m.get("maraisbego/mar_eau2.gf"), Some(ModernLook::Water(_))));
    }

    #[test]
    fn foliage_entries_parse() {
        let mut m = ModernMaterials::default();
        m.add("[[material]]\ntexture = 'wood\\wood_veg02.gf'\nkind = 'foliage'\nsway = 0.3\n", "test");
        let Some(ModernLook::Foliage(f)) = m.get("wood/wood_veg02.gf") else { panic!() };
        assert_eq!((f.sway, f.flutter), (0.3, 0.8));
        let builtin = ModernMaterials::load(Path::new("/nonexistent"));
        assert!(matches!(builtin.get("wood/wood_veg02.gf"), Some(ModernLook::Foliage(_))));
    }

    #[test]
    fn cloth_entries_parse() {
        let mut m = ModernMaterials::default();
        m.add("[[material]]\ntexture = 'mountain\\mo_3flags.gf'\nkind = 'cloth'\npin = 'top'\nhold = 0.2\n", "test");
        let Some(ModernLook::Cloth(c)) = m.get("mountain/mo_3flags.gf") else { panic!() };
        assert_eq!((c.pins, c.hold, c.stiffness), (ClothPins::Top, 0.2, 0.5));
        // a pin rule that doesn't exist is reported, not guessed
        m.add("[[material]]\ntexture = 'a\\b.gf'\nkind = 'cloth'\npin = 'middle'\n", "test");
        assert!(m.get("a/b.gf").is_none());
    }

    /// Every texture the built-in table names exists in the game (skipped
    /// without an install), so a misspelt path doesn't silently do nothing.
    #[test]
    fn builtin_textures_exist() {
        let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from).or_else(r3_data::install::guess).and_then(|d| r3_data::install::data_dir(&d)) else {
            eprintln!("no installed game found, skipping");
            return;
        };
        let mut paths = std::collections::HashSet::new();
        for archive in ["tex32_1.cnt", "tex32_2.cnt"] {
            let a = r3_data::cnt::CntArchive::open(dir.join(archive)).unwrap();
            paths.extend(a.entries().iter().map(|e| e.path.to_ascii_lowercase()));
        }
        let table = ModernMaterials::load(Path::new("/nonexistent"));
        let missing: Vec<_> = table.by_texture.keys().filter(|k| !paths.contains(*k)).collect();
        assert!(missing.is_empty(), "textures not in the game: {missing:?}");
    }

    #[test]
    fn user_entries_replace_builtin_ones() {
        let mut m = ModernMaterials::default();
        m.add(BUILTIN, "built-in");
        m.add("[[material]]\ntexture = 'MaraisBego\\mar_eau2.gf'\nkind = 'water'\nclarity = 9\ncolor = '#ff8000'\n", "user");
        let Some(ModernLook::Water(w)) = m.get("maraisbego/mar_eau2.gf") else { panic!() };
        assert_eq!(w.clarity, 9.0);
        assert_eq!(w.color, Some([1.0, 128.0 / 255.0, 0.0]));
    }

    #[test]
    fn crystal_and_glass_entries_parse() {
        let mut m = ModernMaterials::default();
        m.add("[[material]]\ntexture = 'sfx\\gold_txy_reflect.gf'\nkind = 'crystal'\nior = 1.7\ntransparency = 0.35\n", "test");
        let Some(ModernLook::Crystal(c)) = m.get("sfx/gold_txy_reflect.gf") else { panic!() };
        assert_eq!((c.ior, c.transparency, c.dispersion, c.specular), (1.7, 0.35, 0.35, 1.5));
        let builtin = ModernMaterials::load(Path::new("/nonexistent"));
        for tex in ["sfx/gold_txy_reflect.gf", "sfx/gold_txy_reflect02.gf", "sfx/gold_txy_reflect03.gf"] {
            assert!(matches!(builtin.get(tex), Some(ModernLook::Crystal(_))), "{tex} should be crystal");
        }
        for tex in [
            "concile/con_glass1.gf",
            "concile/con_vitrail04.gf",
            "maraisbego/mar_glass1.gf",
            "maraisbego/raz_vitrail01.gf",
            "wood/wood_vitrail.gf",
            "templeptz/ptz_vitrail01.gf",
        ] {
            assert!(matches!(builtin.get(tex), Some(ModernLook::Glass(_))), "{tex} should be glass");
        }
        for tex in ["knagrott/kna_water01.gf", "knagrott/kna_waterfx.gf", "sfx/greenblob_waterfx.gf", "sfx/bouillasse.gf"] {
            assert!(matches!(builtin.get(tex), Some(ModernLook::Water(w)) if w.acid), "{tex} should be acid water");
        }
        for tex in [
            "factory/fac_fusion00.gf",
            "factory/fac_waterfx.gf",
            "factory/fac_blob02.gf",
            "factory/fac_red.gf",
            "sfx/redblood_waterfx.gf",
            "tower/tow_waterfx.gf",
            "tower/tow_lava01.gf",
            "tower/tow_waterflow.gf",
            "knagrott/kna_magma.gf",
        ] {
            assert!(matches!(builtin.get(tex), Some(ModernLook::Water(w)) if w.lava), "{tex} should be molten lava");
        }
        for tex in ["sfx/gold02_txy_reflect.gf", "charact/gum_crown.gf"] {
            assert!(matches!(builtin.get(tex), Some(ModernLook::Gold(_))), "{tex} should be reflective gold");
        }
        assert!(matches!(builtin.get("sfx/pink_txy_reflect.gf"), Some(ModernLook::Bubble(b)) if !b.arcane), "Globox 3D bubble should use bubble shader");
        assert!(matches!(builtin.get("sfx/shockwave.gf"), Some(ModernLook::Bubble(b)) if b.arcane), "Hoodsorcerer shield sphere should use arcane bubble shader");
        assert!(matches!(builtin.get("knagrott/kna_spider_mul_effect.gf"), Some(ModernLook::Cobweb(_))), "Knaaren cobweb sheets should use procedural cobweb shader");
        assert!(matches!(builtin.get("factory/fac_tube.gf"), Some(ModernLook::Glass(g)) if g.imperfections > 0.5), "Factory glass tubes should use imperfect refractive glass");
        assert!(builtin.get("sfx/fiol.gf").is_none(), "sfx/fiol.gf is an additive trail sprite, not liquid_glass");
        for tex in ["charact/cagbomb_bottle.gf", "charact/cagoufiole.gf", "maraisbego/mar_glass2.gf"] {
            assert!(matches!(builtin.get(tex), Some(ModernLook::LiquidGlass(_))), "{tex} should use Alyx sloshing liquid_glass shader");
        }
        m.add("[[material]]\ntexture = 'knagrott\\kna_wall.gf'\nkind = 'surface'\npom = 0.04\nsss = 0.5\nwetness = 0.3\ncolor = '#aaff44'\n", "test");
        let Some(ModernLook::Surface(sf)) = m.get("knagrott/kna_wall.gf") else { panic!() };
        assert!((sf.pom - 0.04).abs() < 1e-5 && (sf.sss - 0.5).abs() < 1e-5 && (sf.wetness - 0.3).abs() < 1e-5);
        assert!(matches!(builtin.get("wood/wood_moss.gf"), Some(ModernLook::Shell(sh)) if !sh.velvet && sh.height > 0.3));
        assert!(matches!(builtin.get("maraisbego/raz_carpet1.gf"), Some(ModernLook::Shell(sh)) if sh.velvet));
        assert!(matches!(builtin.get("mountain/mo_snow.gf"), Some(ModernLook::Surface(sf)) if sf.deform > 0.8 && sf.sparkle > 0.8));
        assert!(matches!(builtin.get("lande/lan_waterfx.gf"), Some(ModernLook::Water(_))), "moor waterfall pool should use water shader");
    }

    #[test]
    fn terrain_deformation_is_enabled_exclusively_for_snow() {
        let builtin = ModernMaterials::load(Path::new("/nonexistent"));
        let mut snow_deform_count = 0usize;
        for (tex, look) in &builtin.by_texture {
            if let ModernLook::Surface(sf) = look {
                let is_snow = tex.contains("snow") || tex.contains("neige");
                if is_snow {
                    if sf.deform > 0.0 {
                        snow_deform_count += 1;
                    }
                } else {
                    assert!(
                        sf.deform == 0.0,
                        "non-snow material {tex} must not enable terrain deformation (deform={})",
                        sf.deform
                    );
                }
            }
        }
        assert!(snow_deform_count >= 4, "snow materials must retain terrain deformation, found {snow_deform_count}");
    }
}
