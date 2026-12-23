//! Effects the scripts launch (`LaunchAGO(kind, position, direction,
//! material, value)`), as far as they are done: the two trails that draw
//! Rayman's flying fist. Its character is hidden in the normal power; what
//! shows is the trails it launches every tick (`LaunchAGO(10012, …)` and
//! `LaunchAGO(10014, …)`, macro 0x0f9028 of `YAM_Poing`).
//!
//! As the engine keeps them (read from its code: kinds from 10000 go to a
//! switch of particle classes at 0x4b1420; kind 12 adds at 0x4a8f30, 14 at
//! 0x4a9540, each class with an update and a draw):
//!
//! - A class keeps two trails, picked by the sign of the value (a negative
//!   one picks the second and counts as its opposite), each a ring of 64
//!   points, and one material: the one given when a trail starts empty.
//! - A launch adds a point where it is given, with a life of 300 (new) and
//!   the trail's colour worked out from the value (0 is a pale blue, 1 an
//!   orange: [`trail_color`]).
//! - Each tick a new point becomes 191 and an older one loses a unit a
//!   millisecond; at 0 it is gone. Its half size is [`PUFF`] at
//!   `(255 − life) / 5.1` times the class's scale (1/60 for 12, 1/135 for
//!   14): it swells, then shrinks. Its alpha is `life / 255`.
//! - Between the newest point and the one before, the tick adds points in
//!   line, 4 for a tick of 1/60 s less the newest (so 3; at most 10), whose
//!   life and size are taken in line with the two ends'.
//! - Class 14 draws a square facing the camera at each point (a glow),
//!   class 12 a square across the direction it was launched with.

use std::collections::VecDeque;

use glam::Vec3;
use r3_data::level::memory::Ptr;

/// The size of a point by its age: index `(255 − life) / 5.1`. The engine's
/// table at 0x5aa298.
pub const PUFF: [u8; 51] = [11, 28, 36, 44, 49, 53, 56, 58, 60, 61, 62, 63, 63, 63, 63, 63, 62, 60, 59, 57, 54, 51, 47, 43, 40, 36, 32, 29, 26, 23, 20, 17, 15, 14, 12, 10, 9, 8, 7, 7, 6, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0];

const POINTS: usize = 64;
const NEW: f32 = 300.0;
const BORN: f32 = 191.0;

/// How a trail draws its points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailLook {
    /// Squares facing the camera.
    Facing,
    /// Squares across the direction given at launch.
    Across,
    /// Camera-facing stretched ribbon segment (`axes[0]` = half-vector along segment, `size` = half-width).
    Beam,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrailPoint {
    pub position: Vec3,
    pub life: f32,
    /// Half the side of its square.
    pub size: f32,
    /// The square's half axes for [`TrailLook::Across`], unit length.
    pub axes: [Vec3; 2],
    /// Points in line towards the point before it, nearest first.
    pub between: Vec<Vec3>,
}

impl TrailPoint {
    /// Its alpha, 0..1.
    pub fn alpha(&self) -> f32 {
        alpha(self.life)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Trail {
    /// Oldest first.
    pub points: VecDeque<TrailPoint>,
    /// Red, green, blue, 0..1.
    pub color: [f32; 3],
    /// Where the last launch was.
    head: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrailClass {
    pub kind: i32,
    pub look: TrailLook,
    pub scale: f32,
    /// The visual material it draws with.
    pub material: Option<Ptr>,
    pub trails: [Trail; 2],
}

impl TrailClass {
    fn new(kind: i32, look: TrailLook, scale: f32) -> TrailClass {
        TrailClass { kind, look, scale, material: None, trails: Default::default() }
    }
}

/// A generic 3D billboard effect launched via `LaunchAGO` (arrival swirl,
/// lock-on crosshair, sparks, glows, ripples) and optionally updated/killed by
/// handle (`AGO_GetHandle`, `AGO_ReInit`, `AGO_Kill`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleEffect {
    pub handle: i32,
    pub kind: i32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub material: Option<Ptr>,
    pub size: f32,
    pub color: [f32; 4],
    pub age: f32,
    /// Total elapsed seconds since creation (keeps advancing across `AGO_ReInit`
    /// refreshes for continuous spin/growth animation).
    pub total_age: f32,
    pub lifetime: f32,
    pub persistent: bool,
}

/// A 3D energy beam or tether launched via `LaunchAGO(2021 / 2026 / 10020, start, end, mat, width)`
/// (Hoodsorcerer protection beam + target shield, Teensy Ghost awakening beam, LockJaw lightning).
#[derive(Debug, Clone, PartialEq)]
pub struct BeamEffect {
    pub handle: i32,
    pub kind: i32,
    pub start: Vec3,
    pub end: Vec3,
    pub material: Option<Ptr>,
    pub width: f32,
    pub ttl: f32,
    /// Elapsed seconds this beam has been continuously channelled.
    pub age: f32,
}

/// A volumetric glowing Teensie conjuration burst (`LaunchAGO(3500)` from freed
/// cage Teensies `ODA_mTeenWoodCage` / `SET_mTeensy` / `SET_mTeensyGhost` when
/// materializing a gift/item).
#[derive(Debug, Clone, PartialEq)]
pub struct MagicBurst {
    pub position: Vec3,
    pub age: f32,
    pub duration: f32,
    pub seed: f32,
}

/// An expanding or converging 3D energy/blast shockwave ring (Reflux's
/// Awakening `LaunchAGO(10017)` scepter/arena rings, `10031` lightning ground
/// impact shockwaves, `ALW_mRefluxProj_I1` sky-strike floor telegraphs, and
/// fiery Mach shockwave rings for Shock Rocket and bomb explosions).
#[derive(Debug, Clone, PartialEq)]
pub struct LightningRing {
    pub position: Vec3,
    pub start_radius: f32,
    pub end_radius: f32,
    pub age: f32,
    pub duration: f32,
    pub color: [f32; 3],
    pub seed: f32,
}

/// An expanding 3D refractive shockwave blast with dynamic HDR point light and
/// incandescent glow crest (`lept_15` ship bomb floor detonations and boss
/// soap-bubble shield impact ripples).
#[derive(Debug, Clone, PartialEq)]
pub struct ShockwaveBlast {
    pub position: Vec3,
    pub start_radius: f32,
    pub end_radius: f32,
    pub age: f32,
    pub duration: f32,
    /// HDR tint RGB (`[1.0, 0.62, 0.18]` fiery bomb blast, `[0.68, 0.50, 1.0]` arcane shield bounce).
    pub color: [f32; 3],
    /// Peak dynamic point-light intensity at detonation (`0.0` = no dynamic light).
    pub light_intensity: f32,
    /// Peak dynamic point-light reach radius in world units.
    pub light_radius: f32,
    /// True for full floor bomb detonations (adds glowing embers & vertical flash column).
    pub is_bomb: bool,
    pub seed: f32,
}

/// Protective iridescent soap-bubble dome showing a boss's repel distance
/// (`lept_15` `NIN_m_RefluxLept15.rule[3]`, `25.0u` horizontal repel radius),
/// with live impact flash feedback when the player bumps into it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BossBubbleShield {
    pub center: Vec3,
    pub radius: f32,
    /// Floor elevation (`z`) where the dome meets the arena stone for a crisp perimeter ring.
    pub base_z: f32,
    /// `0..1` flash intensity while the shield is actively repelling the ship.
    pub impact_flash: f32,
    /// World-space contact point on the bubble shell where the ship hit.
    pub impact_point: Vec3,
}

/// A diegetic 3D glowing aura beacon around a powerup can (e.g. `Tower_40`
/// Phase 1: electric-blue glow on LockJaw cans while Reflux's shield is up,
/// fiery-red glow on Heavy Metal Fist cans once his shield shatters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuitBeacon {
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub seed: f32,
}

/// Visual palette / behavior of a dynamic 3D volumetric raymarched effect
/// rendered via `flame.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumetricFxKind {
    /// Blazing fiery orange-gold flame aura or fireball comet (`flame.wgsl` palette 0).
    SolarFire,
    /// Electric turquoise-cyan plasma flare (`flame.wgsl` palette 7).
    CyanPlasma,
    /// Arcane violet-magenta Leptys energy orb / charging vortex (`flame.wgsl` palette 5).
    LeptysArcane,
    /// Expanding fiery explosion fireball (scales up briskly then dissipates, palette 0).
    BlastFireball,
    /// Billowing molten-lit dark explosion smoke plume (`fs_smoke`).
    BlastSmoke,
}

/// A dynamic 3D raymarched volumetric effect (boss fiery sweeps, flying comets,
/// scepter charging vortexes, explosions, and smoke plumes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumetricFx {
    pub position: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub half_height: f32,
    pub kind: VolumetricFxKind,
    pub age: f32,
    pub duration: f32,
    pub seed: f32,
}

/// A 2D HUD sprite launched via `LaunchAGO(125, min_pct, max_pct_alpha, mat, slot)`.
#[derive(Debug, Clone, PartialEq)]
pub struct HudSprite {
    pub handle: i32,
    pub slot: i32,
    pub min_pct: [f32; 2],
    pub max_pct: [f32; 2],
    pub alpha: f32,
    pub material: Option<Ptr>,
    pub ttl: f32,
    /// Set when shown during the current tick so another actor sharing the same
    /// HUD slot (e.g. a second `NIK_mChameleon` Matuvu in `wood_10`) cannot hide
    /// an active reticle on the exact same tick.
    pub shown_this_tick: bool,
}

/// Script-driven cutscene score & combo meter widget (`LaunchAGO(10028)` /
/// `LaunchAGO(10029)`, used by `YAM_GenGratificator` and Murfy's combo
/// tutorial in `intro_15`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CineComboHud {
    /// Screen position in percent (`0..100`, `x` left-to-right, `y` top-to-bottom).
    pub x_pct: f32,
    pub y_pct: f32,
    /// Scale percentage (`20` = normal HUD size, `40` = zoomed-in tutorial demo).
    pub scale: f32,
    /// Animated displayed score points (`0` -> `+50` -> `+50` -> `+50` -> reset).
    pub score: f32,
    /// Pending combo points accumulated during the active combo window.
    pub combo_points: f32,
    /// Combo timer gauge (`0.0..=1.0`, refills on each combo hit).
    pub combo_fill: f32,
    /// Whether the combo timer bar is currently active/visible.
    pub combo_active: bool,
    /// Remaining highlight flash time in seconds when points are awarded.
    pub flash: f32,
    /// Pulsing highlight active (`LaunchAGO(10029, ..., vec(2, 6, 0), ...)`).
    pub pulsing: bool,
}

/// A 3D floating score popup launched via `LaunchAGO(10027, pos, dir, mat, points)`
/// when Rayman collects gems, breaks cages, or defeats enemies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScorePopup {
    pub position: Vec3,
    pub points: i32,
    pub age: f32,
    pub lifetime: f32,
}

/// The effects playing.
#[derive(Debug, Clone, PartialEq)]
pub struct Effects {
    pub trail_classes: [TrailClass; 2],
    /// Short-lived and handle-tracked 3D billboard effects (swirls, lock-on
    /// crosshairs, sparks, impact puffs).
    pub particles: Vec<ParticleEffect>,
    /// Short-lived 3D energy beams (`LaunchAGO(2021 / 2022 / 2026 / 10020)`).
    pub beams: Vec<BeamEffect>,
    /// Expanding 3D volumetric Teensie conjuration bursts (`LaunchAGO(3500)`).
    pub magic_bursts: Vec<MagicBurst>,
    /// Expanding/converging 3D electric shockwave rings (Reflux lightning & shields).
    pub lightning_rings: Vec<LightningRing>,
    /// Live diegetic 3D beacon glows around active Phase 1 suit cans in `Tower_40`.
    pub suit_beacons: Vec<SuitBeacon>,
    /// Dynamic 3D raymarched volumetric boss attacks, fireballs, vortexes & blasts.
    pub volumetric_fx: Vec<VolumetricFx>,
    /// Expanding 3D refractive shockwave blasts & dynamic flash lights (`lept_15` bombs & shield impacts).
    pub shockwaves: Vec<ShockwaveBlast>,
    /// Active boss iridescent soap-bubble repel shields (`lept_15` Reflux 25u bombing-phase barrier).
    pub boss_shields: Vec<BossBubbleShield>,
    /// Current `Tower_40` Phase 3 disappearing-block dissolve stage:
    /// `0.0` = idle, `1.0` = crystallizing stone -> amethyst glass, `2.0` = shattering/dissolving.
    pub arcane_dissolve_stage: f32,
    /// Elapsed effect animation time in seconds (drives beam UV scroll & pulse).
    pub elapsed: f32,
    /// Floating 3D world-space score popups (`LaunchAGO(10027)`).
    pub score_popups: Vec<ScorePopup>,
    /// 2D HUD icons/bars drawn by `LaunchAGO(125, ...)`.
    pub hud_sprites: Vec<HudSprite>,
    /// Active cutscene score & combo meter overlay (`LaunchAGO(10028/10029)`).
    pub cine_combo_hud: Option<CineComboHud>,
    /// Minigame timer/progress gauge (`LaunchAGO(5606)` from `ZHT_BonusInterface`).
    pub bonus_gauge: Option<f32>,
    /// Screen fade amount (`0.0` clear .. `1.0` full black, driven by `LaunchAGO(262, ...)`).
    pub screen_fade: f32,
    pub screen_fade_target: f32,
    pub screen_fade_speed: f32,
    /// Music-reactive screen post-FX strength (`0.0..=1.0`), driven by Teensie
    /// Highway's `LaunchAGO(5011, ...)` / `LaunchAGO(5001, vec(_, _, strength), ...)`.
    pub music_fx_strength: f32,
    /// Visual materials captured from `YAM_Poing.macro[23]` for LockJaw electric shock.
    pub lockjaw_lightning_mat: Option<Ptr>,
    pub lockjaw_spark_mat: Option<Ptr>,
    pub last_handle: i32,
    pub(crate) next_handle: i32,
    /// Launches of kinds not done yet, by kind.
    pub missed: std::collections::BTreeMap<i32, u32>,
}

impl Default for Effects {
    fn default() -> Effects {
        Effects {
            trail_classes: [TrailClass::new(10012, TrailLook::Across, 1.0 / 60.0), TrailClass::new(10014, TrailLook::Facing, 1.0 / 135.0)],
            particles: Vec::new(),
            beams: Vec::new(),
            magic_bursts: Vec::new(),
            lightning_rings: Vec::new(),
            suit_beacons: Vec::new(),
            volumetric_fx: Vec::new(),
            shockwaves: Vec::new(),
            boss_shields: Vec::new(),
            arcane_dissolve_stage: 0.0,
            elapsed: 0.0,
            score_popups: Vec::new(),
            hud_sprites: Vec::new(),
            cine_combo_hud: None,
            bonus_gauge: None,
            screen_fade: 0.0,
            screen_fade_target: 0.0,
            screen_fade_speed: 2.0,
            music_fx_strength: 0.0,
            lockjaw_lightning_mat: None,
            lockjaw_spark_mat: None,
            last_handle: 0,
            next_handle: 1,
            missed: Default::default(),
        }
    }
}

/// A trail's colour for a launch's value (the engine packs it as 0xAARRGGBB).
pub fn trail_color(value: f32) -> [f32; 3] {
    let c = |n: f32| (150 - n as i32) as u8 as f32 / 255.0;
    [c(21.5 * (1.0 - value)), c(25.0 * (1.0 - value) + 59.0 * value), c(92.5 * value)]
}

fn alpha(life: f32) -> f32 {
    (life / 255.0).clamp(0.0, 1.0)
}

/// Half the side of a point of this life, for a class's scale.
pub fn puff_size(life: f32, scale: f32) -> f32 {
    if life <= 0.0 || life > 255.0 {
        return 0.0;
    }
    PUFF[(((255.0 - life) * (1.0 / 5.1)) as usize).min(PUFF.len() - 1)] as f32 * scale
}

/// Two unit axes across `d`: the one of `(−y, x, 0)`, `(0, −z, y)`, `(z, 0,
/// −x)` that is longest, and its cross product with `d`.
fn across(d: Vec3) -> [Vec3; 2] {
    let candidates = [Vec3::new(-d.y, d.x, 0.0), Vec3::new(0.0, -d.z, d.y), Vec3::new(d.z, 0.0, -d.x)];
    let a = candidates.into_iter().max_by(|p, q| p.length_squared().total_cmp(&q.length_squared())).unwrap_or(Vec3::X);
    let a = a.normalize_or(Vec3::X);
    [a, a.cross(d).normalize_or(Vec3::Y)]
}

impl Effects {
    pub(crate) fn alloc_handle(&mut self) -> i32 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        self.last_handle = h;
        h
    }

    /// `LaunchAGO`; false for kinds not done.
    pub fn launch(&mut self, kind: i32, position: Vec3, direction: Vec3, material: Option<Ptr>, value: f32) -> bool {
        if let Some(class) = self.trail_classes.iter_mut().find(|c| c.kind == kind) {
            let (slot, value) = if value < 0.0 { (1, -value) } else { (0, value) };
            let look = class.look;
            if class.trails[slot].points.is_empty() {
                class.material = material;
            }
            let trail = &mut class.trails[slot];
            trail.head = position;
            trail.color = trail_color(value);
            if trail.points.len() == POINTS {
                trail.points.pop_front();
            }
            let axes = if look == TrailLook::Across { across(direction) } else { [Vec3::X, Vec3::Y] };
            trail.points.push_back(TrailPoint { position, life: NEW, size: 0.0, axes, between: Vec::new() });
            self.alloc_handle();
            return true;
        }

        // 2D HUD zoom bar (`LaunchAGO(110, vec(x0,y0,0), vec(x1,y1,alpha), mat, size)`):
        // used by `StdCam.rule[9]` for the first-person look zoom slider bar.
        if kind == 110 {
            let handle = self.alloc_handle();
            const ZOOM_BAR_SLOT: i32 = -110;
            self.hud_sprites.retain(|s| s.slot != ZOOM_BAR_SLOT);
            if direction.z > 0.5 && value > 0.5 {
                let alpha = (direction.z / 255.0).clamp(0.0, 1.0);
                self.hud_sprites.push(HudSprite {
                    handle,
                    slot: ZOOM_BAR_SLOT,
                    min_pct: [position.x, position.y],
                    max_pct: [direction.x, direction.y],
                    alpha,
                    material,
                    ttl: f32::INFINITY,
                    shown_this_tick: true,
                });
            }
            return true;
        }

        // 2D HUD sprite (`LaunchAGO(125, vec(x0,y0,0), vec(x1,y1,alpha), mat, slot)`).
        // Scripts call this once to show (`alpha > 0`) and once with `alpha == 0`
        // to hide, so active sprites persist until explicitly hidden or killed.
        // Do not let a hide call overwrite a sprite that was just shown on the
        // exact same tick by another actor sharing the slot (e.g. multiple
        // `NIK_mChameleon` Matuvus in `wood_10`/`wood_11`/`wood_19` sharing slot 10).
        if kind == 125 {
            let handle = self.alloc_handle();
            let slot = value.round() as i32;
            if direction.z > 0.5 {
                self.hud_sprites.retain(|s| s.slot != slot);
                let alpha = (direction.z / 255.0).clamp(0.0, 1.0);
                self.hud_sprites.push(HudSprite {
                    handle,
                    slot,
                    min_pct: [position.x, position.y],
                    max_pct: [direction.x, direction.y],
                    alpha,
                    material,
                    ttl: f32::INFINITY,
                    shown_this_tick: true,
                });
            } else {
                self.hud_sprites.retain(|s| s.slot != slot || s.shown_this_tick);
            }
            return true;
        }

        // 3D energy beams (`LaunchAGO(2021)` Hoodsorcerer protection beam + shield,
        // `LaunchAGO(2026)` Teensy Ghost awakening beam, `LaunchAGO(10020)` LockJaw
        // electric tether, `LaunchAGO(10999)` LockJaw blue-suit flying fist chain):
        // refreshed every tick while active.
        if kind == 10999 {
            let handle = self.alloc_handle();
            // `YAM_Poing` `macro@fix:0x0f9068` passes `value = -1` for the left
            // fist and `+1` for the right fist; encode the hand slot in `width`'s
            // sign so both chains update independently without stacking.
            let left_hand = value < 0.0;
            self.beams.retain(|b| !(b.kind == 10999 && (b.width < 0.0) == left_hand));
            // On frame 0 (`Int_44 == 0`), `YAM_Poing` passes `vec(0, 0, 0)` as a
            // chain-init reset; do not draw a chain segment to the world origin.
            if direction.length_squared() >= 1e-4 {
                if self.beams.len() >= 96 {
                    self.beams.remove(0);
                }
                self.beams.push(BeamEffect {
                    handle,
                    kind: 10999,
                    start: position,
                    end: direction,
                    material,
                    width: if left_hand { -0.22 } else { 0.22 },
                    ttl: 0.055,
                    age: 0.0,
                });
            }
            return true;
        }
        // Ghost Teensie storm-summoning spirit aura (`LaunchAGO(2022, pos, vec(id, 0, 0), mat, radius)`):
        // In `Rayman3.exe` (`0x4a5a7d`), AGO `2022` spawns localized glowing sparkles (`0x04010000`)
        // jittered around `position` — `direction.x` is an integer emitter tag, NOT a beam target!
        if kind == 2022 {
            let handle = self.alloc_handle();
            let radius = value.abs().clamp(0.4, 2.5) * 0.55;
            let too_soon = self.particles.iter().any(|p| {
                p.kind == 2022 && p.age < 0.045 && p.position.distance_squared(position) < 4.0
            });
            if !too_soon {
                let seed = self.elapsed.to_bits().wrapping_mul(265_443_5761) ^ (handle as u32).wrapping_mul(374_761_393);
                for k in 0..2u32 {
                    let s = seed.wrapping_add(k.wrapping_mul(1_013_904_223));
                    let ang = ((s & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU;
                    let elev = (((s >> 16) & 0xFF) as f32 / 255.0 - 0.35) * 1.4;
                    let r = radius * (0.45 + 0.55 * (((s >> 24) & 0xFF) as f32 / 255.0));
                    let offset = Vec3::new(ang.cos() * r, ang.sin() * r, elev * r);
                    if self.particles.len() >= 256 {
                        self.particles.remove(0);
                    }
                    let col = if k == 0 {
                        [0.62, 0.94, 1.0, 0.92]
                    } else {
                        [0.84, 0.68, 1.0, 0.85]
                    };
                    self.particles.push(ParticleEffect {
                        handle,
                        kind: 2022,
                        position: position + offset,
                        velocity: Vec3::new(offset.x * 0.6, offset.y * 0.6, 0.85 + 0.4 * k as f32),
                        material,
                        size: 0.20 + 0.08 * k as f32,
                        color: col,
                        age: 0.0,
                        lifetime: 0.36,
                        total_age: 0.0,
                        persistent: false,
                    });
                }
            }
            return true;
        }
        if matches!(kind, 2021 | 2025 | 2026 | 10020) {
            // Reflux/storm lightning (`2025`) and Teensy spirit/cage beams (`2026`)
            // occasionally pass zeroed reset vectors on init; only emit a beam when endpoints are distinct.
            let dist_sq = position.distance_squared(direction);
            if matches!(kind, 2025 | 2026) && (dist_sq < 0.04 || dist_sq > 160_000.0) {
                self.alloc_handle();
                return true;
            }
            let width = match kind {
                2021 => (0.34 * value.abs().clamp(0.6, 2.5) * 0.55).clamp(0.22, 0.55),
                2026 => (0.28 * value.abs().clamp(0.6, 2.5) * 0.55).clamp(0.18, 0.48),
                2025 => (0.36 * value.abs().clamp(0.6, 2.5) * 0.55).clamp(0.22, 0.60),
                _ => 0.16,
            };
            // Deduplicate per-frame storm lightning (`2025`) and freed-Teensie magic beams (`2026`)
            // in place so each segment channels cleanly with a stable handle instead of stacking copies.
            if matches!(kind, 2025 | 2026) {
                let merge_r2 = if kind == 2025 { 2.25 } else { 12.25 };
                if let Some(existing) = self.beams.iter_mut().find(|b| {
                    b.kind == kind
                        && b.start.distance_squared(position) < merge_r2
                        && b.end.distance_squared(direction) < merge_r2
                }) {
                    existing.start = position;
                    existing.end = direction;
                    existing.width = width;
                    existing.ttl = 0.065;
                    if material.is_some() {
                        existing.material = material;
                    }
                    self.last_handle = existing.handle;
                    return true;
                }
            }
            let handle = self.alloc_handle();
            if self.beams.len() >= 96 {
                self.beams.remove(0);
            }
            self.beams.push(BeamEffect {
                handle,
                kind,
                start: position,
                end: direction,
                material,
                width,
                ttl: if matches!(kind, 2025 | 2026) { 0.065 } else { 0.055 },
                age: 0.0,
            });
            return true;
        }

        // Screen post-process, camera FX, weather controllers (replaced by modern GPU
        // HDR bloom, SSAO/SSGI, godrays, FXAA, and compute atmospheric particles),
        // and global HUD companions (`4608` paired with `4606`).
        if is_controller_ago(kind) {
            match kind {
                // Teensie Highway `LevelSk8_00` / `LevelSk8_20` music-reactive screen pulse.
                5011 => {
                    self.music_fx_strength = if value > 0.0 { 1.0 } else { 0.0 };
                }
                // Teensie Highway `Levelsk8_10` remanence/bloom pulse (`position.z` = `Float_3` in `0.0..=0.25`).
                5001 => {
                    self.music_fx_strength = if value > 0.0 {
                        (position.z / 0.25).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
                _ => {}
            }
            self.alloc_handle();
            return true;
        }

        // Fairy light motes (`3014` in `intro_20`) and Knaaren desert aura puffs
        // (`3031` in `knaar_*`): throttled per emitter so continuous scripts add
        // atmospheric sparkle without saturating the 256-particle pool.
        if matches!(kind, 3014 | 3031) {
            let min_interval = if kind == 3014 { 0.09 } else { 0.14 };
            let too_soon = self.particles.iter().any(|p| {
                p.kind == kind && p.age < min_interval && p.position.distance_squared(position) < 4.0
            });
            if too_soon || (material.is_none() && position.length_squared() < 1e-3) {
                self.alloc_handle();
                return true;
            }
            let handle = self.alloc_handle();
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            let (size, lifetime, vel, color) = if kind == 3014 {
                (0.22, 0.55, Vec3::new(0.0, 0.0, 0.45), [1.0, 0.95, 0.68, 0.80])
            } else {
                (0.34, 0.42, Vec3::new(0.0, 0.0, 0.30), [0.85, 0.74, 0.58, 0.62])
            };
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position,
                velocity: vel,
                material,
                size,
                color,
                age: 0.0,
                total_age: 0.0,
                lifetime,
                persistent: false,
            });
            return true;
        }

        // Gameplay HUD status widgets (`LaunchAGO(4606)` health/powerup ring,
        // `LaunchAGO(5606)` minigame timer/progress gauge from `ZHT_BonusInterface`).
        if kind == 4606 {
            self.alloc_handle();
            return true;
        }
        if kind == 5606 {
            self.alloc_handle();
            if value > 0.5 && direction.y > 0.0 {
                self.bonus_gauge = Some((direction.x / direction.y).clamp(0.0, 1.0));
            } else {
                self.bonus_gauge = None;
            }
            return true;
        }

        // Floating 3D score popup (`LaunchAGO(10027, pos, dir, mat, points)`):
        // in CPA `mat` is a digit-atlas sprite sheet and `value` is the exact
        // numeric score awarded. Capture it as a typed `ScorePopup` instead of
        // letting it fall through to a raw billboard of the whole sprite sheet.
        if kind == 10027 {
            self.alloc_handle();
            let points = value.round() as i32;
            if points != 0 {
                if self.score_popups.len() >= 32 {
                    self.score_popups.remove(0);
                }
                self.score_popups.push(ScorePopup { position, points, age: 0.0, lifetime: 1.45 });
            }
            return true;
        }

        // Score & combo meter (`LaunchAGO(10028)` & `LaunchAGO(10029)`):
        // `pos = (x_pct, y_pct, scale)`.
        // `dir.x == 2` hides it; `dir.x == 5` sets the absolute displayed score;
        // `dir.x == 0` with `pos.z > 0` shows/scales it and with `dir.z > 0`
        // (and `pos.z == 0`) adds `value` points while keeping the existing scale.
        // `10029` drives the attached combo timer bar (`dir = (0, -1, 0)` starts/refills,
        // `dir = (2, 6, 0)` pulses, `dir = (1, 0, 0)` banks/ends the combo).
        if kind == 10028 {
            self.alloc_handle();
            if direction.x >= 1.5 && direction.x < 4.5 {
                self.cine_combo_hud = None;
            } else if position.z <= 0.5 && direction.z <= 0.5 && direction.x < 4.5 && value.abs() <= 0.01 {
                self.cine_combo_hud = None;
            } else {
                let hud = self.cine_combo_hud.get_or_insert(CineComboHud {
                    x_pct: position.x,
                    y_pct: position.y,
                    scale: if position.z > 0.5 { position.z } else { 20.0 },
                    score: 0.0,
                    combo_points: 0.0,
                    combo_fill: 0.0,
                    combo_active: false,
                    flash: 0.0,
                    pulsing: false,
                });
                hud.x_pct = position.x;
                hud.y_pct = position.y;
                if position.z > 0.5 {
                    hud.scale = position.z;
                }
                if direction.x >= 4.5 {
                    hud.score = value.max(0.0);
                } else if value.abs() > 0.01 {
                    hud.score = (hud.score + value).max(0.0);
                    if value > 0.0 {
                        hud.combo_points += value;
                        hud.combo_fill = 1.0;
                        hud.combo_active = true;
                        hud.flash = 0.65;
                    } else {
                        hud.combo_points = 0.0;
                        hud.combo_fill = 0.0;
                        hud.combo_active = false;
                    }
                }
            }
            return true;
        }
        if kind == 10029 {
            self.alloc_handle();
            if let Some(hud) = &mut self.cine_combo_hud {
                if direction.x >= 1.5 {
                    hud.pulsing = true;
                } else if direction.x >= 0.5 {
                    hud.pulsing = false;
                    hud.combo_active = false;
                    hud.combo_points = 0.0;
                    hud.combo_fill = 0.0;
                } else if direction.y < 0.0 {
                    hud.combo_active = true;
                    hud.combo_fill = 1.0;
                    hud.flash = 0.65;
                }
            }
            return true;
        }

        // Screen fade (`LaunchAGO(262, vec(dir, ...), ..., duration_secs)`):
        // `position.x == 0`: fade in from black to clear over `value` seconds;
        // `position.x != 0` (`+1` or `-1` in `Tower_40` cutscenes): fade to black over `value` seconds.
        if kind == 262 {
            self.alloc_handle();
            let to_black = position.x.abs() >= 0.5;
            if value <= 0.001 {
                self.screen_fade = if to_black { 1.0 } else { 0.0 };
                self.screen_fade_target = self.screen_fade;
            } else {
                if !to_black && self.screen_fade <= 0.01 {
                    self.screen_fade = 1.0;
                }
                self.screen_fade_target = if to_black { 1.0 } else { 0.0 };
                self.screen_fade_speed = 1.0 / value.max(0.05);
            }
            return true;
        }

        // Reflux sky-to-ground lightning strike (`LaunchAGO(10031, ground + (0,0,h), vec(8,0.2,0.3), mat, h)`
        // from `ALW_mRefluxProj_I1.rule[4]`): spawns a dramatic forked sky-to-ground
        // 3D lightning column, twin discharge arc, expanding ground shockwave ring,
        // and crackling impact sparks.
        if kind == 10031 {
            let handle = self.alloc_handle();
            let height = value.abs().clamp(8.0, 45.0);
            let ground = position - Vec3::Z * height;
            let sky = position + Vec3::Z * 4.5;
            if self.beams.len() >= 96 {
                self.beams.remove(0);
            }
            self.beams.push(BeamEffect {
                handle,
                kind: 10031,
                start: sky,
                end: ground,
                material,
                width: 0.68,
                ttl: 0.36,
                age: 0.0,
            });
            // Expanding high-voltage crater shockwave ring at ground impact.
            if self.lightning_rings.len() >= 32 {
                self.lightning_rings.remove(0);
            }
            let seed = self.elapsed.to_bits() as f32 * 0.0001 + position.x * 0.37 + position.y * 0.71;
            self.lightning_rings.push(LightningRing {
                position: ground + Vec3::Z * 0.25,
                start_radius: 0.45,
                end_radius: 4.2,
                age: 0.0,
                duration: 0.42,
                color: [0.55, 0.86, 1.0],
                seed,
            });
            // Radial upward electric spark spray from the strike impact point.
            let base_seed = (handle as u32).wrapping_mul(2_654_435_761)
                ^ ground.x.to_bits().wrapping_mul(2_246_822_519)
                ^ ground.y.to_bits().wrapping_mul(3_266_489_917);
            for k in 0..8u32 {
                let s = base_seed.wrapping_add(k.wrapping_mul(1_013_904_223));
                let f0 = ((s & 0xffff) as f32) / 65535.0;
                let f1 = (((s >> 16) & 0xffff) as f32) / 65535.0;
                let az = (k as f32 / 8.0) * std::f32::consts::TAU + (f0 - 0.5) * 0.4;
                let spd = 3.2 + f1 * 4.8;
                let vel = Vec3::new(az.cos() * spd, az.sin() * spd, 2.5 + f0 * 4.5);
                if self.particles.len() >= 256 {
                    self.particles.remove(0);
                }
                let sh = self.alloc_handle();
                self.particles.push(ParticleEffect {
                    handle: sh,
                    kind: 10998,
                    position: ground + Vec3::new(az.cos() * 0.35, az.sin() * 0.35, 0.35),
                    velocity: vel,
                    material: self.lockjaw_spark_mat.or(material),
                    size: 0.22 + f1 * 0.16,
                    color: if k % 2 == 0 { [0.95, 0.98, 1.0, 0.98] } else { [0.48, 0.78, 1.0, 0.95] },
                    age: 0.0,
                    total_age: 0.0,
                    lifetime: 0.28 + f0 * 0.22,
                    persistent: false,
                });
            }
            self.last_handle = handle;
            return true;
        }

        // Reflux Phase 3 Leptys mega lightning beam (`LaunchAGO(10032, start, sighting * 50, mat, 2.0)`):
        // channels a huge 50-unit crackling 3D lightning conduit along `direction`.
        if kind == 10032 {
            let len = direction.length();
            if len < 0.25 {
                self.alloc_handle();
                return true;
            }
            let end = position + direction;
            let width = (value.abs().clamp(0.8, 4.0) * 0.42).clamp(0.50, 1.45);
            if let Some(existing) = self.beams.iter_mut().find(|b| b.kind == 10032 && b.start.distance_squared(position) < 64.0) {
                existing.start = position;
                existing.end = end;
                existing.width = width;
                existing.ttl = 0.24;
                if material.is_some() {
                    existing.material = material;
                }
                self.last_handle = existing.handle;
                return true;
            }
            let handle = self.alloc_handle();
            if self.beams.len() >= 96 {
                self.beams.remove(0);
            }
            self.beams.push(BeamEffect {
                handle,
                kind: 10032,
                start: position,
                end,
                material,
                width,
                ttl: 0.24,
                age: 0.0,
            });
            if self.lightning_rings.len() >= 32 {
                self.lightning_rings.remove(0);
            }
            self.lightning_rings.push(LightningRing {
                position,
                start_radius: 0.8,
                end_radius: 4.5,
                age: 0.0,
                duration: 0.34,
                color: [0.68, 0.56, 1.0],
                seed: handle as f32 * 1.19,
            });
            return true;
        }

        // Lock-on target reticle (`LaunchAGO(10005)` outer ring, `LaunchAGO(10033)`
        // inner crosshair/curve arrows): emitted every frame by Rayman while aiming
        // at or locked onto a target; refresh in place with a short TTL so it tracks
        // cleanly without leaving ghost trails.
        if matches!(kind, 10005 | 10033) {
            let size = (value.abs().max(0.5) * if kind == 10005 { 0.36 } else { 0.28 }).clamp(0.35, 1.4);
            let color = if kind == 10005 { [1.0, 0.92, 0.35, 0.92] } else { [1.0, 0.5, 0.25, 0.95] };
            if let Some(existing) = self.particles.iter_mut().find(|p| p.kind == kind) {
                existing.position = position;
                existing.age = 0.0;
                existing.size = size;
                existing.color = color;
                if material.is_some() {
                    existing.material = material;
                }
                self.last_handle = existing.handle;
                return true;
            }
            let handle = self.alloc_handle();
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position,
                velocity: Vec3::ZERO,
                material,
                size,
                color,
                age: 0.0,
                total_age: 0.0,
                lifetime: 0.08,
                persistent: false,
            });
            return true;
        }

        // Pickup glow aura (`LaunchAGO(7008, pos, vec(w, h, wobble), mat, alpha)`):
        // called every frame by active `NIK_mPickup` actors; refresh any nearby
        // glow instead of stacking duplicates.
        if kind == 7008 {
            let glow_pos = position + Vec3::Z * (direction.y.max(0.4) * 0.35);
            let size = direction.x.max(direction.y).clamp(0.4, 2.5) * 0.45;
            let alpha = if value > 1.0 { (value / 255.0).clamp(0.25, 0.9) } else { value.clamp(0.25, 0.9) };
            if let Some(existing) = self.particles.iter_mut().find(|p| p.kind == 7008 && p.position.distance_squared(glow_pos) < 0.25) {
                existing.position = glow_pos;
                existing.age = 0.0;
                existing.size = size;
                existing.color[3] = alpha;
                if material.is_some() {
                    existing.material = material;
                }
                self.last_handle = existing.handle;
                return true;
            }
            let handle = self.alloc_handle();
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position: glow_pos,
                velocity: Vec3::ZERO,
                material,
                size,
                color: [1.0, 0.96, 0.85, alpha],
                age: 0.0,
                total_age: 0.0,
                lifetime: 0.22,
                persistent: false,
            });
            return true;
        }

        // Smoke / dust burst (`LaunchAGO(10026, pos, dir, mat, scale)`): used
        // when breaking garden gnomes (`Mic_mCrateToBreak`), crates, and doors
        // (`NIN_m_SwapSpoDoor`). Spawn a lively cluster of rising, expanding
        // smoke puffs around the impact point.
        if kind == 10026 {
            let handle = self.alloc_handle();
            let scale = value.abs().clamp(0.8, 5.0);
            let count = 9usize;
            for i in 0..count {
                if self.particles.len() >= 256 {
                    self.particles.remove(0);
                }
                let angle = i as f32 * 2.399_963_2 + position.x * 0.7 + position.y * 0.5;
                let ring = (i % 3) as f32;
                let layer = (i / 3) as f32;
                let r = (0.14 + 0.16 * ring) * (scale * 0.45);
                let offset = Vec3::new(angle.cos() * r, angle.sin() * r, (layer - 0.6) * 0.22 * (scale * 0.45));
                let out_speed = (0.75 + 0.35 * ring) * (scale * 0.45);
                let up_speed = (0.65 + 0.30 * layer) * (scale * 0.45);
                let vel = Vec3::new(angle.cos() * out_speed, angle.sin() * out_speed, up_speed);
                let puff_size = (0.26 + 0.08 * ring) * scale;
                let lifetime = 0.65 + 0.14 * layer + 0.05 * ring;
                let h = if i == 0 { handle } else { self.alloc_handle() };
                self.particles.push(ParticleEffect {
                    handle: h,
                    kind,
                    position: position + offset,
                    velocity: vel,
                    material,
                    size: puff_size,
                    color: [0.95, 0.94, 0.90, 0.85],
                    age: 0.0,
                    total_age: 0.0,
                    lifetime,
                    persistent: false,
                });
            }
            self.last_handle = handle;
            return true;
        }

        // Globox drunk rising bubbles (`LaunchAGO(9, pos, dir, mat, val)` from
        // `Mic_mGlobox` `macro@lvl:0x2e4d30` after drinking plum juice).
        if kind == 9 {
            let handle = self.alloc_handle();
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            let phase = position.x * 1.7 + position.y * 2.3 + self.next_handle as f32 * 1.13;
            let drift = Vec3::new(phase.cos() * 0.28, phase.sin() * 0.28, 0.95 + (phase * 0.7).sin().abs() * 0.45);
            let sz = (0.18 + (phase * 1.3).sin().abs() * 0.14) * value.abs().clamp(0.6, 1.6);
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position: position + Vec3::new(phase.sin() * 0.25, phase.cos() * 0.25, 0.0),
                velocity: drift,
                material,
                size: sz,
                color: [0.88, 0.96, 1.0, 0.78],
                age: 0.0,
                total_age: 0.0,
                lifetime: 1.55,
                persistent: false,
            });
            return true;
        }

        // Waterfall splash & expanding water surface ripple rings
        // (`LaunchAGO(7005, wp, dir, mat, val)` called from `LevelMoor_00.reflex[0]`
        // at every waterfall foot): throttle per emitter so rings expand smoothly
        // flat across the water surface instead of stacking into bright white blobs.
        if kind == 7005 {
            let too_soon = self.particles.iter().any(|p| {
                p.kind == 7005 && p.age < 0.38 && p.position.distance_squared(position) < 2.25
            });
            if too_soon {
                return true;
            }
            let handle = self.alloc_handle();
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position: position + Vec3::new(0.0, 0.0, 0.06),
                velocity: Vec3::ZERO,
                material,
                size: 0.45,
                color: [0.78, 0.93, 1.0, 0.36],
                age: 0.0,
                total_age: 0.0,
                lifetime: 1.15,
                persistent: false,
            });
            return true;
        }

        // Green Vortex suit tornado projectile (`LaunchAGO(10022, pos, dir, mat, val)`
        // from `YAM_Poing` when `global.Int_0 == 0`): tracked by handle and refreshed
        // every frame via `AGO_ReInit`, then automatically fades out and despawns
        // once `YAM_Poing` finishes its flight (without calling `AGO_Kill`).
        if kind == 10022 {
            let handle = self.alloc_handle();
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            let scale = 1.0 + value.abs().clamp(0.0, 1.0) * 0.35;
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position,
                velocity: Vec3::ZERO,
                material,
                size: scale,
                color: [0.42, 1.0, 0.56, 0.92],
                age: 0.0,
                total_age: 0.0,
                lifetime: 0.16,
                persistent: false,
            });
            return true;
        }

        // Animated 4x4 flipbook jetpack & exhaust flames (`LaunchAGO(10010, pos, dir, mat, val)`
        // using `sfx/ago_steamfire.tga`): emitted underneath flying Hoodstormers (`NIN_m_NewStic`,
        // `val == 1.0` every 8 ticks) and from Shoe Kart (`Mic_mRayKart`, `val == 0.1..0.2` every
        // boost tick). Plays through the 15 active fire frames (0..=14) as puffs advect along `dir`.
        if kind == 10010 {
            let is_jetpack = value.abs() >= 0.5;
            let min_interval = if is_jetpack { 0.05 } else { 0.030 };
            let too_soon = self.particles.iter().any(|p| {
                p.kind == 10010 && p.age < min_interval && p.position.distance_squared(position) < 1.44
            });
            if too_soon {
                return true;
            }
            let first_handle = self.alloc_handle();
            let seed = (first_handle as u32)
                .wrapping_mul(2654435761)
                ^ position.x.to_bits().wrapping_mul(2246822519)
                ^ position.y.to_bits().wrapping_mul(3266489917);
            let count = if is_jetpack { 2 } else { 1 };
            let dir_n = direction.normalize_or_zero();
            for i in 0..count {
                if self.particles.len() >= 256 {
                    self.particles.remove(0);
                }
                let h = if i == 0 { first_handle } else { self.alloc_handle() };
                let s = seed.wrapping_add((i as u32).wrapping_mul(0x9e3779b9));
                let f0 = ((s & 0xffff) as f32) / 65535.0;
                let f1 = (((s >> 16) & 0xffff) as f32) / 65535.0;
                let f2 = ((s.rotate_left(9) & 0xffff) as f32) / 65535.0;
                let ang = f0 * std::f32::consts::TAU;
                let spread = if is_jetpack { 0.10 + f1 * 0.16 } else { 0.04 + f1 * 0.09 };
                let offset = if is_jetpack {
                    Vec3::new(ang.cos() * spread, ang.sin() * spread, -0.35 - f2 * 0.25)
                } else {
                    Vec3::new(ang.cos() * spread, ang.sin() * spread, (f2 - 0.3) * 0.12)
                };
                let vel = if is_jetpack {
                    // Downward hovering jet thrust mixed with gentle backward exhaust & curl.
                    dir_n * (1.2 + f1 * 1.1) + Vec3::new(ang.cos() * 0.45, ang.sin() * 0.45, -1.6 - f2 * 0.9)
                } else {
                    // Crisp backward Shoe Kart exhaust flame shooting out the tailpipe.
                    dir_n * (3.0 + f1 * 1.8) + Vec3::new(ang.cos() * 0.35, ang.sin() * 0.35, 0.45 + f2 * 0.55)
                };
                let sz = if is_jetpack {
                    0.40 + f2 * 0.22
                } else {
                    0.24 + value.abs().clamp(0.0, 0.5) * 0.45 + f2 * 0.14
                };
                let lifetime = if is_jetpack { 0.42 + f0 * 0.16 } else { 0.32 + f0 * 0.14 };
                self.particles.push(ParticleEffect {
                    handle: h,
                    kind,
                    position: position + offset,
                    velocity: vel,
                    material,
                    size: sz,
                    color: [1.0, 0.92, 0.78, 0.95],
                    age: if i > 0 { 0.04 } else { 0.0 },
                    total_age: 0.0,
                    lifetime,
                    persistent: false,
                });
            }
            self.last_handle = first_handle;
            return true;
        }

        // Underwater swimming bubbles (`LaunchAGO(10024)` / `LaunchAGO(27)` called
        // every frame by `YLT_RaymanModel.rule[49]` and `Levelmoor_19.rule[4]`):
        // throttle per emitter and release small clusters of buoyant, varied-size
        // rising bubbles instead of a stationary high-frequency stream of clones.
        if kind == 10024 || kind == 27 {
            let min_interval = if kind == 10024 { 0.11 } else { 0.16 };
            let too_soon = self.particles.iter().any(|p| {
                p.kind == kind && p.age < min_interval && p.position.distance_squared(position) < 9.0
            });
            if too_soon {
                return true;
            }
            let first_handle = self.alloc_handle();
            let seed = (first_handle as u32)
                .wrapping_mul(2654435761)
                ^ (position.x.to_bits().wrapping_mul(2246822519))
                ^ (position.y.to_bits().wrapping_mul(3266489917));
            let count = if kind == 10024 {
                1 + ((seed >> 3) % 3) as usize // 1..=3 organic bubbles per burst
            } else {
                1 + ((seed >> 5) % 2) as usize // 1..=2 ambient body bubbles
            };
            for i in 0..count {
                if self.particles.len() >= 256 {
                    self.particles.remove(0);
                }
                let h = if i == 0 { first_handle } else { self.alloc_handle() };
                let s = seed.wrapping_add((i as u32).wrapping_mul(0x9e3779b9));
                let f0 = ((s & 0xffff) as f32) / 65535.0;
                let f1 = (((s >> 16) & 0xffff) as f32) / 65535.0;
                let f2 = ((s.rotate_left(7) & 0xffff) as f32) / 65535.0;
                let angle = f0 * std::f32::consts::TAU;
                let scatter_r = 0.06 + f1 * 0.22;
                let offset = Vec3::new(angle.cos() * scatter_r, angle.sin() * scatter_r, (f2 - 0.45) * 0.20);
                let drift = Vec3::new(
                    (angle + 1.1).cos() * (0.10 + f2 * 0.22),
                    (angle + 1.1).sin() * (0.10 + f2 * 0.22),
                    0.90 + f1 * 0.85,
                );
                let sz = if kind == 10024 {
                    0.055 + f2 * 0.11
                } else {
                    0.045 + f2 * 0.085
                };
                let lifetime = 0.85 + f0 * 0.65;
                let alpha = 0.54 + f1 * 0.22;
                self.particles.push(ParticleEffect {
                    handle: h,
                    kind,
                    position: position + offset,
                    velocity: drift,
                    material,
                    size: sz,
                    color: [0.84, 0.96, 1.0, alpha],
                    age: 0.0,
                    total_age: 0.0,
                    lifetime,
                    persistent: false,
                });
            }
            self.last_handle = first_handle;
            return true;
        }

        // Rising billowing vapor / splash / potion-trail puffs (`LaunchAGO(45)`
        // used by `SET_mPotion` flying globs & cauldron splashes, cages, etc.).
        if kind == 45 {
            let first_handle = self.alloc_handle();
            let seed = (first_handle as u32)
                .wrapping_mul(2654435761)
                ^ position.x.to_bits().wrapping_mul(2246822519)
                ^ position.y.to_bits().wrapping_mul(3266489917);
            let f0 = ((seed & 0xffff) as f32) / 65535.0;
            let f1 = (((seed >> 16) & 0xffff) as f32) / 65535.0;
            let angle = f0 * std::f32::consts::TAU;
            let scale_arg = value.abs().clamp(0.25, 2.5);
            let size = 0.24 + scale_arg * 0.28;
            let lifetime = 0.38 + f1 * 0.20;
            let vel = Vec3::new(angle.cos() * (0.35 + f1 * 0.45), angle.sin() * (0.35 + f1 * 0.45), 0.75 + f0 * 0.65);
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            self.particles.push(ParticleEffect {
                handle: first_handle,
                kind,
                position,
                velocity: vel,
                material,
                size,
                color: [0.95, 1.0, 0.90, 0.88],
                age: 0.0,
                total_age: 0.0,
                lifetime,
                persistent: false,
            });
            self.last_handle = first_handle;
            return true;
        }

        // Freed Teensie conjuration starburst (`LaunchAGO(3500, gift_pos, vec(ms, 1, count), mat, scale)`):
        // track as a volumetric 3D magic burst for Modern mode while still emitting the
        // legacy billboard for Classic mode.
        if kind == 3500 && direction.x >= 500.0 {
            if self.magic_bursts.len() >= 16 {
                self.magic_bursts.remove(0);
            }
            let seed = (position.x * 1.73 + position.y * 2.41 + position.z * 0.97 + self.elapsed * 3.1).sin() * 100.0;
            self.magic_bursts.push(MagicBurst {
                position: position + Vec3::Z * 0.55,
                age: 0.0,
                duration: (direction.x / 1000.0).clamp(1.0, 2.2),
                seed,
            });
        } else if kind == 3500 {
            // Balloon / prop shatter burst (`NIN_m_BallonManager` passes `vec(150, 1.5, 10)`
            // with opaque `op=2` `charact\cag_ballon.tga` whose unused corners are solid black).
            // Emit tumbling, gravity-falling golden-yellow rubber shreds (`material: None`,
            // rendered via the alpha-blended torn-flake material with zero black background).
            let first_handle = self.alloc_handle();
            let count = (direction.z.round() as usize).clamp(8, 16);
            let scale_mul = value.abs().clamp(0.4, 2.0);
            let base_seed = (first_handle as u32).wrapping_mul(2_654_435_761)
                ^ position.x.to_bits().wrapping_mul(2_246_822_519)
                ^ position.y.to_bits().wrapping_mul(3_266_489_917);
            for i in 0..count {
                let s = base_seed.wrapping_add((i as u32).wrapping_mul(1_013_904_223));
                let f0 = ((s & 0xffff) as f32) / 65535.0;
                let f1 = (((s >> 16) & 0xffff) as f32) / 65535.0;
                let s2 = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let f2 = ((s2 & 0xffff) as f32) / 65535.0;
                let az = (i as f32 / count as f32) * std::f32::consts::TAU + (f0 - 0.5) * 0.55;
                let speed_xy = (2.1 + f1 * 3.1) * scale_mul;
                let speed_z = (1.4 + f2 * 2.8) * scale_mul;
                let vel = Vec3::new(az.cos() * speed_xy, az.sin() * speed_xy, speed_z);
                let jitter = Vec3::new(az.cos(), az.sin(), (f2 - 0.35) * 1.1) * (0.18 * scale_mul);
                let color = match i % 3 {
                    0 => [1.0, 0.80, 0.22, 0.96],
                    1 => [0.98, 0.66, 0.16, 0.94],
                    _ => [1.0, 0.91, 0.52, 0.92],
                };
                if self.particles.len() >= 256 {
                    self.particles.remove(0);
                }
                let h = if i == 0 { first_handle } else { self.alloc_handle() };
                self.particles.push(ParticleEffect {
                    handle: h,
                    kind: 3500,
                    position: position + jitter,
                    velocity: vel,
                    material: None,
                    size: (0.11 + f0 * 0.11) * scale_mul,
                    color,
                    age: 0.0,
                    total_age: 0.0,
                    lifetime: 0.48 + f1 * 0.36,
                    persistent: false,
                });
            }
            self.last_handle = first_handle;
            return true;
        }
        // `ODA_mTeenWoodCage` / `SET_mTeensy` passes parameter vectors `(1, 2, 0)` with
        // zero direction to `LaunchAGO(50)` — not a world position.
        if kind == 50 && position.length_squared() < 16.0 && direction.length_squared() < 1e-4 {
            self.alloc_handle();
            return true;
        }

        // 3D billboard particles: arrival swirls (55, 68, 105), sparkles/auras
        // (0, 2, 7, 30, 50, 60, 69, 10021, 10025), explosions/sparks/dust/fire jets.
        if let Some((size, lifetime, color)) = particle_spec(kind, value) {
            let handle = self.alloc_handle();
            // Skip zero-origin controller resets that provide no material or world position.
            if material.is_none() && position.length_squared() < 1e-3 {
                return true;
            }
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            let vel = if matches!(kind, 5 | 11 | 26 | 28 | 55 | 68 | 105) {
                Vec3::new(0.0, 0.0, 0.6)
            } else if matches!(kind, 176 | 177 | 178) {
                direction.clamp_length_max(4.0) + Vec3::new(0.0, 0.0, 0.5)
            } else {
                Vec3::ZERO
            };
            self.particles.push(ParticleEffect {
                handle,
                kind,
                position,
                velocity: vel,
                material,
                size,
                color,
                age: 0.0,
                total_age: 0.0,
                lifetime,
                persistent: false,
            });
            return true;
        }

        *self.missed.entry(kind).or_default() += 1;
        false
    }

    /// `AGO_ReInit(handle, kind, pos, dir, mat, val)`: moves/refreshes an
    /// active handle-tracked effect (Vortex tornadoes, lock-on crosshairs, beams).
    /// Refreshes a short TTL rather than marking permanent so projectiles that
    /// die without calling `AGO_Kill` (like `YAM_Poing`'s Vortex tornado 10022)
    /// dissolve and despawn cleanly instead of getting stuck in mid-air.
    pub fn reinit(&mut self, handle: i32, kind: i32, position: Vec3, _direction: Vec3, material: Option<Ptr>, value: f32) {
        if is_controller_ago(kind) {
            return;
        }
        let refresh_ttl = if kind == 10022 { 0.14 } else { 0.18 };
        if let Some(p) = self.particles.iter_mut().find(|p| p.handle == handle) {
            p.position = position;
            p.velocity = Vec3::ZERO;
            p.age = 0.0;
            p.lifetime = refresh_ttl;
            if kind == 10022 {
                p.size = 1.0 + value.abs().clamp(0.0, 1.0) * 0.35;
            }
            if material.is_some() {
                p.material = material;
            }
            p.persistent = false;
            return;
        }
        if let Some(s) = self.hud_sprites.iter_mut().find(|s| s.handle == handle) {
            s.min_pct = [position.x, position.y];
            s.max_pct = [_direction.x, _direction.y];
            s.ttl = 0.12;
            if material.is_some() {
                s.material = material;
            }
            return;
        }
        // If the handle wasn't created yet (or was recycled), spawn a short-TTL
        // particle under that handle so it tracks cleanly while refreshed and
        // despawns once refreshes stop.
        let (size, lifetime, color) = if kind == 10022 {
            (1.0 + value.abs().clamp(0.0, 1.0) * 0.35, refresh_ttl, [0.42, 1.0, 0.56, 0.92])
        } else {
            particle_spec(kind, value).unwrap_or((0.45, refresh_ttl, [1.0, 0.9, 0.4, 0.9]))
        };
        self.particles.push(ParticleEffect {
            handle,
            kind,
            position,
            velocity: Vec3::ZERO,
            material,
            size,
            color,
            age: 0.0,
            total_age: 0.0,
            lifetime: lifetime.min(refresh_ttl),
            persistent: false,
        });
    }

    /// Emits crackling LockJaw electric shock lightning (`kind = 10998`) and
    /// radial electric sparks along an active grappled chain (`YAM_Poing.rule[8]`
    /// with `Boolean_8 == true`).
    pub fn emit_lockjaw_lightning(&mut self, start: Vec3, end: Vec3, left_hand: bool) {
        let handle = self.alloc_handle();
        let prev_age = self
            .beams
            .iter()
            .find(|b| b.kind == 10998 && (b.width < 0.0) == left_hand)
            .map_or(0.0, |b| b.age);
        self.beams.retain(|b| !(b.kind == 10998 && (b.width < 0.0) == left_hand));
        if self.beams.len() >= 96 {
            self.beams.remove(0);
        }
        self.beams.push(BeamEffect {
            handle,
            kind: 10998,
            start,
            end,
            material: self.lockjaw_lightning_mat,
            width: if left_hand { -0.24 } else { 0.24 },
            ttl: 0.07,
            age: prev_age,
        });
        // Throttle electric spark bursts (~25 Hz) so sparks crackle richly around
        // the electrocuted enemy and along the chain without flooding the pool.
        let recent_spark = self
            .particles
            .iter()
            .any(|p| p.kind == 10998 && p.age < 0.04 && p.position.distance_squared(end) < 9.0);
        if !recent_spark {
            let base_seed = self.elapsed.to_bits().wrapping_mul(2_654_435_761)
                ^ (handle as u32).wrapping_mul(374_761_393);
            for k in 0..3u32 {
                let s = base_seed.wrapping_add(k.wrapping_mul(1_013_904_223));
                let f0 = ((s & 0xffff) as f32) / 65535.0;
                let f1 = (((s >> 16) & 0xffff) as f32) / 65535.0;
                let s2 = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let f2 = ((s2 & 0xffff) as f32) / 65535.0;
                let az = f0 * std::f32::consts::TAU;
                let elev = (f1 - 0.30) * 1.9;
                let dir = Vec3::new(az.cos() * elev.cos(), az.sin() * elev.cos(), elev.sin()).normalize_or(Vec3::Z);
                // 2 sparks burst directly off the shocked enemy, 1 snaps mid-chain.
                let origin = if k < 2 {
                    end + dir * 0.35
                } else {
                    start.lerp(end, 0.25 + f2 * 0.60)
                };
                let speed = 2.6 + f2 * 3.4;
                let color = if k == 0 {
                    [0.92, 0.99, 1.0, 0.98]
                } else {
                    [0.32, 0.88, 1.0, 0.95]
                };
                if self.particles.len() >= 256 {
                    self.particles.remove(0);
                }
                let sh = self.alloc_handle();
                self.particles.push(ParticleEffect {
                    handle: sh,
                    kind: 10998,
                    position: origin,
                    velocity: dir * speed,
                    material: self.lockjaw_spark_mat,
                    size: 0.16 + f0 * 0.14,
                    color,
                    age: 0.0,
                    total_age: 0.0,
                    lifetime: 0.20 + f1 * 0.18,
                    persistent: false,
                });
            }
        }
    }

    /// Emits crackling 3D electric corona whips radiating off Reflux's scepter,
    /// crystal back, or charged fists (`YAM_mRefluxTow40` `LaunchAGO(55)`).
    pub fn emit_reflux_corona(&mut self, position: Vec3, scale: f32, material: Option<Ptr>) {
        // Throttle per emitter (~11 Hz) so continuous per-frame calls produce crisp
        // dancing electric tendrils instead of flooding the pool.
        let recent = self.beams.iter().any(|b| {
            b.kind == 10035 && b.age < 0.085 && b.start.distance_squared(position) < 4.0
        });
        if recent {
            self.alloc_handle();
            return;
        }
        let first_handle = self.alloc_handle();
        let base_seed = self.elapsed.to_bits().wrapping_mul(2_654_435_761)
            ^ (first_handle as u32).wrapping_mul(374_761_393);
        let reach = (scale.abs() * 0.52).clamp(1.6, 4.2);
        for k in 0..2u32 {
            let s = base_seed.wrapping_add(k.wrapping_mul(1_013_904_223));
            let az = ((s & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
            let el = ((((s >> 16) & 0xffff) as f32 / 65535.0) - 0.30) * 1.55;
            let dir = Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()).normalize_or(Vec3::Z);
            let len = reach * (0.65 + 0.50 * (((s >> 24) & 0xff) as f32 / 255.0));
            if self.beams.len() >= 96 {
                self.beams.remove(0);
            }
            let bh = if k == 0 { first_handle } else { self.alloc_handle() };
            self.beams.push(BeamEffect {
                handle: bh,
                kind: 10035,
                start: position,
                end: position + dir * len,
                material,
                width: (0.18 + scale.abs() * 0.025).clamp(0.18, 0.36),
                ttl: 0.16,
                age: 0.0,
            });
        }
        self.last_handle = first_handle;
    }

    /// Emits an expanding 3D electric shockwave ring and perimeter arcs for
    /// Reflux's scepter channel (`rule[12]`) and Phase 3 barrier (`rule[24]`, `LaunchAGO(10017)`).
    pub fn emit_reflux_ring(&mut self, position: Vec3, radius: f32, material: Option<Ptr>) {
        let r = radius.abs().clamp(0.9, 30.0);
        let min_interval = if r > 8.0 { 0.24 } else { 0.10 };
        let recent = self.lightning_rings.iter().any(|ring| {
            ring.age < min_interval && ring.position.distance_squared(position) < 9.0
        });
        if recent {
            self.alloc_handle();
            return;
        }
        let handle = self.alloc_handle();
        if self.lightning_rings.len() >= 32 {
            self.lightning_rings.remove(0);
        }
        self.lightning_rings.push(LightningRing {
            position,
            start_radius: (r * 0.45).max(0.5),
            end_radius: r,
            age: 0.0,
            duration: if r > 8.0 { 0.55 } else { 0.30 },
            color: if r > 8.0 { [0.68, 0.54, 1.0] } else { [0.45, 0.84, 1.0] },
            seed: handle as f32 * 1.41,
        });
        // Add 2 crackling lightning arcs leaping along the energized perimeter.
        let s = (handle as u32).wrapping_mul(2_654_435_761) ^ self.elapsed.to_bits();
        let a0 = ((s & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
        let arc_r = r.min(6.5);
        for k in 0..2u32 {
            let ang1 = a0 + k as f32 * std::f32::consts::PI;
            let ang2 = ang1 + 1.15;
            let p0 = position + Vec3::new(ang1.cos() * arc_r, ang1.sin() * arc_r, 0.15);
            let p1 = position + Vec3::new(ang2.cos() * arc_r, ang2.sin() * arc_r, -0.15);
            if self.beams.len() >= 96 {
                self.beams.remove(0);
            }
            let bh = self.alloc_handle();
            self.beams.push(BeamEffect {
                handle: bh,
                kind: 10035,
                start: p0,
                end: p1,
                material,
                width: 0.24,
                ttl: 0.15,
                age: 0.0,
            });
        }
        self.last_handle = handle;
    }

    /// Emits crackling 3D ground-hugging lightning tendrils for an active
    /// `ALW_mRefluxProj_I1` ground lightning crawler (`Int_0 == 1`).
    pub fn emit_reflux_ground_crawler(&mut self, position: Vec3, heading: Vec3) {
        let recent = self.beams.iter().any(|b| {
            b.kind == 10035 && b.age < 0.05 && b.start.distance_squared(position) < 2.5
        });
        if recent {
            return;
        }
        let handle = self.alloc_handle();
        let fwd = Vec3::new(heading.x, heading.y, 0.0).normalize_or(Vec3::X);
        let side = Vec3::new(-fwd.y, fwd.x, 0.0);
        let s = (handle as u32).wrapping_mul(2_654_435_761) ^ self.elapsed.to_bits();
        let lat = (((s & 0xffff) as f32 / 65535.0) - 0.5) * 1.4;
        let p0 = position - fwd * 1.1 + Vec3::Z * 0.28;
        let p1 = position + fwd * 1.4 + side * lat + Vec3::Z * 0.42;
        if self.beams.len() >= 96 {
            self.beams.remove(0);
        }
        self.beams.push(BeamEffect {
            handle,
            kind: 10035,
            start: p0,
            end: p1,
            material: self.lockjaw_lightning_mat,
            width: 0.28,
            ttl: 0.14,
            age: 0.0,
        });
    }

    /// Emits a converging electric target ring on the arena floor right before
    /// an `ALW_mRefluxProj_I1` sky lightning strike (`Int_0 == 2`, `rule[4]`) hits.
    pub fn emit_reflux_strike_telegraph(&mut self, ground_pos: Vec3) {
        let recent = self.lightning_rings.iter().any(|ring| {
            ring.age < 0.22 && ring.position.distance_squared(ground_pos) < 2.0
        });
        if recent {
            return;
        }
        let handle = self.alloc_handle();
        if self.lightning_rings.len() >= 32 {
            self.lightning_rings.remove(0);
        }
        self.lightning_rings.push(LightningRing {
            position: ground_pos + Vec3::Z * 0.20,
            start_radius: 2.3,
            end_radius: 0.35,
            age: 0.0,
            duration: 0.32,
            color: [0.76, 0.52, 1.0],
            seed: handle as f32 * 0.97,
        });
    }

    /// Emits or refreshes a dynamic 3D volumetric raymarched effect (fireball,
    /// plasma comet, arcane charge vortex, or smoke plume) with spatial dedup so
    /// per-tick boss emitters never flood the pool.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_volumetric_fx(
        &mut self,
        position: Vec3,
        velocity: Vec3,
        radius: f32,
        half_height: f32,
        kind: VolumetricFxKind,
        duration: f32,
        dedup_radius: f32,
    ) {
        if dedup_radius > 0.0 {
            let r2 = dedup_radius * dedup_radius;
            if let Some(existing) = self
                .volumetric_fx
                .iter_mut()
                .find(|v| v.kind == kind && v.position.distance_squared(position) < r2)
            {
                existing.position = position;
                existing.velocity = velocity;
                existing.radius = radius;
                existing.half_height = half_height;
                existing.age = 0.0;
                existing.duration = duration;
                return;
            }
        }
        let handle = self.alloc_handle();
        if self.volumetric_fx.len() >= 64 {
            self.volumetric_fx.remove(0);
        }
        let seed = (handle as f32 * 1.618_034 + position.x * 0.13 + position.y * 0.29).rem_euclid(97.0);
        self.volumetric_fx.push(VolumetricFx {
            position,
            velocity,
            radius,
            half_height,
            kind,
            age: 0.0,
            duration: duration.max(0.05),
            seed,
        });
    }

    /// Emits a dramatic multi-layered 3D volumetric explosion (expanding fiery
    /// fireball + rising smoke plume + blazing shockwave ring + radial sparks)
    /// for Reflux scepter blasts, `lept_15` mines/bombs, and ship impacts.
    pub fn emit_volumetric_explosion(&mut self, position: Vec3, scale: f32, arcane: bool) {
        let recent = self.volumetric_fx.iter().any(|v| {
            v.kind == VolumetricFxKind::BlastFireball
                && v.age < 0.14
                && v.position.distance_squared(position) < 9.0
        });
        if recent {
            self.alloc_handle();
            return;
        }
        let s = scale.clamp(0.6, 5.0);
        self.emit_volumetric_fx(
            position,
            Vec3::new(0.0, 0.0, 0.55 * s),
            2.4 * s,
            2.6 * s,
            if arcane { VolumetricFxKind::LeptysArcane } else { VolumetricFxKind::BlastFireball },
            0.55 + 0.12 * s,
            0.0,
        );
        self.emit_volumetric_fx(
            position + Vec3::Z * (0.4 * s),
            Vec3::new(0.0, 0.0, 1.15 * s),
            2.9 * s,
            3.4 * s,
            VolumetricFxKind::BlastSmoke,
            1.15 + 0.18 * s,
            0.0,
        );
        let handle = self.alloc_handle();
        if self.lightning_rings.len() >= 32 {
            self.lightning_rings.remove(0);
        }
        self.lightning_rings.push(LightningRing {
            position,
            start_radius: 0.5 * s,
            end_radius: 4.8 * s,
            age: 0.0,
            duration: 0.44,
            color: if arcane { [0.74, 0.42, 1.0] } else { [1.0, 0.58, 0.18] },
            seed: handle as f32 * 1.13,
        });
    }

    /// Emits a full-scale next-gen floor missile/bomb detonation for `lept_15`
    /// (`NIN_m_Bomb_Lept15`, matching its `10 -> 15 -> 20u` blast kill wave):
    /// - Expanding 3D refractive shockwave dome (`2.2 -> 22.0u`) with HDR glow
    ///   crest & real-time dynamic point light illuminating the arena floor & actors.
    /// - Blinding white-gold detonation flash core + towering multi-lobe volumetric
    ///   fireballs + billowing blast smoke mushroom plume.
    /// - Twin blazing HDR additive ground shockwave rings (fiery amber Mach ring
    ///   + fast white-cyan ionization front).
    pub fn emit_bomb_explosion(&mut self, position: Vec3) {
        // `NIN_m_Bomb_Lept15.rule[1]` fires two identical `LaunchAGO(10021)` calls on impact.
        let recent = self.shockwaves.iter().any(|s| {
            s.is_bomb && s.age < 0.14 && s.position.distance_squared(position) < 9.0
        });
        if recent {
            self.alloc_handle();
            return;
        }
        let handle = self.alloc_handle();
        let seed = (handle as f32 * 1.618_034 + position.x * 0.17 + position.y * 0.31).rem_euclid(97.0);
        if self.shockwaves.len() >= 12 {
            self.shockwaves.remove(0);
        }
        self.shockwaves.push(ShockwaveBlast {
            position,
            start_radius: 2.2,
            end_radius: 22.0,
            age: 0.0,
            duration: 0.92,
            color: [1.0, 0.60, 0.18],
            light_intensity: 5.6,
            light_radius: 56.0,
            is_bomb: true,
            seed,
        });

        // 1. Instant blazing solar core flash right on the crater floor.
        self.emit_volumetric_fx(
            position + Vec3::Z * 1.2,
            Vec3::new(0.0, 0.0, 1.4),
            5.4,
            4.8,
            VolumetricFxKind::SolarFire,
            0.34,
            0.0,
        );
        // 2. Massive primary rising blast fireball.
        self.emit_volumetric_fx(
            position + Vec3::Z * 1.8,
            Vec3::new(0.0, 0.0, 2.3),
            7.8,
            7.4,
            VolumetricFxKind::BlastFireball,
            0.86,
            0.0,
        );
        // 3. Three organic offset perimeter flame lobes erupting around the blast crater.
        for k in 0..3u32 {
            let ang = seed + (k as f32 / 3.0) * std::f32::consts::TAU;
            let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
            self.emit_volumetric_fx(
                position + dir * 4.0 + Vec3::Z * 1.0,
                dir * 3.8 + Vec3::Z * 1.9,
                4.7,
                4.5,
                VolumetricFxKind::BlastFireball,
                0.68,
                0.0,
            );
        }
        // 4. Towering billowing smoke plume rising out of the fireball.
        self.emit_volumetric_fx(
            position + Vec3::Z * 2.8,
            Vec3::new(0.0, 0.0, 4.1),
            9.2,
            10.6,
            VolumetricFxKind::BlastSmoke,
            1.65,
            0.0,
        );

        // 5. Twin expanding HDR additive ground Mach & ionization rings.
        if self.lightning_rings.len() >= 30 {
            self.lightning_rings.drain(0..2);
        }
        self.lightning_rings.push(LightningRing {
            position: position + Vec3::Z * 0.65,
            start_radius: 1.6,
            end_radius: 21.8,
            age: 0.0,
            duration: 0.70,
            color: [1.0, 0.56, 0.14],
            seed,
        });
        self.lightning_rings.push(LightningRing {
            position: position + Vec3::Z * 1.15,
            start_radius: 0.9,
            end_radius: 15.8,
            age: 0.0,
            duration: 0.44,
            color: [0.68, 0.94, 1.0],
            seed: seed + 3.7,
        });
    }

    /// Emits a crisp, multi-layered 3D detonation for the player's Shock Rocket
    /// powerup (`YAM_Poing.rule[4]` enemy/switch hit or wall/floor impact):
    /// - Compact, highly transparent refractive air shockwave dome (`0.45 -> 4.8u`)
    ///   with strong optical lensing, minimal color tint, screen-space heat haze,
    ///   ballistic molten ember streaks, and a transient dynamic HDR flash light.
    /// - Instant blazing solar flash core + multi-lobe turbulent volumetric
    ///   fireballs (`BlastFireball`).
    /// - Billowing molten-underlit 3D volumetric smoke plumes (`BlastSmoke`)
    ///   rising and curling outward after the blast.
    /// - Subtle inner blast shimmer ring (no heavy color or electric lightning).
    pub fn emit_rocket_explosion(&mut self, position: Vec3) {
        // `YAM_Poing.rule[4]` fires two back-to-back `LaunchAGO(10026)` calls on impact.
        let recent = self.shockwaves.iter().any(|s| {
            s.is_bomb && s.age < 0.14 && s.position.distance_squared(position) < 16.0
        });
        if recent {
            self.alloc_handle();
            return;
        }
        let handle = self.alloc_handle();
        let seed = (handle as f32 * 1.618_034 + position.x * 0.23 + position.y * 0.41).rem_euclid(97.0);
        if self.shockwaves.len() >= 12 {
            self.shockwaves.remove(0);
        }
        self.shockwaves.push(ShockwaveBlast {
            position,
            start_radius: 0.45,
            end_radius: 4.8,
            age: 0.0,
            duration: 0.48,
            color: [0.96, 0.90, 0.82],
            light_intensity: 4.0,
            light_radius: 26.0,
            is_bomb: true,
            seed,
        });

        // 1. Instant searing solar detonation flash core.
        self.emit_volumetric_fx(
            position,
            Vec3::new(0.0, 0.0, 0.50),
            1.85,
            1.75,
            VolumetricFxKind::SolarFire,
            0.25,
            0.0,
        );
        // 2. Primary roaring blast fireball rising cleanly from the impact center.
        self.emit_volumetric_fx(
            position + Vec3::Z * 0.30,
            Vec3::new(0.0, 0.0, 1.05),
            2.65,
            2.55,
            VolumetricFxKind::BlastFireball,
            0.64,
            0.0,
        );
        // 3. Three organic offset perimeter flame lobes erupting outward in 3D.
        for k in 0..3u32 {
            let ang = seed + (k as f32 / 3.0) * std::f32::consts::TAU;
            let z_off = ((k as f32) - 1.0) * 0.35;
            let dir = Vec3::new(ang.cos(), ang.sin(), z_off * 0.45).normalize_or(Vec3::X);
            self.emit_volumetric_fx(
                position + dir * 0.95 + Vec3::Z * 0.12,
                dir * 1.85 + Vec3::Z * 0.85,
                1.65,
                1.60,
                VolumetricFxKind::BlastFireball,
                0.48,
                0.0,
            );
        }
        // 4. Billowing molten-underlit dark smoke mushroom plume + two curling side billows.
        self.emit_volumetric_fx(
            position + Vec3::Z * 0.55,
            Vec3::new(0.0, 0.0, 1.80),
            3.2,
            3.7,
            VolumetricFxKind::BlastSmoke,
            1.35,
            0.0,
        );
        for k in 0..2u32 {
            let ang = seed + 0.95 + (k as f32) * std::f32::consts::PI;
            let dir = Vec3::new(ang.cos(), ang.sin(), 0.0);
            self.emit_volumetric_fx(
                position + dir * 1.15 + Vec3::Z * 0.40,
                dir * 1.10 + Vec3::Z * 1.40,
                2.15,
                2.5,
                VolumetricFxKind::BlastSmoke,
                1.14,
                0.0,
            );
        }

        // 5. Compact, subtle warm inner pressure ring (never heavy orange or electric).
        if self.lightning_rings.len() >= 32 {
            self.lightning_rings.remove(0);
        }
        self.lightning_rings.push(LightningRing {
            position: position + Vec3::Z * 0.14,
            start_radius: 0.35,
            end_radius: 3.6,
            age: 0.0,
            duration: 0.28,
            color: [1.0, 0.78, 0.52],
            seed,
        });
    }

    /// Emits a refractive iridescent bounce ripple & localized flash right on
    /// Reflux's 25u soap-bubble repel shield when the ship runs into it
    /// (replacing the legacy straight white line from Reflux to the ship).
    pub fn emit_shield_repel_ripple(&mut self, shield_center: Vec3, radius: f32, ship_pos: Vec3) {
        let recent = self.shockwaves.iter().any(|s| {
            !s.is_bomb && s.age < 0.35 && s.position.distance_squared(shield_center) < (radius + 6.0).powi(2)
        });
        if recent {
            self.alloc_handle();
            return;
        }
        let handle = self.alloc_handle();
        let seed = (handle as f32 * 1.414_213 + self.elapsed * 3.1).rem_euclid(97.0);
        let dir = Vec3::new(ship_pos.x - shield_center.x, ship_pos.y - shield_center.y, (ship_pos.z - shield_center.z) * 0.35)
            .normalize_or(Vec3::X);
        let contact = shield_center + dir * radius;
        if self.shockwaves.len() >= 12 {
            self.shockwaves.remove(0);
        }
        self.shockwaves.push(ShockwaveBlast {
            position: contact,
            start_radius: 1.4,
            end_radius: 9.5,
            age: 0.0,
            duration: 0.46,
            color: [0.74, 0.50, 1.0],
            light_intensity: 3.4,
            light_radius: 34.0,
            is_bomb: false,
            seed,
        });
        if self.lightning_rings.len() >= 32 {
            self.lightning_rings.remove(0);
        }
        self.lightning_rings.push(LightningRing {
            position: Vec3::new(shield_center.x, shield_center.y, ship_pos.z.clamp(1.2, 8.0)),
            start_radius: radius - 0.6,
            end_radius: radius + 1.4,
            age: 0.0,
            duration: 0.42,
            color: [0.72, 0.56, 1.0],
            seed,
        });
    }

    /// Maintains the towering 3D volumetric Leptys electric barrier cage around
    /// Reflux during `Tower_40` Phase 3 (`rule[24]`, 27.5u radius).
    pub fn emit_reflux_barrier_dome(&mut self, center: Vec3, radius: f32, material: Option<Ptr>) {
        let recent = self.lightning_rings.iter().any(|ring| {
            ring.age < 0.22 && ring.end_radius > 16.0 && ring.position.distance_squared(center) < 120.0
        });
        if recent {
            return;
        }
        let r = radius.clamp(14.0, 32.0);
        let tier_offsets: &[(f32, f32)] = &[(-5.5, 0.92), (0.0, 1.0), (6.5, 0.96), (13.0, 0.84)];
        let phase = (self.elapsed * 2.2) as usize;
        let &(dz, r_mul) = &tier_offsets[phase % tier_offsets.len()];
        let h = self.alloc_handle();
        if self.lightning_rings.len() >= 32 {
            self.lightning_rings.remove(0);
        }
        self.lightning_rings.push(LightningRing {
            position: center + Vec3::Z * dz,
            start_radius: r * r_mul * 0.92,
            end_radius: r * r_mul * 1.02,
            age: 0.0,
            duration: 0.62,
            color: [0.68, 0.48, 1.0],
            seed: h as f32 * 1.37,
        });
        // Add 3 vertical meridian arcs climbing up the electric dome perimeter.
        let s = (h as u32).wrapping_mul(2_654_435_761) ^ self.elapsed.to_bits();
        let base_ang = ((s & 0xffff) as f32 / 65535.0) * std::f32::consts::TAU;
        for k in 0..3u32 {
            let a = base_ang + (k as f32 / 3.0) * std::f32::consts::TAU;
            let a_top = a + 0.24;
            let p0 = center + Vec3::new(a.cos() * r * 0.95, a.sin() * r * 0.95, -6.5);
            let p1 = center + Vec3::new(a_top.cos() * r * 0.82, a_top.sin() * r * 0.82, 13.5);
            if self.beams.len() >= 96 {
                self.beams.remove(0);
            }
            let bh = self.alloc_handle();
            self.beams.push(BeamEffect {
                handle: bh,
                kind: 10035,
                start: p0,
                end: p1,
                material,
                width: 0.42,
                ttl: 0.26,
                age: 0.0,
            });
        }
    }

    /// Emits rising glowing amethyst-cyan crystal embers around a dissolving
    /// Phase 3 spiral platform (`Tower_40` `rule[28]`).
    pub fn emit_dissolve_embers(&mut self, center: Vec3, extent: f32, shattering: bool) {
        let recent = self.particles.iter().any(|p| {
            p.kind == 10997 && p.age < 0.075 && p.position.distance_squared(center) < 64.0
        });
        if recent {
            return;
        }
        let h0 = self.alloc_handle();
        let base_seed = (h0 as u32).wrapping_mul(2_654_435_761) ^ self.elapsed.to_bits();
        let count = if shattering { 4u32 } else { 2u32 };
        let r_max = extent.clamp(1.8, 6.5);
        for k in 0..count {
            let s = base_seed.wrapping_add(k.wrapping_mul(1_013_904_223));
            let f0 = ((s & 0xffff) as f32) / 65535.0;
            let f1 = (((s >> 16) & 0xffff) as f32) / 65535.0;
            let s2 = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let f2 = ((s2 & 0xffff) as f32) / 65535.0;
            let ang = f0 * std::f32::consts::TAU;
            let rad = r_max * (0.35 + 0.65 * f1.sqrt());
            let off = Vec3::new(ang.cos() * rad, ang.sin() * rad, (f2 - 0.35) * 1.4);
            let vel = Vec3::new(ang.cos() * (0.4 + f2 * 0.8), ang.sin() * (0.4 + f2 * 0.8), 1.8 + f1 * 2.6);
            let col = if k % 2 == 0 {
                [0.42, 0.94, 1.0, 0.94]
            } else {
                [0.86, 0.36, 1.0, 0.92]
            };
            if self.particles.len() >= 256 {
                self.particles.remove(0);
            }
            let sh = if k == 0 { h0 } else { self.alloc_handle() };
            self.particles.push(ParticleEffect {
                handle: sh,
                kind: 10997,
                position: center + off,
                velocity: vel,
                material: self.lockjaw_spark_mat,
                size: 0.18 + f0 * 0.18,
                color: col,
                age: 0.0,
                total_age: 0.0,
                lifetime: 0.55 + f1 * 0.45,
                persistent: false,
            });
        }
    }

    /// Emits a glowing 3D cyan-gold turret plasma bolt streak for `lept_15`'s
    /// `ALW_m_Shoot_Last_10` shots so player fire reads crisply across the sky.
    pub fn emit_turret_bolt(&mut self, position: Vec3, heading: Vec3, material: Option<Ptr>) {
        let dir = heading.normalize_or(Vec3::Y);
        let tail = position - dir * 2.6;
        let head = position + dir * 1.2;
        if let Some(existing) = self.beams.iter_mut().find(|b| {
            b.kind == 10036 && b.end.distance_squared(position) < 9.0
        }) {
            existing.start = tail;
            existing.end = head;
            existing.ttl = 0.06;
            return;
        }
        let h = self.alloc_handle();
        if self.beams.len() >= 96 {
            self.beams.remove(0);
        }
        self.beams.push(BeamEffect {
            handle: h,
            kind: 10036,
            start: tail,
            end: head,
            material,
            width: 0.26,
            ttl: 0.06,
            age: 0.0,
        });
    }

    /// `AGO_Kill(handle)`: removes a tracked effect immediately.
    pub fn kill(&mut self, handle: i32) {
        self.particles.retain(|p| p.handle != handle);
        self.beams.retain(|b| b.handle != handle);
        self.hud_sprites.retain(|s| s.handle != handle);
    }

    /// Ages the trails and particles by `dt` seconds.
    pub fn update(&mut self, dt: f32) {
        self.elapsed += dt;
        // Screen fade ramp.
        let fade_speed = self.screen_fade_speed.max(0.1);
        if self.screen_fade < self.screen_fade_target {
            self.screen_fade = (self.screen_fade + fade_speed * dt).min(self.screen_fade_target);
        } else if self.screen_fade > self.screen_fade_target {
            self.screen_fade = (self.screen_fade - fade_speed * dt).max(self.screen_fade_target);
        }

        // Age finite-TTL 2D HUD sprites and animate the cutscene combo meter.
        for s in &mut self.hud_sprites {
            s.shown_this_tick = false;
            if s.ttl.is_finite() {
                s.ttl -= dt;
            }
        }
        self.hud_sprites.retain(|s| s.ttl > 0.0);
        for b in &mut self.beams {
            b.ttl -= dt;
            b.age += dt;
        }
        self.beams.retain(|b| b.ttl > 0.0);
        for burst in &mut self.magic_bursts {
            burst.age += dt;
        }
        self.magic_bursts.retain(|b| b.age < b.duration);
        for ring in &mut self.lightning_rings {
            ring.age += dt;
        }
        self.lightning_rings.retain(|r| r.age < r.duration);
        for vfx in &mut self.volumetric_fx {
            vfx.age += dt;
            vfx.position += vfx.velocity * dt;
        }
        self.volumetric_fx.retain(|v| v.age < v.duration);
        for sw in &mut self.shockwaves {
            sw.age += dt;
        }
        self.shockwaves.retain(|s| s.age < s.duration);
        if let Some(hud) = &mut self.cine_combo_hud {
            hud.flash = (hud.flash - dt).max(0.0);
            if hud.combo_active && hud.combo_fill > 0.15 {
                // Gentle visible countdown while the combo bar is active.
                hud.combo_fill = (hud.combo_fill - dt * 0.12).max(0.15);
            }
        }

        // Age 3D floating score popups (gently float upward as they fade).
        for sp in &mut self.score_popups {
            sp.age += dt;
            sp.position.z += 1.15 * dt;
        }
        self.score_popups.retain(|sp| sp.age < sp.lifetime);

        // Age 3D billboard particles.
        for p in &mut self.particles {
            p.age += dt;
            p.total_age += dt;
            if p.kind == 3500 && p.material.is_none() {
                // Popped balloon rubber shreds decelerate and flutter down under gravity.
                p.velocity.z -= 8.5 * dt;
                p.velocity *= (1.0 - 1.6 * dt).max(0.0);
            } else if p.kind == 10998 {
                // LockJaw electric sparks snap outward then decelerate briskly.
                p.velocity *= (1.0 - 3.8 * dt).max(0.0);
            }
            p.position += p.velocity * dt;
        }
        self.particles.retain(|p| p.persistent || p.age < p.lifetime);

        // in line between ticks: 4 for a tick of 1/60 s, the newest point being one
        let between = ((4.0 * dt * 60.0 + 0.5) as i32 - 1).clamp(0, 10) as usize;
        for class in &mut self.trail_classes {
            for trail in &mut class.trails {
                let n = trail.points.len();
                if n > 1 {
                    let before = trail.points[n - 2].position;
                    let head = trail.head;
                    let newest = &mut trail.points[n - 1];
                    newest.between = (1..=between).map(|i| head + (before - head) * (i as f32 / (between + 1) as f32)).collect();
                }
                for p in &mut trail.points {
                    if p.life == NEW {
                        p.life = BORN;
                    } else {
                        p.life -= dt * 1000.0;
                    }
                    if p.life > 0.0 && p.life <= 255.0 {
                        p.size = puff_size(p.life, class.scale);
                    } else {
                        (p.size, p.life) = (0.0, 0.0);
                    }
                }
                while trail.points.front().is_some_and(|p| p.life <= 0.0) {
                    trail.points.pop_front();
                }
            }
        }
    }

    /// The squares to draw, trail by trail, oldest first.
    pub fn sprites(&self) -> Vec<Sprite> {
        self.sprites_with_options(false)
    }

    /// The squares to draw, optionally skipping flat 2021 Hoodsorcerer beam/shield
    /// billboards when the modern renderer replaces them with 3D refractive bubbles.
    pub fn sprites_with_options(&self, modern_sorcerer_3d: bool) -> Vec<Sprite> {
        const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
        let mut out = Vec::new();
        for class in &self.trail_classes {
            for trail in &class.trails {
                let [r, g, b] = trail.color;
                // the oldest point's "before" is one gone, at 0
                let mut before_life = 0.0;
                for p in &trail.points {
                    if p.life > 0.0 {
                        out.push(Sprite { material: class.material, look: class.look, position: p.position, size: p.size, axes: p.axes, color: [r, g, b, p.alpha()], uv: FULL_UV });
                        // the points in line take their life between this one's and the one before
                        let own = if p.life == NEW { BORN } else { p.life };
                        let other = if before_life == NEW { BORN } else { before_life };
                        let step = (other - own) / (p.between.len() + 1) as f32;
                        for (i, &at) in p.between.iter().enumerate() {
                            let life = own + step * (i + 1) as f32;
                            out.push(Sprite { material: class.material, look: class.look, position: at, size: puff_size(life, class.scale), axes: p.axes, color: [r, g, b, alpha(life)], uv: FULL_UV });
                        }
                    }
                    before_life = p.life;
                }
            }
        }
        // 3D energy beams (`LaunchAGO(2021)` Hoodsorcerer protection beam + target shield,
        // `LaunchAGO(2025)` storm lightning, `LaunchAGO(2026)` freed Teensie magic beam,
        // `LaunchAGO(10020)` LockJaw tether).
        for b in &self.beams {
            if modern_sorcerer_3d && matches!(b.kind, 2021 | 2025 | 2026 | 10031 | 10032 | 10035 | 10036 | 10998) {
                continue;
            }
            let delta = b.end - b.start;
            let dist = delta.length();
            if dist < 0.05 {
                continue;
            }
            let dir = delta / dist;
            let [perp_a, perp_b] = across(dir);
            let width = b.width.abs();
            if matches!(b.kind, 10031 | 10032 | 10035 | 10998) {
                // Classic-mode jagged lightning ribbons (LockJaw shock + Reflux lightning).
                let is_big = matches!(b.kind, 10031 | 10032);
                let segs = (dist / if is_big { 1.4 } else { 0.85 }).ceil().clamp(5.0, 22.0) as usize;
                let tick = (self.elapsed * 22.0).floor() as u32;
                let mut pts = Vec::with_capacity(segs + 1);
                for i in 0..=segs {
                    let frac = i as f32 / segs as f32;
                    let mut p = b.start.lerp(b.end, frac);
                    if i > 0 && i < segs {
                        let env = (frac * std::f32::consts::PI).sin();
                        let s = tick.wrapping_mul(73_856_093) ^ (i as u32).wrapping_mul(19_349_663) ^ (b.handle as u32);
                        let amp = if is_big { 1.35 } else { 0.65 };
                        let jx = (((s & 0xffff) as f32 / 65535.0) - 0.5) * amp * env;
                        let jy = ((((s >> 16) & 0xffff) as f32 / 65535.0) - 0.5) * amp * env;
                        p += perp_a * jx + perp_b * jy;
                    }
                    pts.push(p);
                }
                let fade = (b.ttl / 0.14).clamp(0.25, 1.0);
                let col = match b.kind {
                    10031 => [0.72, 0.90, 1.0, 0.98 * fade],
                    10032 => [0.78, 0.72, 1.0, 0.98 * fade],
                    10035 => [0.62, 0.84, 1.0, 0.92 * fade],
                    _ => [0.55, 0.94, 1.0, 0.95],
                };
                for i in 0..segs {
                    let mid = (pts[i] + pts[i + 1]) * 0.5;
                    let half = (pts[i + 1] - pts[i]) * 0.56;
                    out.push(Sprite {
                        material: b.material,
                        look: TrailLook::Beam,
                        position: mid,
                        size: width.max(0.24),
                        axes: [half, perp_a],
                        color: col,
                        uv: FULL_UV,
                    });
                }
                continue;
            }
            if b.kind == 10999 {
                // Blue-suit LockJaw flying fist chain (`YAM_Poing` `macro@fix:0x0f9068`):
                // `VisualMaterial(0xfc644)` (`sfx/ray_chain.gf`) is a single 32x32
                // chain-link ring with `ClampToEdge` wrap and transparent outer
                // borders (rows 0 & 31 alpha == 0). Every link MUST use `0..1` UVs
                // (never tiled `v > 1.0`, which clamps to row 31 alpha == 0!).
                let links = (dist / 0.34).ceil().clamp(3.0, 56.0) as usize;
                let hand_phase = if b.width < 0.0 { -1.2 } else { 1.2 };
                let sag_amp = 0.20 * (dist / 10.0).clamp(0.12, 1.2);
                let mut pts = Vec::with_capacity(links + 1);
                for i in 0..=links {
                    let frac = i as f32 / links as f32;
                    let mut p = b.start.lerp(b.end, frac);
                    if i > 0 && i < links {
                        let env = (frac * std::f32::consts::PI).sin();
                        let whip = (self.elapsed * 15.0 - frac * 8.0 + hand_phase).sin() * 0.11 * env;
                        p += perp_a * whip - Vec3::Z * (sag_amp * env);
                    }
                    pts.push(p);
                }
                let link_w = width.max(0.24);
                for i in 0..links {
                    let p0 = pts[i];
                    let p1 = pts[i + 1];
                    let mid = (p0 + p1) * 0.5;
                    let seg = p1 - p0;
                    let seg_len = seg.length();
                    if seg_len < 1e-4 {
                        continue;
                    }
                    // Slight overlap between consecutive links so the chain reads
                    // as continuous interlocking rings along the whole flight path.
                    let half = (seg / seg_len) * (seg_len * 0.64).max(0.18);
                    let tint = if i % 2 == 0 {
                        [0.86, 0.94, 1.0, 1.0]
                    } else {
                        [0.64, 0.88, 1.0, 1.0]
                    };
                    out.push(Sprite {
                        material: b.material,
                        look: TrailLook::Beam,
                        position: mid,
                        size: link_w,
                        axes: [half, perp_a],
                        color: tint,
                        uv: FULL_UV,
                    });
                }
                continue;
            }
            if b.kind == 10020 {
                // Grapple-swing LockJaw chain (`YAM_Poing` `macro@fix:0x0f9070`):
                // emits one `LaunchAGO(10020, seg_start, seg_end, VisualMaterial(0xfc644), _)`
                // per chain link; render each link with un-scrolled `0..1` UVs so
                // `ClampToEdge` never samples the transparent border of `ray_chain.gf`.
                let mid = (b.start + b.end) * 0.5;
                let half = dir * (dist * 0.65).max(0.18);
                out.push(Sprite {
                    material: b.material,
                    look: TrailLook::Beam,
                    position: mid,
                    size: width.max(0.22),
                    axes: [half, perp_a],
                    color: [0.85, 0.94, 1.0, 1.0],
                    uv: FULL_UV,
                });
                continue;
            }
            let segs = if b.kind == 10020 { 1 } else { (dist / 2.2).ceil().clamp(4.0, 14.0) as usize };
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let frac = i as f32 / segs as f32;
                let mut p = b.start.lerp(b.end, frac);
                if b.kind != 10020 && i > 0 && i < segs {
                    // Smooth arcane undulation pinned at both endpoints.
                    let env = (frac * std::f32::consts::PI).sin();
                    let wave1 = (self.elapsed * 9.5 + frac * 7.0 + b.handle as f32 * 0.7).sin() * 0.22 * env;
                    let wave2 = (self.elapsed * 7.0 - frac * 5.5 + b.handle as f32 * 1.1).cos() * 0.16 * env;
                    p += perp_a * wave1 + perp_b * wave2;
                }
                pts.push(p);
            }
            let (outer_tint, core_tint, scroll_speed) = match b.kind {
                2021 => ([0.82, 0.56, 1.0, 0.82], [1.0, 0.90, 1.0, 0.94], 2.6),
                2022 | 2026 => ([0.62, 0.92, 1.0, 0.80], [0.95, 1.0, 1.0, 0.92], 3.2),
                2025 => ([0.72, 0.88, 1.0, 0.90], [1.0, 0.98, 0.82, 0.98], 6.5),
                _ => ([0.42, 0.85, 1.0, 0.86], [0.92, 0.98, 1.0, 0.95], 4.5),
            };
            let v_scroll = -self.elapsed * scroll_speed;
            for i in 0..segs {
                let p0 = pts[i];
                let p1 = pts[i + 1];
                let mid = (p0 + p1) * 0.5;
                let half = (p1 - p0) * 0.5;
                let seg_len = half.length() * 2.0;
                if seg_len < 1e-4 {
                    continue;
                }
                let v0 = (i as f32 / segs as f32) * (dist * 0.35) + v_scroll;
                let v1 = ((i + 1) as f32 / segs as f32) * (dist * 0.35) + v_scroll;
                // Outer luminous arcane ribbon.
                out.push(Sprite {
                    material: b.material,
                    look: TrailLook::Beam,
                    position: mid,
                    size: b.width,
                    axes: [half, perp_a],
                    color: outer_tint,
                    uv: [0.0, v0, 1.0, v1],
                });
                // Bright inner energy core ribbon.
                out.push(Sprite {
                    material: b.material,
                    look: TrailLook::Beam,
                    position: mid,
                    size: b.width * 0.45,
                    axes: [half, perp_a],
                    color: core_tint,
                    uv: [0.0, v0 * 1.4 - self.elapsed * 1.8, 1.0, v1 * 1.4 - self.elapsed * 1.8],
                });
            }
            if b.kind == 2021 {
                // Glowing cast orb between the Hoodsorcerer's hands.
                let pulse = 0.5 + 0.5 * (self.elapsed * 11.0).sin();
                out.push(Sprite {
                    material: b.material,
                    look: TrailLook::Facing,
                    position: b.start,
                    size: 0.42 + 0.10 * pulse,
                    axes: [Vec3::X, Vec3::Y],
                    color: [0.92, 0.68, 1.0, 0.85],
                    uv: FULL_UV,
                });
                // Protective magic shield halo around the guarded enemy (`MAT_mCagouSorcier`
                // stops `end` 4u in front of `Perso_8`'s center so the shield wraps `Perso_8`).
                let shield_center = b.end + dir * 3.0;
                let spin = self.elapsed * 2.4;
                for ring in 0..3 {
                    let a0 = spin + ring as f32 * 2.094_395;
                    let tilt = 0.65 + 0.35 * (ring as f32 - 1.0).abs();
                    let ax = Vec3::new(a0.cos(), a0.sin(), tilt * (a0 * 0.7).sin()).normalize();
                    let ay = ax.cross(Vec3::new(-a0.sin(), a0.cos(), 0.55)).normalize_or(Vec3::Z);
                    out.push(Sprite {
                        material: b.material,
                        look: TrailLook::Across,
                        position: shield_center,
                        size: 1.75 + 0.14 * pulse,
                        axes: [ax, ay],
                        color: [0.76, 0.52, 1.0, 0.54],
                        uv: FULL_UV,
                    });
                }
                out.push(Sprite {
                    material: b.material,
                    look: TrailLook::Facing,
                    position: shield_center,
                    size: 1.55 + 0.12 * pulse,
                    axes: [Vec3::X, Vec3::Y],
                    color: [0.85, 0.65, 1.0, 0.36],
                    uv: FULL_UV,
                });
            }
        }
        for p in &self.particles {
            if modern_sorcerer_3d
                && p.kind == 10026
                && self.shockwaves.iter().any(|sw| sw.is_bomb && sw.position.distance_squared(p.position) < 30.25)
            {
                // Replaced in Modern mode by Shock Rocket's 3D volumetric fire,
                // smoke plume, and refractive shockwave dome (Classic 2003 keeps
                // the original 2D sprites untouched).
                continue;
            }
            if p.kind == 10022 {
                // Green Vortex suit conical tornado: 7 stacked swirling rings
                // expanding from a narrow base tip to a wide luminous top funnel
                // (~2.1u tall), plus a central vertical glow core so it reads
                // boldly from every viewing angle and dissolves smoothly once
                // `AGO_ReInit` stops.
                let grow = (p.total_age / 0.11).clamp(0.25, 1.0);
                // Active refreshes keep `age <= 0.03s`; once refreshes stop,
                // fade and shrink smoothly over the remaining TTL.
                let fade_t = ((p.age - 0.035).max(0.0) / (p.lifetime - 0.035).max(0.02)).clamp(0.0, 1.0);
                let alive = 1.0 - fade_t;
                let base_scale = p.size * grow * (0.35 + 0.65 * alive);
                if alive <= 0.02 || base_scale <= 0.05 {
                    continue;
                }
                const RINGS: usize = 7;
                for r in 0..RINGS {
                    let frac = r as f32 / (RINGS - 1) as f32; // 0 = bottom tip, 1 = wide top funnel
                    let z_off = (-0.55 + frac * 2.15) * base_scale;
                    let radius = (0.42 + frac.powf(1.25) * 1.10) * base_scale;
                    let spin = p.total_age * (15.0 - frac * 4.5) + frac * 4.2 + p.handle as f32 * 1.7;
                    let wobble_r = (0.06 + 0.12 * frac) * base_scale;
                    let wobble = Vec3::new(spin.cos() * wobble_r, spin.sin() * wobble_r, 0.0);
                    let (s, c) = spin.sin_cos();
                    // Slightly tilted swirling disk axes around world Z.
                    let tilt = 0.16 * (0.4 + 0.6 * frac);
                    let ax = Vec3::new(c, s, tilt * s).normalize();
                    let ay = Vec3::new(-s, c, tilt * c).normalize();
                    let ring_alpha = p.color[3] * alive * (0.62 + 0.32 * (1.0 - (frac - 0.55).abs()));
                    let tint = [
                        0.30 + 0.35 * frac,
                        0.92 + 0.08 * frac,
                        0.58 - 0.12 * frac,
                        ring_alpha,
                    ];
                    out.push(Sprite {
                        material: p.material,
                        look: TrailLook::Across,
                        position: p.position + Vec3::new(0.0, 0.0, z_off) + wobble,
                        size: radius,
                        axes: [ax, ay],
                        color: tint,
                        uv: FULL_UV,
                    });
                }
                // Central camera-facing vortex core so the funnel reads solid even edge-on.
                out.push(Sprite {
                    material: p.material,
                    look: TrailLook::Facing,
                    position: p.position + Vec3::new(0.0, 0.0, 0.55 * base_scale),
                    size: 1.05 * base_scale,
                    axes: [Vec3::X, Vec3::Z],
                    color: [0.46, 1.0, 0.56, p.color[3] * alive * 0.58],
                    uv: FULL_UV,
                });
                continue;
            }
            if p.kind == 10010 {
                // 4x4 animated flipbook flame (`sfx/ago_steamfire.tga`, frames 0..=14 active).
                let t = (p.age / p.lifetime.max(1e-3)).clamp(0.0, 1.0);
                let frame = ((t * 15.0) as usize).min(14);
                let col = (frame % 4) as f32;
                let row = (frame / 4) as f32;
                // Slightly inset UV cell to avoid bleeding neighboring flipbook frames.
                let eps = 0.008;
                let uv = [col * 0.25 + eps, row * 0.25 + eps, (col + 1.0) * 0.25 - eps, (row + 1.0) * 0.25 - eps];
                let scale = p.size * (0.68 + 0.72 * t);
                let alpha = p.color[3] * (t * 7.0).min(1.0) * (1.0 - t * t);
                // Hot white-gold core -> rich orange -> deep ember fade.
                let color = [
                    1.0,
                    (1.0 - t * 0.42).clamp(0.45, 1.0),
                    (0.85 - t * 0.72).clamp(0.10, 0.85),
                    alpha,
                ];
                if alpha > 0.01 && scale > 0.01 {
                    out.push(Sprite {
                        material: p.material,
                        look: TrailLook::Facing,
                        position: p.position,
                        size: scale,
                        axes: [Vec3::X, Vec3::Y],
                        color,
                        uv,
                    });
                }
                continue;
            }
            let t = if p.persistent { 0.0 } else { (p.age / p.lifetime.max(1e-3)).clamp(0.0, 1.0) };
            let alpha = if p.kind == 7005 {
                // Smooth fade-in then long gentle fade-out as the ripple ring expands.
                p.color[3] * (t * 4.0).min(1.0) * (1.0 - t) * (1.0 - t)
            } else if p.kind == 9 {
                // Rising bubbles stay luminous then pop cleanly near the end.
                p.color[3] * (t * 6.0).min(1.0) * (1.0 - t * t)
            } else if p.kind == 10024 || p.kind == 27 {
                // Underwater bubbles pop in softly, stay crisp while rising, then pop cleanly.
                p.color[3] * (t * 8.0).min(1.0) * (1.0 - t * t * t)
            } else if p.kind == 45 {
                // Potion/splash vapor puffs pop in quickly then dissipate smoothly.
                p.color[3] * (t * 6.0).min(1.0) * (1.0 - t)
            } else {
                p.color[3] * (1.0 - t)
            };
            let scale = if p.persistent {
                p.size
            } else if p.kind == 7005 {
                // Expanding horizontal ripple ring at the foot of a waterfall.
                p.size * (0.85 + 4.4 * t)
            } else if p.kind == 9 {
                // Drunk bubbles gently swell as they rise.
                p.size * (0.70 + 0.55 * t)
            } else if p.kind == 10024 || p.kind == 27 {
                // Underwater air bubbles gently expand as they ascend.
                p.size * (0.78 + 0.42 * t)
            } else if p.kind == 45 {
                // Rising potion/splash puffs billow outward as they fade.
                p.size * (0.72 + 0.78 * t)
            } else if p.kind == 10026 {
                // Smoke puffs billow outward as they rise and dissipate.
                p.size * (0.65 + 0.95 * t)
            } else {
                p.size * (0.75 + 0.5 * (1.0 - t))
            };
            let pos = if p.kind == 10024 || p.kind == 27 {
                let phase = p.handle as f32 * 2.17 + p.age * 5.2;
                let wobble_amp = (0.04 + 0.08 * t).min(0.11);
                p.position + Vec3::new(phase.cos() * wobble_amp, phase.sin() * wobble_amp, 0.0)
            } else {
                p.position
            };
            let (look, axes) = if p.kind == 7005 {
                (TrailLook::Across, [Vec3::X, Vec3::Y])
            } else if p.kind == 3500 && p.material.is_none() {
                // Tumbling 3D torn balloon-rubber shreds spinning as they flutter down.
                let spin = p.age * 11.5 + p.handle as f32 * 1.73;
                let tilt = p.age * 7.3 + p.handle as f32 * 0.91;
                let u = Vec3::new(spin.cos() * tilt.cos(), spin.sin() * tilt.cos(), tilt.sin()).normalize_or(Vec3::X);
                let ref_v = if u.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
                let v = u.cross(ref_v).normalize_or(Vec3::Y);
                (TrailLook::Across, [u * 1.25, v * 0.78])
            } else {
                (TrailLook::Facing, [Vec3::X, Vec3::Y])
            };
            if alpha > 0.01 && scale > 0.005 {
                out.push(Sprite {
                    material: p.material,
                    look,
                    position: pos,
                    size: scale,
                    axes,
                    color: [p.color[0], p.color[1], p.color[2], alpha],
                    uv: FULL_UV,
                });
            }
        }
        out
    }
}

/// Non-billboard AGO controllers (camera lens/blur FX `1242`, global/level post-process
/// filters `5000..=5013`, weather managers `3001..=3007` handled by our GPU compute
/// `AtmosphericParticles`, level environment controllers `175/2031/2033/3299`, and HUD
/// companion `4608`).
fn is_controller_ago(kind: i32) -> bool {
    matches!(
        kind,
        175 | 1242
            | 2031
            | 2033
            | 3001
            | 3003
            | 3005
            | 3006
            | 3007
            | 3299
            | 4608
            | 5000..=5013
    )
}

/// Visual parameters `(half_size, lifetime_secs, rgba)` for supported 3D
/// `LaunchAGO` particle kinds (arrival swirl, lock-on crosshair, sparks, glows).
fn particle_spec(kind: i32, value: f32) -> Option<(f32, f32, [f32; 4])> {
    Some(match kind {
        // Underwater air bubbles (fallback if refreshed via `reinit`)
        27 | 10024 => (0.11, 1.0, [0.84, 0.96, 1.0, 0.65]),
        // Sparks / charge glows / hand sparkles / muzzle flashes / powerup aura
        0 | 2 | 45 | 60 | 69 | 10003 | 10021 | 10022 | 10023 | 10025 => (0.28, 0.25, [0.95, 0.9, 1.0, 0.85]),
        // Fiery exhaust / meteor / balloon burner puffs (`NIK_mSpoCagPump`, `ODA_Meteor`, `YAM_mMongolfiere`)
        5 => (0.42, 0.45, [1.0, 0.78, 0.48, 0.82]),
        // Steam / vapor puffs (`NIK_mSpoCagPump`)
        11 => (0.36, 0.45, [0.92, 0.96, 1.0, 0.72]),
        // Snow & ice spray (`Mic_mIceGlob`, `Mic_mSnowSurf`)
        15 => (0.30, 0.40, [0.90, 0.97, 1.0, 0.80]),
        // Grenade & projectile smoke trails (`NIN_m_GrenadeBase`, `NIN_m_ProjecBase`)
        20 => (0.32, 0.35, [0.95, 0.88, 0.72, 0.80]),
        // Rayman footstep / landing dust & water spray (`YLT_RaymanModel`)
        26 => (0.26, 0.35, [0.94, 0.92, 0.86, 0.72]),
        // Swamp plant spore / pollen puffs (`NIK_mSpoPlant`)
        28 => (0.34, 0.48, [0.78, 0.96, 0.62, 0.78]),
        // Cannon / Hrolk shell blasts & muzzle sparks (`NIN_m_ObusHrolk`, `NIN_m_GrenadeBase`, `NIN_m_RazBof`)
        47 => (0.55, 0.50, [1.0, 0.82, 0.52, 0.88]),
        49 => (0.48, 0.42, [1.0, 0.86, 0.55, 0.90]),
        // Bomb / snowboard / sniper boost trails (`NIN_m_Bomb_Lept15`, `Mic_mSnowSurf`, `YAM_mCagouSnipeRace`)
        51 => (0.36, 0.38, [1.0, 0.84, 0.48, 0.86]),
        // Target hit sparkles (`NIN_m_GenCible`) & heavy impact dust (`Mic_GlobBarrelIntro`, `LAU_mGrosseTache`)
        155 => (0.40, 0.40, [1.0, 0.95, 0.60, 0.88]),
        157 => (0.52, 0.48, [0.92, 0.86, 0.72, 0.82]),
        // Reflux / fire-snake flame jets & fireballs (`ODA_SnakeFire`, `LAU_mWallSnakeFire`, `SET_mBFSht`)
        176 | 177 | 178 => (0.46, 0.36, [1.0, 0.68, 0.28, 0.92]),
        // Fairy motes / Knaaren aura fallback for `reinit`
        3014 => (0.22, 0.50, [1.0, 0.95, 0.68, 0.80]),
        3031 => (0.34, 0.42, [0.85, 0.74, 0.58, 0.62]),
        // Hoodlum shooter / balloon attack flash & impact marker
        3500 => (0.32, 0.30, [1.0, 0.85, 0.60, 0.78]),
        // Smoke / dust / impact / plum splash / sleep Zs
        10013 | 10017 | 10018 => (0.35, 0.45, [0.95, 0.92, 0.85, 0.8]),
        // Ambient dust / fireflies / powerup pickup bursts (`YAM_mPowerz`, `intro_15`, etc.)
        7000 | 7001 | 7002 | 7004 | 7006 | 7007 => (0.32, 0.40, [0.95, 0.95, 0.85, 0.7]),
        // World glow halos / flames / torches
        4012 | 4013 | 4014 => (0.45, 0.35, [1.0, 0.88, 0.65, 0.7]),
        // Red lum / health collect burst
        30 => (0.55, 0.45, [1.0, 0.55, 0.45, 0.9]),
        // Water ripple & splash rings
        7 | 62 => (0.45, 0.45, [0.7, 0.9, 1.0, 0.55]),
        // Arrival swirl / energy rings / burst puffs
        55 | 68 | 105 => {
            let sz = (0.35 + value.abs().min(15.0) * 0.04).clamp(0.35, 1.1);
            (sz, 0.55, [0.85, 0.95, 1.0, 0.85])
        }
        // Score/hud world glow
        50 => (0.3, 0.35, [1.0, 0.9, 0.5, 0.75]),
        // Other engine 3D particle classes (10000..10050)
        10000..=10050 => (0.30, 0.35, [0.95, 0.92, 0.95, 0.75]),
        _ => return None,
    })
}

/// A square of an effect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprite {
    pub material: Option<Ptr>,
    pub look: TrailLook,
    pub position: Vec3,
    /// Half its side (or half-width for [`TrailLook::Beam`]).
    pub size: f32,
    /// Its half axes when it doesn't face the camera (or `[half_along, _]` for [`TrailLook::Beam`]).
    pub axes: [Vec3; 2],
    pub color: [f32; 4],
    /// Texture sub-rectangle `[u0, v0, u1, v1]` (for flipbook sprite sheets and scrolling beams).
    pub uv: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trail_point_swells_shrinks_and_fades_in_191_ms() {
        let mut e = Effects::default();
        assert!(e.launch(10014, Vec3::ZERO, Vec3::ZERO, None, 0.0));
        assert!(!e.launch(99999, Vec3::ZERO, Vec3::ZERO, None, 0.0), "another kind isn't done");
        e.update(1.0 / 60.0);
        let p = &e.trail_classes[1].trails[0].points[0];
        assert_eq!(p.life, 191.0);
        assert!((p.size - 63.0 / 135.0).abs() < 1e-6, "{}", p.size);
        assert!((p.alpha() - 191.0 / 255.0).abs() < 1e-6);
        // 11 more ticks of 1/60 s: 183 ms
        for _ in 0..11 {
            e.update(1.0 / 60.0);
        }
        let p = &e.trail_classes[1].trails[0].points[0];
        assert!(p.life > 0.0 && p.size < 3.0 / 135.0, "life {} size {}", p.life, p.size);
        e.update(1.0 / 60.0);
        assert!(e.trail_classes[1].trails[0].points.is_empty());
    }

    #[test]
    fn a_moving_launch_fills_the_gap_and_a_negative_value_is_the_second_trail() {
        let mut e = Effects::default();
        for i in 0..2 {
            e.launch(10012, Vec3::X * i as f32, Vec3::X, None, -1.0);
            e.update(1.0 / 60.0);
        }
        let trail = &e.trail_classes[0].trails[1];
        assert!(e.trail_classes[0].trails[0].points.is_empty());
        let newest = trail.points.back().unwrap();
        assert_eq!(newest.between, vec![Vec3::X * 0.75, Vec3::X * 0.5, Vec3::X * 0.25]);
        // across the direction: the squares lie in the YZ plane
        assert!(newest.axes.iter().all(|a| a.dot(Vec3::X).abs() < 1e-6 && (a.length() - 1.0).abs() < 1e-6));
        assert_eq!(trail.color, trail_color(1.0));
        // 2 points and 3 in line
        assert_eq!(e.sprites().len(), 5);
    }

    #[test]
    fn the_colour_goes_from_pale_blue_to_orange_with_the_value() {
        let to_bytes = |c: [f32; 3]| c.map(|x| (x * 255.0).round() as u8);
        assert_eq!(to_bytes(trail_color(0.0)), [129, 125, 150]);
        assert_eq!(to_bytes(trail_color(1.0)), [150, 91, 58]);
    }

    #[test]
    fn vortex_tornado_10022_renders_full_funnel_and_despawns_when_reinit_stops() {
        let mut e = Effects::default();
        assert!(e.launch(10022, Vec3::ZERO, Vec3::X, None, 0.8));
        let h = e.last_handle;
        // Refresh via `AGO_ReInit` while flying for 12 ticks (0.2s): grows to full multi-ring funnel.
        for i in 1..=12 {
            e.reinit(h, 10022, Vec3::X * i as f32, Vec3::X, None, 0.8);
            e.update(1.0 / 60.0);
        }
        let sprites = e.sprites();
        assert!(sprites.len() >= 8, "Vortex tornado should emit multi-ring funnel + core (got {})", sprites.len());
        let max_radius = sprites.iter().map(|s| s.size).fold(0.0f32, f32::max);
        assert!(max_radius > 1.2, "Vortex tornado top funnel must be full-sized (got {max_radius})");
        // Stop calling `AGO_ReInit` (simulating `YAM_Poing` returning/dying without `AGO_Kill`):
        // tornado must dissolve and despawn cleanly within ~0.25s instead of getting stuck forever.
        for _ in 0..16 {
            e.update(1.0 / 60.0);
        }
        assert!(e.particles.is_empty(), "Vortex tornado must despawn once AGO_ReInit stops");
        assert!(e.sprites().is_empty());
    }

    #[test]
    fn underwater_swim_bubbles_throttle_rise_and_vary() {
        let mut e = Effects::default();
        // Calling `LaunchAGO(10024)` every frame for 18 frames (0.3s) at the same
        // emitter must throttle instead of stacking 18 identical stationary sprites.
        for _ in 0..18 {
            assert!(e.launch(10024, Vec3::ZERO, Vec3::X, None, 0.0));
            e.update(1.0 / 60.0);
        }
        assert!(!e.particles.is_empty() && e.particles.len() <= 12, "expected throttled burst (got {})", e.particles.len());
        let max_z = e.particles.iter().map(|p| p.position.z).fold(0.0f32, f32::max);
        assert!(max_z > 0.18, "underwater bubbles must rise buoyantly (max_z={max_z})");
        let max_sz = e.particles.iter().map(|p| p.size).fold(0.0f32, f32::max);
        assert!(max_sz < 0.22, "underwater bubbles should be delicate varied sizes (max_sz={max_sz})");
        // After 2.0s with no further emissions, all bubbles pop cleanly.
        for _ in 0..120 {
            e.update(1.0 / 60.0);
        }
        assert!(e.particles.is_empty(), "underwater bubbles must pop cleanly");
    }

    #[test]
    fn flipbook_flames_10010_beams_2021_and_multi_matuvu_slot_10() {
        let mut e = Effects::default();
        // 1. Multi-Matuvu HUD slot 10: second actor hiding slot 10 on the same tick
        // must NOT erase the active reticle shown by the first actor; hiding on the
        // NEXT tick (when nobody shows it) cleanly clears it.
        assert!(e.launch(125, Vec3::new(37.5, 35.0, 0.0), Vec3::new(62.5, 65.0, 100.0), None, 10.0));
        assert!(e.launch(125, Vec3::ZERO, Vec3::ZERO, None, 10.0));
        assert_eq!(e.hud_sprites.len(), 1, "same-tick hide must not wipe active Matuvu reticle");
        e.update(1.0 / 60.0);
        assert!(e.launch(125, Vec3::ZERO, Vec3::ZERO, None, 10.0));
        assert!(e.hud_sprites.is_empty(), "next-tick hide must clear reticle once un-aimed");

        // 2. Flipbook jetpack/exhaust flames (`10010`) advance across single 0.25x0.25 UV tiles.
        assert!(e.launch(10010, Vec3::ZERO, Vec3::NEG_X, None, 1.0));
        e.update(0.02);
        let early = e.sprites();
        assert!(!early.is_empty());
        assert!(early[0].uv[2] - early[0].uv[0] < 0.26, "10010 must use single 4x4 cell UV");
        let early_u0 = early[0].uv[0];
        e.update(0.18);
        let mid = e.sprites();
        assert!(!mid.is_empty());
        assert!(mid[0].uv[0] != early_u0 || mid[0].uv[1] > 0.0, "10010 flipbook frame must advance");

        // 3. Hoodsorcerer magic beam (`2021`) emits Beam ribbons + hand orb + target shield rings.
        let mut eb = Effects::default();
        assert!(eb.launch(2021, Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0), None, 2.0));
        let sp = eb.sprites();
        assert!(sp.iter().any(|s| s.look == TrailLook::Beam), "2021 must emit Beam ribbon segments");
        assert!(sp.iter().any(|s| s.look == TrailLook::Across && s.position.x > 11.0), "2021 must emit target shield halo");
    }

    #[test]
    fn lockjaw_fist_chain_10999_tracks_both_hands_and_ignores_origin_init() {
        let mut e = Effects::default();
        let mat = Ptr::new(r3_data::level::memory::FileId::Fix, 0xfc644);
        // Frame 0 init (`direction == Vec3::ZERO`) must be accepted without drawing to origin.
        assert!(e.launch(10999, Vec3::new(5.0, 5.0, 2.0), Vec3::ZERO, Some(mat), -1.0));
        assert!(e.beams.is_empty());
        // Active left (-1) and right (+1) flying fists draw independent chain beams.
        assert!(e.launch(10999, Vec3::new(5.0, 5.0, 2.0), Vec3::new(13.0, 5.0, 2.0), Some(mat), -1.0));
        assert!(e.launch(10999, Vec3::new(5.0, 6.0, 2.0), Vec3::new(11.0, 6.0, 2.0), Some(mat), 1.0));
        assert_eq!(e.beams.len(), 2);
        // Refreshing the left fist replaces only the left slot.
        assert!(e.launch(10999, Vec3::new(5.0, 5.0, 2.0), Vec3::new(15.0, 5.0, 2.0), Some(mat), -1.0));
        assert_eq!(e.beams.len(), 2);
        let sp = e.sprites();
        assert!(sp.iter().any(|s| s.look == TrailLook::Beam && s.position.x > 13.0));
        // Every chain link must stay within [0, 1] UVs because `sfx/ray_chain.gf`
        // uses `ClampToEdge` with transparent border rows.
        assert!(sp.iter().filter(|s| s.look == TrailLook::Beam).all(|s| s.uv == [0.0, 0.0, 1.0, 1.0]));
        // Expires cleanly once launches stop.
        e.update(0.1);
        assert!(e.beams.is_empty());
    }

    #[test]
    fn controller_beams_and_throttled_ambient_ago_kinds_are_handled() {
        let mut e = Effects::default();
        // Global/camera/weather controllers allocate handles without spawning stray billboards.
        for kind in [175, 1242, 2031, 2033, 3001, 3003, 3005, 3006, 3007, 3299, 4608, 5000, 5005, 5012, 5013] {
            assert!(e.launch(kind, Vec3::ZERO, Vec3::ZERO, None, 1.0), "controller kind {kind} should be handled");
            let h = e.last_handle;
            e.reinit(h, kind, Vec3::ZERO, Vec3::ZERO, None, 1.0);
        }
        assert!(e.particles.is_empty(), "controller AGOs must never spawn stray 3D billboards");
        assert!(e.beams.is_empty());

        // Reflux/storm lightning (2025) emits a 3D beam; Ghost Teensie casting aura (2022,
        // called as `LaunchAGO(2022, ghost_pos, vec(1, 0, 0), mat, 1.5)` in `SET_mTeensyGhost.rule[3]`)
        // emits localized spirit sparkles around `ghost_pos` and NEVER a beam toward `(1, 0, 0)`.
        assert!(e.launch(2025, Vec3::new(0.0, 0.0, 10.0), Vec3::new(4.0, 0.0, 0.0), None, 1.5));
        assert_eq!(e.beams.len(), 1);
        let ghost_pos = Vec3::new(98.65, -82.19, 4.99);
        assert!(e.launch(2022, ghost_pos, Vec3::X, None, 1.5));
        assert_eq!(e.beams.len(), 1, "AGO 2022 must never create a beam toward direction=(1,0,0)");
        let aura_2022: Vec<_> = e.particles.iter().filter(|p| p.kind == 2022).collect();
        assert!(!aura_2022.is_empty(), "AGO 2022 must spawn localized spirit sparkles around the ghost");
        assert!(
            aura_2022.iter().all(|p| p.position.distance(ghost_pos) < 2.0),
            "AGO 2022 sparkles must stay anchored around the ghost, not fly toward (1,0,0)"
        );

        // Continuous fairy motes (3014) throttle per emitter instead of flooding the particle pool.
        for _ in 0..20 {
            assert!(e.launch(3014, Vec3::new(10.0, 5.0, 3.0), Vec3::ZERO, None, 1.0));
        }
        assert_eq!(e.particles.iter().filter(|p| p.kind == 3014).count(), 1);
    }

    #[test]
    fn teensie_cage_magic_2026_and_3500_deduplicate_and_suppress_legacy_in_modern() {
        let mut e = Effects::default();
        let mat = Ptr::new(r3_data::level::memory::FileId::Fix, 0x14b7a4);
        // Repeated per-frame `LaunchAGO(2026)` from a freed Teensie must deduplicate
        // into a single continuously aged beam instead of stacking 4 flickering copies.
        for _ in 0..10 {
            assert!(e.launch(2026, Vec3::new(10.0, 2.0, 4.0), Vec3::new(14.0, 2.0, 4.5), Some(mat), 2.0));
            e.update(1.0 / 60.0);
        }
        assert_eq!(e.beams.len(), 1, "per-frame Teensie magic 2026 must deduplicate in place");
        assert!(e.beams[0].age > 0.12, "deduplicated Teensie beam must accumulate channel age");
        // Classic mode still draws legacy beam ribbons; Modern mode suppresses them for our 3D lightning/volumetric pass.
        assert!(e.sprites_with_options(false).iter().any(|s| s.look == TrailLook::Beam));
        assert!(e.sprites_with_options(true).iter().all(|s| s.look != TrailLook::Beam));
        // Teensie gift conjuration starburst (`LaunchAGO(3500)` with `direction.x >= 500`) creates a volumetric MagicBurst.
        assert!(e.launch(3500, Vec3::new(14.0, 2.0, 4.0), Vec3::new(2500.0, 1.0, 20.0), Some(mat), 2.0));
        assert_eq!(e.magic_bursts.len(), 1);
        // Non-spatial `LaunchAGO(50, (1, 2, 0), ZERO)` parameter call must not spawn stray world billboards.
        let before = e.particles.len();
        assert!(e.launch(50, Vec3::new(1.0, 2.0, 0.0), Vec3::ZERO, Some(mat), 0.0));
        assert_eq!(e.particles.len(), before);
    }

    #[test]
    fn balloon_pop_3500_emits_tumbling_shreds_and_lockjaw_emits_lightning_10998() {
        let mut e = Effects::default();
        let opaque_balloon_mat = Ptr::new(r3_data::level::memory::FileId::Fix, 0x123456);
        let pop_pos = Vec3::new(12.0, 24.0, 88.0);
        // `NIN_m_BallonManager` pops balloons with `LaunchAGO(3500, pos, vec(150, 1.5, 10), cag_ballon.tga, 0)`.
        assert!(e.launch(3500, pop_pos, Vec3::new(150.0, 1.5, 10.0), Some(opaque_balloon_mat), 0.0));
        assert!(e.magic_bursts.is_empty(), "balloon pop must not spawn a Teensie magic burst");
        assert!(e.particles.len() >= 8, "balloon pop must emit a burst of torn rubber shreds");
        assert!(
            e.particles.iter().all(|p| p.kind == 3500 && p.material.is_none()),
            "balloon pop shreds must use procedural alpha material (`None`), never opaque `cag_ballon.tga`"
        );
        let sp = e.sprites_with_options(true);
        assert!(sp.iter().any(|s| s.material.is_none() && s.look == TrailLook::Across));

        // LockJaw electric shock (`emit_lockjaw_lightning`) emits `kind == 10998` beam + sparks.
        let hand = Vec3::new(1.0, 2.0, 3.0);
        let enemy = Vec3::new(7.0, 2.0, 3.5);
        e.emit_lockjaw_lightning(hand, enemy, false);
        assert!(
            e.beams.iter().any(|b| b.kind == 10998 && b.start == hand && b.end == enemy),
            "LockJaw electric shock must emit a 10998 lightning beam between hand and enemy"
        );
        assert!(
            e.particles.iter().any(|p| p.kind == 10998),
            "LockJaw electric shock must burst crackling 10998 electric sparks"
        );
        // Classic mode draws segmented zigzag lightning beams; Modern mode upgrades them in `teensie_magic`.
        assert!(e.sprites_with_options(false).iter().any(|s| s.look == TrailLook::Beam));
        assert!(e.sprites_with_options(true).iter().all(|s| s.look != TrailLook::Beam));
    }

    #[test]
    fn reflux_lightning_and_generic_hit_10018_never_spawns_lightning() {
        let mut e = Effects::default();
        // Generic enemy/object hit (`LaunchAGO(10018)`, used by `GlobalActorModel`, Hoodlums,
        // turtles, plums, etc.) must emit a regular impact particle — NEVER lightning beams or rings!
        assert!(e.launch(10018, Vec3::new(12.0, -14.0, -22.0), Vec3::new(0.5, 0.2, 3.0), None, 0.0));
        assert!(e.beams.is_empty(), "generic hit LaunchAGO(10018) must never emit lightning beams");
        assert!(e.lightning_rings.is_empty(), "generic hit LaunchAGO(10018) must never emit lightning rings");
        assert!(e.particles.iter().any(|p| p.kind == 10018), "generic hit 10018 must emit standard impact particle");
        e.particles.clear();

        // Sky-to-ground lightning strike (`ALW_mRefluxProj_I1.rule[4]`): bolt from +20z down to ground + crater ring + sparks.
        assert!(e.launch(10031, Vec3::new(10.0, -5.0, -6.8), Vec3::new(8.0, 0.2, 0.3), None, 20.0));
        assert!(e.beams.iter().any(|b| b.kind == 10031 && b.start.z > -5.0 && b.end.z < -25.0 && (b.start.z - b.end.z) > 20.0));
        assert_eq!(e.lightning_rings.len(), 1);
        assert!(e.particles.len() >= 8);

        // Phase 3 50-unit Leptys mega lightning beam (`YAM_mRefluxTow40.rule[25]`).
        assert!(e.launch(10032, Vec3::new(18.0, -14.0, 12.0), Vec3::new(50.0, 0.0, 0.0), None, 2.0));
        assert!(e.beams.iter().any(|b| b.kind == 10032 && b.start.distance(b.end) > 45.0));

        // Reflux scepter corona whips, scepter ring, ground crawler, and strike telegraph.
        e.emit_reflux_corona(Vec3::new(18.0, -14.0, -14.0), 3.5, None);
        e.emit_reflux_ring(Vec3::new(18.0, -14.0, -18.0), 3.0, None);
        e.emit_reflux_ground_crawler(Vec3::new(10.0, -14.0, -26.0), Vec3::NEG_X);
        e.emit_reflux_strike_telegraph(Vec3::new(6.0, -10.0, -26.8));
        assert!(e.beams.iter().any(|b| b.kind == 10035));
        assert!(e.lightning_rings.len() >= 4);

        // Classic mode draws zigzag beams; Modern mode suppresses legacy beams for 3D volumetric tubes.
        assert!(e.sprites_with_options(false).iter().any(|s| s.look == TrailLook::Beam));
        assert!(e.sprites_with_options(true).iter().all(|s| s.look != TrailLook::Beam));
        // Everything expires cleanly over 1 second.
        for _ in 0..60 {
            e.update(1.0 / 60.0);
        }
        assert!(e.beams.is_empty());
        assert!(e.lightning_rings.is_empty());
    }

    #[test]
    fn shock_rocket_explosion_emits_shockwave_fire_and_smoke_without_lightning() {
        let mut e = Effects::default();
        let pos = Vec3::new(18.0, -6.0, 4.5);
        // Twin `LaunchAGO(10026)` calls from `YAM_Poing.rule[4]` must dedupe cleanly.
        e.emit_rocket_explosion(pos);
        e.emit_rocket_explosion(pos + Vec3::new(0.2, -0.1, 0.0));
        assert!(e.launch(10026, pos, Vec3::NEG_X, None, 3.0));
        assert_eq!(e.shockwaves.len(), 1, "twin Shock Rocket calls must dedupe into one shockwave");
        let sw = &e.shockwaves[0];
        assert!(sw.is_bomb && sw.end_radius >= 4.0 && sw.end_radius <= 6.0);
        assert!(sw.light_intensity >= 3.5 && sw.light_radius >= 24.0);
        assert!(e.beams.is_empty(), "Shock Rocket explosion must not emit electric lightning beams");
        assert!(e.volumetric_fx.iter().any(|v| v.kind == VolumetricFxKind::SolarFire));
        assert!(e.volumetric_fx.iter().filter(|v| v.kind == VolumetricFxKind::BlastFireball).count() >= 3);
        assert!(e.volumetric_fx.iter().filter(|v| v.kind == VolumetricFxKind::BlastSmoke).count() >= 2);
        assert_eq!(e.lightning_rings.len(), 1, "Shock Rocket explosion must emit one subtle inner blast ring");
        assert!(
            e.lightning_rings.iter().all(|r| r.color[0] > r.color[2] * 1.35),
            "Shock Rocket shockwave ring must be warm pale-gold, not electric blue"
        );
        // Classic mode keeps the legacy 10026 dust sprites; Modern mode hides them in favor of 3D volumetric fire/smoke.
        assert!(!e.sprites_with_options(false).is_empty(), "Classic 2003 mode must keep 10026 sprites");
        assert!(e.sprites_with_options(true).is_empty(), "Modern mode must hide legacy 10026 cards inside rocket blast");
        // Everything expires cleanly over 1.6s.
        for _ in 0..96 {
            e.update(1.0 / 60.0);
        }
        assert!(e.shockwaves.is_empty());
        assert!(e.volumetric_fx.is_empty());
        assert!(e.lightning_rings.is_empty());
    }
}
