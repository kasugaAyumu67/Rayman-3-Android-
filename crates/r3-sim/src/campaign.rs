//! Canonical Rayman 3 campaign progression manifest (all 9 worlds and their
//! exact ordered stage chain verified against `Gamedatabin` level scripts).

/// A single level/stage in the Rayman 3 main campaign.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CampaignStage {
    /// Canonical lowercase level name in `Gamedatabin` (e.g. `"intro_10"`).
    pub id: &'static str,
    /// Human-readable stage title for UI and pause menus.
    pub title: &'static str,
    /// World / environment number (`1..=9`, matching `"global".Int_123`).
    pub env: u8,
    /// False for non-gameplay epilogue maps (`staff` credits and `endgame`).
    pub playable: bool,
}

/// One of the 9 main worlds of Rayman 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CampaignWorld {
    /// World / environment number (`1..=9`).
    pub env: u8,
    /// Official English world name.
    pub name: &'static str,
    /// Ordered stages belonging to this world.
    pub stages: &'static [CampaignStage],
}

impl CampaignWorld {
    /// First stage of this world.
    pub fn first_stage(&self) -> &'static CampaignStage {
        &self.stages[0]
    }

    /// Number of playable gameplay stages in this world (excluding `staff`/`endgame`).
    pub fn playable_count(&self) -> usize {
        self.stages.iter().filter(|s| s.playable).count()
    }
}

/// First stage of a brand-new Rayman 3 campaign.
pub const CAMPAIGN_START_LEVEL: &str = "intro_10";

/// Total number of Teensie cages across all 9 worlds of Rayman 3.
pub const TOTAL_CAMPAIGN_CAGES: i32 = 60;

/// Complete, ordered Rayman 3 campaign graph from `intro_10` to `endgame`.
pub const CAMPAIGN_WORLDS: &[CampaignWorld] = &[
    CampaignWorld {
        env: 1,
        name: "The Fairy Council",
        stages: &[
            CampaignStage { id: "intro_10", title: "Glade of Dreams", env: 1, playable: true },
            CampaignStage { id: "intro_15", title: "Outer Council", env: 1, playable: true },
            CampaignStage { id: "intro_17", title: "Council Chambers", env: 1, playable: true },
            CampaignStage { id: "intro_20", title: "Heart of the World", env: 1, playable: true },
            CampaignStage { id: "menu_00", title: "Teensie Hall — Portal", env: 1, playable: true },
            CampaignStage { id: "sk8_00", title: "Teensie Highway I", env: 1, playable: true },
        ],
    },
    CampaignWorld {
        env: 2,
        name: "Clearleaf Forest",
        stages: &[
            CampaignStage { id: "wood_11", title: "Forest Clearing", env: 2, playable: true },
            CampaignStage { id: "wood_10", title: "Hoodlum Outpost", env: 2, playable: true },
            CampaignStage { id: "wood_19", title: "Doctor's Trail", env: 2, playable: true },
            CampaignStage { id: "wood_50", title: "Master Kaag", env: 2, playable: true },
            CampaignStage { id: "menu_10", title: "Otto Psi's Office", env: 2, playable: true },
            CampaignStage { id: "sk8_10", title: "Teensie Highway II", env: 2, playable: true },
        ],
    },
    CampaignWorld {
        env: 3,
        name: "The Bog of Murk",
        stages: &[
            CampaignStage { id: "swamp_60", title: "Misty Marsh", env: 3, playable: true },
            CampaignStage { id: "swamp_82", title: "Bégoniax's Bayou", env: 3, playable: true },
            CampaignStage { id: "swamp_81", title: "Swamp Rapids", env: 3, playable: true },
            CampaignStage { id: "swamp_83", title: "Count Razoff's Grounds", env: 3, playable: true },
            CampaignStage { id: "swamp_50", title: "Razoff's Mansion", env: 3, playable: true },
            CampaignStage { id: "swamp_51", title: "Razoff's Dungeon", env: 3, playable: true },
        ],
    },
    CampaignWorld {
        env: 4,
        name: "The Land of the Livid Dead",
        stages: &[
            CampaignStage { id: "moor_00", title: "Livid Shores", env: 4, playable: true },
            CampaignStage { id: "moor_30", title: "Tower of the Dead", env: 4, playable: true },
            CampaignStage { id: "moor_60", title: "Céloche's Lake", env: 4, playable: true },
            CampaignStage { id: "moor_19", title: "Roméo's Courtyard", env: 4, playable: true },
            CampaignStage { id: "menu_20", title: "Roméo Patti's Office", env: 4, playable: true },
            CampaignStage { id: "sk8_20", title: "Teensie Highway III", env: 4, playable: true },
        ],
    },
    CampaignWorld {
        env: 5,
        name: "The Desert of the Knaaren",
        stages: &[
            CampaignStage { id: "knaar_10", title: "Knaaren Caverns", env: 5, playable: true },
            CampaignStage { id: "knaar_20", title: "Underground Tunnels", env: 5, playable: true },
            CampaignStage { id: "knaar_30", title: "Halls of Trials", env: 5, playable: true },
            CampaignStage { id: "knaar_45", title: "Arena Antechamber", env: 5, playable: true },
            CampaignStage { id: "knaar_60", title: "Reflux the Knaaren", env: 5, playable: true },
            CampaignStage { id: "knaar_69", title: "Path to the Leptys", env: 5, playable: true },
            CampaignStage { id: "knaar_70", title: "Temple of the Leptys", env: 5, playable: true },
            CampaignStage { id: "menu_30", title: "Gonzo's Office", env: 5, playable: true },
        ],
    },
    CampaignWorld {
        env: 6,
        name: "The Longest Shortcut",
        stages: &[
            CampaignStage { id: "flash_20", title: "Hall of Doors", env: 6, playable: true },
            CampaignStage { id: "flash_30", title: "Crystal Mirrors", env: 6, playable: true },
            CampaignStage { id: "flash_10", title: "Teensie Shipyard", env: 6, playable: true },
        ],
    },
    CampaignWorld {
        env: 7,
        name: "The Summit Beyond the Clouds",
        stages: &[
            CampaignStage { id: "sea_10", title: "The Looming Sea", env: 7, playable: true },
            CampaignStage { id: "mount_50", title: "Snowy Slopes", env: 7, playable: true },
            CampaignStage { id: "mount_4x", title: "Avalanche Run", env: 7, playable: true },
        ],
    },
    CampaignWorld {
        env: 8,
        name: "Hoodlum Headquarters",
        stages: &[
            CampaignStage { id: "fact_40", title: "Outer Refinery", env: 8, playable: true },
            CampaignStage { id: "fact_50", title: "Plum Juice Factory", env: 8, playable: true },
            CampaignStage { id: "fact_55", title: "Lava Foundry", env: 8, playable: true },
            CampaignStage { id: "fact_34", title: "Boiler Room", env: 8, playable: true },
            CampaignStage { id: "fact_22", title: "Horrible Machine", env: 8, playable: true },
        ],
    },
    CampaignWorld {
        env: 9,
        name: "The Tower of the Leptys",
        stages: &[
            CampaignStage { id: "tower_10", title: "Tower Ascent", env: 9, playable: true },
            CampaignStage { id: "tower_20", title: "Hoodlum Bastion", env: 9, playable: true },
            CampaignStage { id: "tower_30", title: "Upper Spire", env: 9, playable: true },
            CampaignStage { id: "tower_40", title: "Reflux's Awakening", env: 9, playable: true },
            CampaignStage { id: "lept_15", title: "Final Battle", env: 9, playable: true },
            CampaignStage { id: "staff", title: "End Credits", env: 9, playable: false },
            CampaignStage { id: "endgame", title: "Campaign Complete", env: 9, playable: false },
        ],
    },
];

/// Returns true ONLY for Rayman 3's menu-return sentinel maps (`menumap`, `menu_40`).
///
/// Crucially, `menu_00`, `menu_10`, `menu_20`, and `menu_30` are playable
/// Teensie Doctor intermission levels and MUST NOT be treated as menu exits!
pub fn is_return_to_menu_map(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(lower.as_str(), "menumap" | "menu_40")
}

/// Iterates over every stage in the campaign in canonical play order.
pub fn all_stages() -> impl Iterator<Item = &'static CampaignStage> {
    CAMPAIGN_WORLDS.iter().flat_map(|w| w.stages.iter())
}

/// Total number of playable gameplay stages across all 9 worlds (excluding `staff`/`endgame`).
pub fn playable_stage_count() -> usize {
    all_stages().filter(|s| s.playable).count()
}

/// Looks up a stage by level name (case-insensitive), returning its global
/// campaign index (`0..`), its parent world, and the stage descriptor.
pub fn find_stage(name: &str) -> Option<(usize, &'static CampaignWorld, &'static CampaignStage)> {
    let lower = name.trim().to_ascii_lowercase();
    let mut idx = 0usize;
    for world in CAMPAIGN_WORLDS {
        for stage in world.stages {
            if stage.id == lower {
                return Some((idx, world, stage));
            }
            idx += 1;
        }
    }
    None
}

/// Looks up a campaign world by environment number (`1..=9`).
pub fn world_by_env(env: u8) -> Option<&'static CampaignWorld> {
    CAMPAIGN_WORLDS.iter().find(|w| w.env == env)
}

/// Returns the next stage in the canonical campaign sequence, if any.
pub fn next_stage(name: &str) -> Option<&'static CampaignStage> {
    let (idx, _, _) = find_stage(name)?;
    all_stages().nth(idx + 1)
}

/// Human-readable label for any level name (campaign title or raw level ID).
pub fn display_stage_label(name: &str) -> String {
    if let Some((_, world, stage)) = find_stage(name) {
        format!("{} · {}", world.name, stage.title)
    } else {
        name.to_owned()
    }
}
