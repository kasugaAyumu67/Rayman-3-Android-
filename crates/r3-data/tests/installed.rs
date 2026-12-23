//! Checks against an installed copy of the game. Skipped when none is found
//! (set R3_DATA to the data folder to point at one).

use std::path::PathBuf;

use r3_data::{cnt::CntArchive, gf, install};

fn data() -> Option<PathBuf> {
    std::env::var_os("R3_DATA").map(PathBuf::from).or_else(install::guess)
}

#[test]
fn every_texture_in_every_archive_decodes() {
    let Some(dir) = data() else {
        eprintln!("no installed game found, skipping");
        return;
    };
    for name in ["vignette.cnt", "tex32_1.cnt", "tex32_2.cnt", "tex16_1.cnt", "tex16_2.cnt"] {
        let archive = CntArchive::open(dir.join(name)).unwrap();
        assert!(!archive.entries().is_empty(), "{name} is empty");
        for e in archive.entries() {
            let raw = archive.read(e).unwrap();
            let t = gf::decode(&raw).unwrap_or_else(|err| panic!("{name}: {}: {err}", e.path));
            let (w, h) = (t.width(), t.height());
            assert_eq!(t.mips[0].rgba.len(), (w * h * 4) as usize);
        }
        eprintln!("{name}: {} textures ok", archive.entries().len());
    }
}
