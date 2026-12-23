//! Writes textures of a CNT archive as PNG:
//! `cargo run -p r3-data --example gf_export -- <file.cnt> <out dir> [folder or path...]`
use std::io::BufWriter;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [cnt, out, wanted @ ..] = args.as_slice() else {
        eprintln!("usage: gf_export <file.cnt> <out dir> [folder or path...]");
        std::process::exit(2);
    };
    let archive = r3_data::cnt::CntArchive::open(cnt).expect("open archive");
    for entry in archive.entries() {
        let dir = if entry.dir().is_empty() { "(root)" } else { entry.dir() };
        if !wanted.is_empty() && !wanted.iter().any(|w| w == dir || w.eq_ignore_ascii_case(&entry.path)) {
            continue;
        }
        let tex = match archive.read(entry).map_err(|e| e.to_string()).and_then(|raw| r3_data::gf::decode(&raw).map_err(|e| e.to_string())) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("{}: {e}", entry.path);
                continue;
            }
        };
        let img = &tex.mips[0];
        let path = Path::new(out).join(Path::new(&entry.path).with_extension("png"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut enc = png::Encoder::new(BufWriter::new(std::fs::File::create(&path).unwrap()), img.width, img.height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&img.rgba).unwrap();
        println!("{} {}x{}", path.display(), img.width, img.height);
    }
}
