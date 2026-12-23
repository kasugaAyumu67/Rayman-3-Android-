//! Lists a CNT archive: `cargo run --example cnt_list <file.cnt> [folder...]`
//! Without folders: folder names with file counts. With folders: their files.
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: cnt_list <file.cnt> [folder...]");
    let wanted: Vec<String> = args.collect();
    let a = r3_data::cnt::CntArchive::open(std::path::Path::new(&path)).expect("open");
    let mut folders = std::collections::BTreeMap::<String, Vec<&str>>::new();
    for e in a.entries() {
        folders.entry(e.dir().to_owned()).or_default().push(e.name());
    }
    for (folder, files) in &folders {
        if wanted.is_empty() {
            println!("{:<16} {}", if folder.is_empty() { "(root)" } else { folder }, files.len());
        } else if wanted.iter().any(|w| w == folder || (w == "(root)" && folder.is_empty())) {
            println!("{}: {}", if folder.is_empty() { "(root)" } else { folder }, files.join(" "));
        }
    }
}
