//! Prints where a character stands and which way its matrix axes point:
//! `cargo run --release -p r3-sim --example where_is -- <level> <name>`
use r3_data::level::character::Characters;
use r3_data::level::Level;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("usage: where_is <level> <name>")?;
    let want = args.next().ok_or("usage: where_is <level> <name>")?;
    let dir = r3_data::install::guess().ok_or("no game data found (set R3_DATA)")?;
    let level = Level::load(&dir, &name)?;
    let characters = Characters::read(&level)?;
    for c in &characters.characters {
        if level.scene.nodes[c.node].title().eq_ignore_ascii_case(&want) {
            let m = c.transform;
            let v = |c: [f32; 4]| [c[0], c[1], c[2]];
            println!("position {:?}\nx {:?}\ny {:?}\nz {:?}", v(m[3]), v(m[0]), v(m[1]), v(m[2]));
        }
    }
    Ok(())
}
