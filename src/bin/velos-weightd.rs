//! `velos-weightd <model_dir> [--tp N] [--ep N] --out <dir>`: loads every
//! rank's weights onto its device, publishes one manifest per rank in
//! `<dir>`, and holds the weights until killed.

use velos_infer::weight_daemon::{run, DaemonConfig};

fn main() {
    let cfg = match DaemonConfig::from_args(std::env::args().skip(1)) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("velos-weightd: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&cfg) {
        eprintln!("velos-weightd: {e}");
        std::process::exit(1);
    }
}
