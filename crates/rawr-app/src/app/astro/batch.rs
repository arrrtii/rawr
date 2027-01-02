//! Noninteractive replay. Only paths explicitly supplied by the caller can be
//! opened. A setup supplies a recipe and names, never a path or a destination.
use super::{
    export::{Progress, Renderer},
    files::{self, Output},
    integrate::Registration,
    recipe::MAX_FILES,
    scan::Scan,
};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

const HELP: &str = "rawr --astro-batch <master|edited|dng|tiff|detail X Y|crop X Y|starless|stars|mosaic|photometry> <setup.rawrastro> <input>...\nDetail (2x) and crop (1:1) take the zero-based output pixel coordinates of the center. Supply every original and calibration input explicitly. Writes a unique sibling of the reference. No catalog changes.";

struct Console;
impl Progress for Console {
    fn path(&self, path: &Path) {
        eprintln!("{}", path.display());
    }
    fn message(&self, text: &str) {
        eprintln!("{text}");
    }
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<String, String> {
    let kind = match args.next().as_deref().and_then(|v| v.to_str()) {
        Some("--help") => return Ok(HELP.to_owned()),
        Some("master") => Output::Master,
        Some("edited") => Output::Fits,
        Some("dng") => Output::Dng,
        Some("tiff") => Output::Tiff,
        Some(operation @ ("detail" | "crop")) => {
            let mut coordinate = || {
                args.next()
                    .and_then(|v| v.to_str()?.parse::<u32>().ok())
                    .ok_or_else(|| HELP.to_owned())
            };
            let at = [coordinate()?, coordinate()?];
            if operation == "crop" {
                Output::Crop(at)
            } else {
                Output::Detail(at)
            }
        }
        Some("stars") => Output::Stars,
        Some("starless") => Output::Starless,
        Some("mosaic") => Output::Mosaic,
        Some("photometry") => Output::Photometry,
        _ => return Err(HELP.to_owned()),
    };
    let setup = PathBuf::from(args.next().ok_or_else(|| HELP.to_owned())?);
    let inputs: Vec<_> = args.take(MAX_FILES + 1).map(PathBuf::from).collect();
    if inputs.is_empty() || inputs.len() > MAX_FILES {
        return Err(HELP.to_owned());
    }
    let (recipe, paths) = files::load_setup(&setup, &inputs)?;
    let stop = AtomicBool::new(false);
    let (scan, _) = Scan::read(paths, &recipe, &stop, |p| Console.path(p))?;
    let renderer = Renderer {
        cache: None,
        stop: &stop,
        notify: &Console,
    };
    let saved = renderer.save(&scan, &recipe, kind, &mut Registration::default())?;
    if let Some(warning) = saved.warning {
        return Err(format!(
            "Saved {} with warning: {warning}",
            saved.path.display()
        ));
    }
    if saved.headroom > 0. {
        eprintln!("DNG highlight headroom {:.3} EV", saved.headroom);
    }
    Ok(saved.path.display().to_string())
}
