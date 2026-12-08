use image::codecs::ico::{IcoEncoder, IcoFrame};
use image::{imageops, ExtendedColorType, RgbaImage};
use std::{env, error::Error, fs, path::PathBuf};

const BRAND: &str = "assets/enose-brand-transparent.png";

fn scaled(art: &RgbaImage, size: u32) -> RgbaImage {
    imageops::resize(art, size, size, imageops::FilterType::Lanczos3)
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed={BRAND}");
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is missing")?);
    let art = image::open(BRAND)?.into_rgba8();

    fs::write(out.join("brand-384.rgba"), scaled(&art, 384).as_raw())?;
    fs::write(out.join("brand-64.rgba"), scaled(&art, 64).as_raw())?;

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let icon = out.join("enose.ico");
        let frames = [16, 24, 32, 48, 64, 128, 256]
            .into_iter()
            .map(|size| {
                IcoFrame::as_png(
                    scaled(&art, size).as_raw(),
                    size,
                    size,
                    ExtendedColorType::Rgba8,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        IcoEncoder::new(fs::File::create(&icon)?).encode_images(&frames)?;

        winresource::WindowsResource::new()
            .set("ProductName", "E-Nose Signal Processing")
            .set("FileDescription", "E-Nose Signal Processing")
            .set_icon(icon.to_str().ok_or("Icon output path is not UTF-8")?)
            .compile()?;
    }
    Ok(())
}
