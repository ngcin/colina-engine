//! Package check: verify a package boots without opening a window.
//!
//! The check runs the non-window boot steps against a view that uploads
//! nothing, then reports every problem one English line at a time. It never
//! creates a play session, opens a window or touches the user data folder.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use colina_asset::TextureFilterSetting;
use colina_audio::SilentSink;
use colina_engine::{
    Camera2d, Fit, GpuCounts, OverlayQuad, ParticleCols, ScaleCols, SpriteCols, TextCols, UiCols,
};
use colina_host::{parse_manifest, Runtime, Services, View};

use crate::package_run::boot_package_lines;

/// A view for checks: every upload is a no-op, drawing succeeds, and the
/// logical size is the runner's reference 1280x720 frame.
pub(crate) struct EmptyView;

impl View for EmptyView {
    fn size(&self) -> (u32, u32) {
        (1280, 720)
    }

    fn visible_sprites(&self) -> u32 {
        0
    }

    fn gpu_counts(&self) -> GpuCounts {
        GpuCounts::default()
    }

    fn upload_texture(
        &mut self,
        _slot: u32,
        _width: u32,
        _height: u32,
        _rgba: &[u8],
        _filter: TextureFilterSetting,
    ) -> Result<(), String> {
        Ok(())
    }

    fn release_texture(&mut self, _slot: u32) {}

    fn upload_text_atlas(
        &mut self,
        _page: u32,
        _width: u32,
        _height: u32,
        _rgba: &[u8],
    ) -> Result<(), String> {
        Ok(())
    }

    fn set_camera(&mut self, _camera: Camera2d, _fit: Fit) {}

    fn render(
        &mut self,
        _cols: SpriteCols<'_>,
        _overlay: Option<OverlayQuad>,
        _particles: Option<ParticleCols<'_>>,
        _text: Option<TextCols<'_>>,
        _ui: Option<UiCols<'_>>,
        _scale: Option<ScaleCols<'_>>,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// Platform services for a check: no clocks, and every red line is collected
/// as a problem instead of printed.
struct CheckServices {
    lines: Rc<RefCell<Vec<String>>>,
}

impl Services for CheckServices {
    fn now_ms(&self) -> f64 {
        0.0
    }

    fn sim_clock(&self) -> Box<dyn FnMut() -> f64> {
        Box::new(|| 0.0)
    }

    fn error(&self, line: &str) {
        self.lines.borrow_mut().push(line.to_owned());
    }
}

/// Collapse an embedded newline so one problem stays one line.
fn flatten(text: &str) -> String {
    if text.contains('\n') || text.contains('\r') {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        text.to_owned()
    }
}

/// Count the regular files under a package directory.
fn count_files(root: &Path) -> Result<usize, String> {
    let mut count = 0usize;
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|error| format!("read directory {} failed: {error}", dir.display()))?;
        for entry in entries {
            let entry = entry
                .map_err(|error| format!("read directory {} failed: {error}", dir.display()))?;
            let file_type = entry
                .file_type()
                .map_err(|error| format!("read {} failed: {error}", entry.path().display()))?;
            if file_type.is_dir() {
                pending.push(entry.path());
            } else if file_type.is_file() {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Check a package: the manifest, font, asset index, textures, packs, clips
/// and sets, audio, entry scene and project script. On success returns the
/// number of files under the package directory; otherwise every problem is
/// one English line.
pub(crate) fn check_package(package_dir: &Path) -> Result<usize, Vec<String>> {
    let mut problems = Vec::new();

    // 1. The manifest: fatal lines end the check, warnings are problems too.
    let manifest_path = package_dir.join("build.cln");
    match std::fs::read_to_string(&manifest_path) {
        Err(error) => {
            problems.push(format!("manifest read failed: {error}"));
            return Err(problems);
        }
        Ok(text) => match parse_manifest(&text) {
            Err(error) => {
                problems.push(flatten(&error));
                return Err(problems);
            }
            Ok(checked) => {
                for line in &checked.fatal {
                    problems.push(flatten(line));
                }
                for line in &checked.errors {
                    problems.push(flatten(line));
                }
                if checked.manifest.is_none() && checked.fatal.is_empty() {
                    problems.push("manifest is missing".to_owned());
                }
                if checked.manifest.is_none() {
                    return Err(problems);
                }
            }
        },
    }

    // 3..9. The non-window boot steps against an empty view.
    let service_lines = Rc::new(RefCell::new(Vec::new()));
    let mut runtime = Runtime::new(
        Box::new(CheckServices {
            lines: Rc::clone(&service_lines),
        }),
        Box::new(SilentSink::new()),
    );
    let mut view = EmptyView;
    let mut boot_lines = Vec::new();
    let booted = boot_package_lines(&mut runtime, &mut view, package_dir, &mut boot_lines);
    for line in boot_lines {
        problems.push(flatten(&line));
    }
    for line in service_lines.borrow().iter() {
        problems.push(flatten(line));
    }
    if let Err(error) = booted {
        problems.push(flatten(&error));
    }
    if !problems.is_empty() {
        return Err(problems);
    }

    count_files(package_dir).map_err(|error| vec![flatten(&error)])
}

/// The `colina check <package>` entry: prints the result and returns the
/// process exit code.
pub(crate) fn check(package_dir: &Path) -> u8 {
    match check_package(package_dir) {
        Ok(files) => {
            println!("check ok: {files} files");
            0
        }
        Err(problems) => {
            for line in problems {
                eprintln!("{line}");
            }
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempPackage {
        dir: PathBuf,
    }

    impl Drop for TempPackage {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    const GOOD_MANIFEST: &str = r#"{
        "format": "colina",
        "kind": "desktop",
        "version": 1,
        "project": {"name": "check-test"},
        "entryScene": {"file": "scene.scene"},
        "script": {"file": "boot.js"},
        "font": {"file": "font.ttf"}
    }"#;

    fn assets_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets")
    }

    fn write_file(dir: &Path, name: &str, bytes: &[u8]) {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create fixture directory");
        }
        std::fs::write(&path, bytes).expect("write fixture file");
    }

    fn good_package() -> TempPackage {
        let dir = std::env::temp_dir().join(format!(
            "colina-check-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp package");
        let package = TempPackage { dir };
        write_file(&package.dir, "build.cln", GOOD_MANIFEST.as_bytes());
        let scene =
            std::fs::read(assets_dir().join("scenes/boot.scene")).expect("boot scene fixture");
        write_file(&package.dir, "scene.scene", &scene);
        let script =
            std::fs::read(assets_dir().join("scripts/boot.js")).expect("boot script fixture");
        write_file(&package.dir, "boot.js", &script);
        let font =
            std::fs::read(assets_dir().join("fonts/colina-placeholder.ttf")).expect("font fixture");
        write_file(&package.dir, "font.ttf", &font);
        package
    }

    #[test]
    fn check_accepts_a_good_package() {
        let package = good_package();
        assert_eq!(check_package(&package.dir), Ok(4));
    }

    #[test]
    fn check_accepts_two_scenes_and_reports_a_missing_or_broken_extra_scene() {
        let package = good_package();
        let scene =
            std::fs::read(assets_dir().join("scenes/boot.scene")).expect("boot scene fixture");
        let manifest = r#"{
            "format": "colina",
            "kind": "desktop",
            "version": 1,
            "project": {"name": "check-scenes"},
            "entryScene": {"file": "scene.scene"},
            "script": {"file": "boot.js"},
            "font": {"file": "font.ttf"},
            "scenes": [
                {"key": "scene.scene", "file": "scene.scene"},
                {"key": "extra.scene", "file": "extra.scene"}
            ]
        }"#;
        write_file(&package.dir, "build.cln", manifest.as_bytes());
        write_file(&package.dir, "extra.scene", &scene);
        assert_eq!(check_package(&package.dir), Ok(5));

        std::fs::remove_file(package.dir.join("extra.scene")).expect("remove extra scene");
        let problems = check_package(&package.dir).expect_err("a missing scene fails the check");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("scene extra.scene: read failed:"),
            "{problems:?}"
        );

        write_file(&package.dir, "extra.scene", b"not a scene file");
        let problems = check_package(&package.dir).expect_err("a broken scene fails the check");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("scenes: "), "{problems:?}");
    }

    #[test]
    fn check_accepts_and_rejects_tileset_rows_in_the_manifest() {
        let package = good_package();
        let tileset = r#"{"format":"colina","version":1,"kind":"tileset","tile_size":[16,16],"sources":[],"terrains":[]}"#;
        let manifest_with = |text: &str| {
            serde_json::json!({
                "format": "colina",
                "kind": "desktop",
                "version": 1,
                "project": {"name": "check-tilesets"},
                "entryScene": {"file": "scene.scene"},
                "script": {"file": "boot.js"},
                "font": {"file": "font.ttf"},
                "tilesets": [
                    {"key": "tilesets/demo.tileset", "guid": "0193c0de-0000-7000-8000-000000000001", "text": text}
                ]
            })
            .to_string()
        };
        write_file(&package.dir, "build.cln", manifest_with(tileset).as_bytes());
        assert_eq!(check_package(&package.dir), Ok(4));

        write_file(
            &package.dir,
            "build.cln",
            manifest_with("not a tileset").as_bytes(),
        );
        let problems = check_package(&package.dir).expect_err("a broken tileset fails the check");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("tilesets: "), "{problems:?}");
    }

    #[test]
    fn check_reports_one_line_for_a_bad_manifest_root_field() {
        let package = good_package();
        let manifest = GOOD_MANIFEST.replace("\"format\": \"colina\"", "\"format\": \"other\"");
        write_file(&package.dir, "build.cln", manifest.as_bytes());
        let problems = check_package(&package.dir).expect_err("bad format fails");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("manifest format"), "{problems:?}");
    }

    #[test]
    fn check_reports_one_line_for_a_missing_texture_file() {
        let package = good_package();
        let manifest = r#"{
            "format": "colina",
            "kind": "desktop",
            "version": 1,
            "project": {"name": "check-test"},
            "entryScene": {"file": "scene.scene"},
            "script": {"file": "boot.js"},
            "font": {"file": "font.ttf"},
            "textures": [
                {"guid": "0189a000-0000-7000-8000-000000000001", "key": "sprites/missing.png", "file": "bakes/missing.baked"}
            ]
        }"#;
        write_file(&package.dir, "build.cln", manifest.as_bytes());
        let problems = check_package(&package.dir).expect_err("missing texture fails");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("texture sprites/missing.png:"),
            "{problems:?}"
        );
    }

    #[test]
    fn check_reports_one_line_for_a_broken_scene() {
        let package = good_package();
        write_file(&package.dir, "scene.scene", b"not a scene file");
        let problems = check_package(&package.dir).expect_err("broken scene fails");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("entry scene rejected:"),
            "{problems:?}"
        );
    }

    #[test]
    fn check_reports_one_line_for_a_broken_script() {
        let package = good_package();
        write_file(
            &package.dir,
            "boot.js",
            b"throw new Error('broken script');",
        );
        let problems = check_package(&package.dir).expect_err("broken script fails");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("script rejected:"), "{problems:?}");
    }

    #[test]
    fn check_reports_a_missing_package_as_one_line() {
        let package = good_package();
        let missing = package.dir.join("no-such-directory");
        let problems = check_package(&missing).expect_err("missing package fails");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("manifest read failed:"),
            "{problems:?}"
        );
    }
}
