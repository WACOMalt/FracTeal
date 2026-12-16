//! Saved scenes: every fractal / render setting plus the camera view, one
//! JSON file per scene. The saved view is the scene's home view: loading the
//! scene and "Reset view" both go there.

use crate::camera::Camera;
use crate::params::Params;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Bumped only for changes old files cannot be read through `#[serde(default)]`.
pub const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedScene {
    pub fracteal_scene: u32,
    pub name: String,
    /// Seconds since 1970, for sorting newest first.
    #[serde(default)]
    pub saved_at: u64,
    pub camera: Camera,
    pub params: Params,
}

/// A scene on disk.
#[derive(Clone, Debug)]
pub struct Entry {
    pub scene: SavedScene,
    pub path: PathBuf,
}

/// The folder holding the scene files.
pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: PathBuf) -> Self {
        Store { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// All readable scenes, newest first. Files that fail to parse are
    /// skipped with a warning so one bad file cannot hide the rest.
    pub fn list(&self) -> Vec<Entry> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        let mut v: Vec<Entry> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .filter_map(|path| match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| {
                serde_json::from_str::<SavedScene>(&s).map_err(|e| e.to_string())
            }) {
                Ok(scene) => Some(Entry { scene, path }),
                Err(e) => {
                    log::warn!("skipping scene {}: {e}", path.display());
                    None
                }
            })
            .collect();
        v.sort_by(|a, b| b.scene.saved_at.cmp(&a.scene.saved_at).then_with(|| a.scene.name.cmp(&b.scene.name)));
        v
    }

    /// Saves `scene`, replacing the existing file of a scene with the same
    /// name (case-insensitive) if there is one.
    pub fn save(&self, scene: &SavedScene, existing: &[Entry]) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(&self.dir)?;
        let path = match existing.iter().find(|e| e.scene.name.eq_ignore_ascii_case(&scene.name)) {
            Some(e) => e.path.clone(),
            None => self.free_path(&scene.name),
        };
        let json = serde_json::to_string_pretty(scene).map_err(std::io::Error::other)?;
        // Write then rename, so a crash never leaves a half-written scene.
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, &path)?;
        Ok(path)
    }

    pub fn delete(&self, entry: &Entry) -> std::io::Result<()> {
        std::fs::remove_file(&entry.path)
    }

    /// A file name from the scene name that no other file uses.
    fn free_path(&self, name: &str) -> PathBuf {
        let slug = slug(name);
        let mut path = self.dir.join(format!("{slug}.json"));
        let mut n = 2;
        while path.exists() {
            path = self.dir.join(format!("{slug}-{n}.json"));
            n += 1;
        }
        path
    }
}

/// Lower-case letters, digits and dashes only; never empty.
pub fn slug(name: &str) -> String {
    let mut s = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
    }
    let s = s.trim_end_matches('-').chars().take(48).collect::<String>();
    if s.is_empty() { "scene".into() } else { s }
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Formula;

    fn scene(name: &str, t: u64) -> SavedScene {
        SavedScene {
            fracteal_scene: FORMAT_VERSION,
            name: name.into(),
            saved_at: t,
            camera: Camera::look_at(glam::Vec3::new(1.0, -2.0, 0.5), glam::Vec3::ZERO),
            params: Params::for_formula(Formula::Mandelbox),
        }
    }

    #[test]
    fn save_list_update_delete() {
        let dir = std::env::temp_dir().join(format!("fracteal-scenes-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::new(dir.clone());
        assert!(store.list().is_empty());

        store.save(&scene("My Box!", 1), &store.list()).unwrap();
        store.save(&scene("other", 2), &store.list()).unwrap();
        let l = store.list();
        assert_eq!(l.iter().map(|e| e.scene.name.as_str()).collect::<Vec<_>>(), ["other", "My Box!"]);
        assert_eq!(l[1].path.file_name().unwrap(), "my-box.json");
        assert_eq!(l[1].scene.params, Params::for_formula(Formula::Mandelbox));

        // same name, different case: updates in place
        let mut s = scene("my box!", 3);
        s.params.iterations = 7;
        store.save(&s, &l).unwrap();
        let l = store.list();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].scene.params.iterations, 7);

        // a broken file is skipped, not fatal
        std::fs::write(dir.join("broken.json"), "{ nope").unwrap();
        assert_eq!(store.list().len(), 2);

        store.delete(&l[0]).unwrap();
        assert_eq!(store.list().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn old_files_fill_missing_fields() {
        // A file without most params still loads, with defaults for the rest.
        let json = r#"{"fracteal_scene":1,"name":"x","camera":{"pos":[0,-3,0],"rot":[0,0,0,1]},
                      "params":{"formula":"Menger","iterations":9}}"#;
        let s: SavedScene = serde_json::from_str(json).unwrap();
        assert_eq!(s.params.formula, Formula::Menger);
        assert_eq!(s.params.iterations, 9);
        assert_eq!(s.params.max_steps, Params::default().max_steps);
    }

    #[test]
    fn slugs() {
        assert_eq!(slug("My Box!"), "my-box");
        assert_eq!(slug("  ---  "), "scene");
        assert_eq!(slug("Été 2026"), "t-2026");
    }
}
