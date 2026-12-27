use std::{
    fs,
    io::{self, ErrorKind},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const LIMIT: usize = 10;

#[derive(Clone, Default)]
pub struct RecentFiles(Vec<PathBuf>);

impl RecentFiles {
    pub fn load(file: &Path) -> io::Result<Self> {
        let bytes = match fs::read(file) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(error) => return Err(error),
        };
        let mut history = Self::default();
        match serde_json::from_slice::<Vec<PathBuf>>(&bytes) {
            Ok(paths) => {
                for path in paths.into_iter().rev() {
                    if path.is_absolute() && !path.as_os_str().as_encoded_bytes().contains(&0) {
                        history.record(path);
                    }
                }
            }
            Err(error) => log::warn!("Ignoring unreadable recent files list: {error}"),
        }
        Ok(history)
    }

    pub fn paths(&self) -> &[PathBuf] {
        &self.0
    }

    pub fn record(&mut self, path: PathBuf) {
        self.0.retain(|item| item != &path);
        self.0.insert(0, path);
        self.0.truncate(LIMIT);
    }

    pub fn save(&self, file: &Path) -> io::Result<()> {
        let directory = file.parent().expect("history is in the app data directory");
        fs::create_dir_all(directory)?;
        let mut tmp = NamedTempFile::new_in(directory)?;
        serde_json::to_writer(tmp.as_file_mut(), self.paths())?;
        tmp.persist(file)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reopening_moves_a_path_to_the_front_and_evicts_the_oldest() {
        let mut history = RecentFiles::default();
        for i in 0..11 {
            history.record(format!("{i}.h5").into());
        }
        history.record("2.h5".into());
        let expected: Vec<_> = [2, 10, 9, 8, 7, 6, 5, 4, 3, 1]
            .iter()
            .map(|i| PathBuf::from(format!("{i}.h5")))
            .collect();
        assert_eq!(history.paths(), expected);
    }

    #[test]
    fn missing_or_corrupt_storage_starts_empty() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("recent.json");
        assert!(RecentFiles::load(&file).unwrap().paths().is_empty());
        fs::write(&file, b"{").unwrap();
        assert!(RecentFiles::load(&file).unwrap().paths().is_empty());
    }

    #[test]
    fn paths_and_clear_survive_relaunch() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("app").join("recent.json");
        let mut history = RecentFiles::default();
        history.record(dir.path().join("測定 01.h5"));
        history.record(dir.path().join("測定 02.h5"));
        history.save(&file).unwrap();
        assert_eq!(RecentFiles::load(&file).unwrap().paths(), history.paths());
        RecentFiles::default().save(&file).unwrap();
        assert!(RecentFiles::load(&file).unwrap().paths().is_empty());
    }
}
