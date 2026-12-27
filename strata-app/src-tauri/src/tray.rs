use crate::recent_files::RecentFiles;
use crate::SimulationFiles;
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};
use tauri::{
    menu::{MenuBuilder, MenuItem, PredefinedMenuItem, Submenu},
    tray::TrayIconBuilder,
    AppHandle, Emitter, Manager, Wry,
};

const RECENT_PREFIX: &str = "tray-recent:";

struct RecentMenu {
    submenu: Submenu<Wry>,
    file: PathBuf,
    history: Mutex<RecentFiles>,
}

impl RecentMenu {
    fn render(&self, app: &AppHandle) -> tauri::Result<()> {
        let history = self.history.lock().unwrap().clone();
        for item in self.submenu.items()? {
            self.submenu.remove(&item)?;
        }

        if history.paths().is_empty() {
            self.submenu.append(&MenuItem::new(
                app,
                "(No recent files)",
                false,
                None::<&str>,
            )?)?;
        } else {
            for path in history.paths() {
                // Include the directory when two entries have the same name.
                let ambiguous = history
                    .paths()
                    .iter()
                    .any(|other| other != path && other.file_name() == path.file_name());
                let label = if ambiguous {
                    path.as_os_str()
                } else {
                    path.file_name().unwrap_or(path.as_os_str())
                };
                let item = MenuItem::with_id(
                    app,
                    format!("{RECENT_PREFIX}{}", path.display()),
                    label.to_string_lossy().replace('&', "&&"),
                    true,
                    None::<&str>,
                )?;
                self.submenu.append(&item)?;
            }
            self.submenu.append(&PredefinedMenuItem::separator(app)?)?;
            self.submenu.append(&MenuItem::with_id(
                app,
                "tray-clear",
                "Clear Recent Files",
                true,
                None::<&str>,
            )?)?;
        }
        Ok(())
    }

    fn update(&self, app: &AppHandle, path: Option<PathBuf>) -> tauri::Result<()> {
        {
            let mut history = self.history.lock().unwrap();
            let next = if let Some(path) = path {
                let mut next = history.clone();
                next.record(path);
                next
            } else {
                RecentFiles::default()
            };
            next.save(&self.file)?;
            *history = next;
        }
        // Build from the latest saved state on the UI thread. Never hold the
        // history lock while waiting for native menu operations.
        let handle = app.clone();
        app.run_on_main_thread(move || {
            if let Err(error) = handle.state::<RecentMenu>().render(&handle) {
                log::error!("Failed to update Recent Files menu: {error}");
            }
        })
    }
}

#[tauri::command]
pub fn record_recent_file(app: AppHandle, path: PathBuf) -> Result<(), String> {
    app.state::<SimulationFiles>().resolve(&path)?;
    app.state::<RecentMenu>()
        .update(&app, Some(path))
        .map_err(|e| e.to_string())
}

fn focus_main(app: &AppHandle) -> tauri::Result<()> {
    if let Some(window) = app.get_webview_window("main") {
        window.show()?;
        window.unminimize()?;
        window.set_focus()?;
    }
    Ok(())
}

fn handle_menu(app: &AppHandle, id: &str) -> tauri::Result<()> {
    match id {
        "tray-builder" | "tray-viewer" => {
            focus_main(app)?;
            let route = if id == "tray-builder" {
                "/builder"
            } else {
                "/viewer"
            };
            app.emit("navigate", serde_json::json!({ "route": route }))?;
        }
        "tray-quit" => app.exit(0),
        "tray-clear" => app.state::<RecentMenu>().update(app, None)?,
        _ => {
            let Some(path) = id.strip_prefix(RECENT_PREFIX) else {
                return Ok(());
            };
            let menu = app.state::<RecentMenu>();
            if !menu
                .history
                .lock()
                .unwrap()
                .paths()
                .contains(&PathBuf::from(path))
            {
                return Ok(());
            }
            focus_main(app)?;
            if Path::new(path).is_file() {
                app.state::<SimulationFiles>().0.allow_file(path)?;
            }
            crate::emit_open_file(app, path)?;
        }
    }
    Ok(())
}

pub fn install(app: &AppHandle) -> tauri::Result<()> {
    let file = app.path().app_data_dir()?.join("recent-files.json");
    let history = RecentFiles::load(&file).unwrap_or_else(|error| {
        log::warn!("Failed to load recent files: {error}");
        RecentFiles::default()
    });
    let submenu = Submenu::new(app, "Recent Files", true)?;
    let menu = MenuBuilder::new(app)
        .text("tray-builder", "Open Builder")
        .text("tray-viewer", "Open Viewer")
        .item(&submenu)
        .text("tray-quit", "Quit")
        .build()?;
    let recent = RecentMenu {
        submenu,
        file,
        history: Mutex::new(history),
    };
    recent.render(app)?;
    app.manage(recent);

    #[cfg(target_os = "macos")]
    let icon = tauri::include_image!("icons/tray-template.png");
    #[cfg(not(target_os = "macos"))]
    let icon = tauri::include_image!("icons/32x32.png");

    TrayIconBuilder::new()
        .icon(icon)
        .icon_as_template(cfg!(target_os = "macos"))
        .menu(&menu)
        .on_menu_event(|app, event| {
            if let Err(error) = handle_menu(app, event.id().as_ref()) {
                log::error!("Tray action failed: {error}");
            }
        })
        .build(app)?;
    Ok(())
}
