mod recent_files;
mod tray;

use std::path::{Path, PathBuf};
use tauri::{DragDropEvent, Emitter, Manager};
use tauri_plugin_updater::UpdaterExt;

/// Only native selections extend this read-only scope.
struct SimulationFiles(tauri::fs::Scope);

impl SimulationFiles {
    fn resolve(&self, path: &Path) -> Result<PathBuf, String> {
        if path.is_absolute() {
            if let Ok(file) = path.canonicalize() {
                if self.0.is_allowed(&file) && file.is_file() {
                    return Ok(file);
                }
            }
        }
        Err("File is missing or outside the selected paths".into())
    }
}

#[tauri::command]
async fn read_simulation_file(
    path: PathBuf,
    selected: tauri::State<'_, SimulationFiles>,
) -> Result<tauri::ipc::Response, String> {
    let path = selected.resolve(&path)?;
    tauri::async_runtime::spawn_blocking(move || std::fs::read(path))
        .await
        .map_err(|e| e.to_string())?
        .map(tauri::ipc::Response::new)
        .map_err(|e| e.to_string())
}

/// Open a native file dialog for selecting HDF5 files
/// Returns the selected file path or None if cancelled
#[tauri::command]
async fn open_file_dialog(app: tauri::AppHandle) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;

    let file_path = app
        .dialog()
        .file()
        .add_filter("HDF5 Files", &["h5", "hdf5"])
        .blocking_pick_file();

    if let Some(path) = file_path {
        let path = path.into_path().map_err(|e| e.to_string())?;
        app.state::<SimulationFiles>()
            .0
            .allow_file(&path)
            .map_err(|e| e.to_string())?;
        Ok(Some(path.to_string_lossy().into_owned()))
    } else {
        Ok(None)
    }
}

/// Open a recent file and emit navigation event
/// Triggers the frontend to navigate to the viewer with the specified file
#[tauri::command]
async fn open_recent_file(app: tauri::AppHandle, path: String) -> Result<(), String> {
    emit_open_file(&app, &path).map_err(|e| e.to_string())
}

fn emit_open_file(app: &tauri::AppHandle, path: &str) -> tauri::Result<()> {
    app.emit("open-file", serde_json::json!({ "path": path }))?;
    app.emit("navigate", serde_json::json!({ "route": "/viewer" }))
}

/// Check for available updates
/// Returns update info if available, None otherwise
#[tauri::command]
async fn check_for_updates(app: tauri::AppHandle) -> Result<Option<UpdateInfo>, String> {
    let updater = app.updater().map_err(|e| e.to_string())?;

    match updater.check().await {
        Ok(Some(update)) => Ok(Some(UpdateInfo {
            version: update.version.clone(),
            current_version: update.current_version.clone(),
            body: update.body.clone(),
            date: update.date.map(|d| d.to_string()),
        })),
        Ok(None) => Ok(None),
        Err(e) => Err(format!("Failed to check for updates: {}", e)),
    }
}

/// Download and install an available update
#[tauri::command]
async fn install_update(app: tauri::AppHandle) -> Result<(), String> {
    let updater = app.updater().map_err(|e| e.to_string())?;

    let update = updater
        .check()
        .await
        .map_err(|e| format!("Failed to check for updates: {}", e))?
        .ok_or_else(|| "No update available".to_string())?;

    // Download the update
    let mut downloaded = 0;
    let bytes = update
        .download(
            |chunk_length, content_length| {
                downloaded += chunk_length;
                log::info!(
                    "Downloaded {} of {}",
                    downloaded,
                    content_length.unwrap_or(0)
                );
            },
            || {
                log::info!("Download finished");
            },
        )
        .await
        .map_err(|e| format!("Failed to download update: {}", e))?;

    // Install the update (this will restart the app)
    update
        .install(bytes)
        .map_err(|e| format!("Failed to install update: {}", e))?;

    Ok(())
}

#[derive(serde::Serialize)]
struct UpdateInfo {
    version: String,
    current_version: String,
    body: Option<String>,
    date: Option<String>,
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            if cfg!(debug_assertions) {
                app.handle().plugin(
                    tauri_plugin_log::Builder::default()
                        .level(log::LevelFilter::Info)
                        .build(),
                )?;
            }

            // Check for updates on startup (in release mode only)
            #[cfg(not(debug_assertions))]
            {
                let handle = app.handle().clone();
                std::thread::spawn(move || {
                    // Wait a bit before checking to let the UI load
                    std::thread::sleep(std::time::Duration::from_secs(3));

                    tauri::async_runtime::block_on(async {
                        match handle.updater() {
                            Ok(updater) => match updater.check().await {
                                Ok(Some(update)) => {
                                    log::info!(
                                        "Update available: {} -> {}",
                                        update.current_version,
                                        update.version
                                    );
                                    // Emit event to frontend to show update notification
                                    let _ = handle.emit(
                                        "update-available",
                                        serde_json::json!({
                                            "version": update.version,
                                            "current_version": update.current_version,
                                            "body": update.body,
                                        }),
                                    );
                                }
                                Ok(None) => {
                                    log::info!("App is up to date");
                                }
                                Err(e) => {
                                    log::warn!("Failed to check for updates: {}", e);
                                }
                            },
                            Err(e) => {
                                log::warn!("Failed to get updater: {}", e);
                            }
                        }
                    });
                });
            }

            app.manage(SimulationFiles(tauri::fs::Scope::new(
                app,
                &Default::default(),
            )?));
            tray::install(app.handle())?;

            // Set up drag and drop handler for HDF5 files
            let main_window = app.get_webview_window("main").unwrap();
            let app_handle = app.handle().clone();

            main_window.on_window_event(move |event| {
                if let tauri::WindowEvent::DragDrop(drag_drop_event) = event {
                    match drag_drop_event {
                        DragDropEvent::Enter { paths, position: _ } => {
                            // Filter to .h5/.hdf5 files
                            let h5_files: Vec<&PathBuf> = paths
                                .iter()
                                .filter(|p| {
                                    p.extension()
                                        .map(|e| {
                                            let ext = e.to_string_lossy().to_lowercase();
                                            ext == "h5" || ext == "hdf5"
                                        })
                                        .unwrap_or(false)
                                })
                                .collect();

                            // Emit drag-enter event to frontend with file count
                            let _ = app_handle.emit(
                                "drag-enter",
                                serde_json::json!({
                                    "fileCount": paths.len(),
                                    "h5FileCount": h5_files.len(),
                                }),
                            );
                        }
                        DragDropEvent::Over { position: _ } => {
                            // Could emit position updates if needed for visual feedback
                        }
                        DragDropEvent::Drop { paths, position: _ } => {
                            // Filter to .h5/.hdf5 files
                            let h5_files: Vec<&PathBuf> = paths
                                .iter()
                                .filter(|p| {
                                    p.extension()
                                        .map(|e| {
                                            let ext = e.to_string_lossy().to_lowercase();
                                            ext == "h5" || ext == "hdf5"
                                        })
                                        .unwrap_or(false)
                                })
                                .collect();

                            let selected = app_handle.state::<SimulationFiles>();
                            for path in &h5_files {
                                if let Err(error) = selected.0.allow_file(path) {
                                    log::warn!(
                                        "Failed to grant read access to dropped file: {error}"
                                    );
                                }
                            }

                            if h5_files.len() > 1 {
                                // Multiple HDF5 files dropped - emit list for picker
                                let file_paths: Vec<String> = h5_files
                                    .iter()
                                    .map(|p| p.to_string_lossy().to_string())
                                    .collect();

                                let _ = app_handle.emit(
                                    "multiple-files-dropped",
                                    serde_json::json!({ "files": file_paths }),
                                );
                            } else if let Some(first_file) = h5_files.first() {
                                // Single HDF5 file - open directly
                                let _ = emit_open_file(&app_handle, &first_file.to_string_lossy());
                            }

                            // Always emit drag-leave to reset overlay
                            let _ = app_handle.emit("drag-leave", serde_json::json!({}));
                        }
                        DragDropEvent::Leave => {
                            let _ = app_handle.emit("drag-leave", serde_json::json!({}));
                        }
                        _ => {}
                    }
                }
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            open_file_dialog,
            read_simulation_file,
            open_recent_file,
            tray::record_recent_file,
            check_for_updates,
            install_update
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
