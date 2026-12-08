use eframe::egui;
use serde::Deserialize;
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};

#[derive(Clone, Deserialize)]
pub struct Named {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Deserialize)]
pub struct Dataset {
    pub id: String,
    pub name: String,
    pub axis: String,
    pub description: String,
    pub capabilities: Vec<String>,
    pub outcome: Vec<String>,
    pub available: bool,
    #[serde(default)]
    pub external: bool,
}

#[derive(Deserialize)]
pub struct ImportReport {
    pub datasets: Vec<Dataset>,
    pub imported: Vec<ImportedDataset>,
    pub warnings: Vec<String>,
    #[serde(default)]
    pub module_datasets: usize,
}

#[derive(Deserialize)]
pub struct ImportedDataset {
    pub id: String,
    pub name: String,
    pub records: usize,
    pub duplicate: bool,
}

#[derive(Default, Deserialize)]
pub struct Detail {
    pub recordings: Vec<String>,
    pub channels: Vec<String>,
    pub record: String,
    pub axis: String,
    pub unit: String,
    pub samples: usize,
    pub environment: Vec<String>,
}

#[derive(Default, Deserialize)]
pub struct Analysis {
    pub title: String,
    pub detail: String,
    pub tables: Vec<Table>,
    pub plots: Vec<Chart>,
    pub metrics: std::collections::BTreeMap<String, Option<f64>>,
}

#[derive(Deserialize)]
pub struct Table {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub total: usize,
}

#[derive(Deserialize)]
pub struct Chart {
    pub title: String,
    pub kind: String,
    pub xlabel: String,
    pub ylabel: String,
    #[serde(default)]
    pub series: Vec<Series>,
    pub marks: Vec<(f64, String)>,
    pub heatmap: Option<Heatmap>,
}

#[derive(Deserialize)]
pub struct Series {
    pub label: String,
    pub color: String,
    pub points: Vec<[Option<f64>; 2]>,
}

#[derive(Deserialize)]
pub struct Heatmap {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub extent: [f64; 4],
    pub scale: String,
}

#[derive(Deserialize)]
pub struct Event {
    pub event: String,
    #[serde(default)]
    pub request_id: u64,
    #[serde(default)]
    pub dataset_generation: u64,
    #[serde(default)]
    pub datasets: Vec<Dataset>,
    #[serde(default)]
    pub filters: Vec<Named>,
    #[serde(default)]
    pub value: Value,
    #[serde(default)]
    pub message: String,
}

pub struct Worker {
    pub requests: mpsc::Sender<Value>,
    pub events: mpsc::Receiver<Event>,
    process: Arc<Mutex<Option<Child>>>,
}

fn failed(message: String) -> Event {
    Event {
        event: "disconnected".into(),
        request_id: 0,
        dataset_generation: 0,
        datasets: Vec::new(),
        filters: Vec::new(),
        value: Value::Null,
        message,
    }
}

fn start() -> std::io::Result<Child> {
    let folder = std::env::current_exe()?
        .parent()
        .map(PathBuf::from)
        .ok_or_else(|| std::io::Error::other("Folder aplikasi tidak ditemukan."))?;
    let worker = folder.join("enose_python_worker.exe");
    let mut command = if worker.is_file() {
        Command::new(worker)
    } else {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut cmd = Command::new(source.join("../.venv/Scripts/python.exe"));
        cmd.arg(source.join("../python/worker.py"));
        cmd
    };
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW; keep the protocol pipes available.
    }
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
}

impl Worker {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<Value>();
        let (evt_tx, evt_rx) = mpsc::channel();
        let process = Arc::new(Mutex::new(None));
        let handle = Arc::clone(&process);
        std::thread::spawn(move || {
            let mut child = match start() {
                Ok(child) => child,
                Err(error) => {
                    let _ = evt_tx.send(failed(format!("Worker Python gagal dibuka. {error}")));
                    ctx.request_repaint();
                    return;
                }
            };
            let mut stdin = child.stdin.take().expect("stdin pipe");
            let stdout = child.stdout.take().expect("stdout pipe");
            let stderr = child.stderr.take().expect("stderr pipe");
            *handle.lock().expect("worker lock") = Some(child);
            std::thread::spawn(move || {
                for request in req_rx {
                    if writeln!(stdin, "{request}")
                        .and_then(|_| stdin.flush())
                        .is_err()
                    {
                        break;
                    }
                }
            });
            let diagnostics = Arc::new(Mutex::new(String::new()));
            let log = Arc::clone(&diagnostics);
            let err_reader = std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    let mut last = log.lock().expect("stderr lock");
                    last.push_str(&line);
                    last.push('\n');
                    if last.len() > 3000 {
                        let at = last.floor_char_boundary(last.len() - 2200);
                        last.drain(..at);
                    }
                }
            });
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let event = serde_json::from_str::<Event>(&line)
                    .unwrap_or_else(|error| failed(format!("Respons worker tidak valid: {error}")));
                if evt_tx.send(event).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
            let _ = err_reader.join();
            let reason = diagnostics.lock().expect("stderr lock").trim().to_owned();
            let _ = evt_tx.send(failed(format!("Worker Python berhenti. {reason}")));
            ctx.request_repaint();
            if let Some(mut child) = handle.lock().expect("worker lock").take() {
                let _ = child.wait();
            }
        });
        Self {
            requests: req_tx,
            events: evt_rx,
            process,
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(child) = self.process.lock().expect("worker lock").as_mut() {
            let _ = child.kill();
        }
    }
}

pub fn current_event(event: &Event, generation: u64, active: u64) -> bool {
    event.dataset_generation == generation && event.request_id == active
}

#[cfg(test)]
mod tests {
    use super::{current_event, Event};

    #[test]
    fn rejects_stale_dataset_and_request() {
        let response: Event =
            serde_json::from_str(r#"{"event":"analyze","request_id":24,"dataset_generation":3}"#)
                .unwrap();
        assert!(current_event(&response, 3, 24));
        assert!(!current_event(&response, 4, 24));
        assert!(!current_event(&response, 3, 25));
    }
}
