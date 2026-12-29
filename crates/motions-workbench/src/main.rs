//! Entrypoint for the standalone `motions-workbench` server binary.
//!
//! Serves the local HTTP/WebSocket UI and Streamable HTTP `/mcp` endpoint used
//! by the `motions-lab` desktop app. Never modifies `PATH` or bundles the CLI.

use std::net::IpAddr;
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use motions_workbench::{ServeOptions, run_server};

#[derive(Debug, Parser)]
#[command(name = "motions-workbench", about = "Local motions workbench server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8765)]
    port: u16,
    /// Fall back to an ephemeral free loopback port if `--port` is already in use.
    #[arg(long, default_value_t = false)]
    port_fallback: bool,
    #[arg(long)]
    repo_root: Option<PathBuf>,
    #[arg(long)]
    data_dir: Option<PathBuf>,
    #[arg(long)]
    ui_dir: Option<PathBuf>,
    #[arg(long)]
    bundle_dir: Option<PathBuf>,
    /// Deprecated no-op: `motions-workbench` never modifies `PATH`.
    #[arg(long, default_value_t = false)]
    no_auto_path: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let _ = args.no_auto_path;
    run_server(ServeOptions {
        host: args.host,
        port: args.port,
        repo_root: args.repo_root,
        data_dir: args.data_dir,
        ui_dir: args.ui_dir,
        bundle_dir: args.bundle_dir,
        no_auto_path: true,
        port_fallback: args.port_fallback,
    })
    .await
}
