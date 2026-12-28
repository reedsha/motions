//! Entrypoint for the standalone `motions-workbench` server binary.
//!
//! Kept for backwards compatibility with development scripts; delegates to
//! `motions_workbench::run_server` (also embedded directly inside `motions serve`).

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
    #[arg(long)]
    repo_root: Option<PathBuf>,
    #[arg(long)]
    data_dir: Option<PathBuf>,
    #[arg(long)]
    ui_dir: Option<PathBuf>,
    #[arg(long)]
    bundle_dir: Option<PathBuf>,
    /// Disable automatic per-user `PATH` registration for the sibling `motions` CLI on startup.
    #[arg(long, default_value_t = false)]
    no_auto_path: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    run_server(ServeOptions {
        host: args.host,
        port: args.port,
        repo_root: args.repo_root,
        data_dir: args.data_dir,
        ui_dir: args.ui_dir,
        bundle_dir: args.bundle_dir,
        no_auto_path: args.no_auto_path,
    })
    .await
}
