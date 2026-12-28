//! Entrypoint for the `motions` workbench server.
//!
//! Defaults to loopback (`127.0.0.1`) for local privacy (`Rule #1`).
//! Pass `--host 0.0.0.0` explicitly when viewing on a trusted local network.

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use motions_workbench::{AppState, build_router};

#[derive(Debug, Parser)]
#[command(name = "motions-workbench", about = "Local motions workbench server")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8765)]
    port: u16,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
    #[arg(long, default_value = "workbench_data")]
    data_dir: PathBuf,
    #[arg(long, default_value = "ui")]
    ui_dir: PathBuf,
    #[arg(long, default_value = "bundle")]
    bundle_dir: PathBuf,
    /// Disable automatic per-user `PATH` registration for the sibling `motions` CLI on startup.
    #[arg(long, default_value_t = false)]
    no_auto_path: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if !args.no_auto_path {
        let motions_bin = motions_cli::path_install::find_motions_binary_near_current_exe();
        if let Some(res) = motions_cli::path_install::ensure_on_path_auto(motions_bin.as_deref())
            && res.changed
        {
            if res.restart_shell_required {
                println!(
                    "motions CLI added to PATH at {} (open a new terminal to use `motions` everywhere)",
                    res.managed_target
                );
            } else {
                println!("motions CLI linked at {}", res.managed_target);
            }
        }
    }
    let state = AppState::new(args.repo_root, args.data_dir, args.ui_dir, args.bundle_dir)?;

    let addr = SocketAddr::new(args.host, args.port);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr().unwrap_or(addr);
    state.set_listen_addr(bound);
    let app = build_router(state);

    if bound.ip().is_loopback() {
        println!("motions workbench listening at http://{bound} (local-only, MCP HTTP at http://{bound}/mcp)");
    } else {
        println!("motions workbench listening at http://{bound} (LAN mode — trusted local network only, MCP HTTP at http://{bound}/mcp)");
    }
    axum::serve(listener, app).await?;
    Ok(())
}
