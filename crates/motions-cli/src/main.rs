fn main() {
    // Clap parsing and command execution for this large CLI exceed the default 1 MiB
    // Windows main-thread stack (especially in debug builds). Run the whole CLI entry
    // point on a dedicated thread with a generous stack on every OS.
    let code = std::thread::Builder::new()
        .name("motions-main".to_string())
        .stack_size(32 * 1024 * 1024)
        .spawn(motions_cli::run)
        .expect("failed to spawn CLI main thread")
        .join()
        .unwrap_or(2);
    std::process::exit(code);
}
