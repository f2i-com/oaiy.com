//! Standalone plugin inference binary (`oaiy-avatar-worker`) packaged inside `plugins/avatar/`.
#![forbid(unsafe_code)]

use oaiy_engine::json::Json;
use std::io::{Read, Write};

fn main() {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        let message = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied())
            .unwrap_or("a panic");
        let at = info
            .location()
            .map_or(String::new(), |l| format!(" at {}:{}", l.file(), l.line()));
        eprintln!(
            "{}",
            Json::obj([("error", Json::str(format!("{message}{at}")))]).to_json()
        );
    }));
    #[cfg(feature = "webgpu")]
    ggml_rs_wgpu::end_process_on_hang();

    if let Err(e) = run() {
        eprintln!("{}", Json::obj([("error", Json::str(e.to_string()))]).to_json());
        std::process::exit(1);
    }
}

fn run() -> candle_core::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--help") {
        println!("oaiy-avatar-worker --serve-avatar | --compile-micro-model <in.avpack> <out.avm> | --request request.json | --stdin");
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--compile-micro-model") && args.len() == 3 {
        let report = oaiy_avatar_worker::micro_model::compile_file_to_avm1(
            std::path::Path::new(&args[1]),
            std::path::Path::new(&args[2]),
        )
        .map_err(candle_core::Error::Msg)?;
        writeln!(std::io::stdout(), "{}", report.to_json().to_json())?;
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--serve-avatar") {
        return oaiy_avatar_worker::vidu_s3::serve_avatar();
    }
    let bytes = match args.first().map(String::as_str) {
        Some("--stdin") => {
            let mut b = Vec::new();
            std::io::stdin().take(64 * 1024 * 1024 + 1).read_to_end(&mut b)?;
            b
        }
        Some("--request") if args.len() == 2 => std::fs::read(&args[1])?,
        _ => candle_core::bail!("use --serve-avatar, --request request.json, or --stdin"),
    };
    if bytes.len() > 64 * 1024 * 1024 {
        candle_core::bail!("request exceeds 64 MiB");
    }
    let j = Json::parse(&bytes).map_err(candle_core::Error::wrap)?;
    let report = |event: Json| {
        if args.first().is_some_and(|s| s == "--stdin")
            && event.get("stage").and_then(Json::as_str) == Some("generating")
        {
            let progress = Json::obj([
                ("event", Json::str("progress")),
                ("current", event.get("chunk").cloned().unwrap_or(Json::Int(0))),
                ("total", event.get("chunks").cloned().unwrap_or(Json::Int(1))),
            ]);
            println!("{}", progress.to_json());
        } else {
            eprintln!("{}", event.to_json());
        }
    };
    #[cfg(feature = "webgpu")]
    if oaiy_avatar_worker::longcat_avatar::is_longcat_request(&j) {
        let result = oaiy_avatar_worker::longcat_avatar::generate_clip_from_json(&j, report)?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    let r = oaiy_avatar_worker::vidu_s3::AvatarRequest::parse(&j).map_err(candle_core::Error::Msg)?;
    let result = oaiy_avatar_worker::vidu_s3::generate_clip(&r, report)?;
    writeln!(std::io::stdout(), "{}", result.to_json())?;
    Ok(())
}
