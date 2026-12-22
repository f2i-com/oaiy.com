use oaiy_engine::json::Json;
use std::io::{Read, Write};
fn main() {
    // a panic's message the last line too, as an error's (the server keeps the last: else the backtrace's note)
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        report(info);
        let message = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied())
            .unwrap_or("a panic");
        let at = info.location().map_or(String::new(), |l| format!(" at {}:{}", l.file(), l.line()));
        eprintln!("{}", Json::obj([("error", Json::str(format!("{message}{at}")))]).to_json());
    }));
    // (one job a process: a GPU driver hung on a lost device ends it, the job failed rather than never done)
    #[cfg(feature = "webgpu")]
    ggml_rs_wgpu::end_process_on_hang();
    if let Err(e) = run() {
        eprintln!(
            "{}",
            Json::obj([("error", Json::str(e.to_string()))]).to_json()
        );
        std::process::exit(1);
    }
}
fn run() -> candle_core::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--help") {
        println!("oaiy-media --request request.json | --stdin\nNative Rust Qwen Image 2.1, SDXL and LTX video. JSON: base, transformer, adapter (optional), prompt or prompts, output_dir, n, width, height, steps, seed, device, cfg.\nTurbo: 6 steps by default (4, 5, 7, or 9 hybrid supported), CFG=1. Base: 40 steps, CFG=6.\nSDXL: architecture=sdxl, checkpoint, tokenizer (CLIP tokenizer.json), prompt, negative_prompt, output_dir. Defaults: 1024x1024, 16 steps, CFG=2.5, DPM++ 2M Karras, clip_skip=1 (penultimate); no turbo or reference images.\nVideo: kind=video, model=ltx-2.3|ltx-2.5, transformer, text_encoder, tokenizer (Gemma 3), vae, prompt, output_dir, optional image (starting frame), end_image (final-frame guidance) and cache_dir (bounded prompt cache). Eight steps; memory=auto|gpu|ram|ssd, ram_gb, vram_gb.");
        println!("Klein: architecture=flux2-klein-4b, transformer (original BFL safetensors), text_encoder (Qwen3-4B), tokenizer, vae (Flux2), prompt, output_dir. Distilled: 4 steps, CFG=1. Style adapters: loras=[{{path,strength}}]. Native text-to-image; dimensions multiple of 16; no Qwen turbo, negative prompts or references. Explicit variant=base for Klein base 4B weights.");
        println!("FLUX 3: architecture=flux3-klein, transformer (BFL's model.safetensors, distilled or base), text_encoder (Qwen3-VL-4B-Instruct folder), vae (Flux2), prompt, output_dir, optional images (up to 10 references to edit or compose from), width and height (else the first reference's or 1024x1024; multiples of 16, at most 2048x2048 in area). Distilled: 16 steps, no guidance; base: 50 steps, cfg 3.5. LoRAs: loras=[{{path,strength}}] (BFL's, ComfyUI's or diffusers' names). WebGPU only; the prompt as written (no upsampler).");
        println!("MOSS-Image: architecture=moss-image, transformer (OpenMOSS's MOSS-Image-SFT or -Base transformer: its folder, a safetensors file, or a GGUF), text_encoder (Qwen3.5-9B: Hugging Face's folder, MOSS-Image's text_encoder, or a GGUF), tokenizer (Qwen3.5's tokenizer.json; else beside the text encoder, or a GGUF's own), vae (Flux2's, or MOSS-Image's small decoder), prompt (text, tags or a JSON layout), negative_prompt, output_dir, width and height (1024x1024; multiples of 16, at most 2048x2048 in area). 50 steps, cfg 3, shift 5, uncond_skip_layers [22]. WebGPU only.");
        println!("Ming-Image: architecture=ming-image, base (self-contained folder such as inclusionAI/Ming-Image-0.2-Design with config.json, mllm/, connector/, mlp/, transformer/, vae/, scheduler/), optional transformer (quantized .gguf or .safetensors override), prompt or prompts, output_dir, optional images (up to 4 references for image editing), optional width and height (default 1024x1024; supports up to 2048x2048 / 2560x1440 / 2432x1824 buckets), steps (default 12), cfg (default 1.0), seed. Native 4-channel RGBA PNG output; WebGPU only.");
        println!("MiniMax-H3-Image: architecture=minimax-h3-image, transformer (GGUF any quant Q2_K..Q8_0/UD-* or safetensors/diffusers folder), text_encoder (Qwen3-VL-32B GGUF/safetensors, or 4B/8B with connector), vae (dedicated minimax_h3_image_vae, incompatible with video VAE), optional tokenizer/mmproj/pdd_heads, prompt or prompts, optional images (up to 16 refs), output_dir, width/height (default 1024x1024, multiples of 32), steps (default 6, PDD distilled), cfg (default 1.0), seed. WebGPU only.");
        println!("Ideogram 4.6: architecture=ideogram-4.6, transformer (GGUF or ComfyUI/Diffusers safetensors/folder), text_encoder (Qwen3-VL-8B GGUF/safetensors/folder), vae (Flux.2 32-ch VAE), optional tokenizer, prompt or prompts, optional images (up to 16 references for editing), optional snapback (bool), output_dir, width/height (default 1024x1024 or reference size, multiples of 16, up to 4096x4096 area), steps (default 12), cfg (default 1.0), seed. WebGPU only.");
        println!("MiniMax-H3 Video: kind=video, model=minimax-h3, transformer (FL2VA or Ref2VA GGUF/safetensors), text_encoder (Qwen3-VL-32B), vae (minimax_h3_video_vae), optional audio_vae (minimax_h3_audio_vae for native 32 kHz stereo audio), optional tokenizer/mmproj/connector, prompt, optional image/end_image (FL2VA) or images (Ref2VA), output_dir, width/height (multiples of 32), frames (17k+5 grid, min 5), fps=24, steps (default 8), video_shift (12.0), audio_shift (3.0), seed. WebGPU only.");
        println!("Face age: kind=face-age, detector (YuNet's face_detection_yunet_2023mar.onnx), model (MiVOLO v2's model.safetensors), images (1 to 16 pictures, base64), optional score_threshold (0.8). Answers each picture's face count and, for one face, its age; on the CPU, and nothing of a picture is kept.");
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--serve") {
        return serve();
    }
    #[cfg(feature = "webgpu")]
    if args.first().is_some_and(|a| a == "--serve-tts") {
        return oaiy_media::tts::realtime::serve_tts();
    }
    let bytes = match args.first().map(String::as_str) {
        Some("--stdin") => {
            let mut b = Vec::new();
            std::io::stdin()
                .take(2 * 1024 * 1024 + 1)
                .read_to_end(&mut b)?;
            b
        }
        Some("--request") if args.len() == 2 => std::fs::read(&args[1])?,
        _ => candle_core::bail!("use --request request.json or --stdin (see --help)"),
    };
    if bytes.len() > 2 * 1024 * 1024 {
        candle_core::bail!("request exceeds 2 MiB");
    }
    let j = Json::parse(&bytes).map_err(candle_core::Error::wrap)?;
    if let Some(a) = j.get("architecture") {
        if !a.as_str().is_some_and(|s| ["qwen-image", "sdxl", "flux2-klein-4b", "flux3-klein", "moss-image", "ming-image", "minimax-h3-image", "ideogram-4.6"].contains(&s)) {
            candle_core::bail!("unsupported architecture; use qwen-image, sdxl, flux2-klein-4b, flux3-klein, moss-image, ming-image, minimax-h3-image or ideogram-4.6");
        }
    }
    if j.get("architecture").and_then(Json::as_str) == Some("ideogram-4.6") {
        let r = oaiy_media::ideogram46::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::ideogram46::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("architecture").and_then(Json::as_str) == Some("minimax-h3-image") {
        let r = oaiy_media::minimax_h3::ImageRequest::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::minimax_h3::generate_image(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("architecture").and_then(Json::as_str) == Some("ming-image") {
        let r = oaiy_media::ming_image::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::ming_image::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("architecture").and_then(Json::as_str) == Some("flux3-klein") {
        let r = oaiy_media::flux3::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::flux3::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("architecture").and_then(Json::as_str) == Some("moss-image") {
        let r = oaiy_media::moss_image::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::moss_image::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("architecture").and_then(Json::as_str) == Some("flux2-klein-4b") {
        let r = oaiy_media::klein::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::klein::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("architecture").and_then(Json::as_str) == Some("sdxl") {
        let r = oaiy_media::sdxl::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::sdxl::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("voice") {
        let r = oaiy_media::tts::DesignRequest::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::tts::design_voice(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("music_quantize") {
        let r = oaiy_media::music::quant::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        let result = oaiy_media::music::quant::run(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("music") {
        let r = oaiy_media::music::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::music::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("face-age") {
        let r = oaiy_media::faceage::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        let result = oaiy_media::faceage::run(&r)?;
        println!("{}", result.to_json());
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("picture") {
        let r = oaiy_media::picture::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        let result = oaiy_media::picture::run(&r, |event| eprintln!("{}", event.to_json()))?;
        println!("{}", result.to_json());
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("video_upscale") {
        let r = oaiy_media::picture::video_upscale::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        let result = oaiy_media::picture::video_upscale::run(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("model3d") {
        let r = oaiy_media::model3d::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        let result = oaiy_media::model3d::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        println!("{}", result.to_json());
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("sound") {
        let r = oaiy_media::sound::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::sound::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("speech") {
        let r = oaiy_media::tts::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::tts::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    if j.get("kind").and_then(Json::as_str) == Some("video") {
        if j.get("model").and_then(Json::as_str).is_some_and(|m| m == "minimax-h3" || m.starts_with("minimax-h3-"))
            || j.get("family").and_then(Json::as_str) == Some("minimax-h3")
        {
            let r = oaiy_media::minimax_h3::VideoRequest::parse(&j).map_err(candle_core::Error::Msg)?;
            configure_cache(&r.output)?;
            let result = oaiy_media::minimax_h3::generate_video(&r, |event| eprintln!("{}", event.to_json()))?;
            writeln!(std::io::stdout(), "{}", result.to_json())?;
            return Ok(());
        }
        let r = oaiy_media::ltx::Request::parse(&j).map_err(candle_core::Error::Msg)?;
        configure_cache(&r.output)?;
        let result = oaiy_media::ltx::generate(&r, |event| eprintln!("{}", event.to_json()))?;
        writeln!(std::io::stdout(), "{}", result.to_json())?;
        return Ok(());
    }
    // Qwen Image's jobs name no kind. One that names a kind this program does not run is refused by name: read as Qwen
    // Image's, it was answered "prompt must be a nonempty string" (an age check sent to an engine from before them).
    if let Some(kind) = j.get("kind") {
        candle_core::bail!("this oaiy-media does not run {} jobs: it may be older than the OAIY that sent it", kind.to_json());
    }
    let r = oaiy_media::qwen_image::pipeline::Request::parse(&j).map_err(candle_core::Error::Msg)?;
    configure_cache(&r.output)?;
    let result = oaiy_media::qwen_image::pipeline::generate(&r, |event| {
        eprintln!("{}", event.to_json());
    })?;
    writeln!(std::io::stdout(), "{}", result.to_json())?;
    Ok(())
}

/// `oaiy-media --serve`: Qwen Image, MOSS-Image and FLUX 3 Image Klein jobs one after another, each a line of JSON on
/// standard input, each one's answer a line on standard output (its result, or `{"error": ...}`), its events on
/// standard error as a job's are. The models a job loads are kept for the next that names the same files
/// (`pipeline::Kept`, `moss_image::Kept`, `flux3::Kept`): MOSS-Image's and Klein's side by side (a picture made with one
/// and edited with the other, each kept warm: in Q4 both fit beside each other on a 24 GB card), Qwen Image's alone,
/// the others let go first. A worker that OAIY keeps while pictures come one after another; it ends when its standard
/// input does.
fn serve() -> candle_core::Result<()> {
    use std::io::BufRead;
    let mut kept = oaiy_media::qwen_image::pipeline::Kept::default();
    #[cfg(feature = "webgpu")]
    let mut moss = oaiy_media::moss_image::Kept::default();
    #[cfg(feature = "webgpu")]
    let mut flux3 = oaiy_media::flux3::Kept::default();
    #[cfg(feature = "webgpu")]
    let mut ming = oaiy_media::ming_image::Kept::default();
    #[cfg(feature = "webgpu")]
    let mut h3 = oaiy_media::minimax_h3::Kept::default();
    #[cfg(feature = "webgpu")]
    let mut ideogram46 = oaiy_media::ideogram46::Kept::default();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        enum JobErr {
            BadRequest(String),
            Runtime(String),
        }
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> std::result::Result<Json, JobErr> {
            let j = Json::parse(line.as_bytes()).map_err(|e| JobErr::BadRequest(e.to_string()))?;
            #[cfg(feature = "webgpu")]
            if j.get("architecture").and_then(Json::as_str) == Some("ideogram-4.6") && j.get("kind").is_none() {
                let r = oaiy_media::ideogram46::Request::parse(&j).map_err(JobErr::BadRequest)?;
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                moss = oaiy_media::moss_image::Kept::default();
                flux3 = oaiy_media::flux3::Kept::default();
                ming = oaiy_media::ming_image::Kept::default();
                h3 = oaiy_media::minimax_h3::Kept::default();
                return oaiy_media::ideogram46::generate_kept(&r, &mut ideogram46, |event| eprintln!("{}", event.to_json()))
                    .map_err(|e| JobErr::Runtime(e.to_string()));
            }
            #[cfg(feature = "webgpu")]
            if j.get("architecture").and_then(Json::as_str) == Some("minimax-h3-image") && j.get("kind").is_none() {
                let r = oaiy_media::minimax_h3::ImageRequest::parse(&j).map_err(JobErr::BadRequest)?;
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                moss = oaiy_media::moss_image::Kept::default();
                flux3 = oaiy_media::flux3::Kept::default();
                ming = oaiy_media::ming_image::Kept::default();
                ideogram46 = oaiy_media::ideogram46::Kept::default();
                return oaiy_media::minimax_h3::generate_image_kept(&r, &mut h3, |event| eprintln!("{}", event.to_json()))
                    .map_err(|e| JobErr::Runtime(e.to_string()));
            }
            #[cfg(feature = "webgpu")]
            if j.get("architecture").and_then(Json::as_str) == Some("ming-image") && j.get("kind").is_none() {
                let r = oaiy_media::ming_image::Request::parse(&j).map_err(JobErr::BadRequest)?;
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                moss = oaiy_media::moss_image::Kept::default();
                flux3 = oaiy_media::flux3::Kept::default();
                h3 = oaiy_media::minimax_h3::Kept::default();
                ideogram46 = oaiy_media::ideogram46::Kept::default();
                return oaiy_media::ming_image::generate_kept(&r, &mut ming, |event| eprintln!("{}", event.to_json()))
                    .map_err(|e| JobErr::Runtime(e.to_string()));
            }
            #[cfg(feature = "webgpu")]
            if j.get("architecture").and_then(Json::as_str) == Some("moss-image") && j.get("kind").is_none() {
                let r = oaiy_media::moss_image::Request::parse(&j).map_err(JobErr::BadRequest)?;
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                ming = oaiy_media::ming_image::Kept::default();
                h3 = oaiy_media::minimax_h3::Kept::default();
                ideogram46 = oaiy_media::ideogram46::Kept::default();
                return oaiy_media::moss_image::generate_kept(&r, &mut moss, |event| eprintln!("{}", event.to_json()))
                    .map_err(|e| JobErr::Runtime(e.to_string()));
            }
            #[cfg(feature = "webgpu")]
            if j.get("architecture").and_then(Json::as_str) == Some("flux3-klein") && j.get("kind").is_none() {
                let r = oaiy_media::flux3::Request::parse(&j).map_err(JobErr::BadRequest)?;
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                ming = oaiy_media::ming_image::Kept::default();
                h3 = oaiy_media::minimax_h3::Kept::default();
                ideogram46 = oaiy_media::ideogram46::Kept::default();
                return oaiy_media::flux3::generate_kept(&r, &mut flux3, |event| eprintln!("{}", event.to_json()))
                    .map_err(|e| JobErr::Runtime(e.to_string()));
            }
            if j.get("architecture").is_some_and(|a| a.as_str() != Some("qwen-image")) || j.get("kind").is_some() {
                return Err(JobErr::BadRequest("a worker that serves takes Qwen Image, MOSS-Image, FLUX 3 Image Klein, Ming-Image, MiniMax-H3-Image and Ideogram 4.6 jobs".into()));
            }
            let r = oaiy_media::qwen_image::pipeline::Request::parse(&j).map_err(JobErr::BadRequest)?;
            #[cfg(feature = "webgpu")]
            {
                moss = oaiy_media::moss_image::Kept::default();
                flux3 = oaiy_media::flux3::Kept::default();
                ming = oaiy_media::ming_image::Kept::default();
                h3 = oaiy_media::minimax_h3::Kept::default();
                ideogram46 = oaiy_media::ideogram46::Kept::default();
            }
            configure_cache(&r.output).map_err(|e| JobErr::Runtime(e.to_string()))?;
            oaiy_media::qwen_image::pipeline::generate_kept(&r, Some(&mut kept), |event| eprintln!("{}", event.to_json()))
                .map_err(|e| JobErr::Runtime(e.to_string()))
        }));
        let answer = match run {
            Ok(Ok(ok)) => ok,
            Ok(Err(JobErr::BadRequest(msg))) => Json::obj([("error", Json::str(msg)), ("kept", Json::Bool(true))]),
            Ok(Err(JobErr::Runtime(msg))) => {
                // (what it had is let go: a job that failed may have left a model half made)
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                #[cfg(feature = "webgpu")]
                {
                    moss = oaiy_media::moss_image::Kept::default();
                    flux3 = oaiy_media::flux3::Kept::default();
                    ming = oaiy_media::ming_image::Kept::default();
                    h3 = oaiy_media::minimax_h3::Kept::default();
                    ideogram46 = oaiy_media::ideogram46::Kept::default();
                }
                Json::obj([("error", Json::str(msg))])
            }
            Err(payload) => {
                kept = oaiy_media::qwen_image::pipeline::Kept::default();
                #[cfg(feature = "webgpu")]
                {
                    moss = oaiy_media::moss_image::Kept::default();
                    flux3 = oaiy_media::flux3::Kept::default();
                    ming = oaiy_media::ming_image::Kept::default();
                    h3 = oaiy_media::minimax_h3::Kept::default();
                    ideogram46 = oaiy_media::ideogram46::Kept::default();
                }
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "media worker panicked".to_string()
                };
                Json::obj([("error", Json::str(msg))])
            }
        };
        let mut out = std::io::stdout().lock();
        writeln!(out, "{}", answer.to_json())?;
        out.flush()?;
    }
    Ok(())
}

fn configure_cache(output: &std::path::Path) -> candle_core::Result<()> {
    let _ = output;
    Ok(())
}
