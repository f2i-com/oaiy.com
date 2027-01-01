//! oaiy-llm-server: OAIY's language models behind an OpenAI-compatible HTTP API,
//! for chat clients and coding harnesses.
//!
//!   oaiy-llm-server --model DIR [--port 8000] [--host 127.0.0.1] [--devices 1,0] ...
//!
//! Point a harness at `http://127.0.0.1:8000/v1` with any API key (or the
//! one given with `--api-key`) and the model name `deepseek-v4.1-flash`.
//! Run `oaiy-llm-server --help` for every option.

#![forbid(unsafe_code)]

use oaiy_llm_server::Options;

const HELP: &str = "Observer: --observer-model FILE.gguf --observer-device auto|INDEX --observer-vram-gb N (optional; packed weights budget defaults to 16 GiB)\n\noaiy-llm-server: OAIY's language models (GGUF, EXL3 and DeepSeek-V4.1) behind an OpenAI-compatible API

  --host ADDR          listen address (default 127.0.0.1; 0.0.0.0 for the network)
  --port N             port (default 8000)
  --devices 1,0        the GPUs the models may use, as nvidia-smi counts them: the
                       first carries a model, the rest what one spreads over
                       more than one (default: the first GPU, and every other
                       discrete one for a model that spreads)
  --ctx N|auto         context length in tokens, prompt + reply. Unset or auto: a
                       Qwen3.5/3.8 or Flash-Next model gets up to 65536 where its
                       GPUs have room for the cache (and --vram-headroom-gb beside
                       it), 16384 where they have not or do not say; DeepSeek
                       65536; other models 16384; the model's maximum at most
  --ram-gb N           host RAM for the expert cache (default: 80% of what is
                       free, so it leaves a fifth for everything else; asked
                       for, up to all that is free but 16 GiB or a tenth)
  --pin-ram            keep the expert cache resident (Windows): other programs
                       page instead of it while the server runs (OAIY_PIN_RAM=1)
  --start NAME         which configured model to load at start (default: the one
                       --model names). Only one is resident, and a load costs 10s
                       for a GGUF or 65s for a DeepSeek checkpoint, so naming the
                       one you will ask for saves loading another to unload it
  --model DIR          checkpoint directory (required)
  --media-output-root DIR  project-local generated media and worker caches
  --image-config PATH  image/video JSON configuration or live media catalog directory
  --engram-meta FILE   the Engram precompute, engram_meta.safetensors (default: in
                       the checkpoint directory)
  --usage FILE         expert usage profile: warms the caches at start, updated
                       after every request (default: none)
  --name NAME          model name clients use (default deepseek-v4.1-flash)
  --also NAME=PATH     another model a client may ask for by name; repeatable.
                       A .gguf (or a directory holding one) is served through
                       `llm`, anything else as a DeepSeek checkpoint. Only one
                       is resident: asking for another unloads the current one,
                       which takes as long as a load. /v1/models says which is
                       loaded.
  --ternary-experts DIR packed experts for the default model (experimental)
  --also-ternary NAME=DIR  packed experts for a named --also model
  --also-tools-experts NAME=DIR original experts for that model's tool payloads
  --tools-experts DIR  original MXFP4 experts during generated DSML tool calls;
                       ternary elsewhere, trunk stays loaded (experimental)
  --repetition-guard on|off  turn a reply from a run that repeats without end (a list's same
                       item again and again, in a tool call too), and stop one that goes on
                       all the same (default on)
  --expert-trace FILE  write JSONL token/layer/expert/precision routing records
  --api-key KEY        require `Authorization: Bearer KEY` (else OAIY_LLM_API_KEY).
                       Without one, requests from web pages of other sites (an
                       Origin not of this computer's loopback) are refused
  --thinking           reason before answering unless a request says otherwise
                       (default: answer directly; requests turn reasoning on with
                       reasoning_effort, or thinking: {type: enabled})
  --effort N           default reasoning effort, 1-100 (default 75)
  --max-tokens N       reply length when a request gives none (default 8192)
  --temperature F      default temperature (default 0.6)
  --repeat-penalty F   default repeat penalty on reply prose, 1-2 (default 1 = off;
                       not on thinking or tool calls; requests: repeat_penalty)
  --top-p F            default top-p (default 0.95)
  --step-below N       prompt stretches shorter than this run one token at a
                       time through the decode path (default 512)
  --layered-max N      longer stretches run layer by layer, every expert read
                       once per pass, up to N tokens a pass (default 20480;
                       halved if a pass runs out of VRAM)
  --chunk N            attention sub-chunk of a layered pass (default 1024)
  --vram-headroom-gb F VRAM kept free for activations (default 2): beside the
                       cache of a context nobody set, and the rest caches experts
                       (default 2)
  --checkpoints N      prefix-cache checkpoints kept (~10 MB each, default 256)
  --prompt-cache DIR   keep prompt states in DIR between runs, so a restart does
                       not read a system prompt (or a conversation it resumes)
                       again (default: not kept)
  --prompt-cache-gb F  disk the prompt states may take (default 4)
  --park-gb F          host RAM where Qwen3.8-Flash-Next sets aside the conversation it is
                       about to lose to another, so that one that comes back does not read
                       its prompt again (default 8; never more than half of what is free;
                       0 = off)
  --cpu-threads N      CPU threads for experts that miss VRAM (default 24; 0 = off)
  --lora NAME=DIR[@X]         LoRA adapter for an Orca or Flash-Next model alias (a PEFT
                              folder; for Flash-Next also a llama.cpp .gguf LoRA) or a
                              dense Qwen3.5 GGUF's (a llama.cpp .gguf LoRA); repeat
                              it to stack several, each at strength X (default 1)
  --lora-strength NAME=X      strength of NAME's adapters that give none (default 1; -4..4)
  --vision-projector NAME=PATH  GGUF projector, or original Qwen vision directory for Orca;
                       for DeepSeek-V4.1 a matching safetensors checkpoint folder or a
                       deepseek41v GGUF projector if the model carries image router biases
  --devices-for NAME=0,1  the GPUs for NAME, instead of --devices (a model too big for one)
  --mtp NAME           NAME (a Qwen3.5 GGUF with a multi-token-prediction layer, or
                       Qwen3.8-Flash-Next, on WebGPU) drafts tokens with that layer
                       and checks them in one run; repeat for more models
  --mtp-from NAME=DIR  where NAME takes that layer from when its own file has none: a
                       Qwen3.8-Flash-Next GGUF's from the same model's EXL3 checkpoint
  --no-vision          skip the vision tower (images are refused)
  --image-tokens N     the most tokens a DeepSeek-V4.1 picture takes (default its
                       own most, 1,024; at least 184): fewer read sooner, less sharp
  --local-images on|off  let requests name image files on this machine (paths,
                       file:// URLs); default on when listening on loopback only
                       with an API key, off otherwise
  --quiet              no per-request log
  --incognito          keep nothing of any request: no prompt states on disk, no
                       request log, and each request's state kept in memory alone
                       for the next incognito request of its session (its
                       X-OAIY-Session, or none), wiped when another request
                       comes, the session ends, or 10 minutes pass unused
                       (requests may also send incognito: true, or the header
                       X-OAIY-Incognito: 1, one at a time)
  --backend B          auto (default), webgpu or cpu. auto is the first WebGPU
                       adapter, else the CPU
  --webgpu-gb N        weights WebGPU may hold (default: a discrete card's memory
                       less 4 GiB where Vulkan reports it, else 8; 2 integrated);
                       the rest run on the CPU
  --watch-stdin        exit when stdin closes: a supervisor (oaiy-studio) holds
                       the other end, so the server cannot outlive it
";

fn parse_args() -> Result<Options, String> {
    let mut a = parse_args_from(std::env::args().skip(1))?;
    // Compatibility for older one-model launchers; never inherited by extras.
    if let Some(path) = std::env::var_os("DSV41_TERNARY_DIR").filter(|p| !p.is_empty()) {
        a.ternary_experts.entry(a.name.clone()).or_insert(path.into());
    }
    // The key as a launcher passes it out of sight of other users' `ps` (OAIY's eGPU launcher does), where no
    // --api-key gives one.
    if a.api_key.is_none() {
        a.api_key = std::env::var("OAIY_LLM_API_KEY").ok().filter(|k| !k.is_empty());
    }
    Ok(a)
}

fn parse_args_from(mut it: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut a = Options::default();
    let mut default_ternary = None;
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: String| v.trim().parse::<usize>().map_err(|_| format!("{flag}: {v:?} is not a number"));
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--host" => a.host = val()?,
            "--image-config" => a.image_config = Some(val()?.into()),
            "--media-output-root" => a.media_output_root = Some(val()?.into()),
            "--port" => a.port = val()?.parse().map_err(|_| "--port: not a port number".to_string())?,
            "--devices" => {
                a.devices = val()?.split(',').map(|d| d.trim().parse().map_err(|_| format!("--devices: bad ordinal {d:?}"))).collect::<Result<_, _>>()?
            }
            "--ctx" => {
                let v = val()?;
                a.ctx = if v.trim() == "auto" { 0 } else { num(v)? };
                a.ctx_asked = a.ctx != 0;
            }
            "--ram-gb" => a.ram_gb = num(val()?)?,
            "--model" => a.model = val()?.into(),
            "--engram-meta" => a.engram_meta = Some(val()?.into()),
            "--usage" => {
                let v = val()?;
                a.usage = if v == "off" { None } else { Some(v.into()) };
            }
            "--name" => a.name = val()?,
            // more than one model, switched on demand.
            "--also" => {
                let spec = val()?;
                let (name, path) = spec.split_once('=').ok_or_else(|| {
                    format!("--also wants NAME=PATH, got {spec}")
                })?;
                if name.is_empty() || path.is_empty() {
                    return Err(format!("--also wants NAME=PATH, got {spec}"));
                }
                a.extra_models.push((name.to_string(), path.into()));
            }
            // which of them to load at start. `--help` has
            // documented this since the option was added for coder-cli's daemon,
            // but the arm never landed here, so a direct invocation was told
            // "unknown option --start" while the documented behaviour existed.
            "--start" => a.start_model = Some(val()?),
            "--lora" => {
                let value=val()?;
                let (name,path)=value.split_once('=').filter(|(n,p)|!n.is_empty() && !p.is_empty()).ok_or("--lora wants NAME=DIR[@STRENGTH]")?;
                // A trailing @X is the adapter's strength (a path's own @ stays when X is not a number).
                let (path,strength)=match path.rsplit_once('@') {
                    Some((p,s)) if !p.is_empty() && s.parse::<f32>().is_ok() => {
                        let s:f32=s.parse().unwrap();
                        if !(s.is_finite() && (-4.0..=4.0).contains(&s)) { return Err("--lora strength must be between -4 and 4".into()); }
                        (p,Some(s))
                    }
                    _ => (path,None),
                };
                a.lora_adapters.entry(name.into()).or_default().push((path.into(),strength));
            }
            "--lora-strength" => {
                let value=val()?;
                let (name,strength)=value.split_once('=').filter(|(n,s)|!n.is_empty() && !s.is_empty()).ok_or("--lora-strength wants NAME=X")?;
                let strength:f32=strength.parse().ok().filter(|s:&f32|s.is_finite() && (-4.0..=4.0).contains(s)).ok_or("--lora-strength wants a number between -4 and 4")?;
                a.lora_strengths.insert(name.into(),strength);
            }
            "--devices-for" => {
                let value = val()?;
                let (name, list) = value.split_once('=').filter(|(n, l)| !n.is_empty() && !l.is_empty()).ok_or("--devices-for wants NAME=0,1")?;
                let list = list.split(',').map(|d| d.trim().parse().map_err(|_| format!("--devices-for: bad ordinal {d:?}"))).collect::<Result<Vec<usize>, _>>()?;
                a.model_devices.insert(name.into(), list);
            }
            "--mtp" => {
                a.mtp.insert(val()?);
            }
            "--mtp-from" => {
                let value = val()?;
                let (name, path) = value.split_once('=').filter(|(n, p)| !n.is_empty() && !p.is_empty()).ok_or("--mtp-from wants NAME=DIR")?;
                a.mtp_from.insert(name.into(), path.into());
            }
            "--vision-projector" => {
                let value=val()?;
                let (name,path)=value.split_once('=').filter(|(n,p)|!n.is_empty() && !p.is_empty()).ok_or("--vision-projector wants NAME=PATH")?;
                a.vision_projectors.insert(name.into(),path.into());
            }
            "--ternary-experts" => default_ternary = Some(std::path::PathBuf::from(val()?)),
            "--also-ternary" | "--also-tools-experts" => {
                let value = val()?;
                let (name, path) = value.split_once('=').filter(|(n, p)| !n.is_empty() && !p.is_empty())
                    .ok_or_else(|| format!("{flag} wants NAME=DIR"))?;
                let sources = if flag == "--also-ternary" { &mut a.ternary_experts } else { &mut a.tool_expert_sources };
                sources.insert(name.into(), path.into());
            }
            "--tools-experts" => a.tools_experts = Some(val()?.into()),
            "--repetition-guard" => a.repetition_guard = match val()?.as_str() {
                "on" => true, "off" => false,
                _ => return Err("--repetition-guard wants on or off".into()),
            },
            "--observer-model" => a.observer_model = Some(val()?.into()),
            "--observer-vram-gb" => a.observer_vram_gb = num(val()?)?,
            "--observer-device" => a.observer_device = { let v = val()?; if v == "auto" { usize::MAX } else { num(v)? } },
            "--expert-trace" => a.expert_trace = Some(val()?.into()),
            "--api-key" => a.api_key = Some(val()?).filter(|k| !k.is_empty()),
            "--thinking" => a.thinking = true,
            "--effort" => a.effort = num(val()?)?.clamp(1, 100) as u32,
            "--max-tokens" => a.max_tokens = num(val()?)?.max(1),
            "--temperature" => a.temperature = val()?.parse().map_err(|_| "--temperature: not a number".to_string())?,
            "--top-p" => a.top_p = val()?.parse().map_err(|_| "--top-p: not a number".to_string())?,
            "--repeat-penalty" => a.repeat_penalty = val()?.parse().ok().filter(|p: &f32| (1.0..=2.0).contains(p)).ok_or("--repeat-penalty: a number from 1 to 2")?,
            "--chunk" => a.chunk = num(val()?)?.max(1),
            "--step-below" => a.step_below = num(val()?)?,
            "--layered-max" => a.layered_max = num(val()?)?,
            "--vram-headroom-gb" => a.headroom_gb = val()?.parse().map_err(|_| "--vram-headroom-gb: not a number".to_string())?,
            "--checkpoints" => a.checkpoints = num(val()?)?,
            "--prompt-cache" => a.prompt_cache = Some(val()?.into()),
            "--prompt-cache-gb" => a.prompt_cache_gb = val()?.parse().map_err(|_| "--prompt-cache-gb: not a number".to_string())?,
            "--park-gb" => a.park_gb = val()?.parse().ok().filter(|gb: &f64| gb.is_finite() && *gb >= 0.0).ok_or("--park-gb: a number of GB, 0 or more")?,
            "--cpu-threads" => {
                let n = num(val()?)?;
                a.cpu_threads = if n == 0 { None } else { Some(n) };
            }
            "--no-vision" => a.vision = false,
            "--image-tokens" => a.image_tokens = Some(num(val()?)?),
            "--local-images" => {
                a.local_images = match val()?.as_str() {
                    "on" => Some(true),
                    "off" => Some(false),
                    v => return Err(format!("--local-images: {v:?} is not on or off")),
                }
            }
            "--quiet" => a.quiet = true,
            "--pin-ram" => a.pin_ram = true,
            "--incognito" => a.incognito = true,
            "--backend" => {
                a.backend = val()?;
                if a.backend == "cuda" {
                    return Err("--backend cuda: there is no CUDA backend any more; auto or webgpu is the GPU".into());
                }
                if !["auto", "webgpu", "cpu"].contains(&a.backend.as_str()) {
                    return Err("--backend wants auto, webgpu or cpu".into());
                }
            }
            "--webgpu-gb" => a.webgpu_gb = Some(num(val()?)? as u64),
            "--watch-stdin" => watch_stdin(),
            other => return Err(format!("unknown option {other} (try --help)")),
        }
    }
    if let Some(path) = default_ternary { a.ternary_experts.insert(a.name.clone(), path); }
    if a.model.as_os_str().is_empty() {
        return Err("--model DIR is required: the checkpoint directory (try --help)".into());
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn named_expert_flags_keep_paths_and_default_name() {
        let a = parse_args_from(["--model", "copy", "--ternary-experts", "packed with spaces", "--name", "default",
            "--also", "other=copy2", "--also-ternary", "other=packed2", "--also-tools-experts", "other=source"]
            .into_iter().map(str::to_owned)).unwrap();
        assert_eq!(a.ternary_experts["default"], std::path::PathBuf::from("packed with spaces"));
        assert_eq!(a.ternary_experts["other"], std::path::PathBuf::from("packed2"));
        assert_eq!(a.tool_expert_sources["other"], std::path::PathBuf::from("source"));
        assert!(parse_args_from(["--model", "copy", "--also-ternary", "bad"].into_iter().map(str::to_owned)).is_err());
    }
    #[test]
    fn park_gb_defaults_to_eight_and_zero_turns_it_off() {
        let parse = |extra: &[&str]| parse_args_from(["--model", "m"].into_iter().chain(extra.iter().copied()).map(str::to_owned));
        assert_eq!(parse(&[]).unwrap().park_gb, 8.0);
        assert_eq!(parse(&["--park-gb", "2.5"]).unwrap().park_gb, 2.5);
        assert_eq!(parse(&["--park-gb", "0"]).unwrap().park_gb, 0.0);
        for bad in ["-1", "many", "NaN", "inf", ""] {
            assert!(parse(&["--park-gb", bad]).is_err(), "{bad:?}");
        }
        assert!(parse(&["--park-gb"]).is_err());
    }
    #[test]
    fn mtp_names_the_models_that_draft() {
        let a = parse_args_from(["--model", "m", "--name", "q", "--mtp", "q", "--mtp", "other"].into_iter().map(str::to_owned)).unwrap();
        assert_eq!(a.mtp.iter().map(String::as_str).collect::<Vec<_>>(), ["other", "q"]);
        assert!(parse_args_from(["--model", "m"].into_iter().map(str::to_owned)).unwrap().mtp.is_empty());
        assert!(parse_args_from(["--model", "m", "--mtp"].into_iter().map(str::to_owned)).is_err());
    }
    #[test]
    fn empty_api_key_is_treated_as_unset() {
        let a = parse_args_from(["--model", "m", "--api-key", ""].into_iter().map(str::to_owned)).unwrap();
        assert_eq!(a.api_key, None);
        let b = parse_args_from(["--model", "m", "--api-key", "secret"].into_iter().map(str::to_owned)).unwrap();
        assert_eq!(b.api_key.as_deref(), Some("secret"));
    }
}

/// Exit when stdin reaches end of file: the supervising process has gone
/// (however it ended), and a model left running would hold its GPUs.
fn watch_stdin() {
    std::thread::spawn(|| {
        let mut sink = [0u8; 256];
        let mut stdin = std::io::stdin();
        while std::io::Read::read(&mut stdin, &mut sink).is_ok_and(|n| n > 0) {}
        // (an exit runs no destructors: a media worker would go on holding the GPU)
        oaiy_llm_server::media::stop_workers();
        std::process::exit(0);
    });
}

/// macOS: the allocator told to give a large block back to the system as it is freed (`MallocLargeCache=0`, which
/// libmalloc reads as a process starts, so the program starts itself again with it, the same process): it kept every
/// one, written and the process's, so a prompt state made for the disk left a whole prompt's attention rows held after
/// it was written (2 GB of the 27B's at 20,000 tokens), and its pressure relief gave none of them back. The cost,
/// where replies are quickest: LFM2.5 on an RTX 4090 at 202 tokens a second, not 205. OAIY_MALLOC_CACHE (any value)
/// leaves the allocator as the system has it.
#[cfg(target_os = "macos")]
fn allocator_gives_back() {
    use std::os::unix::process::CommandExt;
    if std::env::var_os("MallocLargeCache").is_some() || std::env::var_os("OAIY_MALLOC_CACHE").is_some() {
        return;
    }
    let Ok(me) = std::env::current_exe() else { return };
    let mut args = std::env::args_os();
    let name = args.next().unwrap_or_else(|| me.clone().into_os_string());
    let err = std::process::Command::new(&me).arg0(name).args(args).env("MallocLargeCache", "0").exec();
    eprintln!("oaiy-llm-server: not started again with the allocator giving freed memory back ({err})");
}

pub(crate) fn main() {
    #[cfg(target_os = "macos")]
    allocator_gives_back();
    let args = match parse_args() {
        Ok(a) => a,
        Err(m) => {
            eprintln!("{m}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("oaiy-llm-server: {e}");
        std::process::exit(1);
    }
}

fn run(o: Options) -> oaiy_engine::Result<()> {
    oaiy_llm_server::start(o)?.wait();
    Ok(())
}
