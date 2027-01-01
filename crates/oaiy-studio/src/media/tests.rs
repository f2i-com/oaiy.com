//! `media`'s tests.

use super::*;

fn cfg(extra_image: &str, extra_video: &str) -> Json {
    let mut v = config::default_json();
    let image = Json::parse(format!(r#"{{"enabled":true,"default_model":"qwen","memory":"auto","ram_gb":32,"vram_gb":20,"models":{{
            "qwen":{{"architecture":"qwen-image","base":"base","transformer":"q.gguf","adapter":"turbo.safetensors"{extra_image}}},
            "anime":{{"architecture":"sdxl","checkpoint":"/abs/anime.safetensors","tokenizer":"tok.json","steps":24,"memory":"ssd"}}}}}}"#).as_bytes()).unwrap();
    let video = Json::parse(format!(r#"{{"enabled":true,"default_model":"ltx","ram_gb":48,"vram_gb":null,"fps":24,"ffmpeg":"ffmpeg","models":{{
            "ltx":{{"family":"ltx-2.3","transformer":"s.safetensors","vae":"s.safetensors","text_encoder":"g.safetensors","tokenizer":"t.json"{extra_video}}}}}}}"#).as_bytes()).unwrap();
    let Json::Obj(top) = &mut v else { unreachable!() };
    let media = &mut top.iter_mut().find(|(k, _)| k == "media").unwrap().1;
    crate::util::set(media, "image", image);
    crate::util::set(media, "video", video);
    crate::util::set(media, "device", Json::Int(1));
    config::validate(&v).unwrap();
    v
}

fn body(s: &str) -> Json {
    Json::parse(s.as_bytes()).unwrap()
}

/// A FLUX 3 Image Klein job: its checkpoint's own steps and guidance (the worker's to say), up to ten references, at
/// `size: auto` with references BFL's own size (none sent: the first reference's), and the model's LoRAs (none where
/// the request asks for none).
#[test]
fn flux3_requests_take_ten_references_and_the_references_size() {
    let mut c=cfg("","");
    let m=body(r#"{"architecture":"flux3-klein","transformer":"flux3/model.safetensors","text_encoder":"flux3/text_encoder","vae":"flux3/ae.safetensors","loras":[{"path":"flux3/tarot.safetensors","strength":0.8},"/loras/outpaint.safetensors"]}"#);
    let mut media=c.get("media").unwrap().clone();
    let mut image=media.get("image").unwrap().clone();
    let mut models=image.get("models").unwrap().clone();
    crate::util::set(&mut models,"flux3",m);
    crate::util::set(&mut image,"models",models);
    crate::util::set(&mut media,"image",image);
    crate::util::set(&mut c,"media",media);
    config::validate(&c).unwrap();
    let root=Path::new("/install");
    let (r,..)=image_request(&c,root,Path::new("/install/outputs"),&body(r#"{"model":"flux3","prompt":"a fox","size":"768x512"}"#),false).unwrap();
    assert_eq!(r.get("architecture").and_then(Json::as_str),Some("flux3-klein"));
    assert_eq!((r.get("width").and_then(Json::as_i64),r.get("height").and_then(Json::as_i64)),(Some(768),Some(512)));
    // (a part named under the install is joined to it as the OS joins paths: "/install\flux3/..." on Windows)
    let under=|p: &str| root.join(p).to_string_lossy().into_owned();
    assert_eq!(r.get("text_encoder").and_then(Json::as_str),Some(under("flux3/text_encoder").as_str()));
    assert!(r.get("steps").is_none()&&r.get("cfg").is_none()&&r.get("images").is_none()&&r.get("base").is_none());
    assert_eq!(r.get("loras").map(Json::to_json),Some(format!(r#"[{{"path":{},"strength":0.8}},{{"path":"/loras/outpaint.safetensors","strength":1.0}}]"#,Json::str(under("flux3/tarot.safetensors")).to_json())));
    let (baseline,..)=image_request(&c,root,root,&body(r#"{"model":"flux3","prompt":"a fox","use_loras":false}"#),false).unwrap();
    assert!(baseline.get("loras").is_none());
    assert!(image_request(&c,root,root,&body(r#"{"model":"flux3","prompt":"a fox","negative_prompt":"blur"}"#),false).is_err());
    // references: a data URL each, written where the worker reads them
    let out=std::env::temp_dir().join(format!("oaiy-flux3-refs-{}",std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let refs=|n: usize| format!(r#"{{"model":"flux3","prompt":"the two together","images":[{}]}}"#,vec![r#""data:image/png;base64,iVBORw0KGgo=""#;n].join(","));
    let (r,..)=image_request(&c,root,&out,&body(&refs(10)),false).unwrap();
    assert_eq!(r.get("images").and_then(Json::as_array).map(|a|a.len()),Some(10));
    assert_eq!(r.get("reference_pixels").and_then(Json::as_i64),Some(1<<20));
    assert!(r.get("width").is_none()&&r.get("height").is_none());
    assert!(image_request(&c,root,&out,&body(&refs(11)),false).unwrap_err().contains("at most 10"));
    let _=std::fs::remove_dir_all(&out);
    // (a model without its VAE is not one)
    let mut broken=c.clone();
    crate::util::set(crate::models::registry::obj_mut(&mut broken,&["media","image","models","flux3"]).unwrap(),"vae",Json::str(""));
    assert!(config::validate(&broken).unwrap_err().contains("needs vae"));
}

/// A MOSS-Image job: the pipeline's own settings (50 steps, cfg 3, shift 5) unless the model or the request names
/// others, its negative prompt the request's (or the model's), its tokenizer where the model names one, no references.
#[test]
fn moss_image_requests_take_its_settings_and_a_negative_prompt() {
    let mut c=cfg("","");
    let m=body(r#"{"architecture":"moss-image","transformer":"moss/transformer","text_encoder":"moss/text_encoder","vae":"moss/vae/diffusion_pytorch_model.safetensors","tokenizer":"moss/tokenizer/tokenizer.json","negative_prompt":"watermark"}"#);
    let mut media=c.get("media").unwrap().clone();
    let mut image=media.get("image").unwrap().clone();
    let mut models=image.get("models").unwrap().clone();
    crate::util::set(&mut models,"moss",m);
    crate::util::set(&mut image,"models",models);
    crate::util::set(&mut media,"image",image);
    crate::util::set(&mut c,"media",media);
    config::validate(&c).unwrap();
    let root=Path::new("/install");
    let (r,..)=image_request(&c,root,Path::new("/install/outputs"),&body(r#"{"model":"moss","prompt":"a fox","size":"1184x880"}"#),false).unwrap();
    assert_eq!(r.get("architecture").and_then(Json::as_str),Some("moss-image"));
    assert_eq!((r.get("width").and_then(Json::as_i64),r.get("height").and_then(Json::as_i64)),(Some(1184),Some(880)));
    assert_eq!((r.get("steps").and_then(Json::as_i64),r.get("cfg").and_then(Json::as_f64),r.get("shift").and_then(Json::as_f64)),(Some(50),Some(3.),Some(5.)));
    // (a part named under the install is joined to it as the OS joins paths: "/install\moss/..." on Windows)
    let under=|p: &str| root.join(p).to_string_lossy().into_owned();
    assert_eq!(r.get("tokenizer").and_then(Json::as_str),Some(under("moss/tokenizer/tokenizer.json").as_str()));
    assert_eq!(r.get("negative_prompt").and_then(Json::as_str),Some("watermark"));
    let (r,..)=image_request(&c,root,root,&body(r#"{"model":"moss","prompt":"a fox","negative_prompt":"blur","steps":30,"cfg":5,"uncond_skip_layers":[24]}"#),false).unwrap();
    assert_eq!((r.get("steps").and_then(Json::as_i64),r.get("cfg").and_then(Json::as_f64)),(Some(30),Some(5.)));
    assert_eq!((r.get("negative_prompt").and_then(Json::as_str),r.get("uncond_skip_layers").map(Json::to_json).as_deref()),(Some("blur"),Some("[24]")));
    let out=std::env::temp_dir().join(format!("oaiy-moss-refs-{}",std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    assert!(image_request(&c,root,&out,&body(r#"{"model":"moss","prompt":"the fox","images":["data:image/png;base64,iVBORw0KGgo="]}"#),false).unwrap_err().contains("from text alone"));
    assert!(image_request(&c,root,root,&body(r#"{"model":"moss","prompt":"a fox","cfg":20}"#),false).is_err());
    let _=std::fs::remove_dir_all(&out);
    // a distillation of it: its passes (8, or fewer asked for), and none of the guided sampler's settings
    let mut models=c.get("media").and_then(|m| m.get("image")).and_then(|i| i.get("models")).unwrap().clone();
    let mut fast=models.get("moss").unwrap().clone();
    crate::util::set(&mut fast,"distill",Json::str("moss/generator.safetensors"));
    crate::util::set(&mut models,"moss",fast);
    let (mut media,)=(c.get("media").unwrap().clone(),);
    let mut image=media.get("image").unwrap().clone();
    crate::util::set(&mut image,"models",models);
    crate::util::set(&mut media,"image",image);
    crate::util::set(&mut c,"media",media);
    config::validate(&c).unwrap();
    let (r,..)=image_request(&c,root,root,&body(r#"{"model":"moss","prompt":"a fox","negative_prompt":"blur","cfg":5}"#),false).unwrap();
    assert_eq!(r.get("distill").and_then(Json::as_str),Some(under("moss/generator.safetensors").as_str()));
    assert_eq!(r.get("steps").and_then(Json::as_i64),Some(8));
    assert!(["cfg","shift","negative_prompt","uncond_skip_layers"].iter().all(|k| r.get(k).is_none()),"{}",r.to_json());
    let (r,..)=image_request(&c,root,root,&body(r#"{"model":"moss","prompt":"a fox","steps":4}"#),false).unwrap();
    assert_eq!(r.get("steps").and_then(Json::as_i64),Some(4));
}

#[test]
fn ming_image_requests_take_refs_auto_size_and_boundaries() {
    let mut c = cfg("", "");
    let m = body(r#"{"architecture":"ming-image","base":"Ming-Image-0.2-Design","steps":12,"cfg":1.0}"#);
    let mut media = c.get("media").unwrap().clone();
    let mut image = media.get("image").unwrap().clone();
    let mut models = image.get("models").unwrap().clone();
    crate::util::set(&mut models, "ming", m);
    crate::util::set(&mut image, "models", models);
    crate::util::set(&mut media, "image", image);
    crate::util::set(&mut c, "media", media);
    config::validate(&c).unwrap();
    let root = Path::new("/install");
    // Accepts null steps, rounds to 16, validates ratio AFTER rounding (271x1072 -> 256x1072 < 0.25 must fail).
    let (r, ..) = image_request(&c, root, root, &body(r#"{"model":"ming","prompt":"a logo","steps":null,"size":"2048x2048"}"#), false).unwrap();
    assert_eq!(r.get("architecture").and_then(Json::as_str), Some("ming-image"));
    assert!(r.get("transformer").is_none());
    assert_eq!((r.get("width").and_then(Json::as_i64), r.get("height").and_then(Json::as_i64)), (Some(2048), Some(2048)));
    // Optional quantized GGUF transformer override is validated and forwarded.
    let mut c_gguf = c.clone();
    crate::util::set(&mut c_gguf, "media", {
        let mut media = c.get("media").unwrap().clone();
        let mut image = media.get("image").unwrap().clone();
        let mut models = image.get("models").unwrap().clone();
        let mut mm = models.get("ming").unwrap().clone();
        crate::util::set(&mut mm, "transformer", Json::str("Ming-Image-0.2-Design-Q4_K_M.gguf"));
        crate::util::set(&mut models, "ming", mm);
        crate::util::set(&mut image, "models", models);
        crate::util::set(&mut media, "image", image);
        media
    });
    config::validate(&c_gguf).unwrap();
    let (rg, ..) = image_request(&c_gguf, root, root, &body(r#"{"model":"ming","prompt":"a logo"}"#), false).unwrap();
    assert!(rg.get("transformer").and_then(Json::as_str).is_some_and(|s| s.ends_with("Ming-Image-0.2-Design-Q4_K_M.gguf")));
    assert_eq!((r.get("steps").and_then(Json::as_i64), r.get("cfg").and_then(Json::as_f64)), (Some(12), Some(1.0)));
    assert!(image_request(&c, root, root, &body(r#"{"model":"ming","prompt":"a logo","width":271,"height":1072}"#), false).is_err());
    assert!(image_request(&c, root, root, &body(r#"{"model":"ming","prompt":"a logo","negative_prompt":"blur"}"#), false).is_err());
    // Auto-sized edit omits width/height (including up to 4 refs) and rejects 5 refs.
    let out = std::env::temp_dir().join(format!("oaiy-ming-studio-refs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    // 1x1 valid PNG data URL
    let px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let edit_body = Json::obj([
        ("model", Json::str("ming")),
        ("prompt", Json::str("make it green")),
        ("images", Json::Arr(vec![Json::str(px); 4])),
    ]);
    let (er, ..) = image_request(&c, root, &out, &edit_body, false).unwrap();
    assert_eq!(er.get("images").and_then(Json::as_array).map(|a| a.len()), Some(4));
    assert!(er.get("width").is_none() && er.get("height").is_none());
    let too_many = Json::obj([
        ("model", Json::str("ming")),
        ("prompt", Json::str("make it green")),
        ("images", Json::Arr(vec![Json::str(px); 5])),
    ]);
    assert!(image_request(&c, root, &out, &too_many, false).is_err());
    // Progress moves monotonically across Ming-Image stages.
    let events = [
        body(r#"{"stage":"encoding_text","component":"mllm","layer":1,"layers":20}"#),
        body(r#"{"stage":"encoding_text","component":"mllm","layer":20,"layers":20}"#),
        body(r#"{"stage":"encoding_text","component":"connector","layer":28,"layers":28}"#),
        body(r#"{"stage":"encoding_reference"}"#),
        body(r#"{"stage":"loading_transformer","block":34,"blocks":34}"#),
        body(r#"{"stage":"loading_vae"}"#),
        body(r#"{"stage":"sampling","image":1,"step":1,"steps":12}"#),
    ];
    let ps: Vec<f64> = events.iter().map(|e| progress_of(Kind::Image, 1, e).unwrap().0).collect();
    assert!(ps.windows(2).all(|w| w[0] <= w[1]), "non-monotonic progress: {ps:?}");
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn klein_requests_use_native_paths_fixed_distilled_recipe_and_optional_style_loras() {
    let mut c=cfg("","");
    let m=body(r#"{"architecture":"flux2-klein-4b","transformer":"klein.safetensors","text_encoder":"qwen_3_4b.safetensors","vae":"flux2-vae.safetensors","tokenizer":"qwen-tokenizer.json","loras":[{"path":"style.safetensors","strength":0.75}]}"#);
    let mut media=c.get("media").unwrap().clone();
    let mut image=media.get("image").unwrap().clone();
    let mut models=image.get("models").unwrap().clone();
    crate::util::set(&mut models,"klein",m);
    crate::util::set(&mut image,"models",models);
    crate::util::set(&mut media,"image",image);
    crate::util::set(&mut c,"media",media);
    config::validate(&c).unwrap();
    let root=Path::new("/install");
    let (r,..)=image_request(&c,root,Path::new("/install/outputs"),&body(r#"{"model":"klein","prompt":"a fox","width":512,"height":512}"#),false).unwrap();
    assert_eq!(r.get("architecture").and_then(Json::as_str),Some("flux2-klein-4b"));
    assert_eq!(r.get("steps").and_then(Json::as_i64),Some(4));
    assert_eq!(r.get("cfg").and_then(Json::as_f64),Some(1.0));
    assert_eq!(r.get("loras").and_then(Json::as_array).unwrap().len(),1);
    assert!(r.get("base").is_none()&&r.get("adapter").is_none());
    let (baseline,..)=image_request(&c,root,root,&body(r#"{"model":"klein","prompt":"a fox","use_loras":false}"#),false).unwrap();
    assert!(baseline.get("loras").is_none());
    let (empty_negative,..)=image_request(&c,root,root,&body(r#"{"model":"klein","prompt":"a fox","size":"512x512","negative_prompt":" ","images":[]}"#),false).unwrap();
    assert_eq!(empty_negative.get("width").and_then(Json::as_i64),Some(512));
    assert_eq!(empty_negative.get("height").and_then(Json::as_i64),Some(512));
    assert!(empty_negative.get("negative_prompt").is_none());
    for bad in [r#"{"model":"klein","prompt":"x","steps":8}"#,r#"{"model":"klein","prompt":"x","cfg":4}"#,r#"{"model":"klein","prompt":"x","image":"data:image/png;base64,a"}"#,r#"{"model":"klein","prompt":"x","negative_prompt":"blur"}"#] {
        assert!(image_request(&c,root,root,&body(bad),false).is_err(),"{bad}");
    }
}

#[test]
fn image_requests_map_openai_fields_onto_the_worker() {
    let c = cfg("", "");
    let root = Path::new("/install");
    let out = Path::new("/install/outputs");
    let (r, name, size, n) = image_request(&c, root, out, &body(r#"{"prompt":"a fox","n":2,"size":"1536x1024","model":"dall-e-3","seed":5}"#), false).unwrap();
    assert_eq!((name.as_str(), size.as_str(), n), ("qwen", "1536x1024", 2));
    assert_eq!(r.get("steps").and_then(Json::as_i64), Some(6));
    assert_eq!(r.get("device").and_then(Json::as_i64), Some(1));
    assert_eq!(r.get("transformer").and_then(Json::as_str), Some(root.join("q.gguf").to_str().unwrap()));
    assert_eq!(r.get("memory").and_then(Json::as_str), Some("auto"));
    assert_eq!((r.get("ram_gb").and_then(Json::as_i64), r.get("vram_gb").and_then(Json::as_i64)), (Some(32), Some(20)));
    assert!(r.get("output_dir").and_then(Json::as_str).unwrap().contains("images"));
    // The SDXL model's own residency applies; requests may lower but not raise caps.
    let (s, ..) = image_request(&c, root, out, &body(r#"{"prompt":"x","model":"anime","size":"1000x1000","ram_gb":8}"#), false).unwrap();
    assert_eq!(s.get("architecture").and_then(Json::as_str), Some("sdxl"));
    assert_eq!((s.get("width").and_then(Json::as_i64), s.get("steps").and_then(Json::as_i64)), (Some(960), Some(24)));
    assert_eq!(s.get("memory").and_then(Json::as_str), Some("ssd"));
    assert_eq!(s.get("ram_gb").and_then(Json::as_i64), Some(8));
    for ok_steps in [4, 5, 6, 7, 9] {
        let (t, ..) = image_request(&c, root, out, &body(&format!(r#"{{"prompt":"x","steps":{ok_steps}}}"#)), false).unwrap();
        assert_eq!(t.get("steps").and_then(Json::as_i64), Some(ok_steps));
    }
    let with_lora = cfg(r#","loras":[{"path":"style.safetensors","strength":0.75}]"#, "");
    let (on, ..) = image_request(&with_lora, root, out, &body(r#"{"prompt":"x"}"#), false).unwrap();
    assert_eq!(on.get("loras").and_then(Json::as_array).map(|a| a.len()), Some(1));
    let (off, ..) = image_request(&with_lora, root, out, &body(r#"{"prompt":"x","use_loras":false}"#), false).unwrap();
    assert!(off.get("loras").is_none(), "use_loras:false must skip Qwen Image LoRAs");
    for bad in [r#"{"prompt":""}"#, r#"{"prompt":"x","n":17}"#, r#"{"prompt":"x","size":"big"}"#, r#"{"prompt":"x","ram_gb":33}"#,
        r#"{"prompt":"x","memory":"disk"}"#, r#"{"prompt":"x","model":"missing"}"#, r#"{"prompt":"x","steps":8}"#, r#"{"prompt":"x","size":"4096x4096"}"#] {
        assert!(image_request(&c, root, out, &body(bad), false).is_err(), "{bad}");
    }
}

#[test]
fn edits_carry_references_and_take_their_shape() {
    let c = cfg("", "");
    let out = std::env::temp_dir().join(format!("oaiy-studio-edit-{}", std::process::id()));
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    png.extend(1920u32.to_be_bytes());
    png.extend(1080u32.to_be_bytes());
    let url = format!("data:image/png;base64,{}", crate::util::base64_encode(&png));
    let edit = body(&format!(r#"{{"prompt":"make it night","images":[{{"image_url":"{url}"}}]}}"#));
    let (r, _, size, _) = image_request(&c, Path::new("/install"), &out, &edit, false).unwrap();
    assert_eq!(size, "1376x768");
    let refs = r.get("images").and_then(Json::as_array).unwrap();
    assert_eq!(std::fs::read(refs[0].as_str().unwrap()).unwrap(), png);
    let four = body(&format!(r#"{{"prompt":"x","image":["{url}","{url}","{url}","{url}"]}}"#));
    assert!(image_request(&c, Path::new("/install"), &out, &four, false).unwrap_err().contains("three"));
    let sdxl = body(&format!(r#"{{"prompt":"x","model":"anime","image":"{url}"}}"#));
    assert!(image_request(&c, Path::new("/install"), &out, &sdxl, false).unwrap_err().contains("SDXL"));
    assert!(image_request(&c, Path::new("/install"), &out, &body(r#"{"prompt":"x","image":"C:/private.png"}"#), false).is_err());
    let _ = std::fs::remove_dir_all(out);
}

#[test]
fn gpu_faults_are_told_from_bad_requests() {
    assert!(gpu_fault("DriverError(CUDA_ERROR_LAUNCH_FAILED, \"unspecified launch failure\")"));
    assert!(gpu_fault("nonfinite decoded video pixels"));
    assert!(gpu_fault("wgpu error: Validation Error: Parent device is lost"));
    assert!(gpu_fault("Device lost (DeviceLostReason::Unknown): the GPU driver was reset"));
    assert!(!gpu_fault("size must look like 1024x1024"));
}

#[test]
fn video_requests_fit_openai_sizes_and_seconds_to_ltx() {
    let c = cfg("", "");
    let root = Path::new("/install");
    let out = std::env::temp_dir().join(format!("oaiy-studio-video-{}", std::process::id()));
    let (r, name, size, secs) = video_request(&c, root, &out, &body(r#"{"prompt":"waves","model":"sora-2","seconds":"4","size":"1280x720"}"#), false).unwrap();
    assert_eq!((name.as_str(), size.as_str()), ("ltx", "1024x576"));
    assert_eq!(r.get("model").and_then(Json::as_str), Some("ltx-2.3"));
    assert_eq!(r.get("frames").and_then(Json::as_i64), Some(97));
    assert!((secs - 4.0).abs() < 1e-9);
    assert_eq!(r.get("vram_gb").and_then(Json::as_i64), Some(192));
    assert_eq!(r.get("ram_gb").and_then(Json::as_i64), Some(48));
    // A data: URL reference becomes a file the worker reads; local paths need trust.
    let png = format!(r#"{{"prompt":"x","input_reference":{{"image_url":"data:image/png;base64,{}"}}}}"#, crate::util::base64_encode(b"\x89PNG"));
    let (r, ..) = video_request(&c, root, &out, &body(&png), false).unwrap();
    assert_eq!(std::fs::read(r.get("image").and_then(Json::as_str).unwrap()).unwrap(), b"\x89PNG");
    assert!(video_request(&c, root, &out, &body(r#"{"prompt":"x","image":"C:/secret.png"}"#), false).is_err());
    assert!(video_request(&c, root, &out, &body(r#"{"prompt":"x","input_reference":{"file_id":"f"}}"#), false).is_err());
    let (long, ..) = video_request(&c, root, &out, &body(r#"{"prompt":"x","seconds":30}"#), false).unwrap();
    assert_eq!(long.get("frames").and_then(Json::as_i64), Some(121));
    // With no size asked for, a start frame gives the clip its shape (a
    // 512x768 portrait stays portrait); a size asked for still wins.
    let mut header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    header.extend(512u32.to_be_bytes());
    header.extend(768u32.to_be_bytes());
    let portrait = crate::util::base64_encode(&header);
    let (r, _, size, _) = video_request(&c, root, &out, &body(&format!(r#"{{"prompt":"x","input_reference":{{"image_url":"data:image/png;base64,{portrait}"}}}}"#)), false).unwrap();
    assert_eq!(size, "512x768");
    assert_eq!((r.get("width").and_then(Json::as_i64), r.get("height").and_then(Json::as_i64)), (Some(512), Some(768)));
    let (_, _, size, _) = video_request(&c, root, &out, &body(&format!(r#"{{"prompt":"x","size":"768x512","input_reference":{{"image_url":"data:image/png;base64,{portrait}"}}}}"#)), false).unwrap();
    assert_eq!(size, "768x512");
    // A request's negative prompt and NAG settings go to the worker.
    let (r, ..) = video_request(&c, root, &out, &body(r#"{"prompt":"x","negative_prompt":"watermark","nag":{"tau":3.5}}"#), false).unwrap();
    assert_eq!(r.get("negative_prompt").and_then(Json::as_str), Some("watermark"));
    assert_eq!(r.get("nag").and_then(|n| n.get("tau")).and_then(Json::as_f64), Some(3.5));
    let (r, ..) = video_request(&c, root, &out, &body(r#"{"prompt":"x"}"#), false).unwrap();
    assert!(r.get("negative_prompt").is_none());
    let _ = std::fs::remove_dir_all(out);
}

#[test]
fn video_follows_a_soundtrack_or_speech() {
    let mut c = cfg("", r#","audio_vae":"s.safetensors""#);
    let speech = Json::parse(br#"{"enabled":true,"default_model":"tts","voices_dir":"voices","models":{"tts":{"design":"/m/design","base":"/m/base"}}}"#).unwrap();
    let Json::Obj(top) = &mut c else { unreachable!() };
    let media = &mut top.iter_mut().find(|(k, _)| k == "media").unwrap().1;
    crate::util::set(media, "speech", speech);
    let root = Path::new("/install");
    let out = std::env::temp_dir().join(format!("oaiy-studio-a2v-{}", std::process::id()));
    // OpenAI's audio input shape: the file is written, the length comes from it.
    let wav = format!(r#"{{"prompt":"a woman talks","input_audio":{{"data":"{}","format":"wav"}}}}"#, crate::util::base64_encode(b"RIFF"));
    let (r, ..) = video_request(&c, root, &out, &body(&wav), false).unwrap();
    assert_eq!(std::fs::read(r.get("audio_file").and_then(Json::as_str).unwrap()).unwrap(), b"RIFF");
    assert!(r.get("frames").is_none(), "the worker sizes the clip to the soundtrack");
    // An explicit length still wins.
    let (r, ..) = video_request(&c, root, &out, &body(&wav.replace(r#""prompt""#, r#""seconds":2,"prompt""#)), false).unwrap();
    assert_eq!(r.get("frames").and_then(Json::as_i64), Some(49));
    // Speech is made first, in the same job, with a described voice.
    let (r, _, _, secs) = video_request(&c, root, &out, &body(r#"{"prompt":"a man speaks to camera","speech":{"text":"Hello there, welcome back.","voice":"onyx"}}"#), false).unwrap();
    let s = r.get("speech").unwrap();
    assert_eq!((str_or(s, "kind", ""), str_or(s, "text", "")), ("speech", "Hello there, welcome back."));
    assert!(secs > 0.5 && secs <= 5.0, "{secs}");
    // Refusals: no audio VAE, audio off, both sources, a local file from afar.
    assert!(video_request(&cfg("", ""), root, &out, &body(&wav), false).unwrap_err().contains("audio VAE"));
    assert!(video_request(&c, root, &out, &body(&wav.replace(r#""prompt""#, r#""audio":false,"prompt""#)), false).is_err());
    assert!(video_request(&c, root, &out, &body(r#"{"prompt":"x","input_audio":"C:/voice.wav"}"#), false).unwrap_err().contains("this machine"));
    // Two stages when asked, with the dev weights and upsampler set: the dev
    // transformer guides at half size, the configured one refines.
    assert!(r.get("guidance").is_none(), "no dev weights: one distilled pass");
    let two = cfg("", r#","audio_vae":"s.safetensors","dev_transformer":"dev.safetensors","spatial_upscaler":"up.safetensors""#);
    let (r, _, size, _) = video_request(&two, root, &out, &body(&wav.replace(r#""prompt""#, r#""pipeline":"two_stage","size":"1000x560","prompt""#)), false).unwrap();
    assert_eq!(size, "1024x576", "sides in steps of 64");
    assert!(r.get("transformer").and_then(Json::as_str).unwrap().ends_with("dev.safetensors"));
    assert!(r.get("guidance").is_some());
    let refine = r.get("refine").unwrap();
    assert!(str_or(refine, "upsampler", "").ends_with("up.safetensors"));
    assert!(!str_or(refine, "transformer", "").ends_with("dev.safetensors"));
    let (fast, ..) = video_request(&two, root, &out, &body(&wav), false).unwrap();
    assert!(fast.get("guidance").is_none() && fast.get("refine").is_none(), "auto: one distilled pass");
    assert!(video_request(&c, root, &out, &body(r#"{"prompt":"x","pipeline":"two_stage"}"#), false).unwrap_err().contains("spatial_upscaler"));
    // With the upsampler alone: the distilled transformer does both stages (the reference's distilled pipeline).
    let distilled = cfg("", r#","spatial_upscaler":"up.safetensors""#);
    let (r, _, size, _) = video_request(&distilled, root, &out, &body(r#"{"prompt":"x","pipeline":"two_stage","size":"1000x560","sampler":"euler"}"#), false).unwrap();
    assert_eq!(size, "1024x576");
    assert!(r.get("guidance").is_none());
    let refine = r.get("refine").unwrap();
    assert_eq!(str_or(refine, "transformer", "a"), str_or(&r, "transformer", "b"), "the same weights refine");
    assert_eq!(str_or(&r, "sampler", ""), "euler");
    assert!(video_request(&distilled, root, &out, &body(r#"{"prompt":"x","sampler":"heun"}"#), false).unwrap_err().contains("sampler"));
    // A dev model: the reference's guided sampling in one pass; its two stages only beside a distilled transformer.
    let dev = cfg("", r#","distilled":false,"spatial_upscaler":"up.safetensors""#);
    let (r, ..) = video_request(&dev, root, &out, &body(r#"{"prompt":"x"}"#), false).unwrap();
    assert!(r.get("guidance").is_some() && r.get("refine").is_none());
    assert!(video_request(&dev, root, &out, &body(r#"{"prompt":"x","pipeline":"two_stage"}"#), false).unwrap_err().contains("dev model"));
    // Lip-synced speech with the model's ID-LoRA: the saved voice's sample is the reference.
    let mut id = cfg("", r#","audio_vae":"s.safetensors","id_lora":"id.safetensors""#);
    let Json::Obj(top) = &mut id else { unreachable!() };
    let media = &mut top.iter_mut().find(|(k, _)| k == "media").unwrap().1;
    crate::util::set(media, "speech", Json::parse(format!(r#"{{"enabled":true,"default_model":"tts","voices_dir":"{}","models":{{"tts":{{"design":"/m/design","base":"/m/base"}}}}}}"#, out.join("voices").to_string_lossy().replace('\\', "/")).as_bytes()).unwrap());
    std::fs::create_dir_all(out.join("voices")).unwrap();
    std::fs::write(out.join("voices").join("gary.json"), br#"{"name":"Gary"}"#).unwrap();
    std::fs::write(out.join("voices").join("gary.wav"), b"RIFF").unwrap();
    let (r, ..) = video_request(&id, root, &out, &body(r#"{"prompt":"a man speaks","speech":{"text":"We are closing.","voice":"Gary"}}"#), false).unwrap();
    assert_eq!(r.get("identity").and_then(Json::as_bool), Some(true));
    assert!(str_or(r.get("lora").unwrap(), "path", "").ends_with("id.safetensors"));
    assert!(r.get("reference_voice").and_then(Json::as_str).unwrap().ends_with("gary.wav"));
    // A speech file is kept and followed; with lip_sync voice it is the voice instead.
    let (r, ..) = video_request(&id, root, &out, &body(&wav.replace(r#""prompt""#, r#""transcript":"We are closing.","prompt""#)), false).unwrap();
    assert!(r.get("identity").is_none() && r.get("audio_file").is_some());
    let (r, ..) = video_request(&id, root, &out, &body(&wav.replace(r#""prompt""#, r#""lip_sync":"voice","transcript":"We are closing.","prompt""#)), false).unwrap();
    assert!(r.get("identity").is_some() && r.get("reference_voice").is_none());
    let (r, ..) = video_request(&id, root, &out, &body(&wav.replace(r#""prompt""#, r#""soundtrack_mode":"frozen","prompt""#)), false).unwrap();
    assert_eq!(r.get("soundtrack_mode").and_then(Json::as_str), Some("frozen"));
    // Without words, or with lip_sync off, the audio is followed as a soundtrack.
    let (r, ..) = video_request(&id, root, &out, &body(&wav), false).unwrap();
    assert!(r.get("identity").is_none());
    let (r, ..) = video_request(&id, root, &out, &body(r#"{"prompt":"a man speaks","lip_sync":"off","speech":{"text":"We are closing.","voice":"Gary"}}"#), false).unwrap();
    assert!(r.get("identity").is_none() && r.get("lora").is_none());
    assert!(video_request(&c, root, &out, &body(r#"{"prompt":"x","input_audio":"data:audio/wav;base64,UklGRg==","speech":{"text":"hi"}}"#), false).is_err());
    let _ = std::fs::remove_dir_all(out);
}

#[test]
fn sizes_fit_and_urls_stay_inside_the_output_root() {
    assert_eq!(fit(1792, 1024, 1024, 128, 32), (1024, 576));
    assert_eq!(fit(720, 1280, 1024, 128, 32), (576, 1024));
    assert_eq!(fit(512, 320, 1024, 128, 32), (512, 320));
    let root = std::env::temp_dir().join(format!("oaiy-studio-media-files-{}", std::process::id()));
    std::fs::create_dir_all(root.join("images")).unwrap();
    let file = root.join("images").join("a b.png");
    std::fs::write(&file, b"x").unwrap();
    assert_eq!(file_url(&root, &file).as_deref(), Some("/files/images/a b.png"));
    assert_eq!(resolve_file(&root, "images/a%20b.png"), Some(file.canonicalize().unwrap()));
    assert!(resolve_file(&root, "../secret").is_none());
    assert!(resolve_file(&root, "images/../../x").is_none());
    assert!(resolve_file(&root, "C:/Windows/win.ini").is_none());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn worker_events_become_monotonic_progress() {
    let e = |s: &str| body(s);
    let (p, stage) = progress_of(Kind::Image, 2, &e(r#"{"stage":"sampling","image":2,"step":3,"steps":6}"#)).unwrap();
    assert_eq!(stage, "sampling");
    assert!((p - 75.0).abs() < 1e-9);
    let (p, _) = progress_of(Kind::Video, 1, &e(r#"{"stage":"video_denoising","current":192,"total":384}"#)).unwrap();
    assert!((p - 51.5).abs() < 1e-9);
    assert!(progress_of(Kind::Image, 1, &e(r#"{"error":"x"}"#)).is_none());
}

#[test]
fn jobs_queue_cancel_and_trim_to_the_kept_count() {
    let m = Media::new();
    let a = m.submit(Kind::Image, body(r#"{"prompt":"a"}"#), "qwen".into(), "1x1".into(), 1, 0.0, 2, None);
    assert!(m.busy());
    assert!(m.cancel(&a.id));
    assert_eq!(m.get(&a.id).unwrap().status, "cancelled");
    m.submit(Kind::Image, body(r#"{"prompt":"b"}"#), "qwen".into(), "1x1".into(), 1, 0.0, 2, None);
    // Just finished: a synchronous caller may still be reading it, so it stays.
    assert!(m.get(&a.id).is_some());
    m.update(&a.id, |j| j.completed_at = Some(0));
    m.submit(Kind::Video, body(r#"{"prompt":"c"}"#), "v".into(), "1x1".into(), 1, 1.0, 2, None);
    assert!(m.get(&a.id).is_none(), "a settled finished job made room");
    assert_eq!(m.list().len(), 2);
    assert_eq!(m.wait("missing", Duration::ZERO).map(|j| j.id), None);
}

#[test]
fn incognito_jobs_stay_out_of_lists_and_leave_nothing_behind() {
    let m = Media::new();
    let dir = std::env::temp_dir().join(format!("oaiy-studio-incognito-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::write(dir.join("images").join("a.png"), b"x").unwrap();
    let job = m.submit(Kind::Image, body(r#"{"prompt":"secret"}"#), "qwen".into(), "1x1".into(), 1, 0.0, 10, Some(dir.clone()));
    assert!(job.incognito);
    assert!(m.list().is_empty(), "incognito jobs are not listed");
    assert!(m.get(&job.id).is_some(), "but their owner can poll them by id");
    let private = m.private_activity();
    assert_eq!(private.len(), 1, "the UI still learns that something runs");
    assert!(private.at(0).unwrap().get("prompt").is_none(), "but not what");
    // Cancelled while queued, it never reached the runner that stamps an
    // expiry; the next sweep takes it anyway.
    m.cancel(&job.id);
    assert!(m.get(&job.id).unwrap().expires_at.is_none());
    m.sweep();
    assert!(m.get(&job.id).is_none());
    assert!(!dir.exists(), "its folder is gone");
    // Deleting a running job forgets it once it stops.
    let run = m.submit(Kind::Image, body(r#"{"prompt":"x"}"#), "qwen".into(), "1x1".into(), 1, 0.0, 10, None);
    m.update(&run.id, |j| j.status = "in_progress".into());
    assert!(m.remove(&run.id));
    m.update(&run.id, |j| j.status = "cancelled".into());
    m.sweep();
    assert!(m.get(&run.id).is_none());
}

#[test]
fn a_model_on_gpus_of_its_own_is_paused_for_media_there() {
    let cfg = |models: &str| Json::parse(format!(r#"{{"media":{{"device":1}},"llm":{{"devices":[0],"models":{models}}}}}"#).as_bytes()).unwrap();
    assert!(!pauses_llm(&cfg(r#"[{"name":"a"}]"#)));
    assert!(pauses_llm(&cfg(r#"[{"name":"a"},{"name":"big","devices":[0,1]}]"#)));
    // A disabled one does not count.
    assert!(!pauses_llm(&cfg(r#"[{"name":"big","devices":[0,1],"enabled":false}]"#)));
}

#[test]
fn only_models_on_the_media_gpu_take_turns_with_media() {
    let cfg = |policy: &str| Json::parse(format!(r#"{{"media":{{"device":1,"llm_policy":"{policy}"}},"llm":{{"devices":[0],"default_model":"small",
            "models":[{{"name":"small"}},{{"name":"big","devices":[0,1]}},{{"name":"off","devices":[1],"enabled":false}}]}}}}"#).as_bytes()).unwrap();
    let auto = cfg("auto");
    assert_eq!(model_devices(&auto, "small"), [0]);
    assert_eq!(model_devices(&auto, "big"), [0, 1]);
    assert!(!needs_media_gpu(&auto, Some("small")), "GPU 0 keeps answering");
    assert!(needs_media_gpu(&auto, Some("big")));
    assert!(!needs_media_gpu(&auto, None), "the default model is on GPU 0");
    assert!(!needs_media_gpu(&auto, Some("off")), "a disabled model is not served: the default is");
    assert_eq!(resolve_model(&auto, Some("nope")).as_deref(), Some("small"));
    assert!(needs_media_gpu(&cfg("pause_llm"), Some("small")));
    assert!(!needs_media_gpu(&cfg("coexist"), Some("big")));
    // No LLM GPUs set: oaiy-llm-server's first two.
    let both = Json::parse(br#"{"media":{"device":1},"llm":{"devices":[],"models":[{"name":"a"}]}}"#).unwrap();
    assert!(needs_media_gpu(&both, None));
}

#[test]
fn chat_leases_wait_for_exclusive_media_and_time_out() {
    let m = Media::new();
    {
        let _a = m.chat_lease(true, Duration::ZERO).unwrap();
        assert_eq!(m.broker.lock().unwrap().chats, 1);
    }
    assert_eq!(m.broker.lock().unwrap().chats, 0);
    {
        let _b = m.chat_lease(false, Duration::ZERO).unwrap();
        assert_eq!(m.broker.lock().unwrap().chats, 0, "a chat on another GPU never holds media up");
    }
    m.broker.lock().unwrap().media = true;
    assert!(m.chat_lease(true, Duration::from_millis(20)).is_err());
    assert!(m.chat_lease(false, Duration::ZERO).is_ok(), "coexisting devices never wait");
}

#[test]
fn qwen_image_turbo_takes_its_own_eight_steps_at_cfg_one_and_no_adapter() {
    let mut c = cfg("", "");
    let turbo = body(r#"{"architecture":"qwen-image","base":"base","transformer":"Qwen-Image-2.1-Turbo-AD-Q4_K.gguf","text_encoder":"te.gguf","distilled":true}"#);
    let mut models = c.get("media").and_then(|m| m.get("image")).and_then(|i| i.get("models")).unwrap().clone();
    crate::util::set(&mut models, "turbo", turbo);
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media", "image"]).unwrap(), "models", models);
    config::validate(&c).unwrap();
    let root = Path::new("/install");
    let (r, ..) = image_request(&c, root, root, &body(r#"{"model":"turbo","prompt":"a fox"}"#), false).unwrap();
    assert_eq!(r.get("steps").and_then(Json::as_i64), Some(8));
    assert_eq!(r.get("distilled"), Some(&Json::Bool(true)));
    assert!(r.get("cfg").is_none(), "the worker's own, 1");
    assert_eq!(r.get("adapter"), Some(&Json::Null));
    assert_eq!(r.get("text_encoder").and_then(Json::as_str), Some(root.join("te.gguf").to_string_lossy().as_ref()));
    let err = image_request(&c, root, root, &body(r#"{"model":"turbo","prompt":"a fox","steps":30}"#), false).unwrap_err();
    assert!(err.contains("8 steps"), "{err}");
    // An adapter beside a distilled checkpoint is refused where it is set.
    let image = crate::models::registry::obj_mut(&mut c, &["media", "image", "models", "turbo"]).unwrap();
    crate::util::set(image, "adapter", Json::str("turbo.safetensors"));
    assert!(config::validate(&c).unwrap_err().contains("no turbo adapter"));
}

#[test]
fn webgpu_media_goes_to_the_egpu_where_it_runs_oaiys_engine() {
    let mut c = cfg("", "");
    let llm = crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap();
    crate::util::set(llm, "egpu", body(r#"{"enabled":true,"engine":"webgpu"}"#));
    let qwen = body(r#"{"base":"b","transformer":"t.gguf","steps":8}"#);
    let sdxl = body(r#"{"architecture":"sdxl","checkpoint":"c"}"#);
    assert!(on_card(&c, Kind::Image, &qwen));
    assert!(on_card(&c, Kind::Image, &sdxl), "any picture on WebGPU");
    for kind in [Kind::Video, Kind::Music, Kind::Sound, Kind::Speech, Kind::Model3d, Kind::Picture] {
        assert!(on_card(&c, kind, &body("{}")), "{kind:?}");
    }
    // speech takes the card only where it is lent already or holds no language model; the rest take it
    assert!(takes_card(Kind::Speech, true, true) && takes_card(Kind::Speech, false, false) && !takes_card(Kind::Speech, false, true));
    assert!(takes_card(Kind::Music, false, true) && takes_card(Kind::Image, false, true));
    // (the kept worker takes Qwen Image and MOSS-Image pictures; the others are a worker's of their own)
    assert!(kept_on_card(Kind::Image, &qwen) && !kept_on_card(Kind::Image, &sdxl) && !kept_on_card(Kind::Music, &body("{}")));
    let moss = body(r#"{"architecture":"moss-image","transformer":"t.gguf","distill":"g.safetensors"}"#);
    assert!(kept_on_card(Kind::Image, &moss) && kept_here(Kind::Image, &moss));
    // the keep time: the settings' minutes (0: none), else two minutes
    assert_eq!(keep_for(&c), std::time::Duration::from_secs(120));
    for (minutes, seconds) in [("0", 0.), ("0.5", 30.), ("30", 1800.)] {
        crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "keep_minutes", body(minutes));
        assert_eq!(keep_for(&c), std::time::Duration::from_secs_f64(seconds), "{minutes}");
        config::validate(&c).unwrap();
    }
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "keep_minutes", Json::Null);
    assert_eq!(keep_for(&c), std::time::Duration::from_secs(120), "empty: the default");
    config::validate(&c).unwrap();
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "keep_minutes", body("-1"));
    assert!(config::validate(&c).is_err());
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "keep_minutes", body("2"));
    assert!(!on_card(&c, Kind::Image, &body(r#"{"base":"b","backend":"cpu"}"#)), "not on WebGPU");
    // pictures and the rest each switched off on their own
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap(), "egpu", body(r#"{"enabled":true,"engine":"webgpu","images":false}"#));
    assert!(!on_card(&c, Kind::Image, &qwen) && on_card(&c, Kind::Music, &body("{}")));
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap(), "egpu", body(r#"{"enabled":true,"engine":"webgpu","media":false}"#));
    assert!(on_card(&c, Kind::Image, &qwen) && !on_card(&c, Kind::Music, &body("{}")));
    for egpu in [r#"{"enabled":true,"engine":"tinygrad"}"#, r#"{"enabled":false,"engine":"webgpu"}"#] {
        crate::util::set(crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap(), "egpu", body(egpu));
        assert!(!on_card(&c, Kind::Image, &qwen) && !on_card(&c, Kind::Video, &body("{}")), "{egpu}");
    }
}

/// A pinned language model is never let go for media: the card it holds is not lent (pictures are made on this
/// computer's GPU), and one on this computer's GPU is not stopped (they run beside it). Unpinned, as before.
#[test]
fn a_pinned_language_model_keeps_its_gpu() {
    let mut c = cfg("", "");
    let llm = crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap();
    crate::util::set(llm, "egpu", body(r#"{"enabled":true,"engine":"webgpu"}"#));
    crate::util::set(llm, "models", body(r#"[{"name":"big","path":"big.gguf","egpu":true}]"#));
    crate::util::set(llm, "default_model", Json::str("big"));
    let picture = body(r#"{"base":"b","transformer":"t.gguf"}"#);
    let on = crate::llm::egpu::available();
    assert_eq!(on_card(&c, Kind::Image, &picture), on, "unpinned: the card lent where there is one");
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap(), "pinned", Json::Bool(true));
    assert!(pinned(&c) && !on_card(&c, Kind::Image, &picture), "pinned on the card: not lent for it");
    // and not made here instead, unless the settings say so; a call's speech is made here as ever
    assert!(refused_here(&c, Kind::Image, &picture) && refused_here(&c, Kind::Video, &body("{}")));
    assert!(!refused_here(&c, Kind::Speech, &body("{}")));
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "fallback_here", Json::Bool(true));
    assert!(!refused_here(&c, Kind::Image, &picture), "media.fallback_here: made here");
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "fallback_here", Json::Bool(false));
    assert!(!pauses_llm(&c) && !needs_media_gpu(&c, Some("big")), "pinned: never stopped for media");
    // the pinned model on this computer's GPU: the card may still be lent (the model is not there)
    let llm = crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap();
    crate::util::set(llm, "models", body(r#"[{"name":"big","path":"big.gguf","egpu":true},{"name":"here","path":"here.gguf"}]"#));
    crate::util::set(llm, "default_model", Json::str("here"));
    assert_eq!(on_card(&c, Kind::Image, &picture), on);
    assert!(!refused_here(&c, Kind::Image, &picture), "the card lent: made there");
}

/// A job's error that says it ran out of memory is tried once more; others are not.
#[test]
fn out_of_memory_is_told_apart() {
    for e in ["the GPU is out of memory", "CUDA error: out of memory", "Metal: Insufficient Memory", "weights: no room on the GPU for its 4096 MB", "failed to allocate 2 GiB", "OutOfMemory", "tinygpu: MemoryError: Allocation of 512.00 MB failed on NV. Used: 0 B at crates/wgpu-tinygpu/src/lib.rs:224"] {
        assert!(out_of_memory(e), "{e}");
    }
    for e in ["cancelled", "the model has no tokenizer", "zoom lens not found", "a room with a view"] {
        assert!(!out_of_memory(e), "{e}");
    }
}

/// A worker on the eGPU's card runs every text encoder there, read from its file as it encodes, so the Mac's GPU is left
/// to its language model and the card keeps the pictures' models side by side; the studio's own setting passes on.
#[test]
fn a_card_worker_runs_its_text_encoders_on_the_card_and_keeps_none() {
    let mut command = std::process::Command::new("true");
    text_encoders_beside_card(&mut command);
    let set: std::collections::HashMap<_, _> = command.get_envs().map(|(k, v)| (k.to_os_string(), v.map(|v| v.to_os_string()))).collect();
    for (name, value) in [("OAIY_TEXT_ENCODER_GPU", "card"), ("OAIY_TEXT_ENCODER_KEEP", "0")] {
        let expected = if std::env::var_os(name).is_none() { Some(Some(std::ffi::OsString::from(value))) } else { None };
        assert_eq!(set.get(std::ffi::OsStr::new(name)).cloned(), expected, "{name}");
    }
}

/// Media the card was to make are not made on this computer's GPU when it cannot, unless the settings say so.
#[test]
fn media_meant_for_the_card_fall_back_here_only_when_asked() {
    assert!(!falls_back_here(&Json::Null));
    assert!(!falls_back_here(&body(r#"{"media": {"keep_minutes": 30}}"#)));
    assert!(falls_back_here(&body(r#"{"media": {"fallback_here": true}}"#)));
}

/// A stand-in for the kept picture worker (`oaiy-media --serve`): before each answer a line that is not UTF-8 and more
/// events than a pipe holds, after it a word of its own; `slow` takes 3 s.
#[cfg(unix)]
const FAKE_SERVE_NOISY: &str = r#"#!/usr/bin/env python3
import json, os, sys, time
for line in sys.stdin:
    ask = json.loads(line)
    sys.stderr.buffer.write(b"\xff\xfe not text\n")
    for i in range(4096):
        sys.stderr.write(json.dumps({"note": "x" * 60}) + "\n")
    sys.stderr.flush()
    if ask["prompt"] == "slow":
        time.sleep(3)
    os.makedirs(ask["output_dir"], exist_ok=True)
    path = os.path.join(ask["output_dir"], ask["prompt"] + ".png")
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n")
    print(json.dumps({"data": [{"path": path}], "seconds": 0.1}), flush=True)
    print("said after " + ask["prompt"], file=sys.stderr, flush=True)
"#;

/// The kept picture worker's pipes are read whatever comes (a line that is not UTF-8 stopped the reading, and the
/// worker then waited on a full pipe for ever); what it said after a job's answer is not the next job's (an incognito
/// job's words came into the log under it); and while it makes a picture, the view of what is loaded is answered at
/// once (it waited for the picture).
#[cfg(unix)]
#[test]
fn the_kept_worker_is_heard_whatever_it_says_and_seen_while_it_works() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("oaiy-media-kept-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let worker = dir.join("fake-media");
    std::fs::write(&worker, FAKE_SERVE_NOISY).unwrap();
    std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut c = config::default_json();
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "worker", Json::str(worker.to_string_lossy()));
    let studio = Arc::new(crate::Studio::for_test(&dir, c));
    let runner = Arc::clone(&studio);
    std::thread::spawn(move || {
        let media = Arc::clone(&runner.media);
        media.run(&runner);
    });
    let out = dir.join("out");
    let submit = |prompt: &str, scratch: Option<PathBuf>| studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str(prompt)), ("output_dir", Json::str(out.to_string_lossy()))]), "turbo".into(), "1024x1024".into(), 1, 0.0, 8, scratch);
    let done = |job: &Job| {
        let j = studio.media.wait(&job.id, Duration::from_secs(30)).unwrap();
        assert_eq!(j.status, "completed", "{:?}\n{}", j.error, studio.media.log.tail(20));
    };
    done(&submit("fox", None));
    done(&submit("secret", Some(dir.join("scratch"))));
    // (its last word on its way through the pipe)
    std::thread::sleep(Duration::from_millis(300));
    let slow = submit("slow", None);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while studio.media.get(&slow.id).unwrap().status != "in_progress" {
        assert!(std::time::Instant::now() < deadline, "the slow job never started");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_millis(300));
    let asked = std::time::Instant::now();
    let kept = studio.media.kept_worker().expect("the kept worker, busy");
    let view = crate::resources::snapshot(&studio);
    assert!(asked.elapsed() < Duration::from_secs(1), "the view waited {:?} for the picture", asked.elapsed());
    assert_eq!(kept.models, ["turbo"]);
    let busy: Vec<&str> = view.get("models").and_then(Json::as_array).unwrap().iter().filter(|m| str_or(m, "kind", "") == "image").map(|m| str_or(m, "state", "")).collect();
    assert_eq!(busy, ["in_use"], "{}", view.to_json());
    assert_eq!(studio.media.get(&slow.id).unwrap().status, "in_progress", "the view was answered while it worked");
    done(&slow);
    let log = studio.media.log.tail(400);
    assert!(!log.contains("said after secret"), "the incognito job's last word, logged as the next job's: {log}");
    assert!(log.matches("an image worker kept for").count() == 1, "one worker for all three: {log}");
    studio.media.end_serving(true, "the test is done");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A job cancelled while it waits for the chats on its GPU to finish is cancelled then (it waited out the chats, up to
/// ten minutes, before it was told), and nothing is stopped for it.
#[test]
fn a_job_cancelled_while_it_waits_for_the_chats_ends_then() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-chat-wait-{}", std::process::id()));
    let mut c = config::default_json();
    crate::util::set(crate::models::registry::obj_mut(&mut c, &["media"]).unwrap(), "worker", Json::str("no-such-worker-here"));
    let studio = Arc::new(crate::Studio::for_test(&dir, c));
    let runner = Arc::clone(&studio);
    std::thread::spawn(move || {
        let media = Arc::clone(&runner.media);
        media.run(&runner);
    });
    let lease = studio.media.chat_lease(true, Duration::ZERO).unwrap();
    let job = studio.media.submit(Kind::Image, body(r#"{"prompt":"a","architecture":"sdxl"}"#), "anime".into(), "1x1".into(), 1, 0.0, 8, None);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !studio.media.broker.lock().unwrap().waiting_media {
        assert!(std::time::Instant::now() < deadline, "the job never waited for the chat");
        std::thread::sleep(Duration::from_millis(20));
    }
    let asked = std::time::Instant::now();
    assert!(studio.media.cancel(&job.id));
    let j = studio.media.wait(&job.id, Duration::from_secs(5)).unwrap();
    assert_eq!(j.status, "cancelled", "{:?}", j.error);
    assert!(asked.elapsed() < Duration::from_secs(3), "{:?}", asked.elapsed());
    let b = studio.media.broker.lock().unwrap();
    assert!(!b.media && !b.waiting_media, "the chats are not held back for it");
    drop(b);
    assert!(!studio.llm.paused());
    drop(lease);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A studio in `dir` whose engines are names no program has, so that nothing real is started: the media worker a bare
/// name found nowhere, the language model's server a path to nothing (a bare name could be found on the PATH), and no
/// GPU asked about for its memory (`llm.webgpu_gb`). `with` sets the rest.
fn quiet_studio(dir: &Path, with: impl FnOnce(&mut Json)) -> Arc<crate::Studio> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut c = config::default_json();
    let media = crate::models::registry::obj_mut(&mut c, &["media"]).unwrap();
    crate::util::set(media, "worker", Json::str("no-such-worker-here"));
    crate::util::set(media, "output_dir", Json::str(dir.join("out").to_string_lossy()));
    let llm = crate::models::registry::obj_mut(&mut c, &["llm"]).unwrap();
    for key in ["server", "server_webgpu"] {
        crate::util::set(llm, key, Json::str(dir.join("no-such-llm-server").to_string_lossy()));
    }
    crate::util::set(llm, "webgpu_gb", Json::Int(8));
    with(&mut c);
    config::validate(&c).unwrap();
    Arc::new(crate::Studio::for_test(dir, c))
}

/// `c` with MOSS-Image (`moss`) and FLUX 3 Klein (`klein`) as its picture models, the ones `pins` names pinned.
fn with_pins(c: &mut Json, pins: &[&str]) {
    let models = body(r#"{
        "moss": {"architecture": "moss-image", "transformer": "moss/transformer", "text_encoder": "moss/text_encoder", "vae": "moss/vae/diffusion_pytorch_model.safetensors", "tokenizer": "moss/tokenizer/tokenizer.json"},
        "klein": {"architecture": "flux3-klein", "transformer": "flux3/model.safetensors", "text_encoder": "flux3/text_encoder", "vae": "flux3/ae.safetensors"}}"#);
    crate::util::set(crate::models::registry::obj_mut(c, &["media", "image"]).unwrap(), "models", models);
    for model in pins {
        *c = pins::with(c, model, true);
    }
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "waited too long for {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A stand-in for the picture worker kept on this computer's GPU, keeping `models` (family, model): a harmless program
/// that waits for its standard input to end (`findstr`, `cat`), so it is alive, with its answers and events what the
/// test sends on the sender it is given back.
fn stand_in(studio: &crate::Studio, models: &[(&str, &str)]) -> std::sync::mpsc::Sender<Said> {
    let mut command = if cfg!(windows) {
        let mut c = std::process::Command::new("findstr");
        c.arg("x");
        c
    } else {
        std::process::Command::new("cat")
    };
    let mut child = command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let stdin = child.stdin.take().unwrap();
    let (tx, said) = std::sync::mpsc::channel();
    let program = config::program(&studio.root, str_or(studio.config().get("media").unwrap(), "worker", ""));
    *studio.media.serving.lock().unwrap() = Some(Serving {
        child,
        stdin,
        said: Some(said),
        busy: false,
        key: format!("{}|local", program.display()),
        local: true,
        idle_since: std::time::Instant::now(),
        models: models.iter().map(|(f, m)| (f.to_string(), m.to_string())).collect(),
        device: "gpu0".into(),
    });
    tx
}

/// The stand-in kept now made to end, as a worker that crashes, and seen gone.
fn crash(studio: &crate::Studio) {
    let mut slot = studio.media.serving.lock().unwrap();
    let s = slot.as_mut().expect("a kept worker");
    s.child.kill().unwrap();
    let _ = s.child.wait();
}

/// A default language model chosen while media holds the GPU it would load on, or while media paused the language
/// model, is not loaded beside the job (Flash-Next, on GPUs 0 and 1, was loaded beside a clip being made on GPU 1): it
/// is left for media's end, whose runner then loads it with the settings as they are. One on another GPU than the
/// job's is loaded at once; and the restart a change of settings makes of a running one waits as the first does.
#[test]
fn a_default_chosen_while_media_holds_its_gpu_is_loaded_once_media_is_done() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-place-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| {
        crate::util::set(crate::models::registry::obj_mut(c, &["media"]).unwrap(), "device", Json::Int(1));
        let llm = crate::models::registry::obj_mut(c, &["llm"]).unwrap();
        crate::util::set(llm, "devices", body("[0]"));
        crate::util::set(llm, "models", body(r#"[{"name": "small", "path": "small.gguf"}, {"name": "big", "path": "big.gguf", "devices": [0, 1]}]"#));
        crate::util::set(llm, "default_model", Json::str("small"));
    });
    let choose = |name: &str| {
        let mut next = studio.config();
        crate::util::set(crate::models::registry::obj_mut(&mut next, &["llm"]).unwrap(), "default_model", Json::str(name));
        studio.set_config(next).unwrap();
    };
    let said = |line: &str| studio.log.tail(100).matches(line).count();
    // (each start of the server is said as it is tried: the one named is a path to nothing, so each fails)
    let starts = || studio.llm.log.tail(200).matches("studio: starting").count();
    let waits = "big loads on this computer once the media jobs on its GPU are done";
    // Media paused it (a job on its GPU): another default waits for media's end.
    studio.llm.set_paused(true);
    choose("big");
    until("big to wait for media", || said(waits) == 1);
    assert_eq!((starts(), studio.llm.paused()), (0, true));
    // A job holds GPU 1: a model on GPU 0 alone is loaded beside it at once.
    studio.llm.set_paused(false);
    studio.media.broker.lock().unwrap().media = true;
    choose("small");
    until("small to be started", || said("small did not start loading on this computer") == 1);
    assert_eq!((starts(), studio.llm.paused()), (1, false), "{}", studio.log.tail(20));
    // ...and with it running, one on GPUs 0 and 1 is not restarted beside the job, by the change of settings or after.
    studio.llm.adopt("127.0.0.1:1", "k");
    choose("big");
    until("big to wait for media again", || said(waits) == 2);
    assert!(said("the LLM restarts once the media jobs on its GPU are done") == 1, "{}", studio.log.tail(20));
    assert_eq!((starts(), studio.llm.paused(), studio.llm.state()), (1, true, crate::llm::State::Stopped));
    // The job ends: the runner brings it back, with the settings as they are, big first.
    studio.media.broker.lock().unwrap().media = false;
    let runner = Arc::clone(&studio);
    std::thread::spawn(move || {
        let media = Arc::clone(&runner.media);
        media.run(&runner);
    });
    until("the runner to start it", || starts() == 2);
    let last = studio.llm.log.tail(200).lines().rfind(|l| l.contains("studio: starting")).unwrap_or_default().to_string();
    assert!(last.contains("--name big"), "{last}");
    assert!(!studio.llm.paused());
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// The language model a media job stopped is the one that comes back, not the default one (the model that answers the
/// phone was gone after a picture, and the chat's in its place), unless another default was chosen meanwhile.
#[test]
fn the_language_model_media_stopped_is_the_one_that_comes_back() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-back-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| {
        let llm = crate::models::registry::obj_mut(c, &["llm"]).unwrap();
        crate::util::set(llm, "models", body(r#"[{"name": "chat", "path": "chat.gguf"}, {"name": "phone", "path": "phone.gguf"}, {"name": "other", "path": "other.gguf"}]"#));
        crate::util::set(llm, "default_model", Json::str("chat"));
    });
    // (each start is said as it is tried, the model it loads named first: the paths are to nothing, so each fails)
    let first = || {
        let log = studio.llm.log.tail(200);
        let last = log.lines().rfind(|l| l.contains("studio: starting")).unwrap_or_default();
        last.split("--name ").nth(1).and_then(|l| l.split(' ').next()).unwrap_or_default().to_string()
    };
    let stopped_with = |held: &str| {
        studio.llm.adopt_serving("127.0.0.1:1", "k", &["chat", "phone", "other"]);
        studio.llm.set_resident(held.to_string());
        assert_eq!(studio.llm.resident().as_deref(), Some(held));
        studio.llm.pause_for_media();
        assert_eq!((studio.llm.paused(), studio.llm.resident()), (true, None));
    };
    stopped_with("phone");
    studio.media.resume_llm(&studio);
    assert_eq!((first().as_str(), studio.llm.paused()), ("phone", false));
    // It is kept for that once: a start after it is the default's again.
    let _ = studio.llm.start(&studio.config(), &studio.root);
    assert_eq!(first(), "chat");
    // Another default chosen while media has the GPU is what loads.
    stopped_with("phone");
    let mut next = studio.config();
    crate::util::set(crate::models::registry::obj_mut(&mut next, &["llm"]).unwrap(), "default_model", Json::str("other"));
    studio.set_config(next).unwrap();
    until("the choice to be taken", || studio.log.tail(100).contains("other loads on this computer once the media jobs on its GPU are done"));
    studio.media.resume_llm(&studio);
    assert_eq!(first(), "other");
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two language models on this computer, `chat` the default and `phone`, which answers the calls.
fn chat_and_phone(c: &mut Json) {
    let llm = crate::models::registry::obj_mut(c, &["llm"]).unwrap();
    crate::util::set(llm, "models", body(r#"[{"name": "chat", "path": "chat.gguf"}, {"name": "phone", "path": "phone.gguf"}]"#));
    crate::util::set(llm, "default_model", Json::str("chat"));
}

/// A stand-in for the language model's server, `phone` loaded in it as a call has it.
fn phone_loaded(studio: &crate::Studio) {
    studio.llm.adopt_serving("127.0.0.1:1", "k", &["chat", "phone"]);
    studio.llm.set_resident("phone".into());
}

/// The models the server was started with so far, the one each loaded first. (Each start is said as it is tried: the
/// server's path is to nothing, so each fails.)
fn loaded_first(studio: &crate::Studio) -> Vec<String> {
    let log = studio.llm.log.tail(200);
    log.lines().filter(|l| l.contains("studio: starting")).map(|l| l.split("--name ").nth(1).and_then(|l| l.split(' ').next()).unwrap_or_default().to_string()).collect()
}

/// The settings saved with `edit` made to the language model's.
fn save_llm(studio: &crate::Studio, edit: impl FnOnce(&mut Json)) {
    let mut next = studio.config();
    edit(crate::models::registry::obj_mut(&mut next, &["llm"]).unwrap());
    studio.set_config(next).unwrap();
}

/// What the control page's server answers.
fn page(studio: &Arc<crate::Studio>, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, Json) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let served = Arc::clone(studio);
    std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        oaiy_engine::http::serve(stream, |req, w| crate::admin::handle(&served, req, w));
    });
    let mut all = vec![("Content-Type", "application/json")];
    all.extend(headers);
    let reply = oaiy_engine::http::fetch(&addr, method, path, &all, body.as_bytes(), Duration::from_secs(30)).unwrap();
    (reply.status, Json::parse(&reply.body(8 << 20).unwrap()).unwrap_or(Json::Null))
}

/// Settings changed while the language model answers (a model added to the list, as a call was on) stopped its server
/// under the reply, and the default model was loaded after it, not the one in use. They wait for the reply, and the
/// model in use is started again with them.
#[test]
fn a_change_of_settings_waits_for_the_reply_and_keeps_the_model_in_use() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-change-{}", std::process::id()));
    let studio = quiet_studio(&dir, chat_and_phone);
    let waits = || studio.llm.status().get("restart_waits").and_then(Json::as_bool).unwrap();
    phone_loaded(&studio);
    let call = studio.llm.hold();
    let three = r#"[{"name": "chat", "path": "chat.gguf"}, {"name": "phone", "path": "phone.gguf"}, {"name": "new", "path": "new.gguf"}]"#;
    save_llm(&studio, |llm| crate::util::set(llm, "models", body(three)));
    save_llm(&studio, |llm| crate::util::set(llm, "ctx", Json::Int(8192)));
    studio.look_after_the_model();
    assert_eq!((studio.llm.state(), studio.llm.resident().as_deref(), waits()), (crate::llm::State::Ready, Some("phone"), true), "{}", studio.log.tail(20));
    assert_eq!(studio.log.tail(50).matches("starts again with them once it is done").count(), 1, "{}", studio.log.tail(20));
    // (a model the running server does not have is not loaded by it meanwhile, and the request is told why)
    let told = studio.llm.ensure_ready(&studio.config(), &studio.root, Some("new"), Duration::from_secs(5)).err().unwrap();
    assert!(told.contains("starts again with the changed settings"), "{told}");
    // The call ends: started again with both changes, its model first.
    drop(call);
    until("the changes to be taken", || {
        studio.look_after_the_model();
        !loaded_first(&studio).is_empty()
    });
    assert_eq!(loaded_first(&studio), ["phone"]);
    let started = studio.llm.log.tail(200);
    assert!(started.contains("--also new=") && started.contains("--ctx 8192") && !waits(), "{started}");

    // Settings put back before the reply ended change nothing.
    phone_loaded(&studio);
    let call = studio.llm.hold();
    save_llm(&studio, |llm| crate::util::set(llm, "ctx", Json::Int(4096)));
    save_llm(&studio, |llm| crate::util::set(llm, "ctx", Json::Int(8192)));
    assert!(!waits());
    // Another default is what loads, and the phone's model in use is not kept for it.
    save_llm(&studio, |llm| crate::util::set(llm, "default_model", Json::str("new")));
    assert!(waits() && studio.llm.resident().as_deref() == Some("phone"));
    drop(call);
    until("the default to be loaded", || {
        studio.look_after_the_model();
        loaded_first(&studio).len() > 1
    });
    assert_eq!(loaded_first(&studio)[1], "new");

    // With nobody answered it is taken at once, and a model that is gone gives way to the default.
    studio.llm.adopt_serving("127.0.0.1:1", "k", &["chat", "phone", "new"]);
    studio.llm.set_resident("phone".into());
    let before = loaded_first(&studio).len();
    save_llm(&studio, |llm| crate::util::set(llm, "models", body(r#"[{"name": "chat", "path": "chat.gguf"}, {"name": "new", "path": "new.gguf"}]"#)));
    assert_eq!(loaded_first(&studio)[before..], ["new"]);

    // Stop by hand does not wait.
    phone_loaded(&studio);
    let call = studio.llm.hold();
    save_llm(&studio, |llm| crate::util::set(llm, "ctx", Json::Int(4096)));
    assert!(waits());
    assert_eq!(page(&studio, "POST", "/api/llm/stop", &[], "").0, 200);
    assert!(studio.llm.state() == crate::llm::State::Stopped && !waits());
    drop(call);
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Start pressed while a media job has the GPU loaded the language model beside it. It starts once the job is done,
/// the model the job stopped as it was, also where the settings have media bring nothing back; and a Stop meanwhile is
/// not undone by the job's end.
#[test]
fn start_and_stop_during_a_media_job_are_for_after_it() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-start-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| {
        chat_and_phone(c);
        crate::util::set(crate::models::registry::obj_mut(c, &["media"]).unwrap(), "llm_policy", Json::str("pause_llm"));
    });
    let job = |on: bool| studio.media.broker.lock().unwrap().media = on;
    let press = |button: &str| {
        let (status, said) = page(&studio, "POST", &format!("/api/llm/{button}"), &[], "");
        (status, said.get("paused_for_media").and_then(Json::as_bool))
    };
    for button in ["start", "restart"] {
        phone_loaded(&studio);
        studio.llm.pause_for_media();
        job(true);
        let before = loaded_first(&studio).len();
        assert_eq!(press(button), (200, Some(true)));
        assert_eq!(loaded_first(&studio).len(), before, "{button} loaded it beside the job");
        job(false);
        studio.media.resume_llm(&studio);
        assert_eq!(loaded_first(&studio)[before..], ["phone"], "{button}");
    }
    // Nothing was paused (it was not running), and media is not to bring anything back of its own.
    let mut next = studio.config();
    crate::util::set(crate::models::registry::obj_mut(&mut next, &["media"]).unwrap(), "resume_llm", Json::Bool(false));
    studio.set_config(next).unwrap();
    studio.llm.stop_by_hand();
    job(true);
    assert_eq!(press("start"), (200, Some(true)));
    job(false);
    studio.media.resume_llm(&studio);
    assert_eq!(loaded_first(&studio)[2..], ["chat"]);

    // Stopped during the job: the runner leaves it so.
    phone_loaded(&studio);
    studio.llm.pause_for_media();
    assert_eq!(press("stop"), (200, Some(false)));
    phone_loaded(&studio);
    studio.llm.pause_for_media();
    assert_eq!(page(&studio, "POST", "/api/resources/release", &[], r#"{"what": "language"}"#).0, 200);
    let runner = Arc::clone(&studio);
    std::thread::spawn(move || Arc::clone(&runner.media).run(&runner));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(loaded_first(&studio).len(), 3, "it stays stopped");
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A media job's wait for the chats on its GPU has a limit, for a reply whose reader has gone; it held for a live call
/// too, whose model was stopped ten minutes into it. A call is waited for until it ends, the job saying so, other chats
/// going on meanwhile; and the job can be cancelled as it waits.
#[test]
fn a_media_job_waits_for_a_live_call_with_no_limit() {
    let media = Arc::new(Media::new());
    let picture = || media.submit(Kind::Image, body(r#"{"prompt":"a","architecture":"sdxl"}"#), "anime".into(), "1x1".into(), 1, 0.0, 8, None);
    let limit = Duration::from_millis(100);
    let take = |job: &Job| {
        let (media, job) = (Arc::clone(&media), job.clone());
        std::thread::spawn(move || media.take_gpu(&job, limit))
    };
    let stage = |job: &Job| media.get(&job.id).map(|j| j.stage).unwrap_or_default();
    let free = || media.broker.lock().unwrap().media = false;

    let call = media.chat_lease(true, Duration::ZERO).unwrap().conversation();
    let job = picture();
    let waiting = take(&job);
    until("the job to say what it waits for", || stage(&job) == WAITS_FOR_A_CALL);
    std::thread::sleep(limit * 5);
    assert!(!waiting.is_finished() && !media.broker.lock().unwrap().media, "the call is not cut");
    // (a chat on the GPU meanwhile is not held back for the rest of the call; it has its limit once the call is over)
    let chat = media.chat_lease(true, Duration::ZERO).unwrap();
    drop(call);
    until("the job to wait for the chat", || stage(&job) == WAITS_FOR_A_REPLY || waiting.is_finished());
    assert!(waiting.join().unwrap().is_ok() && media.broker.lock().unwrap().media);
    assert!(media.log.tail(10).contains("starting the media job anyway") && stage(&job) == "starting");
    drop(chat);
    free();

    // It ends with the call, and a cancel is heard during one.
    let call = media.chat_lease(true, Duration::ZERO).unwrap().conversation();
    let (ends, cancelled) = (take(&picture()), picture());
    let waiting = take(&cancelled);
    assert!(media.cancel(&cancelled.id));
    assert_eq!(waiting.join().unwrap().unwrap_err(), "cancelled");
    assert!(!ends.is_finished());
    drop(call);
    assert!(ends.join().unwrap().is_ok());
    free();
    assert!(media.chat_lease(true, Duration::ZERO).is_ok());
}

/// A plugin that has the language model stopped for its GPU (`pause_llm`), by a lease or by a chat with its own model:
/// nothing brought the model back. It comes back as it was once the plugin has done, and not before; not one stopped by
/// hand meanwhile.
#[test]
fn the_language_model_stopped_for_a_plugin_comes_back_after_it() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-plugin-{}", std::process::id()));
    let studio = quiet_studio(&dir, chat_and_phone);
    studio.provide_plugins(vec![crate::plugins::ExternalPlugin {
        id: "avatar".into(),
        name: "Avatar".into(),
        version: "1.0.0".into(),
        dir: PathBuf::from("."),
        addr: "127.0.0.1:1".into(),
        http_token: "tok".into(),
        capabilities: vec!["oaiy.gpu.lease".into()],
        routes: Vec::new(),
        inference: None,
        initial_models: Vec::new(),
    }]);
    let ask = |what: &str| {
        let (status, said) = page(&studio, "POST", &format!("/api/plugins/gpu/{what}"), &[("X-OAIY-Broker-Token", "tok")], r#"{"plugin_id": "avatar", "device": "gpu0", "vram_gb": 4.0, "device_policy": "pause_llm"}"#);
        assert_eq!(status, 200, "{}", said.to_json());
    };
    let paused_for = || studio.llm.status().get("paused_for").and_then(Json::as_str).map(str::to_owned);
    phone_loaded(&studio);
    ask("acquire");
    assert_eq!((studio.llm.state(), paused_for().as_deref()), (crate::llm::State::Stopped, Some("avatar")));
    // (the field the desktop reads is media's: a chat is not refused for a plugin)
    assert_eq!(studio.llm.status().get("paused_for_media"), Some(&Json::Bool(false)));
    studio.look_after_the_model();
    assert!(loaded_first(&studio).is_empty(), "not beside the plugin");
    ask("release");
    studio.look_after_the_model();
    assert_eq!((loaded_first(&studio).as_slice(), paused_for()), (&["phone".to_string()][..], None));

    // A chat with the plugin's model: the plugin keeps it for the next for a while (`media.keep_minutes`).
    phone_loaded(&studio);
    let chat = studio.plugins.work("avatar");
    studio.llm.pause_for_plugin("avatar");
    studio.look_after_the_model();
    drop(chat);
    studio.look_after_the_model();
    assert_eq!(loaded_first(&studio).len(), 1, "its next message would stop it again");
    let mut next = studio.config();
    crate::util::set(crate::models::registry::obj_mut(&mut next, &["media"]).unwrap(), "keep_minutes", Json::Int(0));
    studio.set_config(next).unwrap();
    studio.look_after_the_model();
    assert_eq!(loaded_first(&studio)[1..], ["phone"]);

    // Stopped by hand, it is not brought back.
    phone_loaded(&studio);
    ask("acquire");
    assert_eq!(page(&studio, "POST", "/api/llm/stop", &[], "").0, 200);
    ask("release");
    studio.look_after_the_model();
    assert_eq!(loaded_first(&studio).len(), 2);
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// The studio's stop is for good: every job is cancelled, an incognito one too (a pin's loading is one); the runner
/// ends without bringing back the language model a job paused, and the pins' keeper with it; a pin is not loaded, a
/// job that comes after is cancelled as it comes, and nothing starts the language model's server again.
#[test]
fn after_the_studio_stops_nothing_is_started_again() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-stopped-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| with_pins(c, &["moss"]));
    let runner = {
        let studio = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&studio.media);
            media.run(&studio);
        })
    };
    let keeper = {
        let studio = Arc::clone(&studio);
        std::thread::spawn(move || pins::keep(studio))
    };
    // A job held up by a chat on its GPU, an incognito one queued behind it, and the language model paused by media.
    let lease = studio.media.chat_lease(true, Duration::ZERO).unwrap();
    let job = studio.media.submit(Kind::Image, body(r#"{"prompt":"a","architecture":"sdxl"}"#), "anime".into(), "1x1".into(), 1, 0.0, 8, None);
    until("the job to wait for the chat", || studio.media.broker.lock().unwrap().waiting_media);
    let private = studio.media.submit(Kind::Image, body(r#"{"prompt":"b","architecture":"sdxl"}"#), "anime".into(), "1x1".into(), 1, 0.0, 8, Some(dir.join("scratch")));
    studio.llm.set_paused(true);
    studio.shutdown();
    assert_eq!(studio.media.get(&job.id).map(|j| j.status), Some("cancelled".to_string()));
    // (an incognito job cancelled is forgotten at the runner's next sweep, as it leaves nothing behind)
    let private = studio.media.get(&private.id);
    assert!(private.as_ref().is_none_or(|j| j.status == "cancelled"), "{:?}", private.map(|j| j.status));
    until("the runner and the pins' keeper to end", || runner.is_finished() && keeper.is_finished());
    assert!(!studio.media.log.tail(200).contains("restarting the LLM after media jobs"), "{}", studio.media.log.tail(20));
    let start = studio.llm.start(&studio.config(), &studio.root);
    assert!(start.as_ref().is_err_and(|e| e.contains("stopping")), "{start:?}");
    assert_eq!(studio.llm.log.tail(200).matches("studio: starting").count(), 0, "the server was never started");
    // A pin is not loaded, and a job that comes is cancelled as it comes.
    pins::tend(&studio);
    assert!(studio.media.pin_states().is_empty() && studio.media.queued() == 0);
    let late = studio.media.submit(Kind::Image, body(r#"{"prompt":"c"}"#), "moss".into(), "1x1".into(), 1, 0.0, 8, None);
    assert_eq!(studio.media.get(&late.id).map(|j| j.status), Some("cancelled".to_string()));
    // (asked again, as the tray asks as the session ends and then as it quits: nothing more)
    studio.shutdown();
    drop(lease);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An error answered by the kept picture worker: the worker lets go of every model it kept (`oaiy-media --serve`), so
/// none is said to be kept here. Only the failed job's, and only where it was loading it, was forgotten before: the
/// others were shown loaded, and a job was refused for a pin the worker no longer held.
#[test]
fn a_picture_that_fails_leaves_the_kept_worker_keeping_nothing() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-kept-error-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| with_pins(c, &["klein"]));
    let answers = stand_in(&studio, &[("moss-image", "moss"), ("flux3-klein", "klein")]);
    assert_eq!(studio.media.holds_pinned(&studio.config()).as_deref(), Some("klein"));
    let job = studio.media.submit(Kind::Image, body(r#"{"prompt":"a fox","architecture":"moss-image"}"#), "moss".into(), "1x1".into(), 1, 0.0, 8, None);
    let made = {
        let (studio, job) = (Arc::clone(&studio), job.clone());
        std::thread::spawn(move || studio.media.serve_job(&studio, &studio.config(), &job, None))
    };
    // (answered once its request is sent: what the worker said before it is let go unread)
    until("the request to be sent", || studio.media.serving.lock().unwrap().as_ref().is_some_and(|s| s.busy));
    answers.send(Said::Answer(r#"{"error":"the stand-in could not make it"}"#.into())).unwrap();
    assert_eq!(made.join().unwrap().unwrap_err(), "the stand-in could not make it");
    let kept = studio.media.kept_worker().expect("the worker is kept: it answered");
    assert!(kept.models.is_empty(), "{:?}", kept.models);
    assert_eq!(studio.media.holds_pinned(&studio.config()), None, "no job is refused for a pin it let go");
    studio.media.end_serving(true, "the test is done");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The pins' keeper forgets a kept worker that ended by itself as it waited, and only such a one: not one alive, nor
/// one doing a job (the job's to see end), each looked at and taken under the one lock.
#[test]
fn only_a_kept_worker_that_ended_as_it_waited_is_forgotten() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-reap-{}", std::process::id()));
    let studio = quiet_studio(&dir, |_| {});
    let _answers = stand_in(&studio, &[("moss-image", "moss")]);
    studio.media.reap_ended();
    assert!(studio.media.kept_worker().is_some(), "alive: kept");
    studio.media.serving.lock().unwrap().as_mut().unwrap().busy = true;
    crash(&studio);
    studio.media.reap_ended();
    assert!(studio.media.kept_worker().is_some(), "doing a job: the job's to see");
    studio.media.serving.lock().unwrap().as_mut().unwrap().busy = false;
    studio.media.reap_ended();
    assert!(studio.media.kept_worker().is_none(), "ended as it waited: forgotten");
    assert!(studio.media.log.tail(20).contains("had ended by itself"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// What loads a pin again by itself is bounded: a worker that ended by itself as it waited has what it kept loaded
/// again once, not twice; a pin whose loading fails is tried [`pins::TRIES`] times in a row; then each is held, shown
/// failed with why, until a person pins it again.
#[test]
fn a_pin_is_loaded_again_by_itself_only_so_often() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-pin-again-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| with_pins(c, &["moss"]));
    let state = || studio.media.pin_states().get("moss").cloned();
    let warming = || match state() {
        Some(pins::State::Warming(job, _)) => job,
        other => panic!("not loading: {other:?}\n{}", studio.media.log.tail(20)),
    };
    let _first = stand_in(&studio, &[("moss-image", "moss")]);
    pins::tend(&studio);
    assert_eq!(state(), Some(pins::State::Ready));
    // It crashes as it waits: loaded again, once.
    crash(&studio);
    pins::tend(&studio);
    let job = warming();
    assert_eq!(studio.media.queued(), 1);
    let _second = stand_in(&studio, &[("moss-image", "moss")]);
    studio.media.update(&job, |j| j.status = "completed".into());
    pins::tend(&studio);
    assert_eq!(state(), Some(pins::State::Ready));
    // Again: held, nothing loaded, and said.
    crash(&studio);
    pins::tend(&studio);
    pins::tend(&studio);
    assert!(matches!(state(), Some(pins::State::Held(ref why)) if why == pins::WORKER_ENDED), "{:?}", state());
    assert_eq!(studio.media.queued(), 0);
    let shown = pins::snapshot(&studio.config(), &studio.media);
    let row = shown.at(0).unwrap();
    assert_eq!((str_or(row, "state", ""), str_or(row, "error", "").contains("ended by itself")), ("failed", true), "{}", shown.to_json());
    // A person pins it again: loaded.
    studio.media.pins_asked("moss", true);
    pins::tend(&studio);
    let job = warming();
    // Its loading fails: tried again after a while, up to TRIES loads in all, then held.
    studio.media.cancel(&job);
    pins::tend(&studio);
    assert!(matches!(state(), Some(pins::State::Failed(_, _, 1))), "{:?}", state());
    pins::tend(&studio);
    assert_eq!(studio.media.queued(), 0, "not tried again at once");
    let Some(long_ago) = std::time::Instant::now().checked_sub(pins::RETRY + Duration::from_secs(1)) else { return };
    studio.media.pin_states().insert("moss".into(), pins::State::Failed("no room".into(), long_ago, pins::TRIES - 1));
    pins::tend(&studio);
    let job = warming();
    assert!(matches!(state(), Some(pins::State::Warming(_, n)) if n == pins::TRIES - 1));
    studio.media.cancel(&job);
    pins::tend(&studio);
    let Some(pins::State::Failed(e, _, n)) = state() else { panic!("{:?}", state()) };
    assert_eq!(n, pins::TRIES);
    studio.media.pin_states().insert("moss".into(), pins::State::Failed(e, long_ago, n));
    pins::tend(&studio);
    assert!(matches!(state(), Some(pins::State::Held(ref why)) if why.contains("3 times in a row")), "{:?}", state());
    assert_eq!(studio.media.queued(), 0);
    studio.media.pins_asked("moss", true);
    pins::tend(&studio);
    warming();
    studio.media.end_serving(true, "the test is done");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A GPU fault in a picture of the kept worker's: no pin is loaded again by itself (the warm job queued during the
/// runner's pause after the fault loaded the model on the card that had just reset), until a person pins it again.
#[test]
fn a_gpu_fault_holds_the_pins_until_a_person_pins_again() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-pin-fault-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| with_pins(c, &["moss"]));
    let answers = stand_in(&studio, &[("moss-image", "moss")]);
    let runner = {
        let studio = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&studio.media);
            media.run(&studio);
        })
    };
    let state = || studio.media.pin_states().get("moss").cloned();
    pins::tend(&studio);
    assert_eq!(state(), Some(pins::State::Ready));
    let job = studio.media.submit(Kind::Image, body(r#"{"prompt":"a fox","architecture":"moss-image"}"#), "moss".into(), "1x1".into(), 1, 0.0, 8, None);
    until("the picture's request to be sent", || studio.media.serving.lock().unwrap().as_ref().is_some_and(|s| s.busy));
    answers.send(Said::Answer(r#"{"error":"wgpu error: Validation Error: Parent device is lost"}"#.into())).unwrap();
    until("the picture to fail", || studio.media.get(&job.id).is_some_and(|j| j.status == "failed"));
    assert!(studio.media.kept_worker().is_none(), "a worker whose device was lost is let go");
    pins::tend(&studio);
    pins::tend(&studio);
    assert!(matches!(state(), Some(pins::State::Held(ref why)) if why.contains("GPU fault")), "{:?}", state());
    assert_eq!(studio.media.queued(), 0, "nothing queued for the card that faulted");
    // A person pins it again: its loading is queued (and run once the runner's pause ends).
    studio.media.pins_asked("moss", true);
    pins::tend(&studio);
    assert!(matches!(state(), Some(pins::State::Warming(..))), "{:?}", state());
    // (the studio stopped: the runner leaves its pause, and ends)
    studio.shutdown();
    until("the runner to end", || runner.is_finished());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A release lets the card go after a video, music or a sound effect as after a picture: `!releasing` was read with the
/// kept worker's wait alone, so a job of a worker of its own on the card kept it for the keep time all the same.
#[test]
fn a_release_lets_the_card_go_after_any_job_on_it() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-release-{}", std::process::id()));
    let studio = quiet_studio(&dir, |_| {});
    let keep = Duration::from_secs(600);
    assert!(!studio.media.lingers(keep), "nothing has used the card");
    *studio.media.card_used.lock().unwrap() = Some(std::time::Instant::now());
    assert!(studio.media.lingers(keep), "a clip just made on the card keeps it for the next");
    studio.media.release_now();
    assert!(!studio.media.lingers(keep), "a release lets it go");
    // A kept picture worker likewise.
    let _said = stand_in(&studio, &[("moss-image", "moss")]);
    assert!(!studio.media.lingers(keep));
    studio.media.releasing.store(false, Ordering::Relaxed);
    assert!(studio.media.lingers(keep));
    studio.media.end_serving(true, "the test is done");
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

/// This computer's language model, paused by a job here, comes back while the card stays lent (a clip just made there,
/// or a pinned picture model's worker keeping it): the runner's lent branch went on waiting, and the model came back
/// only once the card was given back, or never while a pin kept it.
#[test]
fn a_language_model_media_paused_comes_back_while_the_card_is_lent() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-lent-resume-{}", std::process::id()));
    let studio = quiet_studio(&dir, |_| {});
    studio.egpu.lent_for_test();
    *studio.media.card_used.lock().unwrap() = Some(std::time::Instant::now());
    studio.llm.set_paused(true);
    let runner = {
        let studio = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&studio.media);
            media.run(&studio);
        })
    };
    until("the paused language model to be brought back", || !studio.llm.paused());
    assert!(studio.media.log.tail(50).contains("restarting the LLM after media jobs"), "{}", studio.media.log.tail(20));
    assert!(studio.egpu.is_lent(), "the card is kept for its keep time as before");
    studio.shutdown();
    until("the runner to end", || runner.is_finished());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn local_kept_worker_lingers_when_resident_llm_uses_another_gpu_despite_unloaded_multigpu_models() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-dual-gpu-linger-{}", std::process::id()));
    let studio = quiet_studio(&dir, |c| {
        let llm = crate::models::registry::obj_mut(c, &["llm"]).unwrap();
        crate::util::set(llm, "devices", Json::Arr(vec![Json::Int(0)]));
        crate::util::set(llm, "default_model", Json::str("qwen4"));
        crate::util::set(
            llm,
            "models",
            Json::Arr(vec![
                Json::obj([("name", Json::str("qwen4")), ("path", Json::str("q.gguf")), ("devices", Json::Arr(vec![Json::Int(0)]))]),
                Json::obj([("name", Json::str("big")), ("path", Json::str("b.gguf")), ("devices", Json::Arr(vec![Json::Int(0), Json::Int(1)]))]),
            ]),
        );
        let media = crate::models::registry::obj_mut(c, &["media"]).unwrap();
        crate::util::set(media, "device", Json::Int(1));
        crate::util::set(media, "llm_policy", Json::str("auto"));
    });
    assert!(pauses_llm(&studio.config()), "config includes an unloaded [0,1] model");
    let _said = stand_in(&studio, &[("ming-image", "ming")]);
    studio.media.serving.lock().unwrap().as_mut().unwrap().local = true;
    let keep = Duration::from_secs(300);

    // Resident model qwen4 is GPU-0-only -> warm Ming worker on GPU 1 must stay loaded!
    studio.llm.set_resident("qwen4".into());
    assert!(studio.media.lingers_here(&studio, keep));

    // Explicit release drops it immediately.
    studio.media.release_now();
    assert!(!studio.media.lingers_here(&studio, keep));
    studio.media.releasing.store(false, Ordering::Relaxed);

    // Paused LLM (e.g. pause_llm / shared GPU) stops lingering once queue empties so LLM resumes.
    studio.llm.set_paused(true);
    assert!(!studio.media.lingers_here(&studio, keep));
    studio.llm.set_paused(false);

    studio.media.end_serving(true, "the test is done");
    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn let_go_local_respects_busy_and_submit_with_release_is_atomic() {
    let dir = std::env::temp_dir().join(format!("oaiy-media-let-go-atomic-{}", std::process::id()));
    let studio = quiet_studio(&dir, |_| {});
    let job = studio.media.submit_with_release(
        Kind::Image,
        body(r#"{"prompt":"x"}"#),
        "ming".into(),
        "1024x1024".into(),
        1,
        0.0,
        10,
        None,
        true,
    );
    assert!(job.release, "submit_with_release should set release before queueing");

    let _said = stand_in(&studio, &[("ming-image", "ming")]);
    {
        let mut guard = studio.media.serving.lock().unwrap();
        let s = guard.as_mut().unwrap();
        s.local = true;
        s.busy = true;
    }
    // A busy local worker must not be dropped mid-job.
    studio.media.let_go_local();
    assert!(studio.media.serving.lock().unwrap().is_some(), "busy worker must stay");

    // Once idle and unpinned, let_go_local drops it atomically under the same lock guard.
    studio.media.serving.lock().unwrap().as_mut().unwrap().busy = false;
    studio.media.let_go_local();
    assert!(studio.media.serving.lock().unwrap().is_none(), "idle unpinned local worker must be released");

    studio.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn minimax_h3_image_and_video_requests_and_progress() {
    let dir = std::env::temp_dir().join(format!("oaiy-h3-req-{}", std::process::id()));
    let out = dir.join("out");
    let _ = std::fs::create_dir_all(&out);
    let mut c = body(crate::config::DEFAULT);
    crate::util::set(
        crate::models::registry::obj_mut(&mut c, &["media", "image"]).unwrap(),
        "models",
        Json::obj([(
            "h3img",
            body(r#"{"architecture":"minimax-h3-image","transformer":"h3_img.gguf","text_encoder":"qwen3vl.gguf","vae":"h3_img_vae.safetensors","pdd_heads":"pdd.safetensors","cfg":1.5}"#),
        )]),
    );
    crate::util::set(
        crate::models::registry::obj_mut(&mut c, &["media", "video"]).unwrap(),
        "models",
        Json::obj([(
            "h3vid",
            body(r#"{"family":"minimax-h3","transformer":"h3_fl2va.gguf","text_encoder":"qwen3vl.gguf","vae":"h3_vid_vae.safetensors","audio_vae":"h3_aud_vae.safetensors","loras":[{"path":"turbo.safetensors","strength":1.0}]}"#),
        )]),
    );
    crate::config::validate(&c).expect("minimax-h3 config must validate");
    assert!(crate::media::pins::check(&c, "h3img").is_ok(), "minimax-h3-image must be pinnable");

    // Image T2I defaults: 6 steps, step-32 rounding, null cfg falls back to model cfg 1.5.
    let (r, ..) = image_request(&c, &dir, &out, &body(r#"{"model":"h3img","prompt":"a lighthouse","width":1000,"height":1000,"cfg":null}"#), false).unwrap();
    assert_eq!(r.get("architecture").and_then(Json::as_str), Some("minimax-h3-image"));
    assert_eq!(r.get("steps").and_then(Json::as_i64), Some(6));
    assert_eq!(r.get("cfg").and_then(Json::as_f64), Some(1.5));
    assert_eq!((r.get("width").and_then(Json::as_i64), r.get("height").and_then(Json::as_i64)), (Some(992), Some(992)));
    assert!(kept_on_card(Kind::Image, &r));
    assert!(r.get("pdd_heads").and_then(Json::as_str).is_some_and(|s| s.ends_with("pdd.safetensors")));

    // Reject negative_prompt & turbo; accept up to 16 reference images, reject 17.
    assert!(image_request(&c, &dir, &out, &body(r#"{"model":"h3img","prompt":"x","negative_prompt":"bad"}"#), false).is_err());
    assert!(image_request(&c, &dir, &out, &body(r#"{"model":"h3img","prompt":"x","turbo":true}"#), false).is_err());
    let px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let ok16 = Json::obj([("model", Json::str("h3img")), ("prompt", Json::str("<Picture 1>")), ("images", Json::Arr(vec![Json::str(px); 16]))]);
    assert_eq!(image_request(&c, &dir, &out, &ok16, false).unwrap().0.get("images").and_then(Json::as_array).map(|a| a.len()), Some(16));
    let bad17 = Json::obj([("model", Json::str("h3img")), ("prompt", Json::str("<Picture 1>")), ("images", Json::Arr(vec![Json::str(px); 17]))]);
    assert!(image_request(&c, &dir, &out, &bad17, false).is_err());

    // Video request: fixed 24 fps, upward 17k+5 frame alignment, native audio toggle, LTX-only feature rejections.
    let (vr, ..) = video_request(&c, &dir, &out, &body(r#"{"model":"h3vid","prompt":"waves crashing","frames":10,"size":"512x320"}"#), false).unwrap();
    assert_eq!(vr.get("model").and_then(Json::as_str), Some("minimax-h3"));
    assert_eq!(vr.get("fps").and_then(Json::as_i64), Some(24));
    assert_eq!(vr.get("frames").and_then(Json::as_i64), Some(22));
    assert_eq!(vr.get("steps").and_then(Json::as_i64), Some(8));
    assert_eq!(vr.get("video_shift").and_then(Json::as_f64), Some(12.0));
    assert_eq!(vr.get("audio_shift").and_then(Json::as_f64), Some(3.0));
    assert!(vr.get("audio_vae").is_some());
    assert_eq!(vr.get("loras").and_then(Json::as_array).map(|a| a.len()), Some(1));
    let (vr_silent, ..) = video_request(&c, &dir, &out, &body(r#"{"model":"h3vid","prompt":"quiet","frames":5,"audio":false,"use_loras":false}"#), false).unwrap();
    assert!(vr_silent.get("audio_vae").is_none());
    assert!(vr_silent.get("loras").is_none());
    assert!(video_request(&c, &dir, &out, &body(r#"{"model":"h3vid","prompt":"x","fps":30}"#), false).is_err());
    assert!(video_request(&c, &dir, &out, &body(r#"{"model":"h3vid","prompt":"x","pipeline":"two_stage"}"#), false).is_err());
    assert!(video_request(&c, &dir, &out, &body(r#"{"model":"h3vid","prompt":"x","lip_sync":"voice"}"#), false).is_err());
    // MiniMax-H3 supports input_audio / transcript / soundtrack_mode and auto-sizing when frames/seconds are omitted.
    let h3_wav = format!(
        r#"{{"model":"h3vid","prompt":"woman speaks warmly","input_audio":{{"data":"{}","format":"wav"}},"transcript":"Hello there!","soundtrack_mode":"frozen"}}"#,
        crate::util::base64_encode(b"RIFF")
    );
    let (vr_aud, ..) = video_request(&c, &dir, &out, &body(&h3_wav), false).unwrap();
    assert!(vr_aud.get("audio_file").and_then(Json::as_str).is_some_and(|p| Path::new(p).is_file()));
    assert_eq!(vr_aud.get("transcript").and_then(Json::as_str), Some("Hello there!"));
    assert_eq!(vr_aud.get("soundtrack_mode").and_then(Json::as_str), Some("frozen"));
    assert!(vr_aud.get("frames").is_none(), "omitted length should let worker size clip to input audio");
    assert!(video_request(&c, &dir, &out, &body(&h3_wav.replace(r#""frozen""#, r#""bad""#)), false).is_err());
    assert!(video_request(&c, &dir, &out, &body(&h3_wav.replace(r#""model":"h3vid""#, r#""model":"h3vid","audio":false"#)), false).is_err());
    assert!(video_request(&c, &dir, &out, &body(&h3_wav.replace(r#""model":"h3vid""#, r#""model":"h3vid","speech":{"text":"hi"}"#)), false).is_err());
    let conflict = Json::obj([("model", Json::str("h3vid")), ("prompt", Json::str("x")), ("image", Json::str(px)), ("images", Json::Arr(vec![Json::str(px)]))]);
    assert!(video_request(&c, &dir, &out, &conflict, false).is_err());
    // Accept start_image / first_frame / last_frame aliases without silently dropping keyframes, and ignore leading null.
    let fl_alias = Json::obj([
        ("model", Json::str("h3vid")),
        ("prompt", Json::str("pan across")),
        ("frames", Json::Int(5)),
        ("input_reference", Json::Null),
        ("start_image", Json::str(px)),
        ("last_frame", Json::str(px)),
    ]);
    let (vr_fl, ..) = video_request(&c, &dir, &out, &fl_alias, false).unwrap();
    assert!(vr_fl.get("image").and_then(Json::as_str).is_some_and(|p| Path::new(p).is_file()));
    assert!(vr_fl.get("end_image").and_then(Json::as_str).is_some_and(|p| Path::new(p).is_file()));
    let ff_only = Json::obj([
        ("model", Json::str("h3vid")),
        ("prompt", Json::str("zoom in")),
        ("frames", Json::Int(5)),
        ("first_frame", Json::str(px)),
    ]);
    let (vr_ff, ..) = video_request(&c, &dir, &out, &ff_only, false).unwrap();
    assert!(vr_ff.get("image").and_then(Json::as_str).is_some_and(|p| Path::new(p).is_file()));
    assert!(vr_ff.get("end_image").is_none());

    // Monotonic progress across MiniMax-H3 image & video worker events (`step`/`total`).
    let img_ev = [
        body(r#"{"stage":"encoding_prompt","step":0,"total":50}"#),
        body(r#"{"stage":"encoding_prompt","step":50,"total":50}"#),
        body(r#"{"stage":"encoding_references","step":1,"total":2}"#),
        body(r#"{"stage":"loading_transformer","step":25,"total":50}"#),
        body(r#"{"stage":"denoising","step":1,"total":6}"#),
        body(r#"{"stage":"denoising","step":6,"total":6}"#),
        body(r#"{"stage":"loading_vae","step":1,"total":1}"#),
        body(r#"{"stage":"decoding","step":1,"total":1}"#),
    ];
    let ips: Vec<f64> = img_ev.iter().map(|e| progress_of(Kind::Image, 1, e).unwrap().0).collect();
    assert!(ips.windows(2).all(|w| w[0] <= w[1]), "non-monotonic H3 image progress: {ips:?}");
    let vid_ev = [
        body(r#"{"stage":"encoding_references","step":1,"total":1}"#),
        body(r#"{"stage":"encoding_prompt","step":50,"total":50}"#),
        body(r#"{"stage":"loading_transformer","step":50,"total":50}"#),
        body(r#"{"stage":"denoising","step":8,"total":8}"#),
        body(r#"{"stage":"loading_vae","step":1,"total":1}"#),
        body(r#"{"stage":"decoding","step":1,"total":1}"#),
        body(r#"{"stage":"decoding_audio","step":1,"total":1}"#),
        body(r#"{"stage":"encoding_video","step":1,"total":1}"#),
    ];
    let vps: Vec<f64> = vid_ev.iter().map(|e| progress_of(Kind::Video, 1, e).unwrap().0).collect();
    assert!(vps.windows(2).all(|w| w[0] <= w[1]), "non-monotonic H3 video progress: {vps:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pick_model_skips_disabled_default_unless_explicitly_requested() {
    let sec = body(r#"{"default_model":"off","models":{"off":{"enabled":false},"live":{"enabled":true}}}"#);
    assert_eq!(pick_model(&sec, &body("{}"), "image").unwrap().0, "live");
    assert_eq!(pick_model(&sec, &body(r#"{"model":"dall-e-3"}"#), "image").unwrap().0, "live");
    assert!(pick_model(&sec, &body(r#"{"model":"off"}"#), "image").unwrap_err().contains("disabled"));

    let no_default = body(r#"{"default_model":"","models":{"off":{"enabled":false},"live":{"enabled":true}}}"#);
    assert_eq!(pick_model(&no_default, &body("{}"), "image").unwrap().0, "live");

    let all_off = body(r#"{"default_model":"","models":{"off":{"enabled":false}}}"#);
    assert!(pick_model(&all_off, &body("{}"), "image").unwrap_err().contains("no image model is enabled"));
}

#[test]
fn image_request_routes_edits_to_default_edit_model_and_validates_config() {
    let px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let mut cfg = crate::config::default_json();
    let img = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
    crate::util::set(img, "models", body(r#"{
        "moss":{"architecture":"moss-image","transformer":"t","text_encoder":"te","vae":"v.safetensors"},
        "qwen":{"architecture":"qwen-image","base":"qwen-base","transformer":"qwen.gguf"},
        "ming":{"architecture":"ming-image","base":"ming-base"}
    }"#));
    crate::util::set(img, "default_model", Json::str("moss"));
    crate::util::set(img, "default_edit_model", Json::str("ming"));
    crate::config::validate(&cfg).expect("editable default_edit_model validates");

    let root = Path::new("/install");
    let out = std::env::temp_dir().join(format!("oaiy-edit-default-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&out);

    // T2I without model -> moss (text-to-image default).
    let (t2i, name, ..) = image_request(&cfg, root, &out, &body(r#"{"prompt":"a red fox"}"#), false).unwrap();
    assert_eq!(name, "moss");
    assert_eq!(t2i.get("architecture").and_then(Json::as_str), Some("moss-image"));

    // Empty images array still routes as text-to-image.
    let (_, name_empty, ..) = image_request(&cfg, root, &out, &body(r#"{"prompt":"a red fox","images":[]}"#), false).unwrap();
    assert_eq!(name_empty, "moss");

    // Edit request without model -> ming (default_edit_model).
    let edit_body = Json::obj([("prompt", Json::str("add a scarf")), ("images", Json::Arr(vec![Json::str(px)]))]);
    let (ed, ed_name, ..) = image_request(&cfg, root, &out, &edit_body, false).unwrap();
    assert_eq!(ed_name, "ming");
    assert_eq!(ed.get("architecture").and_then(Json::as_str), Some("ming-image"));

    // OpenAI alias on an edit request also routes to default_edit_model.
    let alias_edit = Json::obj([("model", Json::str("gpt-image-1")), ("prompt", Json::str("add a scarf")), ("image", Json::str(px))]);
    assert_eq!(image_request(&cfg, root, &out, &alias_edit, false).unwrap().1, "ming");

    // Explicit non-editing model on an edit request is still refused with a clear error.
    let explicit_moss = Json::obj([("model", Json::str("moss")), ("prompt", Json::str("add a scarf")), ("images", Json::Arr(vec![Json::str(px)]))]);
    assert!(image_request(&cfg, root, &out, &explicit_moss, false).unwrap_err().contains("from text alone"));

    // Explicit alternative editing model overrides default_edit_model.
    let explicit_qwen = Json::obj([("model", Json::str("qwen")), ("prompt", Json::str("add a scarf")), ("images", Json::Arr(vec![Json::str(px)]))]);
    assert_eq!(image_request(&cfg, root, &out, &explicit_qwen, false).unwrap().1, "qwen");

    // Unset default_edit_model with T2I-only default_model falls back to first enabled editable model (qwen).
    crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap(), "default_edit_model", Json::str(""));
    assert_eq!(image_request(&cfg, root, &out, &edit_body, false).unwrap().1, "qwen");

    // Setting default_edit_model to a non-editing model fails config validation.
    crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap(), "default_edit_model", Json::str("moss"));
    assert!(crate::config::validate(&cfg).unwrap_err().contains("cannot edit images"));

    // Setting default_edit_model to a missing model fails config validation.
    crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap(), "default_edit_model", Json::str("ghost"));
    assert!(crate::config::validate(&cfg).unwrap_err().contains("not one of its models"));

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn ideogram_4_6_builds_t2i_and_edit_requests_and_validates() {
    let px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let mut cfg = crate::config::default_json();
    let img = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
    crate::util::set(img, "models", body(r#"{
        "ideogram":{"architecture":"ideogram-4.6","transformer":"ideogram_4.6-Q4_K_M.gguf","text_encoder":"qwen3vl_8b.safetensors","vae":"flux2-vae.safetensors","tokenizer":"tokenizer.json"}
    }"#));
    crate::util::set(img, "default_model", Json::str("ideogram"));
    crate::util::set(img, "default_edit_model", Json::str("ideogram"));
    crate::config::validate(&cfg).expect("ideogram-4.6 config validates");

    let root = Path::new("/install");
    let out = std::env::temp_dir().join(format!("oaiy-ideogram46-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&out);

    let (t2i, name, ..) = image_request(&cfg, root, &out, &body(r#"{"prompt":"a neon sign reading HELLO","size":"1024x1024"}"#), false).unwrap();
    assert_eq!(name, "ideogram");
    assert_eq!(t2i.get("architecture").and_then(Json::as_str), Some("ideogram-4.6"));
    assert_eq!(t2i.get("steps").and_then(Json::as_i64), Some(12));
    assert_eq!(t2i.get("cfg").and_then(Json::as_f64), Some(1.0));
    assert_eq!(t2i.get("width").and_then(Json::as_i64), Some(1024));
    assert_eq!(t2i.get("height").and_then(Json::as_i64), Some(1024));

    let edit_body = Json::obj([
        ("prompt", Json::str("change the sign text to WORLD")),
        ("images", Json::Arr(vec![Json::str(px)])),
        ("snapback", Json::Bool(true)),
    ]);
    let (ed, ed_name, ..) = image_request(&cfg, root, &out, &edit_body, false).unwrap();
    assert_eq!(ed_name, "ideogram");
    assert_eq!(ed.get("snapback").and_then(Json::as_bool), Some(true));
    assert_eq!(ed.get("images").and_then(Json::as_array).map(|a| a.len()), Some(1));
    assert!(ed.get("width").is_none(), "auto edit matches reference size");
    assert!(kept_on_card(Kind::Image, &t2i));

    let _ = std::fs::remove_dir_all(&out);
}
