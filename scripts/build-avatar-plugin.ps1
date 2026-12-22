param(
    [string]$InstallTo = "",
    [string]$ZipOut = "",
    [switch]$NoZip
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BundleDir = Join-Path $RepoRoot "plugins\avatar"
$PluginSrcWorkspace = Join-Path $BundleDir "src"
$ManifestPath = Join-Path $PluginSrcWorkspace "Cargo.toml"
$UiSrcDir = Join-Path $RepoRoot "examples\avatar-studio"
$UiDstDir = Join-Path $BundleDir "ui"

if (-not (Test-Path $ManifestPath)) {
    throw "Standalone plugin workspace not found at $ManifestPath"
}

# Reuse existing shared Cargo target cache if present so rebuilds stay fast without coupling to root Cargo.toml.
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $RepoRoot "target" }

# Pin both the published MediaPipe bundle and its unmodified face mesh member.
# Only the generation worker uses this model. Rebuilds use the verified local copy.
$MeshDir = Join-Path $PluginSrcWorkspace "oaiy-avatar-worker\src\landmarks"
$MeshPath = Join-Path $MeshDir "face_landmarks_detector.tflite"
$MeshHash = "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"
if (-not (Test-Path -LiteralPath $MeshPath -PathType Leaf)) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $TaskFile = [System.IO.Path]::GetTempFileName()
    try {
        $TaskUrl = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        Invoke-WebRequest -UseBasicParsing -Uri $TaskUrl -OutFile $TaskFile
        if ((Get-FileHash -LiteralPath $TaskFile -Algorithm SHA256).Hash -ne "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff") {
            throw "Unexpected MediaPipe Face Landmarker archive checksum"
        }
        $archive = [System.IO.Compression.ZipFile]::OpenRead($TaskFile)
        try {
            $entry = $archive.GetEntry("face_landmarks_detector.tflite")
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $MeshPath, $false)
        } finally { $archive.Dispose() }
    } finally { Remove-Item -LiteralPath $TaskFile -Force }
}
if ((Get-FileHash -LiteralPath $MeshPath -Algorithm SHA256).Hash -ne $MeshHash) {
    throw "Unexpected MediaPipe face mesh checksum at $MeshPath"
}

Write-Host "Building standalone plugin workspace ($ManifestPath) [release + webgpu]..."
Push-Location $PluginSrcWorkspace
try {
    $env:CARGO_TARGET_DIR = $TargetDir
    cargo build --locked --release --manifest-path $ManifestPath -p oaiy-avatar-plugin
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    cargo build --locked --release --manifest-path $ManifestPath -p oaiy-avatar-worker --features webgpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$PluginSrc = Join-Path $TargetDir "release\oaiy-avatar-plugin.exe"
$WorkerSrc = Join-Path $TargetDir "release\oaiy-avatar-worker.exe"
$PluginDst = Join-Path $BundleDir "oaiy-avatar-plugin.exe"
$WorkerDst = Join-Path $BundleDir "oaiy-avatar-worker.exe"
Copy-Item -Force $PluginSrc $PluginDst
Copy-Item -Force $WorkerSrc $WorkerDst

# Sync self-contained Avatar Studio UI & SoftN assets into plugins/avatar/ui/
New-Item -ItemType Directory -Force -Path $UiDstDir | Out-Null
$UiFiles = @(
    "manifest.json",
    "permission.json",
    "icon.svg",
    "index.html",
    "style.css",
    "transport.js",
    "pack-actions.js",
    "audio-player.js",
    "pack-player.js",
    "speech-motion.js",
    "speech-blink.js",
    "avatar-micro-player.js",
    "tts-engine.js",
    "app.js",
    "embed\oaiy-avatar-embed.js",
    "embed\index.html",
    "tts\LICENSE",
    "tts\tts.js",
    "tts\tts.wasm",
    "tts\overlays\neural.ttsn",
    "tts\overlays\male.ttso",
    "tts\overlays\female.ttso"
)
foreach ($f in $UiFiles) {
    $src = Join-Path $UiSrcDir $f
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "Missing required avatar asset: $src" }
    $dst = Join-Path $UiDstDir $f
    $dstParent = Split-Path -Parent $dst
    if ($dstParent -ne "") { New-Item -ItemType Directory -Force -Path $dstParent | Out-Null }
    Copy-Item -Force $src $dst
}
Write-Host "Staged self-contained plugin bundle at $BundleDir (plugin + worker + UI + Rust source)"

if ($InstallTo -ne "") {
    New-Item -ItemType Directory -Force -Path $InstallTo | Out-Null
    Copy-Item -Force (Join-Path $BundleDir "manifest.json") (Join-Path $InstallTo "manifest.json")
    Copy-Item -Force (Join-Path $BundleDir "catalog.json") (Join-Path $InstallTo "catalog.json")
    Copy-Item -Force $PluginDst (Join-Path $InstallTo "oaiy-avatar-plugin.exe")
    Copy-Item -Force $WorkerDst (Join-Path $InstallTo "oaiy-avatar-worker.exe")
    $InstUi = Join-Path $InstallTo "ui"
    New-Item -ItemType Directory -Force -Path $InstUi | Out-Null
    foreach ($f in $UiFiles) {
        $src = Join-Path $UiDstDir $f
        if (Test-Path $src) {
            $dst = Join-Path $InstUi $f
            $dstParent = Split-Path -Parent $dst
            if ($dstParent -ne "") { New-Item -ItemType Directory -Force -Path $dstParent | Out-Null }
            Copy-Item -Force $src $dst
        }
    }
    Write-Host "Installed avatar plugin bundle into $InstallTo"
}

if (-not $NoZip) {
    $manifest = Get-Content -Raw (Join-Path $BundleDir "manifest.json") | ConvertFrom-Json
    $ver = $manifest.version
    if ($ZipOut -eq "") {
        $DistDir = Join-Path $RepoRoot "dist"
        New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
        $ZipOut = Join-Path $DistDir "avatar-v$ver-windows-x86_64.zip"
    } else {
        $ZipParent = Split-Path -Parent $ZipOut
        if ($ZipParent -ne "") { New-Item -ItemType Directory -Force -Path $ZipParent | Out-Null }
    }
    if (Test-Path $ZipOut) { Remove-Item -Force $ZipOut }

    # Build a cross-platform forward-slash ZIP containing prebuilt dynamically-loaded binaries,
    # manifest/catalog, self-contained Avatar Studio UI, AND complete Rust plugin + inference source!
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $fs = [System.IO.File]::Open($ZipOut, [System.IO.FileMode]::Create)
    $zip = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create, $false)
    try {
        $TopFiles = @("manifest.json", "catalog.json", "oaiy-avatar-plugin.exe", "oaiy-avatar-worker.exe")
        foreach ($f in $TopFiles) {
            $src = Join-Path $BundleDir $f
            if (-not (Test-Path $src)) { throw "Missing required plugin file: $src" }
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $src, "avatar/$f", [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
        foreach ($f in $UiFiles) {
            $src = Join-Path $UiDstDir $f
            if (Test-Path $src) {
                $zipRel = "avatar/ui/" + $f.Replace("\", "/")
                [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $src, $zipRel, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
            }
        }
        # Embed full Rust crate source (oaiy-avatar-plugin + oaiy-avatar-worker) directly inside the ZIP!
        $SrcFiles = Get-ChildItem -Path $PluginSrcWorkspace -Recurse -File | Where-Object {
            $rel = $_.FullName.Substring($PluginSrcWorkspace.Length + 1)
            ($rel -notmatch '(^|\\)target(\\|$)') -and
            ($_.FullName -eq $MeshPath -or $_.Name -in @("Cargo.toml", "Cargo.lock", "LICENSE-APACHE") -or $_.Extension -in @(".rs", ".wgsl", ".md"))
        }
        foreach ($sf in $SrcFiles) {
            $rel = $sf.FullName.Substring($PluginSrcWorkspace.Length + 1).Replace("\", "/")
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $sf.FullName, "avatar/src/$rel", [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
    } finally {
        $zip.Dispose()
        $fs.Dispose()
    }
    $szMb = [math]::Round((Get-Item $ZipOut).Length / 1MB, 2)
    Write-Host "Packaged self-contained plugin ZIP (binaries + UI + Rust source): $ZipOut ($szMb MB)"
}
