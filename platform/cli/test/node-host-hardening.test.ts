/**
 * Node-host hardening unit tests for FFmpeg confinement (P0-1) and SQLite
 * lexer-aware placeholder normalization (P2-6). Run via `npm test`.
 */
import assert from 'node:assert/strict';
import { getEventListeners } from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// Create an isolated sandbox dir BEFORE dynamically importing ffmpeg/sql so
// TMP_ROOT/DATA_DIR/OAIY_FFMPEG/OAIY_FFPROBE pick up our test paths.
const sandbox = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-cli-hardening-'));
const tmpRoot = path.join(sandbox, 'tmp');
const dataRoot = path.join(sandbox, 'data');
fs.mkdirSync(tmpRoot, { recursive: true });
fs.mkdirSync(dataRoot, { recursive: true });

process.env.OAIY_DATA_DIR = dataRoot;
process.env.OAIY_TMP_DIR = tmpRoot;
// Point OAIY_FFMPEG / OAIY_FFPROBE at the Node binary itself (works cross-platform
// without .cmd spawn restrictions on Windows) so runCommand can execute `-e ... -- ...`.
process.env.OAIY_FFMPEG = process.execPath;
process.env.OAIY_FFPROBE = process.execPath;
process.env.OAIY_FS_CONFINE = '1';
delete process.env.OAIY_FS_ALLOW_ABSOLUTE;

let pass = 0;
let fail = 0;
const check = (name: string, cond: boolean, detail?: string) => {
  if (cond) pass++;
  else {
    fail++;
    console.log('  FAIL:', name, detail ?? '');
  }
};

async function expectThrows(name: string, fn: () => Promise<unknown>, pattern: RegExp): Promise<void> {
  try {
    await fn();
    fail++;
    console.log('  FAIL:', name, '(did not throw)');
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (pattern.test(msg)) pass++;
    else {
      fail++;
      console.log('  FAIL:', name, `(unexpected error: ${msg})`);
    }
  }
}

async function main(): Promise<void> {
  try {
    const ffmpeg = await import('../src/node-host/ffmpeg');
    const { default: Database, normalizeSql } = await import('../src/node-host/sql');
    const realTmpRoot = fs.realpathSync(tmpRoot);

    // -----------------------------------------------------------------------
    // 1. FFmpeg confinement: disallowed flags, auto-probed manifests, CWD, protocol_whitelist
    // -----------------------------------------------------------------------
    const dummyMp4 = path.join(tmpRoot, 'clip.mp4');
    fs.writeFileSync(dummyMp4, Buffer.from([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70]));

    for (const badArgs of [
      ['-i', dummyMp4, '-filter_script', 'script.txt', 'out.mp4'],
      ['-i', dummyMp4, '-filter_script:v', 'script.txt', 'out.mp4'],
      ['-i', dummyMp4, '-filter_complex_script', 'script.txt', 'out.mp4'],
      ['-i', dummyMp4, '-filter_complex_script:0', 'script.txt', 'out.mp4'],
      ['-i', dummyMp4, '-pre', 'default', 'out.mp4'],
      ['-i', dummyMp4, '-fpre', 'p.ffpreset', 'out.mp4'],
      ['-i', dummyMp4, '-vpre', 'default', 'out.mp4'],
      ['-i', dummyMp4, '-apre', 'default', 'out.mp4'],
      ['-i', dummyMp4, '-spre', 'default', 'out.mp4'],
      ['-i', dummyMp4, '-preset', 'p.ffpreset', 'out.mp4'],
      ['-i', dummyMp4, '-preset:v', 'sub/fast', 'out.mp4'],
      ['-i', dummyMp4, '-preset:v', 'custom', 'out.mp4'],
      ['-i', dummyMp4, '-preset'],
      ['-i', dummyMp4, '-sdp_file', 'out.sdp', 'out.mp4'],
      ['-i', dummyMp4, '-vstats_file', 'stats.log', 'out.mp4'],
      ['-i', dummyMp4, '-passlogfile', 'pass', 'out.mp4'],
      ['-i', dummyMp4, '-/vf', 'script.txt', 'out.mp4'],
      ['-protocol_whitelist', 'file,http,https', '-i', dummyMp4, 'out.mp4'],
      ['-protocol_whitelist:v', 'file,http', '-i', dummyMp4, 'out.mp4'],
      ['-safe', '0', '-i', dummyMp4, 'out.mp4'],
      ['-safe', 'false', '-i', dummyMp4, 'out.mp4'],
      ['-safe'],
    ]) {
      await expectThrows(
        `rejects confined ffmpeg flag ${badArgs.join(' ')}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: badArgs }),
        /not allowed in server mode/i,
      );
    }

    // Auto-probed ffconcat WITHOUT `-f concat` MUST still be inspected by checkConcatList.
    const evilConcat = path.join(tmpRoot, 'auto-concat.txt');
    fs.writeFileSync(evilConcat, "ffconcat version 1.0\nfile '/etc/passwd'\n");
    await expectThrows(
      'auto-probed ffconcat without -f concat rejects out-of-sandbox file entry',
      () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', evilConcat, 'out.mp4'] }),
      /outside the server fs sandbox/i,
    );

    const evilDirectiveConcat = path.join(tmpRoot, 'auto-concat-dir.txt');
    fs.writeFileSync(evilDirectiveConcat, "ffconcat version 1.0\noption safe 0\nfile 'clip.mp4'\n");
    await expectThrows(
      'auto-probed ffconcat rejects non-allowlisted directive',
      () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', evilDirectiveConcat, 'out.mp4'] }),
      /directive 'option' is not allowed/i,
    );

    // HLS / DASH playlists MUST be rejected for runCommand, getVideoInfo, and extractVideoFrames.
    const hlsFile = path.join(tmpRoot, 'evil.m3u8');
    fs.writeFileSync(hlsFile, '#EXTM3U\n#EXT-X-VERSION:3\nhttp://169.254.169.254/latest/meta-data/\n');
    const hlsNoHeader = path.join(tmpRoot, 'evil2.m3u8');
    fs.writeFileSync(hlsNoHeader, '#EXT-X-TARGETDURATION:10\n/etc/passwd\n');
    const dashFile = path.join(tmpRoot, 'evil.mpd');
    fs.writeFileSync(dashFile, '<?xml version="1.0"?>\n<MPD xmlns="urn:mpeg:dash:schema:mpd:2011"></MPD>\n');

    for (const [label, f] of [
      ['#EXTM3U', hlsFile],
      ['#EXT-X-', hlsNoHeader],
      ['<MPD', dashFile],
    ] as const) {
      await expectThrows(
        `runCommand rejects ${label} playlist`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', f, 'out.mp4'] }),
        /playlist\/HLS|DASH\/MPD/i,
      );
      await expectThrows(
        `extractVideoFrames rejects ${label} playlist`,
        () => ffmpeg.extractVideoFrames(f, {}),
        /playlist\/HLS|DASH\/MPD/i,
      );
      await expectThrows(
        `getVideoInfo rejects ${label} playlist`,
        () => ffmpeg.getVideoInfo({ path: f }),
        /playlist\/HLS|DASH\/MPD/i,
      );
    }

    // Valid `-safe 1` + valid auto-probed concat: verify child CWD is pinned to TMP_ROOT
    // and `-protocol_whitelist file,pipe` is injected before `-i` (and before outputs).
    const goodConcat = path.join(tmpRoot, 'good-concat.txt');
    fs.writeFileSync(goodConcat, "ffconcat version 1.0\nfile 'clip.mp4'\n");
    // (Node stands in for ffmpeg: `-e <script>` is a flag and its value to the builder, as it
    // is to Node. The arguments are built apart from the run: Node would read ffmpeg's own
    // flags as its options, and a `--` to stop it is ffmpeg's "the next argument is an output".)
    const r1 = await ffmpeg.runCommand({
      command: 'ffmpeg',
      args: ['-e', 'process.stdout.write(JSON.stringify({cwd:process.cwd(),argv:process.argv.slice(1)}))'],
    });
    check('a confined run spawns its child cleanly', r1.code === 0, r1.stderr);
    const seen = JSON.parse(r1.stdout) as { cwd: string; argv: string[] };
    check(
      'runCommand pins child cwd to TMP_ROOT',
      fs.realpathSync(seen.cwd) === realTmpRoot,
      `cwd=${seen.cwd} expected=${realTmpRoot}`,
    );
    const concatArgs = ffmpeg.buildRunCommandArgs('ffmpeg', ['-f', 'concat', '-safe', '1', '-i', goodConcat]);
    const wlPos = concatArgs.indexOf('-protocol_whitelist');
    const iPos = concatArgs.indexOf('-i');
    check(
      'runCommand injects -protocol_whitelist file,pipe before -i',
      wlPos !== -1 && concatArgs[wlPos + 1] === 'file,pipe' && iPos === wlPos + 2,
      `argv=${JSON.stringify(concatArgs)}`,
    );

    // extractVideoFrames arg builder inserts `-protocol_whitelist file,pipe` before `-i` and output when confined.
    const { args: confinedArgs } = ffmpeg.buildExtractFrameArgs(dummyMp4, { maxFrames: 2 }, tmpRoot, true);
    const exWl = confinedArgs.indexOf('-protocol_whitelist');
    const exI = confinedArgs.indexOf('-i');
    const exLastWl = confinedArgs.lastIndexOf('-protocol_whitelist');
    check(
      'extractVideoFrames passes -protocol_whitelist file,pipe before -i and output when confined',
      exWl !== -1 &&
        confinedArgs[exWl + 1] === 'file,pipe' &&
        exI === exWl + 2 &&
        exLastWl > exI &&
        confinedArgs[exLastWl + 1] === 'file,pipe',
      `args=${JSON.stringify(confinedArgs)}`,
    );
    const { args: unconfinedArgs } = ffmpeg.buildExtractFrameArgs(dummyMp4, { maxFrames: 2 }, tmpRoot, false);
    check(
      'extractVideoFrames omits -protocol_whitelist when unconfined',
      !unconfinedArgs.includes('-protocol_whitelist'),
    );

    // -----------------------------------------------------------------------
    // 1b. Wave-3 FFmpeg & ffprobe bypass regressions (P0 #1 & #2)
    // -----------------------------------------------------------------------
    // ffprobe unconditionally prepends `-protocol_whitelist file,pipe` before all args,
    // rejects caller `-protocol_whitelist`, and inspects positional inputs.
    const ffprobeGoodArgs = ffmpeg.buildRunCommandArgs('ffprobe', [
      '-v',
      'error',
      '-show_entries',
      'format=duration',
      '-of',
      'default=noprint_wrappers=1:nokey=1',
      dummyMp4,
    ]);
    check(
      'ffprobe prepends -protocol_whitelist file,pipe before all args',
      ffprobeGoodArgs[0] === '-protocol_whitelist' &&
        ffprobeGoodArgs[1] === 'file,pipe' &&
        ffprobeGoodArgs[ffprobeGoodArgs.length - 1] === fs.realpathSync(dummyMp4),
      `args=${JSON.stringify(ffprobeGoodArgs)}`,
    );
    await expectThrows(
      'ffprobe rejects caller -protocol_whitelist instead of stripping it',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: ['-v', 'error', '-protocol_whitelist', 'file,http', dummyMp4] }),
      /not allowed in server mode/i,
    );

    // ffprobe positional inputs pointing to playlists or auto-probed/explicit concat lists MUST be rejected.
    await expectThrows(
      'ffprobe rejects positional HLS playlist input',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: ['-v', 'error', '-show_format', hlsFile] }),
      /playlist\/HLS/i,
    );
    await expectThrows(
      'ffprobe rejects bare positional DASH playlist input',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: [dashFile] }),
      /DASH\/MPD/i,
    );
    await expectThrows(
      'ffprobe rejects positional auto-probed ffconcat input',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: ['-show_format', evilConcat] }),
      /outside the server fs sandbox/i,
    );
    await expectThrows(
      'ffprobe rejects positional explicit -f concat input even when -f concat comes after input',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: [evilConcat, '-f', 'concat', '-safe', '1'] }),
      /outside the server fs sandbox/i,
    );
    await expectThrows(
      'ffprobe rejects positional playlist after --',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: ['--', hlsFile] }),
      /playlist\/HLS/i,
    );

    // Filtergraph bypasses: leading `=` delimiter, `@instance` suffixes, and file-path filter options.
    for (const [label, fg] of [
      ['drawtext=textfile=...', 'drawtext=textfile=/etc/passwd:fontsize=24'],
      ['drawtext=fontfile=...', 'drawtext=fontfile=/etc/passwd:text=hi'],
      ['movie@x=...', 'movie@x=/etc/passwd'],
      ['[0:v]movie@id=...', '[0:v]movie@id=/etc/passwd[out]'],
      ['amovie@a1=...', 'scale=640:480,amovie@a1=/etc/passwd'],
      ['subtitles@s=...', 'subtitles@s=/etc/passwd'],
      ['lut3d@l=...', 'lut3d@l=/etc/passwd'],
      ['metadata=mode=print:file=...', 'metadata=mode=print:file=/tmp/leak.txt'],
      ['ametadata=file=...', 'ametadata=file=/tmp/leak.txt'],
      ['psnr=stats_file=...', 'psnr=stats_file=/tmp/stats.log'],
      ['libvmaf=log_path=...', 'libvmaf=log_path=/tmp/vmaf.json'],
      ['movie=filename=...', 'foo=filename=/etc/passwd'],
      ['dnn_processing=model_path=...', 'dnn_processing=model_path=/etc/passwd'],
      ['sofalizer=sofa=...', 'sofalizer=sofa=/etc/passwd'],
    ] as const) {
      await expectThrows(
        `rejects confined filtergraph ${label}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, '-vf', fg, 'out.mp4'] }),
        /filtergraph.*is not allowed/i,
      );
    }

    // Benign filtergraphs still pass buildRunCommandArgs cleanly, and outputs receive `-protocol_whitelist file,pipe`.
    const benignArgs = ffmpeg.buildRunCommandArgs('ffmpeg', [
      '-i',
      dummyMp4,
      '-vf',
      'fps=1/2,scale=640:480,drawtext=text=hello:fontsize=24',
      'out.mp4',
    ]);
    const expectedBenignOut = path.resolve(tmpRoot, 'out.mp4');
    const outIdx = benignArgs.indexOf(expectedBenignOut);
    check(
      'benign filtergraph passes confined arg check and guards output with -protocol_whitelist file,pipe',
      benignArgs.includes('fps=1/2,scale=640:480,drawtext=text=hello:fontsize=24') &&
        outIdx >= 2 &&
        benignArgs[outIdx - 2] === '-protocol_whitelist' &&
        benignArgs[outIdx - 1] === 'file,pipe',
      `args=${JSON.stringify(benignArgs)}`,
    );

    // -----------------------------------------------------------------------
    // 1b-w4. Wave-4 FFmpeg/ffprobe allowlist hardening regressions (P0 #1-#4)
    // -----------------------------------------------------------------------
    // Token-adjacency desync vectors, muxer/capture-device formats, dangerous encoder/mov/hls flags.
    for (const [label, badArgs] of [
      ['-f -protocol_whitelist x lavfi desync', ['-f', '-protocol_whitelist', 'x', 'lavfi', '-i', dummyMp4, 'out.mp4']],
      ['-f -protocol_whitelist x concat desync', ['-f', '-protocol_whitelist', 'x', 'concat', '-safe', '1', '-i', evilConcat, 'out.mp4']],
      ['-f tee output muxer smuggling', ['-i', dummyMp4, '-f', 'tee', '[f=rawvideo]/etc/passwd']],
      ['-x264-params csv=/abs', ['-i', dummyMp4, '-x264-params', 'csv=/etc/passwd', 'out.mp4']],
      ['-x265-params csv=/abs', ['-i', dummyMp4, '-x265-params', 'csv=/etc/passwd', 'out.mp4']],
      ['-svtav1-params', ['-i', dummyMp4, '-svtav1-params', 'stat-file=/etc/passwd', 'out.mp4']],
      ['-rav1e-params', ['-i', dummyMp4, '-rav1e-params', 'low_latency=1', 'out.mp4']],
      ['-hls_key_info_file', ['-i', dummyMp4, '-hls_key_info_file', dummyMp4, 'out.mp4']],
      ['-maximum_manifest_size', ['-maximum_manifest_size', '99999999', '-i', dummyMp4, 'out.mp4']],
      ['-enable_drefs 1 -use_absolute_path 1', ['-enable_drefs', '1', '-use_absolute_path', '1', '-i', dummyMp4, 'out.mp4']],
      ['-use_absolute_path 1', ['-use_absolute_path', '1', '-i', dummyMp4, 'out.mp4']],
      ['-f gdigrab capture device', ['-f', 'gdigrab', '-i', dummyMp4, 'out.mp4']],
      ['-f x11grab capture device', ['-f', 'x11grab', '-i', dummyMp4, 'out.mp4']],
      ['-f dshow capture device', ['-f', 'dshow', '-i', dummyMp4, 'out.mp4']],
      ['-f avfoundation capture device', ['-f', 'avfoundation', '-i', dummyMp4, 'out.mp4']],
      ['-f dash format', ['-f', 'dash', '-i', dummyMp4, 'out.mp4']],
      ['-f hls format', ['-f', 'hls', '-i', dummyMp4, 'out.mp4']],
      ['-f sdp format', ['-f', 'sdp', '-i', dummyMp4, 'out.mp4']],
      ['-f lavfi format', ['-f', 'lavfi', '-i', dummyMp4, 'out.mp4']],
      ['-lavfi alias', ['-i', dummyMp4, '-lavfi', 'scale=640:480', 'out.mp4']],
      ['subfile comma-option protocol', ['-i', 'subfile,,start,0,end,100,,:/etc/passwd', 'out.mp4']],
      ['missing confined -i input fails closed', ['-i', path.join(tmpRoot, 'nonexistent-input.mp4'), 'out.mp4']],
    ] as Array<[string, string[]]>) {
      await expectThrows(
        `Wave-4 rejects ${label}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: badArgs }),
        /not allowed in server mode|disallowed protocol|could not be inspected|outside the server fs sandbox/i,
      );
    }

    // Filtergraph parser & strict allowlist bypasses (quotes, backslashes, non-allowlisted filters, positional drawtext).
    for (const [label, flag, fg] of [
      ["'movie'=... quoted filter name", '-vf', "'movie'=/etc/passwd"],
      ['m\\ovie=... backslash filter name', '-vf', 'm\\ovie=/etc/passwd'],
      ['ssim=f=/abs non-allowlisted filter + f key', '-filter_complex', '[0:v][0:v]ssim=f=/etc/passwd'],
      ["drawtext='textfile'=... quoted option key", '-vf', "drawtext='textfile'=/etc/passwd"],
      ['drawtext=t\\extfile=... backslash option key', '-vf', 'drawtext=t\\extfile=/etc/passwd'],
      ["drawtext='text=hi:textfile=...' level-1 quoted key", '-vf', "drawtext='text=hi:textfile=/etc/passwd'"],
      ['drawtext=/etc/passwd positional fontfile', '-vf', 'drawtext=/etc/passwd'],
      ['drawtext=::/etc/passwd positional textfile', '-vf', 'drawtext=::/etc/passwd'],
      ['-filter:v non-allowlisted filter', '-filter:v', 'haldclut=file=/etc/passwd'],
      ['-af non-allowlisted filter', '-af', 'amovie=/etc/passwd'],
    ] as Array<[string, string, string]>) {
      await expectThrows(
        `Wave-4 filtergraph rejects ${label}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, flag, fg, 'out.mp4'] }),
        /filtergraph.*is not allowed/i,
      );
    }

    // UTF-16LE / UTF-16BE / namespace-prefixed <mpd:MPD manifests MUST be rejected.
    const utf16LeBomMpd = path.join(tmpRoot, 'utf16le-bom.mpd');
    fs.writeFileSync(
      utf16LeBomMpd,
      Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from('<?xml version="1.0"?>\n<MPD xmlns="urn:mpeg:dash:schema:mpd:2011"></MPD>\n', 'utf16le')]),
    );
    const utf16BeBomMpd = path.join(tmpRoot, 'utf16be-bom.mpd');
    const utf16BeBody = Buffer.from('<?xml version="1.0"?>\n<MPD xmlns="urn:mpeg:dash:schema:mpd:2011"></MPD>\n', 'utf16le');
    utf16BeBody.swap16();
    fs.writeFileSync(utf16BeBomMpd, Buffer.concat([Buffer.from([0xfe, 0xff]), utf16BeBody]));
    const utf16NoBomNsMpd = path.join(tmpRoot, 'utf16-nobom-ns.mpd');
    fs.writeFileSync(
      utf16NoBomNsMpd,
      Buffer.from('<?xml version="1.0"?>\n<mpd:MPD xmlns:mpd="urn:mpeg:dash:schema:mpd:2011"></mpd:MPD>\n', 'utf16le'),
    );
    const utf8NsMpd = path.join(tmpRoot, 'utf8-ns.mpd');
    fs.writeFileSync(utf8NsMpd, '<?xml version="1.0"?>\n<ns0:MPD xmlns:ns0="urn:mpeg:dash:schema:mpd:2011"></ns0:MPD>\n');

    for (const [label, f] of [
      ['UTF-16LE BOM MPD', utf16LeBomMpd],
      ['UTF-16BE BOM MPD', utf16BeBomMpd],
      ['UTF-16LE BOM-less namespace MPD', utf16NoBomNsMpd],
      ['UTF-8 namespace-prefixed <ns0:MPD', utf8NsMpd],
    ] as const) {
      await expectThrows(
        `Wave-4 rejects ${label} on ffmpeg`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', f, 'out.mp4'] }),
        /DASH\/MPD/i,
      );
      await expectThrows(
        `Wave-4 rejects ${label} on ffprobe`,
        () => ffmpeg.runCommand({ command: 'ffprobe', args: [f] }),
        /DASH\/MPD/i,
      );
    }

    // Legitimate OAIY audio/video workflows (core-audio, core-video, core-service) MUST pass cleanly under confinement!
    const oaiyValidCases: Array<[string, string[]]> = [
      [
        'core-audio fadeAudio',
        ['-i', dummyMp4, '-vcodec', 'copy', '-af', 'afade=t=out:st=10:d=2:curve=exp', '-y', 'faded.mp4'],
      ],
      [
        'core-video extendVideos',
        ['-i', dummyMp4, '-vf', 'tpad=stop_mode=clone:stop_duration=3.00', '-c:a', 'copy', '-y', 'ext.mp4'],
      ],
      [
        'core-video mixAudio with safe -preset fast',
        [
          '-i', dummyMp4, '-i', dummyMp4,
          '-filter_complex', '[0:v]tpad=stop_mode=clone:stop_duration=2.50[vout]',
          '-map', '[vout]', '-map', '1:a', '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
          '-c:a', 'aac', '-af', 'volume=1', '-y', 'mixed.mp4',
        ],
      ],
      [
        'core-video videoPip circle (geq + overlay + enable + volume expr + adelay + amix)',
        [
          '-i', dummyMp4, '-itsoffset', '2', '-i', dummyMp4,
          '-filter_complex',
          "[1:v]scale=iw*0.25:-1,format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(gt(pow(X-W/2,2)+pow(Y-H/2,2),pow(min(W,H)/2,2)),0,255)'[pip];[0:v][pip]overlay=W-w-20:H-h-20:eof_action=pass:enable='lte(t,10)'[vout];[0:a]volume='if(between(t,2,10),0.3,1)':eval=frame[a0];[1:a]adelay=2000|2000,volume=1[a1];[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]",
          '-map', '[vout]', '-map', '[aout]', '-c:v', 'libx264', '-c:a', 'aac', '-y', 'pip.mp4',
        ],
      ],
      [
        'core-service wav16k with -f wav',
        ['-hide_banner', '-loglevel', 'error', '-y', '-i', dummyMp4, '-vn', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', '-f', 'wav', 'stt.wav'],
      ],
      [
        'stdin/stdout pipe (-i - ... -)',
        ['-i', '-', '-f', 'wav', '-'],
      ],
    ];
    for (const [label, raw] of oaiyValidCases) {
      let built: string[] | null = null;
      let err = '';
      try {
        built = ffmpeg.buildRunCommandArgs('ffmpeg', raw);
      } catch (e) {
        err = e instanceof Error ? e.message : String(e);
      }
      const outToken = raw[raw.length - 1];
      const expectedOut = outToken === '-' ? '-' : path.resolve(tmpRoot, outToken);
      const outPos = built ? built.lastIndexOf(expectedOut) : -1;
      check(
        `Wave-4 allows legitimate OAIY workflow: ${label}`,
        built !== null &&
          outPos >= 2 &&
          built[outPos - 2] === '-protocol_whitelist' &&
          built[outPos - 1] === 'file,pipe',
        err || `built=${JSON.stringify(built)}`,
      );
    }

    // Concat list parser hardening: backslash/quote escapes & ENOENT fail-closed.
    const concatEscapes: Array<[string, string, RegExp]> = [
      ['backslash protocol escape', "ffconcat version 1.0\nfile http\\://169.254.169.254/\n", /disallowed quotes or backslashes/i],
      ['split single-quote escape', "ffconcat version 1.0\nfile 'http'://169.254.169.254/\n", /malformed quoting/i],
      ['single-quote backslash splice', "ffconcat version 1.0\nfile 'clip'\\''..'/etc/passwd'\n", /disallowed quotes or backslashes/i],
      ['backslash inside single quotes', "ffconcat version 1.0\nfile 'clip\\evil.mp4'\n", /disallowed quotes or backslashes/i],
      ['double-quoted entry', 'ffconcat version 1.0\nfile "clip.mp4"\n', /disallowed quotes or backslashes/i],
      ['unquoted whitespace', 'ffconcat version 1.0\nfile clip.mp4 extra\n', /disallowed quotes or backslashes/i],
      ['missing concat entry fails closed on ENOENT', "ffconcat version 1.0\nfile 'does-not-exist.mp4'\n", /could not be inspected/i],
    ];
    for (const [idx, [label, content, errPat]] of concatEscapes.entries()) {
      const f = path.join(tmpRoot, `concat-escape-${idx}.txt`);
      fs.writeFileSync(f, content);
      await expectThrows(
        `checkConcatList rejects ${label}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-f', 'concat', '-safe', '1', '-i', f, 'out.mp4'] }),
        errPat,
      );
    }

    // >4 KB padded `.mpd` (leading XML comment) MUST still be detected by inspectConfinedInput.
    const paddedMpd = path.join(tmpRoot, 'padded.mpd');
    const xmlPadding = `<!-- ${'A'.repeat(16 * 1024)} -->\n`;
    fs.writeFileSync(paddedMpd, `<?xml version="1.0"?>\n${xmlPadding}<MPD xmlns="urn:mpeg:dash:schema:mpd:2011"></MPD>\n`);
    await expectThrows(
      'runCommand rejects >4 KB comment-padded .mpd playlist',
      () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', paddedMpd, 'out.mp4'] }),
      /DASH\/MPD/i,
    );
    await expectThrows(
      'ffprobe rejects >4 KB comment-padded positional .mpd playlist',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: [paddedMpd] }),
      /DASH\/MPD/i,
    );

    // -----------------------------------------------------------------------
    // 1b-w5. Wave-5 FFmpeg/ffprobe, core.ts, and browser.ts hardening regressions
    // -----------------------------------------------------------------------
    // [P0] Comma-option protocol wrappers containing `=` MUST be rejected on inputs & outputs,
    // including when preceded by `-no<bool>`, `:stream_spec` booleans, or unknown flags.
    for (const [label, badArgs] of [
      ['http,a=b:// SSRF output', ['-i', dummyMp4, 'http,a=b://169.254.169.254/upload']],
      ['http,a=b:// SSRF input', ['-i', 'http,a=b://169.254.169.254/latest', 'out.mp4']],
      ['tcp,timeout=5:// SSRF output', ['-i', dummyMp4, 'tcp,timeout=5://127.0.0.1:6379']],
      ['tcp,timeout=5:// SSRF input', ['-i', 'tcp,timeout=5://127.0.0.1:6379', 'out.mp4']],
      ['chained -nohide_banner + http,a=b://', ['-i', dummyMp4, '-nohide_banner', 'http,a=b://169.254.169.254/upload']],
      ['chained -bitexact:v + tcp,timeout=5://', ['-i', dummyMp4, '-bitexact:v', 'tcp,timeout=5://127.0.0.1:6379']],
      ['chained unknown flag + http,a=b://', ['-i', dummyMp4, '-unknown_future_flag', 'http,a=b://169.254.169.254/upload']],
      ['chained unknown flag + http,a=b:// + -y', ['-i', dummyMp4, '-unknown_future_flag', 'http,a=b://169.254.169.254/upload', '-y']],
      ['single-char scheme comma wrapper a,b=c://', ['-i', dummyMp4, 'a,b=c://169.254.169.254/upload']],
    ] as Array<[string, string[]]>) {
      await expectThrows(
        `Wave-5 rejects ${label}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: badArgs }),
        /disallowed protocol\/URI scheme/i,
      );
    }

    // Filtergraph with comma before colon (`hflip,scale=640:480`) MUST still work under confinement!
    const hflipArgs = ffmpeg.buildRunCommandArgs('ffmpeg', ['-i', dummyMp4, '-vf', 'hflip,scale=640:480', 'hflip.mp4']);
    const hflipOut = path.resolve(tmpRoot, 'hflip.mp4');
    const hflipIdx = hflipArgs.indexOf(hflipOut);
    check(
      'Wave-5 preserves legitimate -vf hflip,scale=640:480 filtergraph',
      hflipArgs.includes('hflip,scale=640:480') &&
        hflipIdx >= 2 &&
        hflipArgs[hflipIdx - 2] === '-protocol_whitelist' &&
        hflipArgs[hflipIdx - 1] === 'file,pipe',
      `args=${JSON.stringify(hflipArgs)}`,
    );

    // [P0] `-no<bool>`, `:stream_spec` booleans, new 0-arg flags, and unknown flags before positional output
    // MUST NOT swallow the output or omit `-protocol_whitelist file,pipe`.
    for (const flagBeforeOut of [
      '-nohide_banner',
      '-noy',
      '-non',
      '-nore',
      '-nobenchmark',
      '-noauto_conversion_filters',
      '-noprint_graphs',
      '-auto_conversion_filters',
      '-print_graphs',
      '-bitexact:v',
      '-nobitexact:v',
      '-autorotate:v',
      '-autoscale:v',
      '-fix_sub_duration:s',
      '-unknown_future_bool',
    ]) {
      const built = ffmpeg.buildRunCommandArgs('ffmpeg', ['-i', dummyMp4, flagBeforeOut, 'guarded-out.mp4']);
      const expected = path.resolve(tmpRoot, 'guarded-out.mp4');
      const pos = built.lastIndexOf(expected);
      check(
        `Wave-5 ${flagBeforeOut} before output preserves -protocol_whitelist file,pipe`,
        pos >= 2 && built[pos - 2] === '-protocol_whitelist' && built[pos - 1] === 'file,pipe',
        `built=${JSON.stringify(built)}`,
      );
    }

    // [P1] Block file-writing flags: `-print_graphs_file`, `ffprobe -o`, `ffprobe -output_file` (with/without `:spec`).
    for (const [cmd, badArgs] of [
      ['ffmpeg', ['-i', dummyMp4, '-print_graphs_file', 'graph.txt', 'out.mp4']],
      ['ffmpeg', ['-i', dummyMp4, '-print_graphs_file:v', 'graph.txt', 'out.mp4']],
      ['ffmpeg', ['-i', dummyMp4, '-o', 'out.txt', 'out.mp4']],
      ['ffmpeg', ['-i', dummyMp4, '-output_file', 'out.txt', 'out.mp4']],
      ['ffprobe', ['-o', '/oaiy/existing.db', dummyMp4]],
      ['ffprobe', ['-o:v', '/oaiy/existing.db', dummyMp4]],
      ['ffprobe', ['-output_file', '/oaiy/existing.db', dummyMp4]],
      ['ffprobe', ['-output_file:0', '/oaiy/existing.db', dummyMp4]],
      ['ffprobe', ['-print_graphs_file', '/oaiy/graph.txt', dummyMp4]],
    ] as Array<['ffmpeg' | 'ffprobe', string[]]>) {
      await expectThrows(
        `Wave-5 refuses ${cmd} ${badArgs.join(' ')}`,
        () => ffmpeg.runCommand({ command: cmd, args: badArgs }),
        /not allowed in server mode/i,
      );
    }

    // [P1] Bare relative positional outputs confined to TMP_ROOT; path traversal, secret store, and symlink escapes refused.
    for (const [label, badOut, errPat] of [
      ['relative upward traversal ../escape.mp4', '../escape.mp4', /upward \(\.\.\) path/i],
      ['nested upward traversal sub/../../escape.mp4', 'sub/../../escape.mp4', /upward \(\.\.\) path/i],
      ['virtual secret store /oaiy/secrets.json', '/oaiy/secrets.json', /secret store is not allowed/i],
    ] as Array<[string, string, RegExp]>) {
      await expectThrows(
        `Wave-5 refuses positional output ${label}`,
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, badOut] }),
        errPat,
      );
    }

    // ffmpeg reads the ONE argument after `--` as an output file whatever it begins with. A name
    // beginning with `-` was no positional and no known flag, passed through unread, and was
    // written wherever it pointed. It is confined as any positional output is.
    for (const [label, afterDashes, errPat] of [
      ['-a/../../../outside.raw', ['-a/../../../outside.raw'], /upward \(\.\.\) path/i],
      ['-a/../../../outside.raw before the input', ['-a/../../../outside.raw', '-i', dummyMp4], /upward \(\.\.\) path/i],
      ['../escape.mp4', ['../escape.mp4'], /upward \(\.\.\) path/i],
      ['/oaiy/secrets.json', ['/oaiy/secrets.json'], /secret store is not allowed/i],
    ] as Array<[string, string[], RegExp]>) {
      await expectThrows(
        `Wave-6 refuses the output named after \`--\`: ${label}`,
        async () => ffmpeg.buildRunCommandArgs('ffmpeg', ['-y', '-f', 'u8', '-c:a', 'pcm_u8', '--', ...afterDashes]),
        errPat,
      );
    }
    {
      const built = ffmpeg.buildRunCommandArgs('ffmpeg', ['-i', dummyMp4, '-y', '--', '-dashed-name.mp4']);
      const expected = path.resolve(tmpRoot, '-dashed-name.mp4');
      const pos = built.lastIndexOf(expected);
      check(
        'Wave-6 an output named after `--` is resolved inside TMP_ROOT, behind the protocol whitelist',
        pos >= 3 && built[pos - 1] === '--' && built[pos - 3] === '-protocol_whitelist' && built[pos - 2] === 'file,pipe' && !built.includes('-dashed-name.mp4'),
        `built=${JSON.stringify(built)}`,
      );
      const last = ffmpeg.buildRunCommandArgs('ffmpeg', ['-i', dummyMp4, 'out.mp4', '--']);
      check('Wave-6 a last `--` names no output and is dropped', !last.includes('--'), `built=${JSON.stringify(last)}`);
    }

    // Directory symlink (junction on Windows, dir symlink on POSIX) escaping ALLOWED_ROOTS MUST be refused on relative output.
    const outsideDir = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-cli-outside-'));
    try {
      const escapeLinkDir = path.join(tmpRoot, 'escape-dir-link');
      const dataLinkDir = path.join(tmpRoot, 'data-dir-link');
      const dirLinkType = process.platform === 'win32' ? 'junction' : 'dir';
      fs.symlinkSync(outsideDir, escapeLinkDir, dirLinkType);
      fs.symlinkSync(dataRoot, dataLinkDir, dirLinkType);

      await expectThrows(
        'Wave-5 refuses relative positional output through escaping directory symlink',
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, 'escape-dir-link/pwn.mp4'] }),
        /symlink target escapes the server fs sandbox/i,
      );
      await expectThrows(
        'Wave-5 refuses relative positional output after unknown flag through escaping directory symlink',
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, '-unknown_opt', 'escape-dir-link/pwn.mp4', '-y'] }),
        /symlink target escapes the server fs sandbox/i,
      );
      await expectThrows(
        'Wave-5 refuses relative positional output pointing to secret store via directory symlink',
        () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, 'data-dir-link/secrets.json'] }),
        /secret store is not allowed/i,
      );

      // Test dangling file symlink escape where OS permits unprivileged file symlinks.
      const danglingLink = path.join(tmpRoot, 'dangling-out.mp4');
      let createdFileSymlink = false;
      try {
        fs.symlinkSync(path.join(outsideDir, 'new-escaped.mp4'), danglingLink, 'file');
        createdFileSymlink = true;
      } catch (e) {
        if ((e as NodeJS.ErrnoException)?.code !== 'EPERM') throw e;
      }
      if (createdFileSymlink) {
        await expectThrows(
          'Wave-5 refuses relative positional output through dangling file symlink',
          () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', dummyMp4, 'dangling-out.mp4'] }),
          /symlink target escapes the server fs sandbox/i,
        );
      }
    } finally {
      fs.rmSync(outsideDir, { recursive: true, force: true });
    }

    // [P1] >256 KiB padded `.mpd` manifest refused (1 MiB INSPECT_PROBE_BYTES) + excessive `-probesize`/`-formatprobesize`/`-analyzeduration` refused.
    const bigPaddedMpd = path.join(tmpRoot, 'padded-320k.mpd');
    fs.writeFileSync(
      bigPaddedMpd,
      `<?xml version="1.0"?>\n<!-- ${'B'.repeat(320 * 1024)} -->\n<MPD xmlns="urn:mpeg:dash:schema:mpd:2011"></MPD>\n`,
    );
    await expectThrows(
      'Wave-5 ffmpeg rejects >256 KiB (320 KiB) comment-padded .mpd manifest',
      () => ffmpeg.runCommand({ command: 'ffmpeg', args: ['-i', bigPaddedMpd, 'out.mp4'] }),
      /DASH\/MPD/i,
    );
    await expectThrows(
      'Wave-5 ffprobe rejects >256 KiB (320 KiB) comment-padded .mpd manifest',
      () => ffmpeg.runCommand({ command: 'ffprobe', args: [bigPaddedMpd] }),
      /DASH\/MPD/i,
    );
    for (const [cmd, badArgs] of [
      ['ffmpeg', ['-probesize', '5000000', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-probesize', '2M', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-probesize:v', '2097152', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-probesize', '0x200000', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-formatprobesize', '2097152', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-formatprobesize', '2MiB', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-analyzeduration', '999999999999', '-i', dummyMp4, 'out.mp4']],
      ['ffmpeg', ['-analyzeduration', 'bad', '-i', dummyMp4, 'out.mp4']],
      ['ffprobe', ['-probesize', '5000000', dummyMp4]],
      ['ffprobe', ['-formatprobesize', '2M', dummyMp4]],
      ['ffprobe', ['-analyzeduration', '999999999999', dummyMp4]],
    ] as Array<['ffmpeg' | 'ffprobe', string[]]>) {
      await expectThrows(
        `Wave-5 rejects excessive probe option ${cmd} ${badArgs.join(' ')}`,
        () => ffmpeg.runCommand({ command: cmd, args: badArgs }),
        /not allowed in server mode/i,
      );
    }
    const okProbeBuilt = ffmpeg.buildRunCommandArgs('ffmpeg', [
      '-probesize',
      '524288',
      '-formatprobesize',
      '1M',
      '-analyzeduration',
      '5000000',
      '-i',
      dummyMp4,
      'probe-ok.mp4',
    ]);
    check(
      'Wave-5 allows bounded -probesize / -formatprobesize / -analyzeduration within 1 MiB cap',
      okProbeBuilt.includes('524288') && okProbeBuilt.includes('1M') && okProbeBuilt.includes('5000000'),
      `built=${JSON.stringify(okProbeBuilt)}`,
    );

    const { invoke } = await import('../src/node-host/core');

    // Folder Input: its patterns, its sub-folders and its most files are the ones it was given. Every entry was
    // returned whatever was asked, sub-folders among the files, and the step that read them failed on a folder.
    {
      // (not in the system's temp folder: on Linux that is /tmp, and a run's /tmp/… is its own temp folder, so never outside it)
      const outside = fs.mkdtempSync(path.join(path.dirname(fileURLToPath(import.meta.url)), 'oaiy-cli-list-'));
      const pictures = path.join(tmpRoot, 'pictures');
      fs.mkdirSync(path.join(pictures, 'sub', 'deep'), { recursive: true });
      for (const name of ['a.png', 'b.txt', 'd.JPG', 'e10.png', 'e9.png', '.hidden.png', 'sub/f.png', 'sub/deep/g.png']) {
        fs.writeFileSync(path.join(pictures, name), 'four');
      }
      type Listed = { name: string; path: string; nameWithoutExt: string; ext: string; size: number; modifiedAt: string; isDirectory: boolean };
      const list = async (args: Record<string, unknown>) => (await invoke('plugin:oaiy-filesystem|list_folder', { path: pictures, ...args })) as Listed[];
      const names = async (args: Record<string, unknown>) => (await list(args)).map((f) => f.name).join(' ');
      try {
        const all = await names({ recursive: false, includePatterns: ['*'], maxFiles: 100 });
        check('list_folder gives files, not sub-folders, in the order a person reads them', all === '.hidden.png a.png b.txt d.JPG e9.png e10.png', all);
        const matched = await names({ recursive: false, includePatterns: ['*.png', '*.jpg'], maxFiles: 100 });
        check('list_folder keeps the names its patterns fit, whatever their case', matched === '.hidden.png a.png d.JPG e9.png e10.png', matched);
        const one = await names({ recursive: false, includePatterns: 'e?.png, *.txt', maxFiles: 100 });
        check('list_folder reads patterns separated by commas, and ? as one letter', one === 'b.txt e9.png', one);
        const left = await names({ recursive: false, includePatterns: ['*.png'], excludePatterns: ['.*', 'e*'], maxFiles: 100 });
        check('list_folder leaves out what is excluded', left === 'a.png', left);
        const deep = await names({ recursive: true, includePatterns: ['*.png'], excludePatterns: ['.*'], maxFiles: 100 });
        check('list_folder goes into sub-folders when asked, a folder before what is in it', deep === 'a.png e9.png e10.png f.png g.png', deep);
        const under = await names({ recursive: true, includePatterns: ['sub/*.png'], maxFiles: 100 });
        check('a pattern with a folder in it is matched from the folder listed', under === 'f.png g.png', under);
        const any = await names({ recursive: true, includePatterns: ['**/*.txt'], maxFiles: 100 });
        check('**/ means any folder, the one listed included', any === 'b.txt', any);
        const few = await names({ recursive: true, includePatterns: ['*.png'], maxFiles: 2 });
        check('list_folder stops at the most files asked for', few === '.hidden.png a.png', few);
        const [a] = await list({ recursive: false, includePatterns: ['a.png'], maxFiles: 1 });
        check(
          'list_folder says what Folder Input promises of a file',
          a.nameWithoutExt === 'a' && a.ext === 'png' && a.size === 4 && a.isDirectory === false && !Number.isNaN(Date.parse(a.modifiedAt)) && a.path === path.join(pictures, 'a.png').replace(/\\/g, '/'),
          JSON.stringify(a),
        );

        // (nothing outside the run's folders is listed, by a link or by name)
        fs.writeFileSync(path.join(outside, 'private.png'), 'x');
        fs.symlinkSync(outside, path.join(pictures, 'sub', 'link'), process.platform === 'win32' ? 'junction' : 'dir');
        const linked = await names({ recursive: true, includePatterns: ['*.png'], maxFiles: 100 });
        check('list_folder does not follow a link', !linked.includes('private'), linked);
        fs.writeFileSync(path.join(dataRoot, 'secrets.json'), '{}');
        const own = ((await invoke('plugin:oaiy-filesystem|list_folder', { path: '/oaiy', recursive: false, includePatterns: ['*'], maxFiles: 100 })) as Listed[]).map((f) => f.name);
        check('list_folder does not list the secret store to a confined run', !own.includes('secrets.json'), own.join(' '));

        // A confined run refused a file is told what it may use and what to do, in words a person can read. The words
        // reach whoever started the run, who may be outside: the home folder, which has the account's name, is `~`.
        const target = path.join(outside, 'private.png');
        const homes = { HOME: process.env.HOME, USERPROFILE: process.env.USERPROFILE };
        process.env.HOME = process.env.USERPROFILE = sandbox;
        for (const [step, args] of [
          ['read_file', { path: target, readAs: 'text' }],
          ['write_file', { path: path.join(outside, 'new.txt'), content: 'x', contentType: 'text' }],
          ['list_folder', { path: outside, recursive: false, includePatterns: ['*'], maxFiles: 10 }],
        ] as Array<[string, Record<string, unknown>]>) {
          let said = '';
          try {
            await invoke(`plugin:oaiy-filesystem|${step}`, args);
          } catch (e) {
            said = (e as Error).message;
          }
          check(
            `${step} outside a confined run's folders says which folder it may use, and how to use files from elsewhere`,
            said.includes("may only use the flow's own files") && said.includes(`in ~${path.sep}data or ~${path.sep}tmp. It`) && !said.includes(dataRoot) && said.includes(String(args.path)) && said.includes('copy them there, or run the flow with the oaiy command') && said.includes('outside the server fs sandbox'),
            said,
          );
        }
        for (const [name, was] of Object.entries(homes)) {
          if (was === undefined) delete process.env[name];
          else process.env[name] = was;
        }
        check('and writes nothing there', !fs.existsSync(path.join(outside, 'new.txt')));
      } finally {
        fs.rmSync(path.join(dataRoot, 'secrets.json'), { force: true });
        fs.rmSync(outside, { recursive: true, force: true });
      }
    }

    // Base64 is what is base64. Text in a step set to Base64 (File Write's old default, in flows already saved) was
    // decoded all the same: Node drops what is not base64 in silence, and the file was unreadable bytes.
    {
      const file = path.join(tmpRoot, 'written.bin');
      const written = async (content: string, contentType: string) => {
        await invoke('plugin:oaiy-filesystem|write_file', { path: file, content, contentType });
        return fs.readFileSync(file);
      };
      const bytes = Buffer.from(Array.from({ length: 200 }, (_, i) => (i * 7) % 256));
      const b64 = bytes.toString('base64');
      for (const [label, content] of [
        ['a data URL', `data:image/png;base64,${b64}`],
        ['base64', b64],
        ['base64 in lines of 76', b64.replace(/(.{76})/g, '$1\r\n')],
        ['a long base64 without its padding', b64.replace(/=+$/, '')],
        ['a long URL-safe base64', b64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')],
      ]) {
        check(`write_file as base64 decodes ${label}`, bytes.equals(await written(content, 'base64')));
      }
      for (const [label, content] of [
        ['a sentence', 'Meeting notes: Sam said hello, and that the café opens at 9.'],
        ['words with no punctuation, a multiple of four letters long', 'Meeting notes Sam said hello all'],
        ['a word', 'Hello'],
        ['several short lines', 'milk\neggs\nbeer\n'],
        ['JSON', '{"a":1}'],
      ]) {
        const got = (await written(content, 'base64')).toString('utf-8');
        check(`write_file as base64 writes ${label} as the text it is`, got === content, JSON.stringify(got));
      }
      check('write_file as text writes a data URL as it is', (await written(`data:image/png;base64,${b64}`, 'text')).toString('utf-8') === `data:image/png;base64,${b64}`);
    }

    // [P2] core.ts: calculateFileChunks OOM & NaN/invalid guards + http_request AbortListener cleanup.
    const chunkFile = path.join(tmpRoot, 'chunk-sample.bin');
    fs.writeFileSync(chunkFile, Buffer.alloc(150_000, 0x61));

    for (const [label, chunkArgs, errPat] of [
      ['NaN chunkSize', { path: chunkFile, chunkSize: Number.NaN }, /chunkSize must be a finite positive/i],
      ['string NaN chunkSize', { path: chunkFile, chunkSize: 'not-a-number' }, /chunkSize must be a finite positive/i],
      ['zero chunkSize', { path: chunkFile, chunkSize: 0 }, /chunkSize must be a finite positive/i],
      ['negative chunkSize', { path: chunkFile, chunkSize: -100 }, /chunkSize must be a finite positive/i],
      ['Infinity chunkSize', { path: chunkFile, chunkSize: Number.POSITIVE_INFINITY }, /chunkSize must be a finite positive/i],
      ['NaN overlap', { path: chunkFile, chunkSize: 1024, overlap: Number.NaN }, /overlap must be a non-negative finite/i],
      ['negative overlap', { path: chunkFile, chunkSize: 1024, overlap: -1 }, /overlap must be a non-negative finite/i],
      ['Infinity overlap', { path: chunkFile, chunkSize: 1024, overlap: Number.POSITIVE_INFINITY }, /overlap must be a non-negative finite/i],
      ['overlap >= chunkSize', { path: chunkFile, chunkSize: 100, overlap: 100 }, /overlap .* must be less than chunkSize/i],
      ['OOM >100k chunks', { path: chunkFile, chunkSize: 1, overlap: 0 }, /max 100000|maximum chunk count/i],
    ] as Array<[string, Record<string, unknown>, RegExp]>) {
      await expectThrows(
        `Wave-5 calculateFileChunks rejects ${label}`,
        () => invoke('plugin:oaiy-filesystem|calculate_file_chunks', chunkArgs),
        errPat,
      );
    }
    const validChunks = await invoke<Array<{ start: number; length: number; index: number; total: number }>>(
      'plugin:oaiy-filesystem|calculate_file_chunks',
      { path: chunkFile, chunkSize: 60_000, overlap: 10_000 },
    );
    check(
      'Wave-5 calculateFileChunks computes valid overlapping chunks cleanly',
      validChunks.length === 3 &&
        validChunks[0].start === 0 &&
        validChunks[0].length === 60_000 &&
        validChunks[1].start === 50_000 &&
        validChunks[2].start === 100_000 &&
        validChunks[2].length === 50_000,
      `chunks=${JSON.stringify(validChunks)}`,
    );

    // Verify http_request cleans up its AbortSignal listener in finally (both success and error paths).
    const testServer = http.createServer((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end('ok');
    });
    await new Promise<void>((resolve) => testServer.listen(0, '127.0.0.1', resolve));
    const srvAddr = testServer.address();
    const srvPort = typeof srvAddr === 'object' && srvAddr ? srvAddr.port : 0;
    const prevAllowLocal = process.env.OAIY_HTTP_ALLOW_LOCAL;
    try {
      process.env.OAIY_HTTP_ALLOW_LOCAL = '1';
      const sharedAc = new AbortController();
      for (let k = 0; k < 5; k++) {
        const res = await invoke<{ status: number; body: string }>('http_request', {
          url: `http://127.0.0.1:${srvPort}/`,
          method: 'GET',
          signal: sharedAc.signal,
        });
        assert.equal(res.status, 200);
      }
      const listenersAfterOk = getEventListeners(sharedAc.signal, 'abort').length;
      check(
        'Wave-5 http_request removes AbortSignal listener after successful requests',
        listenersAfterOk === 0,
        `leakedListeners=${listenersAfterOk}`,
      );
      // Error path (disallowed SSRF target when allow_local off) must also remove listener.
      delete process.env.OAIY_HTTP_ALLOW_LOCAL;
      await expectThrows(
        'Wave-5 http_request rejects loopback under confinement',
        () =>
          invoke('http_request', {
            url: `http://127.0.0.1:${srvPort}/`,
            method: 'GET',
            signal: sharedAc.signal,
          }),
        /blocked|refused|failed/i,
      );
      const listenersAfterErr = getEventListeners(sharedAc.signal, 'abort').length;
      check(
        'Wave-5 http_request removes AbortSignal listener after rejected request',
        listenersAfterErr === 0,
        `leakedListeners=${listenersAfterErr}`,
      );
    } finally {
      if (prevAllowLocal === undefined) delete process.env.OAIY_HTTP_ALLOW_LOCAL;
      else process.env.OAIY_HTTP_ALLOW_LOCAL = prevAllowLocal;
      await new Promise<void>((resolve) => testServer.close(() => resolve()));
    }

    // [P2] browser.ts: maxSessions TOCTOU race, unconditional headless: true, and clamped cancellable settleMs.
    const browserMod = await import('../src/node-host/browser');
    check(
      'Wave-5 clampSettleMs bounds invalid/negative/huge values to [0, 30_000]',
      browserMod.clampSettleMs(undefined) === 0 &&
        browserMod.clampSettleMs(Number.NaN) === 0 &&
        browserMod.clampSettleMs(Number.POSITIVE_INFINITY) === 0 &&
        browserMod.clampSettleMs(-50) === 0 &&
        browserMod.clampSettleMs(250) === 250 &&
        browserMod.clampSettleMs(999_999_999) === browserMod.MAX_SETTLE_MS,
    );

    const launchCalls: Array<Record<string, unknown>> = [];
    const mockLauncher = {
      async launch(opts: Record<string, unknown>) {
        launchCalls.push(opts);
        // Artificial delay simulates slow Chromium startup so concurrent createSession calls overlap.
        await new Promise((r) => setTimeout(r, 40));
        return {
          async newContext() {
            return {
              async route() {},
              async routeWebSocket() {},
              async addCookies() {},
              async newPage() {
                return {
                  once() {},
                  async goto() {
                    return { status: () => 200 };
                  },
                  async title() {
                    return 'Mock';
                  },
                  url() {
                    return 'https://8.8.8.8/';
                  },
                };
              },
              async close() {},
            };
          },
          async close() {},
        };
      },
    };
    const prevMaxSessions = process.env.OAIY_BROWSER_MAX_SESSIONS;
    browserMod._setChromiumLauncherForTest(mockLauncher);
    try {
      process.env.OAIY_BROWSER_MAX_SESSIONS = '1';
      // Race 3 concurrent createSession({ config: { headless: false } }) calls against maxSessions=1.
      const raced = await Promise.allSettled([
        browserMod.createSession({ config: { headless: false } }),
        browserMod.createSession({ config: { headless: false } }),
        browserMod.createSession({ config: { headless: false } }),
      ]);
      const fulfilled = raced.filter((r): r is PromiseFulfilledResult<{ id: string }> => r.status === 'fulfilled');
      const rejected = raced.filter((r): r is PromiseRejectedResult => r.status === 'rejected');
      check(
        'Wave-5 browser createSession prevents maxSessions TOCTOU race across concurrent launches',
        fulfilled.length === 1 &&
          rejected.length === 2 &&
          rejected.every((r) => /too many open sessions/i.test(String(r.reason))),
        `fulfilled=${fulfilled.length} rejected=${rejected.length}`,
      );
      check(
        'Wave-5 browser createSession enforces headless: true even when config.headless === false',
        launchCalls.length === 1 && launchCalls[0].headless === true,
        `launchCalls=${JSON.stringify(launchCalls)}`,
      );

      // Verify unbounded settleMs is cancelled immediately when session is closed or AbortSignal fires.
      const sessionId = fulfilled[0].value.id;
      const gotoAc = new AbortController();
      const t0 = Date.now();
      const gotoPromise = browserMod.goto({
        sessionId,
        url: 'https://8.8.8.8/',
        options: { settleMs: 600_000, signal: gotoAc.signal },
      });
      setTimeout(() => gotoAc.abort(), 30);
      await expectThrows(
        'Wave-5 browser goto settleMs cancels promptly on AbortSignal',
        () => gotoPromise,
        /settle wait aborted/i,
      );
      check('Wave-5 browser goto AbortSignal cancel completes in <2s', Date.now() - t0 < 2000, `elapsed=${Date.now() - t0}ms`);

      const t1 = Date.now();
      const gotoClosePromise = browserMod.goto({
        sessionId,
        url: 'https://8.8.8.8/',
        options: { settleMs: 600_000 },
      });
      setTimeout(() => {
        void browserMod.close({ sessionId });
      }, 30);
      await expectThrows(
        'Wave-5 browser goto settleMs cancels promptly when session closes',
        () => gotoClosePromise,
        /settle wait aborted/i,
      );
      check('Wave-5 browser goto close() cancel completes in <2s', Date.now() - t1 < 2000, `elapsed=${Date.now() - t1}ms`);
    } finally {
      await browserMod.closeAll();
      browserMod._setChromiumLauncherForTest(null);
      if (prevMaxSessions === undefined) delete process.env.OAIY_BROWSER_MAX_SESSIONS;
      else process.env.OAIY_BROWSER_MAX_SESSIONS = prevMaxSessions;
    }

    // -----------------------------------------------------------------------
    // 1c. ScriptHost early-death respawn cap & backoff (P1 #7)
    // -----------------------------------------------------------------------
    const { ScriptHost } = await import('../src/zipp/script-host');
    const crashWorker = path.join(sandbox, 'crash-worker.mjs');
    fs.writeFileSync(crashWorker, 'process.exit(2);\n');
    const fakeArtifact = {
      module: {} as WebAssembly.Module,
      scriptWorkerEntry: crashWorker,
      workflowWorkerEntry: crashWorker,
      identity: {
        name: 'zipp' as const,
        release: 'test',
        version: '0.0.0',
        revision: '0',
        variant: 'test',
        bundle: 'test',
        wasmSha256: '0'.repeat(64),
        glueSha256: '0'.repeat(64),
        languages: ['javascript'],
      },
    };
    const crashHost = new ScriptHost(fakeArtifact, {
      keepWarm: true,
      maxRespawnFailures: 3,
      respawnBackoffMs: 15,
    });
    try {
      await crashHost.warm().catch(() => undefined);
      // Wait long enough for 2 backoff retries (15 ms + 30 ms) plus margin;
      // if respawn storm were uncapped, instance would keep climbing indefinitely.
      await new Promise((r) => setTimeout(r, 350));
      const instancesAtCap = crashHost.instance;
      check(
        'ScriptHost stops keepWarm auto-respawning after maxRespawnFailures early deaths',
        instancesAtCap === 3,
        `instance=${instancesAtCap}`,
      );
      await new Promise((r) => setTimeout(r, 150));
      check(
        'ScriptHost does not spawn further workers after stopping auto-respawn',
        crashHost.instance === instancesAtCap,
        `instance=${crashHost.instance} expected=${instancesAtCap}`,
      );
      // Next job lazily attempts a spawn and reports host error instead of hanging.
      const lazyResp = await crashHost.run({ v: 1, jobs: [{ id: 'j1', mode: 'program', source: '1' }] });
      check(
        'ScriptHost lazily retries spawn on next job after auto-respawn pause',
        'results' in lazyResp && lazyResp.results[0]?.ok === false && lazyResp.results[0]?.errorKind === 'host' && crashHost.instance === 4,
        `resp=${JSON.stringify(lazyResp)} instance=${crashHost.instance}`,
      );
    } finally {
      await crashHost.shutdown();
    }

    // -----------------------------------------------------------------------
    // 1d. flow-io.ts zip-bomb & entry-count caps (P2 #14)
    // -----------------------------------------------------------------------
    const { zipSync, strToU8 } = await import('fflate');
    const { loadFlowFile } = await import('../src/flow-io');

    // Too many entries (> 512) rejected.
    const manyEntries: Record<string, Uint8Array> = {
      'manifest.json': strToU8(JSON.stringify({ name: 'many', entryFlow: 'flow.json' })),
      'flow.json': strToU8(JSON.stringify({ nodes: [], edges: [] })),
    };
    for (let i = 0; i < 520; i++) manyEntries[`extra-${i}.txt`] = strToU8('x');
    const manyZipPath = path.join(sandbox, 'many.oaiy');
    fs.writeFileSync(manyZipPath, zipSync(manyEntries));
    await expectThrows(
      'loadFlowFile rejects .oaiy package with >512 entries',
      async () => loadFlowFile(manyZipPath),
      /maximum entry count/i,
    );

    // Highly-compressible >32 MiB JSON zip bomb rejected without OOM.
    const bombJson = `"${'A'.repeat(33 * 1024 * 1024)}"`;
    const bombZipPath = path.join(sandbox, 'bomb.oaiy');
    fs.writeFileSync(
      bombZipPath,
      zipSync({
        'manifest.json': strToU8(JSON.stringify({ name: 'bomb', entryFlow: 'flow.json' })),
        'flow.json': strToU8(bombJson),
      }),
    );
    await expectThrows(
      'loadFlowFile rejects .oaiy package exceeding 32 MiB uncompressed JSON cap',
      async () => loadFlowFile(bombZipPath),
      /maximum uncompressed JSON size/i,
    );

    // Non-.json entries are skipped by the filter while valid JSON package loads cleanly.
    const goodPkgPath = path.join(sandbox, 'good.oaiy');
    fs.writeFileSync(
      goodPkgPath,
      zipSync({
        'manifest.json': strToU8(JSON.stringify({ id: 'pkg-1', name: 'Good', entryFlow: 'flow.json' })),
        'flow.json': strToU8(JSON.stringify({ nodes: [], edges: [] })),
        'assets/huge.bin': new Uint8Array(64 * 1024),
      }),
    );
    const loadedPkg = loadFlowFile(goodPkgPath);
    check('loadFlowFile loads valid .oaiy package while skipping non-JSON entries', loadedPkg.name === 'Good' && loadedPkg.package?.id === 'pkg-1');

    // -----------------------------------------------------------------------
    // 1e. zipp/profile.ts block-hoisted var & Annex-B function detection (P2 #15)
    // -----------------------------------------------------------------------
    const { scanTopLevelDeclarations, parseScriptProfile, sha256Hex } = await import('../src/zipp/profile');
    const hoistedCases: Array<[string, string, string]> = [
      ['BlockStatement var', '{ var host = 1; }', 'host'],
      ['IfStatement consequent var', 'if (true) { var __emit = 1; }', '__emit'],
      ['IfStatement alternate Annex-B function', 'if (false) {} else { function __replies() {} }', '__replies'],
      ['ForStatement init var', 'for (var host = 0; host < 1; host++) {}', 'host'],
      ['ForInStatement left var', 'for (var __oaiyConsole in {}) {}', '__oaiyConsole'],
      ['ForOfStatement left destructuring var', 'for (var { host } of []) {}', 'host'],
      ['WhileStatement body var', 'while (false) var host = 1;', 'host'],
      ['DoWhileStatement body var', 'do { var __emit = 1; } while (false);', '__emit'],
      ['SwitchStatement case var', 'switch (1) { case 1: var host = 1; break; }', 'host'],
      ['TryStatement catch var', 'try {} catch (e) { var __replies = 1; }', '__replies'],
      ['TryStatement finally Annex-B function', 'try {} finally { function host() {} }', 'host'],
      ['LabeledStatement var', 'lbl: var host = 1;', 'host'],
      ['WithStatement var', 'with ({}) { var __emit = 1; }', '__emit'],
    ];
    for (const [label, preamble, forbidden] of hoistedCases) {
      const decls = scanTopLevelDeclarations(preamble);
      check(`scanTopLevelDeclarations collects ${label}`, decls.names.includes(forbidden) && !decls.lexical.includes(forbidden), `decls=${JSON.stringify(decls)}`);
      await expectThrows(
        `parseScriptProfile rejects ${label}`,
        async () => parseScriptProfile({ v: 1, preamble, preambleSha256: sha256Hex(preamble) }),
        new RegExp(`declares "${forbidden}"`),
      );
    }

    // Block-scoped let/const/class and vars inside functions/classes MUST NOT be treated as top-level.
    const scopedDecls = scanTopLevelDeclarations(
      '{ let host = 1; const __emit = 2; class __replies {} } function ok() { var host = 1; function __emit() {} } class C { m() { var __oaiyConsole = 1; } }',
    );
    check(
      'scanTopLevelDeclarations ignores block-scoped lexicals and function/class-scoped vars',
      scopedDecls.names.join(',') === 'ok,C' && scopedDecls.lexical.join(',') === 'C',
      `decls=${JSON.stringify(scopedDecls)}`,
    );

    // -----------------------------------------------------------------------
    // 2. Lexer-aware normalizeSql() (P2-6)
    // -----------------------------------------------------------------------
    const cases: Array<[string, string, string]> = [
      ['basic positional', 'SELECT * FROM t WHERE a = $1 AND b = $2', 'SELECT * FROM t WHERE a = ?1 AND b = ?2'],
      ['multi-digit positional', 'SELECT $10, $2', 'SELECT ?10, ?2'],
      ['single-quoted literal untouched', "SELECT '$1', 'cost $100', $1", "SELECT '$1', 'cost $100', ?1"],
      ['escaped single quote inside string', "SELECT 'it''s $1 here', $2", "SELECT 'it''s $1 here', ?2"],
      ['double-quoted identifier untouched', 'SELECT "$1", "a""$2" FROM t WHERE x = $1', 'SELECT "$1", "a""$2" FROM t WHERE x = ?1'],
      ['backtick-quoted identifier untouched', 'SELECT `$1`, `a``$2` FROM t WHERE x = $1', 'SELECT `$1`, `a``$2` FROM t WHERE x = ?1'],
      ['bracket-quoted identifier untouched', 'SELECT [$1], [col $2] FROM t WHERE x = $1', 'SELECT [$1], [col $2] FROM t WHERE x = ?1'],
      ['line comment untouched', 'SELECT $1 -- ignore $2\n + $3', 'SELECT ?1 -- ignore $2\n + ?3'],
      ['block comment untouched', 'SELECT /* ignore $1 */ $2 /* and $3 */', 'SELECT /* ignore $1 */ ?2 /* and $3 */'],
      ['trailing identifier boundary preserved', 'SELECT $1name, $2_id, $3$x, $4', 'SELECT $1name, $2_id, $3$x, ?4'],
      ['leading identifier boundary preserved', 'SELECT col$1, v$2 FROM t WHERE id = $1', 'SELECT col$1, v$2 FROM t WHERE id = ?1'],
      ['json path preserved', "SELECT json_extract(doc, '$.items[0]'), $.x FROM t WHERE id = $1", "SELECT json_extract(doc, '$.items[0]'), $.x FROM t WHERE id = ?1"],
    ];
    for (const [label, input, expected] of cases) {
      const got = normalizeSql(input);
      check(`normalizeSql: ${label}`, got === expected, `got=${JSON.stringify(got)} expected=${JSON.stringify(expected)}`);
    }

    // End-to-end Database test with $1 inside a string literal + real $1 bind parameter
    const db = await Database.load(':memory:');
    try {
      await db.execute('CREATE TABLE notes (id INTEGER PRIMARY KEY, label TEXT, body TEXT)');
      await db.execute("INSERT INTO notes (label, body) VALUES ('$1 literal', $1)", ['hello']);
      const rows = await db.select<Array<{ label: string; body: string }>>(
        "SELECT label, body FROM notes WHERE label = '$1 literal' /* $2 */ AND body = $1 -- $3",
        ['hello'],
      );
      check('Database.select preserves $1 string literal and binds positional $1', rows.length === 1 && rows[0].label === '$1 literal' && rows[0].body === 'hello');
    } finally {
      await db.close();
    }

    console.log(`node-host-hardening: ${pass} passed, ${fail} failed`);
    assert.equal(fail, 0);
  } finally {
    fs.rmSync(sandbox, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error('node-host-hardening crashed:', e);
  process.exit(1);
});
