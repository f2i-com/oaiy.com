/* OAIY's additions to Zipp's Python runtime (compiled into it as a
 * package's runtime JavaScript, ahead of the program; see pystd/package.ts).
 *
 * The program's files are the whole project, "/" its root. OAIY
 * writes the run's settings into the file map under `.oaiy/`: the
 * shell's working folder, the environment, stdin, argv[0], and names to keep
 * out of listings (modules beside the script, aliased at the root so
 * `import helper` finds them as CPython's sys.path[0] would). From those:
 *   - relative paths resolve against the working folder, absolute ones
 *     against the project root, as in a shell;
 *   - sys.stdin reads the piped input, and input() reads lines from it;
 *   - os.environ, os.getenv, os.getcwd and os.path.abspath are the shell's;
 *   - os.walk, os.scandir, os.stat and a few more os functions exist.
 *
 * A project can be bigger than what is handed over with a program. The rest
 * of its files are there all the same: `left` in the settings names them, and
 * the page is asked for one's bytes when the program first opens it. Without
 * that, open("log.txt", "a") on a big log would start an empty file and save
 * it over the log.
 */
(function (R) {
    "use strict";
    const rt = R.__rt, E = rt.E, T = rt.T;
    const list = rt.list, tuple = rt.tuple, fail = rt.fail, builtin = rt.builtin;
    const CONF = ".oaiy";
    const raw = {};
    for (const k of Object.keys(rt.vfs)) raw[k] = rt.vfs[k];
    const decode = (bytes) => rt.decodeBytes({ items: bytes }, "utf-8", "replace");

    let conf = null;
    function config() {
        if (conf !== null) return conf;
        const b = raw.get(CONF + "/run.json");
        if (b === undefined) return { cwd: "", env: {}, hide: [] };
        try { conf = JSON.parse(decode(b)); } catch (e) { conf = { cwd: "", env: {}, hide: [] }; }
        conf.cwd = String(conf.cwd || "").replace(/^\/+|\/+$/g, "");
        conf.hideSet = new Set([CONF].concat(conf.hide || []));
        for (const dir of conf.dirs || []) raw.mkdir(dir);
        return conf;
    }
    // One of the page's file calls (fs.readb64, fs.stat), answered while the program waits: { ok }, or { err } with why not.
    function ask(kind, path) {
        try {
            const reply = JSON.parse(__zippHostCall("app." + kind, "/" + path));
            return typeof reply.err === "string" ? { err: reply.err } : { ok: String(reply.ok) };
        } catch (e) { return { err: "the page did not answer" }; }
    }
    const own = (o, k) => o !== undefined && Object.prototype.hasOwnProperty.call(o, k);
    // Files that were not handed over: their sizes, by path. What is in a folder a listing leaves out (node_modules,
    // dist, .git) is not named in the settings, nor is what a very big project has past the files that were counted
    // (`more`), so the page is asked about each such path once.
    const away = new Map(), bytesOf = new Map();
    function sizeAway(n) {
        if (n === "" || raw.has(n)) return undefined;
        if (away.has(n)) return away.get(n);
        const c = config();
        let size;
        if (own(c.left, n)) size = c.left[n];
        else if (c.apart && !n.startsWith(CONF + "/") && (c.more || n.split("/").slice(0, -1).some((dir) => c.apart.includes(dir)))) {
            const st = ask("fs.stat", n);
            try { const s = JSON.parse(st.ok); if (s && s.type === "file") size = s.size; } catch (e) { /* not there */ }
        }
        if (conf !== null) away.set(n, size);
        return size;
    }
    function bring(n) {
        if (!bytesOf.has(n)) {
            const r = ask("fs.readb64", n);
            if (r.err !== undefined) fail(E.OSError, "[Errno 5] '" + n + "' could not be read from the project: " + r.err);
            bytesOf.set(n, fromBase64(r.ok));
        }
        return bytesOf.get(n);
    }
    function fromBase64(text) {
        if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(text);
        const s = atob(text), out = new Uint8Array(s.length);
        for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
        return out;
    }
    // When a file or folder was last written: by this program, or as the project has it, asked for once.
    const times = new Map();
    function timeOf(p) {
        const n = raw.norm(place(p));
        written(n);
        if (!times.has(n)) {
            let t = Date.now() / 1000;
            try { const s = JSON.parse(ask("fs.stat", n).ok); if (s) t = s.mtime_ms / 1000; } catch (e) { /* only the program has it */ }
            times.set(n, t);
        }
        return times.get(n);
    }
    // The folders the program made (true) or removed (false). What it hands back names files only, so the page is told
    // of these apart: under .oaiy/made/ and .oaiy/gone/ (see runProgram in host.ts).
    const folders = new Map();
    // Once the program has written, moved or removed such a file, the one it has is the one that counts.
    function settled(n) { away.set(n, undefined); bytesOf.delete(n); }
    // What the settings name under a folder: each name once.
    function namesAway(dir) {
        const c = config(), prefix = dir === "" ? "" : dir + "/", out = new Set();
        for (const k of Object.keys(c.left || {})) if (k.startsWith(prefix) && sizeAway(k) !== undefined) out.add(k.slice(prefix.length).split("/")[0]);
        return out;
    }
    // The page is told of the first change: a program that ends in an error takes what it had changed with it, which is
    // only worth saying of one that had changed something (see runProgram in host.ts).
    let told = false;
    function changing() { if (!told) { told = true; ask("fs.stat", CONF + "/changing"); } }
    // A file still open is written out before it is looked at: open(p, "a").write(x) is there for the open(p) after it.
    const written = (n) => { if (typeof rt.flushOpenFiles === "function") rt.flushOpenFiles("/" + n); };
    const all = {
        has: (p) => raw.has(p) || sizeAway(raw.norm(p)) !== undefined,
        get: (p) => { const n = raw.norm(p); written(n); return sizeAway(n) === undefined ? raw.get(p) : bring(n); },
        // (read first, though it is about to be replaced: a change to a file the program never read is not saved)
        set: (p, bytes) => { changing(); const n = raw.norm(p); if (sizeAway(n) !== undefined) { bring(n); settled(n); } times.set(n, Date.now() / 1000); return raw.set(p, bytes); },
        remove: (p) => {
            changing();
            const n = raw.norm(p);
            // (or it would be written out when the program ends, and be back)
            written(n);
            // (a folder is there after its last file is gone, until it is removed itself: shutil.rmtree does the one, then the other)
            if (all.has(p)) for (let i = n.lastIndexOf("/"); i > 0; i = n.lastIndexOf("/", i - 1)) raw.mkdir(n.slice(0, i));
            if (sizeAway(n) === undefined) return raw.remove(p);
            ask("fs.stat", n);
            settled(n);
            raw.set(p, new Uint8Array(0));
            return raw.remove(p);
        },
        isDir: (p) => raw.isDir(p) || namesAway(raw.norm(p)).size > 0,
        // (with the ones above it: after os.makedirs("out/x") there is an out)
        mkdir: (p) => {
            changing();
            const n = raw.norm(p);
            for (let i = n.indexOf("/"); i >= 0; i = n.indexOf("/", i + 1)) if (!all.isDir(n.slice(0, i))) { raw.mkdir(n.slice(0, i)); folders.set(n.slice(0, i), true); }
            if (!all.isDir(n)) folders.set(n, true);
            return raw.mkdir(p);
        },
        // (it looks its folder up again by the name it is given, so that name must not be placed a second time)
        rmdir: (p) => { changing(); const c = config(), cwd = c.cwd; c.cwd = ""; const n = raw.norm(p); try { return raw.rmdir("/" + n); } finally { c.cwd = cwd; if (!all.isDir(n)) folders.set(n, false); } },
    };
    // A path as the program wrote it -> a path in the file map. It comes back absolute, so that one the engine hands on
    // again is not placed twice.
    function place(p) {
        if (typeof p !== "string") return p;
        const c = config().cwd;
        if (p.startsWith("/") || c === "") return p;
        return "/" + c + "/" + p;
    }
    const pathArg = (fn) => function (p) { return fn(place(p), ...Array.prototype.slice.call(arguments, 1)); };
    for (const k of Object.keys(all)) if (typeof raw[k] === "function") rt.vfs[k] = pathArg(all[k]);
    // A normalised path comes back absolute, so passing it on (as open() does) does not place it twice. What the program
    // changed is named so too: the engine looks each name up again to save it, and one it does not find was deleted.
    rt.vfs.norm = (p) => "/" + raw.norm(place(p));
    rt.vfs.changed = () => raw.changed().map((n) => "/" + n).concat(Array.from(folders, ([n, made]) => "/" + CONF + (made ? "/made/" : "/gone/") + n));
    rt.vfs.listDir = function (p) {
        const where = place(p === undefined ? "" : p);
        let names = raw.listDir(where);
        if (!config().unlisted) { const more = namesAway(raw.norm(where)); if (more.size) names = Array.from(new Set(names.concat(Array.from(more)))).sort(); }
        return raw.norm(where) === "" ? names.filter((n) => !config().hideSet.has(n)) : names;
    };
    // A file's size, without its bytes being fetched for it.
    function sizeOf(p) {
        const n = raw.norm(place(p));
        written(n);
        const size = sizeAway(n);
        if (size !== undefined) return bytesOf.has(n) ? bytesOf.get(n).length : size;
        const f = raw.get(place(p));
        return f === undefined ? undefined : f.length;
    }
    const cwdAbs = () => "/" + config().cwd;
    const absPath = (s) => "/" + raw.norm(s.startsWith("/") ? s : config().cwd + "/" + s);
    const needStr = (v) => { if (typeof v !== "string") fail(E.TypeError, "expected str, got " + rt.typeOf(v).name); return v; };

    // Wrap a builtin module's factory: `after` adds to each new module.
    function extend(name, after) {
        const make = rt.builtinModules.get(name);
        if (typeof make !== "function") return;
        rt.builtinModules.set(name, function () {
            const m = make.apply(this, arguments);
            try { after(m.globals, m); } catch (e) { /* keep the module as it was */ }
            return m;
        });
    }
    const fn = (g, name, arity, code, min) => g.set(name, builtin(name, arity, code, min));
    // A class as the runtime makes its own (stdlib.js pyClass): methods get self as a[0].
    function pyClass(name, module, methods) {
        const d = new Map();
        for (const k of Object.keys(methods)) d.set(k, typeof methods[k] === "function" ? builtin(k, -1, methods[k]) : methods[k]);
        return rt.newType(name, [], d, module);
    }
    const attrs = (self) => self.dict;

    let stdinObject = null;
    function stdin() {
        if (stdinObject !== null) return stdinObject;
        const io = rt.builtinModules.get("io")();
        const b = raw.get(CONF + "/stdin");
        stdinObject = rt.call(io.globals.get("StringIO"), [b === undefined ? "" : decode(b)], null);
        return stdinObject;
    }

    extend("sys", (g) => {
        g.set("stdin", stdin());
        const argv0 = config().argv0;
        if (typeof argv0 === "string") {
            const argv = g.get("argv");
            if (argv && argv.items && argv.items.length) argv.items[0] = argv0;
        }
        g.set("path", list(["/" + (config().scriptDir || config().cwd)].concat(g.get("path").items || [])));
        g.set("version", "3.12.0 (zipp, OAIY sandbox)");
    });

    // input(): a line of stdin, EOFError at its end, as with a pipe.
    rt.builtins.set("input", builtin("input", 1, (a) => {
        if (a.length) rt.writeOut(rt.str(a[0]), null);
        const line = rt.callMethod(stdin(), "readline", []);
        if (line === "") fail(E.EOFError, "EOF when reading a line");
        return line.endsWith("\n") ? line.slice(0, -1) : line;
    }, 0));

    extend("os", (g) => {
        const environ = g.get("environ");
        const env = config().env || {};
        for (const k of Object.keys(env)) rt.dictSet(environ, k, String(env[k]));
        fn(g, "getenv", 2, (a) => { const v = rt.dictGet(environ, needStr(a[0])); return v === undefined ? (a[1] === undefined ? null : a[1]) : v; }, 1);
        fn(g, "getcwd", 0, cwdAbs);
        fn(g, "cpu_count", 0, () => 1n);
        fn(g, "getlogin", 0, () => "sandbox");
        fn(g, "getuid", 0, () => 1000n);
        g.set("curdir", "."); g.set("pardir", ".."); g.set("extsep", "."); g.set("pathsep", ":"); g.set("devnull", "/dev/null");
        const exists = (p) => rt.vfs.has(p) || rt.vfs.isDir(p);
        const StatResult = pyClass("stat_result", "os", {
            __repr__: (a) => "os.stat_result(st_size=" + attrs(a[0]).get("st_size") + ")",
        });
        const statResult = (p) => {
            if (!exists(p)) fail(E.FileNotFoundError, "[Errno 2] No such file or directory: '" + p + "'");
            const size = sizeOf(p), isFile = size !== undefined, at = timeOf(p);
            const d = new Map([["st_size", BigInt(isFile ? size : 0)], ["st_mtime", at], ["st_atime", at], ["st_ctime", at], ["st_mode", isFile ? 0o100644n : 0o40755n], ["st_nlink", 1n], ["st_uid", 1000n], ["st_gid", 1000n]]);
            return { cls: StatResult, dict: d };
        };
        fn(g, "stat", 1, (a) => statResult(needStr(a[0])));
        g.set("lstat", g.get("stat"));
        const mkdir = g.get("mkdir");
        g.set("mkdir", Object.assign(builtin("mkdir", -1, (a) => {
            const up = absPath(needStr(a[0])).replace(/\/[^/]*$/, "");
            // (the page is asked too: a folder that listings leave out is there all the same)
            if (up && !rt.vfs.isDir(up) && !/"type":"dir"/.test(ask("fs.stat", up.slice(1)).ok)) fail(E.FileNotFoundError, "[Errno 2] No such file or directory: '" + a[0] + "'");
            return mkdir.code(a);
        }), { kwnames: true }));
        // os.walk: (dirpath, dirnames, filenames), a folder at a time, like CPython: a name the program takes out of
        // dirnames is not gone into. With topdown=False a folder comes after those in it.
        g.set("walk", Object.assign(builtin("walk", -1, (a) => {
            const kw = a[a.length - 1] instanceof Map ? a.pop() : new Map();
            for (const k of kw.keys()) if (!["top", "topdown", "onerror", "followlinks"].includes(k)) fail(E.TypeError, "walk() got an unexpected keyword argument '" + k + "'");
            const given = (i, k, or) => (a[i] !== undefined ? a[i] : kw.has(k) ? kw.get(k) : or);
            const top = needStr(given(0, "top", ".")).replace(/(.)\/+$/, "$1");
            const look = (dir) => {
                const dirs = [], files = [];
                for (const n of rt.vfs.listDir(dir)) (rt.vfs.has(dir + "/" + n) ? files : dirs).push(n);
                return { dir: dir, dirs: list(dirs), files: list(files) };
            };
            const entry = (at) => tuple([at.dir, at.dirs, at.files]);
            const inside = (at) => at.dirs.items.filter((d) => typeof d === "string").map((d) => (at.dir === "/" ? "/" : at.dir + "/") + d);
            if (!rt.vfs.isDir(top)) return rt.iter(list([]));
            if (!given(1, "topdown", true)) {
                const out = [];
                const visit = (dir) => { const at = look(dir); inside(at).forEach(visit); out.push(entry(at)); };
                visit(top);
                return rt.iter(list(out));
            }
            const next = [top];
            let last = null;
            return { cls: T.iterator, next: () => {
                if (last !== null) next.push(...inside(last).reverse());
                last = next.length ? look(next.pop()) : null;
                return last === null ? rt.STOP : entry(last);
            } };
        }), { kwnames: true }));
        // os.scandir: entries with name, path, is_dir(), is_file().
        const DirEntry = pyClass("DirEntry", "os", {
            is_dir: (a) => !rt.vfs.has(attrs(a[0]).get("path")),
            is_file: (a) => rt.vfs.has(attrs(a[0]).get("path")),
            is_symlink: () => false,
            stat: (a) => statResult(attrs(a[0]).get("path")),
            __repr__: (a) => "<DirEntry '" + attrs(a[0]).get("name") + "'>",
        });
        const Scan = pyClass("ScandirIterator", "os", {
            __iter__: (a) => rt.iter(attrs(a[0]).get("_items")),
            __enter__: (a) => a[0],
            __exit__: () => false,
            close: () => null,
        });
        fn(g, "scandir", 1, (a) => {
            const dir = a[0] === undefined ? "." : needStr(a[0]);
            const items = rt.vfs.listDir(dir).map((n) => ({ cls: DirEntry, dict: new Map([["name", n], ["path", dir === "." ? n : dir.replace(/\/+$/, "") + "/" + n]]) }));
            return { cls: Scan, dict: new Map([["_items", list(items)]]) };
        }, 0);
        fn(g, "replace", 2, (a) => { const src = needStr(a[0]), dst = needStr(a[1]), f = rt.vfs.get(src); if (f === undefined) fail(E.FileNotFoundError, "[Errno 2] No such file or directory: '" + src + "'"); if (absPath(src) !== absPath(dst)) { rt.vfs.set(dst, f); rt.vfs.remove(src); } return null; });
        const path = g.get("path");
        const pg = path && path.globals;
        if (pg) {
            fn(pg, "abspath", 1, (a) => absPath(needStr(a[0])));
            fn(pg, "realpath", 1, (a) => absPath(needStr(a[0])));
            fn(pg, "normpath", 1, (a) => { const s = needStr(a[0]); const n = raw.norm(s); return s.startsWith("/") ? "/" + n : (n || "."); });
            fn(pg, "relpath", 2, (a) => {
                const target = absPath(needStr(a[0])).split("/").filter(Boolean);
                const start = absPath(a[1] === undefined ? "." : needStr(a[1])).split("/").filter(Boolean);
                let i = 0;
                while (i < target.length && i < start.length && target[i] === start[i]) i++;
                return start.slice(i).map(() => "..").concat(target.slice(i)).join("/") || ".";
            }, 1);
            fn(pg, "expanduser", 1, (a) => needStr(a[0]).replace(/^~(?=\/|$)/, "/"));
            fn(pg, "getsize", 1, (a) => { const p = needStr(a[0]); if (!exists(p)) fail(E.FileNotFoundError, "[Errno 2] No such file or directory: '" + p + "'"); return BigInt(sizeOf(p) || 0); });
            fn(pg, "getmtime", 1, (a) => { if (!exists(needStr(a[0]))) fail(E.FileNotFoundError, "[Errno 2] No such file or directory: '" + a[0] + "'"); return timeOf(a[0]); });
            pg.set("getctime", pg.get("getmtime")); pg.set("getatime", pg.get("getmtime"));
            fn(pg, "commonpath", 1, (a) => {
                const parts = rt.drain(a[0]).map((p) => needStr(p).split("/"));
                if (!parts.length) fail(E.ValueError, "commonpath() arg is an empty sequence");
                const first = parts[0];
                let n = first.length;
                for (const p of parts) { let i = 0; while (i < n && i < p.length && p[i] === first[i]) i++; n = i; }
                return first.slice(0, n).join("/") || (first[0] === "" ? "/" : "");
            });
            fn(pg, "islink", 1, () => false);
            fn(pg, "lexists", 1, (a) => exists(needStr(a[0])));
        }
    });
})(__zipp_py);
