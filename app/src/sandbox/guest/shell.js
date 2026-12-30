/* OAIY sandbox shell: a POSIX-flavoured shell emulated in JavaScript on
 * the Zipp VM. There are no processes: every command is a function here, and
 * every file or network operation is a host call to OAIY, which keeps
 * paths inside the project ("/" is the project root) and sends network
 * requests through the network gate. Input: __coder_input = {command, cwd,
 * env}. Completion value: JSON {stdout, stderr, exit_code, cwd, env}. */
(function () {
  "use strict";
  const input = (typeof __coder_input === "object" && __coder_input) || {};
  const hostCall = __coderHostCall;
  const MAX_STREAM = 1 << 20;

  function call(kind) {
    const args = [];
    for (let i = 1; i < arguments.length; i++) {
      const a = arguments[i];
      args.push(typeof a === "string" ? a : JSON.stringify(a === undefined ? null : a));
    }
    return hostCall(kind, ...args);
  }
  function callJson() {
    const t = call.apply(null, arguments);
    return t === "" ? null : JSON.parse(t);
  }
  function errText(e) {
    let m = e && typeof e === "object" && "message" in e ? String(e.message) : String(e);
    return m.replace(/^(Error|TypeError|InvalidInput|invalid input|execution failed):\s*/i, "");
  }

  class ShellExit { constructor(code) { this.code = code; } }
  class LoopCtl { constructor(kind, n) { this.kind = kind; this.n = n || 1; } }
  class ReturnCtl { constructor(code) { this.code = code; } }
  class ShellError extends Error {}

  /* ---------------- state ---------------- */
  const state = {
    cwd: normPath(typeof input.cwd === "string" ? input.cwd : "/"),
    env: Object.assign({ HOME: "/", USER: "sandbox", SHELL: "/bin/sandbox-sh", PATH: "/bin", TERM: "dumb", LANG: "C.UTF-8" }, input.env || {}),
    last: 0,
    errexit: false,
    oldpwd: null,
    depth: 0,
    // name -> { assoc, map: Map(key -> value) }: indexed arrays keep numeric keys.
    arrays: {},
    dirstack: [],
    traps: {},
    optpos: 1,
    // The command running now, as it was called.
    cmd: "",
    pipefail: false,
    nounset: false,
    noglob: false,
    errtrace: false,
    noclobber: false,
    // The names `declare -i` was given: what they are set to is worked out first.
    integers: {},
    // How many conditions the running command is part of (an if's, a while's, the left of && or ||): set -e does not end
    // the shell for a failure there, which is an answer.
    asking: 0,
    // The exit code of the last $(...) a command's words ran: the code of `x=$(cmd)`.
    sub: null,
  };

  /* ---------------- paths ---------------- */
  function normPath(p) {
    const abs = String(p).replace(/\\/g, "/");
    const out = [];
    for (const seg of abs.split("/")) {
      if (seg === "" || seg === ".") continue;
      if (seg === "..") { out.pop(); continue; }
      out.push(seg);
    }
    return "/" + out.join("/");
  }
  function resolve(p) {
    p = String(p);
    if (p === "~" || p.startsWith("~/")) p = "/" + p.slice(1);
    return normPath(p.startsWith("/") ? p : state.cwd + "/" + p);
  }
  // Where a file is written: `out/` names a folder, never a file called `out`.
  function filePath(p) {
    if (/\/$/.test(String(p))) throw new Error((fs.isDir(p) ? "EISDIR" : "ENOTDIR") + ": '" + p + "' names a folder");
    return resolve(p);
  }
  function display(abs, given) {
    if (given !== undefined) return given;
    if (state.cwd === "/") return abs.slice(1) || "/";
    if (abs.startsWith(state.cwd + "/")) return abs.slice(state.cwd.length + 1);
    return abs;
  }
  function baseName(p) { p = String(p).replace(/\/+$/, ""); const i = p.lastIndexOf("/"); return i < 0 ? p : p.slice(i + 1) || "/"; }
  function dirName(p) { p = String(p).replace(/\/+$/, ""); const i = p.lastIndexOf("/"); if (i < 0) return "."; return i === 0 ? "/" : p.slice(0, i); }

  /* ---------------- fs helpers ---------------- */
  // Files that exist only for this run: the output of <(command).
  const virtualFiles = {};
  let virtualNext = 63;
  const fs = {
    stat(p) { const a = resolve(p); if (Object.prototype.hasOwnProperty.call(virtualFiles, a)) return { type: "file", size: virtualFiles[a].length, mtime_ms: Date.now() }; return callJson("fs.stat", a); },
    isDir(p) { const s = fs.stat(p); return !!s && s.type === "dir"; },
    isFile(p) { const s = fs.stat(p); return !!s && s.type === "file"; },
    read(p) { const a = resolve(p); if (Object.prototype.hasOwnProperty.call(virtualFiles, a)) return virtualFiles[a]; return call("fs.read", a); },
    write(p, t) { call("fs.write", filePath(p), t); },
    append(p, t) { call("fs.append", filePath(p), t); },
    list(p) { return callJson("fs.list", resolve(p)); },
    walk(p, all) { return callJson("fs.walk", resolve(p), { include_ignored: !!all }); },
    mkdir(p, rec) { call("fs.mkdir", resolve(p), !!rec); },
    remove(p, rec) { call("fs.remove", resolve(p), !!rec); },
    rename(a, b) { call("fs.rename", resolve(a), resolve(b)); },
    copy(a, b) { call("fs.copy", resolve(a), resolve(b)); },
  };
  const DEVNULL = "/dev/null";

  function tickEnd(s, j) { while (j < s.length && s[j] !== "`") j += s[j] === "\\" ? 2 : 1; return j < s.length ? j : -1; }
  function ticked(s, inQuotes) { return s.replace(inQuotes ? /\\([`\\$"])/g : /\\([`\\$])/g, "$1"); }
  // Where a $'...' that has its text from s[j] on ends: the closing quote, past \' (-1 for none).
  function ansiEnd(s, j) { while (j < s.length && s[j] !== "'") j += s[j] === "\\" ? 2 : 1; return j < s.length ? j : -1; }
  // The text of a $'...': \n, \t, \x41, \u00e9 and the like are the characters they name.
  function ansiText(s) {
    return s.replace(/\\(?:([0-7]{1,3})|x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{1,4})|U([0-9a-fA-F]{1,8})|([\s\S]))/g, (all, oct, hex, u4, u8, ch) =>
      ch === undefined ? String.fromCodePoint(oct ? parseInt(oct, 8) : parseInt(hex || u4 || u8, 16)) : { n: "\n", t: "\t", r: "\r", a: "\x07", b: "\b", e: "\x1b", E: "\x1b", f: "\f", v: "\v", "\\": "\\", "'": "'", '"': '"', "?": "?" }[ch] || all);
  }
  // Where a $( or a ${ (or a ") closes, `j` being just past its opening: past quotes, escapes, heredocs and whatever
  // opens inside it. -1 when it never does. Inside "..." a ' is a letter, as in "${x:-it's}".
  function closes(s, j, close, inQuotes) {
    let quote = null, depth = 0;
    const heredocs = [];
    // ($((1 << 2)) shifts, it starts no heredoc)
    const sums = close === ")" && s[j] === "(";
    for (; j < s.length; j++) {
      const c = s[j];
      if (quote === "'") { if (c === "'") quote = null; continue; }
      if (c === "\\") { j++; continue; }
      if (c === "$" && (s[j + 1] === "{" || s[j + 1] === "(")) {
        const k = closes(s, j + 2, s[j + 1] === "{" ? "}" : ")", s[j + 1] === "{" && (inQuotes || quote === '"'));
        if (k < 0) return -1;
        j = k; continue;
      }
      if (c === "`") { const k = tickEnd(s, j + 1); if (k > 0) { j = k; continue; } }
      if (quote) { if (c === quote) quote = null; continue; }
      if (c === close && depth === 0) return j;
      if (c === "$" && s[j + 1] === "'" && !inQuotes) { j = ansiEnd(s, j + 2); if (j < 0) return -1; continue; }
      if (c === '"' || (c === "'" && !inQuotes)) { quote = c; continue; }
      if (close !== ")") continue;
      if (c === "(") depth++;
      else if (c === ")") depth--;
      else if (!sums && c === "<" && s[j + 1] === "<" && s[j + 2] !== "<") {
        const m = /^<<(-?)[ \t]*(['"]?)([^\s'";|&<>()]+)\2/.exec(s.slice(j, j + 200));
        if (m) { heredocs.push({ strip: m[1] === "-", delim: m[3].replace(/\\/g, "") }); j += m[0].length - 1; }
        else j++;
      } else if (c === "\n" && heredocs.length) {
        for (const h of heredocs.splice(0)) {
          for (;;) {
            let end = s.indexOf("\n", j + 1);
            const line = s.slice(j + 1, end < 0 ? s.length : end).replace(/\r$/, "");
            if ((h.strip ? line.replace(/^\t+/, "") : line) === h.delim) { j = end < 0 ? s.length : end; break; }
            if (end < 0) return -1;
            j = end;
          }
        }
        j--;
      }
    }
    return -1;
  }

  /* ---------------- tokenizer ---------------- */
  // A word is a list of parts {s, q}: q=0 unquoted, 1 single-quoted, 2 double-quoted.
  function tokenize(src) {
    const toks = [];
    let i = 0;
    let word = null;
    const heredocs = [];
    function pushPart(s, q) {
      if (!word) word = { t: "word", parts: [] };
      const last = word.parts[word.parts.length - 1];
      if (last && last.q === q) last.s += s; else word.parts.push({ s: s, q: q });
    }
    function endWord() { if (word) { toks.push(word); word = null; } }
    function readBalanced(open, close) {
      // src[i] is just past the opening; returns the inner text, i past the close.
      let depth = 1, start = i, quote = null;
      while (i < src.length) {
        const c = src[i];
        if (quote) {
          if (c === "\\" && quote === '"') { i += 2; continue; }
          if (c === quote) quote = null;
          i++; continue;
        }
        if (c === "'" || c === '"') { quote = c; i++; continue; }
        if (c === "\\") { i += 2; continue; }
        if (c === open) depth++;
        else if (c === close) { depth--; if (depth === 0) { const inner = src.slice(start, i); i++; return inner; } }
        i++;
      }
      throw new ShellError("syntax error: unterminated " + open);
    }
    function readDollar(q) {
      // At '$'. Keep the raw text; expansion happens at run time.
      const c = src[i + 1];
      if (c === "'" && q === 0) {
        const end = ansiEnd(src, i + 2);
        if (end < 0) throw new ShellError("syntax error: unterminated quote");
        pushPart(ansiText(src.slice(i + 2, end)), 1); i = end + 1;
        return;
      }
      // ($"..." is "...", in the language of the person)
      if (c === '"' && q === 0) { i++; readQuoted(); return; }
      if (c === "(" && src[i + 2] === "(") {
        i += 3;
        const inner = readBalanced("(", ")");
        if (src[i] !== ")") throw new ShellError("syntax error: expected ))");
        i++;
        pushPart("$((" + inner + "))", q);
        return;
      }
      if (c === "(" || c === "{") {
        const end = closes(src, i + 2, c === "(" ? ")" : "}", c === "{" && q === 2);
        if (end < 0) throw new ShellError("syntax error: unterminated $" + c);
        pushPart(src.slice(i, end + 1), q); i = end + 1;
        return;
      }
      const name = /^[A-Za-z0-9_]+/.exec(src.slice(i + 1, i + 200));
      if (name) { pushPart("$" + name[0], q); i += 1 + name[0].length; return; }
      pushPart("$", q); i++;
    }
    // `cmd` is $(cmd), where \` starts one inside it.
    function readBackticks(q) {
      const end = tickEnd(src, i + 1);
      if (end < 0) throw new ShellError("syntax error: unterminated `");
      pushPart("$(" + ticked(src.slice(i + 1, end), q === 2) + ")", q); i = end + 1;
    }
    function readHeredocBodies() {
      for (const h of heredocs) {
        let body = [];
        while (i <= src.length) {
          let end = src.indexOf("\n", i);
          if (end < 0) end = src.length;
          let line = src.slice(i, end);
          i = end + 1;
          const cmp = h.strip ? line.replace(/^\t+/, "") : line;
          if (cmp.replace(/\r$/, "") === h.delim) break;
          body.push(h.strip ? line.replace(/^\t+/, "") : line);
          if (end >= src.length) break;
        }
        h.redir.body = body.length ? body.join("\n") + "\n" : "";
      }
      heredocs.length = 0;
    }
    // Where a command can begin: (( here is arithmetic, not two subshells.
    function atCommandStart() {
      const last = toks[toks.length - 1];
      if (!last) return true;
      if (last.t === "op") return ["(", "{", ";", "&&", "||", "|", "&", ";;"].includes(last.v);
      if (last.t === "word") return ["do", "then", "else", "elif", "for", "while", "until", "if", "!", "{"].includes(plain(last));
      return false;
    }
    // Inside [[ ... ]]: where its tokens begin in `toks`. There && || ( ) < > belong to the test, not to the command line.
    let cond = -1;
    // The word after =~, a regular expression: ( ) | are part of it, and blanks too between parentheses. What was quoted
    // or escaped keeps its part, to be matched as it is written.
    function readRegex() {
      let depth = 0;
      while (i < src.length) {
        const c = src[i];
        if (depth === 0 && /\s/.test(c)) break;
        if (c === "\\") { pushPart(src.slice(i, i + 2), 5); i += 2; continue; }
        if (c === "'") { const end = src.indexOf("'", i + 1); if (end < 0) throw new ShellError("syntax error: unterminated quote"); pushPart(src.slice(i + 1, end), 1); i = end + 1; continue; }
        if (c === '"') { readQuoted(); continue; }
        if (c === "$" && /[A-Za-z0-9_{('"]/.test(src[i + 1] || "")) { readDollar(0); continue; }
        if (c === "(") depth++; else if (c === ")") depth--;
        pushPart(c, 5); i++;
      }
      endWord();
    }
    function readQuoted() {
      i++;
      pushPart("", 2);
      while (i < src.length && src[i] !== '"') {
        if (src[i] === "\\" && '"\\$`\n'.includes(src[i + 1])) { if (src[i + 1] !== "\n") pushPart(src[i + 1], 1); i += 2; continue; }
        if (src[i] === "$") { readDollar(2); continue; }
        if (src[i] === "`") { readBackticks(2); continue; }
        pushPart(src[i], 2); i++;
      }
      if (i >= src.length) throw new ShellError("syntax error: unterminated quote");
      i++;
    }
    while (i < src.length) {
      const c = src[i];
      if (cond >= 0) {
        if (/\s/.test(c)) {
          const regex = plain(word) === "=~";
          endWord();
          i++;
          if (regex) { while (/\s/.test(src[i] || "")) i++; readRegex(); }
          continue;
        }
        if (c === "]" && src[i + 1] === "]" && !word && (i + 2 >= src.length || /[\s;&|)]/.test(src[i + 2]))) {
          i += 2;
          toks.push({ t: "cond", toks: toks.splice(cond) });
          cond = -1;
          continue;
        }
        const two = src.slice(i, i + 2);
        if (two === "&&" || two === "||") { endWord(); toks.push({ t: "op", v: two }); i += 2; continue; }
        if ("()<>".includes(c) && two !== "<(") { endWord(); toks.push({ t: "op", v: c }); i++; continue; }
      } else if (c === "[" && src[i + 1] === "[" && !word && /\s/.test(src[i + 2] || "") && atCommandStart()) {
        i += 2;
        cond = toks.length;
        continue;
      }
      if (c === "(" && src[i + 1] === "(" && !word && atCommandStart()) {
        i += 2;
        const start = i;
        let depth = 0;
        while (i < src.length) {
          if (src[i] === "(") depth++;
          else if (src[i] === ")") { if (depth === 0 && src[i + 1] === ")") break; depth--; }
          i++;
        }
        if (i >= src.length) throw new ShellError("syntax error: expected ))");
        toks.push({ t: "arith", expr: src.slice(start, i) });
        i += 2;
        continue;
      }
      // <(command): its output as a file.
      if (c === "<" && src[i + 1] === "(") { i += 2; pushPart(readBalanced("(", ")"), 3); continue; }
      // name=( ... ): an array literal, kept whole for the assignment.
      if (c === "(" && word && word.parts.length === 1 && word.parts[0].q === 0 && /^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=$/.test(word.parts[0].s)) {
        i++;
        pushPart(readBalanced("(", ")"), 4);
        continue;
      }
      if (c === "\n") {
        endWord(); toks.push({ t: "op", v: ";", nl: true }); i++;
        if (heredocs.length) readHeredocBodies();
        continue;
      }
      if (c === " " || c === "\t" || c === "\r") { endWord(); i++; continue; }
      if (c === "#" && !word) { while (i < src.length && src[i] !== "\n") i++; continue; }
      if (c === "\\") {
        if (src[i + 1] === "\n") { i += 2; continue; }
        pushPart(src[i + 1] || "", 1); i += 2; continue;
      }
      if (c === "'") {
        const end = src.indexOf("'", i + 1);
        if (end < 0) throw new ShellError("syntax error: unterminated quote");
        pushPart(src.slice(i + 1, end), 1); if (end === i + 1) pushPart("", 1);
        i = end + 1; continue;
      }
      if (c === '"') { readQuoted(); continue; }
      if (c === "$") { readDollar(0); continue; }
      if (c === "`") { readBackticks(0); continue; }
      // redirections, possibly with a leading fd digit
      if (c === ">" || c === "<" || (c === "&" && src[i + 1] === ">")) {
        let fd = null;
        if (word && word.parts.length === 1 && word.parts[0].q === 0 && /^[0-9]$/.test(word.parts[0].s)) { fd = Number(word.parts[0].s); word = null; }
        endWord();
        let op, over = false;
        if (c === "&") { op = src[i + 2] === ">" ? "&>>" : "&>"; i += op.length; }
        else if (src.startsWith("<<-", i)) { op = "<<-"; i += 3; }
        else if (src.startsWith("<<<", i)) { op = "<<<"; i += 3; }
        else if (src.startsWith("<<", i)) { op = "<<"; i += 2; }
        else if (src.startsWith(">>", i)) { op = ">>"; i += 2; }
        else if (src.startsWith(">&", i)) { op = ">&"; i += 2; }
        else if (src.startsWith("<&", i)) { op = "<&"; i += 2; }
        else if (src.startsWith(">|", i)) { op = ">"; over = true; i += 2; }
        else { op = c; i += 1; }
        const redir = { t: "redir", op: op, over: over, fd: fd };
        toks.push(redir);
        if (op === "<<" || op === "<<-") {
          while (src[i] === " " || src[i] === "\t") i++;
          let delim = "", quoted = false;
          while (i < src.length && !/[\s;|&<>()]/.test(src[i])) {
            if (src[i] === "'" || src[i] === '"') { quoted = true; const q = src[i]; const end = src.indexOf(q, i + 1); delim += src.slice(i + 1, end < 0 ? src.length : end); i = end < 0 ? src.length : end + 1; continue; }
            if (src[i] === "\\") { quoted = true; delim += src[i + 1] || ""; i += 2; continue; }
            delim += src[i]; i++;
          }
          redir.quoted = quoted;
          heredocs.push({ delim: delim, strip: op === "<<-", redir: redir });
        }
        continue;
      }
      if (c === "|" || c === "&" || c === ";" || c === "(" || c === ")") {
        endWord();
        const two = src.slice(i, i + 2);
        if (two === "&&" || two === "||" || two === ";;") { toks.push({ t: "op", v: two }); i += 2; continue; }
        toks.push({ t: "op", v: c }); i++; continue;
      }
      if ((c === "{" || c === "}") && !word && (i + 1 >= src.length || /[\s;]/.test(src[i + 1]) || c === "}")) {
        toks.push({ t: "op", v: c }); i++; continue;
      }
      pushPart(c, 0); i++;
    }
    endWord();
    if (cond >= 0) throw new ShellError("syntax error: [[ needs a closing ]]");
    if (heredocs.length) readHeredocBodies();
    return toks;
  }

  /* ---------------- parser ---------------- */
  const COND_OPS = ["=", "==", "!=", "=~", "-eq", "-ne", "-lt", "-le", "-gt", "-ge", "-nt", "-ot", "-ef"];
  function plain(tok) {
    return tok && tok.t === "word" && tok.parts.length === 1 && tok.parts[0].q === 0 ? tok.parts[0].s : null;
  }
  function parse(src) {
    const toks = tokenize(src);
    let k = 0;
    const peek = () => toks[k];
    const isOp = (v) => { const t = toks[k]; return t && t.t === "op" && t.v === v; };
    const isKw = (w) => plain(toks[k]) === w;
    function skipSeps() { while (k < toks.length && toks[k].t === "op" && (toks[k].v === ";")) k++; }
    function expectKw(w) { if (!isKw(w)) throw new ShellError("syntax error: expected '" + w + "'"); k++; }
    function parseList(stops) {
      const items = [];
      skipSeps();
      while (k < toks.length) {
        if (stops && stops.some((w) => isKw(w) || isOp(w))) break;
        if (isOp(")") || isOp("}")) break;
        items.push(parseAndOr());
        if (isOp(";") || isOp("&")) { k++; skipSeps(); continue; }
        if (k < toks.length && !(stops && stops.some((w) => isKw(w) || isOp(w))) && !isOp(")") && !isOp("}")) {
          if (toks[k].t === "op") throw new ShellError("syntax error near '" + toks[k].v + "'");
        }
      }
      return { t: "list", items: items };
    }
    function parseAndOr() {
      const first = parsePipeline();
      const rest = [];
      while (isOp("&&") || isOp("||")) {
        const op = toks[k].v; k++;
        while (isOp(";") && toks[k].nl) k++;
        rest.push({ op: op, p: parsePipeline() });
      }
      return { t: "andor", first: first, rest: rest };
    }
    function parsePipeline() {
      let neg = false;
      if (isKw("!")) { neg = true; k++; }
      const cmds = [parseCommand()];
      while (isOp("|")) { k++; while (isOp(";") && toks[k].nl) k++; cmds.push(parseCommand()); }
      return { t: "pipe", cmds: cmds, neg: neg };
    }
    function parseRedirs(node) {
      while (peek() && peek().t === "redir") {
        const r = toks[k++];
        if (r.op !== "<<" && r.op !== "<<-") {
          const target = toks[k];
          if (!target || target.t !== "word") throw new ShellError("syntax error: redirection needs a target");
          k++;
          node.redirs.push({ op: r.op, over: r.over, fd: r.fd, target: target });
        } else {
          node.redirs.push({ op: r.op, fd: r.fd, heredoc: r });
        }
      }
    }
    function parseCommand() {
      if (peek() && peek().t === "arith") {
        const node = { t: "arithcmd", expr: toks[k++].expr, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (peek() && peek().t === "cond") {
        const node = { t: "cond", test: parseCond(toks[k++].toks), redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isKw("function") && plain(toks[k + 1])) {
        const name = plain(toks[k + 1]); k += 2;
        if (isOp("(") && toks[k + 1] && toks[k + 1].t === "op" && toks[k + 1].v === ")") k += 2;
        skipSeps();
        const body = parseCommand();
        return { t: "funcdef", name: name, body: body, redirs: [] };
      }
      if (isOp("(")) {
        k++;
        const body = parseList();
        if (!isOp(")")) throw new ShellError("syntax error: expected ')'");
        k++;
        const node = { t: "subshell", body: body, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isOp("{")) {
        k++;
        const body = parseList();
        if (!isOp("}")) throw new ShellError("syntax error: expected '}'");
        k++;
        const node = { t: "group", body: body, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isKw("if")) {
        k++;
        const clauses = [];
        let cond = parseList(["then"]); expectKw("then");
        let body = parseList(["elif", "else", "fi"]);
        clauses.push({ cond: cond, body: body });
        let orelse = null;
        for (;;) {
          if (isKw("elif")) { k++; cond = parseList(["then"]); expectKw("then"); body = parseList(["elif", "else", "fi"]); clauses.push({ cond: cond, body: body }); continue; }
          if (isKw("else")) { k++; orelse = parseList(["fi"]); }
          break;
        }
        expectKw("fi");
        const node = { t: "if", clauses: clauses, orelse: orelse, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isKw("for") && toks[k + 1] && toks[k + 1].t === "arith") {
        k++;
        const parts = toks[k++].expr.split(";");
        if (parts.length !== 3) throw new ShellError("syntax error: for (( init; condition; step ))");
        skipSeps(); expectKw("do");
        const body = parseList(["done"]); expectKw("done");
        const node = { t: "cfor", init: parts[0], cond: parts[1], step: parts[2], body: body, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isKw("for")) {
        k++;
        const name = plain(toks[k]);
        if (!name) throw new ShellError("syntax error: for needs a name");
        k++;
        let words = null;
        skipNl();
        if (isKw("in")) {
          k++; words = [];
          while (k < toks.length && toks[k].t === "word") words.push(toks[k++]);
        }
        skipSeps(); expectKw("do");
        const body = parseList(["done"]); expectKw("done");
        const node = { t: "for", name: name, words: words, body: body, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isKw("while") || isKw("until")) {
        const until = isKw("until"); k++;
        const cond = parseList(["do"]); expectKw("do");
        const body = parseList(["done"]); expectKw("done");
        const node = { t: "while", until: until, cond: cond, body: body, redirs: [] };
        parseRedirs(node);
        return node;
      }
      if (isKw("case")) {
        k++;
        const subject = toks[k++];
        skipNl(); expectKw("in"); skipSeps();
        const arms = [];
        while (!isKw("esac") && k < toks.length) {
          if (isOp("(")) k++;
          const pats = [];
          for (;;) {
            const w = toks[k];
            if (!w || w.t !== "word") throw new ShellError("syntax error in case pattern");
            pats.push(w); k++;
            if (isOp("|")) { k++; continue; }
            break;
          }
          if (!isOp(")")) throw new ShellError("syntax error: expected ')' in case");
          k++;
          const body = parseList([";;", "esac"]);
          arms.push({ pats: pats, body: body });
          if (isOp(";;")) k++;
          skipSeps();
        }
        expectKw("esac");
        const node = { t: "case", subject: subject, arms: arms, redirs: [] };
        parseRedirs(node);
        return node;
      }
      // function definition: name() { ... }
      if (plain(toks[k]) && toks[k + 1] && toks[k + 1].t === "op" && toks[k + 1].v === "(" && toks[k + 2] && toks[k + 2].t === "op" && toks[k + 2].v === ")") {
        const name = plain(toks[k]); k += 3; skipSeps();
        const body = parseCommand();
        return { t: "funcdef", name: name, body: body, redirs: [] };
      }
      const node = { t: "simple", assigns: [], words: [], redirs: [] };
      for (;;) {
        const t = peek();
        if (!t) break;
        if (t.t === "redir") { parseRedirs(node); continue; }
        if (t.t !== "word") break;
        const p = plain(t);
        if (node.words.length === 0 && t.parts[0].q === 0 && /^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=/.test(t.parts[0].s)) {
          node.assigns.push(t); k++; continue;
        }
        if (node.words.length === 0 && p !== null && ["then", "do", "done", "fi", "elif", "else", "esac", "}"].includes(p)) break;
        node.words.push(t); k++;
      }
      if (!node.words.length && !node.assigns.length && !node.redirs.length) {
        const t = peek();
        throw new ShellError("syntax error near " + (t ? "'" + (t.v || plain(t) || "word") + "'" : "end of input"));
      }
      return node;
    }
    function skipNl() { while (isOp(";") && toks[k].nl) k++; }
    // [[ ... ]]: ! ( ) && || over tests, which are kept as words: only what is reached is expanded.
    function parseCond(ts) {
      let n = 0;
      const op = (v) => ts[n] && ts[n].t === "op" && ts[n].v === v;
      const word = () => { const t = ts[n]; if (!t || t.t !== "word") throw new ShellError("syntax error in [[ ]]" + (t ? " near '" + t.v + "'" : "")); n++; return t; };
      const either = () => { let l = both(); while (op("||")) { n++; l = { t: "||", l: l, r: both() }; } return l; };
      const both = () => { let l = one(); while (op("&&")) { n++; l = { t: "&&", l: l, r: one() }; } return l; };
      const one = () => {
        if (plain(ts[n]) === "!") { n++; return { t: "!", e: one() }; }
        if (op("(")) { n++; const e = either(); if (!op(")")) throw new ShellError("syntax error in [[ ]]: expected )"); n++; return e; }
        const first = word();
        if (/^-[a-zA-Z]$/.test(plain(first) || "") && ts[n] && ts[n].t === "word" && !COND_OPS.includes(plain(ts[n]))) return { t: "unary", op: plain(first), v: word() };
        if (op("<") || op(">")) { const v = ts[n++].v; return { t: "binary", l: first, op: v, r: word() }; }
        if (ts[n] && ts[n].t === "word") { const v = plain(word()); if (!COND_OPS.includes(v)) throw new ShellError("syntax error in [[ ]] near '" + (v || "word") + "'"); return { t: "binary", l: first, op: v, r: word() }; }
        return { t: "unary", op: "-n", v: first };
      };
      const all = either();
      if (n < ts.length) throw new ShellError("syntax error in [[ ]] near '" + (ts[n].v || plain(ts[n]) || "word") + "'");
      return all;
    }
    const list = parseList();
    if (k < toks.length) throw new ShellError("syntax error near '" + (toks[k].v || plain(toks[k]) || "?") + "'");
    return list;
  }

  /* ---------------- expansion ---------------- */
  let functions = {};
  let positional = [];
  const startedAt = Date.now();
  /* arrays */
  function arrayOf(name, create, assoc) {
    let a = state.arrays[name];
    if (!a && create) {
      a = state.arrays[name] = { assoc: !!assoc, map: new Map() };
      if (Object.prototype.hasOwnProperty.call(state.env, name)) { a.map.set("0", state.env[name]); delete state.env[name]; }
    }
    return a || null;
  }
  function arrayKeys(a) {
    const keys = Array.from(a.map.keys());
    return a.assoc ? keys : keys.sort((x, y) => Number(x) - Number(y));
  }
  function arrayValues(name) {
    if (name === "@" || name === "*") return positional.slice();
    const a = state.arrays[name];
    if (!a) { const v = state.env[name]; return v === undefined ? [] : [String(v)]; }
    return arrayKeys(a).map((k) => a.map.get(k));
  }
  function arrayKey(a, index) {
    if (a && a.assoc) return expandString(index, true);
    let n = Number(arith(index));
    if (n < 0 && a) { const keys = arrayKeys(a); n = keys.length ? Number(keys[keys.length - 1]) + 1 + n : 0; }
    return String(n);
  }
  function setVar(name, value, append) {
    const m = /^([A-Za-z_][A-Za-z0-9_]*)\[(.*)\]$/.exec(name);
    if (m) {
      const a = arrayOf(m[1], true);
      const key = arrayKey(a, m[2]);
      a.map.set(key, append ? (a.map.get(key) || "") + value : value);
      return;
    }
    // (declare -i n: n+=3 adds)
    if (state.integers[name]) { value = arith(append ? "(" + (getVar(name) || "0") + ")+(" + value + ")" : value); append = false; }
    const a = state.arrays[name];
    if (a) { a.map.set("0", append ? (a.map.get("0") || "") + value : value); return; }
    state.env[name] = append ? (state.env[name] || "") + value : value;
  }
  function setArray(name, values, append, assoc) {
    let a = state.arrays[name];
    if (!a || !append) { delete state.env[name]; a = state.arrays[name] = { assoc: !!(assoc || (a && a.assoc)), map: new Map() }; }
    let next = a.assoc ? 0 : (a.map.size ? Math.max.apply(null, Array.from(a.map.keys()).map(Number)) + 1 : 0);
    for (const v of values) {
      const kv = /^\[([^\]]*)\]=(.*)$/s.exec(v);
      if (kv) { const key = a.assoc ? kv[1] : String(Number(arith(kv[1]))); a.map.set(key, kv[2]); if (!a.assoc) next = Number(key) + 1; }
      else a.map.set(String(next++), v);
    }
  }
  // The words inside ( ... ) of an array assignment.
  function arrayWords(inner) {
    const words = tokenize(inner).filter((t) => t.t === "word");
    return expandWords(words);
  }
  function getVar(name) {
    if (name === "?") return String(state.last);
    if (name === "#") return String(positional.length);
    if (name === "@" || name === "*") return positional.join(name === "*" ? between() : " ");
    if (name === "PWD") return state.cwd;
    if (name === "$") return "1";
    if (name === "SECONDS") return String(Math.floor((Date.now() - startedAt) / 1000));
    if (name === "BASH_VERSION") return "5.2.21(1)-release";
    if (name === "OLDPWD") return state.oldpwd || "";
    if (Object.prototype.hasOwnProperty.call(state.arrays, name)) { const a = state.arrays[name]; return a.map.has("0") ? a.map.get("0") : ""; }
    if (name === "RANDOM") return String(Math.floor(Math.random() * 32768));
    if (/^[0-9]+$/.test(name)) return name === "0" ? state.name || "sandbox-sh" : (positional[Number(name) - 1] || "");
    const v = state.env[name];
    // (IFS has its value from the start: old=$IFS; IFS=,; ...; IFS=$old is back to blanks)
    if (v === undefined) return name === "IFS" ? " \t\n" : name === "BASH_SOURCE" ? state.name || "" : "";
    return String(v);
  }
  // $(( )) and (( )): 64-bit integers, variables (assignable), C operators.
  let arithDepth = 0;
  function arith(expr) {
    const src = expandString(String(expr), true);
    if (/^\s*-?(?:0|[1-9][0-9]*)\s*$/.test(src)) return String(int64(BigInt(src.trim())));
    let i = 0;
    const toks = [];
    while (i < src.length) {
      const c = src[i];
      if (/\s/.test(c)) { i++; continue; }
      let m = /^(0[xX][0-9a-fA-F]+|[0-9]+#[0-9a-zA-Z@_]+|[0-9]+)/.exec(src.slice(i));
      if (m) { toks.push({ t: "n", v: arithNumber(m[1]) }); i += m[1].length; continue; }
      m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(src.slice(i));
      if (m) {
        let name = m[0]; i += name.length;
        if (src[i] === "[") { let depth = 0, j = i; for (; j < src.length; j++) { if (src[j] === "[") depth++; else if (src[j] === "]") { depth--; if (depth === 0) break; } } name += src.slice(i, j + 1); i = j + 1; }
        toks.push({ t: "v", v: name }); continue;
      }
      m = /^(<<=|>>=|\*\*|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|\/=|%=|&=|\^=|\|=|[-+*/%<>=!~&^|?:(),])/.exec(src.slice(i));
      if (!m) throw new ShellError("arithmetic: syntax error near '" + src.slice(i) + "'");
      toks.push({ t: "o", v: m[0] }); i += m[0].length;
    }
    let k = 0;
    // Above 0 in a side that is not taken, as in `b != 0 && 10 / b` with no b: it is read past, and nothing in it is
    // looked up, set or divided.
    let idle = 0;
    const passing = (off, read) => { if (off) idle++; const r = read(); if (off) idle--; return r; };
    const peek = () => toks[k];
    const isOp = (v) => toks[k] && toks[k].t === "o" && toks[k].v === v;
    const readVar = (name) => {
      if (idle) return 0n;
      const m2 = /^([A-Za-z_][A-Za-z0-9_]*)\[(.*)\]$/.exec(name);
      if (!m2) needSet(name);
      const raw = (m2 ? paramExpand(m2[1] + "[" + m2[2] + "]") : getVar(name)).trim();
      if (raw === "") return 0n;
      // (what a variable holds is an expression too: a name, 1+2, 0x1f)
      if (arithDepth >= 50) throw new ShellError("arithmetic: " + name + ": expression recursion level exceeded");
      arithDepth++;
      try { return BigInt(arith(raw)); } finally { arithDepth--; }
    };
    const writeVar = (name, v) => { if (!idle) setVar(name, String(v)); return v; };
    const flag = (yes) => (yes ? 1n : 0n);
    const calc = (op, a, b) => {
      switch (op) {
        case "*": return int64(a * b);
        case "/": case "%":
          if (b === 0n) { if (idle) return 0n; throw new ShellError("arithmetic: division by 0"); }
          return int64(op === "/" ? a / b : a % b);
        case "+": return int64(a + b);
        case "-": return int64(a - b);
        case "<<": return int64(a << (b & 63n));
        case ">>": return a >> (b & 63n);
        case "<": return flag(a < b);
        case "<=": return flag(a <= b);
        case ">": return flag(a > b);
        case ">=": return flag(a >= b);
        case "==": return flag(a === b);
        case "!=": return flag(a !== b);
        case "&": return a & b;
        case "^": return a ^ b;
        case "|": return a | b;
      }
      throw new ShellError("arithmetic: unknown operator " + op);
    };
    function primary() {
      const t = toks[k++];
      if (!t) throw new ShellError("arithmetic: expression expected");
      if (t.t === "n") return t.v;
      if (t.t === "v") {
        const old = readVar(t.v);
        if (isOp("++") || isOp("--")) writeVar(t.v, calc(toks[k++].v[0], old, 1n));
        return old;
      }
      if (t.v === "(") { const v = comma(); if (!isOp(")")) throw new ShellError("arithmetic: ) expected"); k++; return v; }
      if (t.v === "++" || t.v === "--") { const n = toks[k++]; if (!n || n.t !== "v") throw new ShellError("arithmetic: variable expected after " + t.v); return writeVar(n.v, calc(t.v[0], readVar(n.v), 1n)); }
      if (t.v === "-") return int64(-primary());
      if (t.v === "+") return primary();
      if (t.v === "!") return flag(primary() === 0n);
      if (t.v === "~") return ~primary();
      throw new ShellError("arithmetic: syntax error near '" + t.v + "'");
    }
    function power() {
      let a = primary();
      if (!isOp("**")) return a;
      k++;
      let n = power(), v = 1n;
      if (n < 0n) { if (idle) return 0n; throw new ShellError("arithmetic: exponent less than 0"); }
      for (; n > 0n; n >>= 1n) { if (n & 1n) v = int64(v * a); a = int64(a * a); }
      return v;
    }
    const levels = [["*", "/", "%"], ["+", "-"], ["<<", ">>"], ["<", "<=", ">", ">="], ["==", "!="], ["&"], ["^"], ["|"]];
    function binary(level) {
      if (level < 0) return power();
      let a = binary(level - 1);
      while (peek() && peek().t === "o" && levels[level].includes(peek().v)) { const op = toks[k++].v; a = calc(op, a, binary(level - 1)); }
      return a;
    }
    function logicAnd() { let a = binary(levels.length - 1); while (isOp("&&")) { k++; const no = a === 0n; const b = passing(no, () => binary(levels.length - 1)); a = flag(!no && b !== 0n); } return a; }
    function logicOr() { let a = logicAnd(); while (isOp("||")) { k++; const yes = a !== 0n; const b = passing(yes, logicAnd); a = flag(yes || b !== 0n); } return a; }
    function ternary() {
      const c = logicOr();
      if (!isOp("?")) return c;
      k++;
      const a = passing(c === 0n, assign);
      if (!isOp(":")) throw new ShellError("arithmetic: : expected");
      k++;
      const b = passing(c !== 0n, assign);
      return c !== 0n ? a : b;
    }
    function assign() {
      const t = toks[k], op = toks[k + 1];
      if (t && t.t === "v" && op && op.t === "o" && /^(=|\+=|-=|\*=|\/=|%=|<<=|>>=|&=|\^=|\|=)$/.test(op.v)) {
        k += 2;
        const b = assign();
        return writeVar(t.v, op.v === "=" ? b : calc(op.v.slice(0, -1), readVar(t.v), b));
      }
      return ternary();
    }
    function comma() { let a = assign(); while (isOp(",")) { k++; a = assign(); } return a; }
    if (!toks.length) return "0";
    const value = comma();
    if (k < toks.length) throw new ShellError("arithmetic: syntax error near '" + (toks[k].v) + "'");
    return String(value);
  }
  function int64(v) { return BigInt.asIntN(64, v); }
  // 0x1f, 017 (octal), 2#1010, 42.
  function arithNumber(t) {
    if (/^0[xX]/.test(t)) return int64(BigInt(t));
    const based = /^([0-9]+)#(.*)$/.exec(t);
    if (!based) return int64(/^0[0-7]+$/.test(t) ? BigInt("0o" + t.slice(1)) : BigInt(t));
    const base = Number(based[1]);
    let v = 0n;
    for (const ch of base <= 36 ? based[2].toLowerCase() : based[2]) {
      const d = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ@_".indexOf(ch);
      if (base < 2 || base > 64 || d >= base) throw new ShellError("arithmetic: " + t + ": value too great for base");
      v = v * BigInt(base) + BigInt(d);
    }
    return int64(v);
  }
  // Whether a name holds a value, an empty one included.
  function isSet(name) {
    const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
    if (/^[0-9]+$/.test(name)) return Number(name) <= positional.length;
    const m = /^([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]$/.exec(name);
    if (m) { const a = state.arrays[m[1]]; return a ? a.map.has(arrayKey(a, m[2])) : arrayKey(null, m[2]) === "0" && has(state.env, m[1]); }
    return has(state.env, name) || has(state.arrays, name) || !/^[A-Za-z_]/.test(name) || getVar(name) !== "";
  }
  // set -u: a variable that was never set ends the line, so that rm -rf "$DIR/build" does not run with no DIR.
  // (what a shell sets by itself is not reported where this one has no such value)
  function needSet(name) {
    if (state.nounset && !isSet(name) && !/^(UID|EUID|PPID|HOSTNAME|HOSTTYPE|MACHTYPE|OSTYPE|LINENO|OLDPWD|OPTIND|SHLVL|BASH_SOURCE|FUNCNAME|PIPESTATUS)\b/.test(name)) throw new ShellError(name + ": unbound variable");
  }
  // The text of a ${...} form, given what is between its braces.
  function paramExpand(inner, inQuotes) {
    const v = paramValues(inner, inQuotes);
    return Array.isArray(v) ? v.join(inQuotes && /^[A-Za-z0-9_]*\[?\*/.test(inner) ? between() : " ") : v;
  }
  // The same, with [@] and @ as the list they stand for.
  function paramValues(inner, inQuotes) {
    const bad = () => { throw new ShellError("${" + inner + "}: bad substitution"); };
    // ${#x} is a length, ${!x} the variable x names (${!arr[@]}: an array's keys).
    const lead = inner.length > 1 && (inner[0] === "#" || inner[0] === "!") ? inner[0] : "";
    let ref = lead ? inner.slice(1) : inner, m;
    // The name at the start of `ref`, its index, and the operator after them.
    const read = () => {
      const head = /^([A-Za-z_][A-Za-z0-9_]*|[0-9]+|[?#@*$!-])/.exec(ref);
      if (!head) bad();
      let rest = ref.slice(head[1].length), index = null;
      if (rest[0] === "[" && /^[A-Za-z_]/.test(head[1])) {
        let depth = 0, j = 0;
        for (; j < rest.length; j++) { if (rest[j] === "[") depth++; else if (rest[j] === "]" && --depth === 0) break; }
        if (j >= rest.length || j === 1) bad();
        index = rest.slice(1, j); rest = rest.slice(j + 1);
      }
      return { name: head[1], index: index, rest: rest, all: (index === null ? head[1] : index) === "@" || (index === null ? head[1] : index) === "*" };
    };
    let p = read();
    if (lead === "!") {
      if (p.index !== null) {
        if (!p.all || p.rest) bad();
        const a = state.arrays[p.name];
        return a ? arrayKeys(a) : (p.name in state.env ? ["0"] : []);
      }
      if (p.rest === "*" || p.rest === "@") return Object.keys(state.env).concat(Object.keys(state.arrays)).filter((n) => n.startsWith(p.name)).sort();
      ref = getVar(p.name) + p.rest;
      p = read();
    }
    const whole = p.index === null ? p.name : p.name + "[" + p.index + "]";
    if (!p.all && !/^:?[-=+?]/.test(p.rest)) needSet(whole);
    let v;
    if (p.all) v = arrayValues(p.name);
    else if (p.index === null) v = getVar(p.name);
    else {
      const a = state.arrays[p.name], key = arrayKey(a || null, p.index);
      v = a ? (a.map.has(key) ? a.map.get(key) : "") : key === "0" ? getVar(p.name) : "";
    }
    if (lead === "#") { if (p.rest) bad(); return String(v.length); }
    const rest = p.rest;
    if (!rest) return v;
    const each = (fn) => (p.all ? v.map(fn) : fn(v));
    if ((m = /^(:?)([-=+?])([\s\S]*)$/.exec(rest))) {
      const missing = m[1] ? (p.all ? v.join(" ") : v) === "" : p.all ? !v.length : !isSet(whole);
      const word = () => paramWord(m[3], inQuotes, false);
      if (m[2] === "+") return missing ? "" : word();
      if (!missing) return v;
      if (m[2] === "?") throw new ShellError(whole + ": " + (word() || "parameter not set"));
      const text = word();
      if (m[2] === "=") { if (p.all || !/^[A-Za-z_]/.test(p.name)) bad(); setVar(whole, text); }
      return text;
    }
    if (rest[0] === ":") {
      const at = splitAt(rest, 1, ":");
      let from = Number(arith(rest.slice(1, at < 0 ? rest.length : at)));
      const n = at < 0 ? undefined : Number(arith(rest.slice(at + 1)));
      // (${@:1} is $1 and what follows: $0 is at 0)
      const of = p.all && p.index === null ? [getVar("0")].concat(v) : v;
      if (from < 0) from = Math.max(0, of.length + from);
      return of.slice(from, n === undefined ? of.length : n < 0 ? Math.max(from, of.length + n) : from + n);
    }
    if ((m = /^(##?|%%?)([\s\S]*)$/.exec(rest))) {
      const pat = paramWord(m[2], inQuotes, true);
      const src = globSource(pat, false, m[1] === "#");
      if (m[1][0] === "#") { const re = new RegExp("^(?:" + src + ")", "s"); return each((t) => t.replace(re, "")); }
      if (m[1] === "%%") { const re = new RegExp("(?:" + src + ")$", "s"); return each((t) => t.replace(re, "")); }
      const re = new RegExp("^(.*)(?:" + src + ")$", "s");
      return each((t) => { const hit = re.exec(t); return hit ? hit[1] : t; });
    }
    if (rest[0] === "/") {
      const kind = /^[/#%]/.test(rest.slice(1)) ? rest[1] : "";
      // (in ${path////-} the third / is the text to look for)
      const from = 1 + kind.length, at = splitAt(rest, kind === "/" && rest[from] === "/" ? from + 1 : from, "/");
      const pat = paramWord(rest.slice(from, at < 0 ? rest.length : at), inQuotes, true);
      const put = at < 0 ? "" : paramWord(rest.slice(at + 1), inQuotes, false);
      if (pat === "") return v;
      const re = new RegExp((kind === "#" ? "^" : "") + "(?:" + globSource(pat, false) + ")" + (kind === "%" ? "$" : ""), kind === "/" ? "gs" : "s");
      return each((t) => t.replace(re, (hit) => (hit === "" && t !== "" ? "" : put)));
    }
    if ((m = /^(\^\^?|,,?)([\s\S]*)$/.exec(rest))) {
      const only = m[2] ? globToRegex(paramWord(m[2], inQuotes, true), false) : null;
      const turn = (c) => (only && !only.test(c) ? c : m[1][0] === "^" ? c.toUpperCase() : c.toLowerCase());
      return each((t) => { const cs = Array.from(t); return (m[1].length === 2 ? cs.map(turn) : cs.map((c, n) => (n ? c : turn(c)))).join(""); });
    }
    return bad();
  }
  // The first `ch` at or after s[j] that is not quoted, escaped or inside a $-form; -1 for none.
  function splitAt(s, j, ch) {
    for (; j < s.length; j++) {
      const c = s[j];
      if (c === ch) return j;
      if (c === "\\") { j++; continue; }
      if (c === "'" || c === '"') { const k = c === "'" ? s.indexOf("'", j + 1) : closes(s, j + 1, '"', true); if (k > 0) j = k; continue; }
      if (c === "$" && (s[j + 1] === "{" || s[j + 1] === "(")) { const k = closes(s, j + 2, s[j + 1] === "{" ? "}" : ")", false); if (k > 0) j = k; }
    }
    return -1;
  }
  // A word inside ${...}: the default after :-, or a pattern. Its quotes come off and its $-forms are expanded; in a
  // pattern, what was quoted or escaped is matched as it is written.
  function paramWord(raw, inQuotes, pattern) {
    if (!/[\\'"$`]/.test(raw)) return raw;
    const plainly = (t) => (pattern ? t.replace(/[*?[\]\\]/g, "\\$&") : t);
    let out = "";
    for (let i = 0; i < raw.length; i++) {
      const c = raw[i];
      if (c === "\\" && i + 1 < raw.length) {
        i++;
        out += (inQuotes && !pattern && !"$`\"\\}".includes(raw[i]) ? "\\" : "") + plainly(raw[i]);
      } else if (c === "'" && (!inQuotes || pattern) && raw.indexOf("'", i + 1) > 0) {
        const end = raw.indexOf("'", i + 1);
        out += plainly(raw.slice(i + 1, end)); i = end;
      } else if (c === '"' && closes(raw, i + 1, '"', true) > 0) {
        const end = closes(raw, i + 1, '"', true);
        out += plainly(expandString(raw.slice(i + 1, end), true, "$`\"\\\n")); i = end;
      } else if (c === "$" && raw[i + 1] === "'" && (!inQuotes || pattern) && ansiEnd(raw, i + 2) > 0) {
        const end = ansiEnd(raw, i + 2);
        out += plainly(ansiText(raw.slice(i + 2, end))); i = end;
      } else if (c === "`" && tickEnd(raw, i + 1) > 0) {
        const end = tickEnd(raw, i + 1);
        out += runSub(ticked(raw.slice(i + 1, end))).replace(/\n+$/, ""); i = end;
      } else if (c === "$") {
        const d = expandDollar(raw, i, inQuotes);
        out += d.text; i = d.end;
      } else out += c;
    }
    return out;
  }
  // The $-form that starts at s[i]: its text, and where it ends. A $ that starts none stands for itself.
  function expandDollar(s, i, inQuotes) {
    const next = s[i + 1];
    if (next === "(" || next === "{") {
      const end = closes(s, i + 2, next === "(" ? ")" : "}", next === "{" && inQuotes);
      if (end < 0) throw new ShellError("bad substitution: $" + next + " is never closed, near '" + s.slice(i, i + 40).split("\n")[0] + "'");
      const inner = s.slice(i + 2, end);
      if (next === "{") return { text: paramExpand(inner, inQuotes), end: end };
      if (inner[0] === "(" && closes(inner, 1, ")", false) === inner.length - 1) return { text: arith(inner.slice(1, -1)), end: end };
      const direct = /^\s*<\s*(\S+)\s*$/.exec(inner);
      return { text: (direct ? fs.read(expandString(direct[1])) : runSub(inner)).replace(/\n+$/, ""), end: end };
    }
    const m = /^([A-Za-z_][A-Za-z0-9_]*|[0-9?#@*$])/.exec(s.slice(i + 1, i + 200));
    if (!m) return { text: "$", end: i };
    needSet(m[1]);
    return { text: getVar(m[1]), end: i + m[1].length };
  }
  // Expand the $-forms in s. `escapes`: the characters a backslash before them only quotes (a heredoc's, a "..."'s).
  function expandString(s, inQuotes, escapes) {
    if (!s.includes("$") && !(escapes && s.includes("\\"))) return s;
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (escapes && c === "\\" && i + 1 < s.length && escapes.includes(s[i + 1])) { if (s[++i] !== "\n") out += s[i]; continue; }
      if (c !== "$") { out += c; continue; }
      const d = expandDollar(s, i, !!inQuotes);
      out += d.text; i = d.end;
    }
    return out;
  }
  // What the command whose words are being expanded reads: a $(cat) in them reads it too.
  let wordsInput = "";
  function runSub(src) {
    const reads = wordsInput;
    let r;
    // (bash does not carry set -e into $(...))
    try { r = ownShell(() => { state.errexit = false; return runSource(src, reads); }); } finally { wordsInput = reads; }
    if (r.err) stderrSink.push(r.err);
    state.sub = r.code;
    return r.out;
  }
  // A shell of its own: ( ... ), $( ... ) and a script. An exit ends only it, with what it printed; what it sets, turns
  // on, moves to or traps is gone when it ends, and its EXIT trap runs before that, while its variables are still there.
  function ownShell(run) {
    const saved = { cwd: state.cwd, env: Object.assign({}, state.env), arrays: state.arrays, integers: state.integers, errexit: state.errexit, pipefail: state.pipefail, nounset: state.nounset, noglob: state.noglob, errtrace: state.errtrace, noclobber: state.noclobber, traps: state.traps };
    state.arrays = copyArrays(); state.integers = Object.assign({}, state.integers);
    // (set -E: the ERR trap goes along)
    state.traps = state.errtrace && state.traps.ERR ? { ERR: state.traps.ERR } : {};
    try {
      let r;
      try { r = run(); } catch (e) { if (e instanceof ShellExit) r = carried(e, e.code); else throw e; }
      return exitTrap(r);
    } finally { Object.assign(state, saved); }
  }
  // The EXIT trap runs as a shell ends, after an exit too.
  function exitTrap(r) {
    const commands = state.traps.EXIT;
    if (!commands) return r;
    delete state.traps.EXIT;
    state.last = r.code;
    let t;
    try { t = runSource(commands, ""); } catch (e) { t = ended(e); }
    return accResult(add(add(Acc(), r), t), r.code);
  }
  // trap '...' ERR: run for a command that failed where set -e would end the shell.
  function errTrap(code) {
    const commands = state.traps.ERR;
    delete state.traps.ERR;
    try { return runSource(commands, ""); }
    finally { if (!state.traps.ERR) state.traps.ERR = commands; state.last = code; }
  }
  function copyArrays() { const out = {}; for (const n of Object.keys(state.arrays)) out[n] = { assoc: state.arrays[n].assoc, map: new Map(state.arrays[n].map) }; return out; }
  let stderrSink = [];
  function hasGlob(s) { return /[*?[]/.test(s); }
  function globToRegex(pat, pathMode) { return new RegExp("^" + globSource(pat, pathMode) + "$", "s"); }
  // A glob as a regular expression's source; a backslash quotes the character after it. `lazy`: * takes as little as it can.
  function globSource(pat, pathMode, lazy) {
    // Its parts, and which of them are stars.
    const parts = [], stars = [];
    const star = (any) => { stars.push(parts.length); parts.push(any); };
    for (let i = 0; i < pat.length; i++) {
      const c = pat[i];
      if (c === "\\" && i + 1 < pat.length) { parts.push(pat[++i].replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&")); continue; }
      if (c === "*") {
        if (pathMode && pat[i + 1] === "*") { i++; if (pat[i + 1] === "/") { stars.push(parts.length); parts.push("(?:.*/)?"); i++; } else star(".*"); }
        else star(pathMode ? "[^/]*" : ".*");
      } else if (c === "?") parts.push(pathMode ? "[^/]" : ".");
      else if (c === "[") {
        let j = pat.indexOf("]", i + 2);
        // (the ] of a [:alpha:] inside it is not its end)
        while (j > 0 && pat[j - 1] === ":" && pat.lastIndexOf("[:", j) > i && pat.lastIndexOf("[:", j) > pat.lastIndexOf(":]", j - 2)) j = pat.indexOf("]", j + 1);
        if (j < 0) { parts.push("\\["); continue; }
        let cls = pat.slice(i + 1, j);
        if (cls[0] === "!") cls = "^" + cls.slice(1);
        cls = "[" + posixClasses(cls.replace(/\\/g, "\\\\")) + "]";
        try { new RegExp(cls); } catch (e) { parts.push("\\["); continue; }
        // (in a path, [!a] is no more a / than * is)
        parts.push((pathMode && cls[1] === "^" ? "(?!\\/)" : "") + cls); i = j;
      } else parts.push(c.replace(/[.+^${}()|\]\\/]/g, "\\$&"));
    }
    // A star that has another after it takes the first place where what stands between them fits, and keeps it: a later
    // place would leave the next star less. Trying them all is what makes *a*a*a*a*a*b on a long name take hours.
    let re = parts.slice(0, stars.length ? stars[0] : parts.length).join("");
    stars.forEach((at, n) => {
      const any = parts[at], next = stars[n + 1], text = parts.slice(at + 1, next).join("");
      // (**/ is only at the start of a name, so not every place will do for it)
      if (next !== undefined && any.endsWith("*") && (any === parts[next] || parts[next] === ".*")) re += "(?=(?<star" + n + ">" + any + "?" + text + "))\\k<star" + n + ">";
      else re += (lazy ? any.replace(/\*$/, "*?") : any) + text;
    });
    return re;
  }
  function globExpand(pattern) {
    // pattern is relative to cwd or absolute; returns matches in the same form. (`*/` is the folders, never a file)
    if (/[^/]\/+$/.test(pattern)) return globExpand(pattern.replace(/\/+$/, "")).filter((p) => fs.isDir(p)).map((p) => p + "/");
    const abs = pattern.startsWith("/");
    const base = abs ? "/" : state.cwd;
    const segs = pattern.split("/").filter((s, idx) => s !== "" || idx === 0).filter((s) => s !== "");
    if (segs.some((s) => s === "**")) {
      const idx = segs.findIndex((s) => hasGlob(s));
      const rootRel = segs.slice(0, idx).join("/");
      const root = normPath(base + "/" + rootRel);
      const re = globToRegex(segs.slice(idx).join("/"), true);
      const walked = fs.walk(root, false);
      const out = [];
      for (const e of walked.entries) {
        const rel = root === "/" ? e.path : e.path.slice(root.length);
        if (re.test(rel)) out.push((abs ? "/" : "") + (rootRel ? rootRel + "/" : "") + rel);
      }
      return out.sort();
    }
    let results = [""];
    for (let n = 0; n < segs.length; n++) {
      const seg = segs[n];
      const next = [];
      for (const prefix of results) {
        const dirAbs = normPath(base + "/" + prefix);
        if (!hasGlob(seg.replace(/\\./g, ""))) { const name = seg.replace(/\\(.)/g, "$1"); next.push(prefix ? prefix + "/" + name : name); continue; }
        let entries;
        try { entries = fs.list(dirAbs); } catch (e) { continue; }
        const re = globToRegex(seg, true);
        for (const e of entries) {
          if (e.name.startsWith(".") && !seg.startsWith(".")) continue;
          if (n < segs.length - 1 && e.type !== "dir") continue;
          if (re.test(e.name)) next.push(prefix ? prefix + "/" + e.name : e.name);
        }
      }
      results = next;
    }
    results = results.filter((r) => fs.stat(normPath(base + "/" + r)) !== null);
    return results.map((r) => (abs ? "/" : "") + r).sort();
  }
  // Expand one word token into zero or more fields.
  // Cut a text at the characters of IFS: blanks in it run together, each other one ends a field, and with `most` the
  // last field is all that is left. Each piece says whether the cut after it was made by one that is not a blank.
  function ifsCut(text, most) {
    const ifs = state.env.IFS !== undefined ? state.env.IFS : " \t\n";
    if (ifs === "") return [{ s: text, hard: false }];
    const one = (chars) => "[" + chars.replace(/[\]\\^-]/g, "\\$&") + "]";
    const blank = ifs.replace(/[^ \t\n]/g, ""), other = ifs.replace(/[ \t\n]/g, "");
    const cut = new RegExp([other ? (blank ? one(blank) + "*" : "") + "(" + one(other) + ")" + (blank ? one(blank) + "*" : "") : "", blank ? one(blank) + "+" : ""].filter(Boolean).join("|"), "g");
    const out = [];
    let from = 0, m;
    while ((!most || out.length < most - 1) && (m = cut.exec(text))) { out.push({ s: text.slice(from, m.index), hard: !!(other && m[1]) }); from = m.index + m[0].length; }
    out.push({ s: text.slice(from), hard: false });
    return out;
  }
  // What "$*" and "${arr[*]}" put between the items.
  function between() { return state.env.IFS === undefined ? " " : state.env.IFS.slice(0, 1); }
  function expandWord(tok, opts) {
    opts = opts || {};
    const fields = [];
    let cur = "", curGlob = "", has = false, quotedAny = false;
    const flush = () => { if (has || quotedAny) fields.push({ s: cur, g: curGlob }); cur = ""; curGlob = ""; has = false; quotedAny = false; };
    tok.parts.forEach((part, idx) => {
      if (part.q === 3) {
        const text = runSub(part.s);
        const path = "/dev/fd/" + (virtualNext++);
        virtualFiles[path] = text;
        cur += path; curGlob += path; has = true;
        return;
      }
      if (part.q === 4) { cur += "(" + part.s + ")"; curGlob += "(" + part.s + ")"; has = true; return; }
      if (part.q === 2) {
        // "$@" and "${arr[@]}" (cut or changed too: "${@:2}", "${arr[@]%.js}") are a word for each item.
        const form = part.s === "$@" ? "@" : /^\$\{!?(@|[A-Za-z_][A-Za-z0-9_]*\[@\])/.test(part.s) && closes(part.s, 2, "}", true) === part.s.length - 1 ? part.s.slice(2, -1) : null;
        const list = form === null ? null : paramValues(form, true);
        if (Array.isArray(list)) {
          list.forEach((el, n) => { if (n > 0) flush(); cur += el; curGlob += el.replace(/[*?[\]\\]/g, "\\$&"); quotedAny = true; });
          if (!list.length && tok.parts.length === 1) quotedAny = false;
          return;
        }
      }
      if (part.q === 1) { cur += part.s; curGlob += part.s.replace(/[*?[\]\\]/g, "\\$&"); quotedAny = true; return; }
      let text = part.s;
      if (part.q === 0 && idx === 0 && (text === "~" || text.startsWith("~/"))) text = "/" + text.slice(1).replace(/^\//, "");
      const expanded = expandString(text, part.q === 2);
      if (part.q === 2) { cur += expanded; curGlob += expanded.replace(/[*?[\]\\]/g, "\\$&"); quotedAny = true; return; }
      const splitting = !opts.noSplit && text.includes("$");
      if (!splitting) { cur += expanded; curGlob += expanded; if (expanded !== "") has = true; return; }
      ifsCut(expanded).forEach((piece, n) => {
        if (n > 0) flush();
        cur += piece.s; curGlob += piece.s; if (piece.s !== "" || piece.hard) has = true;
      });
    });
    flush();
    // (as a pattern: what was quoted keeps a backslash before its * ? [ ], see globSource)
    if (opts.pattern) return fields.map((f) => f.g);
    if (opts.noGlob) return fields.map((f) => f.s);
    const out = [];
    for (const f of fields) {
      if (!state.noglob && hasGlob(f.g.replace(/\\[*?[\]\\]/g, ""))) {
        const matches = globExpand(f.g);
        if (matches.length) { out.push.apply(out, matches); continue; }
      }
      out.push(f.s);
    }
    return out;
  }
  // Brace expansion, on unquoted text only: {a,b}c, {1..10}, {a..e}, {01..10..2}.
  function braceExpandText(text) {
    for (let i = 0; i < text.length; i++) {
      if (text[i] !== "{" || (i > 0 && text[i - 1] === "$")) continue;
      let depth = 0, j = i, commas = [];
      for (; j < text.length; j++) {
        if (text[j] === "{") depth++;
        else if (text[j] === "}") { depth--; if (depth === 0) break; }
        else if (text[j] === "," && depth === 1) commas.push(j);
      }
      if (j >= text.length) return [text];
      const inner = text.slice(i + 1, j), pre = text.slice(0, i), post = text.slice(j + 1);
      let alts = null;
      if (commas.length) {
        alts = [];
        let from = i + 1;
        for (const c of commas.concat([j])) { alts.push(text.slice(from, c)); from = c + 1; }
      } else {
        const r = /^(-?\d+|[A-Za-z])\.\.(-?\d+|[A-Za-z])(?:\.\.(-?\d+))?$/.exec(inner);
        if (r) {
          alts = [];
          const step = Math.abs(Number(r[3] || 1)) || 1;
          if (/^-?\d+$/.test(r[1]) && /^-?\d+$/.test(r[2])) {
            const a = Number(r[1]), b = Number(r[2]);
            const width = /^-?0\d/.test(r[1]) || /^-?0\d/.test(r[2]) ? Math.max(r[1].replace("-", "").length, r[2].replace("-", "").length) : 0;
            for (let n = a; a <= b ? n <= b : n >= b; n += a <= b ? step : -step) { const t = String(Math.abs(n)).padStart(width, "0"); alts.push((n < 0 ? "-" : "") + t); if (alts.length > 100000) break; }
          } else if (!/\d/.test(r[1] + r[2])) {
            const a = r[1].charCodeAt(0), b = r[2].charCodeAt(0);
            for (let n = a; a <= b ? n <= b : n >= b; n += a <= b ? step : -step) alts.push(String.fromCharCode(n));
          }
        }
      }
      if (!alts) continue;
      const out = [];
      for (const alt of alts) for (const rest of braceExpandText(alt + post)) out.push(pre + rest);
      return out;
    }
    return [text];
  }
  function braceExpand(tok) {
    let words = [[]];
    for (const part of tok.parts) {
      const alts = part.q === 0 && /\{/.test(part.s) ? braceExpandText(part.s) : [part.s];
      const next = [];
      for (const w of words) for (const a of alts) next.push(w.concat([{ s: a, q: part.q }]));
      words = next;
    }
    return words.map((parts) => ({ t: "word", parts: parts }));
  }
  const DECLARES = ["local", "declare", "typeset", "readonly", "export"];
  function expandWords(toks) {
    const out = [];
    // (`local dir=$1` is an assignment too: a folder called "my dir" stays one word)
    const declares = DECLARES.includes(plain(toks[0]));
    for (const t of toks) {
      if (declares && t.parts[0].q === 0 && /^[A-Za-z_][A-Za-z0-9_]*\+?=/.test(t.parts[0].s)) out.push(expandWord(t, { noSplit: true, noGlob: true }).join(""));
      else for (const b of braceExpand(t)) out.push.apply(out, expandWord(b));
    }
    return out;
  }

  /* ---------------- execution ---------------- */
  function R(out, err, code) { return { out: out || "", err: err || "", code: code || 0 }; }

  // The order a result's stdout and stderr were written in, as runs of [fd, length], oldest first, so the terminal
  // (and 2>&1) shows an error where it came rather than after all the output. One command's own result is its stdout,
  // then its stderr; a list, a loop or a branch keeps the order of the commands in it.
  function seqOf(r) { return r.seq || [[1, r.out.length], [2, r.err.length]]; }
  function pushRun(seq, fd, n) {
    if (!n) return;
    const last = seq[seq.length - 1];
    if (last && last[0] === fd) last[1] += n; else seq.push([fd, n]);
  }
  // What a list, a loop or a branch has written so far: each command's result is added after the ones before it.
  function Acc() { return { out: "", err: "", seq: [], code: 0 }; }
  function add(acc, r) {
    acc.out += r.out || ""; acc.err += r.err || "";
    for (const s of seqOf({ out: r.out || "", err: r.err || "", seq: r.seq })) pushRun(acc.seq, s[0], s[1]);
    return acc;
  }
  function withSeq(r, seq) { r.seq = seq; return r; }
  function accResult(acc, code) { return withSeq(R(acc.out, acc.err, code), acc.seq); }
  // Both streams as one, in the order they were written (2>&1, and the terminal).
  function interleave(r) {
    let out = "", i = 0, j = 0;
    for (const [fd, n] of seqOf(r)) {
      if (fd === 1) { out += r.out.slice(i, i + n); i += n; } else { out += r.err.slice(j, j + n); j += n; }
    }
    return out + r.out.slice(i) + r.err.slice(j);
  }
  // exit, return, break and continue leave the commands they are in by throwing, and so does an error that ends the
  // command line (a bad substitution, a division by 0): each level they pass through puts what its own commands wrote so
  // far in front of what they carry, so `echo a; exit 1` still prints "a".
  function carry(e, acc) {
    if (!e || typeof e !== "object") return e;
    const all = add(add(Acc(), acc), { out: e.out || "", err: e.err || "", seq: e.seq });
    e.out = all.out; e.err = all.err; e.seq = all.seq;
    return e;
  }
  // What an exit (or a return, a break) carried, as a result.
  function carried(e, code) { return withSeq(R(e.out, e.err, code), seqOf({ out: e.out || "", err: e.err || "", seq: e.seq })); }

  function applyRedirs(redirs, stdin) {
    // Returns {stdin, outFile, errFile, outAppend, errAppend, errToOut, outToErr, errAsOut}.
    const r = { stdin: stdin, out: null, err: null, outAppend: false, errAppend: false, errToOut: false, outToErr: false, errAsOut: false };
    for (const rd of redirs) {
      if (rd.op === "<<" || rd.op === "<<-") {
        const h = rd.heredoc;
        r.stdin = h.quoted ? h.body : expandString(h.body, true, "$`\\\n");
        continue;
      }
      const target = expandWord(rd.target, { noSplit: true }).join(" ");
      const fd = rd.fd;
      switch (rd.op) {
        case "<":
          if (target === DEVNULL) { r.stdin = ""; break; }
          try { r.stdin = fs.read(target); } catch (e) { throw new ShellError(target + ": " + fileErr(e)); }
          break;
        case "<<<": r.stdin = target + "\n"; break;
        case ">": case ">>":
          if (target === "/dev/stderr") { if (fd !== 2) r.outToErr = true; break; }
          if (target === "/dev/stdout") { if (fd === 2) r.errToOut = true; break; }
          canWrite(target, rd.op === ">" && !rd.over);
          // (of two files in > a > b, the first is made and left empty)
          if (fd !== 2 && r.out !== null && r.out !== DEVNULL) (r.outAppend ? fs.append : fs.write)(r.out, "");
          if (fd === 2) { r.err = target; r.errAppend = rd.op === ">>"; }
          else {
            // (`2>&1 > file`: what is said on stderr goes where the output went before, and only the output to the file)
            if (r.errToOut && r.out === null) { r.errToOut = false; r.errAsOut = true; }
            r.out = target; r.outAppend = rd.op === ">>";
          }
          break;
        case "&>": case "&>>": canWrite(target, rd.op === "&>"); r.out = target; r.outAppend = rd.op === "&>>"; r.errToOut = true; break;
        case ">&":
          if (target === "1" && fd === 2) r.errToOut = true;
          else if (target === "2" && (fd === 1 || fd === null)) r.outToErr = true;
          // (2>&- and >&- close the stream; a number is never a file's name)
          else if (target === "-") { if (fd === 2) r.err = DEVNULL; else if (fd === null || fd === 1) r.out = DEVNULL; }
          else if (/^[0-9]+$/.test(target)) { if (Number(target) > 2) throw new ShellError(target + ": Bad file descriptor (there are only 0, 1 and 2 here)"); }
          else if (fd === null || fd === 1) { canWrite(target, true); r.out = target; r.errToOut = true; }
          break;
        case "<&": break;
      }
    }
    return r;
  }
  // A shell opens a redirect's file before it runs the command: where it cannot, the command does not run.
  function canWrite(target, anew) {
    if (target === DEVNULL) return;
    if (target === "") throw new ShellError("the file to write to has no name (an empty variable?)");
    const st = fs.stat(target);
    if (st && st.type === "dir") throw new ShellError(target + ": Is a directory");
    if (target.endsWith("/")) throw new ShellError(target + ": Not a directory");
    if (st && anew && state.noclobber) throw new ShellError(target + ": cannot overwrite existing file");
    if (st) return;
    const dir = dirName(target), up = fs.stat(dir);
    if (!up) throw new ShellError(target + ": No such file or directory (make the folder first: mkdir -p " + dir + ")");
    if (up.type !== "dir") throw new ShellError(target + ": Not a directory");
  }
  function finishRedirs(r, res) {
    let out = res.out, err = res.err, seq = seqOf(res);
    // (2>&1 and >&2 merge the streams in the order they were written)
    if (r.errToOut) { out = interleave(res); err = ""; seq = [[1, out.length]]; }
    if (r.outToErr) { err = interleave({ out: out, err: err, seq: seq }); out = ""; seq = [[2, err.length]]; }
    if (r.out !== null) {
      // A binary result (gzip -c) holds one byte per character: write the bytes.
      if (r.out !== DEVNULL && res.binary && !r.errToOut) {
        let bytes = Uint8Array.from(out, (ch) => ch.charCodeAt(0) & 255);
        if (r.outAppend && fs.isFile(r.out)) {
          const old = Uint8Array.fromBase64(call("fs.readb64", resolve(r.out)));
          const all = new Uint8Array(old.length + bytes.length);
          all.set(old, 0); all.set(bytes, old.length); bytes = all;
        }
        call("fs.writeb64", filePath(r.out), bytes.toBase64());
      } else if (r.out !== DEVNULL) (r.outAppend ? fs.append : fs.write)(r.out, out);
      out = "";
      seq = seq.filter((s) => s[0] !== 1);
    }
    if (r.err !== null) {
      if (r.err !== DEVNULL) (r.errAppend ? fs.append : fs.write)(r.err, err);
      err = "";
      seq = seq.filter((s) => s[0] !== 2);
    }
    if (r.errAsOut) return R(err, "", res.code);
    return withSeq(R(out, err, res.code), seq);
  }

  // What the running commands read from. `read` takes its line off it, so that in `{ read head; sort; } < t.csv` and
  // `while read a; do read b; ...; done` the next one reads on from there.
  let feed = { text: "" };
  function feeding(text, run) {
    const outer = feed;
    feed = { text: text || "" };
    try { return run(); } finally { feed = outer; }
  }
  // The input of the commands of a list: what is left of the feed, where that is what the list was given.
  function remaining(stdin) { return feed.text === (stdin || "") ? () => feed.text : () => stdin; }
  // A command that reads all of its input leaves nothing for the next one.
  function drained(stdin) { if (stdin && feed.text === stdin) feed.text = ""; }
  function readUntil(delimiter) {
    const end = feed.text.indexOf(delimiter);
    const line = end < 0 ? feed.text : feed.text.slice(0, end);
    feed.text = end < 0 ? "" : feed.text.slice(end + 1);
    return line;
  }

  function runList(list, stdin) {
    const acc = Acc(), left = remaining(stdin);
    let code = 0;
    try {
      for (const item of list.items) {
        const r = runAndOr(item, left());
        add(acc, r); code = r.code;
        state.last = code;
        if (acc.out.length > MAX_STREAM * 2 || acc.err.length > MAX_STREAM * 2) break;
      }
    } catch (e) { throw carry(e, acc); }
    return accResult(acc, code);
  }
  // A command whose failure is an answer, not a reason for set -e to end the shell.
  function asking(run) {
    state.asking++;
    try { return run(); } finally { state.asking--; }
  }
  function runAndOr(node, stdin) {
    const acc = Acc(), left = remaining(stdin);
    const last = node.rest.length ? node.rest[node.rest.length - 1].p : node.first;
    let code = 0, ran = null;
    const run = (p) => {
      const r = p === last ? runPipeline(p, left()) : asking(() => runPipeline(p, left()));
      add(acc, r); code = r.code; ran = p;
      state.last = code;
    };
    try {
      run(node.first);
      for (const step of node.rest) {
        if ((step.op === "&&" && code !== 0) || (step.op === "||" && code === 0)) continue;
        run(step.p);
      }
      // set -e: only the last command of an && || list ends the shell, and none whose code is turned round by !.
      if (!state.asking && code !== 0 && ran === last && !last.neg) {
        // (a list, a loop or a branch is not a command that failed: one in it was, and has run the ERR trap)
        if (state.traps.ERR && (last.cmds.length > 1 || ["simple", "subshell", "cond", "arithcmd"].includes(last.cmds[0].t)) && (!state.locals || state.errtrace)) add(acc, errTrap(code));
        if (state.errexit) throw new ShellExit(code);
      }
    } catch (e) { throw carry(e, acc); }
    return accResult(acc, code);
  }
  function runPipeline(node, stdin) {
    let data = stdin, code = 0, failed = 0;
    const acc = Acc(), codes = new Map();
    const last = node.cmds.length - 1;
    for (let n = 0; n <= last; n++) {
      let r;
      const run = () => (n ? feeding(data, () => runCommand(node.cmds[n], data)) : runCommand(node.cmds[n], data));
      try { r = node.neg ? asking(run) : run(); }
      catch (e) {
        // Each command of a pipeline is a subshell of its own: an exit there ends only that command.
        if (last > 0 && e instanceof ShellExit) r = carried(e, e.code);
        else throw carry(e, acc);
      }
      // (what an earlier command printed goes down the pipe; what it said on stderr is shown)
      if (n < last) { add(acc, R("", r.err)); data = r.out; }
      else add(acc, r);
      code = r.code;
      codes.set(String(n), String(code));
      if (code) failed = code;
    }
    state.arrays.PIPESTATUS = { assoc: false, map: codes };
    if (state.pipefail) code = failed;
    if (node.neg) code = code === 0 ? 1 : 0;
    return accResult(acc, code);
  }
  function runCommand(node, stdin) {
    if (++state.depth > 200) { state.depth--; throw new ShellError("maximum nesting depth reached"); }
    let r = null;
    const mark = stderrSink.length;
    // What a $(...) in this command's words said on stderr comes before the command's own output.
    const withSub = (res) => (mark < stderrSink.length ? accResult(add(add(Acc(), R("", stderrSink.splice(mark).join(""))), res), res.code) : res);
    // A redirect that cannot be made fails its own command, and the command line goes on.
    const noRedirect = (e, said) => withSub(R("", said + "sandbox-sh: " + errText(e) + "\n", 1));
    try {
      if (node.t === "funcdef") { functions[node.name] = node.body; return R(); }
      try { r = applyRedirs(node.redirs, stdin); } catch (e) { return noRedirect(e, ""); }
      wordsInput = r.stdin || "";
      const run = () => {
        switch (node.t) {
          case "simple": return runSimple(node, r.stdin);
          case "subshell": return ownShell(() => runList(node.body, r.stdin));
          case "group": return runList(node.body, r.stdin);
          case "if": return runIf(node, r.stdin);
          case "for": return runFor(node, r.stdin);
          case "while": return runWhile(node, r.stdin);
          case "case": return runCase(node, r.stdin);
          case "cond": return R("", "", condTrue(node.test) ? 0 : 1);
          case "arithcmd": return R("", "", arith(node.expr) !== "0" ? 0 : 1);
          case "cfor": return runCfor(node, r.stdin);
        }
        throw new ShellError("unsupported construct " + node.t);
      };
      const res = node.redirs.some((rd) => rd.op === "<" || rd.op.startsWith("<<")) ? feeding(r.stdin, run) : run();
      let done;
      try { done = finishRedirs(r, res); } catch (e) { return noRedirect(e, res.err); }
      return withSub(done);
    } catch (e) {
      // What an exit carries out of `{ ...; exit 1; } > file` goes where the command's output goes. (An error before
      // anything was printed leaves the file as it was.)
      if (r && e && typeof e === "object" && (e.out || e.err || !(e instanceof Error))) {
        let done;
        try { done = finishRedirs(r, carried(e, 0)); } catch (x) { done = noRedirect(x, e.err || ""); }
        e.out = done.out; e.err = done.err; e.seq = done.seq;
      }
      throw e;
    } finally { state.depth--; }
  }
  function runIf(node, stdin) {
    const acc = Acc(), left = remaining(stdin);
    try {
      for (const cl of node.clauses) {
        const c = asking(() => runList(cl.cond, left())); add(acc, c);
        if (c.code === 0) { const b = runList(cl.body, left()); return accResult(add(acc, b), b.code); }
      }
      if (node.orelse) { const b = runList(node.orelse, left()); return accResult(add(acc, b), b.code); }
    } catch (e) { throw carry(e, acc); }
    return accResult(acc, 0);
  }
  function loopBody(body, stdin, acc) {
    try { const r = runList(body, stdin); add(acc, r); acc.code = r.code; return null; }
    catch (e) {
      if (e instanceof LoopCtl) {
        // What the body wrote before the break (or the continue) is kept.
        add(acc, carried(e, 0));
        if (e.n > 1) { e.n--; e.out = acc.out; e.err = acc.err; e.seq = acc.seq; throw e; }
        return e.kind;
      }
      throw carry(e, acc);
    }
  }
  function runFor(node, stdin) {
    const items = node.words === null ? positional.slice() : expandWords(node.words);
    const acc = Acc(), left = remaining(stdin);
    for (const item of items) {
      state.env[node.name] = item;
      const ctl = loopBody(node.body, left(), acc);
      if (ctl === "break") break;
      if (acc.out.length > MAX_STREAM * 2) break;
    }
    return accResult(acc, acc.code);
  }
  function runCfor(node, stdin) {
    const acc = Acc(), left = remaining(stdin);
    if (node.init.trim()) arith(node.init);
    let guard = 0;
    for (;;) {
      if (node.cond.trim() && Number(arith(node.cond)) === 0) break;
      if (++guard > 100000) { add(acc, R("", "sandbox-sh: loop stopped after 100000 iterations\n")); acc.code = 1; break; }
      const ctl = loopBody(node.body, left(), acc);
      if (ctl === "break") break;
      if (node.step.trim()) arith(node.step);
      if (acc.out.length > MAX_STREAM * 2) break;
    }
    return accResult(acc, acc.code);
  }
  function runWhile(node, stdin) {
    const acc = Acc(), left = remaining(stdin);
    let guard = 0;
    for (;;) {
      if (++guard > 100000) { add(acc, R("", "sandbox-sh: loop stopped after 100000 iterations\n")); acc.code = 1; break; }
      let c;
      try { c = asking(() => runList(node.cond, left())); } catch (e) { throw carry(e, acc); }
      add(acc, c);
      if ((c.code === 0) === node.until) break;
      // (a `read` in the body reads on; a program that would take the lines left to loop over is given none)
      const ctl = loopBody(node.body, "", acc);
      if (ctl === "break") break;
      if (acc.out.length > MAX_STREAM * 2) break;
    }
    return accResult(acc, acc.code);
  }
  function runCase(node, stdin) {
    const subject = expandWord(node.subject, { noSplit: true, noGlob: true }).join(" ");
    for (const arm of node.arms) {
      for (const p of arm.pats) {
        const pat = expandWord(p, { noSplit: true, pattern: true }).join(" ");
        if (globToRegex(pat, false).test(subject)) return runList(arm.body, stdin);
      }
    }
    return R();
  }
  function runSimple(node, stdin) {
    state.sub = null;
    const assigns = node.assigns.map((t) => {
      const raw = t.parts[0].s;
      const m = /^([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?)(\+?)=/.exec(raw);
      const name = m[1], append = m[2] === "+";
      const arr = t.parts.find((p) => p.q === 4);
      if (arr) return [name, arrayWords(arr.s), append, true];
      const valueTok = { parts: [{ s: raw.slice(m[0].length), q: 0 }].concat(t.parts.slice(1)) };
      return [name, expandWord(valueTok, { noSplit: true, noGlob: true }).join(""), append, false];
    });
    const argv = expandWords(node.words);
    if (!argv.length) {
      for (const [n, v, append, isArray] of assigns) { if (isArray) setArray(n, v, append); else setVar(n, v, append); }
      // `x=$(cmd)` answers as cmd did, so `x=$(cmd) || ...` and `if x=$(cmd)` go the right way.
      return R("", "", state.sub || 0);
    }
    const savedEnv = {};
    for (const [n, v] of assigns) { if (Array.isArray(v)) continue; savedEnv[n] = state.env[n]; state.env[n] = v; }
    try { return runArgv(argv, stdin); }
    finally { for (const n of Object.keys(savedEnv)) { if (savedEnv[n] === undefined) delete state.env[n]; else state.env[n] = savedEnv[n]; } }
  }
  function runArgv(argv, stdin) {
    const name = argv[0];
    if (Object.prototype.hasOwnProperty.call(functions, name)) {
      const saved = positional, outer = state.locals;
      positional = argv.slice(1); state.locals = [];
      try { return runCommand(functions[name], stdin); }
      catch (e) { if (e instanceof ReturnCtl) return carried(e, e.code); throw e; }
      finally {
        // What `local` covered is as it was outside the function.
        for (const v of state.locals.reverse()) {
          if (v.env === undefined) delete state.env[v.name]; else state.env[v.name] = v.env;
          if (v.array === undefined) delete state.arrays[v.name]; else state.arrays[v.name] = v.array;
          state.integers[v.name] = v.integer;
        }
        positional = saved; state.locals = outer;
      }
    }
    const fn = Object.prototype.hasOwnProperty.call(builtins, name) ? builtins[name] : null;
    if (!fn) {
      if (/^\.{0,2}\//.test(name) || /\.(sh|js|mjs|cjs|py)$/.test(name)) return runScriptFile(name, argv.slice(1), stdin);
      return R("", "sandbox-sh: " + name + ": command not found (this is OAIY's shell; run `help` for the commands it has)\n", 127);
    }
    // (the command's name, for the files it cannot read: "cat: notes.txt: No such file or directory")
    const outer = state.cmd;
    state.cmd = name;
    try {
      const r = fn(argv.slice(1), stdin);
      return r || R();
    } catch (e) {
      if (e instanceof ShellExit || e instanceof LoopCtl || e instanceof ReturnCtl) throw e;
      // (with what it had printed: `eval` and `sh -c` run commands of their own)
      const why = e instanceof ShellError ? R("", name + ": " + e.message + "\n", 2) : R("", name + ": " + errText(e) + "\n", 1);
      return accResult(add(add(Acc(), carried(e, 0)), why), why.code);
    } finally { state.cmd = outer; }
  }
  function runSource(src, stdin) {
    let tree;
    try { tree = parse(src); } catch (e) { return R("", "sandbox-sh: " + errText(e) + "\n", 2); }
    return runList(tree, stdin);
  }

  function runScriptFile(file, args, stdin) {
    const lower = file.toLowerCase();
    if (/\.(js|mjs|cjs)$/.test(lower)) return runExternal("js", { file: file }, args, stdin);
    if (/\.py$/.test(lower)) return runExternal("python", { file: file }, args, stdin);
    let text;
    try { text = fs.read(file); } catch (e) { return R("", "sandbox-sh: " + file + ": " + fileErr(e) + "\n", 127); }
    const first = text.split("\n")[0];
    if (/^#!.*\b(node|nodejs|deno|bun)\b/.test(first)) return runExternal("js", { file: file }, args, stdin);
    if (/^#!.*\bpython/.test(first)) return runExternal("python", { file: file }, args, stdin);
    // (#!/bin/bash -e)
    const how = /^#!\s*\S*(?:\s+-S)?(?:\s+\S*\bbash|\s+\S*\bsh)?((?:\s+-[a-zA-Z]+)+)\s*$/.exec(first);
    return runNestedShell(text, args, stdin, file, how ? how[1].trim().split(/\s+/) : []);
  }
  // `flags`: what set would be given, for a shell that starts with -e, -u or -o pipefail on.
  function runNestedShell(text, args, stdin, name, flags) {
    const saved = { functions: functions, locals: state.locals, name: state.name, pos: positional, asking: state.asking };
    functions = Object.assign({}, functions); positional = args;
    try {
      return ownShell(() => {
        // (what set -e does in the shell that runs it is not its business)
        state.errexit = state.pipefail = state.nounset = state.noglob = state.errtrace = state.noclobber = false; state.asking = 0;
        state.arrays = {}; state.integers = {}; state.traps = {}; state.locals = null; state.name = name;
        if (flags && flags.length) builtins.set(flags);
        return runSource(text, stdin);
      });
    } finally { state.locals = saved.locals; state.name = saved.name; functions = saved.functions; positional = saved.pos; state.asking = saved.asking; }
  }
  function runExternal(lang, what, args, stdin) {
    const request = { lang: lang, argv: args, stdin: stdin || "", cwd: state.cwd, env: state.env };
    if (what.file !== undefined) {
      // A script that is not there is said as python and node say it, named by the command.
      const st = fs.stat(what.file);
      const who = state.cmd || (lang === "js" ? "node" : "python");
      if (!st || st.type === "dir") {
        const why = st ? "Is a directory" : "No such file or directory";
        return lang === "python"
          ? R("", who + ": can't open file '" + what.file + "': [Errno " + (st ? 21 : 2) + "] " + why + "\n", 2)
          : R("", who + ": cannot find module '" + what.file + "': " + why + "\n", 1);
      }
      request.file = resolve(what.file);
    }
    if (what.source !== undefined) request.source = what.source;
    const r = callJson("proc.run", request);
    return R(r.stdout, r.stderr, r.exit_code);
  }

  /* ---------------- option parsing ---------------- */
  // Splits argv into flags (single-letter clusters and --long[=v]) and operands.
  function opts(args, spec) {
    // spec: { withValue: "nfd..." letters that take a value, long: {name: true(bool)/"value"}, digits: -1 is a flag, not a word }
    // `f` holds each flag once, its last value; `all` holds every value one was given, in order (grep -e a -e b).
    const flags = {}, rest = [], all = {};
    const give = (key, value) => { flags[key] = value; if (!all[key]) all[key] = []; all[key].push(value); };
    const withValue = spec && spec.withValue || "";
    const long = spec && spec.long || {};
    let i = 0;
    for (; i < args.length; i++) {
      const a = args[i];
      if (a === "--") { i++; break; }
      if (a.startsWith("--") && a.length > 2) {
        const eq = a.indexOf("=");
        const key = eq < 0 ? a.slice(2) : a.slice(2, eq);
        if (long[key] === "value") { give(key, eq < 0 ? args[++i] : a.slice(eq + 1)); continue; }
        flags[key] = eq < 0 ? true : a.slice(eq + 1); continue;
      }
      if (a.startsWith("-") && a.length > 1 && (!/^-[0-9]/.test(a) || (spec && spec.digits)) || (spec && spec.numericFlag && /^-[0-9]+$/.test(a))) {
        if (spec && spec.numericFlag && /^-[0-9]+$/.test(a)) { flags.num = Number(a.slice(1)); continue; }
        for (let j = 1; j < a.length; j++) {
          const ch = a[j];
          if (withValue.includes(ch)) { give(ch, j + 1 < a.length ? a.slice(j + 1) : args[++i]); break; }
          flags[ch] = true;
        }
        continue;
      }
      if (spec && spec.stopAtOperand) break;
      rest.push(a);
    }
    for (; i < args.length; i++) rest.push(args[i]);
    return { f: flags, a: rest, all: all };
  }
  // Long names of a command's one-letter flags, set as the letter: --ignore-case is -i.
  function longNames(f, names) { for (const name of Object.keys(names)) if (f[name] !== undefined && f[names[name]] === undefined) f[names[name]] = f[name]; }
  // A flag that would change the answer is said to be missing, not passed over: `letters` and `names` are those a command
  // has, the ones that change nothing here included.
  function onlyFlags(f, letters, names) {
    const odd = Object.keys(f).find((k) => k !== "num" && !(k.length === 1 ? letters.includes(k) : (names || []).includes(k)));
    if (odd) throw new ShellError((odd.length > 1 ? "--" : "-") + odd + " is not available here; use code_run for it");
  }
  // A file that cannot be read, as a shell says it: "No such file or directory" rather than the host's ENOENT.
  function fileErr(e) {
    const text = errText(e);
    const m = /^(ENOENT|EISDIR|ENOTDIR):/.exec(text);
    return m ? { ENOENT: "No such file or directory", EISDIR: "Is a directory", ENOTDIR: "Not a directory" }[m[1]] : text;
  }
  function inputsOf(files, stdin, cb) {
    // cb(text, name) for each input; returns aggregated errors, each named by the command that could not read it.
    let err = "", code = 0;
    if (!files.length) files = ["-"];
    const who = state.cmd ? state.cmd + ": " : "";
    for (const f of files) {
      if (f === "-") { drained(stdin); cb(stdin || "", "(standard input)"); continue; }
      try { cb(fs.read(f), f); }
      catch (e) { if (e instanceof ShellExit || e instanceof LoopCtl || e instanceof ReturnCtl) throw e; err += who + f + ": " + fileErr(e) + "\n"; code = 1; }
    }
    return { err: err, code: code };
  }
  function lines(text) { if (text === "") return []; const l = text.split("\n"); if (l[l.length - 1] === "") l.pop(); return l; }
  function unlines(ls) { return ls.length ? ls.join("\n") + "\n" : ""; }
  // The same with each line's newline on it, so that a last line without one stays without one.
  function wholeLines(text) { return text.match(/[^\n]*\n|[^\n]+$/g) || []; }
  // Where the first `n` bytes of a text end; a character they would cut in two is left out.
  function byteEnd(text, n) {
    let at = 0;
    for (const ch of text) { n -= utf8Len(ch); if (n < 0) break; at += ch.length; }
    return at;
  }
  // 10, 2K, 1M (head -c 1K), or an error that names what was given.
  function countOf(value, what) {
    const m = /^([0-9]+)(?:([bkKMG])B?)?$/.exec(value === undefined ? "" : String(value));
    if (!m) throw new ShellError("invalid number of " + what + ": '" + (value === undefined ? "" : value) + "'");
    return Number(m[1]) * { b: 512, k: 1024, K: 1024, M: 1048576, G: 1073741824 }[m[2]] || Number(m[1]);
  }
  function unescapeEcho(s) {
    return s.replace(/\\(n|t|r|\\|a|b|e|E|f|v|0[0-7]{0,3}|x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}|U[0-9a-fA-F]{1,8}|c)/g, (m, g) => {
      switch (g[0]) {
        case "n": return "\n"; case "t": return "\t"; case "r": return "\r"; case "\\": return "\\";
        case "a": return "\x07"; case "b": return "\b"; case "e": case "E": return "\x1b"; case "f": return "\f"; case "v": return "\v";
        case "0": return String.fromCharCode(parseInt(g.slice(1) || "0", 8));
        case "x": case "u": case "U": return String.fromCodePoint(parseInt(g.slice(1), 16));
        default: return "";
      }
    });
  }
  // Numbers as printf writes them: %5.2f, %-6d, %03x (awk's printf uses it too). `n` is a number, or a BigInt for a long
  // whole one; `p` is -1 where no precision was given.
  const wholeText = (n) => (typeof n === "bigint" || Math.abs(n) < 1e21 ? String(n) : String(BigInt(n)));
  const stripZeros = (s) => (s.includes(".") ? s.replace(/\.?0+(?=e|$)/, "") : s);
  // (a half is rounded to the even digit, as printf does: %.0f of 2.5 is 2)
  const fixedText = (n, p) => {
    const x = n * Math.pow(10, p);
    if (x % 1 !== 0.5 || !Number.isInteger(n * Math.pow(2, p + 1))) return n.toFixed(p);
    return ((Math.floor(x) + Math.floor(x) % 2) / Math.pow(10, p)).toFixed(p);
  };
  const exponentText = (n, digits) => n.toExponential(digits).replace(/e([-+])([0-9])$/, "e$10$2");
  function shortestText(n, digits, keep) {
    if (n === 0) return "0";
    const p = digits || 1, x = Number(/e(.*)$/.exec(n.toExponential(p - 1))[1]);
    const s = x < -4 || x >= p ? exponentText(n, p - 1) : (n < 0 ? "-" : "") + fixedText(Math.abs(n), p - 1 - x);
    return keep ? s : stripZeros(s);
  }
  function numberText(n, conv, flags, p) {
    const a = n < 0 ? -n : n;
    let sign = n < 0 || Object.is(n, -0) && /[eEfFgG]/.test(conv) ? "-" : flags.includes("+") ? "+" : flags.includes(" ") ? " " : "";
    if (typeof n === "number" && !isFinite(n)) return { sign: sign, s: n !== n ? "nan" : "inf", digits: false };
    const int = typeof a === "bigint" ? a : Math.trunc(a);
    let s, digits = true;
    if (/[diu]/.test(conv)) s = wholeText(int);
    else if (conv === "o") s = (flags.includes("#") ? "0" : "") + int.toString(8);
    else if (/[xX]/.test(conv)) s = (flags.includes("#") && a ? "0x" : "") + int.toString(16);
    else if (/[eE]/.test(conv)) s = exponentText(a, p < 0 ? 6 : p);
    else if (/[gG]/.test(conv)) s = shortestText(a, p < 0 ? 6 : p, flags.includes("#"));
    else s = a < 1e21 ? fixedText(a, p < 0 ? 6 : p) : wholeText(int) + (p === 0 ? "" : "." + "0".repeat(p < 0 ? 6 : p));
    if (/[diuoxX]/.test(conv)) { if (p >= 0) { s = s.padStart(p, "0"); digits = false; } if (typeof n === "number" && int === 0 && sign === "-") sign = ""; }
    return { sign: sign, s: /[A-Z]/.test(conv) ? s.toUpperCase() : s, digits: digits };
  }
  // The text at its width: with blanks, or for a number's digits with the zeros %05d asks for.
  function padText(part, flags, w) {
    const text = part.sign + part.s;
    if (text.length >= w) return text;
    return flags.includes("-") ? text.padEnd(w) : flags.includes("0") && part.digits ? part.sign + part.s.padStart(w - part.sign.length, "0") : text.padStart(w);
  }
  function fmtSize(n, human) {
    if (!human) return String(n);
    const u = ["", "K", "M", "G", "T"]; let i = 0; let v = n;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (i === 0 ? String(v) : (v < 10 ? v.toFixed(1) : String(Math.round(v)))) + u[i];
  }
  function fmtDate(ms) {
    const d = new Date(ms);
    const mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][d.getMonth()];
    const pad = (x) => String(x).padStart(2, "0");
    return mon + " " + String(d.getDate()).padStart(2, " ") + " " + pad(d.getHours()) + ":" + pad(d.getMinutes());
  }
  function breToEre(p) {
    // Basic regular expressions: \( \) \{ \} \| \+ \? are operators, bare ones literal, and so is a * with nothing before it.
    let out = "", first = true;
    for (let i = 0; i < p.length; i++) {
      const c = p[i], end = c === "[" ? bracketEnd(p, i) : -1, start = first;
      first = false;
      if (end > 0) { out += p.slice(i, end + 1); i = end; continue; }
      if (c === "\\" && i + 1 < p.length) {
        const n = p[++i];
        first = n === "(" || n === "|";
        out += "(){}|+?".includes(n) ? n : c + n; continue;
      }
      if (c === "^" && start) first = true;
      out += "(){}|+?".includes(c) || (c === "*" && start) ? "\\" + c : c;
    }
    return out;
  }
  // Where the [...] that opens at s[i] closes: a ] that comes first in it is one of its characters. -1 when it never does.
  function bracketEnd(s, i) {
    let j = i + 1;
    if (s[j] === "^") j++;
    if (s[j] === "]") j++;
    while (j < s.length && s[j] !== "]") {
      const name = s[j] === "[" ? /^\[:[a-z]+:\]/.exec(s.slice(j, j + 12)) : null;
      j += name ? name[0].length : s[j] === "\\" ? 2 : 1;
    }
    return j < s.length ? j : -1;
  }
  // What a POSIX regular expression has and JavaScript's has not: [:alpha:] and its like, a ] that comes first in a
  // [...], and \< \> for a word's edges (which `perl` has not either).
  function posixClasses(p, perl) {
    let out = "";
    for (let i = 0; i < p.length; i++) {
      const c = p[i], end = c === "[" ? bracketEnd(p, i) : -1;
      if (c === "\\" && i + 1 < p.length) { i++; out += !perl && (p[i] === "<" || p[i] === ">") ? "\\b" : c + p[i]; continue; }
      if (end < 0) { out += c; continue; }
      out += p.slice(i, end + 1).replace(/^\[(\^?)\]/, "[$1\\]").replace(/\[:(alpha|digit|alnum|upper|lower|space|punct|xdigit|word|blank):\]/g, (m, n) => ({
        alpha: "A-Za-z", digit: "0-9", alnum: "A-Za-z0-9", upper: "A-Z", lower: "a-z", space: "\\s", punct: "!-\\/:-@\\[-`{-~", xdigit: "0-9A-Fa-f", word: "\\w", blank: " \\t",
      })[n]);
      i = end;
    }
    return out;
  }
  function makeRegex(pattern, o) {
    let src;
    if (o.fixed) src = pattern.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&");
    else src = posixClasses(o.extended ? pattern : breToEre(pattern), o.perl);
    if (o.word) src = "\\b(?:" + src + ")\\b";
    if (o.line) src = "^(?:" + src + ")$";
    if (o.perl && !o.fixed) src = perlOnly(src);
    // (. is any character, the \r of a Windows line included)
    try { return new RegExp(src, "s" + (o.icase ? "i" : "") + (o.global ? "g" : "")); }
    catch (e) { throw new ShellError("the pattern '" + pattern + "' cannot be read here"); }
  }
  // What grep -P has and JavaScript writes otherwise, or has not: there \K is a K and \h an h, and nothing would be found.
  function perlOnly(src) {
    let out = "", depth = 0, keep = -1;
    for (let i = 0; i < src.length; i++) {
      const c = src[i], end = c === "[" ? bracketEnd(src, i) : -1;
      if (end > 0) { out += src.slice(i, end + 1).replace(/\\(\\|h)/g, (all, e) => (e === "h" ? " \\t" : all)); i = end; continue; }
      if (c === "(") depth++;
      if (c === ")") depth--;
      if (c !== "\\" || i + 1 >= src.length) { out += c; continue; }
      const e = src[++i];
      if (e === "K" && depth === 0 && keep < 0 && !src.includes("|")) { keep = out.length; continue; }
      if (/[KGQEXRCNHVlLuUae]/.test(e)) throw new ShellError("\\" + e + " is not available here in a -P pattern; use code_run for it");
      out += e === "h" ? "[ \\t]" : e === "A" ? "^" : e === "Z" || e === "z" ? "$" : c + e;
    }
    return keep < 0 ? out : "(?<=" + out.slice(0, keep) + ")" + out.slice(keep);
  }

  /* ---------------- builtins ---------------- */
  const builtins = {};
  const B = (names, fn, help) => { for (const n of names.split(" ")) builtins[n] = fn; if (help) helpText.push(help); };
  const helpText = [];

  B("true :", () => R("", "", 0));
  B("false", () => R("", "", 1));
  B("echo", (args) => {
    let n = false, e = false, i = 0;
    for (; i < args.length && /^-[neE]+$/.test(args[i]); i++) { if (args[i].includes("n")) n = true; if (args[i].includes("e")) e = true; if (args[i].includes("E")) e = false; }
    let s = args.slice(i).join(" ");
    // (\c: nothing more is written, not even the newline)
    const stop = e && s.includes("\\c") ? /^(?:[^\\]|\\[^c])*?\\c/.exec(s) : null;
    if (stop) { s = stop[0].slice(0, -2); n = true; }
    if (e) s = unescapeEcho(s);
    return R(s + (n ? "" : "\n"));
  }, "echo [-n] [-e] text");
  B("printf", (args) => {
    let into = null;
    if (args[0] === "-v") { into = args[1]; args = args.slice(2); }
    if (args[0] === "--") args = args.slice(1);
    if (!args.length) return R("", "printf: usage: printf [-v name] format [arguments]\n", 2);
    const fmt = args[0]; let rest = args.slice(1), out = "", err = "", stopped = false;
    // 12, 0x1f, 017, 'A (the number of a character); a word that is none is told, and counts as what it starts with.
    const number = (a, whole) => {
      const t = a.trim();
      if (t === "") return whole ? 0n : 0;
      if (/^['"]/.test(t)) { const n = t.length > 1 ? t.codePointAt(1) : 0; return whole ? BigInt(n) : n; }
      const m = /^([-+]?)(0[xX][0-9a-fA-F]+|[0-9]+)/.exec(t);
      if (whole || (m && /^0[xX]/.test(m[2]))) {
        if (!m || m[0].length < t.length) err += "printf: " + a + ": invalid number\n";
        const v = m ? arithNumber(/^0[0-9]*[89]/.test(m[2]) ? m[2].replace(/^0+/, "") : m[2]) : 0n, n = m && m[1] === "-" ? -v : v;
        return whole ? n : Number(n);
      }
      const v = parseFloat(t);
      if (isNaN(v) || !/^[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$/.test(t)) err += "printf: " + a + ": invalid number\n";
      return isNaN(v) ? 0 : v;
    };
    const quoted = (s) => (s === "" ? "''" : /[\n\r\t]/.test(s) ? "$'" + s.replace(/[\\']/g, "\\$&").replace(/\n/g, "\\n").replace(/\r/g, "\\r").replace(/\t/g, "\\t") + "'" : s.replace(/[^A-Za-z0-9_@%+=:,./\u0080-\uffff-]/g, "\\$&"));
    const parts = fmt.match(/%%|%[-+ 0#]*(?:\*|[0-9]*)(?:\.(?:\*|[0-9]*))?(?:hh|h|ll|l|L|j|z|t)?[a-zA-Z(]|%|[^%]+/g) || [];
    do {
      let used = 0;
      const arg = () => { const a = rest[used++]; return a === undefined ? "" : a; };
      for (const part of parts) {
        if (stopped) break;
        if (part[0] !== "%") { out += ansiText(part); continue; }
        if (part === "%%") { out += "%"; continue; }
        const m = /^%([-+ 0#]*)(\*|[0-9]*)(?:\.(\*|[0-9]*))?.*?([a-zA-Z(]?)$/.exec(part), conv = m[4];
        if (!/^[diouxXeEfFgGcsbq]$/.test(conv)) return R(out, "printf: `" + part + "': invalid format character\n", 1);
        let flags = m[1], w = Number(m[2] === "*" ? number(arg(), true) : m[2] || 0);
        let p = m[3] === undefined ? -1 : Number(m[3] === "*" ? number(arg(), true) : m[3] || 0);
        if (w < 0) { flags += "-"; w = -w; }
        let a = arg();
        if (/[diouxXeEfFgG]/.test(conv)) {
          let n = number(a, /[diouxX]/.test(conv));
          if (/[ouxX]/.test(conv) && n < 0n) n = BigInt.asUintN(64, n);
          out += padText(numberText(n, conv, flags, p), flags, w);
          continue;
        }
        if (conv === "b") { const stop = /^(?:[^\\]|\\[^c])*?\\c/.exec(a); if (stop) { a = stop[0].slice(0, -2); stopped = true; } a = unescapeEcho(a); }
        const s = conv === "c" ? Array.from(a)[0] || "" : conv === "q" ? quoted(a) : p >= 0 ? a.slice(0, p) : a;
        out += padText({ sign: "", s: s, digits: false }, flags, w);
      }
      rest = rest.slice(used);
      if (!used) break;
    } while (rest.length && !stopped && out.length <= MAX_STREAM);
    if (into !== null) { setVar(into, out); out = ""; }
    return R(out, err, err ? 1 : 0);
  }, "printf [-v name] format [args]");
  B("pwd", () => R(state.cwd + "\n"), "pwd");
  B("cd", (args) => {
    let target = args[0];
    if (target === undefined || target === "~") target = state.env.HOME || "/";
    const back = target === "-";
    if (back) { if (!state.oldpwd) return R("", "cd: OLDPWD not set\n", 1); target = state.oldpwd; }
    const abs = resolve(target);
    if (!fs.isDir(abs)) return R("", "cd: " + args[0] + ": No such directory\n", 1);
    state.oldpwd = state.cwd; state.cwd = abs;
    return R(back ? abs + "\n" : "");
  }, "cd [dir]");
  B("export", (args) => {
    let out = "";
    if (!args.length || args[0] === "-p") { for (const k of Object.keys(state.env).sort()) out += "export " + k + "=" + JSON.stringify(state.env[k]) + "\n"; return R(out); }
    for (const a of args) { const m = /^([^=+]+)(\+?)=([\s\S]*)$/.exec(a); if (m) state.env[m[1]] = (m[2] ? getVar(m[1]) : "") + m[3]; else if (!a.startsWith("-") && !(a in state.env)) state.env[a] = ""; }
    return R();
  }, "export NAME=value");
  B("unset", (args) => {
    for (const a of args) {
      if (a === "-v" || a === "-f") continue;
      const m = /^([A-Za-z_][A-Za-z0-9_]*)\[(.*)\]$/.exec(a);
      if (m) { const arr = state.arrays[m[1]]; if (arr) arr.map.delete(arrayKey(arr, m[2])); continue; }
      delete state.env[a]; delete state.arrays[a]; delete state.integers[a]; delete functions[a];
    }
    return R();
  });
  B("env printenv", (args) => {
    if (args.length === 1 && !args[0].includes("=")) { const v = state.env[args[0]]; return v === undefined ? R("", "", 1) : R(v + "\n"); }
    let i = 0; const extra = {};
    for (; i < args.length && args[i].includes("="); i++) { const eq = args[i].indexOf("="); extra[args[i].slice(0, eq)] = args[i].slice(eq + 1); }
    if (i < args.length) {
      const saved = Object.assign({}, state.env); Object.assign(state.env, extra);
      try { return runArgv(args.slice(i), ""); } finally { state.env = saved; }
    }
    const all = Object.assign({}, state.env, extra, { PWD: state.cwd });
    return R(Object.keys(all).sort().map((k) => k + "=" + all[k]).join("\n") + "\n");
  }, "env [NAME=value ...] [command]");
  B("set", (args) => {
    for (let i = 0; i < args.length; i++) {
      const a = args[i];
      if (a === "--") { positional = args.slice(i + 1); break; }
      if (!/^[-+]/.test(a)) { positional = args.slice(i); break; }
      if (!/^[-+][a-zA-Z]+$/.test(a)) continue;
      const on = a[0] === "-";
      const letters = { e: "errexit", u: "nounset", f: "noglob", E: "errtrace", C: "noclobber", n: "noexec" };
      // -o NAME, also at the end of a cluster: set -euo pipefail
      for (const name of Array.from(a.slice(1), (ch) => (ch === "o" ? args[++i] : letters[ch]))) {
        if (on && name === "noexec") throw new ShellError("-o noexec is not available here (bash -n FILE checks a script)");
        if (["errexit", "pipefail", "nounset", "noglob", "errtrace", "noclobber"].includes(name)) state[name] = on;
      }
    }
    return R();
  });
  B("shift", (args) => { positional = positional.slice(Number(args[0] || 1)); return R(); });
  B("exit", (args) => { throw new ShellExit(args.length ? Number(args[0]) & 255 : state.last); }, "exit [code]");
  B("return", (args) => { throw new ReturnCtl(args.length ? Number(args[0]) : state.last); });
  B("break", (args) => { throw new LoopCtl("break", Number(args[0] || 1)); });
  B("continue", (args) => { throw new LoopCtl("continue", Number(args[0] || 1)); });
  B("local declare typeset readonly", (args) => {
    let assoc = false, isArray = false, print = false, any = false, integer = null;
    const show = (name) => {
      const a = state.arrays[name];
      if (a) return "declare -" + (a.assoc ? "A" : "a") + " " + name + "=(" + arrayKeys(a).map((k) => "[" + k + "]=" + JSON.stringify(a.map.get(k))).join(" ") + ")";
      return name in state.env ? "declare -- " + name + "=" + JSON.stringify(state.env[name]) : null;
    };
    let out = "", everywhere = false;
    for (const a of args) {
      if (/^[-+]/.test(a)) { if (a.includes("g")) everywhere = true; if (a.includes("A")) assoc = true; if (a.includes("a")) isArray = true; if (a.includes("p")) print = true; if (a.includes("i")) integer = a[0] === "-"; continue; }
      any = true;
      const m = /^([A-Za-z_][A-Za-z0-9_]*)(\+?)=([\s\S]*)$/.exec(a);
      if (state.locals && !print && !everywhere && state.cmd !== "readonly") {
        const name = m ? m[1] : a;
        if (!state.locals.some((v) => v.name === name)) {
          state.locals.push({ name: name, env: state.env[name], array: state.arrays[name], integer: state.integers[name] });
          if (!m || !m[2]) { delete state.env[name]; delete state.arrays[name]; }
          delete state.integers[name];
        }
      }
      if (integer !== null) state.integers[m ? m[1] : a] = integer;
      if (m) {
        if (/^\([\s\S]*\)$/.test(m[3]) && (assoc || isArray || m[3].length > 1)) setArray(m[1], arrayWords(m[3].slice(1, -1)), m[2] === "+", assoc);
        else setVar(m[1], m[3], m[2] === "+");
        continue;
      }
      if (print) { const line = show(a); if (line === null) return R(out, "declare: " + a + ": not found\n", 1); out += line + "\n"; continue; }
      if (assoc || isArray) { if (!state.arrays[a]) { delete state.env[a]; state.arrays[a] = { assoc: assoc, map: new Map() }; } else if (assoc) state.arrays[a].assoc = true; continue; }
      if (!(a in state.env)) state.env[a] = "";
    }
    if (print && !any) for (const n of Object.keys(state.env).concat(Object.keys(state.arrays)).sort()) out += show(n) + "\n";
    return R(out);
  });
  B("read", (args) => {
    const o = opts(args, { withValue: "pdnta" });
    const names = o.a.length ? o.a : ["REPLY"];
    // (-d '' reads up to a NUL, as after find -print0)
    const ends = o.f.d === undefined ? "\n" : o.f.d === "" ? "\0" : o.f.d[0];
    // (at the end the names are emptied, so that `while read -r l || [ -n "$l" ]` ends)
    const nothing = () => { for (const n of o.f.a !== undefined ? [] : names) state.env[n] = ""; return R("", "", 1); };
    if (feed.text === "") return nothing();
    let line = readUntil(ends);
    if (o.f.n !== undefined) line = line.slice(0, Number(o.f.n));
    if (!o.f.r) line = line.replace(/\\(.)/g, "$1");
    // Blanks at either end are dropped where IFS holds them (IFS= read keeps the line as it is).
    const ifs = state.env.IFS !== undefined ? state.env.IFS : " \t\n", blank = ifs.replace(/[^ \t\n]/g, "");
    let from = 0, to = line.length;
    while (from < to && blank.includes(line[from])) from++;
    while (to > from && blank.includes(line[to - 1])) to--;
    line = line.slice(from, to);
    if (o.f.a !== undefined) {
      const words = line === "" ? [] : ifsCut(line).map((p) => p.s);
      if (words.length > 1 && words[words.length - 1] === "") words.pop();
      setArray(o.f.a, words, false);
      return R();
    }
    const fields = o.a.length ? ifsCut(line, names.length) : [{ s: line }];
    names.forEach((n, idx) => { state.env[n] = idx < fields.length ? fields[idx].s : ""; });
    return R();
  }, "read [-r] [-d DELIM] [-a array] name...  (inside `while read` loops)");
  B("test [", (args) => {
    if (args[args.length - 1] === "]") args = args.slice(0, -1);
    const truth = (a) => evalTest(a) ? R() : R("", "", 1);
    return truth(args);
  }, "test EXPR / [ EXPR ]");
  B("[[", (args) => { if (args[args.length - 1] === "]]") args = args.slice(0, -1); return evalTest(args, true) ? R() : R("", "", 1); });
  function evalTest(a, extended) {
    const orParts = splitOn(a, extended ? ["||", "-o"] : ["-o"]);
    if (orParts.length > 1) return orParts.some((p) => evalTest(p, extended));
    const andParts = splitOn(a, extended ? ["&&", "-a"] : ["-a"]);
    if (andParts.length > 1) return andParts.every((p) => evalTest(p, extended));
    if (a[0] === "!") return !evalTest(a.slice(1), extended);
    if (a[0] === "(" && a[a.length - 1] === ")") return evalTest(a.slice(1, -1), extended);
    if (a.length === 0) return false;
    if (a.length === 1) return a[0] !== "";
    let answer;
    if (a.length === 2) answer = testOne(a[0], a[1]);
    if (a.length === 3) {
      const [l, op, r] = a;
      if (extended && (op === "=" || op === "==" || op === "!=")) return globToRegex(r, false).test(l) === (op !== "!=");
      const num = (v) => { const m = /^\s*([-+]?[0-9]+)\s*$/.exec(v); if (!m) throw new ShellError(v + ": integer expression expected"); return Number(m[1]); };
      answer = testTwo(l, op, r, num);
    }
    if (answer !== undefined) return answer;
    throw new ShellError("unsupported test expression: " + a.join(" "));
  }
  // -f FILE, -n STRING and the like; undefined for one this shell does not have.
  function testOne(op, v) {
    const st = () => { try { return v === "" ? null : fs.stat(v); } catch (e) { return null; } };
    switch (op) {
      case "-n": return v !== "";
      case "-z": return v === "";
      case "-e": case "-a": return st() !== null;
      case "-f": { const s = st(); return !!s && s.type === "file"; }
      case "-d": { const s = st(); return !!s && s.type === "dir"; }
      case "-s": { const s = st(); return !!s && s.size > 0; }
      case "-r": case "-w": case "-x": return st() !== null;
      case "-L": case "-h": case "-t": return false;
      case "-v": return isSet(v);
    }
    return undefined;
  }
  function testTwo(l, op, r, num) {
    switch (op) {
      case "=": case "==": return l === r;
      case "!=": return l !== r;
      case "=~": return new RegExp(posixClasses(r), "s").test(l);
      case "<": return l < r;
      case ">": return l > r;
      case "-eq": return num(l) === num(r);
      case "-ne": return num(l) !== num(r);
      case "-lt": return num(l) < num(r);
      case "-le": return num(l) <= num(r);
      case "-gt": return num(l) > num(r);
      case "-ge": return num(l) >= num(r);
      case "-ef": return resolve(l) === resolve(r);
      case "-nt": case "-ot": { const x = fs.stat(l), y = fs.stat(r); if (!x || !y) return op === "-nt" ? !!x && !y : !!y && !x; return op === "-nt" ? x.mtime_ms > y.mtime_ms : x.mtime_ms < y.mtime_ms; }
    }
    return undefined;
  }
  // [[ ... ]]: words are not split and make no file names, and the right side of == and =~ is a pattern where it is not quoted.
  function condTrue(e) {
    if (e.t === "||") return condTrue(e.l) || condTrue(e.r);
    if (e.t === "&&") return condTrue(e.l) && condTrue(e.r);
    if (e.t === "!") return !condTrue(e.e);
    const text = (w) => expandWord(w, { noSplit: true, noGlob: true }).join(" ");
    let answer;
    if (e.t === "unary") answer = testOne(e.op, text(e.v));
    else if (e.op === "=" || e.op === "==" || e.op === "!=") return globToRegex(expandWord(e.r, { noSplit: true, pattern: true }).join(" "), false).test(text(e.l)) === (e.op !== "!=");
    else if (e.op === "=~") {
      const src = e.r.parts.map((p) => (p.q === 5 ? p.s : p.q === 0 ? expandString(p.s) : (p.q === 1 ? p.s : expandString(p.s)).replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&"))).join("");
      let m;
      try { m = new RegExp(posixClasses(src), "s").exec(text(e.l)); } catch (x) { throw new ShellError("[[: invalid regular expression '" + src + "'"); }
      setArray("BASH_REMATCH", m ? m.map((g) => (g === undefined ? "" : g)) : [], false);
      return !!m;
    } else answer = testTwo(text(e.l), e.op, text(e.r), (v) => Number(arith(v)));
    if (answer === undefined) throw new ShellError("unsupported test: " + e.op);
    return answer;
  }
  function splitOn(a, ops) {
    const parts = [[]]; let depth = 0;
    for (const x of a) {
      if (x === "(") depth++; if (x === ")") depth--;
      if (depth === 0 && ops.includes(x)) parts.push([]); else parts[parts.length - 1].push(x);
    }
    return parts;
  }

  B("ls dir", (args) => {
    const o = opts(args, { digits: true });
    const all = o.f.a || o.f.A, long = o.f.l, one = o.f["1"] || true, human = o.f.h, rec = o.f.R, dirOnly = o.f.d;
    const targets = o.a.length ? o.a : ["."];
    let out = "", err = "", code = 0;
    const sortEntries = (list) => {
      if (o.f.t) list.sort((x, y) => y.mtime_ms - x.mtime_ms); else if (o.f.S) list.sort((x, y) => y.size - x.size);
      if (o.f.r) list.reverse();
      return list;
    };
    const fmt = (e, name) => {
      if (!long) return name + (o.f.F && e.type === "dir" ? "/" : "");
      const perm = e.type === "dir" ? "drwxr-xr-x" : "-rw-r--r--";
      return perm + " 1 sandbox sandbox " + fmtSize(e.size || 0, human).padStart(8) + " " + fmtDate(e.mtime_ms || 0) + " " + name + (o.f.F && e.type === "dir" ? "/" : "");
    };
    const files = [], dirs = [];
    for (const t of targets) {
      const st = fs.stat(t);
      if (!st) { err += "ls: cannot access '" + t + "': No such file or directory\n"; code = 2; continue; }
      if (st.type === "dir" && !dirOnly) dirs.push(t); else files.push(Object.assign({ name: t }, st));
    }
    for (const f of sortEntries(files)) out += fmt(f, f.name) + "\n";
    const listDir = (d, header) => {
      let entries = fs.list(d).filter((e) => all || !e.name.startsWith("."));
      entries = sortEntries(entries);
      if (header) out += (out ? "\n" : "") + d + ":\n";
      if (long) out += "total " + entries.length + "\n";
      for (const e of entries) out += fmt(e, e.name) + "\n";
      if (rec) for (const e of entries) if (e.type === "dir") listDir((d === "." ? "" : d.replace(/\/$/, "") + "/") + e.name, true);
    };
    const multi = dirs.length + files.length > 1 || rec;
    for (const d of dirs) listDir(d, multi);
    void one;
    return R(out, err, code);
  }, "ls [-la1hRtSrdF] [paths]");
  B("tree", (args) => {
    const o = opts(args, { withValue: "LI" });
    const root = o.a[0] || ".";
    const maxDepth = o.f.L ? Number(o.f.L) : 20;
    const ignore = o.f.I ? globToRegex(o.f.I, false) : null;
    let out = display(resolve(root), root) + "\n", nd = 0, nf = 0;
    const walk = (dir, prefix, depth) => {
      if (depth > maxDepth) return;
      let entries = fs.list(dir).filter((e) => (o.f.a || !e.name.startsWith(".")) && !(ignore && ignore.test(e.name)));
      if (o.f.d) entries = entries.filter((e) => e.type === "dir");
      entries.forEach((e, idx) => {
        const last = idx === entries.length - 1;
        out += prefix + (last ? "└── " : "├── ") + e.name + "\n";
        if (e.type === "dir") { nd++; walk(dir + "/" + e.name, prefix + (last ? "    " : "│   "), depth + 1); } else nf++;
        if (out.length > MAX_STREAM) throw new ShellError("output too large; narrow the tree with -L");
      });
    };
    walk(resolve(root), "", 1);
    return R(out + "\n" + nd + " directories, " + nf + " files\n");
  }, "tree [-L depth] [-d] [-a] [-I pattern] [dir]");
  B("cat", (args, stdin) => {
    const o = opts(args), f = o.f;
    longNames(f, { number: "n", "number-nonblank": "b", "squeeze-blank": "s", "show-ends": "E", "show-tabs": "T", "show-nonprinting": "v", "show-all": "A" });
    onlyFlags(f, "nbsETvAetu", ["number", "number-nonblank", "squeeze-blank", "show-ends", "show-tabs", "show-nonprinting", "show-all"]);
    const ends = f.E || f.A || f.e, tabs = f.T || f.A || f.t, odd = f.v || f.A || f.e || f.t;
    // -v: ^M for a \r, M-BM- for the bytes of what is not ASCII
    const seen = (b) => (b >= 128 ? "M-" + seen(b - 128) : b < 32 ? "^" + String.fromCharCode(b + 64) : b === 127 ? "^?" : String.fromCharCode(b));
    const show = (l) => l.replace(/[^\x20-\x7e]+/g, (run) => Array.from(run, (ch) => (ch === "\t" ? (tabs ? "^I" : ch) : !odd ? ch : ch < "\x80" ? seen(ch.charCodeAt(0)) : (encodeURIComponent(ch).match(/%../g) || []).map((x) => seen(parseInt(x.slice(1), 16))).join(""))).join(""));
    let out = "", n = 0, blank = false;
    const r = inputsOf(o.a, stdin, (text) => {
      if (!(f.n || f.b || f.s || ends || tabs || odd)) { out += text; return; }
      for (const whole of wholeLines(text)) {
        const line = whole.replace(/\n$/, "");
        if (f.s && line === "" && blank) continue;
        blank = line === "";
        out += ((f.b ? line !== "" : f.n) ? String(++n).padStart(6) + "\t" : "") + (tabs || odd ? show(line) : line) + (line === whole ? "" : (ends ? "$" : "") + "\n");
      }
    });
    return R(out, r.err, r.code);
  }, "cat [-n -b -s -A] [files]");
  // The files of head and tail: `part(text)` is what is shown of one, under its name where there are several (-q: never).
  function partsOf(o, stdin, part) {
    let out = "";
    const named = !o.f.q && (o.f.v || o.a.length > 1);
    const r = inputsOf(o.a, stdin, (text, name) => {
      if (named) out += (out ? "\n" : "") + "==> " + name.replace(/^\((.*)\)$/, "$1") + " <==\n";
      out += part(text, name === "(standard input)");
    });
    return R(out, r.err, r.code);
  }
  const PART_FLAGS = { withValue: "nc", numericFlag: true, long: { lines: "value", bytes: "value" } };
  const PART_NAMES = { lines: "n", bytes: "c", quiet: "q", silent: "q", verbose: "v" };
  B("head", (args, stdin) => {
    const o = opts(args, PART_FLAGS);
    longNames(o.f, PART_NAMES);
    onlyFlags(o.f, "ncqv", Object.keys(PART_NAMES));
    const bytes = o.f.c !== undefined, given = String(bytes ? o.f.c : o.f.num !== undefined ? o.f.num : o.f.n !== undefined ? o.f.n : 10);
    // (-n -2: all but the last two)
    const but = given[0] === "-", n = countOf(given.replace(/^[-+]/, ""), bytes ? "bytes" : "lines");
    return partsOf(o, stdin, (text, piped) => {
      let shown;
      if (bytes) shown = text.slice(0, byteEnd(text, but ? Math.max(0, utf8Len(text) - n) : n));
      else { const ls = wholeLines(text); shown = ls.slice(0, but ? Math.max(0, ls.length - n) : n).join(""); }
      // (what is under it stays for the next command: { head -1; sort; } < t.csv)
      if (piped && !but && feed.text === "") feed.text = text.slice(shown.length);
      return shown;
    });
  }, "head [-n N | -c BYTES] [-q] [files]");
  B("tail", (args, stdin) => {
    // (tail +3 is tail -n +3)
    const o = opts(/^\+[0-9]+$/.test(args[0] || "") ? ["-n"].concat(args) : args, PART_FLAGS);
    longNames(o.f, PART_NAMES);
    onlyFlags(o.f, "ncqvfF", Object.keys(PART_NAMES).concat("follow", "retry"));
    const bytes = o.f.c !== undefined, given = String(bytes ? o.f.c : o.f.num !== undefined ? o.f.num : o.f.n !== undefined ? o.f.n : 10);
    const from = given[0] === "+", n = countOf(given.replace(/^[-+]/, ""), bytes ? "bytes" : "lines");
    return partsOf(o, stdin, (text) => {
      if (bytes) return text.slice(byteEnd(text, from ? Math.max(0, n - 1) : Math.max(0, utf8Len(text) - n)));
      const ls = wholeLines(text);
      return ls.slice(from ? Math.max(0, n - 1) : Math.max(0, ls.length - n)).join("");
    });
  }, "tail [-n N|+N | -c BYTES] [-q] [files]");
  B("wc", (args, stdin) => {
    const o = opts(args), f = o.f;
    longNames(f, { lines: "l", words: "w", bytes: "c", chars: "m", "max-line-length": "L" });
    onlyFlags(f, "lwcmL", ["lines", "words", "bytes", "chars", "max-line-length"]);
    if (!(f.l || f.w || f.c || f.m || f.L)) f.l = f.w = f.c = true;
    const rows = [], total = { l: 0, w: 0, m: 0, c: 0, L: 0 };
    const r = inputsOf(o.a, stdin, (text, name) => {
      const row = { name: o.a.length ? name : "", l: (text.match(/\n/g) || []).length, w: text.split(/\s+/).filter(Boolean).length, m: 0, c: utf8Len(text), L: 0 };
      if (f.m) row.m = Array.from(text).length;
      if (f.L) for (const line of lines(text)) row.L = Math.max(row.L, Array.from(line).length);
      for (const k of ["l", "w", "m", "c"]) total[k] += row[k];
      total.L = Math.max(total.L, row.L);
      rows.push(row);
    });
    const kinds = ["l", "w", "m", "c", "L"].filter((k) => f[k]);
    // (one number of one file stands alone, so that `wc -l f | cut -d' ' -f1` is it; several stand in columns)
    const width = kinds.length === 1 && o.a.length < 2 ? 1 : o.a.length ? String(total.c).length : 7;
    if (o.a.length > 1) rows.push(Object.assign(total, { name: "total" }));
    return R(rows.map((row) => kinds.map((k) => String(row[k]).padStart(width)).join(" ") + (row.name ? " " + row.name : "") + "\n").join(""), r.err, r.code);
  }, "wc [-lwcmL] [files]");
  function utf8Len(s) { let n = 0; for (const ch of s) { const c = ch.codePointAt(0); n += c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; } return n; }

  B("grep egrep fgrep", function (args, stdin) {
    const o = opts(args, { withValue: "efmABC", numericFlag: true, long: { include: "value", exclude: "value", "exclude-dir": "value", regexp: "value", file: "value", "max-count": "value", "after-context": "value", "before-context": "value", context: "value", color: true } });
    const f = o.f;
    longNames(f, {
      "ignore-case": "i", "invert-match": "v", "word-regexp": "w", "line-regexp": "x", count: "c", null: "Z", "files-with-matches": "l", "files-without-match": "L",
      "only-matching": "o", "line-number": "n", "with-filename": "H", "no-filename": "h", "no-messages": "s", quiet: "q", silent: "q", recursive: "r",
      "dereference-recursive": "R", "extended-regexp": "E", "fixed-strings": "F", "perl-regexp": "P", "after-context": "A", "before-context": "B", context: "C", num: "C",
    });
    onlyFlags(f, "ivwxcLloqsnHhrREFGPaIUyefmABCZ", ["include", "exclude", "exclude-dir", "regexp", "file", "max-count", "after-context", "before-context", "context", "color", "colour", "ignore-case", "invert-match", "word-regexp", "line-regexp", "count", "null", "files-with-matches", "files-without-match",
      "only-matching", "line-number", "with-filename", "no-filename", "no-messages", "quiet", "silent", "recursive", "dereference-recursive", "extended-regexp", "fixed-strings", "perl-regexp", "basic-regexp", "line-buffered", "text", "binary-files", "binary", "no-ignore-case"]);
    const each = (key) => o.all[key] || [];
    if (each("e").concat(each("regexp"), each("f"), each("file")).includes(undefined)) throw new ShellError("a pattern has to come after -e, and a file after -f");
    // (-Z: a name ends with the byte 0, for xargs -0)
    const after = (sep) => (f.Z ? "\u0000" : sep);
    let patterns = each("e").concat(each("regexp"));
    // -f FILE: a pattern on each line
    const lists = each("f").concat(each("file"));
    for (const name of lists) patterns = patterns.concat(lines(name === "-" ? stdin || "" : fs.read(name)));
    if (lists.length && !patterns.length) return R("", "", 1);
    // (braces inside quotes are opened too: --include='*.{ts,tsx}' is a common way to ask for both)
    const globs = (key) => each(key).reduce((all, g) => all.concat(braceExpandText(g)), []);
    const include = globs("include"), exclude = globs("exclude"), excludeDir = globs("exclude-dir").map((g) => g.replace(/\/+$/, ""));
    let operands = o.a;
    if (!patterns.length) { if (!operands.length) return R("", "grep: usage: grep [options] pattern [files]\n", 2); patterns.push(operands[0]); operands = operands.slice(1); }
    if (f.P) patterns = patterns.map((p) => (p.startsWith("(?i)") ? (f.i = true, p.slice(4)) : p));
    const extended = !!(f.E || f.P) || this === "egrep";
    const fixed = !!f.F;
    const icase = !!(f.i || f.y);
    const recursive = !!(f.r || f.R);
    const opt = { extended: extended, perl: !!f.P, fixed: fixed, icase: icase, word: !!f.w, line: !!f.x };
    const res = patterns.map((p) => makeRegex(p, opt));
    const matches = (line) => res.some((re) => re.test(line));
    const maxCount = f.m !== undefined ? Number(f.m) : (f["max-count"] !== undefined ? Number(f["max-count"]) : Infinity);
    let out = "", err = "", any = false, failed = false;
    const showName = (multi) => f.H || (!f.h && multi);
    const emitFile = (name, text, multi) => {
      const ls = lines(text);
      let count = 0;
      const ctxA = Number(f.A || f.C || 0), ctxB = Number(f.B || f.C || 0);
      let lastPrinted = -1;
      for (let n = 0; n < ls.length; n++) {
        const hit = matches(ls[n]) !== !!f.v;
        if (!hit) continue;
        count++; any = true;
        if (f.l || f.L || f.q) break;
        if (f.c) { if (count >= maxCount) break; continue; }
        const prefix = (ln, sep) => (showName(multi) ? name + after(sep) : "") + (f.n ? (ln + 1) + sep : "");
        if (f.o && !f.v) {
          for (const re of res) { const g = new RegExp(re.source, re.flags.includes("g") ? re.flags : re.flags + "g"); let m; while ((m = g.exec(ls[n])) !== null) { if (m[0] === "") { g.lastIndex++; continue; } out += prefix(n, ":") + m[0] + "\n"; } }
        } else {
          if (ctxA || ctxB) {
            const from = Math.max(lastPrinted + 1, n - ctxB);
            if (lastPrinted >= 0 && from > lastPrinted + 1) out += "--\n";
            for (let b = from; b < n; b++) out += prefix(b, "-") + ls[b] + "\n";
          }
          out += prefix(n, ":") + ls[n] + "\n";
          lastPrinted = n;
          if (ctxA) {
            let a = n + 1;
            for (; a < ls.length && a <= n + ctxA; a++) { if (matches(ls[a]) !== !!f.v) break; out += prefix(a, "-") + ls[a] + "\n"; lastPrinted = a; }
          }
        }
        if (count >= maxCount) break;
        if (out.length > MAX_STREAM) break;
      }
      if (f.l && count) out += name + after("\n");
      if (f.L && !count) out += name + after("\n");
      if (f.c) out += (showName(multi) ? name + after(":") : "") + count + "\n";
    };
    if (recursive) {
      const roots = operands.length ? operands : ["."];
      // Fast path: the host's native search for plain line matching.
      const plainly = !f.v && !f.o && !f.c && !f.A && !f.B && !f.C && !f.L && maxCount === Infinity;
      // Several patterns are searched for as one, unless one of them refers back to its own groups.
      const joined = patterns.length < 2 || !patterns.some((p) => /\\[1-9]/.test(p));
      const sources = patterns.map((p) => (fixed ? p.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&") : f.P ? perlOnly(posixClasses(p, true)) : posixClasses(extended ? p : breToEre(p))));
      let src = sources.length === 1 ? sources[0] : "(?:" + sources.join(")|(?:") + ")";
      if (f.w) src = "\\b(?:" + src + ")\\b";
      if (f.x) src = "^(?:" + src + ")$";
      // (the host takes no pattern over 1000 characters, nor an empty one)
      const simple = plainly && joined && src !== "" && src.length <= 1000;
      const list = (globs) => (globs.length > 1 ? globs : globs.length ? globs[0] : null);
      for (const root of roots) {
        const st = fs.stat(root);
        if (!st) { err += "grep: " + root + ": No such file or directory\n"; failed = true; continue; }
        if (st.type === "file") { emitFile(root, fs.read(root), true); continue; }
        if (simple) {
          const request = { pattern: src, path: resolve(root), ignore_case: icase, glob: list(include), exclude_dir: list(excludeDir), max_results: 5000, files_only: !!(f.l || f.q) };
          if (exclude.length) request.exclude = list(exclude);
          const r = callJson("fs.grep", request);
          const base = resolve(root);
          const rel = (p) => { const abs = "/" + p; const shown = display(abs); return root === "." ? shown : (abs.startsWith(base + "/") ? root.replace(/\/$/, "") + "/" + abs.slice(base.length + 1) : shown); };
          if (f.l || f.q) { for (const p of r.files || []) { any = true; if (!f.q) out += rel(p) + after("\n"); } }
          else for (const m of r.matches) { any = true; out += (f.h ? "" : rel(m.path) + after(":")) + (f.n ? m.line + ":" : "") + m.text + "\n"; }
          if (r.truncated) err += "grep: stopped after " + (r.matches.length || (r.files || []).length) + " matches\n";
          for (const s of r.skipped || []) err += "grep: " + rel(s.path) + ": not searched (" + s.why + ")\n";
          continue;
        }
        const walked = fs.walk(root, false);
        const inc = include.map((g) => globToRegex(g, false)), exc = exclude.map((g) => globToRegex(g, false)), excDir = excludeDir.map((g) => globToRegex(g, false));
        const above = resolve(root).split("/").filter(Boolean).length;
        for (const e of walked.entries) {
          if (e.type !== "file") continue;
          const name = baseName(e.path);
          if ((inc.length && !inc.some((re) => re.test(name))) || exc.some((re) => re.test(name))) continue;
          if (excDir.length && e.path.split("/").slice(above, -1).some((dir) => excDir.some((re) => re.test(dir)))) continue;
          let text;
          try { text = call("fs.read", "/" + e.path); } catch (x) { continue; }
          if (text.indexOf("\u0000") >= 0) continue;
          emitFile(display("/" + e.path), text, true);
          if (out.length > MAX_STREAM) break;
        }
      }
    } else {
      const r = inputsOf(operands, stdin, (text, name) => emitFile(name, text, operands.length > 1));
      err += r.err; failed = !!r.code;
    }
    if (f.q) return R("", any || f.s ? "" : err, any ? 0 : err ? 2 : 1);
    // (2 when something could not be searched, even where something else matched)
    return R(out, f.s ? "" : err, failed ? 2 : any ? 0 : 1);
  }, "grep [-rinvlcowxEFHh] [-A/-B/-C N] [-e PATTERN]... [--include=GLOB]... [--exclude=GLOB]... [--exclude-dir=GLOB]... pattern [paths]");
  // `grep` needs to know how it was called for egrep/fgrep.
  builtins.egrep = (a, s) => builtins.grep.call("egrep", ["-E"].concat(a), s);
  builtins.fgrep = (a, s) => builtins.grep.call("fgrep", ["-F"].concat(a), s);

  B("find", (args) => {
    let i = 0; const roots = [];
    while (i < args.length && !args[i].startsWith("-") && args[i] !== "(" && args[i] !== "!") roots.push(args[i++]);
    if (!roots.length) roots.push(".");
    // A small expression language: tests joined by implicit -a, -o, !, ( ). An action (-print, -exec, -delete) is a
    // part of the expression like any test: it happens when it is reached, so `-name '*.js' -o -name '*.tmp' -delete`
    // deletes only what its own branch matched.
    const toks = args.slice(i);
    let k = 0, maxDepth = Infinity, minDepth = 0, acts = false, depthFirst = false, prunes = false, quit = false;
    // Looking ahead for what -prune leaves alone: nothing is printed, run or deleted, every action counts as done.
    let looking = false;
    let out = "", err = "", code = 0;
    const batches = [];
    const operand = (t) => { if (k >= toks.length) throw new ShellError("missing argument to '" + t + "'"); return toks[k++]; };
    const count = (t) => { const v = operand(t), m = /^([+-]?)([0-9]+)$/.exec(v); if (!m) throw new ShellError("invalid argument '" + v + "' to '" + t + "'"); return [m[1], Number(m[2])]; };
    const compare = (sign, value, n) => (sign === "+" ? value > n : sign === "-" ? value < n : value === n);
    // An action: true once done, and (unlike a test) never silently repeated by an implied -print.
    const action = (run) => { acts = true; return (e) => looking || run(e); };
    const print = (e) => { out += e.shown + "\n"; return true; };
    const run = (argv) => { const r = runArgv(argv, ""); out += r.out; err += r.err; return r.code; };
    function primary() {
      if (k >= toks.length) throw new ShellError("expected an expression after '" + (toks[k - 1] || "find") + "'");
      const t = toks[k++];
      if (t === "!" || t === "-not") { const p = primary(); return (e) => !p(e); }
      if (t === "(") { const e = orExpr(); if (toks[k] !== ")") throw new ShellError("missing ')'"); k++; return e; }
      switch (t) {
        case "-name": { const re = globToRegex(operand(t), false); return (e) => re.test(baseName(e.path)); }
        case "-iname": { const re = new RegExp(globToRegex(operand(t), false).source, "i"); return (e) => re.test(baseName(e.path)); }
        case "-path": case "-wholename": { const re = globToRegex(operand(t), false); return (e) => re.test(e.shown); }
        case "-ipath": { const re = new RegExp(globToRegex(operand(t), false).source, "i"); return (e) => re.test(e.shown); }
        case "-regex": { const re = new RegExp("^(?:" + operand(t) + ")$", "s"); return (e) => re.test(e.shown); }
        case "-type": { const kinds = operand(t).split(","); return (e) => kinds.includes(e.type === "dir" ? "d" : "f"); }
        case "-maxdepth": maxDepth = count(t)[1]; return () => true;
        case "-mindepth": minDepth = count(t)[1]; return () => true;
        case "-depth": depthFirst = true; return () => true;
        case "-true": return () => true;
        case "-false": return () => false;
        case "-empty": return (e) => { if (e.type === "file") return e.size === 0; try { return fs.list("/" + e.path).length === 0; } catch (x) { return false; } };
        case "-size": {
          const spec = operand(t); const m = /^([+-]?)([0-9]+)([bcwkMG]?)$/.exec(spec);
          if (!m) throw new ShellError("invalid argument '" + spec + "' to '-size'");
          const unit = { c: 1, w: 2, k: 1024, M: 1048576, G: 1073741824, b: 512, "": 512 }[m[3]];
          return (e) => e.type === "file" && compare(m[1], Math.ceil(e.size / unit), Number(m[2]));
        }
        case "-newer": { const name = operand(t), ref = fs.stat(name); if (!ref) throw new ShellError("'" + name + "': No such file or directory"); return (e) => (e.mtime_ms || 0) > ref.mtime_ms; }
        case "-mtime": case "-mmin": {
          const unit = t === "-mtime" ? 86400000 : 60000; const [sign, n] = count(t);
          // Days are whole ones: +1 is two days old or more, so a file of today is never "over 0 days". -mmin 2 is in its second minute.
          return (e) => { const age = (Date.now() - (e.mtime_ms || 0)) / unit; return compare(sign, sign === "-" || (sign && unit === 60000) ? age : unit === 60000 ? Math.ceil(age) : Math.floor(age), n); };
        }
        case "-print": return action(print);
        case "-print0": return action((e) => { out += e.shown + "\u0000"; return true; });
        case "-quit": return (e) => { if (!looking) quit = true; return true; };
        case "-delete":
          depthFirst = true;
          return action((e) => {
            // (find never deletes the folder it stands in)
            if (e.shown === ".") return true;
            // One item at a time, never a folder with what is in it: a file no test chose keeps its folder.
            try { fs.remove("/" + e.path, false); return true; }
            catch (x) {
              const why = errText(x);
              err += "find: cannot delete '" + e.shown + "': " + (/^ENOTEMPTY:/.test(why) ? "Directory not empty" : fileErr(x)) + "\n"; code = 1;
              return false;
            }
          });
        case "-prune": prunes = true; return (e) => { e.pruned = e.type === "dir"; return true; };
        case "-exec": case "-execdir": {
          const cmd = []; while (k < toks.length && toks[k] !== ";" && !(toks[k] === "+" && cmd[cmd.length - 1] === "{}")) cmd.push(toks[k++]);
          if (k >= toks.length || !cmd.length) throw new ShellError("missing argument to '" + t + "' (end the command with \\; or {} +)");
          if (toks[k++] === "+") {
            const batch = { cmd: cmd.slice(0, -1), names: [] };
            batches.push(batch);
            return action((e) => { batch.names.push(e.shown); return true; });
          }
          return action((e) => run(cmd.map((w) => w.split("{}").join(e.shown))) === 0);
        }
        default: throw new ShellError("unsupported find expression: " + t);
      }
    }
    function andExpr() {
      let left = primary();
      while (k < toks.length && toks[k] !== "-o" && toks[k] !== "-or" && toks[k] !== ")") {
        if (toks[k] === "-a" || toks[k] === "-and") k++;
        const right = primary(); const l = left; left = (e) => l(e) && right(e);
      }
      return left;
    }
    function orExpr() {
      let left = andExpr();
      while (toks[k] === "-o" || toks[k] === "-or") { k++; const right = andExpr(); const l = left; left = (e) => l(e) || right(e); }
      return left;
    }
    let test = toks.length ? orExpr() : () => true;
    if (k < toks.length) throw new ShellError("too many ')'");
    if (!acts) { const chosen = test; test = (e) => chosen(e) && print(e); }
    const inDepth = (e) => e.depth >= minDepth && e.depth <= maxDepth;
    for (const root of roots) {
      const st = fs.stat(root);
      if (!st) { err += "find: '" + root + "': No such file or directory\n"; code = 1; continue; }
      const base = resolve(root);
      const shownRoot = root.replace(/\/+$/, "") || "/";
      let items = [{ path: base.slice(1), type: st.type, size: st.size, mtime_ms: st.mtime_ms, shown: shownRoot, depth: 0 }];
      if (st.type === "dir") {
        const walked = fs.walk(root, true);
        for (const e of walked.entries) {
          const relToRoot = base === "/" ? e.path : e.path.slice(base.length);
          const depth = relToRoot.split("/").length;
          if (depth > maxDepth && maxDepth !== Infinity) continue;
          items.push(Object.assign({}, e, { shown: (shownRoot === "/" ? "/" : shownRoot + "/") + relToRoot.replace(/^\//, ""), depth: depth }));
        }
        if (walked.truncated) err += "find: listing stopped after " + walked.entries.length + " entries\n";
      }
      const pruned = [];
      const underPruned = (e) => pruned.some((dir) => e.path.startsWith(dir));
      if (depthFirst) {
        // -delete visits what is in a folder before the folder. A real find then refuses -prune beside it; here what
        // -prune keeps is found first, on the way down, and left alone.
        if (prunes) {
          looking = true;
          for (const e of items) if (inDepth(e) && !underPruned(e)) { test(e); if (e.pruned) pruned.push(e.path ? e.path + "/" : ""); }
          looking = false;
        }
        items = items.filter((e) => !underPruned(e)).sort((a, b) => b.depth - a.depth);
      }
      for (const e of items) {
        if (quit) break;
        if (!inDepth(e) || (!depthFirst && underPruned(e))) continue;
        test(e);
        if (e.pruned && !depthFirst) pruned.push(e.path ? e.path + "/" : "");
        if (!acts && out.length > MAX_STREAM) break;
      }
      if (quit) break;
    }
    for (const b of batches) if (b.names.length) { const c = run(b.cmd.concat(b.names)); if (c) code = 1; }
    return R(out, err, code);
  }, "find [paths] [-name/-iname/-path GLOB] [-type f|d] [-maxdepth N] [-size] [-mtime] [-prune] [-exec cmd {} ;|+] [-delete] [-quit]");

  B("mkdir", (args) => {
    const o = opts(args, { withValue: "m" });
    longNames(o.f, { parents: "p" });
    if (!o.a.length) throw new ShellError("missing operand");
    let err = "", code = 0;
    for (const d of o.a) {
      try {
        if (!o.f.p && fs.stat(d)) throw new Error("File exists");
        fs.mkdir(d, !!o.f.p);
      } catch (e) { err += "mkdir: cannot create directory '" + d + "': " + errText(e) + "\n"; code = 1; }
    }
    return R("", err, code);
  }, "mkdir [-p] dirs");
  B("rmdir", (args) => {
    const o = opts(args);
    onlyFlags(o.f, "pv", ["parents", "ignore-fail-on-non-empty", "verbose"]);
    let err = "", code = 0;
    for (const named of o.a) {
      // (-p: then the folders it is in, for as long as they are empty)
      const all = o.f.p || o.f.parents ? named.replace(/\/+$/, "").split("/").map((_, i, parts) => parts.slice(0, parts.length - i).join("/")).filter(Boolean) : [named];
      for (const d of all) {
        try { if (fs.list(d).length) { if (o.f["ignore-fail-on-non-empty"]) break; throw new Error("Directory not empty"); } fs.remove(d, false); }
        catch (e) { err += "rmdir: failed to remove '" + d + "': " + errText(e) + "\n"; code = 1; break; }
      }
    }
    return R("", err, code);
  });
  B("rm", (args) => {
    const o = opts(args);
    const rec = o.f.r || o.f.R || o.f.recursive, force = o.f.f || o.f.force;
    let err = "", code = 0;
    if (!o.a.length && !force) throw new ShellError("missing operand");
    for (const t of o.a) {
      const abs = resolve(t);
      if (abs === "/") { err += "rm: refusing to remove the project root\n"; code = 1; continue; }
      if (/(^|\/)\.\.?\/*$/.test(t)) { err += "rm: refusing to remove '.' or '..' directory: skipping '" + t + "'\n"; code = 1; continue; }
      const st = fs.stat(t);
      if (!st) { if (!force) { err += "rm: cannot remove '" + t + "': No such file or directory\n"; code = 1; } continue; }
      if (st.type === "dir" && !rec) { err += "rm: cannot remove '" + t + "': Is a directory\n"; code = 1; continue; }
      if (st.type !== "dir" && t.endsWith("/")) { err += "rm: cannot remove '" + t + "': Not a directory\n"; code = 1; continue; }
      if (declined(o.f)) { err += "rm: '" + t + "' is kept: -i asks first, and the answer was not yes\n"; continue; }
      try { fs.remove(t, !!rec); } catch (e) { err += "rm: cannot remove '" + t + "': " + errText(e) + "\n"; code = 1; }
    }
    return R("", err, code);
  }, "rm [-rf] paths");
  B("touch", (args) => {
    let err = "", code = 0;
    const o = opts(args, { withValue: "dtr", long: { date: "value", reference: "value", time: "value" } });
    if (["d", "t", "r", "date", "reference"].some((k) => o.f[k] !== undefined)) throw new ShellError("a file's time cannot be set here: it is when the file was last written");
    for (const t of o.a) {
      try { const st = fs.stat(t); if (!st) { if (!o.f.c && !o.f["no-create"]) fs.write(t, ""); } else if (st.type === "file") fs.append(t, ""); }
      catch (e) { err += "touch: cannot touch '" + t + "': " + errText(e) + "\n"; code = 1; }
    }
    return R("", err, code);
  }, "touch files");
  // Each interactive prompt consumes one answer. A single yes never approves the rest of the files.
  function declined(f) {
    if (f.f || f.force || !(f.i || (f.interactive && f.interactive !== "never"))) return false;
    return !/^\s*y/i.test(readUntil("\n"));
  }
  function copyOrMove(args, move) {
    const o = opts(args, { withValue: "t", long: { "target-directory": "value" } });
    // A flag that would change which file is written is not passed over.
    const known = "f i n u v t T force interactive no-clobber update verbose target-directory no-target-directory".split(" ")
      .concat(move ? [] : "r R a d p P L H x recursive archive no-dereference dereference preserve no-preserve one-file-system parents".split(" "));
    const odd = Object.keys(o.f).find((k) => !known.includes(k));
    if (odd) throw new ShellError((odd.length > 1 ? "--" : "-") + odd + " is not available here");
    let ops = o.a.slice();
    const into = o.f.t !== undefined ? o.f.t : o.f["target-directory"];
    const dest = into !== undefined ? into : ops.pop();
    if (dest === undefined || !ops.length) throw new ShellError("missing file operand");
    const destIsDir = fs.isDir(dest) && !o.f.T && !o.f["no-target-directory"];
    const name = dest.replace(/\/+$/, "") || "/";
    const missing = (fs.stat(name) ? ": Not a directory" : ": No such directory (make it first: mkdir -p " + name + ")") + "\n";
    if ((ops.length > 1 || into !== undefined || o.f.parents) && !destIsDir) return R("", state.cmd + ": target '" + dest + "'" + missing, 1);
    const written = new Set();
    let out = "", err = "", code = 0;
    for (const src of ops) {
      const st = fs.stat(src);
      if (!st) { err += (move ? "mv" : "cp") + ": cannot stat '" + src + "': No such file or directory\n"; code = 1; continue; }
      if (st.type === "dir" && !move && !(o.f.r || o.f.R || o.f.a || o.f.recursive || o.f.archive)) { err += "cp: -r not specified; omitting directory '" + src + "'\n"; code = 1; continue; }
      // `out/` names a folder. Without one, the file would become a file called `out`, and the next one would replace it.
      if (!destIsDir && dest.endsWith("/") && st.type !== "dir") { err += (move ? "mv: cannot move '" : "cp: cannot copy '") + src + "' to '" + dest + "'" + missing; code = 1; continue; }
      // (--parents keeps the folders the file is in, so that two files of one name do not become one)
      const target = destIsDir ? dest.replace(/\/$/, "") + "/" + (o.f.parents ? normPath("/" + src).slice(1) : baseName(src)) : dest;
      const old = fs.stat(target);
      if (old && (o.f.n || o.f["no-clobber"])) continue;
      // Two sources can share a basename. Never replace the first file we just copied or moved into this folder.
      if (written.has(resolve(target))) { err += state.cmd + ": will not overwrite just-created '" + target + "' with '" + src + "'\n"; code = 1; continue; }
      if (old && (o.f.u || o.f.update) && old.type !== "dir" && old.mtime_ms >= st.mtime_ms) continue;
      if (old && resolve(src) === resolve(target)) { err += (move ? "mv" : "cp") + ": '" + src + "' and '" + target + "' are the same file\n"; code = 1; continue; }
      if (old && old.type !== "dir" && declined(o.f)) { err += (move ? "mv" : "cp") + ": '" + target + "' is kept: -i asks first, and the answer was not yes\n"; continue; }
      // A folder is never moved over one that has something in it: the files of one name in both would be lost.
      if (move && old && old.type === "dir" && st.type === "dir" && fs.list(target).length) { err += "mv: cannot move '" + src + "' to '" + target + "': Directory not empty\n"; code = 1; continue; }
      try { if (o.f.parents) fs.mkdir(dirName(target), true); (move ? fs.rename : fs.copy)(src, target); }
      catch (e) { err += (move ? "mv" : "cp") + ": " + errText(e) + "\n"; code = 1; continue; }
      if (st.type === "file") written.add(resolve(target));
      if (o.f.v || o.f.verbose) out += (move ? "renamed " : "") + "'" + src + "' -> '" + target + "'\n";
    }
    return R(out, err, code);
  }
  B("cp", (args) => copyOrMove(args, false), "cp [-r] src... dest");
  B("mv", (args) => copyOrMove(args, true), "mv src... dest");
  B("ln", () => R("", "ln: links are not available in the sandbox; copy the file instead\n", 1));
  B("chmod chown chgrp", () => R());
  B("stat", (args) => {
    let out = "", err = "", code = 0;
    const o = opts(args, { withValue: "c", long: { format: "value", printf: "value" } });
    onlyFlags(o.f, "cL", ["format", "printf", "dereference"]);
    if (!o.a.length) throw new ShellError("missing operand");
    for (const t of o.a) {
      const st = fs.stat(t);
      if (!st) { err += "stat: cannot stat '" + t + "': No such file or directory\n"; code = 1; continue; }
      const fmt = o.f.c || o.f.format || o.f.printf;
      const facts = { n: t, N: "'" + t + "'", s: String(st.size), F: st.type === "dir" ? "directory" : "regular file", Y: String(Math.floor(st.mtime_ms / 1000)), y: new Date(st.mtime_ms).toISOString().replace("T", " ").replace("Z", "000000 +0000"), a: st.type === "dir" ? "755" : "644", A: st.type === "dir" ? "drwxr-xr-x" : "-rw-r--r--", U: "sandbox", G: "sandbox", "%": "%" };
      if (fmt) {
        const text = fmt.replace(/%([a-zA-Z%])/g, (m, c) => { if (facts[c] === undefined) throw new ShellError(m + " is not available here"); return facts[c]; });
        out += o.f.printf !== undefined ? unescapeEcho(text) : text + "\n";
      }
      else out += "  File: " + t + "\n  Size: " + st.size + "\tType: " + (st.type === "dir" ? "directory" : "regular file") + "\nModify: " + new Date(st.mtime_ms).toISOString() + "\n";
    }
    return R(out, err, code);
  });
  B("du", (args) => {
    const o = opts(args, { withValue: "dB", long: { "max-depth": "value", "block-size": "value" } });
    longNames(o.f, { "block-size": "B", "max-depth": "d", summarize: "s", total: "c", bytes: "b", "human-readable": "h" });
    if (o.f.B !== undefined) { if (!/^(1|1?[KM])$/.test(o.f.B)) throw new ShellError("-B " + o.f.B + " is not available here; use code_run for it"); o.f[{ 1: "b", K: "k", M: "m" }[o.f.B.slice(-1)]] = true; }
    onlyFlags(o.f, "dBhsckmbxL", ["max-depth", "block-size", "summarize", "total", "bytes", "human-readable", "apparent-size"]);
    const human = o.f.h, summary = o.f.s || o.f.d === "0", unit = o.f.b ? 1 : o.f.m ? 1048576 : 1024;
    const shown = (n) => fmtSize(human ? n : Math.ceil(n / unit), human);
    const targets = o.a.length ? o.a : ["."];
    let out = "", err = "", all = 0;
    for (const t of targets) {
      const st = fs.stat(t);
      if (!st) { err += "du: cannot access '" + t + "': No such file or directory\n"; continue; }
      if (st.type === "file") { all += st.size; out += shown(st.size) + "\t" + t + "\n"; continue; }
      const walked = fs.walk(t, true);
      let total = 0; const perDir = {};
      const base = resolve(t);
      for (const e of walked.entries) if (e.type === "file") {
        total += e.size;
        const rel = (base === "/" ? e.path : e.path.slice(base.length)).replace(/^\//, "");
        const top = rel.includes("/") ? rel.split("/")[0] : null;
        if (top) perDir[top] = (perDir[top] || 0) + e.size;
      }
      if (!summary) for (const d of Object.keys(perDir).sort()) out += shown(perDir[d]) + "\t" + (t === "." ? "./" : t.replace(/\/$/, "") + "/") + d + "\n";
      out += shown(total) + "\t" + t + "\n";
      all += total;
    }
    if (o.f.c) out += shown(all) + "\ttotal\n";
    return R(out, err, err ? 1 : 0);
  });
  B("df", () => R("Filesystem  Mounted on\nproject     /\n"));
  B("basename", (args) => { const o = opts(args, { withValue: "s" }); if (o.f.a || o.f.s) return R(o.a.map((a) => { let b = baseName(a); if (o.f.s && b.endsWith(o.f.s)) b = b.slice(0, -o.f.s.length); return b; }).join("\n") + "\n"); let b = baseName(o.a[0] || ""); if (o.a[1] && b.endsWith(o.a[1]) && b !== o.a[1]) b = b.slice(0, -o.a[1].length); return R(b + "\n"); });
  B("dirname", (args) => R(args.map(dirName).join("\n") + "\n"));
  B("realpath readlink", (args) => {
    const o = opts(args, { long: { "relative-to": "value" } });
    onlyFlags(o.f, "femnsqzPL", ["relative-to", "canonicalize", "canonicalize-existing", "canonicalize-missing", "no-symlinks", "quiet"]);
    const base = o.f["relative-to"] === undefined ? null : resolve(o.f["relative-to"]).split("/").filter(Boolean);
    const shown = (abs) => {
      if (!base) return abs;
      const to = abs.split("/").filter(Boolean);
      let same = 0;
      while (same < to.length && to[same] === base[same]) same++;
      return base.slice(same).map(() => "..").concat(to.slice(same)).join("/") || ".";
    };
    return R(o.a.map((a) => shown(resolve(a)) + "\n").join(""));
  });
  B("sort", (args, stdin) => {
    const o = opts(args, { withValue: "ktTo", long: { key: "value", "field-separator": "value", output: "value" } });
    const f = o.f;
    longNames(f, {
      "numeric-sort": "n", "general-numeric-sort": "g", "human-numeric-sort": "h", "version-sort": "V", "random-sort": "R", reverse: "r", unique: "u", stable: "s",
      "ignore-case": "f", "ignore-leading-blanks": "b", check: "c", "field-separator": "t", output: "o", merge: "m",
    });
    const odd = Object.keys(f).find((k) => (k.length === 1 ? !"nghVRrusfbctokmCT".includes(k) : /^(sort|zero-terminated|files0-from|dictionary-order|ignore-nonprinting|month-sort)$/.test(k)));
    if (odd) throw new ShellError((odd.length > 1 ? "--" : "-") + odd + " is not available here; use code_run to sort that way");
    let all = [];
    const r = inputsOf(o.a, stdin, (text) => { all = all.concat(lines(text)); });
    const sep = f.t === undefined ? undefined : unescapeEcho(f.t);
    // A key is F[.C][letters][,F[.C][letters]]: from a field (and a character of it) to another, or to the line's end.
    // Letters of its own replace the ones given for the whole sort.
    const how = (letters) => ({ n: letters.includes("n"), g: letters.includes("g"), h: letters.includes("h"), V: letters.includes("V"), r: letters.includes("r"), f: letters.includes("f"), b: letters.includes("b") });
    const whole = how(Object.keys(f).filter((k) => k.length === 1).join(""));
    const keys = (o.all.k || []).concat(o.all.key || []).map((spec) => {
      const m = /^([0-9]+)(?:\.([0-9]+))?([a-zA-Z]*)(?:,([0-9]+)(?:\.([0-9]+))?([a-zA-Z]*))?$/.exec(spec);
      if (!m || Number(m[1]) < 1) throw new ShellError("invalid key '" + spec + "'");
      const letters = m[3] + (m[6] || "");
      if (/[^nghVrfb]/.test(letters)) throw new ShellError("the key '" + spec + "' asks for an order that is not available here; use code_run to sort that way");
      return { from: Number(m[1]), char: Number(m[2] || 1), to: m[4] ? Number(m[4]) : 0, last: Number(m[5] || 0), how: letters ? how(letters) : whole };
    });
    // Without -t a field keeps the blanks before it, as sort has it.
    const cut = (line, key) => {
      const fields = sep !== undefined ? line.split(sep) : line.match(/[ \t]*[^ \t]+|[ \t]+$/g) || [""];
      const picked = fields.slice(key.from - 1, key.to ? (key.last ? key.to - 1 : key.to) : fields.length);
      let first = picked.length ? picked[0] : "";
      if (key.how.b || key.how.n || key.how.g || key.how.h) first = first.replace(/^[ \t]+/, "");
      if (key.char > 1) first = first.slice(key.char - 1);
      const glue = sep !== undefined ? sep : "";
      if (key.to && key.last) {
        const end = fields[key.to - 1] || "";
        if (key.to === key.from) return (fields[key.from - 1] || "").slice(key.char - 1, key.last);
        return [first].concat(picked.slice(1), [end.slice(0, key.last)]).join(glue);
      }
      return [first].concat(picked.slice(1)).join(glue);
    };
    // -n reads digits and a point; -g also reads 1e3; -h a K, M or G after them.
    const number = (s) => { const m = /^\s*(-?[0-9]*(?:\.[0-9]*)?)/.exec(s); return Number(m[1]) || 0; };
    const general = (s) => { const n = parseFloat(s); return isNaN(n) ? -Infinity : n; };
    const human = (s) => { const m = /^\s*(-?[0-9]*(?:\.[0-9]*)?)([KMGTPE]?)/i.exec(s); return (Number(m[1]) || 0) * Math.pow(1024, " KMGTPE".indexOf((m[2] || " ").toUpperCase())); };
    const versions = (x, y) => {
      const a = x.match(/[0-9]+|[^0-9]+/g) || [], b = y.match(/[0-9]+|[^0-9]+/g) || [];
      for (let n = 0; n < Math.min(a.length, b.length); n++) {
        if (a[n] === b[n]) continue;
        if (/^[0-9]/.test(a[n]) && /^[0-9]/.test(b[n])) { const d = Number(a[n]) - Number(b[n]); if (d) return d; }
        return a[n] < b[n] ? -1 : 1;
      }
      return a.length - b.length;
    };
    const text = (x, y) => (x < y ? -1 : x > y ? 1 : 0);
    const compare = (x, y, as) => {
      const read = as.h ? human : as.g ? general : as.n ? number : null;
      let d;
      if (read) { const a = read(x), b = read(y); d = a < b ? -1 : a > b ? 1 : 0; }
      else if (as.V) d = versions(x, y);
      else {
        if (as.b) { x = x.replace(/^[ \t]+/, ""); y = y.replace(/^[ \t]+/, ""); }
        d = as.f ? text(x.toUpperCase(), y.toUpperCase()) : text(x, y);
      }
      return as.r ? -d : d;
    };
    const byKey = (a, b) => {
      if (!keys.length) return compare(a.line, b.line, whole);
      for (let n = 0; n < keys.length; n++) { const d = compare(a.keys[n], b.keys[n], keys[n].how); if (d) return d; }
      return 0;
    };
    // Lines whose keys are equal go by the whole line, unless -s or -u keeps them as they came.
    const order = (a, b) => byKey(a, b) || (f.s || f.u ? 0 : f.r ? text(b.line, a.line) : text(a.line, b.line));
    let rows = all.map((line) => ({ line: line, keys: keys.map((k) => cut(line, k)) }));
    if (f.c || f.C) {
      const at = rows.findIndex((row, n) => n > 0 && (f.u ? byKey(rows[n - 1], row) >= 0 : order(rows[n - 1], row) > 0));
      if (r.code || at < 0) return R("", r.err, r.code);
      return R("", f.C ? "" : "sort: " + (o.a[0] || "-") + ":" + (at + 1) + ": disorder: " + rows[at].line + "\n", 1);
    }
    if (f.R) for (const row of rows) row.at = Math.random();
    rows.sort(f.R ? (a, b) => a.at - b.at : order);
    if (f.u) rows = rows.filter((row, n) => n === 0 || byKey(rows[n - 1], row) !== 0);
    const out = unlines(rows.map((row) => row.line));
    if (f.o !== undefined) { fs.write(f.o, out); return R("", r.err, r.code); }
    return R(out, r.err, r.code);
  }, "sort [-rnufhgVsc] [-k N[,M][nr]]... [-t sep] [files]");
  B("uniq", (args, stdin) => {
    const o = opts(args, { withValue: "wfs", long: { "check-chars": "value", "skip-fields": "value", "skip-chars": "value" } }), f = o.f;
    longNames(f, { count: "c", repeated: "d", unique: "u", "ignore-case": "i", "check-chars": "w", "skip-fields": "f", "skip-chars": "s" });
    onlyFlags(f, "cduiwfsD", ["count", "repeated", "unique", "ignore-case", "check-chars", "skip-fields", "skip-chars"]);
    let text = "";
    const r = inputsOf(o.a.slice(0, 1), stdin, (t) => { text = t; });
    if (r.code) return R("", r.err, r.code);
    const skipFields = f.f === undefined ? null : new RegExp("^(?:[ \\t]*[^ \\t]+){0," + countOf(f.f, "fields") + "}");
    const skip = f.s === undefined ? 0 : countOf(f.s, "characters"), width = f.w === undefined ? undefined : skip + countOf(f.w, "characters");
    const key = (l) => { if (skipFields) l = l.replace(skipFields, ""); l = l.slice(skip, width); return f.i ? l.toLowerCase() : l; };
    const ls = lines(text), out = [];
    for (let n = 0; n < ls.length;) {
      let m = n + 1;
      const same = key(ls[n]);
      while (m < ls.length && key(ls[m]) === same) m++;
      const count = m - n;
      if (f.D) { if (count > 1) out.push(...ls.slice(n, m)); }
      else if ((!f.d || count > 1) && (!f.u || count === 1)) out.push(f.c ? String(count).padStart(7) + " " + ls[n] : ls[n]);
      n = m;
    }
    if (o.a.length > 1 && o.a[1] !== "-") { fs.write(o.a[1], unlines(out)); return R(); }
    return R(unlines(out));
  }, "uniq [-c -d -u -i -D] [-f FIELDS] [-s CHARS] [-w CHARS] [in [out]]");
  B("cut", (args, stdin) => {
    const o = opts(args, { withValue: "dfcb", long: { delimiter: "value", fields: "value", characters: "value", bytes: "value", "output-delimiter": "value" } });
    longNames(o.f, { characters: "c", bytes: "b", "only-delimited": "s" });
    const odd = Object.keys(o.f).find((k) => !["d", "f", "c", "b", "s", "n", "delimiter", "fields", "characters", "bytes", "only-delimited", "complement", "output-delimiter"].includes(k));
    if (odd) throw new ShellError((odd.length > 1 ? "--" : "-") + odd + " is not available here");
    const d = o.f.d !== undefined ? o.f.d : (o.f.delimiter !== undefined ? o.f.delimiter : "\t");
    const listSpec = o.f.f || o.f.fields || o.f.c || o.f.b;
    if (!listSpec) throw new ShellError("you must specify a list of bytes, characters, or fields");
    const ranges = String(listSpec).split(",").map((p) => { const m = /^([0-9]*)(-?)([0-9]*)$/.exec(p); const a = m[1] ? Number(m[1]) : 1, b = m[2] ? (m[3] ? Number(m[3]) : Infinity) : a; return [a, b]; });
    const pick = (n) => ranges.some(([a, b]) => n >= a && n <= b) !== !!o.f.complement;
    const glue = o.f["output-delimiter"] !== undefined ? o.f["output-delimiter"] : d;
    let out = "";
    const r = inputsOf(o.a, stdin, (text) => {
      for (const line of lines(text)) {
        if (o.f.f || o.f.fields) {
          if (!line.includes(d)) { if (!o.f.s) out += line + "\n"; continue; }
          out += line.split(d).filter((_, idx) => pick(idx + 1)).join(glue) + "\n";
        } else out += Array.from(line).filter((_, idx) => pick(idx + 1)).join("") + "\n";
      }
    });
    return R(out, r.err, r.code);
  }, "cut -d SEP -f LIST | -c LIST");
  B("tr", (args, stdin) => {
    const o = opts(args), f = o.f;
    longNames(f, { complement: "c", C: "c", delete: "d", "squeeze-repeats": "s" });
    onlyFlags(f, "cCds", ["complement", "delete", "squeeze-repeats"]);
    if (!o.a.length || (o.a.length < 2 && !f.d && !f.s)) throw new ShellError("missing operand" + (o.a.length ? " after '" + o.a[0] + "': the characters to put there" : ""));
    if (o.a.length > 2) throw new ShellError("extra operand '" + o.a[2] + "'");
    const s1 = trSet(o.a[0]), s2 = trSet(o.a[1] || "");
    if (o.a.length > 1 && !s2.length && !f.d) throw new ShellError("the second set must not be empty");
    // Each character of the first set, and what takes its place: the last of the second set for those it has none for.
    const put = new Map();
    s1.forEach((c, n) => put.set(c, s2[Math.min(n, s2.length - 1)]));
    // (-c: every character that is not in the first set)
    const picked = (c) => put.has(c) !== !!f.c;
    const squeezed = !f.s ? null : s2.length ? new Set(s2) : null;
    let out = "", last = null;
    drained(stdin);
    for (let c of stdin || "") {
      if (picked(c)) {
        if (f.d) continue;
        if (s2.length) c = f.c ? s2[s2.length - 1] : put.get(c);
      }
      if (f.s && c === last && (squeezed ? squeezed.has(c) : picked(c))) continue;
      out += c; last = c;
    }
    return R(out);
  }, "tr [-d -s -c] set1 [set2]");
  // The characters of a tr set: a-z, [:upper:], \n, \\, \011. A - that is first, last or escaped is one of them.
  function trSet(set) {
    const classes = { alpha: "A-Za-z", digit: "0-9", alnum: "0-9A-Za-z", upper: "A-Z", lower: "a-z", space: "\\t-\\r ", blank: "\\t ", punct: "!-/:-@[-`{-~", print: " -~", graph: "!-~", cntrl: "\\000-\\037\\177", xdigit: "0-9A-Fa-f" };
    const toks = set.match(/\[:[a-z]+:\]|\\(?:[0-7]{1,3}|[\uD800-\uDBFF][\uDC00-\uDFFF]|[\s\S])|[\uD800-\uDBFF][\uDC00-\uDFFF]|[\s\S]/g) || [];
    const one = (t) => (t[0] !== "\\" || t.length < 2 ? t : /^[0-7]/.test(t[1]) ? String.fromCharCode(parseInt(t.slice(1), 8)) : { n: "\n", t: "\t", r: "\r", a: "\x07", b: "\b", f: "\f", v: "\v" }[t[1]] || t.slice(1));
    const out = [];
    for (let i = 0; i < toks.length; i++) {
      const named = /^\[:([a-z]+):\]$/.exec(toks[i]);
      if (named) { if (!classes[named[1]]) throw new ShellError("invalid character class '" + named[1] + "'"); out.push(...trSet(classes[named[1]])); continue; }
      // [c*5] is c five times, and [c*] at the end as often as it takes, which the last character is anyway.
      const again = toks[i] === "[" && toks[i + 2] === "*" ? /^([0-9]*)\]/.exec(toks.slice(i + 3).join("")) : null;
      if (again && (again[1] || i + 4 === toks.length)) { for (let n = Number(again[1]) || 1; n > 0; n--) out.push(one(toks[i + 1])); i += 3 + again[1].length; continue; }
      if (toks[i + 1] !== "-" || i + 2 >= toks.length || /^\[:/.test(toks[i + 2])) { out.push(one(toks[i])); continue; }
      const from = one(toks[i]).codePointAt(0), to = one(toks[i + 2]).codePointAt(0);
      if (from > to) throw new ShellError("the range '" + toks[i] + "-" + toks[i + 2] + "' goes backwards");
      for (let c = from; c <= to; c++) out.push(String.fromCodePoint(c));
      i += 2;
    }
    return out;
  }
  B("rev", (args, stdin) => { let out = ""; const r = inputsOf(opts(args).a, stdin, (t) => { out += unlines(lines(t).map((l) => Array.from(l).reverse().join(""))); }); return R(out, r.err, r.code); });
  B("tac", (args, stdin) => { let out = ""; const o = opts(args); onlyFlags(o.f, ""); const r = inputsOf(o.a, stdin, (t) => { out += unlines(lines(t).reverse()); }); return R(out, r.err, r.code); });
  B("nl", (args, stdin) => {
    const names = { "body-numbering": "b", "number-width": "w", "number-separator": "s", "starting-line-number": "v", "line-increment": "i", "number-format": "n" };
    const o = opts(args, { withValue: "bwsvin", long: Object.fromEntries(Object.keys(names).map((k) => [k, "value"])) }), f = o.f;
    longNames(f, names);
    onlyFlags(f, "bwsvin", Object.keys(names));
    const which = f.b === undefined ? "t" : f.b, form = f.n === undefined ? "rn" : f.n;
    if (!/^[atn]$/.test(which) || !/^(ln|rn|rz)$/.test(form)) throw new ShellError("-" + (/^[atn]$/.test(which) ? "n " + form : "b " + which) + " is not available here; use code_run for it");
    const w = f.w === undefined ? 6 : countOf(f.w, "columns"), sep = f.s === undefined ? "\t" : f.s, step = Number(f.i === undefined ? 1 : f.i);
    let out = "", n = Number(f.v === undefined ? 1 : f.v) - step;
    if (!Number.isInteger(n)) throw new ShellError("invalid line number");
    const r = inputsOf(o.a, stdin, (t) => {
      for (const l of lines(t)) {
        const at = which === "n" || (which === "t" && l === "") ? null : String(n += step);
        out += (at === null ? " ".repeat(w + sep.length) : (form === "ln" ? at.padEnd(w) : at.padStart(w, form === "rz" ? "0" : " ")) + sep) + l + "\n";
      }
    });
    return R(out, r.err, r.code);
  }, "nl [-b a|t] [-w N] [-s SEP] [files]");
  B("tee", (args, stdin) => {
    const o = opts(args);
    longNames(o.f, { append: "a" });
    let err = "";
    drained(stdin);
    for (const f of o.a) {
      try { (o.f.a ? fs.append : fs.write)(f, stdin || ""); }
      catch (e) { err += "tee: " + f + ": " + fileErr(e) + "\n"; }
    }
    return R(stdin || "", err, err ? 1 : 0);
  }, "tee [-a] files");
  B("seq", (args) => {
    const o = opts(args, { withValue: "sf", long: { separator: "value", format: "value" } }), f = o.f;
    longNames(f, { separator: "s", format: "f", "equal-width": "w" });
    onlyFlags(f, "sfw", ["separator", "format", "equal-width"]);
    if (!o.a.length || o.a.length > 3) throw new ShellError(o.a.length ? "extra operand '" + o.a[3] + "'" : "missing operand");
    const nums = o.a.map((a) => { if (!/^[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$/.test(a)) throw new ShellError("'" + a + "' is not a number"); return Number(a); });
    const last = nums[nums.length - 1], first = nums.length > 1 ? nums[0] : 1, step = nums.length > 2 ? nums[1] : 1;
    if (step === 0) throw new ShellError("the step must not be 0");
    // As many decimals as the first number and the step were given with.
    const places = Math.max(0, ...o.a.slice(0, -1).map((a) => (/\.([0-9]*)/.exec(a) || ["", ""])[1].length));
    const text = (x) => x.toFixed(places);
    const width = f.w ? Math.max(text(first).length, text(last).length) : 0;
    const spec = f.f === undefined ? null : /^((?:[^%]|%%)*)%([-+ 0#]*)([0-9]*)(?:\.([0-9]*))?([eEfFgG])((?:[^%]|%%)*)$/.exec(f.f);
    if (f.f !== undefined && !spec) throw new ShellError("the format '" + f.f + "' has to hold one number: %g, %03g or %.2f");
    const shown = (x) => (spec ? spec[1].replace(/%%/g, "%") + padText(numberText(x, spec[5], spec[2], spec[4] === undefined ? -1 : Number(spec[4])), spec[2], Number(spec[3])) + spec[6].replace(/%%/g, "%") : padText({ sign: x < 0 ? "-" : "", s: text(Math.abs(x)), digits: true }, "0", width));
    const out = [];
    for (let n = 0; ; n++) {
      const x = Number(text(first + n * step));
      if (step > 0 ? x > last : x < last) break;
      out.push(shown(x));
      if (out.length > 1000000) break;
    }
    return R(out.length ? out.join(f.s !== undefined ? f.s : "\n") + "\n" : "");
  }, "seq [-w] [-s SEP] [-f FORMAT] [first [step]] last");
  B("yes", (args) => R(Array(1000).fill(args.join(" ") || "y").join("\n") + "\n"));
  B("date", (args) => {
    const d = new Date();
    // (another day than today is not worked out here: `date -d yesterday +%F` would otherwise say today's)
    const odd = args.find((a) => !a.startsWith("+") && !["-u", "--utc", "--universal", "-R", "--rfc-email", "-I", "--iso-8601", "-Iseconds", "--iso-8601=seconds"].includes(a));
    if (odd !== undefined) throw new ShellError("only the time now is known here, so '" + odd + "' is not available; use code_run for another date");
    const iso = args.find((a) => /^(-I|--iso)/.test(a));
    const fmt = iso ? (/seconds$/.test(iso) ? "+%FT%T%:z" : "+%F") : args.some((a) => /^(-R|--rfc-email)$/.test(a)) ? "+%a, %d %b %Y %T %z" : args.find((a) => a.startsWith("+"));
    // (TZ=UTC date is the one other clock there is here: any other would print the person's own time under its name)
    const tz = state.env.TZ || "", utc = args.some((a) => /^(-u|--utc|--universal)$/.test(a)) || /^:?(UTC|GMT|Etc\/UTC|Z)0?$/i.test(tz);
    if (tz && !utc) throw new ShellError("only this computer's time and UTC are known here, so TZ=" + tz + " is not available");
    if (!fmt) return R((utc ? d.toUTCString() : d.toString()) + "\n");
    const pad = (x, n) => String(x).padStart(n || 2, "0");
    const get = (k) => utc ? d["getUTC" + k]() : d["get" + k]();
    const off = utc ? 0 : -d.getTimezoneOffset(), zone = (off < 0 ? "-" : "+") + pad(Math.floor(Math.abs(off) / 60)), h12 = get("Hours") % 12 || 12;
    const parts = {
      Y: String(get("FullYear")), m: pad(get("Month") + 1), d: pad(get("Date")), H: pad(get("Hours")), M: pad(get("Minutes")), S: pad(get("Seconds")),
      s: String(Math.floor(d.getTime() / 1000)), F: get("FullYear") + "-" + pad(get("Month") + 1) + "-" + pad(get("Date")), T: pad(get("Hours")) + ":" + pad(get("Minutes")) + ":" + pad(get("Seconds")),
      D: pad(get("Month") + 1) + "/" + pad(get("Date")) + "/" + String(get("FullYear")).slice(2), a: ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][get("Day")], A: ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][get("Day")],
      b: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][get("Month")], B: ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][get("Month")],
      j: pad((Date.UTC(get("FullYear"), get("Month"), get("Date")) - Date.UTC(get("FullYear"), 0, 0)) / 86400000, 3), n: "\n", t: "\t", "%": "%", z: zone + pad(Math.abs(off) % 60), ":z": zone + ":" + pad(Math.abs(off) % 60), Z: off === 0 ? "UTC" : zone + (off % 60 ? pad(Math.abs(off) % 60) : ""),
      y: String(get("FullYear")).slice(2), I: pad(h12), p: get("Hours") < 12 ? "AM" : "PM", N: pad(d.getTime() % 1000, 3) + "000000", R: pad(get("Hours")) + ":" + pad(get("Minutes")), e: String(get("Date")).padStart(2), u: String(get("Day") || 7), w: String(get("Day")),
    };
    const out = fmt.slice(1).replace(/%([-_^#0-9]*)(:*[a-zA-Z%])/g, (m, how, c) => {
      // (%-d is the day with no 0 before it, %3N milliseconds)
      if (c === "N" && /^[1-9]$/.test(how)) return parts.N.slice(0, Number(how));
      if (parts[c] === undefined || (how && how !== "-")) throw new ShellError(m + " is not available here; use code_run for it");
      return how ? parts[c].replace(/^[0 ]+(?=.)/, "") : parts[c];
    });
    return R(out + "\n");
  }, "date [+FORMAT]");
  B("sleep", (args) => {
    const secs = args.reduce((acc, a) => { const m = /^([0-9.]+)([smhd]?)$/.exec(a); return acc + (m ? Number(m[1]) * ({ "": 1, s: 1, m: 60, h: 3600, d: 86400 })[m[2]] : 0); }, 0);
    call("sys.sleep", String(Math.round(secs * 1000)));
    return R();
  }, "sleep SECONDS");
  B("whoami", () => R("sandbox\n"));
  B("hostname uname", (args) => R(args.includes("-a") ? "oaiy-agent zipp\n" : "oaiy-agent\n"));
  B("id", () => R("uid=1000(sandbox) gid=1000(sandbox)\n"));
  B("clear reset history", () => R());
  B("type which command", function (args) {
    const o = opts(args);
    let out = "", code = 0;
    const names = o.a;
    if (names.length && !o.f.v && !o.f.V && this !== "type" && this !== "which" && args[0] !== "-v") return runArgv(names, "");
    for (const n of names) {
      if (builtins[n] || functions[n]) out += (o.f.v || this === "which" ? "/bin/" + n : n + " is a shell builtin") + "\n";
      else code = 1;
    }
    return R(out, "", code);
  });
  builtins.type = function (a, s) { return builtins.which.call("type", a, s); };
  builtins.which = function (a, s) { return builtinsWhich.call("which", a, s); };
  const builtinsWhich = function (args) {
    let out = "", code = 0;
    for (const n of args.filter((a) => !a.startsWith("-"))) { if (builtins[n] || functions[n]) out += "/bin/" + n + "\n"; else code = 1; }
    return R(out, "", code);
  };
  builtins.command = function (args, stdin) {
    if (args[0] === "-v" || args[0] === "-V") return builtinsWhich(args.slice(1));
    return runArgv(args, stdin);
  };
  B("xargs", (args, stdin) => {
    const o = opts(args, { withValue: "nIdLPsE", stopAtOperand: true, digits: true, long: { "max-args": "value", "max-procs": "value", "max-lines": "value", "max-chars": "value", delimiter: "value" } }), f = o.f;
    longNames(f, { "max-args": "n", "max-lines": "L", delimiter: "d", null: "0", "no-run-if-empty": "r", replace: "i", verbose: "t", "max-procs": "P", "max-chars": "s" });
    onlyFlags(f, "nILdPst0rix", ["max-args", "max-lines", "max-procs", "max-chars", "delimiter", "null", "no-run-if-empty", "replace", "verbose", "exit"]);
    // (-i and --replace[=R] are -I{})
    if (f.i !== undefined && f.I === undefined) f.I = typeof f.i === "string" ? f.i : "{}";
    const cmd = o.a.length ? o.a : ["echo"];
    // A word ends at a blank that is not in quotes or after a \, and those come off it: "my file" and my\ file are one.
    // (with -0 or -d a name is as it is, quotes and all; a quote that is never closed is itself)
    const bare = (t) => t.replace(/"([^"\n]*)"|'([^'\n]*)'|\\([\s\S])/g, (m, a, b, c) => (a !== undefined ? a : b !== undefined ? b : c));
    const words = (t) => (t.match(/(?:"[^"\n]*"|'[^'\n]*'|\\[\s\S]|[^\s\\])+/g) || []).map(bare);
    const raw = f[0] || f.d !== undefined;
    drained(stdin);
    let items;
    if (raw) items = (stdin || "").split(f[0] ? "\u0000" : unescapeEcho(f.d));
    else if (f.I !== undefined || f.L !== undefined) items = lines(stdin || "").filter((l) => l.trim());
    else items = words(stdin || "");
    // (what comes after the last separator is an item only if it is not empty)
    if (raw && items[items.length - 1] === "") items.pop();
    let out = "", err = "", code = 0;
    const run = (argv) => { const r = runArgv(argv, ""); out += r.out; err += r.err; if (r.code) code = r.code === 127 ? 127 : 123; };
    if (f.I !== undefined) { for (const it of items) { const text = raw ? it : bare(it.replace(/^[ \t]+/, "")); run(cmd.map((w) => w.split(f.I).join(text))); } }
    else {
      const n = f.n !== undefined ? countOf(f.n, "arguments") : f.L !== undefined ? countOf(f.L, "lines") : items.length || 1;
      if (n < 1) throw new ShellError("-n and -L take a number above 0");
      if (!items.length && !f.r) run(cmd);
      for (let i = 0; i < items.length; i += n) { const some = items.slice(i, i + n); run(cmd.concat(f.L !== undefined && !raw ? words(some.join("\n")) : some)); }
    }
    return R(out, err, code);
  }, "xargs [-n N] [-I {}] [-0] [-r] command");
  B("sed", (args, stdin) => {
    // -i[SUFFIX], --in-place[=SUFFIX]: what follows the i is the backup's ending, never more flags.
    let suffix = "", scriptNext = false;
    const flagsOnly = args.map((a, n) => {
      if (scriptNext || args.slice(0, n).includes("--")) { scriptNext = false; return a; }
      if (a.startsWith("--in-place=")) { suffix = a.slice(11); return "--in-place"; }
      const m = /^(-[nErsuz]*i)(.*)$/s.exec(a);
      if (m) { suffix = m[2]; return m[1]; }
      scriptNext = /^-[nErsuz]*[ef]$/.test(a) || a === "--expression" || a === "--file";
      return a;
    });
    const o = opts(flagsOnly, { withValue: "ef", long: { expression: "value", file: "value", "in-place": true } });
    longNames(o.f, { quiet: "n", silent: "n", "regexp-extended": "E" });
    const scripts = (o.all.e || []).concat(o.all.expression || []);
    let operands = o.a;
    for (const name of (o.all.f || []).concat(o.all.file || [])) scripts.push(fs.read(name).replace(/\n$/, ""));
    if (!scripts.length) { if (!operands.length) throw new ShellError("usage: sed [-n] [-i] [-E] script [files]"); scripts.push(operands[0]); operands = operands.slice(1); }
    const extended = !!(o.f.E || o.f.r);
    const inPlace = o.f.i !== undefined || o.f["in-place"];
    const prog = compileSed(scripts.join("\n"), extended);
    const quiet = !!o.f.n, zero = !!(o.f.z || o.f["null-data"]);
    if (inPlace) {
      if (!operands.length) throw new ShellError("no input files");
      // The original is kept beside the file (or where a * in the suffix puts its name) before the file is changed.
      const backup = (f) => {
        const name = suffix.includes("*") ? suffix.replace(/\*/g, baseName(f)) : baseName(f) + suffix;
        return name.includes("/") ? name : (f.includes("/") ? dirName(f).replace(/\/$/, "") + "/" : "") + name;
      };
      let err = "", code = 0;
      for (const f of operands) {
        let text;
        try { text = fs.read(f); } catch (e) { err += "sed: can't read " + f + ": " + fileErr(e) + "\n"; code = 2; continue; }
        const changed = runSed(prog, text, quiet, zero);
        if (suffix) fs.copy(f, backup(f));
        fs.write(f, changed);
      }
      return R("", err, code);
    }
    // Several files are read as one, so that 1 is the first line of the first and $ the last of the last (-s: each its own).
    let out = "", all = "";
    const r = inputsOf(operands, stdin, (text) => { if (o.f.s) out += runSed(prog, text, quiet, zero); else all += (all && !all.endsWith("\n") ? "\n" : "") + text; });
    if (!o.f.s) out = runSed(prog, all, quiet, zero);
    return R(out, r.err.replace(/^sed: (.*?): /gm, "sed: can't read $1: "), r.code ? 2 : 0);
  }, "sed [-n] [-i[.bak]] [-E] 's/re/rep/g; /re/d; Np' [files]");
  function compileSed(src, extended) {
    const cmds = [];
    let i = 0, open = 0;
    // A regular expression for an address (`one`) and for s (`all`). An empty one is null: the last one that was used
    // as the lines were read, so that in /START/,/END/{//!d} the // is each of the two in its turn.
    const toRe = (p, how) => {
      if (p === "") return null;
      // (. is any character: the \r of a Windows line, and the newline that N and -z put in one)
      const flags = "s" + how;
      const re = posixClasses(extended ? p : breToEre(p));
      return { one: new RegExp(re, flags), all: new RegExp(re, flags + "g"), groups: new RegExp(re + "|").exec("").length - 1 };
    };
    // What goes in a match's place, as its parts: text, { group } for & and \1, { turn } for \U \L \u \l \E.
    const replacement = (rep) => {
      const parts = [];
      for (let j = 0; j < rep.length; j++) {
        if (rep[j] === "&") { parts.push({ group: 0 }); continue; }
        if (rep[j] !== "\\" || j + 1 >= rep.length) { parts.push(rep[j]); continue; }
        const e = rep[++j];
        parts.push(/[0-9]/.test(e) ? { group: Number(e) } : /[ULEul]/.test(e) ? { turn: e } : e === "n" ? "\n" : e === "t" ? "\t" : e === "r" ? "\r" : e);
      }
      return (m) => {
        let out = "", turn = "", once = "";
        for (const part of parts) {
          if (part.turn) { if (/[ul]/.test(part.turn)) once = part.turn; else { turn = part.turn; once = ""; } continue; }
          let t = typeof part === "string" ? part : m[part.group] || "";
          if (turn === "U") t = t.toUpperCase(); else if (turn === "L") t = t.toLowerCase();
          if (once && t) { t = (once === "u" ? t[0].toUpperCase() : t[0].toLowerCase()) + t.slice(1); once = ""; }
          out += t;
        }
        return out;
      };
    };
    const readDelim = (d, pattern) => {
      let s = "";
      while (i < src.length && src[i] !== d) {
        // (s/[/]/-/: inside [...] the / is one of the characters)
        const end = pattern && src[i] === "[" ? bracketEnd(src, i) : -1;
        if (end > 0 && !src.slice(i, end).includes("\n")) { s += src.slice(i, end + 1); i = end + 1; continue; }
        if (src[i] === "\\" && i + 1 < src.length) { if (src[i + 1] === d) { s += d; i += 2; continue; } if (src[i + 1] === "n") { s += "\\n"; i += 2; continue; } s += src[i] + src[i + 1]; i += 2; continue; }
        s += src[i]; i++;
      }
      if (src[i] !== d) throw new ShellError("unterminated sed expression");
      i++; return s;
    };
    // Nothing but a ; a } or a new line may follow a command. (s/src/a/b/c/ is a path whose slashes were not escaped, and
    // what comes after the third would be read as a command that deletes or replaces every line.)
    const commandEnds = (c) => {
      while (src[i] === " " || src[i] === "\t") i++;
      if (i < src.length && !/[\n;}#]/.test(src[i])) throw new ShellError(c === "s" ? "unknown option to s: '" + src.slice(i, i + 20).split("\n")[0] + "' (a / inside the text is written \\/, or use another separator: s|a/b|c/d|)" : "extra characters after the command '" + c + "': '" + src.slice(i, i + 20).split("\n")[0] + "'");
    };
    const readAddr = () => {
      if (src[i] === "$") { i++; return { last: true }; }
      if (/[0-9]/.test(src[i])) { let n = ""; while (/[0-9]/.test(src[i])) n += src[i++]; return { line: Number(n) }; }
      if (src[i] === "/" || src[i] === "\\") { let d = "/"; if (src[i] === "\\") { i++; d = src[i]; } i++; let p = readDelim(d, true); let flags = ""; if (src[i] === "I") { flags = "i"; i++; } return { re: toRe(p, flags) }; }
      return null;
    };
    while (i < src.length) {
      while (i < src.length && /[\s;]/.test(src[i])) i++;
      if (i >= src.length) break;
      if (src[i] === "#") { while (i < src.length && src[i] !== "\n") i++; continue; }
      const cmd = { a1: readAddr(), a2: null, neg: false };
      if (cmd.a1 && src[i] === ",") { i++; cmd.a2 = readAddr(); if (!cmd.a2) throw new ShellError("the address after ',' cannot be read, or is not available here; use code_run for it"); }
      // (0,/x/ is a range that /x/ can end on the first line)
      if (cmd.a1 && cmd.a1.line === 0 && !(cmd.a2 && "re" in cmd.a2)) throw new ShellError("there is no line 0: it is only for 0,/regexp/");
      while (src[i] === " ") i++;
      if (src[i] === "!") { cmd.neg = true; i++; while (src[i] === " ") i++; }
      const c = src[i++];
      cmd.c = c;
      if (c === "s") {
        const d = src[i++];
        const pat = readDelim(d, true); let rep = readDelim(d);
        let flags = "", nth = 0, print = false;
        while (i < src.length && /[gipI0-9 ]/.test(src[i])) { const f = src[i++]; if (f === " ") continue; if (f === "g") flags += "g"; else if (f === "i" || f === "I") flags += "i"; else if (f === "p") print = true; else nth = nth * 10 + Number(f); }
        cmd.re = toRe(pat, flags.includes("i") ? "i" : "");
        const refs = rep.replace(/\\([^0-9])/g, "").match(/\\[0-9]/g) || [];
        for (const ref of refs) if (cmd.re && Number(ref[1]) > cmd.re.groups) throw new ShellError("invalid reference " + ref + " in s: its pattern has " + cmd.re.groups + " group(s)" + (extended ? "" : " (without -E a group is written \\(...\\))"));
        cmd.rep = replacement(rep); cmd.nth = nth || 1; cmd.all = flags.includes("g"); cmd.print = print;
        commandEnds(c);
      } else if (c === "y") {
        const letters = () => Array.from(readDelim(d).replace(/\\([\s\S])/g, (all, e) => ({ n: "\n", t: "\t", "\\": "\\" })[e] || all));
        const d = src[i++]; cmd.from = letters(); cmd.to = letters();
        if (cmd.from.length !== cmd.to.length) throw new ShellError("y needs as many characters on its right side as on its left");
        commandEnds(c);
      } else if ("aic".includes(c)) {
        // The text runs to the end of the line, ; and } included. Blanks before it are dropped, unless a \ says where it
        // starts: `a\    return x`, or `a\` with the text on the next line (as many lines as end in a \).
        const blanks = () => { while (src[i] === " " || src[i] === "\t") i++; };
        blanks();
        if (i >= src.length || src[i] === "\n") throw new ShellError("expected \\ after '" + c + "', or the text to put there");
        if (src[i] === "\\") {
          i++;
          const at = i;
          blanks();
          if (src[i] === "\n") i++; else i = at;
        }
        let t = "";
        for (; i < src.length && src[i] !== "\n"; i++) {
          if (src[i] !== "\\") { t += src[i]; continue; }
          i++;
          if (i < src.length) t += src[i] === "n" ? "\n" : src[i] === "t" ? "\t" : src[i];
        }
        cmd.text = t;
      } else if (c === "{" || c === "}") {
        /* blocks are flattened: the address applies to the commands inside */
        open += c === "{" ? 1 : -1;
        if (open < 0) throw new ShellError("a } with no { before it");
        if (c === "}") commandEnds(c);
      } else if (c === undefined || !"dpPqnN=".includes(c)) {
        throw new ShellError(c === undefined ? "a command is missing" : "the command '" + c + "' is not available here; use code_run for it");
      } else commandEnds(c);
      cmds.push(cmd);
    }
    if (open) throw new ShellError("a { is never closed");
    return cmds;
  }
  // `zero` (-z): the lines end in a NUL, so a whole text file is one of them and s/\n/,/g joins its lines.
  function runSed(cmds, text, quiet, zero) {
    const end = zero ? "\0" : "\n";
    const ls = zero ? text.split(end) : lines(text);
    if (zero && ls[ls.length - 1] === "") ls.pop();
    const trailingNl = text.endsWith(end);
    let out = "", last = null, cut = false;
    // A last line that has no newline is written without one, unless something comes after it.
    const put = (s, whole) => { out += (cut ? end : "") + s; cut = !whole; if (whole) out += end; };
    const show = (s, n) => put(s, trailingNl || n < ls.length - 1);
    const found = (re) => { if (!(last = re || last)) throw new ShellError("no previous regular expression"); return last; };
    const active = cmds.map((c) => !!c.a1 && c.a1.line === 0);
    const blockStack = [];
    for (let n = 0; n < ls.length; n++) {
      let line = ls[n];
      let deleted = false, ended = false, after = [];
      const append = () => { for (const t of after.splice(0)) put(t, true); };
      let skipUntil = -1;
      for (let k = 0; k < cmds.length; k++) {
        const c = cmds[k];
        if (skipUntil >= 0) { if (c.c === "{") blockStack.push(1); if (c.c === "}") { if (blockStack.length) blockStack.pop(); else skipUntil = -1; } continue; }
        const matchAddr = (a) => a.last ? n === ls.length - 1 : a.line !== undefined ? n + 1 === a.line : found(a.re).one.test(line);
        let sel = true;
        if (c.a1) {
          if (c.a2) {
            if (active[k]) { sel = true; if (matchAddr(c.a2) || (c.a2.line !== undefined && n + 1 >= c.a2.line)) active[k] = false; }
            else if (matchAddr(c.a1)) { sel = true; active[k] = !(c.a2.line !== undefined && c.a2.line <= n + 1); }
            else sel = false;
          } else sel = matchAddr(c.a1);
        }
        if (c.neg) sel = !sel;
        if (c.c === "}") continue;
        if (!sel) { if (c.c === "{") skipUntil = k; continue; }
        switch (c.c) {
          case "s": {
            // The Nth match, or with g every match from there on.
            // (an empty one right after another match is none: s/x*/-/g gives one - for an x)
            let did = false, count = 0, past = -1;
            line = line.replace(found(c.re).all, (...m) => {
              const at = m[m.length - 2];
              if (m[0] === "" && at === past) return "";
              past = at + m[0].length; count++; if (count < c.nth || (count > c.nth && !c.all)) return m[0];
              did = true; return c.rep(m);
            });
            if (did && c.print) show(line, n);
            break;
          }
          case "y": line = Array.from(line).map((ch) => { const idx = c.from.indexOf(ch); return idx < 0 ? ch : c.to[idx]; }).join(""); break;
          case "d": deleted = true; break;
          case "p": show(line, n); break;
          case "P": put(line.split("\n")[0], true); break;
          case "=": put(String(n + 1), true); break;
          case "a": after.push(c.text); break;
          case "i": put(c.text, true); break;
          // (over a range, once: where the range ends)
          case "c": deleted = true; if (!c.a2 || c.neg || !active[k]) put(c.text, true); break;
          case "q": ended = true; break;
          // (with no line left to read, both end here: the line is shown and what follows in the script is not run)
          case "n": case "N":
            if (n + 1 >= ls.length) { ended = true; break; }
            if (c.c === "n") { if (!quiet) show(line, n); line = ls[++n]; } else line += "\n" + ls[++n];
            append();
            break;
        }
        if (deleted || ended) break;
      }
      if (!deleted && !quiet) show(line, n);
      append();
      if (ended) break;
    }
    return out;
  }
  B("diff", (args, stdin) => {
    const o = opts(args, { withValue: "UC", long: { "unified": "value" } });
    longNames(o.f, { "new-file": "N", "ignore-case": "i", "ignore-all-space": "w", "ignore-space-change": "b", brief: "q", recursive: "r" });
    if (o.a.length !== 2) throw new ShellError("usage: diff [-u] [-q] [-r] [-w] [-i] [-B] file1 file2");
    const [a, b] = o.a;
    // diff -r: the folders' files by name.
    if (fs.isDir(a) && fs.isDir(b)) {
      if (!o.f.r && !o.f.recursive) return R("Common subdirectories: " + a + " and " + b + "\n", "", 0);
      const files = (dir) => fs.walk(dir, false).entries.filter((e) => e.type === "file").map((e) => e.path.slice(resolve(dir).replace(/^\//, "").length).replace(/^\//, ""));
      const fa = files(a), fb = files(b);
      let out = "", err = "", code = 0;
      for (const f of Array.from(new Set(fa.concat(fb))).sort()) {
        if (!o.f.N && !fa.includes(f)) { out += "Only in " + b + ": " + f + "\n"; code = 1; continue; }
        if (!o.f.N && !fb.includes(f)) { out += "Only in " + a + ": " + f + "\n"; code = 1; continue; }
        const sub = builtins.diff(args.filter((x) => x !== a && x !== b && !/^-[a-zA-Z]*r/.test(x)).concat(o.f.N ? ["-N"] : [], o.f.u ? ["-u"] : [], [a.replace(/\/$/, "") + "/" + f, b.replace(/\/$/, "") + "/" + f]), stdin);
        if (sub.code) { out += (o.f.u || o.f.U !== undefined ? "diff -u " : "diff ") + a.replace(/\/$/, "") + "/" + f + " " + b.replace(/\/$/, "") + "/" + f + "\n" + sub.out; code = 1; }
        err += sub.err;
      }
      return R(out, err, code);
    }
    // (-N: a file that is not there is an empty one)
    const gone = (f) => !!o.f.N && f !== "-" && !fs.stat(f);
    const read = (f) => (f === "-" ? stdin || "" : gone(f) ? "" : fs.read(f));
    const asBytes = () => (call("fs.readb64", resolve(a)) !== call("fs.readb64", resolve(b)) ? R("Binary files " + a + " and " + b + " differ\n", "", 1) : R());
    const files = a !== "-" && b !== "-" && fs.isFile(a) && fs.isFile(b);
    let texts;
    try { texts = [read(a), read(b)]; }
    catch (e) { if (files) return asBytes(); return R("", "diff: " + (a !== "-" && !fs.isFile(a) ? a : b) + ": " + fileErr(e) + "\n", 2); }
    if (files && texts.some((t) => t.includes("\u0000"))) return asBytes();
    const ta = lines(texts[0]), tb = lines(texts[1]);
    // A last line without a newline is not the same line as one that has it.
    const bare = texts.map((t) => t !== "" && !t.endsWith("\n"));
    const norm = (line) => { let l = line; if (o.f.w) l = l.replace(/\s+/g, ""); else if (o.f.b) l = l.replace(/\s+/g, " ").trimEnd(); if (o.f.i) l = l.toLowerCase(); return l; };
    const na = ta.map(norm), nb = tb.map(norm);
    if (!o.f.w && !o.f.b) { if (bare[0]) na[na.length - 1] += "\u0000"; if (bare[1]) nb[nb.length - 1] += "\u0000"; }
    const shown = (h) => h[1] + "\n" + ((h[0] === "+" ? bare[1] && h[3] === tb.length - 1 : bare[0] && h[2] === ta.length - 1) ? "\\ No newline at end of file\n" : "");
    if (na.join("\n") === nb.join("\n")) return R("", "", 0);
    if (o.f.q || o.f.brief) return R("Files " + a + " and " + b + " differ\n", "", 1);
    const n = ta.length, m = tb.length;
    if (n * m > 25000000) return R("Files " + a + " and " + b + " differ (too large to diff here)\n", "", 1);
    const lcs = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
    for (let x = n - 1; x >= 0; x--) for (let y = m - 1; y >= 0; y--) lcs[x][y] = na[x] === nb[y] ? lcs[x + 1][y + 1] + 1 : Math.max(lcs[x + 1][y], lcs[x][y + 1]);
    const ops = [];
    let x = 0, y = 0;
    // Removed lines come before added ones within a change, as diff prints them.
    while (x < n || y < m) {
      if (x < n && y < m && na[x] === nb[y]) { ops.push([" ", ta[x], x, y]); x++; y++; }
      else if (x < n && (y >= m || lcs[x + 1][y] >= lcs[x][y + 1])) { ops.push(["-", ta[x], x, y]); x++; }
      else { ops.push(["+", tb[y], x, y]); y++; }
    }
    // Without -u: the classic format (2c2, < old, ---, > new).
    if (!o.f.u && o.f.U === undefined && o.f.unified === undefined) {
      let out = "";
      const range = (from, count) => (count <= 1 ? String(from + (count === 0 ? 0 : 1)) : (from + 1) + "," + (from + count));
      for (let k = 0; k < ops.length;) {
        if (ops[k][0] === " ") { k++; continue; }
        let end = k;
        while (end < ops.length && ops[end][0] !== " ") end++;
        const chunk = ops.slice(k, end);
        const del = chunk.filter((h) => h[0] === "-"), add = chunk.filter((h) => h[0] === "+");
        const aFrom = chunk[0][2], bFrom = chunk[0][3];
        const kind = del.length && add.length ? "c" : del.length ? "d" : "a";
        out += (kind === "a" ? String(aFrom) : range(aFrom, del.length)) + kind + (kind === "d" ? String(bFrom) : range(bFrom, add.length)) + "\n";
        for (const h of del) out += "< " + shown(h);
        if (del.length && add.length) out += "---\n";
        for (const h of add) out += "> " + shown(h);
        k = end;
      }
      return R(out, "", 1);
    }
    const ctx = o.f.U !== undefined ? Number(o.f.U) : o.f.unified !== undefined && o.f.unified !== true ? Number(o.f.unified) : 3;
    let out = "--- " + (gone(a) ? "/dev/null" : a) + "\n+++ " + (gone(b) ? "/dev/null" : b) + "\n";
    for (let k = 0; k < ops.length;) {
      if (ops[k][0] === " ") { k++; continue; }
      let start = Math.max(0, k - ctx), end = k;
      while (end < ops.length) {
        if (ops[end][0] !== " ") { end++; continue; }
        let run = 0; while (end + run < ops.length && ops[end + run][0] === " ") run++;
        if (end + run >= ops.length || run > ctx * 2) { end = Math.min(ops.length, end + ctx); break; }
        end += run;
      }
      const hunk = ops.slice(start, end);
      const aLen = hunk.filter((h) => h[0] !== "+").length, bLen = hunk.filter((h) => h[0] !== "-").length;
      const aStart = hunk[0][2] + (aLen ? 1 : 0), bStart = hunk[0][3] + (bLen ? 1 : 0);
      out += "@@ -" + aStart + "," + aLen + " +" + bStart + "," + bLen + " @@\n";
      for (const h of hunk) out += h[0] + shown(h);
      k = end;
    }
    return R(out, "", 1);
  }, "diff [-u] [-q] [-r] [-N] file1 file2");

  /* ----- network (through OAIY's network gate) ----- */
  function fetchVia(url, o) {
    const req = { url: url, method: o.method || "GET", headers: o.headers || {}, body: o.body === undefined ? null : o.body };
    if (o.saveTo) req.save_to = resolve(o.saveTo);
    // (a page that says 404 is not written over the file it was asked for)
    if (o.okOnly) req.ok_only = true;
    return callJson("net.fetch", req);
  }
  B("curl", (args, stdin) => {
    const o = opts(args, { withValue: "oXHdAuwem", long: { data: "value", "data-raw": "value", "data-binary": "value", json: "value", header: "value", output: "value", request: "value", "user-agent": "value", "max-time": "value", "connect-timeout": "value", "write-out": "value", "retry": "value", referer: "value", "retry-delay": "value", "retry-max-time": "value", url: "value" } });
    const f = o.f;
    longNames(f, { fail: "f", silent: "s", "show-error": "S", include: "i", head: "I", "remote-name": "O", output: "o", request: "X" });
    // (what is sent and what is kept are not guessed at: a form, a cookie or a query it cannot send is an error)
    onlyFlags(f, "oXHdAwemsSLfiIOkgNRv#46", ["data", "data-raw", "data-binary", "json", "header", "output", "request", "user-agent", "max-time", "connect-timeout", "write-out", "retry", "retry-delay", "retry-max-time", "retry-all-errors", "retry-connrefused",
      "referer", "url", "fail", "fail-with-body", "silent", "show-error", "include", "head", "remote-name", "location", "insecure", "compressed", "progress-bar", "no-progress-meter", "no-buffer", "globoff", "http1.1", "http2", "ipv4", "ipv6", "verbose", "tlsv1.2", "remote-time"]);
    const urls = (o.all.url || []).concat(o.a), url = urls[0];
    if (!url) throw new ShellError("no URL specified");
    if (urls.length > 1) throw new ShellError("one URL at a time is fetched here; run curl for each");
    const headers = {};
    const addHeader = (h) => { const idx = h.indexOf(":"); if (idx > 0) headers[h.slice(0, idx).trim().toLowerCase()] = h.slice(idx + 1).trim(); };
    for (let i = 0; i < args.length; i++) if (args[i] === "-H" || args[i] === "--header") addHeader(args[i + 1]); else if (args[i].startsWith("--header=")) addHeader(args[i].slice(9)); else if (/^-H./.test(args[i])) addHeader(args[i].slice(2));
    if (f.A || f["user-agent"]) headers["user-agent"] = f.A || f["user-agent"];
    // (-d a=1 -d b=2 is one body, a=1&b=2)
    const parts = ["d", "data", "data-raw", "data-binary"].reduce((all, k) => all.concat((o.all[k] || []).map((text) => (k === "data-raw" || !text.startsWith("@") ? text : text === "@-" ? stdin || "" : fs.read(text.slice(1))))), []);
    let body = parts.length ? parts.join("&") : undefined;
    if (f.json !== undefined) { body = f.json; headers["content-type"] = headers["content-type"] || "application/json"; headers.accept = headers.accept || "application/json"; if (body.startsWith("@")) body = body === "@-" ? stdin : fs.read(body.slice(1)); }
    let method = f.X || (f.I ? "HEAD" : (body !== undefined ? "POST" : "GET"));
    if (body !== undefined && !headers["content-type"]) headers["content-type"] = "application/x-www-form-urlencoded";
    let saveTo = f.o;
    if (f.O) saveTo = baseName(url.replace(/[?#].*$/, "")) || "index.html";
    let r;
    try { r = fetchVia(url, { method: method, headers: headers, body: body, saveTo: saveTo === "-" ? undefined : saveTo, okOnly: !!f.f }); }
    catch (e) { return R("", f.s && !f.S ? "" : "curl: " + errText(e) + "\n", 6); }
    const failed = r.status >= 400 && (f.f || f["fail-with-body"]);
    let out = "";
    if (f.i || f.I) { out += "HTTP/1.1 " + r.status + " " + (r.status_text || "") + "\n"; for (const k of Object.keys(r.headers || {})) out += k + ": " + r.headers[k] + "\n"; out += "\n"; }
    if (!f.I && (saveTo === undefined || saveTo === "-") && !(failed && f.f)) out += r.body;
    let err = "";
    if (r.truncated) err += "curl: response truncated at the sandbox's size limit\n";
    const wout = f.w || f["write-out"];
    if (wout) out += unescapeEcho(String(wout).replace(/%\{http_code\}/g, String(r.status)).replace(/%\{url_effective\}/g, r.url || url).replace(/%\{size_download\}/g, String(r.saved_bytes !== undefined ? r.saved_bytes : (r.body || "").length)));
    if (failed) return R(out, (f.s && !f.S) ? "" : "curl: (22) The requested URL returned error: " + r.status + "\n", 22);
    return R(out, err, 0);
  }, "curl [-sSLfiIO] [-o file] [-X method] [-H 'k: v'] [-d data|--json data] url   (through the network gate)");
  B("wget", (args) => {
    const o = opts(args, { withValue: "OPUTt", long: { "output-document": "value", "directory-prefix": "value", header: "value", "user-agent": "value", timeout: "value", tries: "value" } }), f = o.f;
    longNames(f, { "output-document": "O", "directory-prefix": "P", "user-agent": "U", quiet: "q", "continue": "c" });
    onlyFlags(f, "OPUTtqncvS46", ["output-document", "directory-prefix", "header", "user-agent", "timeout", "tries", "quiet", "continue", "no-clobber", "no-verbose", "verbose", "no-check-certificate", "show-progress", "progress", "server-response"]);
    const url = o.a[0];
    if (!url) throw new ShellError("missing URL");
    if (o.a.length > 1) throw new ShellError("one URL at a time is fetched here; run wget for each");
    const headers = f.U ? { "user-agent": f.U } : {};
    for (const h of o.all.header || []) headers[h.split(":")[0].toLowerCase()] = h.split(":").slice(1).join(":").trim();
    let dest = f.O;
    if (dest === undefined) {
      const name = dest = (f.P ? f.P.replace(/\/$/, "") + "/" : "") + (baseName(url.replace(/^[a-z]+:\/\/[^/]*\/?|[?#].*$/gi, "")) || "index.html");
      if (fs.stat(dest) && (f["no-clobber"] || (f.n && f.c))) return R("", "File '" + dest + "' already there; not retrieving.\n");
      // (a file of that name is not written over without -O: the new one is name.1)
      for (let n = 1; !f.c && fs.stat(dest); n++) dest = name + "." + n;
    }
    let r;
    try { r = fetchVia(url, { okOnly: true, saveTo: dest === "-" ? undefined : dest, headers: headers }); }
    catch (e) { return R("", "wget: " + errText(e) + "\n", 4); }
    if (r.status >= 400) return R("", "wget: server returned " + r.status + "\n", 8);
    if (dest === "-") return R(r.body);
    return R("", o.f.q ? "" : "saved '" + dest + "' (" + (r.saved_bytes || 0) + " bytes)\n", 0);
  }, "wget [-q] [-O file] url   (through the network gate)");

  /* ----- programs: JavaScript and Python on Zipp ----- */
  // python -m NAME: a module of the project (NAME.py, or NAME/__main__.py for
  // a package, from the working folder), or one of the standard ones that
  // have a command-line use here.
  function pythonModule(name, args, stdin) {
    if (!name) return R("", "python: -m needs a module name\n", 2);
    const path = name.replace(/\./g, "/");
    for (const f of [path + ".py", path + "/__main__.py"]) if (fs.isFile(f)) return runExternal("python", { file: f }, args, stdin);
    if (name === "json.tool") {
      const src = "import json, sys\nargs = [a for a in sys.argv[1:] if not a.startswith('-')]\ntext = open(args[0]).read() if args else sys.stdin.read()\nout = json.dumps(json.loads(text), indent=None if '--compact' in sys.argv else 4, sort_keys='--sort-keys' in sys.argv, ensure_ascii='--no-ensure-ascii' not in sys.argv)\nif len(args) > 1:\n    open(args[1], 'w').write(out + '\\n')\nelse:\n    print(out)\n";
      return runExternal("python", { source: src }, args, stdin);
    }
    if (name === "py_compile" || name === "compileall") {
      const files = args.filter((a) => !a.startsWith("-"));
      return runExternal("python", { source: "import sys\nfor f in sys.argv[1:]:\n    compile(open(f).read(), f, 'exec')\n" }, files, stdin);
    }
    if (/^(pip|venv|http\.server|ensurepip|idlelib|tkinter)$/.test(name)) return R("", "python: -m " + name + " is not available in the sandbox (no processes, packages or servers here)\n", 1);
    return R("", "python: No module named " + name + " (looked for " + path + ".py and " + path + "/__main__.py from " + state.cwd + ")\n", 1);
  }
  function scriptRunner(lang) {
    return (args, stdin) => {
      // python -m NAME: everything after NAME is the module's own arguments.
      if (lang === "python") {
        const at = args.findIndex((a) => a === "-m" || (a.startsWith("-m") && a.length > 2));
        const firstOperand = args.findIndex((a) => !a.startsWith("-"));
        if (at >= 0 && (firstOperand < 0 || at < firstOperand || args[at] !== "-m" || firstOperand === at + 1)) {
          const name = args[at] === "-m" ? args[at + 1] : args[at].slice(2);
          return pythonModule(name, args.slice(args[at] === "-m" ? at + 2 : at + 1), stdin);
        }
      }
      const o = opts(args, { withValue: lang === "python" ? "cmWX" : "ep", stopAtOperand: true });
      // (flags that name another program to run, or ask for this one not to be run)
      const odd = lang === "js" ? ["c", "check", "r", "require", "import", "loader"].find((k) => o.f[k] !== undefined) : undefined;
      if (odd) throw new ShellError((odd.length > 1 ? "--" : "-") + odd + " is not available here" + (/^c/.test(odd) ? ": a file's syntax cannot be checked without running it" : ""));
      if (lang === "js" && (o.f.e !== undefined || o.f.p !== undefined)) return runExternal("js", { source: o.f.e !== undefined ? o.f.e : "console.log(" + o.f.p + ")" }, o.a, stdin);
      if (lang === "python" && o.f.c !== undefined) return runExternal("python", { source: o.f.c }, o.a, stdin);
      if (o.f.v || o.f.V || o.f.version) return R(lang === "js" ? "v22.0.0-zipp (OAIY sandbox)\n" : "Python 3.13 (zipp, OAIY sandbox)\n");
      if (lang === "python" && o.f.m) return pythonModule(o.f.m === true ? o.a.shift() : o.f.m, o.a, stdin);
      if (!o.a.length || o.a[0] === "-") {
        if (stdin) return runExternal(lang, { source: stdin }, o.a.slice(1), "");
        return R("", (lang === "js" ? "node" : "python") + ": the sandbox has no interactive REPL; pass a file, " + (lang === "js" ? "-e CODE" : "-c CODE") + ", or pipe code in\n", 2);
      }
      return runExternal(lang, { file: o.a[0] }, o.a.slice(1), stdin);
    };
  }
  B("node js nodejs deno bun", scriptRunner("js"), "node|js FILE [args] | -e CODE      (JavaScript on Zipp: fs, path, fetch)");
  B("python python3 py", scriptRunner("python"), "python FILE [args] | -c CODE      (Python on Zipp; `import coder` for files/fetch)");
  B("sh bash zsh", (args, stdin) => {
    // bash -eu script.sh, bash -o pipefail -c '...', bash -n script.sh
    const flags = [];
    let i = 0, command = false, checks = false, piped = false;
    for (; i < args.length && /^[-+]./.test(args[i]); i++) {
      const a = args[i];
      if (a === "--") { i++; break; }
      if (a.startsWith("--")) { if (!["--norc", "--noprofile", "--login", "--posix", "--noediting"].includes(a)) throw new ShellError(a + " is not available here"); continue; }
      if (a.includes("c")) command = true;
      if (a.includes("n")) checks = true;
      if (a.includes("s")) piped = true;
      const letters = a.replace(/[cnsilxvo]/g, "");
      if (letters.length > 1) flags.push(letters);
      if (a.endsWith("o")) { const name = args[++i]; if (name === "noexec") checks = true; else flags.push(a[0] + "o", name); }
    }
    const rest = args.slice(i);
    let text = stdin || "", name, own = [];
    // sh -c 'commands' NAME ARG...: the first word after the commands is $0
    if (command) { if (!rest.length) throw new ShellError("-c: option requires an argument"); text = rest[0]; name = rest[1]; own = rest.slice(2); }
    else if (rest.length && !piped) {
      name = rest[0]; own = rest.slice(1);
      try { text = fs.read(name); } catch (e) { return R("", "sh: " + name + ": " + fileErr(e) + "\n", 127); }
    } else { own = rest; stdin = ""; drained(text); }
    if (checks) {
      // (-n reads the script and runs nothing of it)
      try { parse(text); return R(); } catch (e) { return R("", (name || "sh") + ": " + errText(e) + "\n", 2); }
    }
    return runNestedShell(text, own, stdin, name, flags);
  }, "sh|bash [-eu] [-o pipefail] FILE | -c 'commands' | -n FILE (checks its syntax)");
  B("source .", (args, stdin) => {
    if (!args.length) throw new ShellError("filename argument required");
    const saved = positional;
    if (args.length > 1) positional = args.slice(1);
    // (a return in it ends the file, not what called it)
    try { return runSource(fs.read(args[0]), stdin); }
    catch (e) { if (e instanceof ReturnCtl) return carried(e, e.code); throw e; }
    finally { positional = saved; }
  });
  B("eval", (args, stdin) => runSource(args.join(" "), stdin));
  B("time", (args, stdin) => { const t0 = Date.now(); const r = runArgv(args, stdin); r.err += "\nreal\t" + ((Date.now() - t0) / 1000).toFixed(3) + "s\n"; return r; });
  B("timeout", (args, stdin) => { const o = opts(args, { withValue: "sk", stopAtOperand: true }); return runArgv(o.a.slice(1), stdin); });
  B("nohup nice", (args, stdin) => runArgv(args.filter((a, i) => !(i === 0 && a.startsWith("-"))), stdin));
  for (const name of ["npm", "npx", "yarn", "pnpm", "cargo", "rustc", "go", "make", "cmake", "gcc", "g++", "clang", "java", "javac", "dotnet", "docker", "kubectl", "ssh", "scp", "sudo", "apt", "apt-get", "brew", "powershell", "pwsh", "cmd", "code"]) {
    builtins[name] = () => R("", name + ": not available in the sandbox shell (there are no real processes here). Do the work with the built-in commands, node/js, python, or the file tools.\n", 127);
  }
  if (typeof __shell_tools === "function") {
    __shell_tools({
      B: B, R: R, fs: fs, opts: opts, lines: lines, unlines: unlines, inputsOf: inputsOf, call: call, callJson: callJson,
      errText: errText, resolve: resolve, display: display, baseName: baseName, dirName: dirName, ShellError: ShellError,
      state: state, runArgv: runArgv, runSource: runSource, expandString: expandString, globToRegex: globToRegex,
      makeRegex: makeRegex, builtins: builtins, arith: arith, fmtSize: fmtSize, fmtDate: fmtDate, normPath: normPath,
      posixClasses: posixClasses, bracketEnd: bracketEnd, unescapeEcho: unescapeEcho, fileErr: fileErr, onlyFlags: onlyFlags, longNames: longNames, wholeLines: wholeLines,
      wholeText: wholeText, shortestText: shortestText, numberText: numberText, padText: padText, drained: drained,
    });
  }
  B("let", (args) => { let v = "0"; for (const a of args) v = arith(a); return R("", "", Number(v) !== 0 ? 0 : 1); }, "let EXPR...   (arithmetic, like (( )))");
  B("expr", (args) => {
    // expr: arithmetic, comparison and string operations on separate words.
    let k = 0;
    const isNum = (v) => /^-?\d+$/.test(String(v));
    function prim() {
      const t = args[k++];
      if (t === undefined) throw new ShellError("syntax error: missing argument");
      if (t === "(") { const v = or(); if (args[k] !== ")") throw new ShellError("syntax error: expected )"); k++; return v; }
      if (t === "length") return String(String(prim()).length);
      if (t === "substr") { const str = String(prim()), pos = Number(prim()), len = Number(prim()); return str.substr(pos - 1, len); }
      if (t === "index") { const str = String(prim()), chars = String(prim()); let best = 0; for (const c of chars) { const i = str.indexOf(c); if (i >= 0 && (best === 0 || i + 1 < best)) best = i + 1; } return String(best); }
      if (t === "match") { const str = String(prim()), re = String(prim()); return matchRe(str, re); }
      return t;
    }
    function matchRe(str, re) {
      const m = new RegExp("^(?:" + posixClasses(breToEre(re)) + ")", "s").exec(str);
      if (!m) return /\\\(/.test(re) ? "" : "0";
      return m.length > 1 ? (m[1] === undefined ? "" : m[1]) : String(m[0].length);
    }
    function colon() { let a = prim(); while (args[k] === ":") { k++; a = matchRe(String(a), String(prim())); } return a; }
    function mul() { let a = colon(); while (["*", "/", "%"].includes(args[k])) { const op = args[k++]; const b = colon(); if (!isNum(a) || !isNum(b)) throw new ShellError("non-integer argument"); if (op !== "*" && Number(b) === 0) throw new ShellError("division by zero"); a = String(op === "*" ? Number(a) * Number(b) : op === "/" ? Math.trunc(Number(a) / Number(b)) : Number(a) % Number(b)); } return a; }
    function add() { let a = mul(); while (["+", "-"].includes(args[k])) { const op = args[k++]; const b = mul(); if (!isNum(a) || !isNum(b)) throw new ShellError("non-integer argument"); a = String(op === "+" ? Number(a) + Number(b) : Number(a) - Number(b)); } return a; }
    function cmp() { let a = add(); while (["=", "==", "!=", "<", "<=", ">", ">="].includes(args[k])) { const op = args[k++]; const b = add(); const both = isNum(a) && isNum(b); const x = both ? Number(a) : String(a), y = both ? Number(b) : String(b); const r = op === "=" || op === "==" ? x === y : op === "!=" ? x !== y : op === "<" ? x < y : op === "<=" ? x <= y : op === ">" ? x > y : x >= y; a = r ? "1" : "0"; } return a; }
    function and() { let a = cmp(); while (args[k] === "&") { k++; const b = cmp(); a = a !== "" && a !== "0" && b !== "" && b !== "0" ? a : "0"; } return a; }
    function or() { let a = and(); while (args[k] === "|") { k++; const b = and(); a = a !== "" && a !== "0" ? a : b; } return a; }
    const v = or();
    if (k < args.length) throw new ShellError("syntax error: unexpected argument '" + args[k] + "'");
    return R(v + "\n", "", v === "" || v === "0" ? 1 : 0);
  }, "expr ARG OP ARG   (arithmetic, comparisons, length/substr/index/match, STR : RE)");
  B("pushd", (args) => {
    const dir = args[0];
    if (dir === undefined) { if (!state.dirstack.length) return R("", "pushd: no other directory\n", 1); const top = state.dirstack.shift(); state.dirstack.unshift(state.cwd); state.cwd = top; }
    else { const abs = resolve(dir); if (!fs.isDir(abs)) return R("", "pushd: " + dir + ": No such directory\n", 1); state.dirstack.unshift(state.cwd); state.oldpwd = state.cwd; state.cwd = abs; }
    return R([state.cwd].concat(state.dirstack).join(" ") + "\n");
  }, "pushd DIR / popd / dirs");
  B("popd", () => {
    if (!state.dirstack.length) return R("", "popd: directory stack empty\n", 1);
    state.oldpwd = state.cwd; state.cwd = state.dirstack.shift();
    return R([state.cwd].concat(state.dirstack).join(" ") + "\n");
  });
  B("dirs", (args) => R((args.includes("-v") ? [state.cwd].concat(state.dirstack).map((d, i) => " " + i + "  " + d).join("\n") : [state.cwd].concat(state.dirstack).join(" ")) + "\n"));
  B("trap", (args) => {
    if (!args.length || args[0] === "-p") return R(Object.keys(state.traps).map((sig) => "trap -- '" + state.traps[sig] + "' " + sig).join("\n") + (Object.keys(state.traps).length ? "\n" : ""));
    if (args[0] === "-l") return R(" 1) SIGHUP  2) SIGINT  3) SIGQUIT 15) SIGTERM\n");
    const action = args[0];
    for (const raw of args.slice(1)) {
      const sig = raw.replace(/^SIG/, "") === "0" ? "EXIT" : raw.replace(/^SIG/, "");
      if (action === "-" || action === "") delete state.traps[sig]; else state.traps[sig] = action;
    }
    return R();
  }, "trap 'commands' EXIT   (runs when the command line finishes; signals do not happen here)");
  B("getopts", (args) => {
    if (args.length < 2) return R("", "getopts: usage: getopts optstring name [arg ...]\n", 2);
    const spec = args[0], name = args[1];
    const list = args.length > 2 ? args.slice(2) : positional;
    let ind = Number(state.env.OPTIND || 1);
    if (ind === 1 && state.optpos < 1) state.optpos = 1;
    const silent = spec.startsWith(":");
    const arg = list[ind - 1];
    if (arg === undefined || arg === "--" || !arg.startsWith("-") || arg === "-") {
      if (arg === "--") state.env.OPTIND = String(ind + 1);
      state.env[name] = "?";
      state.optpos = 1;
      return R("", "", 1);
    }
    const ch = arg[state.optpos];
    let err = "";
    const at = spec.indexOf(ch);
    const advance = () => { state.optpos++; if (state.optpos >= arg.length) { ind++; state.optpos = 1; } };
    if (at < 0 || ch === ":") {
      state.env[name] = "?";
      if (silent) state.env.OPTARG = ch; else { delete state.env.OPTARG; err = "sandbox-sh: illegal option -- " + ch + "\n"; }
      advance();
    } else if (spec[at + 1] === ":") {
      if (state.optpos + 1 < arg.length) { state.env.OPTARG = arg.slice(state.optpos + 1); ind++; state.optpos = 1; }
      else if (list[ind] !== undefined) { state.env.OPTARG = list[ind]; ind += 2; state.optpos = 1; }
      else {
        if (silent) { state.env[name] = ":"; state.env.OPTARG = ch; } else { state.env[name] = "?"; err = "sandbox-sh: option requires an argument -- " + ch + "\n"; }
        ind++; state.optpos = 1;
        state.env.OPTIND = String(ind);
        return R("", err, 0);
      }
      state.env[name] = ch;
    } else {
      state.env[name] = ch;
      delete state.env.OPTARG;
      advance();
    }
    state.env.OPTIND = String(ind);
    return R("", err, 0);
  }, "getopts OPTSTRING NAME [ARGS]");
  B("less more most pager", (args, stdin) => builtins.cat(args.filter((a) => !a.startsWith("-") && !a.startsWith("+")), stdin));
  for (const name of ["vi", "vim", "nvim", "nano", "emacs", "pico", "ed"]) {
    builtins[name] = () => R("", name + ": there is no interactive editor here. Write files with cat > file <<'EOF' ... EOF, change them with sed -i or patch, or use the agent's file tools.\n", 127);
  }
  B("help", () => R(
    "OAIY sandbox shell — emulated on the Zipp VM, confined to the project folder (/ is the project root).\n" +
    "Syntax: pipes |, && ||, ;, redirects > >> < 2> 2>&1 &>, heredocs <<EOF, $VAR ${VAR:-x} $(cmd) $((1+2)), globs * ? ** [..],\n" +
    "        if/elif/else/fi, for x in ...; do ...; done, while/until, case, functions, subshells ( ).\n" +
    "Commands:\n  " + helpText.join("\n  ") + "\n" +
    "Also: true false test [ [[ export unset env set read shift exit break continue source eval xargs basename dirname realpath stat du\n" +
    "      rev tac nl seq yes diff cmp base64 whoami uname sleep time rmdir sort uniq cut tr sed awk tee\n" +
    "Programs: node/js FILE (require, ESM, node_modules), python FILE / -m MODULE / -c CODE (stdlib subset), sh FILE.\n" +
    "git works on a local repository in .git/ (no remotes); jq, patch, tar/zip/gzip, checksums and bc are built in.\n" +
    "Network commands go through OAIY's network gate (/internet). Package managers and compilers (npm install, cargo, gcc, ...) are not available here.\n"
  ), "help");

  /* ---------------- run ---------------- */
  // How the command line ended, from what it threw: an exit (with what was printed before it), a return or a break
  // outside a function or a loop, or an error.
  function ended(e) {
    if (e instanceof ShellExit || e instanceof ReturnCtl) return carried(e, e.code);
    if (e instanceof LoopCtl) return carried(e, 0);
    // (what ran before the error is said too, or it would look as if nothing had been done)
    return accResult(add(add(Acc(), carried(e, 0)), R("", "sandbox-sh: " + errText(e) + "\n")), 2);
  }
  let result;
  try {
    const src = String(input.command || "");
    const stdin = typeof input.stdin === "string" ? input.stdin : "";
    result = feeding(stdin, () => runSource(src, stdin));
  } catch (e) { result = ended(e); }
  result = exitTrap(result);
  // (what $(...) said on stderr outside any command is said first, as it came before the output)
  const extraErr = stderrSink.join("");
  const all = add(add(Acc(), R("", extraErr)), result);
  const cap = (s) => (s.length > MAX_STREAM ? s.slice(0, MAX_STREAM) + "\n[output truncated at " + MAX_STREAM + " characters]\n" : s);
  return JSON.stringify({ stdout: cap(all.out), stderr: cap(all.err), order: all.seq, exit_code: result.code, cwd: state.cwd, env: state.env });
})();
