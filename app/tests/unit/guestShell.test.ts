// The sandbox's shell, command by command: what it prints, its exit code, and the project's files afterwards. The
// answers are those of bash 5.2 and the GNU tools for the same line; where the shell has less than they do, the error
// that says so. Every line runs on Node's JavaScript and, where it is installed, on Zipp, which the app runs it on.
import { describe, expect, it } from 'vitest';
import { HAVE_ZIPP, filesOf, project, shell, type ShellOptions } from './guestShell';

type Files = Record<string, string>;
interface Case {
  /** The command line. */
  run: string;
  /** The project's files, where they are not the ones in FILES. */
  files?: Files;
  out?: string;
  /** Part of what is said on stderr; none is expected when this is left out. */
  err?: string;
  code?: number;
  /** The files that must be there afterwards, all of them: null for a file the command removed. */
  after?: Record<string, string | null>;
}

const FILES: Files = {
  'a.js': 'one\ntwo\n',
  'b.tmp': 't\n',
  'keep/c.js': 'three\n',
  'keep/x.tmp': 'mine\n',
  'nums': '1\n2\n',
  'more': '3\n4\n',
  't.csv': 'name,qty\nb,10\na,9\nc,100\n',
};

const SECTIONS: Record<string, Case[]> = {
  'find acts only on what its expression picked': [
    { run: "find . -name '*.js' -o -name '*.tmp' -delete", after: { 'b.tmp': null, 'keep/x.tmp': null } },
    { run: "find . -path ./keep -prune -o -name '*.tmp' -delete; find . -path ./keep -prune -o -type f -print | sort", out: './a.js\n./more\n./nums\n./t.csv\n', after: { 'b.tmp': null } },
    { run: "find . -name '*.js' -o -name '*.tmp' | sort", out: './a.js\n./b.tmp\n./keep/c.js\n./keep/x.tmp\n' },
    { run: "find . -name '*.js' -print -o -name '*.tmp' | sort; find . \\( -name '*.js' -o -name nums \\) -print | sort", out: './a.js\n./keep/c.js\n./a.js\n./keep/c.js\n./nums\n' },
    { run: 'find keep -type d -delete', err: 'keep', code: 1, after: {} },
    { run: 'find keep -delete', after: { 'keep/c.js': null, 'keep/x.tmp': null } },
    { run: "find . -name '*.js' -exec grep -q two {} \\; -print; find . -name '*.js' -exec sh -c 'echo \"got $1\"' _ {} \\; | sort", out: './a.js\ngot ./a.js\ngot ./keep/c.js\n' },
    { run: 'find . -name', err: "missing argument to '-name'", code: 2, after: {} },
    { run: "find . -size huge -delete", err: 'huge', code: 2, after: {} },
  ],
  'cp and mv never put a file in the place of a folder that is not there': [
    { run: 'mkdir out; echo second > keep/a.js; mv a.js keep/a.js out', err: 'will not overwrite', code: 1, after: { 'a.js': null, 'out/a.js': FILES['a.js'], 'keep/a.js': 'second\n' } },
    { run: 'mkdir out; echo second > keep/a.js; cp a.js keep/a.js out', err: 'will not overwrite', code: 1, after: { 'out/a.js': FILES['a.js'], 'keep/a.js': 'second\n' } },
    { run: 'mv a.js out/; mv b.tmp out/', err: 'out/', code: 1, after: {} },
    { run: 'cp a.js backup/ && cp b.tmp backup/', err: 'backup/', code: 1, after: {} },
    { run: 'cp a.js b.tmp nowhere', err: 'nowhere', code: 1, after: {} },
    { run: 'mkdir out; mv a.js out/; cp b.tmp out/; mv keep kept/', after: { 'a.js': null, 'out/a.js': FILES['a.js'], 'out/b.tmp': 't\n', 'keep/c.js': null, 'keep/x.tmp': null, 'kept/c.js': 'three\n', 'kept/x.tmp': 'mine\n' } },
  ],
  'sed keeps the text it is given, and a backup when asked': [
    { run: "sed -i '1c let a = 2;' a.js; sed -i '/t/a   margin: 0;' b.tmp", after: { 'a.js': 'let a = 2;\ntwo\n', 'b.tmp': 't\nmargin: 0;\n' } },
    { run: "sed -i '2a\\    return x' a.js; sed '1a foo(); bar();' b.tmp; sed '1i\\\nfirst\\\nsecond' b.tmp", out: 't\nfoo(); bar();\nfirst\nsecond\nt\n', after: { 'a.js': 'one\ntwo\n    return x\n' } },
    { run: "sed -i.bak 's/one/ONE/' a.js; sed --in-place=.old 's/t/T/' keep/x.tmp b.tmp; sed -ni.k '1p' nums", after: { 'a.js': 'ONE\ntwo\n', 'a.js.bak': FILES['a.js'], 'b.tmp': 'T\n', 'b.tmp.old': 't\n', 'keep/x.tmp.old': 'mine\n', nums: '1\n', 'nums.k': '1\n2\n' } },
    { run: "sed '2,3c X' <<< $'1\\n2\\n3\\n4'; sed -n '1p;$p' nums more; sed 's/o/&&/;s/\\(t\\)w/\\U\\1\\E&/' a.js", out: '1\nX\n4\n1\n4\noone\nTtwoo\n' },
    { run: "sed -z 's/\\n/,/g' nums; sed '/one/s//ONE/;s/n*$/$1/' a.js; sed 's/a/b/2g' <<< aaa", out: '1,2,ONE$1\ntwo$1\nabb\n' },
    { run: "sed -i 's/a/b/' nope; echo $?; sed '/t/b end' b.tmp", out: '2\n', err: "sed: can't read nope: No such file or directory\nsed: the command 'b' is not available here; use code_run for it", code: 2, after: {} },
  ],
  'grep takes every -e, --include, --exclude and --exclude-dir': [
    { run: 'grep -e one -e two a.js; grep -c -e one -e two a.js; grep -o -e o -e t a.js | sort | uniq -c | tr -s " "', out: 'one\ntwo\n2\n 2 o\n 1 t\n' },
    // (braces in quotes are opened too, which grep itself does not do: it is how both are often asked for)
    { run: "grep -rl --include='*.js' --include='*.tmp' t . | sort; grep -rc --include='*.{js,tmp}' t . | sort", out: 'a.js\nb.tmp\nkeep/c.js\na.js:1\nb.tmp:1\nkeep/c.js:1\nkeep/x.tmp:0\n' },
    { run: "grep -r --exclude='*.tmp' --exclude='*.csv' -h '[a-z]' . | sort; grep -rv --exclude='*.tmp' --exclude='*.csv' -h '[0-9]' . | sort", out: 'one\nthree\ntwo\none\nthree\ntwo\n' },
    { run: 'grep -rn --exclude-dir=keep --exclude-dir=lib t . | sort; grep -rc --exclude-dir=keep one . | grep keep; grep -rl t keep | sort', out: 'a.js:2:two\nb.tmp:1:t\nt.csv:1:name,qty\nkeep/c.js\n' },
    { run: 'grep -L one a.js b.tmp; grep one nope a.js; echo $?; grep --ignore-case --line-number ONE a.js', out: 'b.tmp\na.js:one\n2\n1:one\n', err: 'grep: nope: No such file or directory' },
  ],
  'conditions take the branch bash takes': [
    { run: 'if [[ -f a.js && -f nums ]]; then echo yes; else echo no; fi; [[ -f nope || -d keep ]] && echo or; [[ 5 > 3 ]] && echo more', out: 'yes\nor\nmore\n', after: {} },
    { run: 'x=foobar; [[ $x =~ ^(foo|baz)(b.r)$ ]] && echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"; [[ "a b" =~ ^(a b)$ ]] && echo blanks; re="^[0-9]+$"; [[ 42 =~ $re ]] && echo num', out: 'foo bar\nblanks\nnum\n' },
    { run: 'f=a.js; [[ $f == *.js ]] && echo glob; [[ $f == "*.js" ]] || echo quoted; case "*" in "a"|"*") echo star;; esac; case abc in "*") echo no;; a*) echo pattern;; esac', out: 'glob\nquoted\nstar\npattern\n' },
    { run: 'set -e; if grep -q zzz a.js; then echo found; fi; ! true; while read -r l; do echo $l; done < nums; false || echo or; echo after', out: '1\n2\nor\nafter\n' },
    { run: 'set -euo pipefail; f() { false; echo inside; }; f || true; x=$(false) || echo caught; cat nope | wc -l; echo never', out: 'inside\ncaught\n0\n', err: 'cat: nope: No such file or directory', code: 1 },
    { run: '[ x -eq 1 ]; echo $?; [ -f a.js -a -d keep ] && echo both', out: '2\nboth\n', err: 'integer expression expected' },
  ],
  '${...} in all its forms': [
    { run: 'a=1; echo ${x:-${a}} "${x:-${y:-${z:-deep}}}" "${x:-$(echo ran)}" "${x:-"q w"}"', out: '1 deep ran q w\n' },
    { run: 'n=Hello.world; echo ${n^^} ${n,,} ${n,} "${n: -5}" ${n:0:-6} ${#n} ${n/o*w/_} ${n//[lo]/} ${n/%world/all}', out: 'HELLO.WORLD hello.world hello.world world Hello 11 Hell_orld He.wrd Hello.all\n' },
    { run: 'p=/a/b/file.tar.gz; echo "${p##*/} ${p%/*} ${p%%.*} ${p#"/a"/}"; a=(x.js y.js); echo "${a[@]%.js}" ${#a[@]} "${a[@]:1}"; set -- 1 2 3; printf "<%s>" "${@:2}"', out: 'file.tar.gz /a/b /a/b/file b/file.tar.gz\nx y 2 y.js\n<2><3>' },
    { run: 'echo before; echo ${user.name}; echo after', out: 'before\n', err: '${user.name}: bad substitution', code: 2 },
    { run: "cat > f.js <<E\nconst s = \\`\\${x} \\\\n \\$5\\`; // $((1+2))\nE\ncat > g.js <<'E'\nconst s = `${x} \\n`;\nE", after: { 'f.js': 'const s = `${x} \\n $5`; // 3\n', 'g.js': 'const s = `${x} \\n`;\n' } },
    { run: "printf 'x,,z\\n' | while IFS=, read -r a b c; do echo \"[$a][$b][$c]\"; done; IFS=$'\\n'; for l in $(printf 'a b\\nc'); do echo \"<$l>\"; done; f() { local n=2; }; n=1; f; echo $n", out: '[x][][z]\n<a b>\n<c>\n1\n' },
  ],
  'a redirect that fails, fails alone': [
    { run: 'echo one; echo two > nodir/x; echo "three $?"', out: 'one\nthree 1\n', err: 'nodir/x: No such file or directory', after: {} },
    { run: 'cat < nope || echo fallback; echo after; rm -r keep > nodir/log; echo x > keep', out: 'fallback\nafter\n', err: 'nope: No such file or directory', code: 1, after: {} },
    { run: 'echo a; echo $((1/0)); echo b', out: 'a\n', err: 'division by 0', code: 2 },
  ],
  "sort orders by each key as it asks": [
    { run: 'sort -t, -k2,2nr t.csv', out: 'c,100\nb,10\na,9\nname,qty\n' },
    { run: "printf 'a 2\\nb 2\\nc 1\\n' | sort -k2,2n -k1,1r; printf 'a 2\\nb 2\\nc 1\\n' | sort -k2,2nr -k1,1", out: 'c 1\nb 2\na 2\na 2\nb 2\nc 1\n' },
    { run: "printf '1 b\\n1 a\\n2 c\\n' | sort -n -u; printf 'v1.10\\nv1.9\\n' | sort -V; printf '1K\\n500\\n1M\\n' | sort -hr; printf '1e2\\n5\\n' | sort -g", out: '1 b\n2 c\nv1.9\nv1.10\n1M\n1K\n500\n5\n1e2\n' },
    { run: 'sort -k1,1M nums', err: 'use code_run', code: 2 },
  ],
  'awk counts, compares and writes as awk does': [
    { run: "echo '9 10' | awk '{print $1+$2, ($1 < $2), $1 $2}'; awk -v n=5 'BEGIN{print n+1, n \"\"}'; echo '007 7' | awk '{print $1, $1 == $2}'", out: '19 1 910\n6 5\n007 1\n' },
    { run: "for f in nums more; do awk '{s+=$1} END{print s}' $f; done; awk 'NR==FNR{seen[$1]; next} !($1 in seen){print FILENAME, FNR, $1}' nums more", out: '3\n7\nmore 1 3\nmore 2 4\n' },
    { run: "awk -F, 'NR>1{print $1 > $1 \".txt\"; n++} END{print n > \"count\"}' t.csv; cat count", out: '3\n', after: { 'a.txt': 'a\n', 'b.txt': 'b\n', 'c.txt': 'c\n', count: '3\n' } },
    { run: "awk -F, 'NR>1{t[$1]+=$2} END{for (k in t) print k, t[k] | \"sort\"}' t.csv; awk '/two/,0' a.js nums; awk 'length > 3' keep/c.js", out: 'a 9\nb 10\nc 100\ntwo\n1\n2\nthree\n' },
    { run: "awk 'BEGIN{print 1e6, 0.1+0.2, 1/3, 2^10, 7%3, 1==1.0, \"a\" 1+2 \"b\"; printf \"%5.2f|%-4s|%03d|%x|%.0f\\n\", 3.14159, \"ab\", 7, 255, 2.5}'", out: '1000000 0.3 0.333333 1024 1 1 a3b\n 3.14|ab  |007|ff|2\n' },
    { run: "echo a:b:c | awk -F: '{$2=\"X\"; print; print NF; $5=\"e\"; print}' OFS=-; awk 'function f(n){return n<2?1:n*f(n-1)} BEGIN{print f(5); n=split(\"x y\",p); print n, p[2]; s=\"aXa\"; gsub(/a/,\"[&]\",s); print s; print substr(s,2,1), toupper(\"q\"), index(s,\"X\")}'", out: 'a-X-c\n3\na-X-c--e\n120\n2 y\n[a]X[a]\na Q 4\n' },
    { run: "awk 'BEGIN{while ((getline l < \"nums\") > 0) s += l; print s; \"echo hi\" | getline w; print w; exit 3} END{print \"end\"}'", out: '3\nhi\nend\n', code: 3 },
    { run: "awk 'BEGIN{print 1; print 2/0}'; awk '{print $1' nums; awk 'BEGIN{print strftime()}'", out: '1\n', err: 'division by zero', code: 2 },
    { run: "awk 'BEGIN{print toupperr(1)}'", err: 'function toupperr is not defined; use code_run', code: 2 },
    { run: "echo 'a[1]/b' | awk '{print /[[]/, /[][]1/, /[[:alpha:]\/]b/, /[/]b/; gsub(/[[:alpha:][]/, \"\"); print}'; awk 'BEGIN{print substr(\"hello\",0,2) substr(\"hello\",-1,3), substr(\"hello\",4,9)}'", out: '1 1 1 1\n1]/\nhehel lo\n' },
    { run: "awk 'BEGIN{\"echo 9\" | getline d} NR==1{print d, $1}' nums", out: '9 1\n' },
    { run: "awk 'BEGIN{FPAT=\"[a-z]+\"} {print NF}' a.js; awk -i inplace '{print 1}' a.js", err: 'FPAT is not available here; use code_run (or `python -c`) for what this awk cannot do\nawk: -i is not available here', code: 2, after: {} },
  ],
  'what deletes or replaces files takes no more than bash takes': [
    { run: 'echo y | rm -i a.js b.tmp', err: "'b.tmp' is kept", after: { 'a.js': null } },
    { run: "printf 'n\\ny\\nkept\\n' | { rm -i a.js b.tmp; read answer; echo \"$answer\"; }", out: 'kept\n', err: "'a.js' is kept", after: { 'b.tmp': null } },
    { run: "mkdir out; touch out/a.js out/b.tmp; echo y | cp -i a.js b.tmp out", err: "'out/b.tmp' is kept", after: { 'out/a.js': FILES['a.js'], 'out/b.tmp': '' } },
    { run: "mkdir out; touch out/a.js out/b.tmp; echo y | mv -i a.js b.tmp out", err: "'out/b.tmp' is kept", after: { 'a.js': null, 'out/a.js': FILES['a.js'], 'out/b.tmp': '' } },
    { run: 'rm -rf */; ls -d */; echo k*/ n*/', out: 'k*/ n*/\n', err: "cannot access '*/'", after: { 'keep/c.js': null, 'keep/x.tmp': null } },
    { run: 'cd keep; rm -rf .; rm -rf ../keep/..; rm c.js/; rm; echo $?', out: '2\n', err: "refusing to remove '.' or '..' directory: skipping '.'", after: {} },
    { run: 'find . -mtime +0 -delete; find . -type f -mtime 0 | wc -l', out: '7\n', after: {} },
    { run: 'mkdir "my dir" my; echo x > my/x; f() { local d=$1; rm -rf "$d"; }; f "my dir"; ls -d my*; export T="p  q *"; export U=$T; echo "$U"', out: 'my\np  q *\n', after: { 'my/x': 'x\n' } },
    { run: 'set -u; echo ${NO:-x}; rm -rf "$NO/keep"; echo never', out: 'x\n', err: 'NO: unbound variable', code: 2, after: {} },
    { run: 'mkdir into; echo old > into/c.js; mkdir -p to/keep; echo mine > to/keep/c.js; mv keep to; echo $?; cp --parents keep/c.js into; cp -T a.js b.tmp; yes n | cp -i a.js nums; cp -b a.js more', out: '1\n', err: 'Directory not empty', code: 2, after: { 'into/c.js': 'old\n', 'into/keep/c.js': 'three\n', 'to/keep/c.js': 'mine\n', 'b.tmp': FILES['a.js'] } },
    { run: 'echo hi >&3; echo $?; echo b >&-; echo 1 > one > two; touch -c none; touch -d yesterday a.js; echo $?', out: '1\n2\n', err: '3: Bad file descriptor', after: { one: '', two: '1\n' } },
    { run: '{ echo o; echo e >&2; } 2>&1 > only; ls nope 2>&1 > /dev/null | wc -l; { echo o; echo e >&2; } > both 2>&1', out: 'e\n1\n', after: { only: 'o\n', both: 'o\ne\n' } },
  ],
  'a shell in brackets, a script and set -e keep to themselves': [
    { run: "(set -e; false; echo no); echo after; (trap 'echo out' EXIT; echo in); echo last; x=$(set -o pipefail; false | true); false | true; echo $?", out: 'after\nin\nout\nlast\n0\n' },
    { run: "trap 'echo bye' EXIT; bash -c 'trap \"echo inner\" EXIT; exit 4'; echo $?; echo $(echo sub)", out: 'inner\n4\nsub\nbye\n' },
    { run: "printf 'a\\nb' > f; while IFS= read -r l || [ -n \"$l\" ]; do echo \"<$l>\"; done < f; old=$IFS; IFS=,; IFS=$old; for w in $(echo p q); do echo $w; done", out: '<a>\n<b>\np\nq\n' },
    { run: "printf 'a b\\0' | xargs -0 -n1 echo; ls -1 keep; seq 3 1; cut -d, -f1 --complement t.csv | head -1; comm -12 nums nums", out: 'a b\nc.js\nx.tmp\nqty\n1\n2\n' },
  ],
  'sed reads its script as sed does, or says that it cannot': [
    { run: "printf 'S\\n1\\nE\\nx\\n' > m; sed -i '/S/,/E/{//!d}' m; sed '0,/1/s//one/' nums", out: 'one\n2\n', after: { m: 'S\nE\nx\n' } },
    { run: "sed -i 's/one/src/ui/' a.js; echo $?; sed -i 's/one/\\1/' a.js; sed -i '/one/{d' a.js; sed 's/o/0/ ; # why\ns/w/W/' a.js", out: '2\n0ne\ntW0\n', err: "unknown option to s: 'ui/'", after: {} },
    { run: "sed 's/[/]/-/;s/\\[[^]]*\\]/()/;s/[]]/_/' <<< 'a/b [c] d]'; sed 'y/\\n/ /' <<< none; sed 's/*/x/' <<< 'a*b'; grep -c '\\<two\\>' a.js", out: 'a-b () d_\nnone\naxb\n1\n' },
    { run: "sed 'N;s/\\n/+/' <<< $'1\\n2\\n3'; printf 'a' > f; sed -i '$a b' f; sed -n '2{p;q}' nums", out: '1+2\n3\n2\n', after: { f: 'a\nb\n' } },
  ],
  'a glob with many stars does not take for ever': [
    { run: 'long=$(printf \'a%.0s\' {1..60}); p=\'*a*a*a*a*a*a*a*a*b\'; [[ $long == $p ]] || echo no; echo ${#long} "${long##$p}" | wc -c; find . -name "$p"; case $long in *a*a*a*a*a*a*a*ac) echo x;; *a*a*a*a) echo ends;; esac', out: 'no\n64\nends\n', after: {} },
  ],
  'numbers are counted as bash counts them': [
    { run: 'echo $((9007199254740993 + 1)) $((2**62)) $((7 / -2)) $((-7 % 3)) $((1 << 40)) $((0x1f + 010 + 2#101)); x=5; echo $((x > 3 ? x++ : 1/0)) $x $((0 && 1/0)) $((x += 2, x * 2))', out: '9007199254740994 4611686018427387904 -3 -1 1099511627776 44\n5 6 0 16\n', after: {} },
    { run: 'declare -i n=3; n+=4; n=n*2; echo $n; a=(1 2 3); i=1; echo $((a[i] + a[i+1])); ((i--)); echo $? $i; ((i)); echo $?', out: '14\n5\n0 0\n1\n', after: {} },
    { run: 'set -u; echo $((nope + 1)); echo never', err: 'sandbox-sh: nope: unbound variable', code: 2, after: {} },
  ],
  'what one command has read is gone for the next': [
    { run: 'while read -r l; do echo "<$l>"; read -r m; echo "[$m]"; done < more; { read -r a; read -r b; echo "$b $a"; } < nums; { read -r a; cat; } < nums; printf \'1\\n2\\n3\\n\' | { read -r a; echo "$a:$(cat | tr \'\\n\' ,)"; }', out: '<3>\n[4]\n2 1\n2\n1:2,3,\n', after: {} },
  ],
  'set, trap and the flags of a script are kept to': [
    { run: 'set -C; echo x > a.js; echo $?; echo y >| b.tmp; set +C; set -f; echo *.js; set +f; echo *.js; trap \'echo "err $?"\' ERR; false; true; ls nums | grep -q zzz | cat; echo "${PIPESTATUS[@]}"', out: '1\n*.js\na.js\nerr 1\n0 1 0\n', err: 'sandbox-sh: a.js: cannot overwrite existing file', after: { 'b.tmp': 'y\n' } },
    { run: "printf 'if true; then\\n' > bad.sh; bash -n bad.sh; echo $?; printf '#!/bin/bash -e\\nfalse\\necho no\\n' > e.sh; bash e.sh; bash -e -c 'false; echo no'; echo $?; bash -euo pipefail -c 'false | true; echo no'; echo $?; echo 'echo in $1' | bash -s one", out: '2\nno\n1\n1\nin one\n', err: "bad.sh: syntax error: expected 'fi'", after: { 'bad.sh': 'if true; then\n', 'e.sh': '#!/bin/bash -e\nfalse\necho no\n' } },
    { run: 'printf \'return 3\\necho no\\n\' > r.sh; f() { . ./r.sh; echo "r $?"; }; f; printf \'v=7\\n\' > lib.sh; set -- p q; . ./lib.sh; echo $v $1 $#', out: 'r 3\n7 p 2\n', after: { 'lib.sh': 'v=7\n', 'r.sh': 'return 3\necho no\n' } },
  ],
  'text is put out as it is asked for': [
    { run: 'printf \'%5d|%-4s|%05.1f|%x|%c|%*d\\n\' 42 ab 3.14159 255 hello 4 7; printf -v v \'%s-%s\' a b; echo "$v"; printf \'%q\\n\' "it\'s a"; printf -- \'-%s\\n\' x; echo -e \'a\\tb\\x41\\u00e9\\c\'; echo end; printf \'%d\\n\' abc; echo $?', out: "   42|ab  |003.1|ff|h|   7\na-b\nit\\'s\\ a\n-x\na\tbAéend\n0\n1\n", err: 'printf: abc: invalid number', after: {} },
    { run: "cat -n nums; cat -A nums more | head -2; printf 'a\\n\\n\\n\\nb\\n' | cat -s; nl nums; wc nums more; head -n -1 nums; tail -c 4 a.js; head -n 1 nums more; printf 'a\\nb' | head -5", out: '     1\t1\n     2\t2\n1$\n2$\na\n\nb\n     1\t1\n     2\t2\n2 2 4 nums\n2 2 4 more\n4 4 8 total\n1\ntwo\n==> nums <==\n1\n\n==> more <==\n3\na\nb', after: {} },
    { run: "seq 0.5 0.5 1.5; seq -w 8 10; seq 5 -2 1; printf 'A\\na\\nb\\n' | uniq -i -c; printf 'k 1\\nm 2\\n' > j1; printf 'k x\\nz y\\n' > j2; join j1 j2; join -a1 -a2 j1 j2; rm j1 j2", out: '0.5\n1.0\n1.5\n08\n09\n10\n5\n3\n1\n      2 A\n      1 b\nk 1 x\nk 1 x\nm 2\nz y\n', after: {} },
    { run: 'echo hello | tr -c \'a-l\\n\' \'_\'; echo \'a1 b2,c\' | tr -cs A-Za-z \'[\\n*]\'; echo abc | tr -d; echo $?; printf \'a b\\n"c d" e\\n\' | xargs -L1 echo x; printf \'x\\n\' | xargs -i echo {}y; mkdir -p d/e; rmdir -p d/e; ls d', out: 'hell_\na\nb\nc\n2\nx a b\nx c d e\nxy\n', err: 'tr: missing operand', code: 2, after: {} },
    { run: "grep -oP 'n\\Kame' t.csv; grep -lZ one a.js | tr '\\0' '!'; echo; grep --nope one a.js; echo $?; du -sb keep; stat --printf '%s\\n' nums; du nope; echo $?; realpath --relative-to=keep a.js; date -d @0 +%F", out: 'ame\na.js!\n2\n11\tkeep\n4\n1\n../a.js\n', err: 'grep: --nope is not available here; use code_run for it', code: 2, after: {} },
    { run: 'paste --delimiters=, nums more; nl --body-numbering=a --number-separator=: nums; du -s -B1 --apparent-size keep; printf "a:b\\n" | tac -s : ', out: '1,3\n2,4\n     1:1\n     2:2\n11\tkeep\n', err: 'tac: -s is not available here; use code_run for it', code: 2, after: {} },
    { run: "printf 'hi there, this is a line that is long enough to be wrapped by base64 at its usual width\\n' | base64; printf 'hi\\n' | base64 -w0; echo; printf 'aGkK' | base64 -d; echo '!!' | base64 -d; echo $?", out: 'aGkgdGhlcmUsIHRoaXMgaXMgYSBsaW5lIHRoYXQgaXMgbG9uZyBlbm91Z2ggdG8gYmUgd3JhcHBl\nZCBieSBiYXNlNjQgYXQgaXRzIHVzdWFsIHdpZHRoCg==\naGkK\nhi\n1\n', err: 'base64: invalid input', after: {} },
  ],
  'diff, cmp and patch know a last line with no end from one with it': [
    { run: "printf 'a\\nb' > p; printf 'a\\nb\\n' > q; diff p q; echo $?; diff nope p; echo $?; cmp p q; echo $?; diff -u p q > d.patch; patch p < d.patch; echo $?; cmp p q && echo same", out: '2c2\n< b\n\\ No newline at end of file\n---\n> b\n1\n2\n1\npatching file p\n0\nsame\n', err: 'diff: nope: No such file or directory', after: { 'd.patch': '--- p\n+++ q\n@@ -1,2 +1,2 @@\n a\n-b\n\\ No newline at end of file\n+b\n', p: 'a\nb\n', q: 'a\nb\n' } },
    { run: "printf 'x\\n' > new.txt; diff -uN gone.txt new.txt | tail -n +3", out: '@@ -0,0 +1,1 @@\n+x\n', after: { 'new.txt': 'x\n' } },
  ],
  'archives take and leave what they are told to': [
    { run: "mkdir empty; tar czf s.tgz keep empty; tar tzf s.tgz | sort; rm -r keep; tar xzf s.tgz -C empty; ls empty; tar xf s.tgz -C nowhere; echo $?; tar xzf s.tgz --strip-components=1 -C empty; ls empty; tar cf x.tar --exclude='*.tmp' b.tmp nums; tar tf x.tar; rm s.tgz x.tar", out: 'empty/\nkeep/\nkeep/c.js\nkeep/x.tmp\nempty\nkeep\n2\nc.js\nempty\nkeep\nx.tmp\nnums\n', err: 'tar: nowhere: Cannot open: No such file or directory', after: { 'keep/c.js': null, 'keep/x.tmp': null, 'empty/c.js': 'three\n', 'empty/keep/c.js': 'three\n', 'empty/keep/x.tmp': 'mine\n', 'empty/x.tmp': 'mine\n' } },
    { run: 'tar cf a2.tar *; tar tf a2.tar | grep -c a2; rm a2.tar; gzip -k nums; echo old > more.gz; gzip more; echo $?; cat more; gunzip nums.gz; echo $?; gzip -dc nums.gz; rm nums.gz', out: '0\n1\n3\n4\n1\n1\n2\n', err: 'gzip: /more.gz already exists', after: { 'more.gz': 'old\n' } },
    { run: 'zip -q s.zip nums; zip -q s.zip more; unzip -l s.zip | grep -c -e nums -e more; echo mine > nums; rm more; unzip -q s.zip; echo $?; cat nums more; unzip -qo s.zip; cat nums; unzip s.zip nope.txt; echo $?; rm s.zip', out: '2\n1\nmine\n3\n4\n1\n2\nArchive:  s.zip\n11\n', err: 'unzip: left as they were (-o writes over files that are there): nums', after: {} },
  ],
  'git cleans, removes and moves no more than git does': [
    { run: "git init -q; echo '*.log' > .gitignore; git add -A; git commit -qm one; mkdir svc; echo a > svc/x; echo b > svc/app.log; echo .env > .env; git clean -fdq -e .env; find svc .env; git clean -n; echo c > keep/new; git clean -fq keep; ls keep", out: 'svc\nsvc/app.log\n.env\nWould remove .env\nc.js\nx.tmp\n' },
    { run: 'git init -q; git add -A; git commit -qm one; echo n > new.js; git add new.js; git checkout -q HEAD .; cat new.js; git rm -q new.js; echo $?; cat new.js; echo z >> nums; git add nums; git rm -q nums; echo $?; ls nums', out: 'n\n1\nn\n1\nnums\n', err: 'error: the following file has changes staged in the index:' },
    { run: 'git init -q; git add -A; git commit -qm one; git mv a.js nope/; echo $?; git mv a.js nums nope; echo $?; git mv b.tmp nums; echo $?; cat nums; git mv a.js nums keep; ls keep; git ls-files | wc -l; cd keep; git ls-files | wc -l; git remote add origin https://x.invalid/r.git; git remote set-url origin https://y.invalid/r.git; git remote get-url origin', out: '128\n128\n128\n1\n2\na.js\nc.js\nnums\nx.tmp\n7\n4\nhttps://y.invalid/r.git\n', err: 'fatal: destination directory does not exist, source=a.js, destination=nope/' },
    { run: "git init -q; printf 'local.cfg\\n' > keep/.gitignore; git add -A; git commit -qm one; echo v > keep/local.cfg; echo w > local.cfg; git status --porcelain; git status --porcelain -uno; mkdir -p d/e; echo 1 > d/e/f; git status --porcelain; git status --porcelain -uall", out: '?? local.cfg\n?? d/\n?? local.cfg\n?? d/e/f\n?? local.cfg\n' },
  ],
  'git changes branches, and puts things away, with what is not committed kept': [
    { run: 'git init -q; git add -A; git commit -qm one; git branch keep/x; git checkout -q keep; echo $?; git switch keep; echo $?; echo w >> nums; git checkout -q main; tail -1 nums; git switch -q --discard-changes main; tail -1 nums; echo w >> nums; git checkout -q -f; tail -1 nums; git checkout -q --detach; git branch --show-current; git checkout -q main; git checkout -q -; git rev-parse --abbrev-ref HEAD', out: '0\n128\nw\n2\n2\nHEAD\n', err: 'fatal: invalid reference: keep' },
    { run: 'git init -q; git add -A; git commit -qm one; echo a >> nums; echo b >> more; git stash push -q -- nums; tail -1 nums; tail -1 more; git stash pop -q; git add nums; git stash -q --keep-index; tail -1 nums; tail -1 more; git stash pop -q; echo $?; git status --porcelain; git checkout -q HEAD -- .; echo u > u1; git stash -q -u; echo mine > u1; git stash pop 2>&1 | grep already; cat u1; git stash list | wc -l', out: '2\nb\na\n4\n0\n M more\nM  nums\nu1 already exists, no checkout\nmine\n1\n' },
    { run: "git init -q; git add -A; git commit -qm one; echo a >> nums; git add nums; echo b >> more; git commit -qm 'only more' more; git status --porcelain; git commit --dry-run -qm no > nums.log; git commit -qm '#12 fix' nums; git log --format=%s; echo 'from stdin' | git commit -q --allow-empty -F -; git log -1 --format=%s; git commit -qam x nums; echo $?", out: 'M  nums\n#12 fix\nonly more\none\nfrom stdin\n128\n', err: "fatal: paths 'nums ...' with -a does not make sense" },
    { run: 'git init -q; git add -A; git commit -qm one; git checkout -qb f; echo f > ff; git add ff; git commit -qm f; git checkout -q main; echo m >> more; git commit -qam m; echo staged >> nums; git add nums; git merge -q f || echo refused; git log -1 --format=%s; git cherry-pick f; echo $?; git reset -q nums; git reset -q --keep HEAD~1; tail -1 nums; tail -1 more; git reset --hard nosuch; echo $?; tail -1 nums', out: 'refused\nm\n128\nstaged\n4\n128\nstaged\n', err: 'error: Your local changes to the following files would be overwritten by merge:' },
  ],
};

async function check(row: Case, zipp: boolean): Promise<void> {
  const files = row.files ?? FILES;
  const vfs = project(files);
  const r = await shell(vfs, row.run, { zipp });
  expect(r.stdout).toBe(row.out ?? '');
  if (row.err === undefined) expect(r.stderr).toBe('');
  else expect(r.stderr).toContain(row.err);
  expect(r.exit_code).toBe(row.code ?? 0);
  if (row.after) {
    const left: Files = { ...files };
    for (const [path, text] of Object.entries(row.after)) {
      if (text === null) delete left[path];
      else left[path] = text;
    }
    expect(filesOf(vfs)).toEqual(left);
  }
}

describe.each(Object.entries(SECTIONS))('%s', (_name, rows) => {
  it.each(rows)('$run', (row) => check(row, false));
});

describe.runIf(HAVE_ZIPP).each(Object.entries(SECTIONS))('on Zipp: %s', (_name, rows) => {
  it('gives the same answers', { timeout: 60_000 }, async () => {
    for (const row of rows) await check(row, true);
  });
});

describe('curl and wget', () => {
  type Asked = Parameters<NonNullable<ShellOptions['fetch']>>[0];
  async function net(run: string, status = 200, zipp = false): Promise<{ out: string; err: string; code: number; asked: Asked[]; files: Files }> {
    const vfs = project({ 'data.json': 'mine\n' });
    const asked: Asked[] = [];
    const r = await shell(vfs, run, {
      zipp,
      fetch: (request) => {
        asked.push(request);
        const saves = request.save_to && (status < 400 || !request.ok_only);
        if (saves) vfs.writeFile(request.save_to!, 'page\n');
        return { status, status_text: '', url: request.url, headers: {}, truncated: false, body: request.save_to ? '' : 'page\n', saved_bytes: saves ? 5 : 0 };
      },
    });
    return { out: r.stdout, err: r.stderr, code: r.exit_code, asked, files: filesOf(vfs) };
  }

  it.each([false, ...(HAVE_ZIPP ? [true] : [])])('send all they are given (on Zipp: %s)', async (zipp) => {
    expect((await net("curl -s -d a=1 --data-raw 'b=2' -H 'X-A: 1' https://x.invalid/f", 200, zipp)).asked).toEqual([
      { url: 'https://x.invalid/f', method: 'POST', headers: { 'x-a': '1', 'content-type': 'application/x-www-form-urlencoded' }, body: 'a=1&b=2' },
    ]);
    expect((await net("wget -qO- --header='X-A: 1' --header 'X-B: 2' https://x.invalid/f", 200, zipp)).asked[0].headers).toEqual({ 'x-a': '1', 'x-b': '2' });
    for (const run of ['curl -F f=@data.json https://x.invalid/f', 'curl -u me:pw https://x.invalid/f', 'curl https://x.invalid/a https://x.invalid/b', 'wget --post-data a=1 https://x.invalid/f']) {
      expect(await net(run, 200, zipp), run).toMatchObject({ asked: [], code: 2, err: expect.stringMatching(/not available here|one URL at a time/) });
    }
  });

  it('do not put an error page, or another file, in the place of one that is there', async () => {
    for (const run of ['curl -fsSo data.json https://x.invalid/data.json', 'wget -qO data.json https://x.invalid/data.json']) {
      const r = await net(run, 404);
      expect(r.code, run).toBeGreaterThan(0);
      expect(r.files, run).toEqual({ 'data.json': 'mine\n' });
    }
    expect(await net('curl -f https://x.invalid/f', 500)).toMatchObject({ out: '', code: 22 });
    expect((await net('wget -q https://x.invalid/data.json')).files).toEqual({ 'data.json': 'mine\n', 'data.json.1': 'page\n' });
    expect(await net('wget -nc https://x.invalid/data.json')).toMatchObject({ asked: [], code: 0, files: { 'data.json': 'mine\n' } });
    expect((await net('wget -q https://x.invalid')).files).toEqual({ 'data.json': 'mine\n', 'index.html': 'page\n' });
  });
});

describe.runIf(HAVE_ZIPP)("the person's clock", () => {
  // Five and a half hours ahead of UTC all year, as India is.
  const india = { zipp: true, ahead: () => 330 };
  const there = () => new Date(Date.now() + 330 * 60_000);

  it('is what date goes by, and -u or TZ=UTC is UTC', async () => {
    const day = there().toISOString().slice(0, 10), utcDay = new Date().toISOString().slice(0, 10);
    const r = await shell(project(), "date +'%F %z %Z'; date -u +'%F %z %Z'; TZ=UTC date +'%F %:z'; date -Iseconds; date", india);
    const lines = r.stdout.trim().split('\n');
    expect(r).toMatchObject({ stderr: '', exit_code: 0 });
    // (a day can turn between the command and here)
    if (there().toISOString().startsWith(day)) expect(lines[0]).toBe(`${day} +0530 +0530`);
    if (new Date().toISOString().startsWith(utcDay)) expect(lines.slice(1, 3)).toEqual([`${utcDay} +0000 UTC`, `${utcDay} +00:00`]);
    expect(lines[3]).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+05:30$/);
    expect(Math.abs(Date.parse(lines[3]) - Date.now())).toBeLessThan(60_000);
    expect(lines[4]).toContain('GMT+0530');
  });

  it('is the only one but UTC: another zone is refused, not answered with the wrong hour', async () => {
    expect(await shell(project(), 'TZ=America/New_York date +%H', india)).toMatchObject({ stdout: '', stderr: expect.stringContaining('TZ=America/New_York is not available') });
  });

  it('gives the day of the year of the day it says it is, on both sides of a clock put forward', async () => {
    // Half past midnight and half past eleven at night, in a zone an hour ahead in one half of the year.
    for (const [now, ahead, want] of [[Date.UTC(2026, 6, 1, 0, 30), 60, '2026-07-01 182'], [Date.UTC(2026, 6, 1, 21, 30), 120, '2026-07-01 182']] as const) {
      const winter = ahead === 60 ? 0 : 180, zone = (minute: number) => (minute > Date.UTC(2026, 3, 1) / 60_000 && minute < Date.UTC(2026, 9, 1) / 60_000 ? ahead : winter);
      const at = `var __now = ${now - (ahead === 60 ? 60 : 0) * 60_000}; Date.now = function () { return __now; }; Date = (function (D) { function N(a) { return arguments.length ? new (Function.prototype.bind.apply(D, [null].concat([].slice.call(arguments))))() : new D(__now); } N.prototype = D.prototype; N.UTC = D.UTC; N.now = D.now; N.parse = D.parse; return N; })(Date);`;
      expect((await shell(project(), "date +'%F %j'", { zipp: true, ahead: zone, before: at })).stdout.trim()).toBe(want);
    }
  });
});

describe('what grep did not search', () => {
  it('is said, so that finding nothing is not taken for there being nothing', async () => {
    const vfs = project({ 'big.log': `${'x'.repeat(99)}\n`.repeat(45_000), 'a.txt': 'x\n' });
    const r = await shell(vfs, 'grep -rl needle .');
    expect(r).toMatchObject({ stdout: '', stderr: 'grep: big.log: not searched (too big: 4.3 MB)\n', exit_code: 1 });
  });
});
