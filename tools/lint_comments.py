"""Comment hygiene lint for the Python, C/C++ and Lua sources (`pixi run lint-comments`).

Checks every comment and docstring for forbidden patterns (task code names, doc section references, dates,
history and self-justification phrases), docstring length (module <= 8 lines, others <= 4) and runs of comment
lines (<= 3). A run whose first line starts with an EXT tag (EXT_TAG, boundary from EXT_BOUNDARIES) may reach
EXT_MAX_LINES; the forbidden patterns still apply to it. Python is read with the tokenizer, C/C++ and Lua with
a lexer that skips string literals. No per-file ignores: docs/ and third_party/ are not scanned.
"""
from __future__ import annotations

import ast
import bisect
import inspect
import io
import os
import re
import subprocess
import sys
import time
import tokenize
from dataclasses import dataclass
from functools import cache
from typing import Callable
from pathlib import Path

try:
    from _tokenize import TokenizerIter            # tokenize.generate_tokens without the TokenInfo wrapping
except ImportError:                                # pragma: no cover
    TokenizerIter = None

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = ("docs/", "third_party/")
PY_EXT = {".py"}
C_EXT = {".c", ".h", ".cpp", ".hpp"}
LUA_EXT = {".lua"}

MODULE_DOC_MAX = 8
DOC_MAX = 4
RUN_MAX = 3
EXT_MAX_LINES = 12
EXT_BOUNDARIES = frozenset({
    "Windows", "MKL", "CSP", "AC", "HPIPM", "acados", "IPC-ABI", "FastDDS", "ROS2", "Python", "Hardware", "Rules",
})
EXT_TAG = re.compile(r"EXT\(([^)]*)\):")

CODE_NAME = re.compile(r"\b[A-Z]\d{1,2}b?\b")
# Same-shaped names that are not task codes. A name the file's own code or string literals use also passes.
CODE_NAME_OK = re.compile(
    r"\bL[12][- ]?(?:norm|loss|distance|error|penalt\w*|slack|regulari[sz]\w*)"
    r"|\bF1[- ]score"
    r"|\b[RL][12](?:\s*(?:\+|,|/|and|or|then|->)\s*[RL][12])+\b"
    r"|\blaps?\s*\(?[RL][12]\b|\b[RL][12]\s+laps?\b"
    r"|\bmarkers?\s+\(?M[1-5]\b|\bM[1-5]\s*\.\.\s*M[1-5]\b"
    r"|\bF\d{1,2}\s+key|\bkeys?\s+F\d{1,2}\b"
    r"|\b(?:UN|ECE)\s+R\d+",
    re.I)
CODE_NAME_CONTEXT = {"L20": re.compile(r"lidar|/L20/", re.I)}     # the relay's 20-column LiDAR
FORBIDDEN = re.compile(
    r"(?P<doc_section>\bdocs?/\S*\s*,?\s*(?:section|sec\.|§)\s*\d|§\s*\d)"
    r"|(?P<date>\b20\d\d-[01]\d-[0-3]\d\b)"
    r"|(?P<phrase>\bnothing (?:was )?fitted\b|\bnot a loosening\b|\bnot a regression\b|\bnot noise\b"
    r"|\bnot a property of\b|\bnormal driving (?:is |stays )?unchanged\b|\bbehaviou?r (?:is |stays )?unchanged\b"
    r"|\b(?:old|earlier|previous|former|new) (?:MPC|implementation)\b|\b(?:old|earlier|former) behaviou?r\b"
    r"|\bthe (?:old|earlier|previous) (?:code|version)\b|\bused to\b|\bfor now\b|\bpreviously\b|\bas before\b"
    r"|\banymore\b|\bbefore (?:the )?(?:fix|change|refactor)\b|\bwhy a margin\b)",
    re.I)
FORBIDDEN_KEYS = ("doc", "§", "20", "fitted", "loosen", "regression", "noise", "property of", "unchanged", "mpc",
                  "implementation", "behavio", "code", "version", "used to", "for now", "previously", "as before",
                  "anymore", "before", "margin")
PASSIVE_BEFORE_USED = re.compile(r"\b(?:is|are|be|was|were|been|being|get|gets|got)\s+$", re.I)


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    rule: str
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.text}"


@dataclass
class Comment:
    line: int
    nlines: int
    text: str
    full_line: bool      # nothing but whitespace before it on its line


def _check_patterns(path: str, line: int, text: str, known: Callable[[], set[str]], out: list[Violation]) -> None:
    def row(pos: int) -> int:
        return line + text.count("\n", 0, pos)
    for m in CODE_NAME.finditer(text):
        if m.group(0) in known():
            continue
        bol = text.rfind("\n", 0, m.start()) + 1
        eol = text.find("\n", m.end())
        ln = text[bol:eol if eol >= 0 else len(text)]
        ctx = CODE_NAME_CONTEXT.get(m.group(0))
        if ctx is not None and ctx.search(ln):
            continue
        if not any(a.start() <= m.start() - bol < a.end() for a in CODE_NAME_OK.finditer(ln)):
            out.append(Violation(path, row(m.start()), "code-name", m.group(0)))
    low = text.lower()
    for m in FORBIDDEN.finditer(text) if any(k in low for k in FORBIDDEN_KEYS) else ():
        if m.group(0).lower() == "used to" and (PASSIVE_BEFORE_USED.search(text, 0, m.start())
                                                 or text[m.end():m.end() + 3] == " be"):
            continue
        out.append(Violation(path, row(m.start()), m.lastgroup.replace("_", "-"), m.group(0)))
    for m in EXT_TAG.finditer(text):
        if m.group(1) not in EXT_BOUNDARIES:
            out.append(Violation(path, row(m.start()), "ext-boundary", m.group(0)))


def _check_runs(path: str, comments: list[Comment], out: list[Violation]) -> None:
    """A run: full-line comments on consecutive lines, plus a trailing comment on the line just above."""
    i = 0
    while i < len(comments):
        first = comments[i]
        end = first.line + first.nlines - 1
        j = i + 1
        while j < len(comments) and comments[j].full_line and comments[j].line == end + 1:
            end = comments[j].line + comments[j].nlines - 1
            j += 1
        n = end - first.line + 1
        cap = EXT_MAX_LINES if EXT_TAG.match(first.text.strip()) else RUN_MAX
        if n > cap:
            out.append(Violation(path, first.line, "comment-run", f"{n} lines (max {cap})"))
        i = j


_SKIP_BACK = {tokenize.NL, tokenize.COMMENT}


def _py_tokens(src: str) -> list[tuple]:
    if TokenizerIter is not None:
        return list(TokenizerIter(io.StringIO(src).readline, extra_tokens=True))
    return list(tokenize.generate_tokens(io.StringIO(src).readline))


def _docstring_cap(toks: list[tuple], i: int) -> int | None:
    """Cap for the string token toks[i] if it starts a docstring (as ast.get_docstring sees it), else None."""
    STRING, NEWLINE, INDENT, DEDENT, OP = tokenize.STRING, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, \
        tokenize.OP
    k = i - 1
    while k >= 0 and toks[k][0] in _SKIP_BACK:
        k -= 1
    if k < 0 or toks[k][0] == tokenize.ENCODING:
        return MODULE_DOC_MAX
    if toks[k][0] == INDENT:
        k -= 1
        while k >= 0 and toks[k][0] in _SKIP_BACK:
            k -= 1
        if k < 0 or toks[k][0] != NEWLINE:
            return None
        k -= 1
        while k >= 0 and toks[k][0] in _SKIP_BACK:
            k -= 1
    if k < 0 or toks[k][0] != OP or toks[k][1] != ":":
        return None
    while k >= 0 and toks[k][0] not in (NEWLINE, INDENT, DEDENT, tokenize.ENCODING):
        k -= 1
    k += 1
    while toks[k][0] in _SKIP_BACK:
        k += 1
    if toks[k][1] == "async":
        k += 1
    return DOC_MAX if toks[k][0] == tokenize.NAME and toks[k][1] in ("def", "class") else None


def _python(path: str, src: str, out: list[Violation]) -> None:
    try:
        toks = _py_tokens(src)
    except (tokenize.TokenError, SyntaxError) as e:
        out.append(Violation(path, 1, "parse", str(e)))
        return
    STRING, COMMENT, NEWLINE, NAME = tokenize.STRING, tokenize.COMMENT, tokenize.NEWLINE, tokenize.NAME
    types = [t[0] for t in toks]
    docs: list[tuple[int, int, str, int]] = []
    doc_tokens: set[int] = set()
    strings = [i for i, t in enumerate(types) if t == STRING]
    for i in strings:
        if i in doc_tokens or (i > 0 and types[i - 1] == STRING):
            continue
        j = i
        while types[j + 1] == STRING:
            j += 1
        k = j + 1
        while types[k] == COMMENT:
            k += 1
        if types[k] not in (NEWLINE, tokenize.ENDMARKER):
            continue
        cap = _docstring_cap(toks, i)
        if cap is not None:
            doc_tokens.update(range(i, j + 1))
            docs.append((toks[i][2][0], toks[j][3][0] - toks[i][2][0] + 1, "".join(t[1] for t in toks[i:j + 1]), cap))

    @cache
    def known() -> set[str]:
        names = {t[1] for t in toks if t[0] == NAME and CODE_NAME.fullmatch(t[1])}
        names.update(n for i in strings if i not in doc_tokens for n in CODE_NAME.findall(toks[i][1]))
        return names
    for row, _n, literal, cap in docs:
        try:
            value = ast.literal_eval(literal)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, str):
            nl = len(inspect.cleandoc(value).splitlines())
            if nl > cap:
                kind = "module-docstring" if cap == MODULE_DOC_MAX else "docstring"
                out.append(Violation(path, row, kind, f"{nl} lines (max {cap})"))
        _check_patterns(path, row, literal, known, out)
    comments: list[Comment] = []
    for i, t in enumerate(types):
        if t != COMMENT:
            continue
        (row, col), text = toks[i][2], toks[i][1]
        if row == 1 and text.startswith("#!"):
            continue
        comments.append(Comment(row, 1, text[1:], not toks[i][4][:col].strip()))
    for c in comments:
        _check_patterns(path, c.line, c.text, known, out)
    _check_runs(path, comments, out)


C_TOKEN = re.compile(
    r"(?P<line>//[^\n]*)"
    r"|/\*(?P<block>.*?)\*/"
    r"|(?:u8|u|U|L)?R\"(?P<delim>[^()\\\s]{0,16})\(.*?\)(?P=delim)\""
    r"|\"(?:\\.|[^\"\\\n])*\""
    r"|(?<!\w)'(?:\\.|[^'\\\n])*'",
    re.S)
LUA_TOKEN = re.compile(
    r"--\[(?P<bq>=*)\[(?P<block>.*?)\](?P=bq)\]"
    r"|(?P<line>--[^\n]*)"
    r"|\[(?P<sq>=*)\[.*?\](?P=sq)\]"
    r"|\"(?:\\.|[^\"\\\n])*\""
    r"|'(?:\\.|[^'\\\n])*'",
    re.S)


def _lexed(path: str, src: str, rx: re.Pattern[str], out: list[Violation]) -> None:
    line_starts = [0]
    line_starts.extend(m.end() for m in re.finditer("\n", src))
    comments: list[Comment] = []
    code: list[str] = []
    last = 0
    for m in rx.finditer(src):
        if m.group("line"):
            text = m.group("line")[2:]
        elif m.group("block") is not None:
            text = m.group("block")
        else:
            continue
        code.append(src[last:m.start()])
        last = m.end()
        pos = m.start()
        row = bisect.bisect_right(line_starts, pos)
        full = not src[line_starts[row - 1]:pos].strip()
        comments.append(Comment(row, m.group(0).count("\n") + 1, text.lstrip("/!*<-"), full))
    code.append(src[last:])

    @cache
    def known() -> set[str]:
        return set(CODE_NAME.findall("".join(code)))
    for c in comments:
        _check_patterns(path, c.line, c.text, known, out)
    _check_runs(path, comments, out)


def source_files(root: Path = ROOT) -> list[Path]:
    """Tracked and untracked-but-not-ignored sources outside docs/ and third_party/."""
    res = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "-co", "--exclude-standard"],
                         capture_output=True, check=True)
    names = sorted({n for n in res.stdout.decode("utf-8").split("\0") if n})
    exts = PY_EXT | C_EXT | LUA_EXT
    return [root / n for n in names if Path(n).suffix in exts and not n.startswith(SKIP_DIRS)
            and (root / n).is_file()]


def lint_file(path: Path, root: Path = ROOT) -> list[Violation]:
    rel = path.relative_to(root).as_posix()
    src = path.read_text(encoding="utf-8", errors="replace")
    out: list[Violation] = []
    if path.suffix in PY_EXT:
        _python(rel, src, out)
    else:
        _lexed(rel, src, C_TOKEN if path.suffix in C_EXT else LUA_TOKEN, out)
    return out


def lint_tree(root: Path = ROOT) -> list[Violation]:
    return [v for p in source_files(root) for v in lint_file(p, root)]


def checkout_root() -> Path:
    """The git checkout pixi was started from (INIT_CWD; a worktree under --manifest-path), else this one."""
    start = os.environ.get("INIT_CWD") or os.getcwd()
    res = subprocess.run(["git", "-C", start, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    root = Path(res.stdout.strip()) if res.returncode == 0 else ROOT
    return root if (root / "tools" / "lint_comments.py").is_file() else ROOT


def main(argv: list[str]) -> int:
    t0 = time.perf_counter()
    root = Path(argv[0]).resolve() if argv else checkout_root()
    violations = lint_tree(root)
    for v in violations:
        print(v)
    print(f"lint-comments: {len(violations)} violation(s), {time.perf_counter() - t0:.2f} s", file=sys.stderr)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
