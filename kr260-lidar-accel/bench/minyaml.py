"""Tiny YAML-subset reader for manifest/run_manifest.yaml (stdlib only, so it runs on the board
even without PyYAML). Supports: nested mappings by indentation, '# comments', scalars
(null/~/true/false/int/float/quoted/plain strings), and inline [] / {} only when empty or simple.
Uses PyYAML instead when it is installed."""
from __future__ import annotations

import re


def _scalar(s: str):
    s = s.strip()
    if s in ("", "null", "~", "Null", "NULL"):
        return None
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if (s[0] == s[-1]) and s[0] in "\"'" and len(s) >= 2:
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [] if not inner else [_scalar(x) for x in inner.split(",")]
    if s == "{}":
        return {}
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def _strip_comment(line: str) -> str:
    out, q = [], None
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            break
        out.append(ch)
    return "".join(out).rstrip()


class _Block(dict):
    """Mapping opened by a 'key:' line; becomes None if nothing is nested under it."""


def loads(text: str) -> dict:
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ImportError:
        pass
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        m = re.match(r"\s*([^:]+?):(?:\s+(.*))?$", line)
        if not m:
            raise ValueError(f"unsupported YAML line: {raw!r}")
        key, val = m.group(1).strip(), m.group(2)
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if val is None or val.strip() == "":
            parent[key] = _Block()
            stack.append((indent, parent[key]))
        else:
            parent[key] = _scalar(val)
    # empty mappings that never got children are "null" in YAML
    def fix(d):
        for k, v in d.items():
            if isinstance(v, dict):
                if not v and isinstance(v, _Block):
                    d[k] = None
                else:
                    fix(v)
                    if isinstance(v, _Block):
                        d[k] = dict(v)
    fix(root)
    return root
