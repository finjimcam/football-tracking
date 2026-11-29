"""Instance search and the code matrix (issue #11).

A *query* picks tagged instances (app/coding.py) with boolean logic:

    code:Shot AND Outcome:Success
    (code:Pass OR code:Cross) NOT Zone:"Defensive third"
    Team:"Man City" -Outcome:*
    press                       # bare word: in the code or any label

- ``field:value`` matches one thing exactly (ignoring case). ``code`` is the
  instance's code; any other field is a label group (Team, Player, Outcome...).
  ``value*`` matches a prefix and ``field:*`` means "has a label in that group".
- A bare word or "quoted phrase" matches anywhere in the code or the labels.
- ``AND`` / ``OR`` / ``NOT`` (any case, or ``&&`` ``||`` ``!``, or ``-`` before
  a term), with brackets. NOT binds tightest, then AND, then OR; two terms side
  by side mean AND.

The *matrix* cross-tabulates codes (rows) against the labels of each label
group (columns), counting instances; ``hits`` counts the ones the current query
also matches, so the page can show the filter inside the table.
"""
from collections import OrderedDict


class QueryError(ValueError):
    """The query doesn't parse (shown to the user as a 400)."""


_OPS = {"AND": "AND", "OR": "OR", "NOT": "NOT", "&&": "AND", "&": "AND", "||": "OR", "|": "OR", "!": "NOT"}
_STOP = set(" \t\r\n()\"&|")    # a word or value ends at these (so a&&b is three tokens)


def _quoted(q, i):
    """Read a "quoted string" starting at q[i] == '"'; returns (text, next index)."""
    out, i = [], i + 1
    while i < len(q):
        c = q[i]
        if c == "\\" and i + 1 < len(q):
            out.append(q[i + 1])
            i += 2
            continue
        if c == '"':
            return "".join(out), i + 1
        out.append(c)
        i += 1
    raise QueryError("A quote is never closed")


def tokenize(q):
    toks, i, n = [], 0, len(q or "")
    q = q or ""
    while i < n:
        c = q[i]
        if c.isspace():
            i += 1
            continue
        if c in "()":
            toks.append((c,))
            i += 1
            continue
        if q.startswith("&&", i) or q.startswith("||", i):
            toks.append(("op", _OPS[q[i:i + 2]]))
            i += 2
            continue
        if c in "&|!":
            toks.append(("op", _OPS[c]))
            i += 1
            continue
        if c == "-" and i + 1 < n and not q[i + 1].isspace():
            toks.append(("op", "NOT"))
            i += 1
            continue
        if c == '"':
            text, i = _quoted(q, i)
            if i < n and q[i] == ":":          # "Pass type":Short
                field = text
                i += 1
                value, lit, i = _value(q, i)
                toks.append(("term", field, value, lit))
            else:
                toks.append(("term", None, text, True))
            continue
        j = i
        while j < n and q[j] not in _STOP and q[j] != ":":
            j += 1
        word = q[i:j]
        if j < n and q[j] == ":":
            value, lit, j = _value(q, j + 1)
            toks.append(("term", word, value, lit))
        elif word.upper() in _OPS:
            toks.append(("op", _OPS[word.upper()]))
        else:
            toks.append(("term", None, word, False))
        i = j
    return toks


def _value(q, i):
    """(value, literal, next index): a "quoted" value is literal (no * wildcard)."""
    if i < len(q) and q[i] == '"':
        text, j = _quoted(q, i)
        return text, True, j
    j = i
    while j < len(q) and q[j] not in _STOP:
        j += 1
    if j == i:
        raise QueryError(f"Nothing after '{q[:i]}' – write field:value")
    return q[i:j], False, j


def parse(q):
    """Query text -> tree of ("or"|"and", a, b), ("not", a), ("term", field, value, literal).
    An empty query is None (matches everything)."""
    toks = tokenize(q)
    if not toks:
        return None
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = peek()
        pos[0] += 1
        return t

    def p_or():
        node = p_and()
        while peek() == ("op", "OR"):
            take()
            node = ("or", node, p_and())
        return node

    def p_and():
        node = p_not()
        while True:
            t = peek()
            if t == ("op", "AND"):
                take()
            elif t is None or t[0] == ")" or t == ("op", "OR"):
                return node
            node = ("and", node, p_not())

    def p_not():
        if peek() == ("op", "NOT"):
            take()
            return ("not", p_not())
        return p_primary()

    def p_primary():
        t = take()
        if t is None:
            raise QueryError("The query ends too early")
        if t[0] == "term":
            return t
        if t[0] == "(":
            node = p_or()
            if take() != (")",):
                raise QueryError("A bracket is never closed")
            return node
        if t[0] == ")":
            raise QueryError("A ')' has no matching '('")
        raise QueryError(f"'{t[1]}' needs something on both sides")

    node = p_or()
    if peek() is not None:
        raise QueryError("A ')' has no matching '('")
    return node


def _match_value(want, have, literal=False):
    if have is None:
        return False
    w, h = want.casefold(), str(have).casefold()
    if literal:
        return h == w
    if w == "*":
        return True
    if w.endswith("*"):
        return h.startswith(w[:-1])
    return h == w


def _labels_ci(inst):
    return {str(k).casefold(): v for k, v in (inst.get("labels") or {}).items()}


def evaluate(node, inst):
    if node is None:
        return True
    kind = node[0]
    if kind == "and":
        return evaluate(node[1], inst) and evaluate(node[2], inst)
    if kind == "or":
        return evaluate(node[1], inst) or evaluate(node[2], inst)
    if kind == "not":
        return not evaluate(node[1], inst)
    _, field, value, literal = node
    if field is None:
        v = value.casefold()
        texts = [inst.get("code") or ""] + [str(x) for x in (inst.get("labels") or {}).values()]
        return any(v in t.casefold() for t in texts)
    f = field.casefold()
    if f == "code":
        return _match_value(value, inst.get("code"), literal)
    return _match_value(value, _labels_ci(inst).get(f), literal)


def fields(node):
    """Every field name the query uses (to warn about ones no instance has)."""
    if node is None:
        return set()
    if node[0] == "term":
        return {node[1]} if node[1] else set()
    return set().union(*(fields(c) for c in node[1:]))


def search(instances, q):
    """(matching instances, field names the query uses that no instance has)."""
    node = parse(q)
    known = {"code"} | {str(g).casefold() for i in instances for g in (i.get("labels") or {})}
    unknown = sorted(f for f in fields(node) if f.casefold() not in known)
    return [i for i in instances if evaluate(node, i)], unknown


def matrix(instances, q=None, group_labels=None, code_order=None):
    """Codes x label-group labels cross-tab.

    group_labels: optional OrderedDict {group: [label, ...]} from the template,
    so columns follow the code window and labels nobody used yet still show
    (as 0). Groups and labels only seen on instances are added after them.
    code_order: optional list of codes for the row order (the template's
    buttons); other codes follow by count.
    """
    node = parse(q) if isinstance(q, str) else q
    hit_ids = {i["id"] for i in instances if evaluate(node, i)}
    groups = OrderedDict((g, OrderedDict((lab, None) for lab in labs)) for g, labs in (group_labels or {}).items())
    rows = OrderedDict()
    seen_counts = {}
    for i in instances:
        for g, lab in (i.get("labels") or {}).items():
            groups.setdefault(g, OrderedDict()).setdefault(lab, None)
            seen_counts[(g, lab)] = seen_counts.get((g, lab), 0) + 1
    for i in instances:
        code = i.get("code") or ""
        r = rows.get(code)
        if r is None:
            r = rows[code] = {"code": code, "color": i.get("color"), "total": 0, "hits": 0, "cells": {}}
        hit = i["id"] in hit_ids
        r["total"] += 1
        r["hits"] += hit
        for g, lab in (i.get("labels") or {}).items():
            cell = r["cells"].setdefault(g, {}).setdefault(lab, {"n": 0, "hits": 0})
            cell["n"] += 1
            cell["hits"] += hit
        for g in groups:
            if g not in (i.get("labels") or {}):
                cell = r["cells"].setdefault(g, {}).setdefault(None, {"n": 0, "hits": 0})
                cell["n"] += 1
                cell["hits"] += hit

    order = {c: k for k, c in enumerate(code_order or [])}
    ordered = sorted(rows.values(), key=lambda r: (order.get(r["code"], len(order)), -r["total"], r["code"].casefold()))

    out_groups = []
    for g, labs in groups.items():
        listed = list((group_labels or {}).get(g) or [])
        extra = sorted((lab for lab in labs if lab not in listed), key=lambda lab: (-seen_counts.get((g, lab), 0), str(lab)))
        cols = []
        for lab in listed + extra:
            n = sum(r["cells"].get(g, {}).get(lab, {}).get("n", 0) for r in ordered)
            h = sum(r["cells"].get(g, {}).get(lab, {}).get("hits", 0) for r in ordered)
            cols.append({"label": lab, "n": n, "hits": h})
        none_n = sum(r["cells"].get(g, {}).get(None, {}).get("n", 0) for r in ordered)
        none_h = sum(r["cells"].get(g, {}).get(None, {}).get("hits", 0) for r in ordered)
        out_groups.append({"name": g, "labels": cols, "unlabelled": {"n": none_n, "hits": none_h}})

    def row_out(r):
        cells = {}
        for g in groups:
            gc = r["cells"].get(g, {})
            cells[g] = {"labels": {lab: c for lab, c in gc.items() if lab is not None},
                        "unlabelled": gc.get(None, {"n": 0, "hits": 0})}
        return {"code": r["code"], "color": r["color"], "total": r["total"], "hits": r["hits"], "cells": cells}

    return {"total": len(instances), "hits": len(hit_ids), "groups": out_groups, "rows": [row_out(r) for r in ordered]}


def quote(text):
    """A value written so parse() reads it back as one term."""
    s = str(text)
    if s and all(c not in _STOP and c not in ":*!" for c in s) and s.upper() not in _OPS and not s.startswith("-"):
        return s
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
