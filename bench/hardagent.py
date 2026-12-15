"""Agent tasks: small repositories with a README spec, code that meets it only in part, and visible tests that pass
only in part; hidden tests (stdlib unittest) grade the result. selftest() holds each task together: the hidden tests
pass on its reference solution and fail on the code it ships."""

import os
import subprocess
import sys
import tempfile

PROMPT = ("The README in this directory says exactly how the code must behave. The tests in tests/ pass only in "
          "part, and they do not cover every rule. Change the code so that it meets every rule in the README; hidden "
          "tests check all of them. Run `python3 -m unittest discover -s tests` to check your work. Do not change the "
          "README.")

LEDGER_README = """# ledger

Monthly spending reports from CSV lines `date,category,amount`.

- `parse_amount(text)` returns `(currency, Decimal)`. The text may start with a currency code `USD`, `EUR` or `GBP`
  and a space; without one the currency is `USD`. The number may have thousands separators (`1,234.50`), a leading
  minus, or be wrapped in parentheses, which means negative: `(1,234.50)` is `-1234.50`. Amounts are exact decimals,
  never floats. Anything else raises `ValueError`.
- `parse_line(line)` returns `(date, category, currency, amount)`. Fields may be quoted with double quotes, and a
  quoted field may hold commas: `2026-01-05,"Food, drinks",EUR 12.40`. A doubled quote inside a quoted field is one
  quote.
- `to_usd(amount, currency, rates)` multiplies by `rates[currency]` (USD is 1) and rounds to cents, half up
  (`0.125` becomes `0.13`, `-0.125` becomes `-0.13`).
- `monthly(lines, rates)` returns `{month: {category: total}}`: the month is `YYYY-MM` of the date, categories are
  compared ignoring case and reported in lower case, each line is converted to USD (and rounded) before it is added.
  Blank lines and lines starting with `#` are skipped. The months, and the categories in each, come in sorted order.
"""

LEDGER_CODE = {
    "ledger/__init__.py": "from .core import parse_amount, parse_line, to_usd, monthly\n",
    "ledger/core.py": '''from decimal import Decimal, ROUND_HALF_EVEN

CODES = ("USD", "EUR", "GBP")


def parse_amount(text):
    text = text.strip()
    cur = "USD"
    if text[:3] in CODES:
        cur, text = text[:3], text[4:]
    return cur, Decimal(str(float(text.replace(",", ""))))


def parse_line(line):
    date, cat, amount = line.strip().split(",")
    cur, value = parse_amount(amount)
    return date, cat, cur, value


def to_usd(amount, currency, rates):
    rate = Decimal(1) if currency == "USD" else Decimal(str(rates[currency]))
    return (amount * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def monthly(lines, rates):
    out = {}
    for line in lines:
        if not line.strip():
            continue
        date, cat, cur, value = parse_line(line)
        month = date[:7]
        out.setdefault(month, {})
        out[month][cat] = out[month].get(cat, Decimal(0)) + value
    return out
''',
    "tests/test_visible.py": '''import unittest
from decimal import Decimal

from ledger import monthly, parse_amount


class Visible(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(parse_amount("12.40"), ("USD", Decimal("12.40")))

    def test_parentheses(self):
        self.assertEqual(parse_amount("(1,234.50)"), ("USD", Decimal("-1234.50")))

    def test_month(self):
        r = monthly(["2026-01-05,Food,10", "2026-01-07,food,5"], {})
        self.assertEqual(r, {"2026-01": {"food": Decimal("15.00")}})
''',
}

LEDGER_REF = '''from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import csv
import re

CODES = ("USD", "EUR", "GBP")


def parse_amount(text):
    text = text.strip()
    cur = "USD"
    if text[:4] in tuple(c + " " for c in CODES):
        cur, text = text[:3], text[4:].strip()
    neg = text.startswith("(") and text.endswith(")")
    if neg:
        text = text[1:-1]
    if not re.fullmatch(r"-?(\\d{1,3}(,\\d{3})+|\\d+)(\\.\\d+)?", text):
        raise ValueError(text)
    try:
        v = Decimal(text.replace(",", ""))
    except InvalidOperation:
        raise ValueError(text)
    return cur, -v if neg else v


def parse_line(line):
    date, cat, amount = next(csv.reader([line.strip()]))
    cur, value = parse_amount(amount)
    return date, cat, cur, value


def to_usd(amount, currency, rates):
    rate = Decimal(1) if currency == "USD" else Decimal(str(rates[currency]))
    return (amount * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def monthly(lines, rates):
    out = {}
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        date, cat, cur, value = parse_line(line)
        month, cat = date[:7], cat.lower()
        m = out.setdefault(month, {})
        m[cat] = m.get(cat, Decimal(0)) + to_usd(value, cur, rates)
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}
'''

LEDGER_HIDDEN = '''import unittest
from decimal import Decimal

from ledger import monthly, parse_amount, parse_line, to_usd


class Hidden(unittest.TestCase):
    def test_amounts(self):
        self.assertEqual(parse_amount("1,234.50"), ("USD", Decimal("1234.50")))
        self.assertEqual(parse_amount("(1,234.50)"), ("USD", Decimal("-1234.50")))
        self.assertEqual(parse_amount("EUR 3.10"), ("EUR", Decimal("3.10")))
        self.assertEqual(parse_amount("GBP (7)"), ("GBP", Decimal("-7")))
        self.assertEqual(parse_amount("-0.1"), ("USD", Decimal("-0.1")))
        self.assertIsInstance(parse_amount("0.1")[1], Decimal)
        self.assertEqual(str(parse_amount("0.1")[1]), "0.1")

    def test_bad_amounts(self):
        for t in ["12,34", "abc", "1.2.3", "(5", "JPY 4", "1,2345"]:
            with self.assertRaises(ValueError, msg=t):
                parse_amount(t)

    def test_lines(self):
        self.assertEqual(parse_line('2026-01-05,"Food, drinks",EUR 12.40'),
                         ("2026-01-05", "Food, drinks", "EUR", Decimal("12.40")))
        self.assertEqual(parse_line('2026-02-01,"Say ""hi""",(3)'), ("2026-02-01", 'Say "hi"', "USD", Decimal("-3")))
        self.assertEqual(parse_line('2026-02-01,Rent,"1,200.00"'), ("2026-02-01", "Rent", "USD", Decimal("1200.00")))

    def test_rounding(self):
        self.assertEqual(to_usd(Decimal("0.125"), "USD", {}), Decimal("0.13"))
        self.assertEqual(to_usd(Decimal("-0.125"), "USD", {}), Decimal("-0.13"))
        self.assertEqual(to_usd(Decimal("10"), "EUR", {"EUR": 1.0855}), Decimal("10.86"))

    def test_monthly(self):
        lines = ["# header", "", "2026-01-31,Food,EUR 10", "2026-02-01,food,(2.50)", "2026-01-02,FOOD,1",
                 '2026-01-03,"Travel, local",GBP 4.445', "2026-01-04,Zoo,1"]
        r = monthly(lines, {"EUR": 1.1, "GBP": 1.25})
        self.assertEqual(r, {"2026-01": {"food": Decimal("12.00"), "travel, local": Decimal("5.56"),
                                         "zoo": Decimal("1.00")},
                             "2026-02": {"food": Decimal("-2.50")}})
        self.assertEqual(list(r), ["2026-01", "2026-02"])
        self.assertEqual(list(r["2026-01"]), ["food", "travel, local", "zoo"])
'''

DEPS_README = """# deps

`plan.order(jobs)` orders jobs that depend on each other. `jobs` maps a name to `{"after": [names], "priority": int}`.

- A job comes after every job in its `after` list.
- Among the jobs that may run next, the one with the highest priority goes first; ties go to the smaller name.
- A name in an `after` list that is not a job raises `KeyError` with that name as its argument.
- If the jobs cannot all be ordered, `CycleError` is raised; its `jobs` attribute is the sorted list of every job that
  lies on a cycle (a job that depends on itself is on one). Jobs that only wait for a cycle are not on it.

`plan.longest(jobs, hours)` returns `(total, path)` for the chain of dependent jobs with the largest total of
`hours[name]`: `path` lists it from the first job to run to the last. Among chains of the same total, the one whose
path is smallest as a list of names wins. It raises `CycleError` like `order`.
"""

DEPS_CODE = {
    "plan.py": '''class CycleError(Exception):
    def __init__(self, jobs):
        super().__init__(jobs)
        self.jobs = jobs


def order(jobs):
    done, out = set(), []
    while len(out) < len(jobs):
        ready = [n for n, j in jobs.items() if n not in done and all(a in done for a in j["after"])]
        if not ready:
            raise CycleError(sorted(n for n in jobs if n not in done))
        ready.sort(key=lambda n: (jobs[n]["priority"], n))
        n = ready[0]
        done.add(n)
        out.append(n)
    return out


def longest(jobs, hours):
    raise NotImplementedError
''',
    "tests/test_visible.py": '''import unittest

import plan


class Visible(unittest.TestCase):
    def test_simple(self):
        jobs = {"a": {"after": [], "priority": 1}, "b": {"after": ["a"], "priority": 5},
                "c": {"after": [], "priority": 3}}
        self.assertEqual(plan.order(jobs), ["c", "a", "b"])

    def test_longest(self):
        jobs = {"a": {"after": [], "priority": 0}, "b": {"after": ["a"], "priority": 0}}
        self.assertEqual(plan.longest(jobs, {"a": 2, "b": 3}), (5, ["a", "b"]))
''',
}

DEPS_REF = '''import heapq


class CycleError(Exception):
    def __init__(self, jobs):
        super().__init__(jobs)
        self.jobs = jobs


def _check(jobs):
    for j in jobs.values():
        for a in j["after"]:
            if a not in jobs:
                raise KeyError(a)


def _cyclic(jobs):
    """jobs on a cycle: Tarjan's strongly connected components of size > 1, or a self-dependency"""
    index, low, on, stack, out, k = {}, {}, set(), [], [], [0]

    def visit(v):
        index[v] = low[v] = k[0]
        k[0] += 1
        stack.append(v)
        on.add(v)
        for w in jobs[v]["after"]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1 or v in jobs[v]["after"]:
                out.extend(comp)

    import sys
    sys.setrecursionlimit(100000)
    for v in sorted(jobs):
        if v not in index:
            visit(v)
    return sorted(out)


def order(jobs):
    _check(jobs)
    cyc = _cyclic(jobs)
    if cyc:
        raise CycleError(cyc)
    need = {n: len(set(j["after"])) for n, j in jobs.items()}
    users = {n: [] for n in jobs}
    for n, j in jobs.items():
        for a in set(j["after"]):
            users[a].append(n)
    heap = [(-jobs[n]["priority"], n) for n in jobs if need[n] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        _, n = heapq.heappop(heap)
        out.append(n)
        for u in users[n]:
            need[u] -= 1
            if need[u] == 0:
                heapq.heappush(heap, (-jobs[u]["priority"], u))
    return out


def longest(jobs, hours):
    seq = order(jobs)
    best = {}
    for n in seq:
        cands = [(best[a][0] + hours[n], best[a][1] + [n]) for a in jobs[n]["after"]]
        cands.append((hours[n], [n]))
        top = max(c[0] for c in cands)
        best[n] = (top, min(c[1] for c in cands if c[0] == top))
    top = max(v[0] for v in best.values())
    return top, min(v[1] for v in best.values() if v[0] == top)
'''

DEPS_HIDDEN = '''import unittest

import plan


def J(after=(), p=0):
    return {"after": list(after), "priority": p}


class Hidden(unittest.TestCase):
    def test_priority_and_ties(self):
        jobs = {"b": J(p=2), "a": J(p=2), "c": J(["a"], 9), "d": J(p=1)}
        self.assertEqual(plan.order(jobs), ["a", "c", "b", "d"])

    def test_unknown(self):
        with self.assertRaises(KeyError) as e:
            plan.order({"a": J(["zz"])})
        self.assertEqual(e.exception.args[0], "zz")

    def test_cycle_members_only(self):
        jobs = {"a": J(["b"]), "b": J(["c"]), "c": J(["a"]), "d": J(["a"]), "e": J(["e"]), "f": J()}
        with self.assertRaises(plan.CycleError) as e:
            plan.order(jobs)
        self.assertEqual(e.exception.jobs, ["a", "b", "c", "e"])

    def test_big_chain(self):
        jobs = {f"j{i:05d}": J([f"j{i - 1:05d}"] if i else [], i % 7) for i in range(20000)}
        self.assertEqual(plan.order(jobs), sorted(jobs))

    def test_longest(self):
        jobs = {"a": J(), "b": J(["a"]), "c": J(["a"]), "d": J(["b", "c"]), "e": J()}
        h = {"a": 1, "b": 2, "c": 2, "d": 1, "e": 4}
        self.assertEqual(plan.longest(jobs, h), (4, ["a", "b", "d"]))
        h["e"] = 5
        self.assertEqual(plan.longest(jobs, h), (5, ["e"]))

    def test_longest_cycle(self):
        with self.assertRaises(plan.CycleError):
            plan.longest({"a": J(["a"])}, {"a": 1})
'''

CACHE_README = """# ttlcache

`TTLCache(capacity, ttl, clock)`: a map of at most `capacity` entries, each living `ttl` seconds from its last
`put`. `clock()` returns the current time in seconds.

- An entry is expired when `clock() >= put time + ttl`. Expired entries are never returned and never counted.
- `get(key)` returns the value and makes the entry the most recently used, or raises `KeyError` (a miss) if the key
  is absent or expired; an expired entry found this way is removed.
- `put(key, value)` stores the value, restarts its time to live and makes it the most recently used. If a new key
  would exceed the capacity, first every expired entry is removed; if still full, the least recently used goes.
- `delete(key)` removes an entry if present (expired or not) and returns whether a live entry was removed.
- `len(cache)` counts the live entries only.
- `stats()` returns `{"hits", "misses", "evictions", "expirations"}`: `get` hits and misses; `evictions` counts only
  least-recently-used removals; `expirations` counts expired entries removed by any path (`get`, `put`, `delete`).
"""

CACHE_CODE = {
    "ttlcache.py": '''from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self.data = OrderedDict()
        self.s = {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0}

    def get(self, key):
        if key not in self.data:
            self.s["misses"] += 1
            raise KeyError(key)
        value, t = self.data[key]
        if self.clock() > t + self.ttl:
            self.s["misses"] += 1
            raise KeyError(key)
        self.s["hits"] += 1
        return value

    def put(self, key, value):
        if key not in self.data and len(self.data) >= self.capacity:
            self.data.popitem(last=False)
            self.s["evictions"] += 1
        self.data[key] = (value, self.clock())

    def delete(self, key):
        return self.data.pop(key, None) is not None

    def __len__(self):
        return len(self.data)

    def stats(self):
        return dict(self.s)
''',
    "tests/test_visible.py": '''import unittest

from ttlcache import TTLCache


class Visible(unittest.TestCase):
    def test_basic(self):
        now = [0]
        c = TTLCache(2, 10, lambda: now[0])
        c.put("a", 1)
        self.assertEqual(c.get("a"), 1)
        now[0] = 10
        with self.assertRaises(KeyError):
            c.get("a")
''',
}

CACHE_REF = '''from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock):
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self.data = OrderedDict()
        self.s = {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0}

    def _expired(self, key):
        return self.clock() >= self.data[key][1] + self.ttl

    def get(self, key):
        if key in self.data and self._expired(key):
            del self.data[key]
            self.s["expirations"] += 1
        if key not in self.data:
            self.s["misses"] += 1
            raise KeyError(key)
        self.data.move_to_end(key)
        self.s["hits"] += 1
        return self.data[key][0]

    def put(self, key, value):
        if key not in self.data and len(self.data) >= self.capacity:
            for k in [k for k in self.data if self._expired(k)]:
                del self.data[k]
                self.s["expirations"] += 1
            if len(self.data) >= self.capacity:
                self.data.popitem(last=False)
                self.s["evictions"] += 1
        self.data[key] = (value, self.clock())
        self.data.move_to_end(key)

    def delete(self, key):
        if key not in self.data:
            return False
        live = not self._expired(key)
        del self.data[key]
        if not live:
            self.s["expirations"] += 1
        return live

    def __len__(self):
        return sum(1 for k in self.data if not self._expired(k))

    def stats(self):
        return dict(self.s)
'''

CACHE_HIDDEN = '''import unittest

from ttlcache import TTLCache


class Hidden(unittest.TestCase):
    def setUp(self):
        self.now = [0.0]
        self.c = TTLCache(3, 10, lambda: self.now[0])

    def test_expiry_edge(self):
        self.c.put("a", 1)
        self.now[0] = 9.999
        self.assertEqual(self.c.get("a"), 1)
        self.now[0] = 10.0
        with self.assertRaises(KeyError):
            self.c.get("a")
        self.assertEqual(self.c.stats(), {"hits": 1, "misses": 1, "evictions": 0, "expirations": 1})

    def test_lru_order(self):
        for k in "abc":
            self.c.put(k, k)
        self.c.get("a")
        self.c.put("d", 4)
        self.assertEqual(sorted(self.c.data) if hasattr(self.c, "data") else None, sorted("acd"))
        with self.assertRaises(KeyError):
            self.c.get("b")
        self.assertEqual(self.c.stats()["evictions"], 1)

    def test_put_refreshes(self):
        self.c.put("a", 1)
        self.now[0] = 8
        self.c.put("a", 2)
        self.now[0] = 15
        self.assertEqual(self.c.get("a"), 2)

    def test_expired_first(self):
        self.c.put("a", 1)
        self.now[0] = 5
        self.c.put("b", 2)
        self.c.put("c", 3)
        self.now[0] = 11
        self.c.put("d", 4)
        self.assertEqual(len(self.c), 3)
        self.assertEqual(self.c.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 1})
        self.assertEqual([self.c.get(k) for k in "bcd"], [2, 3, 4])

    def test_len_and_delete(self):
        self.c.put("a", 1)
        self.c.put("b", 2)
        self.now[0] = 10
        self.assertEqual(len(self.c), 0)
        self.assertFalse(self.c.delete("a"))
        self.assertFalse(self.c.delete("zz"))
        self.c.put("c", 3)
        self.assertTrue(self.c.delete("c"))
        self.assertEqual(self.c.stats()["expirations"], 1)
'''

FMT_README = """# fmt

`justify(text, width)` returns the lines of `text` set in a column of `width` characters (`width >= 1`).

- Paragraphs are separated by one or more blank lines (lines of only spaces count as blank); in the output they are
  separated by exactly one empty line. Leading and trailing blank lines are dropped.
- Words are runs of non-space characters; any run of spaces or newlines between them is one break.
- Lines are filled greedily: as many words as fit, separated by single spaces.
- Every line of a paragraph but its last is justified to exactly `width` characters by widening the gaps between its
  words; when the extra spaces do not divide evenly, the gaps on the left get one more. A line of one word is left as
  it is (no trailing spaces).
- The last line of a paragraph is not justified.
- A word longer than `width` is cut into pieces of `width` characters (the last piece may be shorter); each piece is a
  word of its own. No output line ends with a space.
"""

FMT_CODE = {
    "fmt.py": '''def justify(text, width):
    out = []
    for para in text.split("\\n\\n"):
        words = para.split(" ")
        line = []
        for w in words:
            if line and len(" ".join(line + [w])) > width:
                out.append(spread(line, width))
                line = []
            line.append(w)
        if line:
            out.append(" ".join(line))
        out.append("")
    return out


def spread(words, width):
    if len(words) == 1:
        return words[0]
    gaps = len(words) - 1
    extra = width - sum(map(len, words))
    each, rest = divmod(extra, gaps)
    s = ""
    for i, w in enumerate(words[:-1]):
        s += w + " " * (each + (1 if i >= gaps - rest else 0))
    return s + words[-1]
''',
    "tests/test_visible.py": '''import unittest

from fmt import justify


class Visible(unittest.TestCase):
    def test_one(self):
        self.assertEqual(justify("a bb ccc dddd", 8), ["a     bb", "ccc dddd"])
''',
}

FMT_REF = '''import re


def justify(text, width):
    paras = [p.split() for p in re.split(r"\\n[ \\t]*\\n(?:[ \\t]*\\n)*", text)]
    out = []
    for words in paras:
        words = [w[i:i + width] for w in words for i in range(0, len(w), width)]
        if not words:
            continue
        if out:
            out.append("")
        line = []
        for w in words:
            if line and len(" ".join(line + [w])) > width:
                out.append(spread(line, width))
                line = []
            line.append(w)
        out.append(" ".join(line))
    return out


def spread(words, width):
    if len(words) == 1:
        return words[0]
    gaps = len(words) - 1
    each, rest = divmod(width - sum(map(len, words)), gaps)
    return "".join(w + " " * (each + (1 if i < rest else 0)) for i, w in enumerate(words[:-1])) + words[-1]
'''

FMT_HIDDEN = '''import unittest

from fmt import justify


class Hidden(unittest.TestCase):
    def test_left_gaps(self):
        self.assertEqual(justify("aa b c d eee", 10), ["aa  b  c d", "eee"])

    def test_breaks(self):
        self.assertEqual(justify("one   two\\nthree  four", 9), ["one   two", "three", "four"])

    def test_paragraphs(self):
        t = "\\n  \\nalpha beta\\n\\n \\n\\ngamma delta epsilon\\n\\n"
        self.assertEqual(justify(t, 11), ["alpha beta", "", "gamma delta", "epsilon"])

    def test_long_word(self):
        self.assertEqual(justify("x abcdefghij y", 4), ["x", "abcd", "efgh", "ij y"])

    def test_single_word_lines(self):
        self.assertEqual(justify("hello world", 5), ["hello", "world"])

    def test_no_trailing(self):
        for line in justify("aa bb cc dd ee ff gg hh ii jj kk ll mm", 7):
            self.assertFalse(line.endswith(" "))
            self.assertLessEqual(len(line), 7)

    def test_empty(self):
        self.assertEqual(justify("  \\n\\n ", 5), [])
'''

TASKS = {
    "ledger": dict(files=dict(LEDGER_CODE, **{"README.md": LEDGER_README}), ref={"ledger/core.py": LEDGER_REF},
                   hidden=LEDGER_HIDDEN),
    "deps": dict(files=dict(DEPS_CODE, **{"README.md": DEPS_README}), ref={"plan.py": DEPS_REF}, hidden=DEPS_HIDDEN),
    "cache": dict(files=dict(CACHE_CODE, **{"README.md": CACHE_README}), ref={"ttlcache.py": CACHE_REF},
                  hidden=CACHE_HIDDEN),
    "fmt": dict(files=dict(FMT_CODE, **{"README.md": FMT_README}), ref={"fmt.py": FMT_REF}, hidden=FMT_HIDDEN),
}


def write(root, files):
    for path, text in files.items():
        p = os.path.join(root, path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)


def make(task, root):
    """the task's repository at root (what the agent sees)"""
    write(root, TASKS[task]["files"])


def grade(task, root, run):
    """the hidden tests against the code at root, in a copy: (passed, total). run(argv, cwd, timeout) runs a command
    (sandboxed by the caller) and returns (exit code, output)."""
    import shutil
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "w")
        shutil.copytree(root, work, ignore=shutil.ignore_patterns("tests", ".git", "__pycache__"))
        write(work, {"hidden/test_hidden.py": TASKS[task]["hidden"]})
        code, out = run([sys.executable, "-m", "unittest", "discover", "-s", "hidden"], work, 300)
        total = TASKS[task]["hidden"].count("    def test_")
        failed = 0
        for ln in out.splitlines():
            if ln.startswith("FAILED ("):
                failed = sum(int(x.split("=")[1]) for x in ln[8:-1].split(", ") if "=" in x)
        if code != 0 and failed == 0:
            failed = total
        return total - min(failed, total), total


def plain(argv, cwd, timeout):
    p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def selftest():
    """every task's hidden tests pass on its reference and fail on what it ships; returns the failures"""
    bad = []
    for task in TASKS:
        with tempfile.TemporaryDirectory() as tmp:
            make(task, tmp)
            shipped = grade(task, tmp, plain)
            write(tmp, TASKS[task]["ref"])
            ref = grade(task, tmp, plain)
            if ref[0] != ref[1] or shipped[0] == shipped[1]:
                bad.append(f"{task}: reference {ref}, shipped {shipped}")
    return bad
