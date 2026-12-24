"""Hard math and logic items, generated from a seed with exact answers computed by code (and checked by a second
method where one exists: selftest()). Each item: id, part, prompt, answer (a string), max_tokens."""

import itertools
import random
from fractions import Fraction

TAIL = "\n\nEnd your reply with one final line of the form `ANSWER: <answer>` and nothing after it."
MAX_TOKENS = 24000

ATTRS = {
    "color": ["red", "green", "blue", "yellow", "white", "black"],
    "pet": ["cat", "dog", "parrot", "fish", "horse", "rabbit"],
    "drink": ["tea", "coffee", "milk", "juice", "water", "cocoa"],
    "job": ["baker", "pilot", "nurse", "farmer", "judge", "miner"],
    "sport": ["chess", "tennis", "rowing", "fencing", "golf", "boxing"],
    "city": ["Oslo", "Lima", "Cairo", "Perth", "Quito", "Riga"],
}


# --- logic grids: houses 1..n in a row, an attribute's values one per house; clues pruned to a minimal set ---

def grid_holds(c, pos):
    """clue c on pos[attr][value] -> house (pos may lack attributes: then the clue holds)"""
    kind, a, v, b, w = c
    if a not in pos or (b is not None and b not in pos):
        return True
    x = pos[a][v]
    y = pos[b][w] if b is not None else w
    return {"at": x == y, "notat": x != y, "same": x == y, "diff": x != y, "left": x + 1 == y,
            "before": x < y, "next": abs(x - y) == 1}[kind]


def grid_count(attrs, n, clues, cap=2):
    """solutions of the clues, up to cap: variables (attribute, value) -> house, forward checking with the smallest
    domain first, a house taken once per attribute"""
    dom = {(a, v): set(range(1, n + 1)) for a, vals in attrs.items() for v in vals}
    for kind, a, v, b, w in clues:
        if b is None:
            dom[(a, v)] &= {w} if kind == "at" else set(range(1, n + 1)) - {w}
    rel = {}
    for c in clues:
        if c[3] is not None:
            rel.setdefault((c[1], c[2]), []).append(((c[3], c[4]), c[0], False))
            rel.setdefault((c[3], c[4]), []).append(((c[1], c[2]), c[0], True))
    ok = {"same": lambda x, y: x == y, "diff": lambda x, y: x != y, "left": lambda x, y: x + 1 == y,
          "before": lambda x, y: x < y, "next": lambda x, y: abs(x - y) == 1}
    found = [0]

    def go(dom):
        if any(not d for d in dom.values()):
            return False
        free = [k for k, d in dom.items() if len(d) > 1]
        if not free:
            found[0] += 1
            return found[0] >= cap
        var = min(free, key=lambda k: len(dom[k]))
        for h in sorted(dom[var]):
            d = {k: set(x) for k, x in dom.items()}
            d[var] = {h}
            if prune(d, [var]) and go(d):
                return True
        return False

    def prune(d, queue):
        while queue:
            var = queue.pop()
            if len(d[var]) != 1:
                continue
            h = next(iter(d[var]))
            for k in d:
                if k[0] == var[0] and k != var and h in d[k]:
                    d[k].discard(h)
                    if not d[k]:
                        return False
                    queue.append(k)
            for other, kind, flip in rel.get(var, []):
                keep = {y for y in d[other] if (ok[kind](y, h) if flip else ok[kind](h, y))}
                if keep != d[other]:
                    if not keep:
                        return False
                    d[other] = keep
                    queue.append(other)
        return True

    start = {k: set(x) for k, x in dom.items()}
    if prune(start, [k for k, x in start.items() if len(x) == 1]):
        go(start)
    return found[0]


def grid_clue(rng, attrs, sol, n):
    a, b = rng.sample(list(attrs), 2)
    v, w = rng.choice(attrs[a]), rng.choice(attrs[b])
    x, y = sol[a][v], sol[b][w]
    kinds = ["same" if x == y else "diff", "notat"]
    if x + 1 == y:
        kinds += ["left", "left"]
    if x < y:
        kinds.append("before")
    if abs(x - y) == 1:
        kinds += ["next", "next"]
    kind = rng.choice(kinds)
    if kind == "notat":
        return ("notat", a, v, None, rng.choice([h for h in range(1, n + 1) if h != x]))
    return (kind, a, v, b, w)


def grid_text(c):
    kind, a, v, b, w = c
    who = lambda at, val: f"the person whose {at} is {val}"
    if kind == "at":
        return f"{who(a, v).capitalize()} lives in house {w}."
    if kind == "notat":
        return f"{who(a, v).capitalize()} does not live in house {w}."
    rel = {"same": "is the same person as", "diff": "is not the same person as",
           "left": "lives directly to the left of", "before": "lives somewhere to the left of",
           "next": "lives next to"}[kind]
    return f"{who(a, v).capitalize()} {rel} {who(b, w)}."


def logic_grid(rng, n, k):
    attrs = {a: ATTRS[a][:n] for a in rng.sample(sorted(ATTRS), k)}
    sol = {a: dict(zip(vals, rng.sample(range(1, n + 1), n))) for a, vals in attrs.items()}
    clues = []
    while grid_count(attrs, n, clues) > 1:
        clues.extend(grid_clue(rng, attrs, sol, n) for _ in range(3))
    for c in rng.sample(clues, len(clues)):
        rest = [d for d in clues if d is not c]
        if grid_count(attrs, n, rest) == 1:
            clues = rest
    ask = rng.choice(list(attrs))
    answer = ",".join(v for h in range(1, n + 1) for v, x in sol[ask].items() if x == h)
    lines = "\n".join(f"{i + 1}. {grid_text(c)}" for i, c in enumerate(rng.sample(clues, len(clues))))
    desc = "; ".join(f"{a}: {', '.join(vals)}" for a, vals in attrs.items())
    prompt = (f"{n} houses stand in a row, numbered 1 to {n} from left to right. One person lives in each house. "
              f"Each person has exactly one value of each attribute below, and no two people share a value:\n{desc}\n\n"
              f"Clues:\n{lines}\n\nThe clues have exactly one solution. Give the {ask} of the person in each house, "
              f"from house 1 to house {n}, as a comma-separated list (for example `{','.join(attrs[ask])}`)." + TAIL)
    return prompt, answer


# --- counting by DP: strings over {A, B, C} ---

def strings_count(n, k, bad, no_repeat):
    """strings of length n over ABC with exactly k A's, without the substring bad, no two equal letters adjacent
    when no_repeat: DP over (the last len(bad) - 1 letters, A's so far)"""
    m = len(bad) - 1
    dp = {("", 0): 1}
    for _ in range(n):
        nxt = {}
        for (tail, a), c in dp.items():
            for ch in "ABC":
                if no_repeat and tail and tail[-1] == ch:
                    continue
                s = tail + ch
                if s.endswith(bad) or a + (ch == "A") > k:
                    continue
                key = (s[-m:] if m else "", a + (ch == "A"))
                nxt[key] = nxt.get(key, 0) + c
        dp = nxt
    return sum(c for (_, a), c in dp.items() if a == k)


def strings_brute(n, k, bad, no_repeat):
    return sum(1 for t in itertools.product("ABC", repeat=n)
               if t.count("A") == k and bad not in "".join(t)
               and not (no_repeat and any(x == y for x, y in zip(t, t[1:]))))


def strings_item(rng, n):
    k = rng.randint(n // 4, n // 2)
    bad = "".join(rng.choice("ABC") for _ in range(rng.choice([3, 4])))
    no_repeat = rng.random() < 0.5
    rule = " No two adjacent letters are equal." if no_repeat else ""
    prompt = (f"How many strings of length {n} over the alphabet {{A, B, C}} contain exactly {k} letters A and do not "
              f"contain {bad} as a contiguous substring?{rule}" + TAIL)
    return prompt, str(strings_count(n, k, bad, no_repeat))


# --- random walks: expected steps to hit a vertex, exact ---

def walk_graph(rng, n, extra):
    edges = {(i, rng.randrange(i)) for i in range(1, n)}
    while len(edges) < n - 1 + extra:
        a, b = rng.sample(range(n), 2)
        edges.add((max(a, b), min(a, b)))
    return sorted(edges)


def walk_expect(n, edges, s, t):
    adj = {v: [] for v in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    idx = [v for v in range(n) if v != t]
    m = len(idx)
    A = [[Fraction(0)] * (m + 1) for _ in range(m)]
    for r, v in enumerate(idx):
        A[r][r] = Fraction(1)
        A[r][m] = Fraction(1)
        for u in adj[v]:
            if u != t:
                A[r][idx.index(u)] -= Fraction(1, len(adj[v]))
    for c in range(m):
        p = next(r for r in range(c, m) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        for r in range(m):
            if r != c and A[r][c] != 0:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return A[idx.index(s)][m] / A[idx.index(s)][idx.index(s)]


def walk_item(rng, n, extra):
    edges = walk_graph(rng, n, extra)
    s, t = rng.sample(range(n), 2)
    e = walk_expect(n, edges, s, t)
    names = [chr(ord("P") + i) for i in range(n)]
    elist = ", ".join(f"{names[a]}-{names[b]}" for a, b in edges)
    prompt = (f"A token walks on the undirected graph with vertices {', '.join(names)} and edges {elist}. At each step it "
              f"moves to a neighbour of its vertex chosen uniformly at random. It starts at {names[s]}. The expected "
              f"number of steps until it first reaches {names[t]} is p/q in lowest terms. Find p + q." + TAIL)
    return prompt, str(e.numerator + e.denominator)


# --- dice: the spread of a roll ---

def dice_item(rng, n, s):
    d = rng.randint(1, s - 2)
    hits = sum(1 for r in itertools.product(range(1, s + 1), repeat=n) if max(r) - min(r) == d)
    p = Fraction(hits, s ** n)
    prompt = (f"{n} fair {s}-sided dice (faces 1 to {s}) are rolled. The probability that the largest face shown minus "
              f"the smallest face shown equals exactly {d} is p/q in lowest terms. Find p + q." + TAIL)
    return prompt, str(p.numerator + p.denominator)


def dice_closed(n, s, d):
    """the same count by inclusion-exclusion over windows [lo, lo + d] (selftest's second method)"""
    within = lambda w: w ** n if w > 0 else 0
    exact = lambda w: within(w) - 2 * within(w - 1) + within(w - 2) if w >= 2 else within(w)
    return (s - d) * exact(d + 1)


# --- number theory: pairs by gcd and lcm ---

def pairs_item(rng, n):
    g = rng.choice([1, 2, 3, 6])
    cap = rng.randint(n * n // 8, n * n // 3)
    count = sum(1 for a in range(g, n + 1, g) for b in range(g, n + 1, g)
                if _gcd(a, b) == g and a * b // g <= cap)
    prompt = (f"How many ordered pairs (a, b) of integers with 1 <= a, b <= {n} have gcd(a, b) = {g} and "
              f"lcm(a, b) <= {cap}?" + TAIL)
    return prompt, str(count)


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


# --- shortest paths with discount tickets ---

def tickets_item(rng, n, m, k):
    edges = {}
    order = list(range(n))
    rng.shuffle(order)
    for a, b in zip(order, order[1:]):
        edges[(a, b)] = rng.randint(5, 60)
    while len(edges) < m:
        a, b = rng.sample(range(n), 2)
        edges.setdefault((a, b), rng.randint(5, 99))
    s, t = order[0], order[-1]
    best = tickets_cost(n, edges, s, t, k)
    names = [f"N{i}" for i in range(n)]
    elist = "\n".join(f"{names[a]} -> {names[b]}: {w}" for (a, b), w in sorted(edges.items()))
    prompt = (f"One-way roads and their tolls:\n{elist}\n\nYou travel from {names[s]} to {names[t]} and hold {k} "
              f"discount tickets; each ticket, used on one road, halves that road's toll (rounded down), at most one "
              f"ticket per road. What is the least total toll?" + TAIL)
    return prompt, str(best)


def tickets_cost(n, edges, s, t, k):
    """Bellman-Ford over (vertex, tickets used): every state relaxed until nothing changes"""
    inf = float("inf")
    d = {(v, j): inf for v in range(n) for j in range(k + 1)}
    d[(s, 0)] = 0
    for _ in range(n * (k + 1)):
        changed = False
        for (a, b), w in edges.items():
            for j in range(k + 1):
                if d[(a, j)] + w < d[(b, j)]:
                    d[(b, j)], changed = d[(a, j)] + w, True
                if j < k and d[(a, j)] + w // 2 < d[(b, j + 1)]:
                    d[(b, j + 1)], changed = d[(a, j)] + w // 2, True
        if not changed:
            break
    return min(d[(t, j)] for j in range(k + 1))


# --- modular power towers ---

def tower_item(rng):
    a, b, c = rng.randint(3, 19), rng.randint(3, 9), rng.randint(3, 6)
    m = rng.choice([2 ** rng.randint(4, 7) * 3 ** rng.randint(1, 3) * rng.choice([5, 7, 11, 13]),
                    rng.randint(1000, 9999)])
    prompt = f"Compute {a}^({b}^{c}) mod {m}, where the exponent {b}^{c} is evaluated first." + TAIL
    return prompt, str(pow(a, b ** c, m))


# --- combinatorial games: Grundy values ---

def game_grundy(limit, moves, split):
    g = [0] * (limit + 1)
    for x in range(1, limit + 1):
        opts = {g[x - r] for r in moves if r <= x}
        if split:
            opts |= {g[i] ^ g[x - i] for i in range(1, (x + 1) // 2) if i != x - i}
        g[x] = next(v for v in itertools.count() if v not in opts)
    return g


def game_item(rng):
    moves = sorted(rng.sample(range(1, 8), 3))
    split = rng.random() < 0.6
    piles = [rng.randint(8, 40) for _ in range(rng.randint(3, 4))]
    g = game_grundy(max(piles), moves, split)
    total = 0
    x = 0
    for p in piles:
        x ^= g[p]
    for i, p in enumerate(piles):
        rest = x ^ g[p]
        total += sum(1 for r in moves if r <= p and g[p - r] == rest)
        if split:
            total += sum(1 for a in range(1, (p + 1) // 2) if a != p - a and g[a] ^ g[p - a] == rest)
    rule = (" Instead of removing stones, a player may split one pile into two nonempty piles of different sizes."
            if split else "")
    prompt = (f"Two players alternate moves on piles of stones of sizes {', '.join(map(str, piles))}. A move removes "
              f"exactly {', '.join(map(str, moves[:-1]))} or {moves[-1]} stones from one pile.{rule} A player who "
              f"cannot move loses. How many different moves win for the first player (moves that leave a position "
              f"the second player loses with perfect play)? Two moves differ if they act on different piles or "
              f"leave different pile sizes." + TAIL)
    return prompt, str(total)


def game_brute(piles, moves, split):
    """the number of winning first moves by plain minimax over sorted pile tuples (selftest's second method)"""
    from functools import lru_cache

    def succ(state):
        out = set()
        for i, p in enumerate(state):
            rest = state[:i] + state[i + 1:]
            for r in moves:
                if r <= p:
                    out.add(tuple(sorted(rest + ((p - r,) if p - r else ()))))
            if split:
                for a in range(1, (p + 1) // 2):
                    if a != p - a:
                        out.add(tuple(sorted(rest + (a, p - a))))
        return out

    @lru_cache(None)
    def wins(state):
        return any(not wins(s) for s in succ(state))

    count = 0
    for i, p in enumerate(piles):
        rest = tuple(piles[:i] + piles[i + 1:])
        ends = [tuple(sorted(rest + ((p - r,) if p - r else ()))) for r in moves if r <= p]
        if split:
            ends += [tuple(sorted(rest + (a, p - a))) for a in range(1, (p + 1) // 2) if a != p - a]
        count += sum(1 for e in ends if not wins(e))
    return count


FAMILIES = [
    ("grid", lambda r: logic_grid(r, 6, 5)),
    ("strings", lambda r: strings_item(r, r.randint(15, 20))),
    ("walk", lambda r: walk_item(r, r.randint(7, 8), r.randint(3, 5))),
    ("dice", lambda r: dice_item(r, r.randint(5, 6), r.randint(6, 8))),
    ("pairs", lambda r: pairs_item(r, r.randint(300, 600))),
    ("tickets", lambda r: tickets_item(r, r.randint(14, 18), r.randint(34, 44), 2)),
    ("tower", tower_item),
    ("game", game_item),
]


def items(seed, per_family):
    rng = random.Random(f"math-{seed}")
    out = []
    for name, make in FAMILIES:
        for i in range(per_family):
            prompt, answer = make(rng)
            out.append(dict(id=f"math-{name}-{i}", part="math", prompt=prompt, answer=answer, max_tokens=MAX_TOKENS))
    return out


def selftest():
    """each family's truth against a second method on small cases; returns the failures"""
    rng = random.Random(1)
    bad = []
    for _ in range(20):
        n, k = rng.randint(5, 10), rng.randint(0, 5)
        pat = "".join(rng.choice("ABC") for _ in range(rng.choice([2, 3])))
        nr = rng.random() < 0.5
        if strings_count(n, k, pat, nr) != strings_brute(n, k, pat, nr):
            bad.append(f"strings {n} {k} {pat} {nr}")
    for L in range(2, 7):
        path = [(i + 1, i) for i in range(L)]
        if walk_expect(L + 1, path, 0, L) != L * L:
            bad.append(f"walk path {L}")
    for n, s in [(3, 6), (4, 5), (5, 6)]:
        for d in range(0, s):
            brute = sum(1 for r in itertools.product(range(1, s + 1), repeat=n) if max(r) - min(r) == d)
            if brute != dice_closed(n, s, d):
                bad.append(f"dice {n} {s} {d}")
    for _ in range(6):
        moves = sorted(rng.sample(range(1, 6), 3))
        split = rng.random() < 0.5
        piles = [rng.randint(1, 9) for _ in range(3)]
        g = game_grundy(max(piles), moves, split)
        x = 0
        for p in piles:
            x ^= g[p]
        fast = 0
        for p in piles:
            rest = x ^ g[p]
            fast += sum(1 for r in moves if r <= p and g[p - r] == rest)
            if split:
                fast += sum(1 for a in range(1, (p + 1) // 2) if a != p - a and g[a] ^ g[p - a] == rest)
        if fast != game_brute(piles, moves, split):
            bad.append(f"game {piles} {moves} {split}")
    attrs = {a: ATTRS[a][:4] for a in ["color", "pet", "drink"]}
    for _ in range(30):
        sol = {a: dict(zip(v, rng.sample(range(1, 5), 4))) for a, v in attrs.items()}
        clues = [grid_clue(rng, attrs, sol, 4) for _ in range(rng.randint(2, 9))]
        brute = 0
        for perms in itertools.product(itertools.permutations(range(1, 5)), repeat=3):
            pos = {a: dict(zip(attrs[a], p)) for a, p in zip(attrs, perms)}
            brute += all(grid_holds(c, pos) for c in clues)
        if grid_count(attrs, 4, clues, cap=10 ** 6) != brute:
            bad.append(f"grid count {clues}")
    return bad
