"""Hard coding items: the model writes a Python program (stdin to stdout), graded by hidden tests. Each problem has a
brute-force reference for small random tests and a fast reference for large ones; selftest() holds the two to each
other on random small inputs."""

import random
from collections import deque

TAIL = ("\n\nWrite a complete Python 3 program that reads the input from standard input and prints the answer. Only "
        "the standard library is available. Large tests run under a time limit of {limit} seconds each, so the "
        "program must be efficient. Put the whole program in one ```python code block in your final answer.")
MAX_TOKENS = 28000


# --- distinct palindromic substrings ---

def pal_brute(s):
    return len({s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1]})


def pal_fast(s):
    """the palindromic tree: one node per distinct palindrome"""
    length, link, nxt = [-1, 0], [0, 0], [{}, {}]
    last = 1
    for i, ch in enumerate(s):
        cur = last
        while True:
            j = i - length[cur] - 1
            if j >= 0 and s[j] == ch:
                break
            cur = link[cur]
        if ch in nxt[cur]:
            last = nxt[cur][ch]
            continue
        length.append(length[cur] + 2)
        nxt.append({})
        node = len(length) - 1
        nxt[cur][ch] = node
        if length[node] == 1:
            link.append(1)
        else:
            p = link[cur]
            while True:
                j = i - length[p] - 1
                if j >= 0 and s[j] == ch:
                    break
                p = link[p]
            link.append(nxt[p][ch])
        last = node
    return len(length) - 2


def pal_gen(rng, n):
    k = rng.choice([2, 3, 4])
    return "".join(rng.choice("abcd"[:k]) for _ in range(n))


PAL = dict(
    name="palindromes",
    statement=("Given a string s of lowercase letters (1 <= |s| <= 200000), print the number of distinct non-empty "
               "substrings of s that are palindromes.\n\nInput: one line with s.\nOutput: one integer."),
    small=lambda r: pal_gen(r, r.randint(1, 30)), large=lambda r: pal_gen(r, 200000),
    brute=lambda i: str(pal_brute(i.strip())), fast=lambda i: str(pal_fast(i.strip())))


# --- fewest changes to make an array strictly increasing ---

def inc_brute(a):
    n = len(a)
    best = [1] * n
    for j in range(n):
        for i in range(j):
            if a[j] - a[i] >= j - i:
                best[j] = max(best[j], best[i] + 1)
    return n - max(best)


def inc_fast(a):
    import bisect
    tails = []
    for i, x in enumerate(a):
        v = x - i
        k = bisect.bisect_right(tails, v)
        if k == len(tails):
            tails.append(v)
        else:
            tails[k] = v
    return len(a) - len(tails)


def inc_gen(rng, n, hi):
    """a rising trend with noise and a few drops, so neither almost all nor almost none of the elements must change"""
    step = rng.randint(1, 3) * hi
    a = [i * step + rng.randint(-4 * hi, 4 * hi) - (rng.randint(0, 50 * hi) if rng.random() < 0.01 else 0)
         for i in range(n)]
    return f"{n}\n{' '.join(map(str, a))}\n"


def ints(i):
    return [int(x) for x in i.split()]


INC = dict(
    name="increasing",
    statement=("You are given an array of n integers (1 <= n <= 200000, |a_i| <= 10^9). In one operation you may "
               "replace any element by any integer. Print the least number of operations that make the array "
               "strictly increasing.\n\nInput: n, then the n integers.\nOutput: one integer."),
    small=lambda r: inc_gen(r, r.randint(1, 12), 2), large=lambda r: inc_gen(r, 200000, 1000),
    brute=lambda i: str(inc_brute(ints(i)[1:])), fast=lambda i: str(inc_fast(ints(i)[1:])))


# --- subarrays whose spread is at most K ---

def spread_brute(a, k):
    return sum(1 for i in range(len(a)) for j in range(i, len(a)) if max(a[i:j + 1]) - min(a[i:j + 1]) <= k)


def spread_fast(a, k):
    mx, mn, lo, total = deque(), deque(), 0, 0
    for hi, x in enumerate(a):
        while mx and a[mx[-1]] <= x:
            mx.pop()
        mx.append(hi)
        while mn and a[mn[-1]] >= x:
            mn.pop()
        mn.append(hi)
        while a[mx[0]] - a[mn[0]] > k:
            lo += 1
            if mx[0] < lo:
                mx.popleft()
            if mn[0] < lo:
                mn.popleft()
        total += hi - lo + 1
    return total


def spread_gen(rng, n, hi):
    return f"{n} {rng.randint(0, hi)}\n{' '.join(str(rng.randint(0, hi)) for _ in range(n))}\n"


SPREAD = dict(
    name="spread",
    statement=("Given n integers a_1..a_n (1 <= n <= 300000, 0 <= a_i <= 10^9) and K (0 <= K <= 10^9), print the "
               "number of pairs (l, r), l <= r, such that max(a_l..a_r) - min(a_l..a_r) <= K.\n\nInput: n and K, "
               "then the n integers.\nOutput: one integer."),
    small=lambda r: spread_gen(r, r.randint(1, 25), 12), large=lambda r: spread_gen(r, 300000, 10 ** 9),
    brute=lambda i: str(spread_brute(ints(i)[2:], ints(i)[1])), fast=lambda i: str(spread_fast(ints(i)[2:], ints(i)[1])))


# --- a grid path that may break k walls ---

def grid_parse(i):
    lines = i.split("\n")
    h, w, k = map(int, lines[0].split())
    return h, w, k, lines[1:1 + h]


def grid_fast(h, w, k, g):
    inf = float("inf")
    dist = [[[inf] * (k + 1) for _ in range(w)] for _ in range(h)]
    dist[0][0][0] = 0
    q = deque([(0, 0, 0)])
    while q:
        y, x, b = q.popleft()
        d = dist[y][x][b]
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                nb = b + (g[ny][nx] == "#")
                if nb <= k and dist[ny][nx][nb] > d + 1:
                    dist[ny][nx][nb] = d + 1
                    q.append((ny, nx, nb))
    best = min(dist[h - 1][w - 1])
    return -1 if best == inf else best


def grid_brute(h, w, k, g):
    """every set of at most k walls cleared, then a plain BFS"""
    import itertools
    walls = [(y, x) for y in range(h) for x in range(w) if g[y][x] == "#"]
    best = -1
    for c in range(k + 1):
        for gone in itertools.combinations(walls, c):
            gg = [list(r) for r in g]
            for y, x in gone:
                gg[y][x] = "."
            d = grid_fast(h, w, 0, ["".join(r) for r in gg])
            if d >= 0 and (best < 0 or d < best):
                best = d
    return best


def grid_gen(rng, h, w, k, p):
    rows = ["".join("#" if rng.random() < p else "." for _ in range(w)) for _ in range(h)]
    rows[0] = "." + rows[0][1:]
    rows[-1] = rows[-1][:-1] + "."
    return f"{h} {w} {k}\n" + "\n".join(rows) + "\n"


GRID = dict(
    name="walls",
    statement=("A grid has h rows and w columns (1 <= h, w <= 400); '.' is open, '#' is a wall. You start at the top "
               "left cell and want the bottom right one (both open), moving up, down, left or right. You may walk "
               "through at most k walls (0 <= k <= 6), each one counted once per entry. Print the least number of "
               "moves, or -1 if it cannot be done.\n\nInput: h w k, then h lines of the grid.\nOutput: one integer."),
    small=lambda r: grid_gen(r, r.randint(1, 5), r.randint(1, 5), r.randint(0, 2), 0.4),
    large=lambda r: grid_gen(r, 400, 400, 6, 0.3),
    brute=lambda i: str(grid_brute(*grid_parse(i))), fast=lambda i: str(grid_fast(*grid_parse(i))))


# --- numbers whose digit sum their last digit divides ---

def digits_brute(n):
    return sum(1 for x in range(1, n + 1) if x % 10 and sum(map(int, str(x))) % (x % 10) == 0)


def digits_fast(n):
    """digit DP over (position, tight, digit sum), the last digit chosen at the end"""
    ds = list(map(int, str(n)))
    L = len(ds)
    from functools import lru_cache

    @lru_cache(None)
    def ways(pos, tight, started, s, last):
        if pos == L:
            return 1 if started and last and s % last == 0 else 0
        top = ds[pos] if tight else 9
        total = 0
        for d in range(top + 1):
            st = started or d > 0
            total += ways(pos + 1, tight and d == top, st, s + d, d if st else 0)
        return total

    return ways(0, True, False, 0, 0)


DIGITS = dict(
    name="digits",
    statement=("Print how many integers x with 1 <= x <= N have a last decimal digit d that is not 0 and divides the "
               "sum of the decimal digits of x (1 <= N <= 10^18).\n\nInput: N.\nOutput: one integer."),
    small=lambda r: f"{r.randint(1, 3000)}\n", large=lambda r: f"{r.randint(10 ** 17, 10 ** 18)}\n",
    brute=lambda i: str(digits_brute(int(i))), fast=lambda i: str(digits_fast(int(i))))


# --- tree: the heaviest set of vertices pairwise more than two edges apart ---

def tree_parse(i):
    v = ints(i)
    n = v[0]
    w = v[1:1 + n]
    edges = list(zip(v[1 + n::2], v[2 + n::2]))
    return n, w, edges


def tree_fast(n, w, edges):
    """A: the vertex chosen (children and grandchildren not); B: not chosen, no child chosen; C: not chosen, exactly
    one child chosen (two would be two edges apart; the others then not chosen, their own children free)"""
    adj = [[] for _ in range(n + 1)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    order, parent, seen, st = [], [0] * (n + 1), [False] * (n + 1), [1]
    seen[1] = True
    while st:
        u = st.pop()
        order.append(u)
        for v in adj[u]:
            if not seen[v]:
                seen[v], parent[v] = True, u
                st.append(v)
    A, B, C = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for u in reversed(order):
        kids = [v for v in adj[u] if v != parent[u]]
        A[u] = w[u - 1] + sum(B[v] for v in kids)
        B[u] = sum(max(B[v], C[v]) for v in kids)
        C[u] = max((B[u] - max(B[v], C[v]) + A[v] for v in kids), default=-(10 ** 18))
    return max(A[1], B[1], C[1])


def tree_brute(n, w, edges):
    adj = [[] for _ in range(n + 1)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    dist = []
    for s0 in range(1, n + 1):
        d = [-1] * (n + 1)
        d[s0] = 0
        q = deque([s0])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if d[v] < 0:
                    d[v] = d[u] + 1
                    q.append(v)
        dist.append(d)
    best = 0
    for mask in range(1 << n):
        vs = [i + 1 for i in range(n) if mask >> i & 1]
        if all(dist[a - 1][b] > 2 for k, a in enumerate(vs) for b in vs[k + 1:]):
            best = max(best, sum(w[v - 1] for v in vs))
    return best


def tree_gen(rng, n, hi):
    w = [rng.randint(1, hi) for _ in range(n)]
    edges = [(rng.randint(max(1, i - 50), i), i + 1) for i in range(1, n)]
    rng.shuffle(edges)
    return f"{n}\n{' '.join(map(str, w))}\n" + "".join(f"{a} {b}\n" for a, b in edges)


TREE = dict(
    name="far-apart",
    statement=("A tree has n vertices (1 <= n <= 200000), vertex i of weight w_i (1 <= w_i <= 10^9). Choose a set of "
               "vertices in which every two chosen vertices are more than two edges apart. Print the largest possible "
               "total weight.\n\nInput: n, then w_1..w_n, then n - 1 lines a b, the edges.\nOutput: one integer."),
    small=lambda r: tree_gen(r, r.randint(1, 12), 20), large=lambda r: tree_gen(r, 200000, 10 ** 9),
    brute=lambda i: str(tree_brute(*tree_parse(i))), fast=lambda i: str(tree_fast(*tree_parse(i))))


# --- the longest common substring of two strings ---

def lcs_brute(a, b):
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                cur[j + 1] = prev[j] + 1
                best = max(best, cur[j + 1])
        prev = cur
    return best


def lcs_fast(a, b):
    """the suffix automaton of a, b walked through it"""
    nxt, link, length, last = [{}], [-1], [0], 0
    for ch in a:
        cur = len(length)
        nxt.append({})
        length.append(length[last] + 1)
        link.append(0)
        p = last
        while p >= 0 and ch not in nxt[p]:
            nxt[p][ch] = cur
            p = link[p]
        if p >= 0:
            q = nxt[p][ch]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(length)
                nxt.append(dict(nxt[q]))
                length.append(length[p] + 1)
                link.append(link[q])
                while p >= 0 and nxt[p].get(ch) == q:
                    nxt[p][ch] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur
    v, l, best = 0, 0, 0
    for ch in b:
        while v and ch not in nxt[v]:
            v = link[v]
            l = length[v]
        if ch in nxt[v]:
            v = nxt[v][ch]
            l += 1
        best = max(best, l)
    return best


def lcs_gen(rng, n, k):
    a = "".join(rng.choice("abcdefgh"[:k]) for _ in range(n))
    b = "".join(rng.choice("abcdefgh"[:k]) for _ in range(n))
    if n > 1000:
        i, j, m = rng.randrange(n // 2), rng.randrange(n // 2), rng.randint(n // 20, n // 4)
        b = b[:j] + a[i:i + m] + b[j + m:]
        b = b[:n]
    return f"{a}\n{b}\n"


LCS = dict(
    name="common",
    statement=("Given two strings a and b of lowercase letters (1 <= |a|, |b| <= 200000), print the length of their "
               "longest common substring (a contiguous piece of both; 0 if they share no letter).\n\nInput: a on the "
               "first line, b on the second.\nOutput: one integer."),
    small=lambda r: lcs_gen(r, r.randint(1, 30), r.randint(2, 4)), large=lambda r: lcs_gen(r, 200000, 3),
    brute=lambda i: str(lcs_brute(*i.split())), fast=lambda i: str(lcs_fast(*i.split())))


# --- spanning trees of a multigraph, modulo a prime ---

MOD = 998244353


def span_parse(i):
    v = ints(i)
    n, m = v[0], v[1]
    return n, list(zip(v[2::2], v[3::2]))[:m]


def span_fast(n, edges):
    """Kirchhoff: the determinant of the Laplacian without its last row and column, mod p"""
    L = [[0] * n for _ in range(n)]
    for a, b in edges:
        if a != b:
            L[a - 1][a - 1] += 1
            L[b - 1][b - 1] += 1
            L[a - 1][b - 1] -= 1
            L[b - 1][a - 1] -= 1
    M = [[x % MOD for x in row[:n - 1]] for row in L[:n - 1]]
    det = 1
    for c in range(n - 1):
        p = next((r for r in range(c, n - 1) if M[r][c]), None)
        if p is None:
            return 0
        if p != c:
            M[c], M[p] = M[p], M[c]
            det = -det
        det = det * M[c][c] % MOD
        inv = pow(M[c][c], MOD - 2, MOD)
        for r in range(c + 1, n - 1):
            f = M[r][c] * inv % MOD
            if f:
                M[r] = [(x - f * y) % MOD for x, y in zip(M[r], M[c])]
    return det % MOD


def span_brute(n, edges):
    import itertools
    count = 0
    for sub in itertools.combinations(range(len(edges)), n - 1):
        parent = list(range(n + 1))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ok = True
        for k in sub:
            a, b = find(edges[k][0]), find(edges[k][1])
            if a == b:
                ok = False
                break
            parent[a] = b
        count += ok
    return count % MOD


def span_gen(rng, n, m):
    edges = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(m)]
    return f"{n} {m}\n" + "".join(f"{a} {b}\n" for a, b in edges)


SPAN = dict(
    name="spanning",
    statement=(f"An undirected multigraph has n vertices (1 <= n <= 300) and m edges (0 <= m <= 20000); parallel edges "
               f"are different edges and loops count for nothing. Print the number of its spanning trees modulo "
               f"{MOD}.\n\nInput: n m, then m lines a b.\nOutput: one integer."),
    small=lambda r: span_gen(r, r.randint(1, 6), r.randint(0, 9)), large=lambda r: span_gen(r, 300, 20000),
    brute=lambda i: str(span_brute(*span_parse(i))), fast=lambda i: str(span_fast(*span_parse(i))))

PROBLEMS = [PAL, INC, SPREAD, GRID, DIGITS, TREE, LCS, SPAN]
SMALL_TESTS, LARGE_TESTS = 25, 3


def items(seed):
    rng = random.Random(f"code-{seed}")
    out = []
    for p in PROBLEMS:
        small = [p["small"](rng) for _ in range(SMALL_TESTS)]
        large = [p["large"](rng) for _ in range(LARGE_TESTS)]
        tests = [(i, p["brute"](i)) for i in small] + [(i, p["fast"](i)) for i in large]
        out.append(dict(id=f"code-{p['name']}", part="code", prompt=p["statement"] + TAIL.format(limit=LIMIT),
                        tests=tests, max_tokens=MAX_TOKENS))
    return out


LIMIT = 10


def selftest():
    """the fast reference against the brute force on random small inputs; returns the failures"""
    rng = random.Random(2)
    bad = []
    for p in PROBLEMS:
        for _ in range(60):
            i = p["small"](rng)
            if p["brute"](i) != p["fast"](i):
                bad.append(f"{p['name']}: {i!r} brute {p['brute'](i)} fast {p['fast'](i)}")
                break
    return bad
