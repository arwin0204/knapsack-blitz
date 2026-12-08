"""0/1 Knapsack Blitz: exact solver, fastest-method-per-case.

Reads the batch of cases from /input/<id>.in (the only file in /input) and
writes one answer per case to /output/<id>.out.  Input/output directories can
be overridden with KNAPSACK_INPUT_DIR / KNAPSACK_OUTPUT_DIR for local tests.

Per case, with n = number of usable items (weight <= W, value > 0):
  * every usable item fits (total weight <= W) -> sum of values
  * else DP over capacities if n*W <= 2,000,000
  * else DP over values if n*total value <= 2,000,000
  * else meet-in-the-middle if n <= 30
  * else a Pareto-frontier DP with branch-and-bound pruning (safe
    fallback; the brief guarantees one of the four bounds above holds
    for every case)

DPs use list comprehensions over slices (no per-cell Python loop) and the
input is parsed with a single map(int, data.split()).
"""

import os
from bisect import bisect_right

LIMIT = 2000000
INF = 1 << 62


def dp_weight(items, W):
    """Max value with capacity W. items: list of (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(dp[w:], dp[:W + 1 - w])]
    return dp[W]


def dp_value(items, W, total_v):
    """Max value whose min weight fits W. items: list of (weight, value)."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w
                  for a, b in zip(dp[v:], dp[:total_v + 1 - v])]
    for i in range(total_v, -1, -1):
        if dp[i] <= W:
            return i
    return 0


def _subsets(part, W):
    res = [(0, 0)]
    for w, v in part:
        res += [(sw + w, sv + v) for sw, sv in res if sw + w <= W]
    return res


def mitm(items, W):
    """Meet in the middle, n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            t = v + rv[i]
            if t > ans:
                ans = t
    return ans


def pareto(items, W):
    """Pareto-frontier DP with branch-and-bound pruning.

    Items are processed in decreasing value/weight density. The frontier
    is kept sorted by weight with strictly increasing values, and one
    item's candidates inherit that order, so the merge is a single linear
    pass (no re-sort per item) with dominance pruning on the fly.

    After each item, entries that cannot beat the incumbent are dropped:
    for an entry (weight, value) the fractional-knapsack value of the
    remaining items (via prefix sums + binary search, compared in exact
    integer arithmetic) is a valid upper bound on what it can still gain,
    and the incumbent is a feasible greedy solution improved by the best
    frontier entry seen so far. Dropping an entry whose bound is <= the
    incumbent can never lose the optimum -- but the incumbent itself is
    not stored in the frontier, so the final answer is the max of the
    frontier's best entry and the incumbent. Zero-weight items are always
    taken, so their value is added up front.
    """
    free_v = 0
    nz = []
    for w, v in items:
        if w > W:
            continue  # can never be taken
        if w == 0:
            free_v += v
        else:
            nz.append((w, v))
    items = sorted(nz, key=lambda p: p[1] / p[0], reverse=True)
    n = len(items)
    if n == 0:
        return free_v
    # Incumbent: greedy by density, plus the best single item.
    G = 0
    rem = W
    for w, v in items:
        if w <= rem:
            rem -= w
            G += v
    G = max(G, max(v for _, v in items))
    Pw = [0] * (n + 1)
    Pv = [0] * (n + 1)
    for i, (w, v) in enumerate(items):
        Pw[i + 1] = Pw[i] + w
        Pv[i + 1] = Pv[i] + v
    frontier = [(0, 0)]
    for i, (w, v) in enumerate(items):
        cand = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        if cand:
            new = []
            best = -1
            a = 0
            b = 0
            nf = len(frontier)
            nc = len(cand)
            while a < nf or b < nc:
                if b >= nc or (a < nf and frontier[a][0] <= cand[b][0]):
                    fw, fv = frontier[a]
                    a += 1
                else:
                    fw, fv = cand[b]
                    b += 1
                if fv > best:
                    best = fv
                    if new and new[-1][0] == fw:
                        new[-1] = (fw, fv)
                    else:
                        new.append((fw, fv))
            frontier = new
            if frontier[-1][1] > G:
                G = frontier[-1][1]
        if i + 1 < n:
            base_w = Pw[i + 1]
            base_v = Pv[i + 1]
            kept = []
            for idx, (fw, fv) in enumerate(frontier):
                # Keep the empty solution: it anchors the frontier, and
                # its bound equals the fractional optimum, which can tie
                # the incumbent exactly (then every entry would be
                # pruned and the frontier would come out empty).
                if idx == 0:
                    kept.append((fw, fv))
                    continue
                R = W - fw
                m = bisect_right(Pw, base_w + R, i + 1, n + 1) - 1
                whole_v = Pv[m] - base_v
                rem_cap = base_w + R - Pw[m]
                if m < n and rem_cap > 0:
                    wm, vm = items[m]
                    if (fv + whole_v - G) * wm + rem_cap * vm <= 0:
                        continue
                elif fv + whole_v <= G:
                    continue
                kept.append((fw, fv))
            frontier = kept
    return max(frontier[-1][1], G) + free_v


def solve_case(items, W):
    """items: usable (weight <= W, value > 0) items as (weight, value)."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    if n * W <= LIMIT:
        return dp_weight(items, W)
    if n * total_v <= LIMIT:
        return dp_value(items, W, total_v)
    if n <= 30:
        return mitm(items, W)
    return pareto(items, W)


def main():
    in_dir = os.environ.get("KNAPSACK_INPUT_DIR", "/input")
    out_dir = os.environ.get("KNAPSACK_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        nums = list(map(int, f.read().split()))

    pos = 0
    t = nums[0]
    pos = 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        iappend = items.append
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v:
                iappend((w, v))
        append(str(solve_case(items, W)))

    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3]  # strip ".in"
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
