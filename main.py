"""0/1 Knapsack Blitz: exact solver, fastest-method-per-case.

Reads the batch of cases from /input/<id>.in (the only file in /input) and
writes one answer per case to /output/<id>.out.  Input/output directories can
be overridden with KNAPSACK_INPUT_DIR / KNAPSACK_OUTPUT_DIR for local tests.

Per case, with n = number of usable items (weight <= W, value > 0):
  * every usable item fits (total weight <= W) -> sum of values
  * else DP over capacities if n*W <= 2,000,000
  * else DP over values if n*total value <= 2,000,000
  * else meet-in-the-middle if n <= 30
  * else a Pareto-frontier DP (safe fallback; the brief guarantees one of
    the four bounds above holds for every case)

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
    """Pareto-frontier DP: keeps (weight, value) pairs no other pair beats."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        if not cand:
            continue
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                new.append((fw, fv))
        frontier = new
    return frontier[-1][1]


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
