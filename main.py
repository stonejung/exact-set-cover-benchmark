"""Exact minimum set cover, least CPU.

Bitmask subsets (Python ints). Per instance: dedupe and drop dominated
subsets, lower bounds from a greedy packing and from the largest subset
sizes, greedy upper bound, then a beam search for a smaller cover. The
remaining gap is closed by an exact level-by-level (breadth-first)
decision search: branching on the uncovered element covered by the
fewest subsets and pruning masks too large for the subsets left. That
search collapses quickly when no cover of the tested size exists; a
depth-first search with packing bounds is the fallback if a frontier
ever grows too large.
"""
import os

BEAM_WIDTH = 96
WIDE_BEAM_WIDTH = 384
FRONTIER_CAP = 6000


def solve_one(universe, masks):
    full = (1 << universe) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Dedupe, drop empty, drop subsets contained in another subset.
    uniq = list({m for m in masks if m})
    uniq.sort(key=int.bit_count, reverse=True)
    sets = []
    for m in uniq:
        for big in sets:
            if m & ~big == 0:
                break
        else:
            sets.append(m)
    if sets[0] == full:
        return 1

    cover = [[] for _ in range(universe)]
    for s in sets:
        mm = s
        while mm:
            lsb = mm & -mm
            cover[lsb.bit_length() - 1].append(s)
            mm ^= lsb
    conflict = []
    for e in range(universe):
        c = 0
        for s in cover[e]:
            c |= s
        conflict.append(c)
    pack_order = sorted(range(universe), key=lambda e: conflict[e].bit_count())
    # Pre-pair each element's bit with its conflict mask so the hot
    # packing loop avoids shifts and list indexing per element.
    pack_items = [(1 << e, conflict[e]) for e in pack_order]

    def packing(uncovered, cap):
        # Greedy maximal set of elements no two of which share a subset.
        cnt = 0
        rem = uncovered
        for bit, conf in pack_items:
            if rem & bit:
                cnt += 1
                if cnt > cap:
                    return cnt
                rem &= ~conf
                if not rem:
                    break
        return cnt

    # Prefix sums of the largest subset sizes: r subsets cover at most
    # size_prefix[r] new elements.
    size_prefix = [0]
    for s in sets:
        size_prefix.append(size_prefix[-1] + s.bit_count())
    lower = packing(full, universe)
    ss = 1
    while size_prefix[ss] < universe:
        ss += 1
    if ss > lower:
        lower = ss

    # Greedy upper bound.
    uncovered = full
    upper = 0
    while uncovered:
        best = max(sets, key=lambda s: (s & uncovered).bit_count())
        uncovered &= ~best
        upper += 1
    if lower >= upper:
        return upper

    # Renumber elements by fewest covering subsets first, so the least
    # significant uncovered bit is the most constrained element. Cover
    # lists hold complements: uncovered & comp removes a subset.
    order = sorted(range(universe), key=lambda e: len(cover[e]))
    remap = [0] * universe
    for i, e in enumerate(order):
        remap[e] = i
    cover_comp = [[] for _ in range(universe)]
    for s in sets:
        m2 = 0
        mm = s
        while mm:
            lsb = mm & -mm
            m2 |= 1 << remap[lsb.bit_length() - 1]
            mm ^= lsb
        comp = full ^ m2
        mm = m2
        while mm:
            lsb = mm & -mm
            cover_comp[lsb.bit_length() - 1].append(comp)
            mm ^= lsb
    cover_comp = [tuple(c) for c in cover_comp]

    n_prefix = len(size_prefix)

    def cap_for(rem):
        # full has exactly `universe` bits set, so no bit_count call needed.
        return size_prefix[rem] if rem < n_prefix else universe

    def beam_search(target, width):
        """Depth of a cover of at most `target` subsets, or None.

        Keeps only the `width` masks with fewest uncovered elements at
        each level, so it can miss a cover; exactness comes from the
        decision searches below.
        """
        frontier = {full}
        for depth in range(1, target + 1):
            cap = cap_for(target - depth)
            frontier = {
                v
                for u in frontier
                for c in cover_comp[(u & -u).bit_length() - 1]
                if (v := u & c).bit_count() <= cap
            }
            if 0 in frontier:
                return depth
            if len(frontier) > width:
                frontier = set(sorted(frontier, key=int.bit_count)[:width])
            if not frontier:
                return None
        return None

    # Beam search for a cover smaller than the greedy one.
    found = beam_search(upper - 1, BEAM_WIDTH)
    if found is not None:
        upper = found
    if lower >= upper:
        return upper

    def bfs_decision(k):
        """True/False: cover of k subsets exists; None: frontier too big."""
        frontier = {full}
        for depth in range(k):
            rem = k - depth - 1
            cap = cap_for(rem)
            frontier = {
                v
                for u in frontier
                for c in cover_comp[(u & -u).bit_length() - 1]
                if (v := u & c).bit_count() <= cap
            }
            if 0 in frontier:
                return True
            if not frontier:
                return False
            if len(frontier) > FRONTIER_CAP:
                return None
        return False

    def dfs_decision(k):
        """Exact depth-first decision search (fallback)."""
        branch_order = order
        cover_sorted = [
            sorted(cover[e], key=int.bit_count, reverse=True)
            for e in range(universe)
        ]
        failed = {}

        def dfs(uncovered, left):
            if not uncovered:
                return True
            if left == 0:
                return False
            seen = failed.get(uncovered)
            if seen is not None and left <= seen:
                return False
            if uncovered.bit_count() > cap_for(left):
                failed[uncovered] = left
                return False
            if packing(uncovered, left) > left:
                failed[uncovered] = left
                return False
            for e in branch_order:
                if uncovered >> e & 1:
                    break
            for s in cover_sorted[e]:
                if dfs(uncovered & ~s, left - 1):
                    return True
            failed[uncovered] = left
            return False

        return dfs(full, k)

    while lower < upper:
        k = upper - 1
        result = bfs_decision(k)
        if result is None:
            # A frontier that large usually means a cover of k subsets
            # exists but the beam missed it: search wider before
            # falling back to the exact depth-first search.
            found = beam_search(k, WIDE_BEAM_WIDTH)
            if found is not None:
                upper = found
                continue
            result = dfs_decision(k)
        if not result:
            return upper
        upper = k
    return upper


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 1
    answers = []
    for _ in range(nums[0]):
        universe, m = nums[pos], nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for e in nums[pos:pos + k]:
                mask |= 1 << e
            pos += k
            masks.append(mask)
        answers.append(str(solve_one(universe, masks)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
