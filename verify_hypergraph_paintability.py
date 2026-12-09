#!/usr/bin/env python3
"""Finite checks for online hypergraph painting. Requires Python 3.8 or later.

Probabilities in the discrete games and counting identities use Fraction.
Numerical grids and finite schedules are diagnostics for the analytic bounds.
A successful run writes the deterministic JSON summary after all checks pass.
"""

import argparse
import json
from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import ceil, comb, e, exp, expm1, log, log1p, prod
from pathlib import Path


def exact_edge_budgets():
    total = 0
    for r in (2, 3, 4):
        for h in product((1, 2, 3), repeat=r):
            for g in product(*(range(x + 1) for x in h)):
                after = tuple(x - y for x, y in zip(h, g))
                for forbidden in range(min(g) + 1):
                    # Each forbidden tuple has one favourable joint target vector.
                    risk = Fraction(forbidden, prod(h))
                    if min(after):
                        risk += Fraction(prod(after), prod(h)) * Fraction(
                            min(after), prod(after)
                        )
                    assert risk == Fraction(forbidden + min(after), prod(h))
                    assert risk <= Fraction(min(h), prod(h))
                    total += 1
    return total


@lru_cache(None)
def star_value(hb, petals):
    """Exact local adaptive batched-DP starvation game with uniform leaf targets."""
    if hb == 0:
        return Fraction(1)
    if len(petals) < hb:
        return Fraction(0)
    best = Fraction(0)
    for g in range(hb + 1):
        menus = []
        for h in petals:
            options = []
            for sizes in product(*(range(x + 1) for x in h)):
                left = tuple(sorted(x - z for x, z in zip(h, sizes)))
                survive = Fraction(prod(left), prod(h))
                matched = min((g,) + sizes)
                for count in range(matched + 1):
                    for labels in combinations(range(g), count):
                        possibilities = []
                        if survive:
                            possibilities.append((survive, left, -1))
                        per_label = Fraction(1, prod(h))
                        for label in labels:
                            possibilities.append((per_label, (), label))
                        other = 1 - survive - count * per_label
                        if other:
                            possibilities.append((other, (), -1))
                        options.append((any(sizes), tuple(possibilities)))
            menus.append(tuple(set(options)))
        for play in product(*menus):
            if not g and not any(queried for queried, _ in play):
                continue
            value = Fraction(0)
            for outcome in product(*(entries for _, entries in play)):
                blocked = {label for _, _, label in outcome if label >= 0}
                if len(blocked) == g:
                    next_petals = tuple(sorted(row for _, row, _ in outcome if row))
                    value += prod(prob for prob, _, _ in outcome) * star_value(
                        hb - g, next_petals
                    )
            best = max(best, value)
    return best


def coupon_checks():
    rows = []
    for k, s, d in ((2, 1, 2), (2, 1, 3), (3, 1, 3), (2, 2, 2), (2, 2, 3), (2, 3, 2)):
        exact = sum(
            (-1) ** i * comb(k, i) * Fraction(k**s - i, k**s) ** d for i in range(k + 1)
        )
        adaptive = star_value(k, ((k,) * s,) * d)
        assert exact == adaptive
        assert exact <= (1 - (1 - Fraction(1, k**s)) ** d) ** k
        rows.append((k, s, d, str(exact)))
    return rows


def petal_law():
    tested = 0
    for ps in product(
        (Fraction(0), Fraction(1, 8), Fraction(1, 2), Fraction(6, 7)), repeat=3
    ):
        for lam in (Fraction(1, 8), Fraction(3)):
            a = Fraction(9, 10)
            q, block = 1 - prod(1 - p for p in ps), prod(ps)
            total = moment = Fraction(0)
            for bits in product((0, 1), repeat=3):
                mass = prod(p if b else 1 - p for p, b in zip(ps, bits))
                total += mass * (1 if all(bits) else 1 + lam)
                moment += mass * (a if any(bits) else 1)
            assert moment / total == (1 - (1 - a) * q) / (1 + lam * (1 - block))
            if all(ps):
                larger = (ps[0] + (1 - ps[0]) / 2,) + ps[1:]
                assert (1 - prod(1 - p for p in larger)) / prod(larger) <= q / block
            tested += 1
    return tested


def binomial(m, q):
    return [comb(m, j) * q**j * (1 - q) ** (m - j) for j in range(m + 1)]


def exact_separable(d, s, p, M):
    """Least nondecreasing degree factor for fixed p and M; exact rational arithmetic."""
    lam, q, w = p / (1 - p), 1 - (1 - p) ** s, 1 - p**s
    assert M >= 1 - p
    coeff = [binomial(m, q) for m in range(d + 1)]
    F = [Fraction(1)]
    for D in range(1, d + 1):
        row = [F[-1]]
        for m in range(1, D + 1):
            b = coeff[m]
            diagonal = M * (1 + lam * w**m) - b[0]
            assert diagonal > 0
            row.append(sum(b[j] * F[D - j] for j in range(1, m + 1)) / diagonal)
        F.append(max(row))
        for m in range(D + 1):
            assert (
                sum(b * F[D - j] for j, b in enumerate(coeff[m]))
                <= M * (1 + lam * w**m) * F[D]
            )
    return F


def bellman(d, s, p, steps):
    """Full (D,h) envelope for the uniform hard-core star, computed in floats."""
    lam, q, w = p / (1 - p), 1 - (1 - p) ** s, 1 - p**s
    transitions = [
        [value / (1 + lam * w**m) for value in binomial(m, q)] for m in range(d + 1)
    ]
    V = [1.0] * (d + 1)
    for _ in range(steps):
        V = [
            max(
                sum(weight * V[D - j] for j, weight in enumerate(row))
                for row in transitions[: D + 1]
            )
            for D in range(d + 1)
        ]
    return V


def interval_lower(d, s, lo, hi, steps):
    """Rational lower bound for the star Bellman value throughout a closed interval of p."""
    largest_q = 1 - (1 - hi) ** s
    rows = [[1 - hi]]
    geometric_sum = sum(hi**i for i in range(s))
    for m in range(1, d + 1):
        largest_odds = hi * (1 - lo) ** (m - 1) * geometric_sum**m
        rows.append([b / (1 + largest_odds) for b in binomial(m, largest_q)])
    current = [Fraction(1)] * (d + 1)
    for _ in range(steps):
        current = [
            max(
                sum(b * current[D - j] for j, b in enumerate(row))
                for row in rows[: D + 1]
            )
            for D in range(d + 1)
        ]
    return current[-1]


def continuous_activity_check():
    # At lo=hi all bounds are equalities, including endpoint limits at p=0,1.
    d, s, steps = 6, 2, 4
    pieces = [(Fraction(i, 8), Fraction(i + 1, 8)) for i in range(8)]
    upper = min(
        interval_lower(d, s, p, p, steps) for p in [Fraction(i, 8) for i in range(9)]
    )
    while pieces:
        lo, hi = pieces.pop()
        lower = interval_lower(d, s, lo, hi, steps)
        if upper - lower <= Fraction(1, 10000):
            continue
        mid = (lo + hi) / 2
        upper = min(upper, interval_lower(d, s, mid, mid, steps))
        pieces.extend(((lo, mid), (mid, hi)))
    # Outward rounding preserves certification and keeps the endpoints readable.
    scale = 10**8
    lower_scaled = (upper - Fraction(1, 10000)) * scale
    low_int = lower_scaled.numerator // lower_scaled.denominator
    high_int = ceil(upper * scale)
    return [f"{value // scale}.{value % scale:08d}" for value in (low_int, high_int)]


def potential_probes():
    d, s = 24, 2
    tables = {
        name: float("inf")
        for name in ("linear", "square root", "logarithm", "two slopes")
    }
    for p in (0.1, 0.25, 0.5, 0.75, 0.9):
        q = 1 - (1 - p) ** s
        weights = [
            [b / (1 + p / (1 - p) * (1 - p**s) ** m) for b in binomial(m, q)]
            for m in range(d + 1)
        ]
        for scale in (0.01, 0.1, 0.5, 1.0, 2.0):
            curves = {
                "linear": [scale * D for D in range(d + 1)],
                "square root": [scale * D**0.5 for D in range(d + 1)],
                "logarithm": [scale * log1p(D) for D in range(d + 1)],
                "two slopes": [
                    scale * (min(6, D) + 0.2 * max(0, D - 6)) for D in range(d + 1)
                ],
            }
            for name, psi in curves.items():
                M = max(
                    sum(b * exp(psi[D - j] - psi[D]) for j, b in enumerate(row))
                    for D in range(d + 1)
                    for row in weights[: D + 1]
                )
                assert 1 - p - 1e-13 <= M < 1
                k = ceil((psi[-1] + log(4 * ((s * d) ** 2 + 1))) / (-log(M)))
                tables[name] = min(tables[name], k)
    return tables


def average_core_check():
    # An exact sum-of-killed-edges check on every independent reply in the Fano plane.
    edges = [{i, (i + 1) % 7, (i + 3) % 7} for i in range(7)]
    largest = 0
    for bits in range(128):
        chosen = {i for i in range(7) if bits & (1 << i)}
        if any(e <= chosen for e in edges):
            continue
        largest = max(largest, len(chosen))
        hits = [
            sum(v in e and bool(e & chosen) for e in edges)
            for v in range(7)
            if v not in chosen
        ]
        assert sum(hits) <= 2 * 3 * len(chosen)
    assert largest == 4
    # Conditioning in a linear loose triangle destroys petal independence.
    # With z chosen and v blank, configurations of a,c exclude 11.
    legal = [(a, c) for a, c in product((0, 1), repeat=2) if not (a and c)]
    pa = Fraction(sum(a for a, _ in legal), len(legal))
    pc = Fraction(sum(c for _, c in legal), len(legal))
    pac = Fraction(sum(a * c for a, c in legal), len(legal))
    assert pac == 0 < pa * pc


def variational_checks():
    grid = []
    for d, s in ((8, 2), (10, 3)):
        for p in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
            M = 1 - p / 2
            F = exact_separable(d, s, p, M)
            V = bellman(d, s, float(p), 12)
            assert all(v <= float(M**12 * f) + 1e-13 for v, f in zip(V, F))
    for s in (2, 3):
        values = [(bellman(18, s, p / 20, 12)[-1], p / 20) for p in range(1, 20)]
        value, p = min(values)
        grid.append({"s": s, "activity_probability": p, "loss": round(value, 10)})
    for s in (2, 3, 4, 5):
        for u in (16, 32, 64, 96):
            d = exp(u)
            p = (u / d) ** (1 / s)
            lam, q = p / (1 - p), -expm1(s * log1p(-p))
            theta = p**s
            for m in (0, 1, int(0.5 / theta), int(1 / theta), ceil(1 / theta), int(d)):
                log_moment = m * log1p(q * expm1(-theta)) - log1p(
                    lam * exp(m * log1p(-theta))
                )
                assert log_moment <= -p / 8
            k = ceil(8 * (theta * d + log(8 * s * s * d * d)) / p)
            assert theta * d - p * k / 8 <= -log(4 * ((s * d) ** 2 + 1))
            # Directly evaluate the first-moment independent-set exponent.
            density = (1.3 * (s + 1) * u / (s * d)) ** (1 / s)
            assert log(exp(1) / density) - 0.95 * d / (s + 1) * density**s < 0
    for s in (2, 3, 5):
        for t in (0.0001, 0.01, 0.1, 1.0, 3.0, 9.0):
            for p in (max(1 - exp(-t), 0.001), max(1 - exp(-t), 0.5), 0.9999999):
                if -log1p(-p) + 1e-12 < t:
                    continue
                lam = p / (1 - p)
                m = max(1, ceil(log(lam / (t / 2)) / (-log1p(-(p**s)))))
                q = -expm1(s * log1p(-p))
                assert log1p(lam * exp(m * log1p(-(p**s)))) <= t / 2 + 1e-12
                assert m <= (100 * s * 2**s) * max(1, t ** (-s))
                assert m * q <= (100 * s * 2**s) * max(1, t ** (1 - s))

    return grid


def transfer_checks():
    # All labelled graphs on three obligations and risk vectors across the boundary.
    vertices = tuple(range(3))
    pairs = tuple(combinations(vertices, 2))
    count = 0
    for bits in range(8):
        edges = {pair for i, pair in enumerate(pairs) if bits & (1 << i)}
        subsets = [frozenset(a) for n in range(4) for a in combinations(vertices, n)]
        for y in product(
            (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2)),
            repeat=3,
        ):
            poly, clipped = {}, {}
            for S in subsets:
                poly[S] = sum(
                    (-1) ** len(J) * prod(y[v] for v in J)
                    for J in subsets
                    if J <= S and not any(set(e) <= J for e in edges)
                )
                clipped[S] = (
                    poly[S]
                    if all(poly[J] > 0 for J in subsets if J <= S)
                    else Fraction(0)
                )
                for v in S:
                    nbr = {v} | {u for u in vertices if tuple(sorted((u, v))) in edges}
                    assert clipped[S] == max(
                        0, clipped[S - {v}] - y[v] * clipped[S - nbr]
                    )
            count += 1
    return count


def masks(edges):
    return tuple(sum(1 << v for v in row) for row in edges)


def downsets(mask):
    a = mask
    while a:
        yield a
        a = (a - 1) & mask
    yield 0


def independent(a, edges):
    return all(a & edge != edge for edge in edges)


def game(n, edges, k):
    legal = [independent(a, edges) for a in range(1 << n)]

    @lru_cache(None)
    def win(state):
        live = sum(1 << v for v, h in enumerate(state) if h)
        critical = sum(1 << v for v, h in enumerate(state) if h == 1)
        for offer in downsets(live):
            if not offer:
                continue
            if legal[offer]:
                answers = (offer,)
            else:
                answers = (
                    a
                    for a in downsets(offer)
                    if legal[a]
                    and a & (critical & offer) == critical & offer
                    and all(
                        not legal[a | (1 << i)]
                        for i in range(n)
                        if (offer ^ a) >> i & 1
                    )
                )
            for a in answers:
                child = tuple(
                    0 if a >> i & 1 else h - ((offer >> i) & 1)
                    for i, h in enumerate(state)
                )
                if win(child):
                    break
            else:
                return False
        return True

    return win((k,) * n)


def residual_check(n, edges):
    universe = (1 << n) - 1
    cases = 0
    for a in downsets(universe):
        if not independent(a, edges):
            continue
        traces = [edge & ~a for edge in edges]
        pairs = [x for x in traces if bin(x).count("1") == 2]
        if pairs:
            for tri in combinations(range(n), 3):
                assert not all(
                    (1 << i | 1 << j) in pairs for i, j in combinations(tri, 2)
                )
        for b in downsets(universe ^ a):
            assert independent(a | b, edges) == independent(b, traces)
            cases += 1
    return cases


def discrete_sampler(times, edges, stages):
    accepted = 0
    for stage in range(stages):
        candidates = sum(
            1 << i
            for i, time in enumerate(times)
            if time == stage and independent(accepted | 1 << i, edges)
        )
        dead = 0
        for edge in edges:
            if edge & (accepted | candidates) == edge:
                dead |= edge
        accepted |= candidates & ~dead
    assert independent(accepted, edges)
    return accepted


def check_small_tree():
    # Two levels: root has one petal and each child has a private petal.
    edges = masks([(0, 1, 2), (1, 3, 4), (2, 5, 6)])
    p = [Fraction(1, 4), Fraction(1, 2)]
    weights = p + [1 - sum(p)]
    observed = sum(
        prod(weights[i] for i in times)
        for times in product(range(3), repeat=7)
        if discrete_sampler(times, edges, 2) & 1
    )
    # A nonroot vertex has one outgoing petal, leaves have none.
    leaf, child, predicted = Fraction(0), Fraction(0), Fraction(0)
    for pi in p:
        eligible_child = pi * (1 - leaf**2)
        predicted += pi * (1 - (child + eligible_child) ** 2)
        child += pi * (1 - (leaf + pi) ** 2)
        leaf += pi
    assert observed == predicted
    # Exact priority-greedy root occupancy on a three-petal star.
    star = masks([(0, 1, 2), (0, 3, 4), (0, 5, 6)])
    hits = 0
    for order in permutations(range(7)):
        a = 0
        for i in order:
            if independent(a | (1 << i), star):
                a |= 1 << i
        hits += a & 1
    moment = sum(Fraction((-1) ** j * comb(3, j), 2 * j + 1) for j in range(4))
    assert Fraction(hits, 5040) == moment
    return observed, moment


def schedule(d, s, turns):
    degree = d - 1
    f = root = mass = 0.0
    for i in range(1, turns + 1):
        before = f
        end = (f**s + 1 / degree) ** (1 / s)
        b = end - f
        pi = b * exp(-degree * log1p(-(f**s)))
        mass += pi
        assert mass <= 1
        f += pi * exp(degree * log1p(-(end**s)))
        root += pi * exp(d * log1p(-(end**s)))
        delta = degree * (f**s - before**s)
        assert 16 ** (-s) - 1e-12 <= delta <= 1 / e + 1e-10
        assert root >= f / 2
    return mass, root


def check_parallel_bound():
    for s, degree, f, b in product(
        (2, 3, 5), (1, 3, 50, 200), (0.0, 0.01, 0.12, 0.4), (0.0, 0.01, 0.1, 0.5)
    ):
        quotient = (1 - (f + b) ** s) / (1 - f**s)
        after = f + b * quotient**degree
        assert degree * (after**s - f**s) <= 1 / e + 1e-12
    for s in (2, 3, 4):
        for u in (32, 64, 128, 256):
            d = int(exp(u))
            turns = int(log(d - 1) / (4 * s))
            mass, root = schedule(d, s, turns)
            assert root > 0 and mass < 1
    # Closed-form cleanup optimum compared with a floating-point grid.
    for s, d in product((2, 3, 4), (2, 7, 100)):
        p = (1 / (1 + s * d)) ** (1 / s)
        best = p * (1 - p**s) ** d
        assert all(
            (i / 400) * (1 - (i / 400) ** s) ** d <= best + 1e-15 for i in range(401)
        )


def guarded_coupon_check(b, petals, needed):
    # A dry query is -1. A fresh label can be assigned adaptively to each query,
    # cross-petal query order is arbitrary, and each leaf fires exactly once.
    s = 2
    start = tuple((0, 0, -2) for _ in range(s * petals))

    @lru_cache(None)
    def best(state):
        if all(answer != -2 for _, _, answer in state):
            seen = {
                state[i][2]
                for i in range(0, len(state), s)
                if state[i][2] == state[i + 1][2] and state[i][2] >= 0
            }
            return Fraction(len(seen) >= needed)
        value = Fraction(0)
        for i, (used, mask, answer) in enumerate(state):
            if answer != -2:
                continue
            h = b - used
            for label in [-1] + [j for j in range(b) if not mask >> j & 1]:
                newmask = mask | (1 << label if label >= 0 else 0)
                child = list(state)
                child[i] = (used + 1, newmask, label)
                trial = best(tuple(child)) / h
                if h > 1:
                    child[i] = (used + 1, newmask, -2)
                    trial += Fraction(h - 1, h) * best(tuple(child))
                value = max(value, trial)
        return value

    words = list(product(range(b), repeat=s * petals))
    static = Fraction(
        sum(
            len({w[i] for i in range(0, len(w), s) if w[i] == w[i + 1]}) >= needed
            for w in words
        ),
        len(words),
    )
    assert best(start) == static
    return static


def no_transversal_gadget():
    # Three odd lobes incident with the same cubic vertex. Each lobe is a
    # subdivided K3,3 with its subdivision vertex adjacent to vertex 0.
    edges = []
    for i in range(3):
        a = 1 + 7 * i
        edges.extend(
            (a + j, a + k) for j in range(3) for k in range(3, 6) if (j, k) != (0, 3)
        )
        edges.extend([(a, a + 6), (a + 3, a + 6), (0, a + 6)])
    incidence = [[j for j, pair in enumerate(edges) if v in pair] for v in range(22)]
    assert all(len(h) == 3 for h in incidence)
    triples = masks(incidence)

    @lru_cache(None)
    def matching(vertices):
        if not vertices:
            return True
        low = (vertices & -vertices).bit_length() - 1
        return any(
            matching(vertices ^ (1 << u) ^ (1 << v))
            for u, v in edges
            if low in (u, v) and vertices >> u & 1 and vertices >> v & 1
        )

    assert not matching((1 << 22) - 1)
    assert all(bin(x & y).count("1") <= 1 for x, y in combinations(triples, 2))
    assert all(
        not (x & y and y & z and x & z and not x & y & z)
        for x, y, z in combinations(triples, 3)
    )

    return check_attached_gadget(incidence)


def check_attached_gadget(incidence):
    """Attach a twelve-petal sunflower and a two-center triple; test both guards."""
    degree = 12
    first_new = 1 + max(site for triple in incidence for site in triple)
    center = first_new
    sunflower = []
    next_site = center + 1
    for i in range(degree):
        pair = (0, next_site) if i == 0 else (next_site, next_site + 1)
        sunflower.append((center,) + pair)
        next_site += 1 if i == 0 else 2
    late_pair = (next_site, next_site + 1)
    triples = (
        [tuple(e) for e in incidence] + sunflower + [(sunflower[1][1],) + late_pair]
    )
    centers = {center, *late_pair}
    sites = set().union(*map(set, triples))
    all_a = [e for e in triples if centers.isdisjoint(e)]
    last_count = max(sum(max(e) == v for e in all_a) for v in sites - centers)
    earlier = {v: set() for v in centers}
    for edge in triples:
        members = sorted(centers.intersection(edge))
        if len(members) > 1:
            earlier[members[1]].add(members[0])
    earlier_count = max(map(len, earlier.values()))
    assert (last_count, earlier_count) == (2, 1)
    assert max(sum(v in e for e in triples) for v in sites) == degree

    # Alternating breadth-first paths in the bipartite incidence graph.
    graph = {v: [] for v in sites}
    for i, edge in enumerate(triples, start=max(sites) + 1):
        graph[i] = list(edge)
        for v in edge:
            graph[v].append(i)
    girth = len(graph) + 1
    for v in graph:
        todo, distance, parent = deque([v]), {v: 0}, {v: None}
        while todo:
            u = todo.popleft()
            for w in graph[u]:
                if w not in distance:
                    parent[w] = u
                    distance[w] = distance[u] + 1
                    todo.append(w)
                elif parent[u] != w and parent[w] != u:
                    girth = min(girth, distance[u] + distance[w] + 1)
        assert len(distance) == len(graph)
    assert girth == 8
    return {
        "degree": degree,
        "berge_girth": girth // 2,
        "all_A_charge": last_count,
        "earlier_B_partners": earlier_count,
    }


def graph_completion_star():
    # After a feasible seed leaves M single and d-M empty petals, sample
    # exact graph Gibbs followed by thinning and conservative triple cleanup.
    d = 3
    triples = masks([(0, 2 * i + 1, 2 * i + 2) for i in range(d)])
    for m, activity, u in product(
        range(d + 1), (Fraction(1, 3), Fraction(2)), (Fraction(1), Fraction(2, 3))
    ):
        seed = sum(1 << (2 * i + 1) for i in range(m))
        ground = ((1 << (2 * d + 1)) - 1) ^ seed
        pairs = [(edge & ~seed) for edge in triples if edge & seed]
        total = hit = Fraction(0)
        for a in downsets(ground):
            if not independent(a, pairs):
                continue
            size = bin(a).count("1")
            total += activity**size
            for thin in downsets(a):
                j = bin(thin).count("1")
                if thin & 1 and independent(thin | seed, triples):
                    hit += activity**size * u**j * (1 - u) ** (size - j)
        formula = (
            u
            * activity
            / (activity + (1 + activity) ** m)
            * (1 - (u * activity / (1 + activity)) ** 2) ** (d - m)
        )
        assert hit / total == formula


def asymptotic_checks():
    # Scalar comparisons used in the guard and radius estimates.
    for s in (2, 3, 4):
        for U in (32, 64, 128):
            d = int(exp(U))
            eps = 1 / (2 * s)
            C = (4 / eps) ** (1 / s)
            b = int(C * (d / U) ** (1 / s)) + 1
            mu = b * exp(-2 * d / b**s)
            if U >= 64:
                assert mu >= 2 * d ** (1 / s - eps)
            for R in (1, 2, int(U)):
                m = int(d / (R * U))
                for scale in (0, 0.01, 1, 100):
                    theta = scale / m
                    assert (R * U + theta * d) / (1 + s * theta * m) >= R * U / s * (
                        1 - 1e-12
                    )
    # Subdivision bounds for the strictly increasing continuous cavity integral.
    for s in (2, 3):
        for m in (200, 10000, 1000000):

            def integral_bounds(y):
                bins = 256
                sample = [
                    exp(-m * log1p(-((y * i / bins) ** s))) for i in range(bins + 1)
                ]
                return y / bins * sum(sample[:-1]), y / bins * sum(sample[1:])

            low, high = 0.0, (3 * log(m) / m) ** (1 / s)
            for i in range(45):
                mid = (low + high) / 2
                left, right = integral_bounds(mid)
                if right < 1:
                    low = mid
                elif left > 1:
                    high = mid
                else:
                    break
            assert integral_bounds(low)[1] <= 1 <= integral_bounds(high)[0]
            assert 0 < high - high ** (s + 1) / (s + 1) <= high
    # Basic Poisson-binomial Chernoff comparison on a finite exact coupon law.
    for b, s, d in product((3, 4, 5), (2, 3), (4, 10, 20)):
        counts = [Fraction(1)] + [Fraction(0)] * b
        for i in range(d):
            after = [Fraction(0)] * (b + 1)
            for j, weight in enumerate(counts):
                fresh = Fraction(b - j, b**s)
                after[j] += weight * (1 - fresh)
                if j < b:
                    after[j + 1] += weight * fresh
            counts = after
        empty = exp(-2 * d / b**s)
        for q in range(b):
            upper = 2 * sum(
                comb(b, i) * empty**i * (1 - empty) ** (b - i) for i in range(q + 1)
            )
            assert float(sum(counts[b - q :])) <= upper + 1e-12


def clique_checks():
    vertices = (0, 1, 2)
    pairs = tuple(combinations(vertices, 2))
    subsets = tuple(frozenset(s) for n in range(4) for s in combinations(vertices, n))
    count = 0
    for mask in range(8):
        edges = [frozenset(edge) for i, edge in enumerate(pairs) if mask & (1 << i)]
        neighbors = {
            v: {v} | {u for u in vertices if frozenset((u, v)) in edges}
            for v in vertices
        }
        independent_sets = [s for s in subsets if all(not edge <= s for edge in edges)]
        for y in product(
            (Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1)), repeat=3
        ):
            values = {
                s: sum(
                    (-1) ** len(a) * prod(y[i] for i in a)
                    for a in independent_sets
                    if a <= s
                )
                for s in subsets
            }
            for clique in subsets:
                if not clique or any(
                    frozenset(edge) not in edges for edge in combinations(clique, 2)
                ):
                    continue
                outside = frozenset(vertices) - clique
                if any(values[s] <= 0 for s in subsets if s <= outside):
                    continue
                permitted = (
                    sum(y[i] * values[outside - neighbors[i]] for i in clique)
                    < values[outside]
                )
                assert permitted == all(value > 0 for value in values.values())
                count += 1
    return count


def exceptional_matching_checks():
    """Enumerate every partial tuple matching on two-token triple and four-vertex edges."""
    count = 0
    for r in (3, 4):
        tuples = list(product(range(2), repeat=r))
        matchings = [()] + [(row,) for row in tuples]
        matchings.extend(
            (a, b)
            for a, b in combinations(tuples, 2)
            if all(x != y for x, y in zip(a, b))
        )
        for matching in matchings:
            for earlier in product((-1, 0, 1), repeat=r - 1):
                forbidden = {row[-1] for row in matching if row[:-1] == earlier}
                assert len(forbidden) <= 1
                for token in (0, 1):
                    assert (token in forbidden) == (earlier + (token,) in matching)
                count += 1
            for i, j in permutations(range(r), 2):
                projection = {(row[i], row[j]) for row in matching}
                for token in (0, 1):
                    assert sum(a == token for a, _ in projection) <= 1
                    assert all(
                        row[i] != token or (token, row[j]) in projection
                        for row in matching
                    )
                    count += 1
    return count


def lift_check():
    """Enumerate the binary incidence lift of K_3,3 and measure its girth."""
    sides = range(6)
    graph = [[] for _ in sides]
    for bit, (v, w) in enumerate(product(range(3), range(3, 6))):
        graph[v].append((w, 1 << bit))
        graph[w].append((v, 1 << bit))
    girth = None
    for v in sides:
        # Fiber translations preserve distances, so one root per base vertex suffices.
        start = (v, 0)
        parent = {start: None}
        dist = {start: 0}
        todo = deque([start])
        while todo:
            x = todo.popleft()
            if girth is not None and 2 * dist[x] >= girth:
                continue
            for w, bit in graph[x[0]]:
                y = (w, x[1] ^ bit)
                if y not in parent:
                    parent[y] = x
                    dist[y] = dist[x] + 1
                    todo.append(y)
                elif parent[x] != y and parent[y] != x:
                    length = dist[x] + dist[y] + 1
                    girth = length if girth is None else min(girth, length)
    assert girth == 8
    return girth


def run_checks():
    path = masks([(0, 1, 2), (2, 3, 4)])
    star = masks([(0, 1, 2), (0, 3, 4), (0, 5, 6)])
    square = masks([(0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)])
    fano = masks([tuple((a + j) % 7 for a in (0, 1, 3)) for j in range(7)])
    examples = [
        ("loose path", 5, path, 2),
        ("three-petal star", 7, star, 2),
        ("loose square", 8, square, 2),
        ("Fano plane", 7, fano, 3),
    ]
    for _, n, edges, expected in examples:
        assert not game(n, edges, expected - 1) and game(n, edges, expected)
    residuals = sum(
        residual_check(n, h) for n, h in [(5, path), (7, star), (8, square)]
    )
    assert independent(1 << 1 | 1 << 2, path)
    assert not independent(1 << 0 | 1 << 1 | 1 << 2, path)
    assert independent(1 << 0, path)
    assert not independent(1 << 0 | 1 << 2 | 1 << 3 | 1 << 4, path)
    triangle = masks([(0, 1, 3), (1, 2, 4), (2, 0, 5)])
    assert set(edge & ~0b111000 for edge in triangle) == {3, 5, 6}
    attachment = no_transversal_gadget()
    graph_completion_star()
    average_core_check()
    parallel, priority = check_small_tree()
    guarded = [str(guarded_coupon_check(2, 2, t)) for t in (1, 2)]
    check_parallel_bound()
    asymptotic_checks()
    return {
        "exact": {
            "edge_budget_comparisons": exact_edge_budgets(),
            "clipped_shearer_graph_vectors": transfer_checks(),
            "clique_replacement_comparisons": clique_checks(),
            "adaptive_stars": [
                {"tokens": b, "petal_size": s, "petals": n, "loss": loss}
                for b, s, n, loss in coupon_checks()
            ],
            "guarded_two_petal_thresholds_1_2": guarded,
            "exceptional_matching_comparisons": exceptional_matching_checks(),
            "heterogeneous_petal_laws": petal_law(),
            "star_optimal_fixed_activity_loss_interval_d6_s2_h4": continuous_activity_check(),
            "paint_numbers": {name: value for name, _, _, value in examples},
            "residual_extension_comparisons": residuals,
            "two_level_tree_root_probability": str(parallel),
            "priority_three_petal_star_root_probability": str(priority),
            "binary_lift_of_K33_incidence_girth": lift_check(),
            "cubic_gadget_has_perfect_matching": False,
            "connected_guarded_triple_system": attachment,
            "graph_completion_star_petal_counts": [0, 1, 2, 3],
        },
        "numerical": {
            "fixed_activity_grid_d18_h12": variational_checks(),
            "token_bounds_on_test_grid_d24_s2": potential_probes(),
            "diagnostics": [
                "hard-core drift, initial risks, and first-moment signs",
                "guarded coupon tails and radius inequalities",
                "parallel increments, schedule masses, and continuous greedy integrals",
            ],
        },
        "status": "passed",
    }


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that every assertion is active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("verification_summary.json"),
        help="destination of the JSON summary",
    )
    args = parser.parse_args()
    results = run_checks()
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    exact = results["exact"]
    print(
        f"Passed {exact['edge_budget_comparisons']:,} edge comparisons, "
        f"{exact['clipped_shearer_graph_vectors']:,} Shearer graph/vector cases, "
        f"{len(exact['adaptive_stars'])} adaptive star games, and all remaining checks."
    )
    print(f"Wrote {args.output.name}")


if __name__ == "__main__":
    main()
