"""Independent exact finite-domain oracle; NOT a Lean kernel proof."""
from itertools import product, combinations
from fractions import Fraction as Q
import argparse
import importlib.util
import json
from pathlib import Path


def truth(x):
    x = Q(x)
    if not 0 <= x <= 1:
        raise ValueError('truth degree must be in [0,1]')
    return x


def t(a, b):
    return max(Q(0), truth(a) + truth(b) - 1)


def implication(a, b):
    return min(Q(1), 1 - truth(a) + truth(b))


def F(p, h):
    if not p or len(p) != len(h):
        raise ValueError('one common nonempty domain required')
    return min(implication(x, y) for x, y in zip(p, h))


def D(p, h):
    return max(x - y for x, y in zip(p, h))


def check(archive=None):
    levels = tuple(Q(i, 4) for i in range(5))
    triples = tuple(product(levels, repeat=3))
    for a, b, c in triples:
        assert (t(a, b) <= c) == (a <= implication(b, c))
        assert t(t(a, b), c) == t(a, t(b, c))
        assert t(implication(a, b), implication(b, c)) <= implication(a, c)
    predicates = tuple(product(levels, repeat=2))
    for p, h in product(predicates, repeat=2):
        f = F(p, h)
        assert 0 <= f <= 1
        assert f == 1 - max(0, D(p, h))
        assert (f == 1) == all(x <= y for x, y in zip(p, h))
        assert f <= F(p[:1], h[:1])
        for theta in levels:
            assert (theta <= f) == all(t(theta, x) <= y for x, y in zip(p, h))
    cases = saturated = negative = 0
    for p, h, r in product(predicates, repeat=3):
        d1, d2, d12 = D(p, h), D(h, r), D(p, r)
        a, b, c = max(0, d1), max(0, d2), max(0, d12)
        f = F(p, r)
        bound = t(F(p, h), F(h, r))
        assert f >= bound
        assert (bound == f) == (c == min(1, a + b))
        assert (d12 == d1+d2) == any(x-y == d1 and y-z == d2 for x,y,z in zip(p,h,r))
        saturated += int(a+b >= 1)
        negative += int(min(d1,d2,d12) < 0)
        cases += 1
    p, h, r = (Q(4,5), Q(4,5)), (Q(1,10), Q(4,5)), (Q(1,10), Q(1,10))
    assert t(F(p,h), F(h,r)) == 0 and F(p,r) == Q(3,10)
    assert F((Q(1,10),), (Q(9,10),)) == 1
    assert F((Q(9,10),), (Q(1,10),)) == Q(1,5)
    # Full static cover may fail to restore a route; exact dynamic feasibility is different.
    original = (Q(1), Q(1), Q(1))
    broken = (Q(1), Q(2,5), Q(1,5))
    cost = {1: 1, 2: 2}
    def repaired(s):
        return tuple(original[i] if i in s else v for i,v in enumerate(broken))
    def passes(v):
        return all(F((x,), (y,)) >= Q(19,20) for x,y in zip(v,v[1:]))
    actions = [set(s) for k in range(3) for s in combinations(cost,k)]
    covers = [s for s in actions if 1 in s and s.intersection({1,2})]
    static = min(covers,key=lambda s:sum(cost[i] for i in s))
    dynamic = min((s for s in actions if passes(repaired(s))),key=lambda s:sum(cost[i] for i in s))
    assert static == {1} and not passes(repaired(static)) and dynamic == {1,2}
    # Pair-dependent alignment/weights cannot inherit a fixed-space triangle inequality.
    pair_distance = {frozenset((0,1)): Q(0), frozenset((1,2)): Q(0), frozenset((0,2)): Q(1)}
    assert pair_distance[frozenset((0,2))] > pair_distance[frozenset((0,1))]+pair_distance[frozenset((1,2))]
    checks = {}
    if archive:
        import numpy as np
        for name in ('run_synthetic','run_routes','run_real_routes'):
            path = Path(archive)/'experiments'/(name+'.py')
            spec = importlib.util.spec_from_file_location(name,path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for p,h in product(predicates,repeat=2):
                observed = module.F(np.array(p,dtype=float),np.array(h,dtype=float))
                assert abs(observed-float(F(p,h))) < 1e-12, (name,p,h,observed)
            checks[name] = len(predicates)**2
    for p,h in [((),()),((0,),()),((2,),(0,))]:
        try: F(p,h)
        except ValueError: pass
        else: raise AssertionError('invalid domain accepted')
    return dict(status='PASS',residuation_triples=len(triples),predicate_pairs=len(predicates)**2,
                composition_triples=cases,saturated_cases=saturated,negative_deficit_cases=negative,
                dynamic_counterexample='PASS',invalid_domains='PASS',experiment_function_pairs=checks,
                lean_kernel='NOT_TESTED_BY_THIS_SCRIPT')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.archive),indent=2))
