"""Exact comparisons against full unbounded replay, including non-genesis cuts."""

import random
from itertools import product

import pytest

from collabosm.oz_chain.fold import dot
from collabosm.oz_chain.pair import Pair, Return, compile_word
from collabosm.oz_chain.parabola import State, trace
from collabosm.oz_chain.walls import Tile, Wall, classify, excess, sign, summarize


def test_heads_recover_full_displacement_with_history_and_backwards():
    rng = random.Random(981723)
    for d in (1, 3, 9):
        def site(dim=d):
            return tuple(rng.randint(-7, 7) for _ in range(dim))

        for _ in range(60):
            p = trace(d, [site() for _ in range(4)])
            a, b = site(), site()
            if a == b:
                b = (b[0]+1, *b[1:])
            pair = Pair(a, b)
            word = "".join(rng.choices("AB", k=rng.randrange(1, 8)))
            n = rng.randrange(9)
            replay = p
            for token in word*n:
                replay = replay.advance(a if token == "A" else b)
            result = pair.jump(p, word, n)
            assert result == replay
            assert pair.jump(result, word, -n) == p
            assert pair.restore(p, *pair.sample(result)) == result
            block = compile_word(pair.distance, word)
            assert block.power(n).then(block.power(-n)) == Return()
            assert block.power(n) == compile_word(pair.distance, word*n)
            if pair.distance > 1:
                u, v = pair.sample(result)
                with pytest.raises(ValueError):
                    pair.restore(p, u + 1, v)


def test_classification_and_dynamic_thresholds_every_split():
    rng = random.Random(150)
    for _ in range(140):
        n = rng.randrange(14)
        events = [tuple(rng.randint(-4, 4) for _ in range(4)) for _ in range(n)]
        end = trace(4, events)
        s = (rng.randint(-3, 3),) + tuple(rng.randint(-1, 1) for _ in range(3))
        c = rng.randint(-5, 5)
        target = sign(dot(s, end.x) - c*end.m)
        assert classify(s, c, events)[0] == target
        if excess(s) <= 1:
            full = summarize(s, events)
            assert full.decide(c) == target
            for k in range(n + 1):
                assert summarize(s, events[:k]).append(summarize(s, events[k:])) == full
        else:
            with pytest.raises(ValueError):
                summarize(s, events)
    assert classify((3,), -1, [(-1,), (0,)]) == (0, 2)
    assert Tile(0).decide(-1) == 1


def test_all_seams_of_five_bits_and_pair_radical():
    for d in range(1, 12):
        motif = compile_word(d, "ABA")
        assert motif == Return(1+d*d, d*(d*d+2), d, 1+d*d)
        assert motif.hybrid is not None
        for bits in product("AB", repeat=5):
            word = "".join(bits)
            mat = compile_word(d, word)
            assert mat.phase in {(1, 0), (0, 1), (1, 1)}
            _, b, c, h = mat.axis
            assert b*b + 2*b*c - h*h == -(mat.trace**2-4)
            for k in range(6):
                assert compile_word(d, word[:k]).then(compile_word(d, word[k:])) == mat
    assert compile_word(1, "ABA").hybrid == (2, 1, -2, 0)
    pair = Pair((0,), (1,))
    assert pair.jump(State.genesis(1), "A", 10**20) == State((0,), 1, 10**20+1)


def test_adverse_site_refutes_inexact_wall_or_proves_whole_box():
    rng = random.Random(442)
    dom = ((-3, -4), (4, 3))
    for _ in range(90):
        w = Wall((rng.randint(-8, 8), rng.randint(-8, 8)), rng.randint(-2, 4), rng.randint(-2, 8))
        assert w.test(w.adverse(dom)) == min(w.test(x) for x in product(range(-3, 5), range(-4, 4)))
        for domain in (dom, None):
            f = w.obstruction(domain)
            if f is not None:
                assert w.score(f.state()) <= 0
            else:
                assert w.score(State.genesis(2)) > 0 and w.test(w.adverse(domain)) >= 0
        p = trace(2, [(1, 1), (-1, 4)])
        a = (rng.randint(-4, 4), rng.randint(-4, 4))
        assert w.pull(a).score(p) == w.score(p.advance(a))
        assert w.translate(a).score(p.translate(a)) == w.score(p)


def test_invalid_inputs_and_irrecoverable_data():
    with pytest.raises(ValueError):
        Return(2, 0, 0, 1)
    with pytest.raises(ValueError):
        compile_word(1, "AY")
    with pytest.raises(ValueError):
        compile_word(True, "AB")
    with pytest.raises(ValueError):
        Pair((0,), (0,))
    with pytest.raises(ValueError):
        Return().power(1.0)
    with pytest.raises(ValueError):
        State((1,), 1, 2).nearest()
