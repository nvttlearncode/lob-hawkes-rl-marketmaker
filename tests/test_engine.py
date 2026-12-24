from collections import defaultdict

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lab.engine import Book, Gateway, Reference


def test_fifo_price_and_partial():
    b = Book()
    for i, p in enumerate([102, 101, 101, 100]):
        b.submit(i, False, p, 4, "limit")
    assert b.ahead(2) == 4
    assert b.submit(4, True, 101, 6, "ioc") == [(3, 4, 100, 4), (1, 4, 101, 2)]
    assert b.ahead(2) == 2
    assert b.cancel(1) and not b.cancel(1)
    assert b.ahead(2) == 0
    assert b.depth(False, 2) == [(101, 4), (102, 4)]


def test_atomic_fok_and_ioc():
    b = Book()
    b.submit(1, True, 100, 1, "limit")
    b.submit(2, True, 99, 2, "limit")
    assert b.submit(3, False, 100, 2, "fok") == []
    assert b.submit(4, False, 99, 3, "fok") == [(1, 4, 100, 1), (2, 4, 99, 2)]
    assert not b.submit(5, True, 110, 3, "ioc")
    assert not b.depth(True, 10)
    with pytest.raises(ValueError):
        b.submit(6, True, 1, -1, "market")


def test_latency():
    g = Gateway()
    g.send(5, 1, True, 100, 2, "limit")
    g.send(1, 2, True, 100, 2, "limit")
    g.send(5, 3, False, 0, 3, "market")
    g.send(6, 1)
    assert g.advance(4) == [[]]
    assert g.advance(6) == [[], [(2, 3, 100, 2), (1, 3, 100, 1)], True]
    with pytest.raises(ValueError):
        g.advance(0)


@given(
    st.lists(
        st.tuples(
            st.booleans(),
            st.integers(95, 105),
            st.integers(1, 8),
            st.sampled_from(["limit", "limit", "market", "ioc", "fok", "cancel"]),
        ),
        min_size=1,
        max_size=80,
    )
)
def test_differential_conservation(events):
    b = Book()
    oracle = Reference()
    cash = defaultdict(int)
    inventory = defaultdict(int)
    remaining = {}
    for i, (side, p, q, kind) in enumerate(events):
        if kind == "cancel":
            target = p % max(1, i)
            assert b.cancel(target) == oracle.cancel(target)
            continue
        remaining[i] = q
        fills = b.submit(i, side, p, q, kind)
        assert fills == oracle.submit(i, side, p, q, kind)
        for maker, taker, price, size in fills:
            assert 0 < size <= min(remaining[maker], remaining[taker])
            for owner in (maker, taker):
                remaining[owner] -= size
                signed = size if events[owner][0] else -size
                inventory[owner] += signed
                cash[owner] -= signed * price
        for buy in (True, False):
            levels = oracle.levels[buy]
            assert b.depth(buy, 100) == [
                (price, sum(levels[price].values()))
                for price in sorted(levels, reverse=buy)
            ]
    assert sum(cash.values()) == sum(inventory.values()) == 0


def test_fenwick_compaction_and_partial_parity():
    book, oracle = Book(), Reference()
    for i in range(400):
        for b in (book, oracle):
            b.submit(i, True, 99, 2 + i % 5, "limit")
    for i in list(range(291)) + [322, 396, 382]:
        assert book.cancel(i) == oracle.cancel(i)
    for i, qty in enumerate([1, 4, 8, 32, 17], 500):
        assert book.submit(i, False, 0, qty, "market") == oracle.submit(
            i, False, 0, qty, "market"
        )
        ahead = 0
        for order, volume in oracle.levels[True][99].items():
            assert book.ahead(order) == ahead
            ahead += volume
        assert book.depth(True, 1) == [(99, ahead)]


def test_late_cancel_preserves_partial_execution():
    g = Gateway()
    g.send(20, 1, True, 99, 2, "limit")
    g.send(50, 1)
    g.send(5, 2, False, 0, 1, "market")
    g.send(20, 3, False, 0, 1, "market")
    assert g.advance(20) == [[], [], [(1, 3, 99, 1)]]
    assert g.book.depth(True, 1) == [(99, 1)]
    assert g.advance(50) == [True]
    assert not g.book.depth(True, 1)
