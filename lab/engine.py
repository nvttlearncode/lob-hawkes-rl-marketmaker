import heapq
from itertools import count

from .native import Book


class Gateway:
    """Exchange clock with independent message delays and FIFO ties."""

    def __init__(self):
        self.book = Book()
        self.clock = 0
        self.sequence = count()
        self.pending = []

    def send(self, delay, *order):
        if delay < 0:
            raise ValueError("negative latency")
        heapq.heappush(self.pending, (self.clock + delay, next(self.sequence), order))

    def advance(self, until):
        if until < self.clock:
            raise ValueError("clock reversal")
        results = []
        while self.pending and self.pending[0][0] <= until:
            self.clock, _, args = heapq.heappop(self.pending)
            results.append(
                self.book.cancel(*args) if len(args) == 1 else self.book.submit(*args)
            )
        self.clock = until
        return results


class Reference:
    """Independent sorted-price oracle. Dict insertion order gives FIFO."""

    def __init__(self):
        self.levels = [{}, {}]
        self.live = {}

    def cancel(self, i):
        if i not in self.live:
            return False
        side, p = self.live.pop(i)
        level = self.levels[side][p]
        del level[i]
        if not level:
            del self.levels[side][p]
        return True

    def submit(self, i, buy, p, q, kind):
        if (
            i in self.live
            or q <= 0
            or (kind != "market" and p <= 0)
            or kind not in ("market", "limit", "ioc", "fok")
        ):
            raise ValueError
        other = self.levels[not buy]
        prices = [
            v
            for v in sorted(other, reverse=not buy)
            if kind == "market" or (v <= p if buy else v >= p)
        ]
        if kind == "fok" and sum(sum(other[v].values()) for v in prices) < q:
            return []
        trades = []
        for v in prices:
            level = other[v]
            while level and q:
                maker = next(iter(level))
                size = min(q, level[maker])
                trades.append((maker, i, v, size))
                q -= size
                level[maker] -= size
                if not level[maker]:
                    self.cancel(maker)
            if not q:
                break
        if q and kind == "limit":
            self.levels[buy].setdefault(p, {})[i] = q
            self.live[i] = (buy, p)
        return trades
