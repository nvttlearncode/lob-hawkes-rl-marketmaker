import json
import platform
import statistics
import time

from .engine import Book, Reference


def replay(cls, tape):
    book = cls()
    start = time.perf_counter()
    for args in tape:
        if len(args) == 1:
            book.cancel(*args)
        else:
            book.submit(*args)
    return len(tape) / (time.perf_counter() - start)


if __name__ == "__main__":
    tape = []
    for i in range(0, 300000, 6):
        tape.extend(
            [
                (i, True, 99, 2, "limit"),
                (i + 1, False, 101, 2, "limit"),
                (i + 2, True, 99, 1, "limit"),
                (i + 3, False, 0, 3, "market"),
                (i + 4, True, 101, 1, "ioc"),
                (i + 1,),
            ]
        )
    result = {
        "python": platform.python_version(),
        "system": platform.platform(),
        "events": len(tape),
    }
    for cls in [Book, Reference]:
        replay(cls, tape[:6000])
        runs = [replay(cls, tape) for _ in range(5)]
        result[cls.__name__] = {"runs": runs, "median": statistics.median(runs)}
    print(json.dumps(result, indent=2))
