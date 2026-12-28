"""Generate deterministic token and project text inputs in the current directory."""

import json
import sys
from pathlib import Path


def save(name, rows):
    Path(name + ".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def case(n, **kw):
    return dict(ids=[100 + ((i * 317 + 97) % 44000) for i in range(n)], **kw)


if __name__ == "__main__":
    save(
        "smoke",
        [
            {"text": "What is 4 + 7? Answer with the number.", "max_tokens": 12},
            case(2080, max_tokens=5),
            case(8, warm=True, max_tokens=3),
        ],
    )
    save(
        "edges",
        [
            case(n, max_tokens=2)
            for n in (
                1,
                2,
                3,
                63,
                64,
                65,
                66,
                127,
                128,
                129,
                288,
                511,
                512,
                513,
                1023,
                1024,
                1025,
                1026,
                2047,
                2048,
                2049,
                2050,
                4098,
            )
        ]
        + [
            case(4097, cancel_ms=50),
            case(2049, max_tokens=4),
            case(33, warm=True, max_tokens=4),
        ],
    )
    warm = [case(1025, max_tokens=4), case(2049, max_tokens=4)]
    save("cal", warm + [case(16384, max_tokens=16)])
    save("slow", [case(8194, max_tokens=4), case(7, warm=True, max_tokens=5)])
    save(
        "context",
        warm + [case(n, max_tokens=16) for n in (4096, 16384, 32768, 65536, 131057)],
    )
    save(
        "park",
        [
            case(4133, max_tokens=5),
            case(129, warm=True, max_tokens=16),
            case(4133, max_tokens=5, park=True),
            case(2065, max_tokens=9),
            case(129, warm=True, resume=True, max_tokens=16),
            case(2049, max_tokens=2, park=True),
            case(4097, cancel_ms=0),
            case(65, warm=True, resume=True, max_tokens=16),
        ],
    )
    save("wide", warm + [case(262129, max_tokens=16)])
    if len(sys.argv) > 1:
        workloads = Path(sys.argv[1])

        def request(name, n):
            return {"text": (workloads / (name + ".txt")).read_text(), "max_tokens": n}

        save("paired", warm + [request("doc", 128), request("long", 64)])
        save("verify", [request("multilingual", 128), request("long", 16)])
