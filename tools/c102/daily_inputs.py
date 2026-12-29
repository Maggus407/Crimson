"""Reproduce one cold XTX daily request. Offline, no server or model required.

For English or Python, pass the matching Qwen4 v2 UTF-8 prompt as --text.
A shortened prompt has a different digest from its public source. The manifest
pins the final request and the server-rendered token IDs for each exact case.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

TASKS = ("python", "english", "chat")
# Number of complete observation rows and padding for chat repeat zero.
CHAT = {2048: (65, 44), 8192: (277, 46), 65024: (2193, 0),
        128000: (4288, 5), 250000: (8345, 14)}
# Public input length, rows to omit, padding added to the preceding line.
CUT = {128000: (131072, 141, 30), 250000: (262144, 553, 22)}
QUESTIONS = (
    "Ich habe morgen meinen ersten Arbeitstag im Archiv. Wie kann ich feststellen, "
    "ob zwei Zeilen zur selben Beobachtung gehören? Erklär mir das an einem kleinen "
    "erfundenen Beispiel und zeig mir Schritt für Schritt, wie ich den Vergleich dokumentiere.",
    "Meine Kollegin hat für dieselbe Beobachtung zwei verschiedene Messwerte gefunden. "
    "Was sollte ich ihr raten, bevor sie einen davon in den Bericht übernimmt? Gib mir "
    "zwei konkrete Beispiele und erkläre, was wir jeweils protokollieren sollten.",
    "Wir haben viele Versionen alter Beobachtungen. Wie kann ich jemandem ohne "
    "Programmiererfahrung den Unterschied zwischen einer echten Änderung und einer "
    "doppelten Übertragung erklären? Beschreibe einen Ablauf mit einem Beispiel und typischen Fehlern.",
)


def archive(count):
    rng = random.Random("c102-E08-v1-1000000-prose")
    sites = "Alder Birch Cedar Elm Hazel Juniper Larch Maple Oak Pine Willow".split()
    for i in range(count):
        site = rng.choice(sites)
        value = rng.randrange(10000)
        rev = rng.randrange(1, 100)
        direction = rng.choice(("north", "east", "south", "west"))
        yield (f"Station {site} filed observation {i}, revision {rev}, "
               f"with a reading of {value} in the {direction} sector.")


def chat(size, repeat):
    count, pad = CHAT[size]
    sample = ("Hier ist ein künstliches Stationsarchiv. Wir gehen gleich gemeinsam "
              "die Einträge durch.\n" + "\n".join(archive(count))
              + "\nEnde des Auszugs" + " ." * (pad + 2 * repeat))
    return [
        ("user", sample),
        ("assistant", "Ich habe den Auszug vorliegen. Was möchtest du wissen?"),
        ("user", "Lass uns dabei auf Deutsch bleiben. Was enthält eine Zeile?"),
        ("assistant", "Die Zeile nennt Station, Beobachtungsnummer, Revision, Messwert und Sektor."),
        ("user", QUESTIONS[repeat] + " Schreib mir bitte ungefähr 300 Wörter."),
    ]


def shorten(size, text):
    if size not in CUT:
        return text
    _, skip, pad = CUT[size]
    lines = text.splitlines(keepends=True)
    split = len(lines) * 3 // 4
    if split < 1 or split + skip >= len(lines):
        raise ValueError("input too short for this case")
    lines[split - 1] = lines[split - 1].rstrip("\n") + " ." * pad + "\n"
    return "".join(lines[:split] + lines[split + skip:])


def encode(value):
    return json.dumps(value, sort_keys=True).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(task, size, repeat):
    rows = json.loads(Path(__file__).with_name("daily_hashes.json").read_bytes())
    return rows[f"{task}-{size}-{repeat}"]


def request(task, size, repeat, source=None):
    if task not in TASKS or size not in CHAT or repeat not in range(3):
        raise ValueError("unknown case")
    expected = fixture(task, size, repeat)
    if task == "chat":
        if source is not None:
            raise ValueError("chat uses the built-in synthetic archive")
        turns = chat(size, repeat)
    else:
        length = CUT[size][0] if size in CUT else size
        if source is None or sha(source) != expected["source"]:
            raise ValueError(f"expected original {task} {length} r{repeat}, SHA-256 {expected['source']}")
        turns = [("user", shorten(size, source.decode("utf-8")))]
    result = dict(model="amd-engine", max_tokens=256, temperature=0, seed=42, cache_prompt=False,
                  chat_template_kwargs={"enable_thinking": False}, reasoning_effort="none",
                  stream=True, stream_options={"include_usage": True},
                  messages=[dict(role=r, content=c) for r, c in turns])
    if sha(encode(result)) != expected["request"]:
        raise ValueError("request digest mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--tokens", type=int, choices=sorted(CHAT), required=True)
    parser.add_argument("--repeat", type=int, choices=range(3), required=True)
    parser.add_argument("--text", type=Path, help="exact source bytes, including final newline if present")
    args = parser.parse_args()
    try:
        body = request(args.task, args.tokens, args.repeat, args.text.read_bytes() if args.text else None)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(encode(body).decode("utf-8"))


if __name__ == "__main__":
    main()
