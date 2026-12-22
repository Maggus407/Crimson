"""Fixed local PLE pilot. No tool execution. Python completions run only in bubblewrap."""

import ast
import json
import re
import subprocess
import tempfile

from toolcalls import form

# Each test calls solve with one JSON input. Compare returned JSON including types.
CODING = [
    (
        "Remove duplicates keeping first occurrence order",
        [([3, 1, 3], [3, 1]), ([], []), ([0, 1, 0, 2], [0, 1, 2])],
    ),
    (
        "List positive divisors of a positive integer in ascending order",
        [(1, [1]), (9, [1, 3, 9]), (6, [1, 2, 3, 6])],
    ),
    (
        "Longest common prefix of a list of strings, empty string for no input",
        [([], ""), (["xy", "x"], "x"), (["ab", "cd"], "")],
    ),
    ("Return cumulative sums of the list", [([1, -3, 4], [1, -2, 2]), ([], [])]),
    (
        "Run-length encode a string as a list of [character,count] pairs",
        [("ääbbä", [["ä", 2], ["b", 2], ["ä", 1]]), ("", [])],
    ),
    (
        "Return counts of whitespace-separated words after casefolding",
        [("Straße STRASSE", {"strasse": 2}), ("", {})],
    ),
    ("Flatten nested lists of integers recursively", [([1, [[], 2, [3]]], [1, 2, 3]), ([], [])]),
    (
        "List all starting indices of overlapping occurrences of aa in the string",
        [("aaa", [0, 1]), ("baab", [1]), ("", [])],
    ),
    ("Rotate the list left by two places with wraparound", [([1], [1]), ([], []), ([1, 2, 3], [3, 1, 2])]),
    (
        "Merge sorted or unsorted closed intervals that overlap. Return sorted lists",
        [([[4, 5], [1, 4], [7, 7]], [[1, 5], [7, 7]]), ([], [])],
    ),
    ("Index of first character that occurs once, or -1", [("abac", 1), ("aabb", -1), ("", -1)]),
    (
        "Compute the maximum sum of a nonempty contiguous subarray, 0 on empty input",
        [([-3, -1], -1), ([2, -1, 3], 4), ([], 0)],
    ),
    (
        "Return a boolean indicating balanced brackets. Ignore all characters except ()[]{}",
        [("([)]", False), ("x{[]}", True), ("", True)],
    ),
    ("Transpose a rectangular matrix into lists", [([[1, 2], [3, 4]], [[1, 3], [2, 4]]), ([], [])]),
    (
        "List missing integers between min and max inclusive, sorted, empty for no data",
        [([4, 1, 1], [2, 3]), ([], [])],
    ),
    ("Chunk a list into groups of 3, keeping a partial tail", [([1, 2, 3, 4], [[1, 2, 3], [4]]), ([], [])]),
    (
        "Return true if the input integer is prime, otherwise false",
        [(-5, False), (1, False), (2, True), (49, False), (101, True)],
    ),
    (
        "Evaluate a postfix expression of space-separated integers and + - * operators",
        [("3 4 - 2 *", -2), ("-2 5 +", 3)],
    ),
    (
        "Split on the first = only, return [key,value] with null for absent value",
        [("x=y=z", ["x", "y=z"]), ("a", ["a", None]), ("a=", ["a", ""])],
    ),
    (
        "Invert a dictionary into value to sorted list of keys",
        [({"z": "x", "a": "x"}, {"x": ["a", "z"]}), ({}, {})],
    ),
    ("Return sorted unique integers that occur at least twice", [([3, 1, 3, 1, 3], [1, 3]), ([], [])]),
    (
        "Convert seconds to HH:MM:SS with at least two digits for hours, no wrapping",
        [(360001, "100:00:01"), (0, "00:00:00")],
    ),
    ("Return median of nonempty numbers as a float", [([3, 1], 2.0), ([3, 2, 1], 2.0)]),
    (
        "Check if a string is a palindrome after casefolding and dropping non-alphanumerics",
        [("A,b a!", True), ("äx", False)],
    ),
    ("Return length of longest substring without repeated characters", [("abba", 2), ("", 0), ("abcabc", 3)]),
    ("Replace every literal backslash followed by n with a newline", [(r"x\ny", "x\ny"), ("a", "a")]),
    ("Return longest consecutive run of ones as an integer length", [([1, 1, 0, 1], 2), ([], 0)]),
    (
        "Stable partition integers into even then odd, return flat list",
        [([3, 2, -1, 0], [2, 0, 3, -1]), ([], [])],
    ),
    (
        "Return products of all other numbers at each index, without division",
        [([0, 2, 3], [6, 0, 0]), ([7], [1]), ([0, 1, 0], [0, 0, 0])],
    ),
    (
        "Return all root-to-leaf dot paths in nested dictionaries sorted, scalars are leaves",
        [({"z": 1, "a": {"b": 2}}, ["a.b", "z"]), ({}, [])],
    ),
]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def generate():
    for i, (task, tests) in enumerate(CODING):
        yield (
            "code",
            i,
            "Write Python def solve(x). " + task + ". Return only code, standard library only.",
            {},
            tests,
        )
    for i in range(30):
        tag = ["Größe", "東京", "λ_z9", 'line\nquote"', "a\\b"][i % 5] + str(i)
        obj = {"key": tag, "count": i - 7, "enabled": bool(i % 2), "items": [None, tag, i]}
        text = (
            f"Output JSON only, exactly four keys. key is {canonical(tag)}, count is {i}-7, "
            f"enabled is true if {i} is odd, items is [null, key value, {i}]."
        )
        yield "json", i, text, {}, obj
        names = ["lookup_record", "lookup_records", "lookup_record_v2"]
        args = {"key": tag, "limit": i + 1, "exact": bool(i % 2)}
        props = {k: {"type": t} for k, t in zip(args, ["string", "integer", "boolean"])}
        schema = {"type": "object", "properties": props, "required": list(props)}
        tools = [{"type": "function", "function": {"name": n, "parameters": schema}} for n in names]
        text = f"Call only {names[i % 3]} exactly once with key {canonical(tag)}, limit {i + 1} and exact {str(bool(i % 2)).lower()}."
        yield "tool", i, text, {"tools": tools}, [names[i % 3], args]
    for i in range(20):
        n = 20 + i * 7
        problems = [
            (f"How many positive integers up to {n} are divisible by 3 or 5?", n // 3 + n // 5 - n // 15),
            (f"How many unordered pairs can be picked from {n} people?", n * (n - 1) // 2),
            (f"Starting at {n}, apply x = (2*x+3) mod 97 twice. Final value?", (4 * n + 9) % 97),
            (
                f"A snail climbs 5 m daily and slips 2 m nightly. Days to first reach {n} m?",
                (n - 5 + 2) // 3 + 1,
            ),
        ]
        text, value = problems[i % 4]
        yield "reason", i, text + " Return only the integer.", {}, value


def sandbox(code, inputs):
    runner = """import json,sys,resource
resource.setrlimit(resource.RLIMIT_AS,(192<<20,192<<20))
resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
resource.setrlimit(resource.RLIMIT_CPU,(1,1))
resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
source,inputs=json.load(sys.stdin)
scope={}
exec(compile(source,'solution.py','exec'),scope)
print(json.dumps([scope['solve'](x) for x in inputs],allow_nan=False))
"""
    with tempfile.TemporaryDirectory() as work:
        cmd = [
            "bwrap",
            "--unshare-all",
            "--unshare-user",
            "--disable-userns",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "/usr/bin/python3",
            "-IBS",
            "-c",
            runner,
        ]
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as err:
            out = subprocess.run(
                cmd,
                check=False,
                input=json.dumps([code, inputs]),
                text=True,
                timeout=4,
                cwd=work,
                stdout=output,
                stderr=err,
                env={},
            )
            err.seek(0)
            error = err.read(200)
            if error.startswith(b"bwrap:"):
                raise RuntimeError(error)
            if out.returncode:
                return None
            output.seek(0)
            return json.load(output)


def judge(kind, opts, expected, message):
    text = (message.get("content") or "").strip()
    calls = message.get("tool_calls") or []
    try:
        if kind == "tool":
            parsed, errors = form(opts["tools"], calls)
            return (
                len(calls) == 1
                and bool(calls[0].get("id"))
                and not errors
                and canonical(parsed) == canonical([expected])
            )
        if calls:
            return False
        if kind == "code":
            match = re.fullmatch(r"```(?:python|py)?\s*(.*?)\s*```", text, re.DOTALL)
            code = match.group(1) if match else text
            ast.parse(code)
            result = sandbox(code, [x for x, _ in expected])
            return canonical(result) == canonical([y for _, y in expected])
        return canonical(json.loads(text)) == canonical(expected)
    except (SyntaxError, ValueError, TypeError, subprocess.TimeoutExpired):
        return False
