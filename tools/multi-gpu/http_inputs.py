"""Public repository workloads and synthetic prompts only. No tool execution."""

import json
import sys
from pathlib import Path

work = Path(sys.argv[1])


def req(text, n=32, **extra):
    return {
        "model": "amd-engine",
        "messages": [{"role": "user", "content": text}],
        "seed": 110,
        "max_tokens": n,
        "cache_prompt": False,
        "temperature": 0,
        "presence_penalty": 0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }


short = req((work / "doc.txt").read_text(), 64)
long = req((work / "long.txt").read_text(), 256)
decode = req(
    "List the integers 1 through 2000, separated by a comma and one space. No other words.",
    256,
)
warm = req("What is 4+7? Answer only with the number.", 4, cache_prompt=True)
follow = req("What is 4+7? Answer only with the number.", 32, cache_prompt=True)
follow["messages"] += [
    {"role": "assistant", "content": "11"},
    {"role": "user", "content": "Add two to the result."},
]
tool = req(
    'Call the echo_text tool once with the text "Köln" and tags ["a","b"].',
    128,
    stream=False,
    tools=[
        {
            "type": "function",
            "function": {
                "name": "echo_text",
                "description": "Echo a string",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["text", "tags"],
                },
            },
        }
    ],
)
cases = {
    "warm1": req("Reply with OK.", 4),
    "warm2": req((work / "copy.txt").read_text(), 4),
    "short": short,
    "long": long,
    "decode": decode,
    "sample": req(
        (work / "multilingual.txt").read_text(),
        48,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        presence_penalty=0.4,
    ),
    "budget": req(
        "What is 8*8?",
        80,
        thinking_budget_tokens=8,
        chat_template_kwargs={"enable_thinking": True},
    ),
    "stop": req("Count from 1 to 50 separated by commas.", 64, stop=["5"]),
    "tool": tool,
    "warm": warm,
    "follow": follow,
    "interrupt": {**decode, "cancel_after": 4},
    "race1": req("List 6 mountains in Europe.", 35),
    "race2": req("Name three islands in the Pacific.", 35),
    "reload": short,
}
Path("requests.json").write_text(json.dumps(cases, ensure_ascii=False))
