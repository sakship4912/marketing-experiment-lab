"""Ask the agent every test question and score it: python -m evals.run (needs GOOGLE_API_KEY)."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from lab.agent import REFUSAL, UNVERIFIED, ask, build, gemini, numbers

HERE = Path(__file__).resolve().parent
PASS_MARK = 0.8


def contains_number(answer: str, expected: float) -> bool:
    """Accepts any rounding, and a share written as a percentage or a decimal."""
    return any(
        value and abs(abs(value) - target) <= max(0.5 * 10**-places, 0.005 * target)
        for value, places in numbers(answer)
        for target in (expected, expected / 100)
    )


def score(case: dict, answer: str, used: list[str]) -> dict:
    if case.get("refuse"):
        return {"refused": answer.strip() == REFUSAL}
    checks = {
        "right_tool": bool(set(used) & set(np.atleast_1d(case["tool"]))),
        "right_numbers": all(contains_number(answer, n) for n in case["numbers"]),
        "verified": answer != UNVERIFIED,
    }
    if "must_say" in case:
        checks["wording"] = any(word.lower() in answer.lower() for word in case["must_say"])
    return checks


def main(pause: float = 15) -> int:
    app, rows = build(gemini()), []
    for case in json.loads((HERE / "questions.json").read_text()):
        try:
            answer, used = ask(app, case["question"])
            checks = score(case, answer, used)
        except Exception as error:  # noqa: BLE001 - one failed call should not hide the other results
            answer, used, checks = f"ERROR: {error}", [], {"answered": False}
        rows.append({"question": case["question"], "answer": answer, "tools": used, "checks": checks})
        print("PASS" if all(checks.values()) else "FAIL", case["question"], checks, sep=" | ")
        print("    ", used, answer, flush=True)
        time.sleep(pause)  # the free tier allows only a few calls a minute
    passed = sum(all(r["checks"].values()) for r in rows)
    print(f"{passed}/{len(rows)} passed")
    out = HERE.parent / "results" / "agent_eval.json"
    out.write_text(json.dumps({"passed": passed, "total": len(rows), "rows": rows}, indent=2) + "\n")
    return 0 if passed / len(rows) >= PASS_MARK else 1


if __name__ == "__main__":
    sys.exit(main())
