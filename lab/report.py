"""Run the whole analysis: python -m lab.report"""

import json
from pathlib import Path

from lab import experiment, segments, targeting
from lab.data import load

OUT = Path(__file__).resolve().parent.parent / "results" / "results.json"


def analyse() -> dict:
    df = segments.add_segments(load())
    control = df[df["email"] == "none"]
    return {
        "randomisation": experiment.check_randomisation(df),
        "campaign": experiment.campaign_results(df),
        "minimum_detectable_visit_lift": experiment.minimum_detectable_lift(control["visit"].mean(), len(control)),
        "choosing_k": segments.compare_k(df),
        "segment_stability": segments.stability(df),
        "segments": segments.profile(df).to_dict("records"),
        "segment_visit_lift": experiment.segment_results(df),
        "targeting": targeting.evaluate(df),
    }


if __name__ == "__main__":
    results = analyse()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
