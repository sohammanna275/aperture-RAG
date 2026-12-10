import argparse
import csv
from pathlib import Path
from statistics import mean

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from router import choose_route


ACTIONS = ("direct", "standard", "deep")
DATA_PATH = Path("learning_data/routing_pilot.csv")
MODEL_PATH = Path("learning_data/router_pilot.joblib")


def main():
    parser = argparse.ArgumentParser(description="Train an Aperture routing model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    cases = {}
    with args.data.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            case = cases.setdefault(
                row["case_id"],
                {"question": row["question"], "rewards": {}},
            )
            case["rewards"][row["action"]] = float(row["reward"])

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        Ridge(alpha=1.0, solver="lsqr"),
    )

    learned_rewards = []
    rule_rewards = []

    for held_out_id, held_out in cases.items():
        training_cases = [
            case for case_id, case in cases.items()
            if case_id != held_out_id
        ]
        model.fit(
            [case["question"] for case in training_cases],
            [[case["rewards"][action] for action in ACTIONS]
             for case in training_cases],
        )

        question = held_out["question"]
        predicted_scores = model.predict([question])[0]
        learned_route = ACTIONS[predicted_scores.argmax()]
        rule_route = choose_route(question)["route"]

        observed = held_out["rewards"]
        learned_rewards.append(observed[learned_route])
        rule_rewards.append(observed[rule_route])

        print(
            f"{held_out_id} | learned: {learned_route} "
            f"({observed[learned_route]:.3f}) | rules: {rule_route} "
            f"({observed[rule_route]:.3f}) | best recorded: "
            f"{max(observed.values()):.3f}"
        )

    print(f"\nMean reward, learned: {mean(learned_rewards):.3f}")
    print(f"Mean reward, rules:   {mean(rule_rewards):.3f}")

    model.fit(
        [case["question"] for case in cases.values()],
        [[case["rewards"][action] for action in ACTIONS]
         for case in cases.values()],
    )
    joblib.dump({"model": model, "actions": ACTIONS}, args.model)
    print(f"Saved model to {args.model}")


if __name__ == "__main__":
    main()