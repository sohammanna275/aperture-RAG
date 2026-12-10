import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import joblib

from router import choose_route


def main():
    parser = argparse.ArgumentParser(
        description="Compare the learned and rule-based routers."
    )
    parser.add_argument("results", type=Path, help="Reviewed JSONL results file.")
    parser.add_argument("--cases", type=Path, default=Path("routing_final.json"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("learning_data/router_expanded.joblib"),
    )
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    artifact = joblib.load(args.model)
    model = artifact["model"]
    actions = artifact["actions"]

    records = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_key = {(row["case"]["id"], row["route"]): row for row in records}
    expected = {
        (case["id"], action)
        for case in cases
        for action in actions
    }
    if len(records) != len(expected) or set(by_key) != expected:
        parser.error("Expected one saved answer per question and route.")

    scores = {"learned": [], "rules": []}

    for case in cases:
        case_id = case["id"]
        question = case["question"]
        predicted_rewards = model.predict([question])[0]
        learned_route = actions[predicted_rewards.argmax()]
        rule_route = choose_route(question)["route"]

        picks = {
            "learned": by_key[case_id, learned_route],
            "rules": by_key[case_id, rule_route],
        }

        if any(row["case"]["question"] != question for row in picks.values()):
            parser.error(f"Saved question text differs for {case_id}.")

        if any(
            row["status"] != "ok" or row["answer_correct"] not in (0, 1)
            for row in picks.values()
        ):
            print(f"{case_id} | unscored: a chosen answer failed or has no grade")
            continue

        details = []
        for name, row in picks.items():
            route = row["route"]
            correct = row["answer_correct"]
            seconds = row["elapsed_seconds"]
            reward = round(correct - 0.2 * min(seconds / 10, 1), 4)
            scores[name].append((route, correct, seconds, reward))
            details.append(f"{name}={route} grade={correct} reward={reward:.3f}")

        print(f"{case_id} | " + " | ".join(details))

    print(f"\nQuestions scored for both routers: {len(scores['learned'])}/{len(cases)}")
    for name, rows in scores.items():
        if rows:
            route_counts = Counter(route for route, _, _, _ in rows)
            print(
                f"{name}: {sum(correct for _, correct, _, _ in rows)}/{len(rows)} correct, "
                f"mean time={mean(seconds for _, _, seconds, _ in rows):.2f} s, "
                f"mean reward={mean(reward for _, _, _, reward in rows):.3f}, "
                f"routes={dict(route_counts)}"
            )


if __name__ == "__main__":
    main()