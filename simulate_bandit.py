import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from router import choose_route


ACTIONS = ("direct", "standard", "deep")
DATA_PATH = Path("learning_data/routing_train_combined.csv")
EPSILON = 0.20
PASSES = 10
SEED = 42


def main():
    questions = {}
    outcomes = defaultdict(dict)

    with DATA_PATH.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            case_id = row["case_id"]
            action = row["action"]
            question = questions.setdefault(case_id, row["question"])
            if question != row["question"] or action in outcomes[case_id]:
                raise ValueError(f"Inconsistent or duplicate row: {case_id} / {action}")
            outcomes[case_id][action] = float(row["reward"])

    if not questions or any(set(outcomes[case_id]) != set(ACTIONS) for case_id in questions):
        raise ValueError("Expected one saved reward per question and route.")

    rng = random.Random(SEED)
    counts = Counter()
    estimates = defaultdict(float)

    print(f"Loaded {len(questions)} questions and {len(questions) * len(ACTIONS)} outcomes.")

    for pass_number in range(1, PASSES + 1):
        case_ids = list(questions)
        rng.shuffle(case_ids)
        rewards = []
        picks = Counter()

        for case_id in case_ids:
            context = choose_route(questions[case_id])["route"]
            untried = [action for action in ACTIONS if counts[context, action] == 0]

            if untried:
                action = rng.choice(untried)
            elif rng.random() < EPSILON:
                action = rng.choice(ACTIONS)
            else:
                action = max(ACTIONS, key=lambda option: estimates[context, option])

            reward = outcomes[case_id][action]
            key = (context, action)
            counts[key] += 1
            estimates[key] += (reward - estimates[key]) / counts[key]

            rewards.append(reward)
            picks[action] += 1

        route_counts = ", ".join(f"{action}={picks[action]}" for action in ACTIONS)
        print(f"Pass {pass_number:2}: mean reward={mean(rewards):.3f} | {route_counts}")

    print("\nEstimated rewards after training:")
    for context in ACTIONS:
        print(f"Rules suggested {context}:")
        for action in ACTIONS:
            key = (context, action)
            if counts[key]:
                print(f"  {action:8} {estimates[key]:+.3f} from {counts[key]} picks")
            else:
                print(f"  {action:8} untried")

    policy = {}
    for context in ACTIONS:
        tried = [action for action in ACTIONS if counts[context, action] > 0]
        policy[context] = max(
            tried,
            key=lambda action: estimates[context, action],
            default=context,
        )

    output_path = DATA_PATH.parent / "bandit_policy.json"
    output_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved the policy with exploration off to {output_path}")


if __name__ == "__main__":
    main()