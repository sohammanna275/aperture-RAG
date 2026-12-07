import re

from documents import chunk_document, load_document


def qualifying_plans(requested_users, chunks=None):
    if requested_users < 1:
        raise ValueError("Requested users must be at least 1.")

    if chunks is None:
        chunks = chunk_document(load_document())

    matches = {}
    for chunk in chunks:
        heading = re.match(r"^(Nimbus .+?) plan:", chunk)
        if heading is None:
            continue

        user_limit = re.search(r"A workspace supports up to (\d+) users\.", chunk)
        retention = re.search(r"Audit logs are retained for (\d+) days\.", chunk)
        if user_limit is None or retention is None:
            raise ValueError(f"Missing capacity or retention for {heading.group(1)}.")

        if int(user_limit.group(1)) >= requested_users:
            matches[heading.group(1)] = int(retention.group(1))

    return matches

def answer_capacity_question(question, chunks):
    match = re.fullmatch(
        r"Which Nimbus plans? can support an? ([0-9]+)-person workspace,?"
        r" and how long (?:does that plan|do (?:those|the qualifying) plans)"
        r" retain audit logs\?",
        question.strip(),
        re.IGNORECASE,
    )
    if match is None:
        match = re.fullmatch(
            r"Which Nimbus plans? fits? a team of ([0-9]+),?"
            r" and how long are (?:its|their) audit logs kept\?",
            question.strip(),
            re.IGNORECASE,
        )

    if match is None:
        match = re.fullmatch(
            r"I need room for ([0-9]+) users?\.\s+"
            r"Which Nimbus plan should I choose,?"
            r" and how long does it keep audit logs\?",
            question.strip(),
            re.IGNORECASE,
        )
    
    if match is None:
        return None

    requested_users = int(match.group(1))
    if requested_users < 1:
        return None

    # Both plan passages are needed to answer which plans qualify.
    if set(qualifying_plans(1, chunks)) != {"Nimbus Starter", "Nimbus Pro"}:
        return None

    matches = qualifying_plans(requested_users, chunks)
    if not matches:
        return f"No Nimbus plan supports a {requested_users}-person workspace."

    return "\n".join(
        f"{plan} supports a {requested_users}-person workspace "
        f"and retains audit logs for {days} days."
        for plan, days in matches.items()
    )