import json
import unittest
from unittest import result
from unittest.mock import patch

import pipelines
from capacity import qualifying_plans
from config import PROJECT_DIR
from documents import chunk_document, load_document


class CapacityTests(unittest.TestCase):
    def test_qualifying_plans_at_capacity_boundaries(self):
        expected_by_size = {
            3: {"Nimbus Starter": 7, "Nimbus Pro": 30},
            10: {"Nimbus Pro": 30},
            21: {},
        }

        for requested_users, expected in expected_by_size.items():
            with self.subTest(requested_users=requested_users):
                self.assertEqual(qualifying_plans(requested_users), expected)

    def test_standard_answers_policy_06_without_generation(self):
        cases = json.loads(
            (PROJECT_DIR / "evaluation_cases.json").read_text(encoding="utf-8")
        )
        question = next(
            case["question"] for case in cases if case["id"] == "policy_06"
        )

        document_chunks = chunk_document(load_document())
        retrieved_chunks = [
            {"chunk_id": chunk_id, "text": document_chunks[chunk_id - 1]}
            for chunk_id in (3, 2)
        ]

        questions = {
            "original": question,
            "team-size paraphrase": (
                "Which Nimbus plan fits a team of 10, "
                "and how long are its audit logs kept?"
            ),
            "capacity first": (
                "I need room for 10 users. Which Nimbus plan should I choose, "
                "and how long does it keep audit logs?"
            ),
        }

        with (
            patch.object(pipelines, "generate_embeddings", return_value=[[0.1] * 384]),
            patch.object(pipelines, "search_chunks", return_value=retrieved_chunks),
            patch.object(pipelines, "generate_answer") as generate_answer,
        ):
            for wording, text in questions.items():
                with self.subTest(wording=wording):
                    result = pipelines.run_standard_rag(text)
                    self.assertEqual(result["answer_source"], "python_capacity")
                    
                    self.assertEqual(result["pipeline"], "standard")
                    self.assertEqual(result["retrieved_chunks"], retrieved_chunks)
                    self.assertEqual(
                        result["answer"],
                        "Nimbus Pro supports a 10-person workspace "
                        "and retains audit logs for 30 days.",
                    )
                    self.assertEqual(result["input_tokens"], 0)
                    self.assertEqual(result["output_tokens"], 0)

        generate_answer.assert_not_called()
        self.assertEqual(result["pipeline"], "standard")
        self.assertEqual(result["retrieved_chunks"], retrieved_chunks)
        self.assertEqual(
            result["answer"],
            "Nimbus Pro supports a 10-person workspace and retains audit logs for 30 days.",
        )
        self.assertEqual(result["input_tokens"], 0)
        self.assertEqual(result["output_tokens"], 0)