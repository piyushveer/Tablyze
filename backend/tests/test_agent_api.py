import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402


class AgentApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        main.dataset_store.set_dataset(
            pd.DataFrame({"age": [20, None, 40]}),
            "people.csv",
        )

    def test_investigation_accepts_empty_history_and_preserves_response_contract(self):
        payload = {
            "question": "How many rows are in the dataset?",
            "answer": "There are three rows.",
            "evidence": [],
            "tools_used": [],
            "investigation": [],
        }
        with patch("main.investigate", return_value=payload) as investigate:
            response = self.client.post(
                "/api/agent/investigate",
                json={"question": "How many rows are in the dataset?"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], payload["answer"])
        self.assertEqual(
            investigate.call_args.kwargs["conversation_history"],
            [],
        )

    def test_investigation_passes_previous_exchanges_to_the_agent(self):
        history = [
            {"role": "user", "content": "Which column has missing values?"},
            {"role": "assistant", "content": "The age column has one missing value."},
            {"role": "user", "content": "What is that column's data type?"},
            {"role": "assistant", "content": "It is numeric."},
        ]
        payload = {
            "question": "How does that affect the analysis?",
            "answer": "Missing values can affect calculations.",
            "evidence": [],
            "tools_used": ["get_missing_values"],
            "investigation": [],
        }
        with patch("main.investigate", return_value=payload) as investigate:
            response = self.client.post(
                "/api/agent/investigate",
                json={
                    "question": payload["question"],
                    "conversation_history": history,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            investigate.call_args.kwargs["conversation_history"],
            history,
        )
        self.assertEqual(response.json()["tools_used"], ["get_missing_values"])

    def test_missing_dataset_is_reported_without_calling_agent(self):
        with patch.object(main.dataset_store, "get_dataset", return_value=None):
            with patch("main.investigate") as investigate:
                response = self.client.post(
                    "/api/agent/investigate",
                    json={"question": "Summarize this dataset."},
                )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "no_dataset")
        investigate.assert_not_called()

    def test_llm_rate_limit_returns_retryable_status_and_message(self):
        from agent.agent import AgentError

        with patch(
            "main.investigate",
            side_effect=AgentError(
                "The language model provider's rate limit has been reached. "
                "Please wait briefly and try again.",
                code="llm_rate_limited",
            ),
        ):
            response = self.client.post(
                "/api/agent/investigate",
                json={"question": "Summarize this dataset."},
            )

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["code"], "llm_rate_limited")

    def test_invalid_or_oversized_conversation_history_is_rejected(self):
        invalid_histories = [
            [
                {"role": "assistant", "content": "History must start with a user."},
                {"role": "user", "content": "This role is out of order."},
            ],
            [
                {"role": "user", "content": "x" * 4_000},
                {"role": "assistant", "content": "y" * 4_000},
                {"role": "user", "content": "z" * 4_000},
                {"role": "assistant", "content": "too much"},
            ],
            [
                {"role": role, "content": "message"}
                for _ in range(11)
                for role in ("user", "assistant")
            ],
            [{"role": "user", "content": "missing assistant reply"}],
        ]

        for history in invalid_histories:
            with self.subTest(history_length=len(history)):
                response = self.client.post(
                    "/api/agent/investigate",
                    json={
                        "question": "Ask a follow-up.",
                        "conversation_history": history,
                    },
                )
                self.assertIn(response.status_code, {400, 422})
                if response.status_code == 400:
                    self.assertEqual(
                        response.json()["code"],
                        "invalid_conversation_history",
                    )


if __name__ == "__main__":
    unittest.main()
