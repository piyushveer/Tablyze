import json
import os
import sys
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from agent import agent
from agent.llm import LLMProvider


class ScriptedLLM(LLMProvider):
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    def chat(self, messages, *, json_mode=False):
        self.messages.append(messages)
        response = self.responses.pop(0)
        return json.dumps(response) if isinstance(response, dict) else response


class AgentInvestigationTests(unittest.TestCase):
    def setUp(self):
        self.dataframe = pd.DataFrame(
            {"measure": [1.0, None, 3.0], "group": ["a", "b", "a"]}
        )

    def investigate_with_llm(self, question, llm):
        with patch.object(
            agent.llm_client,
            "complete",
            side_effect=lambda messages, json_mode=False: llm.chat(
                messages, json_mode=json_mode
            ),
        ):
            return agent.investigate(question, self.dataframe)

    def test_one_tool_then_finish(self):
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "get_missing_values", "reason": "Inspect nulls."},
                {"action": "finish", "reason": "The result answers the question."},
                {"answer": "One missing value was found.", "evidence": []},
            ]
        )

        result = self.investigate_with_llm(
            "Which columns have missing values?", llm
        )

        self.assertEqual(result["tools_used"], ["get_missing_values"])
        self.assertEqual(len(result["investigation"]), 1)

    def test_malformed_decision_retries_once(self):
        llm = ScriptedLLM(
            [
                "not json",
                {"action": "finish", "reason": "The answer is already supported."},
                {"answer": "No tool was needed.", "evidence": []},
            ]
        )

        result = self.investigate_with_llm("Is there anything to inspect?", llm)

        self.assertEqual(result["tools_used"], [])
        self.assertIn(
            "Return valid JSON only",
            llm.messages[1][-1]["content"],
        )

    def test_next_decision_receives_prior_actual_result(self):
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "profile_dataset", "reason": "Inspect the dataset."},
                {"action": "run_tool", "tool": "get_missing_values", "reason": "Profile shows columns to inspect."},
                {"action": "finish", "reason": "Missingness was checked."},
                {"answer": "The dataset has missing values.", "evidence": []},
            ]
        )

        result = self.investigate_with_llm("What unusual patterns exist?", llm)

        self.assertEqual(result["tools_used"], ["profile_dataset", "get_missing_values"])
        second_decision_user_message = llm.messages[1][1]["content"]
        self.assertIn('"rows": 3', second_decision_user_message)
        self.assertIn("profile_dataset", second_decision_user_message)

    def test_stops_at_configured_step_limit(self):
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "profile_dataset", "reason": "Continue."},
                {"action": "run_tool", "tool": "get_missing_values", "reason": "Continue."},
                {"answer": "Evidence collected.", "evidence": []},
            ]
        )

        with patch.object(agent, "MAX_AGENT_STEPS", 2):
            result = self.investigate_with_llm("Inspect this data.", llm)

        self.assertEqual(len(result["tools_used"]), 2)
        self.assertEqual(
            [step["tool"] for step in result["investigation"]],
            ["profile_dataset", "get_missing_values"],
        )
        self.assertEqual(len(llm.messages), 3)

    def test_invalid_tool_is_not_executed(self):
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "execute_python", "reason": "Try code."},
                {"action": "run_tool", "tool": "execute_python", "reason": "Try again."},
            ]
        )

        with patch.object(agent, "run_tool") as run_tool:
            with self.assertRaises(agent.AgentError) as raised:
                self.investigate_with_llm("Inspect this data.", llm)

        run_tool.assert_not_called()
        self.assertEqual(raised.exception.code, "llm_invalid_tool")

    def test_tool_failure_is_controlled(self):
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "profile_dataset", "reason": "Profile."},
                {"action": "finish", "reason": "No other tool is needed."},
            ]
        )
        with patch.object(agent, "run_tool", side_effect=RuntimeError("private details")):
            with self.assertRaises(agent.AgentError) as raised:
                self.investigate_with_llm("Inspect this data.", llm)

        self.assertEqual(raised.exception.code, "no_successful_tools")
        self.assertNotIn("private details", str(raised.exception))

    def test_llm_failure_is_reported_as_unavailable(self):
        with patch.object(
            agent.llm_client,
            "complete",
            side_effect=agent.LLMError("provider rejected the request"),
        ):
            with self.assertRaises(agent.AgentError) as raised:
                agent.investigate("Inspect this data.", self.dataframe)

        self.assertEqual(raised.exception.code, "llm_unavailable")

    def test_malformed_decision_retries_and_completes(self):
        responses = [
            "not json",
            json.dumps(
                {
                    "action": "run_tool",
                    "tool": "profile_dataset",
                    "reason": "Profile the uploaded data.",
                }
            ),
            json.dumps({"action": "finish", "reason": "Analysis is complete."}),
            json.dumps({"answer": "The dataset is profiled.", "evidence": []}),
        ]
        with patch.object(agent.llm_client, "complete", side_effect=responses):
            result = agent.investigate("Profile this dataset.", self.dataframe)

        self.assertEqual(result["tools_used"], ["profile_dataset"])

    def test_finish_without_tool_uses_dataset_summary(self):
        responses = [
            json.dumps({"action": "finish", "reason": "Summary is sufficient."}),
            json.dumps(
                {
                    "answer": "The dataset has three rows.",
                    "evidence": [],
                }
            ),
        ]
        with patch.object(agent.llm_client, "complete", side_effect=responses):
            result = agent.investigate("How many rows are there?", self.dataframe)

        self.assertEqual(result["answer"], "The dataset has three rows.")
        self.assertEqual(result["tools_used"], [])

    def test_pdf_document_context_is_available_to_planner_and_answer(self):
        context = "The report states that revenue grew by 12%."
        responses = [
            json.dumps({"action": "finish", "reason": "The context answers the question."}),
            json.dumps(
                {
                    "answer": "Revenue grew by 12%.",
                    "evidence": [
                        {
                            "source": "document_context",
                            "finding": "Page 1: revenue grew by 12%.",
                            "value": "12%",
                        }
                    ],
                }
            ),
        ]
        with patch.object(agent.llm_client, "complete", side_effect=responses) as complete:
            result = agent.investigate(
                "What does the report say about revenue?",
                self.dataframe,
                document_context=context,
            )

        self.assertIn(context, complete.call_args_list[0].args[0][1]["content"])
        self.assertIn(context, complete.call_args_list[1].args[0][1]["content"])
        self.assertEqual(result["answer"], "Revenue grew by 12%.")
        self.assertEqual(result["evidence"][0]["source"], "document_context")

    def test_evidence_must_reference_an_executed_tool(self):
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "get_missing_values", "reason": "Check nulls."},
                {"action": "finish", "reason": "Done."},
                {
                    "answer": "A missing value was found.",
                    "evidence": [
                        {"finding": "Observed missing values.", "source": "get_missing_values", "value": 1},
                        {"finding": "Unsupported number.", "source": "get_missing_values", "value": 999},
                        {"finding": "Invented correlation.", "source": "get_correlations", "value": 0.99},
                    ],
                },
            ]
        )

        result = self.investigate_with_llm(
            "Which columns have missing values?", llm
        )

        self.assertEqual([item["source"] for item in result["evidence"]], ["get_missing_values"])


if __name__ == "__main__":
    unittest.main()