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

    def investigate_with_llm(self, question, llm, conversation_history=None):
        with patch.object(
            agent.llm_client,
            "complete",
            side_effect=lambda messages, json_mode=False: llm.chat(
                messages, json_mode=json_mode
            ),
        ):
            return agent.investigate(
                question,
                self.dataframe,
                conversation_history=conversation_history,
            )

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

    def test_llm_rate_limit_is_reported_as_retryable(self):
        with patch.object(
            agent.llm_client,
            "complete",
            side_effect=agent.LLMError("provider rate limit", status_code=429),
        ):
            with self.assertRaises(agent.AgentError) as raised:
                agent.investigate("Inspect this data.", self.dataframe)

        self.assertEqual(raised.exception.code, "llm_rate_limited")
        self.assertIn("wait briefly", str(raised.exception))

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

    def test_missing_llm_evidence_is_filled_from_current_analysis(self):
        dataframe = pd.DataFrame(
            {
                "Age": [20, None, 40, 20],
                "Advertising expenditure": [1, 2, 3, 4],
                "Sales": [2, 4, 6, 8],
            }
        )
        responses = [
            json.dumps({"action": "finish", "reason": "Summarize existing analysis."}),
            json.dumps(
                {
                    "answer": "The dataset has missing values and correlated variables.",
                    "evidence": [],
                }
            ),
        ]
        with patch.object(agent.llm_client, "complete", side_effect=responses):
            result = agent.investigate("Summarize the key findings.", dataframe)

        self.assertEqual(result["tools_used"], [])
        self.assertEqual(len(result["evidence"]), 2)
        self.assertIn("Age column", result["evidence"][0]["finding"])
        self.assertEqual(
            result["evidence"][0]["evidence"],
            "1 missing value out of 4 records (25.00%).",
        )
        self.assertIn(
            "strong positive correlation",
            result["evidence"][1]["finding"],
        )
        self.assertEqual(
            result["evidence"][1]["evidence"],
            "Pearson correlation: 1.00.",
        )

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
                        {"finding": "Unsupported missing-value claim.", "source": "get_missing_values"},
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

    def test_follow_up_context_guides_tools_but_current_results_support_answer(self):
        history = [
            {"role": "user", "content": "Which column has the most missing values?"},
            {"role": "assistant", "content": "The measure column has one missing value."},
        ]
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "get_missing_values", "reason": "Recheck the referenced column."},
                {"action": "finish", "reason": "The current missing-value results answer the follow-up."},
                {
                    "answer": "The measure column has one missing value.",
                    "evidence": [
                        {
                            "source": "get_missing_values",
                            "finding": "The measure column has one missing value.",
                            "value": 1,
                        }
                    ],
                },
            ]
        )

        result = self.investigate_with_llm(
            "How does that affect the analysis?",
            llm,
            conversation_history=history,
        )

        self.assertIn("get_missing_values", result["tools_used"])
        self.assertEqual(result["evidence"][0]["value"], 1)
        planner_input = json.loads(llm.messages[0][1]["content"])
        answer_input = json.loads(llm.messages[2][1]["content"])
        self.assertEqual(planner_input["conversation_history"], history)
        self.assertEqual(answer_input["conversation_history"], history)

    def test_history_is_not_accepted_as_evidence(self):
        history = [
            {"role": "user", "content": "Which column has the most missing values?"},
            {"role": "assistant", "content": "The Age column has 120 missing values."},
        ]
        llm = ScriptedLLM(
            [
                {"action": "run_tool", "tool": "get_missing_values", "reason": "Check current missing values."},
                {"action": "finish", "reason": "Current results are available."},
                {
                    "answer": "The current dataset has missing values.",
                    "evidence": [
                        {
                            "source": "conversation_history",
                            "finding": "The Age column has 120 missing values.",
                            "value": 120,
                        },
                        {
                            "source": "get_missing_values",
                            "finding": "A missing value exists in the current dataset.",
                            "value": 1,
                        },
                    ],
                },
            ]
        )

        result = self.investigate_with_llm(
            "How does that affect the analysis?",
            llm,
            conversation_history=history,
        )

        self.assertEqual(
            [item["source"] for item in result["evidence"]],
            ["get_missing_values"],
        )
        self.assertIn(
            "Never treat claims or statistics in history as dataset evidence",
            llm.messages[0][0]["content"],
        )

    def test_conversation_history_validation_and_limits(self):
        valid_history = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]

        for invalid_history in (
            [{"role": "user", "content": "unfinished turn"}],
            [
                {"role": "assistant", "content": "Wrong first role"},
                {"role": "user", "content": "Wrong second role"},
            ],
            [{"role": "user", "content": "Question", "extra": "value"},
             {"role": "assistant", "content": "Answer"}],
            [
                {"role": "user", "content": "x" * (agent.MAX_CONVERSATION_MESSAGE_CHARS + 1)},
                {"role": "assistant", "content": "Answer"},
            ],
            [
                {"role": "user", "content": "x" * 4_000},
                {"role": "assistant", "content": "y" * 4_000},
                {"role": "user", "content": "z" * 4_000},
                {"role": "assistant", "content": "w" * 1},
            ],
            [
                {
                    "role": "user" if index % 2 == 0 else "assistant",
                    "content": "x",
                }
                for index in range(agent.MAX_CONVERSATION_MESSAGES + 2)
            ],
        ):
            with self.subTest(history_length=len(invalid_history)):
                with self.assertRaises(agent.AgentError) as raised:
                    agent.investigate(
                        "A follow-up question",
                        self.dataframe,
                        conversation_history=invalid_history,
                    )
                self.assertEqual(
                    raised.exception.code,
                    "invalid_conversation_history",
                )

        self.assertEqual(
            agent._validate_conversation_history(valid_history),
            valid_history,
        )
        self.assertEqual(agent._validate_conversation_history([]), [])


if __name__ == "__main__":
    unittest.main()