from typing import cast
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from src.graph.state_graph import AgentState, app

golden_set = [
    {
        "input": "How many rushing yards did Lamar Jackson have in Week 1 of 2024?",
        "expected_output": "Lamar Jackson had 122 rushing yards in Week 1.",
    },
    {
        "input": "What are the concerns about Caleb Williams' pocket presence?",
        "expected_output": "He tends to hold the ball too long, leading to unnecessary sacks.",
    },
]


def run_nfl_eval():
    test_cases = []

    for item in golden_set:
        initial_response = cast(AgentState, {"question": item["input"], "messages": []})
        response = app.invoke(initial_response)

        test_case = LLMTestCase(
            input=item["input"],
            actual_output=response["final_answer"],
            expected_output=item["expected_output"],
            retrieval_context=[response.get("context_docs", "N/A")],
        )
        test_cases.append(test_case)

    faithfulness = FaithfulnessMetric(threshold=0.7)
    relevancy = AnswerRelevancyMetric(threshold=0.7)

    evaluate(test_cases, metrics=[faithfulness, relevancy])


if __name__ == "__main__":
    run_nfl_eval()
