"""Tests for reward computation utilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.reward import (
    compute_rule_reward,
    extract_boxed_answer,
    extract_gsm8k_answer,
)


class TestExtractBoxedAnswer:
    def test_simple_number(self) -> None:
        assert extract_boxed_answer(r"The answer is \boxed{42}.") == "42"

    def test_letter_choice(self) -> None:
        assert extract_boxed_answer(r"\boxed{B}") == "B"

    def test_expression(self) -> None:
        assert extract_boxed_answer(r"\boxed{2x + 3}") == "2x + 3"

    def test_no_boxed(self) -> None:
        assert extract_boxed_answer("No boxed answer here.") is None

    def test_with_think_tags(self) -> None:
        response = (
            "<think>Let me think about this...</think> "
            r"The final answer is \boxed{90}."
        )
        assert extract_boxed_answer(response) == "90"


class TestExtractGsm8kAnswer:
    def test_simple(self) -> None:
        assert extract_gsm8k_answer("The answer is #### 42") == "42"

    def test_negative(self) -> None:
        assert extract_gsm8k_answer("#### -15") == "-15"

    def test_decimal(self) -> None:
        assert extract_gsm8k_answer("#### 3.14") == "3.14"

    def test_comma_separated(self) -> None:
        assert extract_gsm8k_answer("#### 1,234") == "1234"

    def test_no_marker(self) -> None:
        assert extract_gsm8k_answer("The answer is 42.") is None


class TestComputeRuleReward:
    def test_correct_boxed(self) -> None:
        reward = compute_rule_reward(
            response=r"<think>...</think> \boxed{42}",
            ground_truth="42",
            extraction_fn="boxed",
        )
        assert reward == 1.0

    def test_incorrect_boxed(self) -> None:
        reward = compute_rule_reward(
            response=r"\boxed{43}",
            ground_truth="42",
            extraction_fn="boxed",
        )
        assert reward == 0.0

    def test_no_answer(self) -> None:
        reward = compute_rule_reward(
            response="I don't know the answer.",
            ground_truth="42",
            extraction_fn="boxed",
        )
        assert reward == 0.0

    def test_correct_gsm8k(self) -> None:
        reward = compute_rule_reward(
            response="#### 100",
            ground_truth="100",
            extraction_fn="gsm8k",
        )
        assert reward == 1.0

    def test_case_insensitive(self) -> None:
        reward = compute_rule_reward(
            response=r"\boxed{B}",
            ground_truth="b",
            extraction_fn="boxed",
        )
        assert reward == 1.0
