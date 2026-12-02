"""
Tests for agent tools — calculator and cross-check retrieval.

All tests are pure logic / mock-based, no GPU or vector store required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agents.tools.calculator import calculator_tool
from agents.tools.cross_check import cross_check_tool

# ── Calculator Tool Tests ───────────────────────────────────────────────────

class TestCalculatorTool:
    def test_basic_addition(self):
        result = calculator_tool.invoke("2 + 3")
        assert result == "5"

    def test_subtraction_with_decimals(self):
        result = calculator_tool.invoke("2400.50 - 1900")
        assert result == "500.5"

    def test_percentage_calculation(self):
        result = calculator_tool.invoke("(2400 - 1900) / 1900 * 100")
        # ~26.315789...
        assert float(result) == pytest.approx(26.315789, rel=1e-3)

    def test_handles_currency_symbols(self):
        result = calculator_tool.invoke("$2,400 - $1,900")
        assert result == "500"

    def test_negative_result(self):
        result = calculator_tool.invoke("100 - 250")
        assert result == "-150"

    def test_division(self):
        result = calculator_tool.invoke("1000 / 4")
        assert result == "250"

    def test_empty_expression_returns_error(self):
        result = calculator_tool.invoke("")
        assert "Error" in result

    def test_invalid_expression_returns_error(self):
        result = calculator_tool.invoke("hello world")
        assert "Error" in result

    def test_blocks_code_injection(self):
        result = calculator_tool.invoke("import os; os.system('rm -rf /')")
        assert "Error" in result or "disallowed" in result.lower()

    def test_blocks_eval_injection(self):
        result = calculator_tool.invoke("eval('print(1)')")
        assert "Error" in result or "disallowed" in result.lower()

    def test_blocks_dunder_access(self):
        result = calculator_tool.invoke("__import__('os')")
        assert "Error" in result or "disallowed" in result.lower()


class TestCalculatorSafety:
    @pytest.mark.parametrize(
        "expression", ["print(7)", "len('abc')", "().__class__", "9**9**9", "1/0", "(-8)**0.5"]
    )
    def test_rejects_non_arithmetic_and_runs_nothing(self, expression, capsys):
        assert calculator_tool.invoke(expression).startswith("Error")
        assert capsys.readouterr().out == ""


# ── Cross-Check Tool Tests ──────────────────────────────────────────────────

class TestCrossCheckTool:
    def test_finds_supporting_evidence(self):
        mock_doc = MagicMock()
        mock_doc.page_content = "Total revenue was $2.4 billion in fiscal year 2023."
        mock_vectordb = MagicMock()
        mock_vectordb.similarity_search.return_value = [mock_doc]

        with patch("agents.tools.cross_check.resources") as mock_res:
            mock_res.get.return_value = mock_vectordb
            result = cross_check_tool.invoke("Revenue was $2.4 billion")

        assert "Found 1 relevant excerpt" in result
        assert "2.4 billion" in result

    def test_reports_no_evidence(self):
        mock_vectordb = MagicMock()
        mock_vectordb.similarity_search.return_value = []

        with patch("agents.tools.cross_check.resources") as mock_res:
            mock_res.get.return_value = mock_vectordb
            result = cross_check_tool.invoke("Company moved to Mars")

        assert "No supporting evidence" in result

    def test_handles_missing_vectordb(self):
        with patch("agents.tools.cross_check.resources") as mock_res:
            mock_res.get.return_value = None
            result = cross_check_tool.invoke("test claim")

        assert "Error" in result
        assert "not available" in result

    def test_handles_retrieval_error(self):
        mock_vectordb = MagicMock()
        mock_vectordb.similarity_search.side_effect = RuntimeError("connection lost")

        with patch("agents.tools.cross_check.resources") as mock_res:
            mock_res.get.return_value = mock_vectordb
            result = cross_check_tool.invoke("test claim")

        assert "Error" in result

    def test_multiple_results(self):
        mock_doc1 = MagicMock()
        mock_doc1.page_content = "Revenue grew 12% year over year."
        mock_doc2 = MagicMock()
        mock_doc2.page_content = "Net income was $500 million."
        mock_vectordb = MagicMock()
        mock_vectordb.similarity_search.return_value = [mock_doc1, mock_doc2]

        with patch("agents.tools.cross_check.resources") as mock_res:
            mock_res.get.return_value = mock_vectordb
            result = cross_check_tool.invoke("Financial performance")

        assert "Found 2 relevant excerpt" in result


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
