"""Streaming CLI output on real parser results without a remote OCR service."""

import json
import sys
from unittest.mock import patch

import pytest

from glmocr import cli
from glmocr.parser_result.pipeline_result import PipelineResult


def run_cli(monkeypatch, tmp_path, results, *args):
    monkeypatch.setattr(sys, "argv", ["glmocr", "parse", str(tmp_path), *args])
    with patch.object(cli, "GlmOcr") as parser:
        parser.return_value.__enter__.return_value.parse.return_value = results
        cli.main()


def test_jsonl_streams_each_completed_unit(monkeypatch, tmp_path, capsys):
    first = tmp_path / "first.png"
    second = tmp_path / "second.pdf"
    first.touch()
    second.touch()
    pages = [[{"content": "第一页"}], [{"content": "line 1\nline 2"}]]
    result = PipelineResult(pages, "# 标题\n\nTest", [str(second)])
    result._usage = {"total_tokens": 20}

    def completed():
        yield result
        # A downstream reader can consume this PDF before the next result.
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0]) == result.to_dict()
        yield PipelineResult([], "", [str(first)])

    run_cli(monkeypatch, tmp_path, completed(), "--jsonl", "--no-save")
    assert json.loads(capsys.readouterr().out)["original_images"] == [str(first)]


def test_jsonl_exposes_errors_and_continues(monkeypatch, tmp_path, capsys):
    image = tmp_path / "scan.png"
    image.touch()
    bad = PipelineResult([], "", [str(image)])
    bad._error = "request failed\ntry again"
    good = PipelineResult([[{"content": "ok"}]], "ok", [str(image)])
    with patch.object(PipelineResult, "save", autospec=True) as save:
        with pytest.raises(SystemExit) as exit_info:
            run_cli(monkeypatch, tmp_path, [bad, good], "--jsonl", "--json-only")
        save.assert_called_once()
        assert save.call_args.args[0] is good
    assert exit_info.value.code == 1
    failed, succeeded = map(json.loads, capsys.readouterr().out.splitlines())
    assert failed["error"] == bad._error
    assert succeeded["json_result"] == good.json_result
    assert "markdown_result" not in succeeded


def test_jsonl_and_pretty_output_are_exclusive(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, tmp_path, [], "--stdout", "--jsonl")
    assert exit_info.value.code == 2


def test_stdout_keeps_pretty_output(monkeypatch, tmp_path, capsys):
    image = tmp_path / "scan.png"
    image.touch()
    result = PipelineResult([[{"content": "ok"}]], "# Heading", [str(image)])
    run_cli(monkeypatch, tmp_path, [result], "--stdout", "--no-save")
    output = capsys.readouterr().out
    assert "=== scan - JSON Result ===" in output
    assert "=== scan - Markdown Result ===" in output
    assert "# Heading" in output
