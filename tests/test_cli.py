import json
import sys

import pytest

from rag_pro import cli


def call(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["rag-pro", *map(str, args)])
    cli.main()


def test_ingest_twice_then_query(monkeypatch, tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "cat.md").write_text("# Pets\n\nThe office cat is called Biscuit.")
    (tmp_path / "docs" / "car.md").write_text("# Cars\n\nThe company car runs on diesel.")
    for _ in range(2):  # the second run loads the index and updates it
        call(monkeypatch, "ingest", tmp_path / "docs", "--index", tmp_path / "i")
    capsys.readouterr()
    call(monkeypatch, "query", "What is the office cat called?", "--index", tmp_path / "i", "--json")
    assert "Biscuit" in json.loads(capsys.readouterr().out)["answer"]
    call(monkeypatch, "query", "What is the office cat called?", "--index", tmp_path / "i")
    assert "[1] cat :: Pets" in capsys.readouterr().out


def test_missing_index_is_a_short_error(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="rag-pro ingest"):
        call(monkeypatch, "query", "hi", "--index", tmp_path / "none")
