"""Trace CLI reads compact run receipts and releases Windows SQLite handles."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from early_agi.core.cold_sink import ColdSink, SinkScope
from early_agi.gauge.cli import main


def populate(path):
    with ColdSink(path) as sink:
        sink.put("checkpoint", {"tokens": 7, "files": {"secret": "x" * 10000}}, scope=SinkScope(run_id="old"))
        sink.put("checkpoint", {"tokens": 11}, scope=SinkScope(run_id="new"))
        sink.put(
            "gate",
            {"tokens": 3, "rollback": True, "directive": "RECALL_SINK", "gates": {"syntax_valid": "pass"}},
            scope=SinkScope(run_id="new"),
        )


def test_human_latest_and_json_close_handles(capsys):
    # TemporaryDirectory deletion fails on Windows if even one handle leaks.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sink.sqlite3"
        populate(path)
        assert main(["trace", "--sink", str(path)]) == 0
        text = capsys.readouterr().out
        assert "Run: new" in text and "RECALL_SINK" in text
        assert "tokens=14 rollbacks=1" in text
        assert text.index("checkpoint") < text.index("gate ")
        assert main(["trace", "latest", "--sink", str(path), "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["run_id"] == "new"
        assert data["totals"] == {"tokens": 14, "rollbacks": 1}
        assert main(["trace", "old", "--sink", str(path), "--json", "--limit", "1"]) == 0
        assert "secret" not in capsys.readouterr().out
        assert main(["trace", "missing", "--sink", str(path)]) == 1
        assert "run not found" in capsys.readouterr().err
        assert main(["trace", "--sink", str(path), "--limit", "0"]) == 1
        capsys.readouterr()
    assert not Path(tmp).exists()


def test_missing_sink_and_empty_sink(tmp_path, capsys):
    path = tmp_path / "missing.sqlite3"
    assert main(["trace", "--sink", str(path)]) == 1
    assert not path.exists()
    with ColdSink(path):
        pass
    assert main(["trace", "latest", "--sink", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["events"] == []
