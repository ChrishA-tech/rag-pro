import io
import urllib.error
import urllib.request

import pytest

from evaluation.cranfield import fetch, paired_interval, parse
from rag_pro.query import expand_query

XML = {
    "cran.all.1400.xml": "<doc><docno>1</docno><title>wing\nlift</title><text>a wing .</text></doc>"
    "<doc><docno>2</docno><title>empty</title><text></text></doc>",
    "cran.qry.xml": "<top><num> 1</num><title>first</title></top>"
    "<top><num> 4</num><title>second</title></top>",
    "cranqrel.trec.txt": "1 0 1 1\n2 0 1 0\n2 0 5 1\n",
}


def test_parse_numbers_queries_by_position_and_skips_empty_documents():
    docs, queries, relevant = parse(XML)
    assert [d.id for d in docs] == ["1"] and docs[0].text.startswith("# wing lift")
    assert queries == {1: "first", 2: "second"}
    assert relevant == {1: {"1"}, 2: {"5"}}


def test_interval_covers_zero_only_when_there_is_no_clear_difference():
    low, high = paired_interval([0.5] * 20, [0.2] * 20)
    assert low > 0
    low, high = paired_interval([0.0, 1.0] * 10, [1.0, 0.0] * 10)
    assert low < 0 < high


def test_query_expansion_survives_a_provider_failure(caplog):
    class Down:
        def complete(self, system, user):
            raise ConnectionError

    assert expand_query("why do wings stall", Down())[0] == "why do wings stall"
    assert "query expansion failed" in caplog.text


@pytest.mark.parametrize(("code", "calls"), [(503, 3), (404, 1)])
def test_fetch_retries_only_temporary_errors(monkeypatch, code, calls):
    seen, pauses = [], []

    def fake(url, timeout):
        seen.append(url)
        if len(seen) < 3:
            raise urllib.error.HTTPError(url, code, "", None, None)
        return io.BytesIO(b"data")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    if code == 503:
        assert fetch("https://example.test", pause=pauses.append) == b"data"
        assert pauses == [1, 2]
    else:
        with pytest.raises(urllib.error.HTTPError):
            fetch("https://example.test", pause=pauses.append)
    assert len(seen) == calls
