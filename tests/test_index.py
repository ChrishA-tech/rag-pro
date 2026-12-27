import json
import pickle

import numpy as np
import pytest

from rag_pro import RAGPipeline, Settings
from rag_pro.embeddings import make_embedder
from rag_pro.errors import EmptyIndexError, IndexFormatError
from rag_pro.schema import Document

TOPICS = [
    "cats sleep on warm printers",
    "engines burn diesel fuel",
    "bakers knead bread dough",
    "ships cross oceans",
]


def docs(n, start=0):
    return [
        Document(
            f"d{i}", f"# Note {i}\n\nRecord {i} says that {TOPICS[i % len(TOPICS)]}. Reference code ref{i}."
        )
        for i in range(start, start + n)
    ]


@pytest.fixture
def pipe():
    p = RAGPipeline()
    p.add_documents(docs(20))
    return p


def test_only_new_documents_are_embedded(pipe):
    stats = pipe.add_documents(docs(21))
    assert (stats.documents, stats.embedded, stats.unchanged, stats.refitted) == (21, 1, 20, False)
    assert pipe.retrieve("ref20")[0][0].chunk.doc_id == "d20"


def test_growth_past_the_threshold_refits(pipe):
    stats = pipe.add_documents(docs(10, start=20))
    assert stats.refitted and stats.embedded == stats.chunks == 30


def test_refitted_index_matches_a_fresh_build(pipe):
    pipe.add_documents(docs(10, start=20))
    fresh = RAGPipeline()
    fresh.add_documents(docs(30))
    a, b = (p.retrieve("diesel engines", k=5)[0] for p in (pipe, fresh))
    assert [h.chunk.id for h in a] == [h.chunk.id for h in b]


def test_changed_document_replaces_the_old_text(pipe):
    stats = pipe.add_documents([Document("d3", "# Note\n\nThe harbour master is called Quimby.")])
    assert stats.documents == 20 and stats.embedded == 1
    assert "Quimby" in pipe.query("Who is the harbour master?").answer
    assert all(h.chunk.doc_id != "d3" for h in pipe.retrieve("ref3", mode="bm25")[0])


def test_removed_document_is_not_found(pipe):
    pipe.remove_documents(["d7"])
    assert "d7" not in pipe.documents
    assert not pipe.retrieve("ref7", mode="bm25")[0]
    with pytest.raises(KeyError):
        pipe.remove_documents(["d7"])


def test_removing_everything_leaves_an_empty_index(pipe, tmp_path):
    pipe.remove_documents(list(pipe.documents))
    assert pipe.chunks == []
    with pytest.raises(EmptyIndexError):
        pipe.query("anything")
    with pytest.raises(EmptyIndexError):
        pipe.save(tmp_path / "i")


def test_failed_update_keeps_the_old_index(pipe):
    class Broken:
        corpus_dependent = False

        def embed(self, texts):
            raise RuntimeError("model unavailable")

    before = pipe._index
    object.__setattr__(before, "embedder", Broken())
    with pytest.raises(RuntimeError):
        pipe.add_documents(docs(1, start=50))
    assert pipe._index is before and len(pipe.documents) == 20


def test_saved_index_updates_incrementally_after_loading(pipe, tmp_path):
    pipe.save(tmp_path / "i")
    loaded = RAGPipeline.load(tmp_path / "i")
    stats = loaded.add_documents(docs(21))
    assert stats.embedded == 1 and stats.unchanged == 20
    loaded.save(tmp_path / "i")
    assert len(RAGPipeline.load(tmp_path / "i").documents) == 21
    assert [p.name for p in tmp_path.iterdir()] == ["i"]  # no temporary folders left behind


def test_index_holds_no_pickle_and_old_pickles_are_never_opened(pipe, tmp_path):
    pipe.save(tmp_path / "new")
    assert not list((tmp_path / "new").glob("*.pkl"))

    class Bomb:
        def __reduce__(self):
            return (pytest.fail, ("a pickle was loaded",))

    old = tmp_path / "old"
    old.mkdir()
    (old / "embedder.pkl").write_bytes(pickle.dumps(Bomb()))
    with pytest.raises(IndexFormatError, match=r"version 0\.1"):
        RAGPipeline.load(old)


def test_damaged_index_is_reported(pipe, tmp_path):
    pipe.save(tmp_path / "i")
    np.save(tmp_path / "i" / "dense.npy", np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(IndexFormatError, match="build it again"):
        RAGPipeline.load(tmp_path / "i")
    (tmp_path / "i" / "manifest.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(IndexFormatError, match="format 99"):
        RAGPipeline.load(tmp_path / "i")


def test_save_refuses_a_folder_with_other_files(pipe, tmp_path):
    (tmp_path / "thesis.docx").write_text("important")
    with pytest.raises(IndexFormatError, match="refusing"):
        pipe.save(tmp_path)
    assert (tmp_path / "thesis.docx").exists()


def test_unknown_embedder_is_rejected():
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("typo", 8, "")


def test_no_text_is_rejected():
    with pytest.raises(ValueError, match="no text"):
        RAGPipeline(Settings()).add_documents([Document("a", "  ")])
