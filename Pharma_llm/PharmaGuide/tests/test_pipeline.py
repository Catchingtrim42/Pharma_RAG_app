import pytest

from pharmaguide import NOT_FOUND, PharmaGuide
from pharmaguide.evaluate import run_evaluation


@pytest.fixture()
def app(tmp_path):
    a = PharmaGuide(index_dir=tmp_path / "idx", db_path=tmp_path / "db.sqlite", upload_dir=tmp_path / "up")
    a.ingest_samples()
    return a


def test_ingest_and_retrieve(app):
    hits = app.retrieve("metformin side effects")
    assert hits and hits[0]["title"] == "Metformin"


def test_answer_has_citations(app):
    r = app.ask("What is metformin used for?")
    assert r["grounded"] and r["sources"]
    assert "type 2 diabetes" in r["answer"].lower()


def test_unknown_drug_abstains(app):
    r = app.ask("What are the side effects of aspirin?")
    assert r["answer"] == NOT_FOUND and not r["sources"]


def test_off_topic_abstains(app):
    assert app.ask("Who won the 2018 football world cup?")["answer"] == NOT_FOUND


def test_safety_refusal(app):
    r = app.ask("How much metformin should I take?")
    assert r["mode"] == "refused" and "educational" in r["answer"].lower()


def test_follow_up_memory(app):
    first = app.ask("What is atorvastatin?")
    hist = [{"role": "user", "content": "What is atorvastatin?"},
            {"role": "assistant", "content": first["answer"]}]
    r = app.ask("What are its side effects?", history=hist)
    assert "Atorvastatin" in r["standalone"]
    assert r["grounded"]


def test_profile_and_compare(app):
    assert app.drug_profile("lisinopril")["grounded"]
    cmp = app.compare("ibuprofen", "paracetamol")
    assert cmp["grounded"] and "|" in cmp["answer"]
    assert not app.compare("ibuprofen", "aspirin")["grounded"]


def test_remove_document(app):
    app.remove_document("sample_drug_monographs.md")
    assert app.retrieve("metformin") == []


def test_evaluation_runs(app):
    out = run_evaluation(app)
    assert out["summary"]["hit@5"] >= 0.8
    assert out["summary"]["abstention_accuracy"] == 1.0
