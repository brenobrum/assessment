from app.application.agent.evals.load_eval_pairs import default_pairs_path, load_raw_cases


def test_default_pairs_has_eight_cases():
    name, rows = load_raw_cases(default_pairs_path())
    assert name == "marketing_rag_eval_pairs"
    assert len(rows) == 8
    assert rows[0].question
    assert rows[0].expected_answer
