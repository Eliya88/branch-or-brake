from bob.analysis.p8_taxonomy import failure_class, oscillates, summarize, switches


def _probe(a):
    return {"answer": f"\\boxed{{{a}}}", "normalized": a, "hedge": False}


def _result(final, correct, stops=None, root_seq=("3", "7", "8"), answer="x"):
    n = len(final)
    stops = stops or ["eos"] * n
    cps = [
        {"checkpoint_idx": i, "position": 100 * (i + 1), "probe": _probe(a)}
        for i, a in enumerate(root_seq)
    ]
    bs = [
        {
            "branch_id": i,
            "parent_id": None if i == 0 else 0,
            "fork_checkpoint": None if i == 0 else 1,
            "fork_len": None if i == 0 else 400,
            "stop_reason": stops[i],
            "normalized": final[i],
            "correct": correct[i],
            "checkpoints": cps if i == 0 else [],
        }
        for i in range(n)
    ]
    return {
        "correct": False,
        "n_branches": n,
        "branches": bs,
        "answer": answer,
        "stop_reason": "vote" if n > 1 else stops[0],
        "problem_id": "p",
    }


def test_switches_and_oscillation_use_the_second_half():
    assert switches(["1", "1", "2", "1"]) == 2
    flat = _result(["7"], [False], root_seq=("1", "2", "1", "2", "5", "5", "5", "5"))
    assert not oscillates(flat)
    osc = _result(["7"], [False], root_seq=("5", "5", "5", "5", "1", "2", "1", "2"))
    assert oscillates(osc)


def test_failure_class_order():
    c = failure_class(_result(["7", "1", "7"], [False, True, False]), True)
    assert (c["class"], c["subclass"]) == ("vote_error", "outvoted")
    pr = _result(["7", "1", "7"], [False, True, False], stops=["eos", "pruned", "eos"])
    assert failure_class(pr, True)["subclass"] == "pruned_correct"
    bud = _result(["7", "8"], [False, False], stops=["budget", "budget"])
    assert failure_class(bud, True)["class"] == "budget_exhaustion"
    assert failure_class(_result(["7"], [False], answer=None), True)["class"] == (
        "budget_exhaustion"
    )
    one = failure_class(_result(["7"], [False], stops=["brake"]), True)
    assert (one["class"], one["subclass"]) == ("false_confidence", "brake")
    allw = failure_class(_result(["7"] * 3, [False] * 3), True)
    assert (allw["class"], allw["subclass"]) == ("all_branches_wrong", "shared_prefix_lockin")


def test_summarize_joins_labels_and_counts():
    packets = [{"run": "r", "problem_id": str(i)} for i in range(4)]
    labels = [
        {"run": "r", "problem_id": "0", "label": "a", "error_origin": "x"},
        {"run": "r", "problem_id": "1", "label": "a", "error_origin": "y"},
        {"run": "r", "problem_id": "2", "label": "b", "error_origin": "y"},
    ]
    s = summarize(packets, labels, ("run", "problem_id"), ("run",))
    assert s["n_labelled"] == 3 and s["n_packets"] == 4
    assert s["label"]["a"]["n"] == 2
    assert s["error_origin_by_run"]["r"]["y"]["n"] == 2
