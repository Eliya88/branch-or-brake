"""Figure data builders and a render of every figure on synthetic reports."""

import matplotlib
import pytest

from bob.analysis import figures as F


def _cmp(d_acc=-0.01, d_tok=-0.4, n=500):
    return {
        "n_problems": n,
        "d_accuracy": d_acc,
        "d_accuracy_ci95": [d_acc - 0.02, d_acc + 0.02],
        "d_tokens_rel": d_tok,
        "d_tokens_rel_ci95": [d_tok - 0.05, d_tok + 0.05],
    }


def _p4():
    vs = {k: _cmp() for k in ("all", *F.MATH_LEVELS)}
    configs = [{"method": m, "frozen": True, "vs_cot": vs} for m, _ in F.REPLAYED]
    configs.append({"method": "ours", "frozen": False, "vs_cot": {"all": _cmp(0.5, 0.5)}})
    maj = {"2": {"vs_cot_all_samples": {"all": _cmp(0.01, 1.0)}}}
    return {"configs": configs, "majority_at_n": maj}


def _h2():
    def test(n, n_brake):
        return {
            "vs_cot": {"bob": _cmp(n=n), "eager": _cmp(n=n), "brake": _cmp(n=n_brake)},
            "bob-brake": _cmp(0.004, 0.73, n_brake),
            "eager-brake": _cmp(0.004, 2.1, n_brake),
        }

    return {
        "n_problems": {"math500": 500, "aime": 60},
        "tests": {"math500": test(500, 262), "aime": test(60, 60), "pooled": test(560, 322)},
    }


def _gates():
    g = {"false_brake_rate": {"value": 0.4}, "net_saving": {"value": 0.85}}
    return {"configs": {k: {"all": g} for k, _ in F.LADDER}}


def _over():
    s = {"value": 0.69, "ci": [0.65, 0.73]}
    keys = ("first/late/overthinking_share", "settled/late/overthinking_share")
    return {"groups": {"all": {"stats": {k: s for k in keys}}}}


def test_delta_units():
    d = F.delta(_cmp(-0.003, -0.447))
    assert d["acc"] == pytest.approx(-0.3) and d["tok"] == pytest.approx(-44.7)
    assert d["acc_lo"] == pytest.approx(-2.3) and d["tok_hi"] == pytest.approx(-39.7)


def test_pareto_uses_frozen_configs_and_rejects_partial_online_runs():
    rows = {r["key"]: r for r in F.pareto_rows(_p4(), _h2(), "math500")}
    assert rows["ours"]["acc"] == pytest.approx(-1.0)  # not the unfrozen +50
    assert list(rows) == ["ours", "deer", "dynasor", "eat", "bob", "eager", "maj2"]
    h2 = _h2()
    h2["tests"]["math500"]["vs_cot"]["bob"]["n_problems"] = 262
    with pytest.raises(ValueError, match="bob"):
        F.pareto_rows(_p4(), h2, "math500")


def test_missing_frozen_config_is_an_error():
    p4 = _p4()
    p4["configs"] = p4["configs"][1:]
    with pytest.raises(ValueError, match="ours"):
        F.frozen_configs(p4)


def test_online_rows_name_the_paired_problem_count():
    rows = F.online_rows(_h2())
    assert len(rows) == 6 and "262 problems" in rows[0]["group"]
    assert rows[0]["tok"] == pytest.approx(73)


@pytest.mark.parametrize("name", F.FIGURES)
def test_renders(name, tmp_path, monkeypatch):
    files = {
        "p4_replay.json": _p4(),
        "h2_pooled.json": _h2(),
        "review_gates.json": _gates(),
        "overthinking.json": _over(),
    }
    monkeypatch.setattr(F, "load", lambda run, file, tag: files[file])
    with matplotlib.rc_context():
        F.main(["--only", name, "--out", str(tmp_path)])
    assert (tmp_path / f"{name}.pdf").stat().st_size > 1000
    assert (tmp_path / f"{name}.png").exists()
