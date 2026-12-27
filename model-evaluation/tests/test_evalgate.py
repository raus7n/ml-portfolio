import json

import numpy as np
import pytest

from evalgate.cli import main
from evalgate.compare import holm, mcnemar, paired_bootstrap_ci, sample_size
from evalgate.drift import drift_report, psi
from evalgate.judge import cohen_kappa, corrected_mean
from evalgate.online import always_valid_p, z_test

rng = np.random.default_rng(0)


def test_pairing_finds_a_difference_that_example_difficulty_would_hide():
    difficulty = rng.normal(0, 1, 300)
    base, cand = difficulty, difficulty + 0.05 + rng.normal(0, 0.05, 300)
    _, low, _ = paired_bootstrap_ci(base, cand)
    assert low > 0
    _, low, high = paired_bootstrap_ci(base, rng.permutation(cand))
    assert low < 0 < high


def test_mcnemar_known_values():
    base, cand = [0] * 9 + [1], [1] * 9 + [0]  # 9 wins, 1 loss
    assert mcnemar(base, cand) == pytest.approx(22 / 1024)
    assert mcnemar(base, base) == 1.0


def test_holm_known_values():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_kappa_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0


def test_judge_correction_removes_a_constant_bias():
    human = rng.random(500)
    estimate, low, high = corrected_mean(human, human + 0.2, rng.random(5000) + 0.2)
    assert low < 0.5 < high and abs(estimate - 0.5) < 0.03


def test_sample_size_delivers_the_requested_power():
    n = sample_size(0.10, 0.02)
    a, b = rng.binomial(n, 0.10, 20_000), rng.binomial(n, 0.12, 20_000)
    assert (z_test(a, b, n) < 0.05).mean() == pytest.approx(0.8, abs=0.02)


def test_always_valid_p_never_rises():
    n = 100 * np.arange(1, 11)
    p = always_valid_p(rng.binomial(100, 0.1, 10).cumsum(), rng.binomial(100, 0.3, 10).cumsum(), n)
    assert (np.diff(p) <= 0).all() and p[-1] < 0.05


def test_drift_needs_both_significance_and_size():
    big = 200_000
    reference = {"same": rng.normal(size=big), "tiny": rng.normal(size=big),
                 "moved": rng.normal(size=big)}
    current = {"same": rng.normal(size=big), "tiny": rng.normal(0.03, 1, big),
               "moved": rng.normal(0.8, 1, big)}
    report = drift_report(reference, current)
    assert report["tiny"]["p_value"] < 0.01
    assert {k: v["drifted"] for k, v in report.items()} == {
        "same": False, "tiny": False, "moved": True}


def test_psi_handles_constant_and_unseen_values():
    assert psi(np.ones(100), np.ones(100)) == pytest.approx(0)
    assert np.isfinite(psi(np.zeros(100), np.full(100, 9.0)))


def write(path, scores, slices=None):
    rows = [{"id": i, "score": float(s), **({"slice": slices[i]} if slices else {})}
            for i, s in enumerate(scores)]
    path.write_text("\n".join(map(json.dumps, rows)))
    return str(path)


def test_gate_exit_codes(tmp_path, capsys):
    base = rng.random(400)
    a = write(tmp_path / "a.jsonl", base)
    assert main([a, write(tmp_path / "b.jsonl", base + 0.01)]) == 0
    assert main([a, write(tmp_path / "c.jsonl", base - 0.10)]) == 1
    assert main([a, write(tmp_path / "d.jsonl", base[:-1])]) == 2


def test_gate_catches_a_slice_regression_hidden_by_the_average(tmp_path, capsys):
    slices = ["common"] * 380 + ["rare"] * 20
    base = rng.random(400)
    cand = base + np.where(np.array(slices) == "rare", -0.2, 0.03)
    code = main([write(tmp_path / "a.jsonl", base, slices),
                 write(tmp_path / "b.jsonl", cand, slices)])
    out = capsys.readouterr().out
    assert code == 1 and "PASS  overall" in out and "FAIL  slice:rare" in out
