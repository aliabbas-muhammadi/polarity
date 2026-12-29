import random
from pathlib import Path

import pytest

from polarity import transfer
from polarity.calibration import expected_calibration_error, fit
from polarity.types import Label

REPO = Path(__file__).resolve().parents[1]
XP006 = "xp-006-deberta-transformers-fixed"


def _miscalibrated():
    # underconfident-then-overconfident synthetic set with a clear signal
    probs = [0.2, 0.25, 0.3, 0.35, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85] * 8
    labels = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1] * 8
    return probs, labels


def test_temperature_and_platt_reduce_nll():
    probs, labels = _miscalibrated()
    raw = fit.nll(probs, labels)
    for cal in (fit.fit_temperature(probs, labels), fit.fit_platt(probs, labels)):
        assert fit.nll(cal.apply(probs), labels) <= raw + 1e-9


def test_temperature_is_monotonic_preserving_ranking():
    probs, labels = _miscalibrated()
    cal = fit.fit_temperature(probs, labels)
    out = cal.apply([0.3, 0.5, 0.7])
    assert out[0] < out[1] < out[2]  # ranking (hence the FP/recall operating point) is preserved


def test_isotonic_none_below_min_obs():
    probs, labels = [0.2, 0.8], [0, 1]
    assert fit.fit_isotonic(probs, labels, min_obs=50) is None


def test_isotonic_reduces_nll_with_enough_data():
    probs, labels = _miscalibrated()
    iso = fit.fit_isotonic(probs, labels, min_obs=50)
    assert iso is not None
    assert fit.nll(iso.apply(probs), labels) <= fit.nll(probs, labels) + 1e-9


@pytest.mark.parametrize("decimals", [1, 2, 6], ids=["heavy-ties", "some-ties", "untied"])
@pytest.mark.parametrize("seed", range(5))
def test_isotonic_matches_scikit_learn(decimals, seed):
    from sklearn.isotonic import IsotonicRegression

    rng = random.Random(seed)
    probs = [round(rng.random(), decimals) for _ in range(300)]
    labels = [int(rng.random() < p**2) for p in probs]
    queries = [*probs, *(rng.random() for _ in range(200)), 0.0, 1.0]
    iso = fit.fit_isotonic(probs, labels)
    assert iso is not None
    reference = IsotonicRegression(out_of_bounds="clip").fit(probs, labels).predict(queries)
    assert iso.apply(queries) == pytest.approx([fit._clip(v) for v in reference], abs=1e-9)


def test_isotonic_ignores_the_order_of_tied_scores():
    probs = [0.2] * 30 + [0.8] * 30
    labels = [0, 1] * 15 + [1, 1, 0] * 10
    iso = fit.fit_isotonic(probs, labels)
    assert iso is not None
    assert iso.apply([0.2, 0.8]) == pytest.approx([0.5, 2 / 3])


def test_erratum_veritas_figures_recompute_from_committed_scores():
    val = transfer.load_preds(REPO / "predictions/m6/repro" / XP006 / "validation.jsonl")
    veritas = transfer.load_scores(REPO / "predictions/m6/veritas" / f"{XP006}.jsonl")
    iso = fit.fit_isotonic(
        [p.score for p in val], [int(p.gold == Label.CACHE_EQUIVALENT) for p in val]
    )
    assert iso is not None
    labels = [int(s.gold_equivalent) for s in veritas]
    corrected = expected_calibration_error(iso.apply([s.raw_score for s in veritas]), labels)
    published = expected_calibration_error([s.calibrated for s in veritas], labels)
    errata = (REPO / "docs/ERRATA.md").read_text(encoding="utf-8")
    assert f"| Veritas ECE, calibrated | {published:.6f} | {corrected:.6f} |" in errata


def test_calibrator_apply_clips_to_open_interval():
    cal = fit.identity()
    out = cal.apply([0.0, 1.0])
    assert out[0] > 0.0 and out[1] < 1.0


def test_fit_ignores_data_it_was_not_given():
    # fitting on validation only: the fit depends solely on the passed arrays
    probs, labels = _miscalibrated()
    a = fit.fit_temperature(probs, labels).params
    b = fit.fit_temperature([*probs, 0.99], [*labels, 0]).params  # extra point changes the fit
    assert a != b
