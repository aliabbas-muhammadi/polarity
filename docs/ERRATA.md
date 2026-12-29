# Errata

## 2026-12-29: isotonic calibration was fitted incorrectly

`fit_isotonic` had two faults. It kept only the first score of each flat step and interpolated to
the next one, so the fitted curve sloped where it should be flat. It also sorted tied scores by
label instead of giving them one shared value. The corrected fit matches scikit-learn's
`IsotonicRegression` (`tests/test_calibration_fit.py`).

Calibration figures for the released model, xp-006:

| figure | published | corrected |
|---|--:|--:|
| validation NLL, isotonic | 0.114553 | 0.096349 |
| internal_test ECE, calibrated | 0.023442 | 0.016824 |
| internal_test Brier, calibrated | 0.034764 | 0.034783 |
| Veritas ECE, calibrated | 0.087378 | 0.075116 |

Isotonic is still the selected method for xp-006, and calibration still does not improve Veritas
ECE (0.067684 raw).

The collapsed runs change as well. Their published isotonic validation NLL of about 10 came from the
fault; the corrected value is about 0.692, level with the other methods. Isotonic is now selected by
a very small margin for xp-004 (was temperature; calibrated ECE 0.023961 becomes 0.024190) and
xp-005 (was Platt; ECE unchanged). Neither model separates the classes, so their conclusions stand.

**Not affected:** every ranking and decision result, including recall, false-positive rate,
thresholds and pAUC. They use raw scores.

**What was changed:** the four `reports/m3/metrics-*.json` files were regenerated. The M6 protocol,
its Veritas scores and its transfer report were frozen before evaluation and stay exactly as
published, so they still hold the original 17-breakpoint calibrator and the 0.087378 figure. The
corrected Veritas value above is recomputed from the committed raw scores by
`tests/test_calibration_fit.py`.
