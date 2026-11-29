# Evaluation — split `val`

Model trained 2026-11-29, validation at export: 97.3% value.

1 resistors flagged as a bad axis or unclear are left out.

| measure | value |
|---|---|
| resistors | 125 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **37.6%** |
| value correct — app (network, VLM value when no reading) | 41.6% |
| value correct — VLM alone | 54.4% |
| exact band sequence | 34.4% |
| band count | 69.6% |
| readings with a warning | 124 (99%) |
| value correct without / with a warning | 0.0% / 37.9% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 59 | 27.1% | 25.4% |
| tan | 66 | 47.0% | 42.4% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 23 | 47.8% | 39.1% |
| notepad | 26 | 42.3% | 38.5% |
| paper | 32 | 37.5% | 37.5% |
| printed page | 26 | 34.6% | 30.8% |
| wood | 18 | 22.2% | 22.2% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 123 | 83.7% |
| black | 105 | 86.7% |
| gold | 84 | 66.7% |
| red | 77 | 61.0% |
| orange | 53 | 64.2% |
| yellow | 28 | 78.6% |
| green | 23 | 87.0% |
| gray | 20 | 30.0% |
| violet | 19 | 47.4% |
| blue | 14 | 64.3% |
| white | 7 | 57.1% |
| silver | 6 | 0.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 23 | 0.0% |
| 0.5–0.7 | 19 | 21.1% |
| 0.7–0.9 | 35 | 40.0% |
| 0.9–1.0 | 48 | 60.4% |

## Warnings

| warning | n |
|---|---|
| odczyt kolorów pasków jest niepewny | 124 |
| rezystor sfotografowany pod dużym kątem | 1 |
