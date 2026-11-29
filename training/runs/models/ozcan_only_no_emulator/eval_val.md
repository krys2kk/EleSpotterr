# Evaluation — split `val`

Model trained 2026-11-29, validation at export: 98.6% value.

1 resistors flagged as a bad axis or unclear are left out.

| measure | value |
|---|---|
| resistors | 125 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **27.2%** |
| value correct — app (network, VLM value when no reading) | 32.0% |
| value correct — VLM alone | 54.4% |
| exact band sequence | 24.0% |
| band count | 69.6% |
| readings with a warning | 124 (99%) |
| value correct without / with a warning | 0.0% / 27.4% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 59 | 11.9% | 11.9% |
| tan | 66 | 40.9% | 34.8% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 23 | 26.1% | 21.7% |
| notepad | 26 | 23.1% | 19.2% |
| paper | 32 | 28.1% | 25.0% |
| printed page | 26 | 30.8% | 30.8% |
| wood | 18 | 27.8% | 22.2% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 123 | 78.9% |
| black | 105 | 81.0% |
| gold | 84 | 66.7% |
| red | 77 | 57.1% |
| orange | 53 | 66.0% |
| yellow | 28 | 75.0% |
| green | 23 | 73.9% |
| gray | 20 | 30.0% |
| violet | 19 | 36.8% |
| blue | 14 | 64.3% |
| white | 7 | 57.1% |
| silver | 6 | 16.7% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 20 | 0.0% |
| 0.5–0.7 | 23 | 13.0% |
| 0.7–0.9 | 36 | 25.0% |
| 0.9–1.0 | 46 | 47.8% |

## Warnings

| warning | n |
|---|---|
| odczyt kolorów pasków jest niepewny | 124 |
| rezystor sfotografowany pod dużym kątem | 1 |
