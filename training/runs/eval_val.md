# Evaluation — split `val`

Model trained 2026-11-27, validation at export: 97.0% value.

1 resistors flagged as a bad axis or unclear are left out.

| measure | value |
|---|---|
| resistors | 125 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **99.2%** |
| value correct — app (network, VLM value when no reading) | 99.2% |
| value correct — VLM alone | 54.4% |
| exact band sequence | 99.2% |
| band count | 100.0% |
| readings with a warning | 1 (1%) |
| value correct without / with a warning | 99.2% / 100.0% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 59 | 98.3% | 98.3% |
| tan | 66 | 100.0% | 100.0% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 23 | 100.0% | 100.0% |
| notepad | 26 | 100.0% | 100.0% |
| paper | 32 | 100.0% | 100.0% |
| printed page | 26 | 96.2% | 96.2% |
| wood | 18 | 100.0% | 100.0% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 123 | 100.0% |
| black | 105 | 100.0% |
| gold | 84 | 100.0% |
| red | 77 | 100.0% |
| orange | 53 | 100.0% |
| yellow | 28 | 100.0% |
| green | 23 | 100.0% |
| gray | 20 | 100.0% |
| violet | 19 | 100.0% |
| blue | 14 | 100.0% |
| white | 7 | 85.7% |
| silver | 6 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 0 | - |
| 0.5–0.7 | 1 | 100.0% |
| 0.7–0.9 | 2 | 50.0% |
| 0.9–1.0 | 122 | 100.0% |

## Warnings

| warning | n |
|---|---|
| rezystor sfotografowany pod dużym kątem | 1 |
