# Evaluation — split `val`

Model trained 2026-10-22, validation at export: 93.7% value.

| measure | value |
|---|---|
| resistors | 127 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **97.6%** |
| value correct — app (network, VLM value when no reading) | 97.6% |
| value correct — VLM alone | 54.3% |
| exact band sequence | 97.6% |
| band count | 99.2% |
| readings with a warning | 5 (4%) |
| value correct without / with a warning | 98.4% / 80.0% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 60 | 95.0% | 95.0% |
| tan | 67 | 100.0% | 100.0% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 23 | 100.0% | 100.0% |
| notepad | 26 | 100.0% | 100.0% |
| paper | 32 | 100.0% | 100.0% |
| printed page | 28 | 92.9% | 92.9% |
| wood | 18 | 94.4% | 94.4% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 125 | 98.4% |
| black | 108 | 99.1% |
| gold | 85 | 100.0% |
| red | 77 | 100.0% |
| orange | 54 | 98.1% |
| yellow | 29 | 96.6% |
| green | 23 | 95.7% |
| gray | 20 | 95.0% |
| violet | 20 | 95.0% |
| blue | 14 | 92.9% |
| white | 7 | 100.0% |
| silver | 6 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 1 | 0.0% |
| 0.5–0.7 | 1 | 100.0% |
| 0.7–0.9 | 3 | 100.0% |
| 0.9–1.0 | 122 | 98.4% |

## Warnings

| warning | n |
|---|---|
| zdjęcie rezystora jest nieostre | 3 |
| rezystor sfotografowany pod dużym kątem | 1 |
| odczyt kolorów pasków jest niepewny | 1 |
