# Evaluation — split `test`

Model trained 2026-10-22, validation at export: 93.7% value.

| measure | value |
|---|---|
| resistors | 508 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **95.9%** |
| value correct — app (network, VLM value when no reading) | 96.1% |
| value correct — VLM alone | 48.6% |
| exact band sequence | 94.7% |
| band count | 97.8% |
| readings with a warning | 35 (7%) |
| value correct without / with a warning | 97.7% / 71.4% |

Old pipeline on the 127-photo subset: band reader, Gemini axes refined 74.0%, app (reader, VLM fallback) 76.4%

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 240 | 92.9% | 92.9% |
| tan | 268 | 98.5% | 96.3% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 108 | 95.4% | 94.4% |
| notepad | 98 | 92.9% | 90.8% |
| paper | 96 | 95.8% | 94.8% |
| printed page | 98 | 98.0% | 96.9% |
| wood | 108 | 97.2% | 96.3% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 500 | 98.2% |
| black | 432 | 97.9% |
| gold | 340 | 98.2% |
| red | 308 | 96.4% |
| orange | 216 | 99.5% |
| yellow | 116 | 95.7% |
| green | 92 | 95.7% |
| gray | 80 | 97.5% |
| violet | 80 | 100.0% |
| blue | 56 | 96.4% |
| white | 28 | 96.4% |
| silver | 24 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 5 | 20.0% |
| 0.5–0.7 | 8 | 75.0% |
| 0.7–0.9 | 18 | 88.9% |
| 0.9–1.0 | 477 | 97.3% |

## Warnings

| warning | n |
|---|---|
| zdjęcie rezystora jest nieostre | 18 |
| rezystor sfotografowany pod dużym kątem | 17 |
| odczyt kolorów pasków jest niepewny | 5 |
