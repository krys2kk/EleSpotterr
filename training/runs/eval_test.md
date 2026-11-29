# Evaluation — split `test`

Model trained 2026-11-27, validation at export: 97.0% value.

| measure | value |
|---|---|
| resistors | 504 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **97.4%** |
| value correct — app (network, VLM value when no reading) | 97.8% |
| value correct — VLM alone | 48.2% |
| exact band sequence | 97.2% |
| band count | 99.0% |
| readings with a warning | 19 (4%) |
| value correct without / with a warning | 98.4% / 73.7% |

Old pipeline on the 127-photo subset (incl. the now excluded 4B-1R-T5): band reader, Gemini axes refined 74.0%, app (reader, VLM fallback) 76.4%

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 240 | 95.4% | 95.4% |
| tan | 264 | 99.2% | 98.9% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 106 | 97.2% | 97.2% |
| notepad | 97 | 93.8% | 93.8% |
| paper | 96 | 97.9% | 97.9% |
| printed page | 98 | 100.0% | 99.0% |
| wood | 107 | 98.1% | 98.1% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 496 | 98.6% |
| black | 424 | 98.6% |
| gold | 336 | 99.1% |
| red | 308 | 98.4% |
| orange | 216 | 100.0% |
| yellow | 116 | 95.7% |
| green | 92 | 96.7% |
| gray | 80 | 100.0% |
| violet | 80 | 100.0% |
| blue | 56 | 98.2% |
| white | 28 | 96.4% |
| silver | 24 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 3 | 0.0% |
| 0.5–0.7 | 5 | 60.0% |
| 0.7–0.9 | 7 | 85.7% |
| 0.9–1.0 | 489 | 98.6% |

## Warnings

| warning | n |
|---|---|
| rezystor sfotografowany pod dużym kątem | 17 |
| odczyt kolorów pasków jest niepewny | 3 |
