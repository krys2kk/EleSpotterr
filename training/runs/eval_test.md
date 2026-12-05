# Evaluation — split `test`

Model trained 2026-12-05, validation at export: 98.5% value.

| measure | value |
|---|---|
| resistors | 504 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **96.8%** |
| value correct — app (network, VLM value when no reading) | 97.2% |
| value correct — VLM alone | 48.2% |
| exact band sequence | 96.2% |
| band count | 97.8% |
| readings with a warning | 20 (4%) |
| value correct without / with a warning | 97.9% / 70.0% |

Old pipeline on the 127-photo subset (incl. the now excluded 4B-1R-T5): band reader, Gemini axes refined 74.0%, app (reader, VLM fallback) 76.4%

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 240 | 94.6% | 93.8% |
| tan | 264 | 98.9% | 98.5% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 106 | 98.1% | 98.1% |
| notepad | 97 | 91.8% | 91.8% |
| paper | 96 | 96.9% | 96.9% |
| printed page | 98 | 98.0% | 95.9% |
| wood | 107 | 99.1% | 98.1% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 496 | 98.8% |
| black | 424 | 98.1% |
| gold | 336 | 99.1% |
| red | 308 | 98.4% |
| orange | 216 | 100.0% |
| yellow | 116 | 96.6% |
| green | 92 | 94.6% |
| gray | 80 | 100.0% |
| violet | 80 | 100.0% |
| blue | 56 | 96.4% |
| white | 28 | 96.4% |
| silver | 24 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 4 | 0.0% |
| 0.5–0.7 | 6 | 50.0% |
| 0.7–0.9 | 10 | 90.0% |
| 0.9–1.0 | 484 | 98.3% |

## Warnings

| warning | n |
|---|---|
| rezystor sfotografowany pod dużym kątem | 17 |
| odczyt kolorów pasków jest niepewny | 4 | 
