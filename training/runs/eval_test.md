# Evaluation — split `test`

Model trained 2026-11-24, validation at export: 99.2% value.

| measure | value |
|---|---|
| resistors | 504 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **96.0%** |
| value correct — app (network, VLM value when no reading) | 96.0% |
| value correct — VLM alone | 48.2% |
| exact band sequence | 96.0% |
| band count | 98.4% |
| readings with a warning | 32 (6%) |
| value correct without / with a warning | 97.2% / 78.1% |

Old pipeline on the 127-photo subset (incl. the now excluded 4B-1R-T5): band reader, Gemini axes refined 74.0%, app (reader, VLM fallback) 76.4%

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 240 | 94.2% | 94.2% |
| tan | 264 | 97.7% | 97.7% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 106 | 96.2% | 96.2% |
| notepad | 97 | 93.8% | 93.8% |
| paper | 96 | 96.9% | 96.9% |
| printed page | 98 | 94.9% | 94.9% |
| wood | 107 | 98.1% | 98.1% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 496 | 98.8% |
| black | 424 | 98.1% |
| gold | 336 | 99.7% |
| red | 308 | 98.7% |
| orange | 216 | 99.1% |
| yellow | 116 | 95.7% |
| green | 92 | 95.7% |
| gray | 80 | 98.8% |
| violet | 80 | 100.0% |
| blue | 56 | 100.0% |
| white | 28 | 92.9% |
| silver | 24 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 2 | 0.0% |
| 0.5–0.7 | 6 | 16.7% |
| 0.7–0.9 | 8 | 62.5% |
| 0.9–1.0 | 488 | 98.0% |

## Warnings

| warning | n |
|---|---|
| rezystor sfotografowany pod dużym kątem | 17 |
| zdjęcie rezystora jest nieostre | 17 |
| odczyt kolorów pasków jest niepewny | 2 |
