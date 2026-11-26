# Evaluation — split `old127`

Model trained 2026-11-24, validation at export: 99.2% value.

| measure | value |
|---|---|
| resistors | 126 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **96.0%** |
| value correct — app (network, VLM value when no reading) | 96.0% |
| value correct — VLM alone | 49.2% |
| exact band sequence | 96.0% |
| band count | 99.2% |
| readings with a warning | 4 (3%) |
| value correct without / with a warning | 95.9% / 100.0% |

Old pipeline on the 127-photo subset (incl. the now excluded 4B-1R-T5): band reader, Gemini axes refined 74.0%, app (reader, VLM fallback) 76.4%

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 60 | 95.0% | 95.0% |
| tan | 66 | 97.0% | 97.0% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 29 | 93.1% | 93.1% |
| notepad | 22 | 90.9% | 90.9% |
| paper | 24 | 100.0% | 100.0% |
| printed page | 21 | 95.2% | 95.2% |
| wood | 30 | 100.0% | 100.0% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 124 | 99.2% |
| black | 106 | 98.1% |
| gold | 84 | 100.0% |
| red | 77 | 98.7% |
| orange | 54 | 98.1% |
| yellow | 29 | 96.6% |
| green | 23 | 95.7% |
| gray | 20 | 100.0% |
| violet | 20 | 100.0% |
| blue | 14 | 100.0% |
| white | 7 | 100.0% |
| silver | 6 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 0 | - |
| 0.5–0.7 | 0 | - |
| 0.7–0.9 | 5 | 60.0% |
| 0.9–1.0 | 121 | 97.5% |

## Warnings

| warning | n |
|---|---|
| zdjęcie rezystora jest nieostre | 3 |
| rezystor sfotografowany pod dużym kątem | 2 |
