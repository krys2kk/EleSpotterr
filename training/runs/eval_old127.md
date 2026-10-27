# Evaluation — split `old127`

Model trained 2026-10-22, validation at export: 93.7% value.

| measure | value |
|---|---|
| resistors | 127 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **98.4%** |
| value correct — app (network, VLM value when no reading) | 98.4% |
| value correct — VLM alone | 53.5% |
| exact band sequence | 96.9% |
| band count | 98.4% |
| readings with a warning | 9 (7%) |
| value correct without / with a warning | 99.2% / 88.9% |

Old pipeline on the 127-photo subset: band reader, Gemini axes refined 74.0%, app (reader, VLM fallback) 76.4%

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| blue | 60 | 96.7% | 96.7% |
| tan | 67 | 100.0% | 97.0% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| glossy cover | 27 | 100.0% | 100.0% |
| notepad | 22 | 100.0% | 90.9% |
| paper | 27 | 96.3% | 96.3% |
| printed page | 27 | 100.0% | 100.0% |
| wood | 24 | 95.8% | 95.8% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 125 | 98.4% |
| black | 108 | 98.1% |
| gold | 85 | 98.8% |
| red | 77 | 98.7% |
| orange | 54 | 100.0% |
| yellow | 29 | 96.6% |
| green | 23 | 100.0% |
| gray | 20 | 100.0% |
| violet | 20 | 100.0% |
| blue | 14 | 100.0% |
| white | 7 | 100.0% |
| silver | 6 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 0 | - |
| 0.5–0.7 | 1 | 100.0% |
| 0.7–0.9 | 3 | 100.0% |
| 0.9–1.0 | 123 | 98.4% |

## Warnings

| warning | n |
|---|---|
| zdjęcie rezystora jest nieostre | 5 |
| rezystor sfotografowany pod dużym kątem | 4 |
