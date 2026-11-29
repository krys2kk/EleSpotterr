# Evaluation — split `val_ozcan`

Model trained 2026-11-29, validation at export: 98.6% value.

| measure | value |
|---|---|
| resistors | 74 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **95.9%** |
| value correct — app (network, VLM value when no reading) | 95.9% |
| value correct — VLM alone | 48.6% |
| exact band sequence | 93.2% |
| band count | 97.3% |
| readings with a warning | 74 (100%) |
| value correct without / with a warning | - / 95.9% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| other | 74 | 95.9% | 93.2% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| ozcan | 74 | 95.9% | 93.2% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| gold | 70 | 98.6% |
| brown | 54 | 100.0% |
| red | 46 | 100.0% |
| black | 38 | 100.0% |
| orange | 20 | 100.0% |
| green | 18 | 100.0% |
| yellow | 16 | 100.0% |
| violet | 13 | 100.0% |
| gray | 12 | 83.3% |
| blue | 11 | 90.9% |
| silver | 3 | 66.7% |
| white | 2 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 0 | - |
| 0.5–0.7 | 1 | 0.0% |
| 0.7–0.9 | 7 | 100.0% |
| 0.9–1.0 | 66 | 97.0% |

## Warnings

| warning | n |
|---|---|
| odczyt kolorów pasków jest niepewny | 64 |
| rezystor sfotografowany pod dużym kątem | 9 |
| rezystor ma na zdjęciu tylko 48 px długości | 4 |
| zdjęcie rezystora jest nieostre | 4 |
| rezystor ma na zdjęciu tylko 61 px długości | 4 |
| rezystor ma na zdjęciu tylko 64 px długości | 4 |
| rezystor ma na zdjęciu tylko 58 px długości | 3 |
| rezystor ma na zdjęciu tylko 53 px długości | 3 |
| rezystor ma na zdjęciu tylko 56 px długości | 3 |
| rezystor ma na zdjęciu tylko 51 px długości | 3 |
| rezystor ma na zdjęciu tylko 54 px długości | 2 |
| rezystor ma na zdjęciu tylko 63 px długości | 2 |
| rezystor ma na zdjęciu tylko 49 px długości | 2 |
| rezystor ma na zdjęciu tylko 124 px długości | 2 |
| rezystor ma na zdjęciu tylko 52 px długości | 2 |
| rezystor ma na zdjęciu tylko 45 px długości | 2 |
| rezystor ma na zdjęciu tylko 79 px długości | 2 |
| rezystor ma na zdjęciu tylko 139 px długości | 1 |
| rezystor ma na zdjęciu tylko 117 px długości | 1 |
| rezystor ma na zdjęciu tylko 66 px długości | 1 |
| rezystor ma na zdjęciu tylko 43 px długości | 1 |
| rezystor ma na zdjęciu tylko 40 px długości | 1 |
| rezystor ma na zdjęciu tylko 71 px długości | 1 |
| rezystor ma na zdjęciu tylko 97 px długości | 1 |
| rezystor ma na zdjęciu tylko 120 px długości | 1 |
| rezystor ma na zdjęciu tylko 116 px długości | 1 |
| rezystor ma na zdjęciu tylko 149 px długości | 1 |
| rezystor ma na zdjęciu tylko 132 px długości | 1 |
| rezystor ma na zdjęciu tylko 119 px długości | 1 |
| rezystor ma na zdjęciu tylko 57 px długości | 1 |
| rezystor ma na zdjęciu tylko 92 px długości | 1 |
| rezystor ma na zdjęciu tylko 65 px długości | 1 |
| rezystor ma na zdjęciu tylko 80 px długości | 1 |
| rezystor ma na zdjęciu tylko 91 px długości | 1 |
| rezystor ma na zdjęciu tylko 47 px długości | 1 |
| rezystor ma na zdjęciu tylko 50 px długości | 1 |
| rezystor ma na zdjęciu tylko 134 px długości | 1 |
| rezystor ma na zdjęciu tylko 99 px długości | 1 |
| rezystor ma na zdjęciu tylko 136 px długości | 1 |
| rezystor ma na zdjęciu tylko 107 px długości | 1 |
| rezystor ma na zdjęciu tylko 98 px długości | 1 |
| rezystor ma na zdjęciu tylko 85 px długości | 1 |
| rezystor ma na zdjęciu tylko 55 px długości | 1 |
| rezystor ma na zdjęciu tylko 127 px długości | 1 |
| rezystor ma na zdjęciu tylko 67 px długości | 1 |
| rezystor ma na zdjęciu tylko 84 px długości | 1 |
| rezystor ma na zdjęciu tylko 60 px długości | 1 |
