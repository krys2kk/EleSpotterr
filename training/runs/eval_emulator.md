# Evaluation — split `emulator`

Model trained 2026-11-27, validation at export: 97.0% value.

The exported model was fine-tuned on these photos, so this is its fit to training data; the held-out estimate is emulator_cv.md.

| measure | value |
|---|---|
| resistors | 57 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **61.4%** |
| value correct — app (network, VLM value when no reading) | 61.4% |
| value correct — VLM alone | 7.0% |
| exact band sequence | 59.6% |
| band count | 80.7% |
| readings with a warning | 44 (77%) |
| value correct without / with a warning | 76.9% / 56.8% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| other | 57 | 61.4% | 59.6% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| board | 57 | 61.4% | 59.6% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 80 | 83.8% |
| black | 54 | 75.9% |
| red | 47 | 87.2% |
| orange | 28 | 82.1% |
| gold | 25 | 88.0% |
| green | 12 | 75.0% |
| violet | 10 | 90.0% |
| yellow | 5 | 20.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 4 | 25.0% |
| 0.5–0.7 | 5 | 20.0% |
| 0.7–0.9 | 16 | 62.5% |
| 0.9–1.0 | 32 | 71.9% |

## Warnings

| warning | n |
|---|---|
| rezystor ma na zdjęciu tylko 122 px długości | 6 |
| zdjęcie rezystora jest nieostre | 5 |
| odczyt kolorów pasków jest niepewny | 4 |
| rezystor sfotografowany pod dużym kątem | 3 |
| rezystor ma na zdjęciu tylko 108 px długości | 3 |
| rezystor ma na zdjęciu tylko 120 px długości | 3 |
| rezystor ma na zdjęciu tylko 102 px długości | 3 |
| rezystor ma na zdjęciu tylko 106 px długości | 2 |
| rezystor ma na zdjęciu tylko 107 px długości | 2 |
| rezystor ma na zdjęciu tylko 97 px długości | 1 |
| rezystor ma na zdjęciu tylko 99 px długości | 1 |
| rezystor ma na zdjęciu tylko 145 px długości | 1 |
| rezystor ma na zdjęciu tylko 85 px długości | 1 |
| rezystor ma na zdjęciu tylko 103 px długości | 1 |
| rezystor ma na zdjęciu tylko 71 px długości | 1 |
| rezystor ma na zdjęciu tylko 137 px długości | 1 |
| rezystor ma na zdjęciu tylko 134 px długości | 1 |
| rezystor ma na zdjęciu tylko 94 px długości | 1 |
| rezystor ma na zdjęciu tylko 95 px długości | 1 |
| rezystor ma na zdjęciu tylko 133 px długości | 1 |
| rezystor ma na zdjęciu tylko 112 px długości | 1 |
| rezystor ma na zdjęciu tylko 115 px długości | 1 |
| rezystor ma na zdjęciu tylko 75 px długości | 1 |
| rezystor ma na zdjęciu tylko 74 px długości | 1 |
| rezystor ma na zdjęciu tylko 84 px długości | 1 |
| rezystor ma na zdjęciu tylko 81 px długości | 1 |
| rezystor ma na zdjęciu tylko 62 px długości | 1 |
| rezystor ma na zdjęciu tylko 119 px długości | 1 |
| rezystor ma na zdjęciu tylko 114 px długości | 1 |
| rezystor ma na zdjęciu tylko 55 px długości | 1 |
| rezystor ma na zdjęciu tylko 49 px długości | 1 |
| rezystor ma na zdjęciu tylko 128 px długości | 1 |
| rezystor ma na zdjęciu tylko 116 px długości | 1 |
| rezystor ma na zdjęciu tylko 77 px długości | 1 |
