# Evaluation — split `emulator`

Model trained 2026-12-05, validation at export: 98.5% value.

The exported model was fine-tuned on these photos, so this is its fit to training data; the held-out estimate is emulator_cv.md.

| measure | value |
|---|---|
| resistors | 57 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **56.1%** |
| value correct — app (network, VLM value when no reading) | 56.1% |
| value correct — VLM alone | 7.0% |
| exact band sequence | 54.4% |
| band count | 75.4% |
| readings with a warning | 44 (77%) |
| value correct without / with a warning | 69.2% / 52.3% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| other | 57 | 56.1% | 54.4% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| board | 57 | 56.1% | 54.4% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| brown | 80 | 83.8% |
| black | 54 | 74.1% |
| red | 47 | 87.2% |
| orange | 28 | 85.7% |
| gold | 25 | 92.0% |
| green | 12 | 66.7% |
| violet | 10 | 90.0% |
| yellow | 5 | 20.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 5 | 0.0% |
| 0.5–0.7 | 10 | 20.0% |
| 0.7–0.9 | 8 | 75.0% |
| 0.9–1.0 | 34 | 70.6% |

## Warnings

| warning | n |
|---|---|
| rezystor ma na zdjęciu tylko 122 px długości | 6 |
| odczyt kolorów pasków jest niepewny | 5 |
| zdjęcie rezystora jest nieostre | 5 |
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
