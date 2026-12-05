# Evaluation — split `test_ozcan`

Model trained 2026-12-05, validation at export: 98.5% value.

| measure | value |
|---|---|
| resistors | 285 |
| VLM gave a usable axis | 100.0% |
| **value correct — band network** | **94.0%** |
| value correct — app (network, VLM value when no reading) | 94.0% |
| value correct — VLM alone | 46.3% |
| exact band sequence | 91.9% |
| band count | 96.8% |
| readings with a warning | 268 (94%) |
| value correct without / with a warning | 100.0% / 93.7% |

## By body

| group | n | value (network) | sequence |
|---|---|---|---|
| other | 285 | 94.0% | 91.9% |

## By background

| group | n | value (network) | sequence |
|---|---|---|---|
| ozcan | 285 | 94.0% | 91.9% |

## Colour recall (sequence alignment)

| colour | n | recall |
|---|---|---|
| gold | 281 | 98.2% |
| brown | 201 | 95.5% |
| red | 184 | 97.8% |
| black | 142 | 95.8% |
| orange | 74 | 100.0% |
| green | 67 | 94.0% |
| yellow | 61 | 100.0% |
| violet | 50 | 100.0% |
| gray | 47 | 80.9% |
| blue | 42 | 92.9% |
| white | 8 | 100.0% |
| silver | 6 | 100.0% |

## Confidence calibration

| confidence | n | value correct |
|---|---|---|
| 0.0–0.5 | 5 | 0.0% |
| 0.5–0.7 | 9 | 77.8% |
| 0.7–0.9 | 31 | 87.1% |
| 0.9–1.0 | 240 | 97.5% |

## Warnings

| warning | n |
|---|---|
| rezystor sfotografowany pod dużym kątem | 30 |
| zdjęcie rezystora jest nieostre | 29 |
| rezystor ma na zdjęciu tylko 47 px długości | 13 |
| rezystor ma na zdjęciu tylko 54 px długości | 11 |
| rezystor ma na zdjęciu tylko 51 px długości | 11 |
| rezystor ma na zdjęciu tylko 53 px długości | 11 |
| rezystor ma na zdjęciu tylko 52 px długości | 10 |
| rezystor ma na zdjęciu tylko 57 px długości | 8 |
| rezystor ma na zdjęciu tylko 49 px długości | 7 |
| rezystor ma na zdjęciu tylko 59 px długości | 7 |
| rezystor ma na zdjęciu tylko 55 px długości | 7 |
| rezystor ma na zdjęciu tylko 48 px długości | 7 |
| rezystor ma na zdjęciu tylko 60 px długości | 7 |
| rezystor ma na zdjęciu tylko 58 px długości | 6 |
| rezystor ma na zdjęciu tylko 65 px długości | 6 |
| rezystor ma na zdjęciu tylko 64 px długości | 5 |
| odczyt kolorów pasków jest niepewny | 5 |
| rezystor ma na zdjęciu tylko 50 px długości | 5 |
| rezystor ma na zdjęciu tylko 106 px długości | 5 |
| rezystor ma na zdjęciu tylko 83 px długości | 5 |
| rezystor ma na zdjęciu tylko 137 px długości | 4 |
| rezystor ma na zdjęciu tylko 73 px długości | 4 |
| rezystor ma na zdjęciu tylko 43 px długości | 4 |
| rezystor ma na zdjęciu tylko 84 px długości | 4 |
| rezystor ma na zdjęciu tylko 85 px długości | 4 |
| rezystor ma na zdjęciu tylko 40 px długości | 4 |
| rezystor ma na zdjęciu tylko 141 px długości | 4 |
| rezystor ma na zdjęciu tylko 70 px długości | 4 |
| rezystor ma na zdjęciu tylko 114 px długości | 3 |
| rezystor ma na zdjęciu tylko 71 px długości | 3 |
| rezystor ma na zdjęciu tylko 42 px długości | 3 |
| rezystor ma na zdjęciu tylko 79 px długości | 3 |
| rezystor ma na zdjęciu tylko 103 px długości | 3 |
| rezystor ma na zdjęciu tylko 107 px długości | 3 |
| rezystor ma na zdjęciu tylko 69 px długości | 3 |
| rezystor ma na zdjęciu tylko 139 px długości | 3 |
| rezystor ma na zdjęciu tylko 86 px długości | 3 |
| rezystor ma na zdjęciu tylko 61 px długości | 2 |
| rezystor ma na zdjęciu tylko 63 px długości | 2 |
| rezystor ma na zdjęciu tylko 142 px długości | 2 |
| rezystor ma na zdjęciu tylko 66 px długości | 2 |
| rezystor ma na zdjęciu tylko 36 px długości | 2 |
| rezystor ma na zdjęciu tylko 45 px długości | 2 |
| rezystor ma na zdjęciu tylko 120 px długości | 2 |
| rezystor ma na zdjęciu tylko 95 px długości | 2 |
| rezystor ma na zdjęciu tylko 134 px długości | 2 |
| rezystor ma na zdjęciu tylko 136 px długości | 2 |
| rezystor ma na zdjęciu tylko 128 px długości | 2 |
| rezystor ma na zdjęciu tylko 93 px długości | 2 |
| rezystor ma na zdjęciu tylko 124 px długości | 2 |
| rezystor ma na zdjęciu tylko 62 px długości | 2 |
| rezystor ma na zdjęciu tylko 46 px długości | 2 |
| rezystor ma na zdjęciu tylko 77 px długości | 2 |
| rezystor ma na zdjęciu tylko 96 px długości | 2 |
| rezystor ma na zdjęciu tylko 92 px długości | 2 |
| rezystor ma na zdjęciu tylko 44 px długości | 2 |
| rezystor ma na zdjęciu tylko 98 px długości | 2 |
| rezystor ma na zdjęciu tylko 91 px długości | 2 |
| rezystor ma na zdjęciu tylko 56 px długości | 2 |
| rezystor ma na zdjęciu tylko 68 px długości | 2 |
| rezystor ma na zdjęciu tylko 82 px długości | 1 |
| rezystor ma na zdjęciu tylko 122 px długości | 1 |
| rezystor ma na zdjęciu tylko 67 px długości | 1 |
| rezystor ma na zdjęciu tylko 38 px długości | 1 |
| rezystor ma na zdjęciu tylko 97 px długości | 1 |
| rezystor ma na zdjęciu tylko 123 px długości | 1 |
| rezystor ma na zdjęciu tylko 110 px długości | 1 |
| rezystor ma na zdjęciu tylko 72 px długości | 1 |
| rezystor ma na zdjęciu tylko 101 px długości | 1 |
| rezystor ma na zdjęciu tylko 115 px długości | 1 |
| rezystor ma na zdjęciu tylko 105 px długości | 1 |
| rezystor ma na zdjęciu tylko 132 px długości | 1 |
| rezystor ma na zdjęciu tylko 99 px długości | 1 |
| rezystor ma na zdjęciu tylko 121 px długości | 1 |
| rezystor ma na zdjęciu tylko 78 px długości | 1 |
| rezystor ma na zdjęciu tylko 90 px długości | 1 |
| rezystor ma na zdjęciu tylko 41 px długości | 1 |
| rezystor ma na zdjęciu tylko 140 px długości | 1 |
| rezystor ma na zdjęciu tylko 117 px długości | 1 |
| rezystor ma na zdjęciu tylko 102 px długości | 1 |
| rezystor ma na zdjęciu tylko 104 px długości | 1 |
| rezystor ma na zdjęciu tylko 147 px długości | 1 |
| rezystor ma na zdjęciu tylko 113 px długości | 1 |
| rezystor ma na zdjęciu tylko 144 px długości | 1 |
| rezystor ma na zdjęciu tylko 89 px długości | 1 |
| rezystor ma na zdjęciu tylko 87 px długości | 1 |
| rezystor ma na zdjęciu tylko 116 px długości | 1 |
| rezystor ma na zdjęciu tylko 88 px długości | 1 | 
