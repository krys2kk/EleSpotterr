# data

Some notes on this resistor dataset.

## Source

This dataset is not ours. It is "Resistors" by barrettotte, published on Kaggle
(version 2, 2023-11-08) under the MIT license (see `LICENSE`):
https://www.kaggle.com/datasets/barrettotte/resistors

Kaggle describes it as "Images of 4 and 5 band resistors taken with USB microscope":
1270 photos, 127 resistor values, 10 photos per value.
`train.csv` lists the band colours of every photo.

## File Naming

File name example: `5B-1K5-T1-5.jpg`

- `5B` - 5 bands
- `1K5` - 1.5K ohm
- `T1` - 1% tolerance
- `5` - fifth sample

## Variation

leg orientation:
- straight
- bent

backgrounds:
- wooden desk
- white paper
- yellow notepad
- book page
- book cover

### 4 band (tan) - 67 values

2 * 5 = 10 images per value * 67 values = 670 images

| Done | Ohms    | Tolerance | File Prefix | Bands |
| ---- | ------- | --------- | ----------- | ----- |
| x    | 1       | 5%        | 4B-1R-T5    | black, brown, black, gold |
| x    | 1.2     | 5%        | 4B-1R2-T5   | brown, red, gold, gold |
| x    | 1.5     | 5%        | 4B-1R5-T5   | brown, green, gold, gold |
| x    | 1.8     | 5%        | 4B-1R8-T5   | brown, grey, gold, gold |
| x    | 2.2     | 5%        | 4B-2R2-T5   | red, red, gold, gold |
| x    | 2.7     | 5%        | 4B-2R7-T5   | red, violet, gold, gold |
| x    | 3.3     | 5%        | 4B-3R3-T5   | orange, orange, gold, gold |
| x    | 3.9     | 5%        | 4B-3R9-T5   | orange, white, gold, gold |
| x    | 4.3     | 5%        | 4B-4R3-T5   | yellow, orange, gold, gold |
| x    | 4.7     | 5%        | 4B-4R7-T5   | yellow, violet, gold, gold |
| x    | 5.1     | 5%        | 4B-5R1-T5   | green, brown, gold, gold |
| x    | 5.6     | 5%        | 4B-5R6-T5   | green, blue, gold, gold |
| x    | 8.2     | 5%        | 4B-8R2-T5   | grey, red, gold, gold |
| x    | 10      | 5%        | 4B-10R-T5   | brown, black, black, gold |
| x    | 12      | 5%        | 4B-12R-T5   | brown, red, black, gold |
| x    | 18      | 5%        | 4B-18R-T5   | brown, grey, black, gold |
| x    | 22      | 5%        | 4B-22R-T5   | red, red, black, gold |
| x    | 23      | 5%        | 4B-23R-T5   | red, orange, black, gold |
| x    | 27      | 5%        | 4B-27R-T5   | red, violet, black, gold |
| x    | 33      | 5%        | 4B-33R-T5   | orange, orange, black, gold |
| x    | 39      | 5%        | 4B-39R-T5   | orange, white, black, gold |
| x    | 47      | 5%        | 4B-47R-T5   | yellow, violet, black, gold |
| x    | 68      | 5%        | 4B-68R-T5   | blue, grey, black, gold |
| x    | 82      | 5%        | 4B-82R-T5   | grey, red, black, gold |
| x    | 100     | 5%        | 4B-100R-T5  | brown, black, brown, gold |
| x    | 150     | 5%        | 4B-150R-T5  | brown, green, brown, gold | 
| x    | 180     | 5%        | 4B-180R-T5  | brown, grey, brown, gold |
| x    | 220     | 5%        | 4B-220R-T5  | red, red, brown, gold |
| x    | 270     | 5%        | 4B-270R-T5  | red, violet, brown, gold |
| x    | 330     | 5%        | 4B-330R-T5  | orange, orange, brown, gold |
| x    | 390     | 5%        | 4B-390R-T5  | orange, white, brown, gold |
| x    | 560     | 5%        | 4B-560R-T5  | green, blue, brown, gold |
| x    | 680     | 5%        | 4B-680R-T5  | blue, grey, brown, gold |
| x    | 820     | 5%        | 4B-820R-T5  | grey, red, brown, gold |
| x    | 1000    | 5%        | 4B-1K-T5    | brown, black, red, gold |
| x    | 1200    | 5%        | 4B-1K2-T5   | brown, red, red, gold |
| x    | 1500    | 5%        | 4B-1K5-T5   | brown, green, red, gold |
| x    | 1800    | 5%        | 4B-1K8-T5   | brown, grey, red, gold |
| x    | 2200    | 5%        | 4B-2K2-T5   | red, red, red, gold |
| x    | 2700    | 5%        | 4B-2K7-T5   | red, violet, red, gold |
| x    | 3300    | 5%        | 4B-3K3-T5   | orange, orange, red, gold |
| x    | 3900    | 5%        | 4B-3K9-T5   | orange, white, red, gold |
| x    | 4700    | 5%        | 4B-4K7-T5   | yellow, violet, red, gold |
| x    | 5600    | 5%        | 4B-5K6-T5   | green, blue, red, gold |
| x    | 8200    | 5%        | 4B-8K2-T5   | grey, red, red, gold |
| x    | 12000   | 5%        | 4B-12K-T5   | brown, red, orange, gold |
| x    | 15000   | 5%        | 4B-15K-T5   | brown, green, orange, gold |
| x    | 18000   | 5%        | 4B-18K-T5   | brown, grey, orange, gold |
| x    | 22000   | 5%        | 4B-22K-T5   | red, red, orange, gold |
| x    | 27000   | 5%        | 4B-27K-T5   | red, violet, orange, gold |
| x    | 33000   | 5%        | 4B-33K-T5   | orange, orange, orange, gold |
| x    | 47000   | 5%        | 4B-47K-T5   | yellow, violet, orange, gold |
| x    | 56000   | 5%        | 4B-56K-T5   | green, blue, orange, gold |
| x    | 68000   | 5%        | 4B-68K-T5   | blue, grey, orange, gold |
| x    | 100000  | 5%        | 4B-100K-T5  | brown, black, yellow, gold |
| x    | 120000  | 5%        | 4B-120K-T5  | brown, red, yellow, gold |
| x    | 180000  | 5%        | 4B-180K-T5  | brown, grey, yellow, gold |
| x    | 220000  | 5%        | 4B-220K-T5  | red, red, yellow, gold |
| x    | 270000  | 5%        | 4B-270K-T5  | red, violet, yellow, gold |
| x    | 330000  | 5%        | 4B-330K-T5  | orange, orange, yellow, gold |
| x    | 390000  | 5%        | 4B-390K-T5  | orange, white, yellow, gold |
| x    | 470000  | 5%        | 4B-470K-T5  | yellow, violet, yellow, gold |
| x    | 560000  | 5%        | 4B-560K-T5  | green, blue, yellow, gold |
| x    | 680000  | 5%        | 4B-680K-T5  | blue, grey, yellow, gold |
| x    | 820000  | 5%        | 4B-820K-T5  | grey, red, yellow, gold |
| x    | 1000000 | 5%        | 4B-1M-T5    | brown, black, green, gold |
| x    | 2200000 | 5%        | 4B-2M2-T5   | red, red, green, gold |

### 5 band (blue) - 60 values

2 * 5 = 10 images per value * 60 values = 600 images

| Done | Ohms    | Tolerance | File Prefix | Bands |
| ---- | ------- | --------- | ----------- | ----- |
| x    | 1       | 1%        | 5B-1R-T1    | brown, black, black, silver, brown |
| x    | 1.5     | 1%        | 5B-1R5-T1   | brown, green, black, silver, brown |
| x    | 2.2     | 1%        | 5B-2R2-T1   | red, red, black, silver, brown |
| x    | 3.3     | 1%        | 5B-3R3-T1   | orange, orange, black, silver, brown |
| x    | 4.7     | 1%        | 5B-4R7-T1   | yellow, violet, black, silver, brown |
| x    | 5.1     | 1%        | 5B-5R1-T1   | green, brown, black, silver, brown |
| x    | 10      | 1%        | 5B-10R-T1   | brown, black, black, gold, brown |
| x    | 20      | 1%        | 5B-20R-T1   | red, black, black, gold, brown |
| x    | 22      | 1%        | 5B-22R-T1   | red, red, black, gold, brown |
| x    | 33      | 1%        | 5B-33R-T1   | orange, orange, black, gold, brown |
| x    | 47      | 1%        | 5B-47R-T1   | yellow, violet, black, gold, brown |
| x    | 51      | 1%        | 5B-51R-T1   | green, brown, black, gold, brown |
| x    | 100     | 1%        | 5B-100R-T1  | brown, black, black, black, brown |
| x    | 120     | 1%        | 5B-120R-T1  | brown, red, black, black, brown |
| x    | 150     | 1%        | 5B-150R-T1  | brown, green, black, black, brown |
| x    | 200     | 1%        | 5B-200R-T1  | red, black, black, black, brown |
| x    | 220     | 1%        | 5B-220R-T1  | red, red, black, black, brown |
| x    | 240     | 1%        | 5B-240R-T1  | red, yellow, black, black, brown |
| x    | 270     | 1%        | 5B-270R-T1  | red, violet, black, black, brown |
| x    | 300     | 1%        | 5B-300R-T1  | orange, black, black, black, brown |
| x    | 330     | 1%        | 5B-330R-T1  | orange, orange, black, black, brown |
| x    | 470     | 1%        | 5B-470R-T1  | yellow, violet, black, black, brown |
| x    | 510     | 1%        | 5B-510R-T1  | green, brown, black, black, brown |
| x    | 560     | 1%        | 5B-560R-T1  | green, blue, black, black, brown |
| x    | 680     | 1%        | 5B-680R-T1  | blue, grey, black, black, brown |
| x    | 820     | 1%        | 5B-820R-T1  | grey, red, black, black, brown |
| x    | 1000    | 1%        | 5B-1K-T1    | brown, black, black, brown, brown |
| x    | 1200    | 1%        | 5B-1K2-T1   | brown, red, black, brown, brown |
| x    | 1500    | 1%        | 5B-1K5-T1   | brown, green, black, brown, brown |
| x    | 2000    | 1%        | 5B-2K-T1    | red, black, black, brown, brown |
| x    | 2200    | 1%        | 5B-2K2-T1   | red, red, black, brown, brown |
| x    | 2400    | 1%        | 5B-2K4-T1   | red, yellow, black, brown, brown |
| x    | 2700    | 1%        | 5B-2K7-T1   | red, violet, black, brown, brown |
| x    | 3000    | 1%        | 5B-3K-T1    | orange, black, black, brown, brown |
| x    | 3300    | 1%        | 5B-3K3-T1   | orange, orange, black, brown, brown |
| x    | 4700    | 1%        | 5B-4K7-T1   | yellow, violet, black, brown, brown |
| x    | 5100    | 1%        | 5B-5K1-T1   | green, brown, black, brown, brown |
| x    | 6800    | 1%        | 5B-6K8-T1   | blue, grey, black, brown, brown |
| x    | 9100    | 1%        | 5B-9K1-T1   | white, brown, black, brown, brown |
| x    | 10000   | 1%        | 5B-10K-T1   | brown, black, black, red, brown |
| x    | 15000   | 1%        | 5B-15K-T1   | brown, green, black, red, brown |
| x    | 20000   | 1%        | 5B-20K-T1   | red, black, black, red, brown |
| x    | 22000   | 1%        | 5B-22K-T1   | red, red, black, red, brown |
| x    | 30000   | 1%        | 5B-30K-T1   | orange, black, black, red, brown |
| x    | 33000   | 1%        | 5B-33K-T1   | orange, orange, black, red, brown |
| x    | 47000   | 1%        | 5B-47K-T1   | yellow, violet, black, red, brown |
| x    | 51000   | 1%        | 5B-51K-T1   | green, brown, black, red, brown |
| x    | 68000   | 1%        | 5B-68K-T1   | blue, grey, black, red, brown |
| x    | 100000  | 1%        | 5B-100K-T1  | brown, black, black, orange, brown |
| x    | 150000  | 1%        | 5B-150K-T1  | brown, green, black, orange, brown |
| x    | 200000  | 1%        | 5B-200K-T1  | red, black, black, orange, brown |
| x    | 220000  | 1%        | 5B-220K-T1  | red, red, black, orange, brown |
| x    | 300000  | 1%        | 5B-300K-T1  | orange, black, black, orange, brown |
| x    | 330000  | 1%        | 5B-330K-T1  | orange, orange, black, orange, brown |
| x    | 390000  | 1%        | 5B-390K-T1  | orange, white, black, orange, brown |
| x    | 470000  | 1%        | 5B-470K-T1  | yellow, violet, black, orange, brown |
| x    | 680000  | 1%        | 5B-680K-T1  | blue, grey, black, orange, brown |
| x    | 1000000 | 1%        | 5B-1M-T1    | brown, black, black, yellow, brown |
| x    | 2200000 | 1%        | 5B-2M2-T1   | red, red, black, yellow, brown |
| x    | 4700000 | 1%        | 5B-4M7-T1   | yellow, violet, black, yellow, brown |

## Missing Samples

- 0 ohm resistors exist, but the ones I have only have 1 band. In my opinion, this is an edge case not worth pursuing.
- 4 band resistors with a silver band
- 6 band resistors
