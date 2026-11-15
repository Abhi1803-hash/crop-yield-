# Data

| File | Rows | What it is | Source |
|---|---|---|---|
| `crop_yield.csv` | 19,689 | State-wise area, production, yield, rainfall, fertilizer and pesticide, 1997–2020 (main study data) | Crop Yield in Indian States, Mendeley Data V2, DOI [10.17632/ncw2vbcgnk.2](https://doi.org/10.17632/ncw2vbcgnk.2) |
| `allcrops.csv` | 3,481 | Official state-wise area, production and yield of all crops, 2021-22 to 2025-26 (external validation) | Ministry of Agriculture & Farmers Welfare (DES), "Crop Profile: State-wise Area, Production & Yield of All Crops 2021-22 to 2025-26" |
| `ext_train.csv` | 19,144 | Harmonised 1997–2019 training set for the external validation | built by `code/harmonise.py` from the two files above |
| `ext_test.csv` | 2,667 | Harmonised 2021-22 onwards test set (DES) | built by `code/harmonise.py` |

The two source files are redistributed unchanged with attribution; please cite the original sources (and check their licences) when you reuse them.
The scripts read the CSVs from the folder they are run in, so copy them next to the code first:

```bash
cd RG_LIME_supplementary/code
cp ../data/*.csv .
```
