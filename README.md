# GI40-RI: robustness analyses (Python)

Python code for the additional robustness analyses (Tables 2–5) of the paper **“Assessing Green Industry 4.0 Readiness in Polish Enterprises: Development and Validation of a Multidimensional Index Using Firm-Level Survey Data”** (submitted to the *Journal of Industrial Information Integration*).

The Green Industry 4.0 Readiness Index (GI40-RI) is a firm-level composite of six sub-dimensions, each scored 0–100 from items of Flash Eurobarometer 486:

- D1 Digital technology adoption
- D2 Green and environmental practices
- D3 Organizational and strategic readiness
- D4 Human capital and skills
- D5 Circular economy and resource efficiency
- D6 Supply chain and market integration

The reference index is their equally weighted mean. It is computed from real survey responses of 426 Polish enterprises, 92 of them in manufacturing. The main index and Figs. 2–9 of the paper come from the authors' MATLAB code, which is archived on Zenodo: https://doi.org/10.5281/zenodo.21703436

## What the script does

| Table | Question it answers |
|---|---|
| 2 | Do the main results hold when only the 92 manufacturing firms are analysed? |
| 3 | Is the six-dimension structure justified, given the overlap of D2 and D5 and the weaker D4 and D6? |
| 4 | Do the predictive and classification results depend on the assumed measurement error (noise SD 0–15 points and the reliability-based SEM)? |
| 5 | How do readiness classes change when sample quartiles are replaced by EU27 manufacturing quartiles or fixed scale points? |

It also computes the class-stability statistics quoted in the paper: Monte Carlo bands, and agreement of classes under linear, geometric, Mazziotta–Pareto and weakest-link aggregation.

## Data

The script reads two processed files built from Flash Eurobarometer 486:

- `data.csv`: Polish enterprises, n = 426
- `data_EU27_manufacturing.csv`: EU27 manufacturing firms, n = 1,989

Both are available in the Zenodo record above. The original microdata are distributed by GESIS (ZA7637, version 2.0.0, https://doi.org/10.4232/1.13639) and are not included in this repository.

## Usage

```bash
pip install -r requirements.txt
python gi40ri_robustness.py --data data.csv --eu data_EU27_manufacturing.csv --out results
```

The script writes the following files to `results/` and prints the statistics reported in the paper:

- `table2_manufacturing_subsample.csv`
- `table3_alternative_structures.csv`
- `table4_noise_sensitivity.csv`
- `table5_threshold_alternatives.csv`
- `class_stability.csv`

All random seeds are fixed, so the tables are reproduced exactly. Table 4 (10 noise draws × 5-fold cross-validation at eight noise levels) takes about two minutes.

## Citation

Please cite the paper (full reference will be added on publication) and the data:

European Commission, Brussels (2022). *Flash Eurobarometer 486 (SMEs, Start-ups, Scale-ups and Entrepreneurship)*. GESIS, Cologne. ZA7637 Data file Version 2.0.0, https://doi.org/10.4232/1.13639

## License

MIT License (see `LICENSE`). The survey data remain subject to the GESIS terms of use.
