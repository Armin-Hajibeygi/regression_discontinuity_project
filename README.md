# Kickstarter Regression Discontinuity Analysis

Regression discontinuity design (RDD) examining how barely reaching a Kickstarter funding goal affects a creator's operational momentum, measured as the delay (in days) before launching their next campaign.

## Data

Raw Kickstarter CSVs are merged and deduplicated by `data.py` into a single `kickstarter_data.csv`.

## Analysis (`main.py`)

- **Running variable:** funding ratio (`usd_pledged / goal`), centered at 1.0.
- **Treatment:** project reached its funding goal (ratio ≥ 1.0).
- **Outcome:** days between a campaign's deadline and the creator's next campaign launch.
- **Bandwidth:** ±0.20 around the cutoff.
- Two local linear regressions (baseline and with log-goal covariate), clustered by creator.

### Output

| File | Description |
|---|---|
| `Figure_A1_RD_Plot.png` | Binned scatter plot with separate linear fits above/below the cutoff |
| `Figure_A2_Density_Plot.png` | McCrary-style density histogram for manipulation testing |

## Quickstart

```bash
pip install -r requirements.txt
python data.py      # merge raw CSVs → kickstarter_data.csv
python main.py      # run RDD analysis and generate figures
```
