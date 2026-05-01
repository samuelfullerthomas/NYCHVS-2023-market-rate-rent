# NYCHVS 2023 Market-Rate Rent Gap

Small Python project to analyze the gap between market-rate rents paid by incumbent tenants and recent movers, using the 2023 NYC Housing and Vacancy Survey (NYCHVS) Public Use File.

## What this script does

The script in `nychvs2023_market_rent_gap.py`:

- Loads NYCHVS 2023 data from `nychvs-data/`
- Reproduces published validation medians
- Computes citywide rent gap statistics between incumbents and recent movers
- Produces multiple rent-gap slices (borough, bedrooms, building age, building size)
- Prints a full text report to stdout and can also write it to a file

## Project structure

- `nychvs2023_market_rent_gap.py`: main analysis script
- `nychvs-data/`: input CSV files
- `results/`: optional output reports
- `charts/`: generated HTML charts

## Requirements

- Python 3.10+
- Dependencies in `requirements.txt`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Default data location (`./nychvs-data`):

```bash
python3 nychvs2023_market_rent_gap.py
```

Custom data directory:

```bash
python3 nychvs2023_market_rent_gap.py --data-dir /path/to/csvs
```

Write report to file:

```bash
python3 nychvs2023_market_rent_gap.py --out results/local_results.txt
```

Use both custom data directory and output file:

```bash
python3 nychvs2023_market_rent_gap.py --data-dir ./nychvs-data --out results/local_results.txt
```

## Input data files expected

At minimum, the script expects these files in the data directory:

- `allunits_puf_23.csv`
- `occupied_puf_23.csv`

## Notes

- The analysis relies on weighted medians and replicate weights from NYCHVS.
- Existing sample output in `results/` can be used as a reference.
