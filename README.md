# WellCheck national run

Runs WellCheck's frozen model on every US state to predict, for each 2020 census block, how many homes are on a
private well, next to EPA's 2020 block estimate (Murray, Hall & Riveros-Iregui 2025, *Water Research* 276).

Part of WellCheck, a student project that finds homes on untested private wells: https://github.com/ROROK20/wellcheck

## Status

**These are unvalidated predictions.** The model was trained on permitted-well records from three North Carolina
counties (Mecklenburg, Wake, Buncombe). It is checked only where public well records exist; everywhere else the
numbers are a model's guess, not a count. Known biases: training labels miss unrecorded wells, so predicted
probabilities run low; building outlines include some outbuildings and miss some homes; apartment buildings count once.

Checks so far (house level, against permitted-well records; precision is a lower bound because unrecorded wells count
as "no well"). One national cutoff (0.199, chosen on the leave-one-county-out results), compared with EPA's block
estimate (a home counts as a well home where EPA's block share is at least 50%):

| County | How it was held out | Model F1 | EPA F1 | Model AUC | EPA AUC |
|---|---|---|---|---|---|
| Mecklenburg, NC | left out of training | 0.218 | 0.232 | 0.90 | 0.59 |
| Wake, NC | left out of training | 0.312 | 0.231 | 0.92 | 0.75 |
| Buncombe, NC | left out of training | 0.331 | 0.338 | 0.82 | 0.70 |
| Guilford, NC | never used, frozen model | 0.294 | 0.304 | 0.89 | 0.76 |
| Chatham, NC | never used, frozen model | 0.518 | 0.529 | 0.79 | 0.73 |
| Randolph, NC | never used, frozen model | 0.586 | 0.607 | 0.81 | 0.76 |
| Hamilton, IN | never used, frozen model | 0.349 | 0.318 | 0.91 | 0.74 |

The model ranks homes better than EPA's block estimate in every county, in two states (AUC); at one fixed cutoff its F1 is
about the same as EPA's.

## What runs

One GitHub Actions job per state (CA, FL and TX are split into strips of counties). Each job:

1. streams the state's public inputs: Overture Maps building outlines (release 2026-11-18.0; only each outline's
   centroid and area are kept), Census TIGER/Line 2024 blocks and incorporated places, EPA's community water system
   service areas (SAB v3), and EPA's 2020 block well estimates (`epa/`, four columns per block);
2. keeps house-size buildings (400 to 10,000 sq ft, not classed as clearly non-residential) and builds 9 features:
   in a water service area, signed distance to the service-area edge, EPA block well share, EPA probability of public
   water, urban block, outside every incorporated place, house-size buildings within 500 ft and 1,500 ft, outline area;
3. scores each building with the frozen LightGBM model (`model/nationwide/model/`; the worker refuses a model file
   whose SHA-256 doesn't match `model_meta.json`);
4. writes block-level totals only: housing units, EPA's estimated well households, buildings scored and predicted
   well households. **Values from 1 to 4 are shown as "<5". No building- or address-level row is ever written.**

Code: `model/nationwide/` (`run_state.py` runs one state; `stream_state.py` streams its inputs; `national.py` holds the
features and block totals). Tests: `model/nationwide/tests/`.

## Run it

Actions → national → Run workflow (blank = all states). Locally:

```bash
pip install -r model/nationwide/requirements-worker.txt
gunzip -k epa/epa_well_estimates_2020_blocks_10.csv.gz && mkdir -p epa_csv && mv epa/*_10.csv epa_csv/
python model/nationwide/run_state.py DE work epa_csv out model/nationwide/model
```

## License

MIT. Input data: Overture Maps (ODbL / CDLA, per theme), US Census Bureau and US EPA (public domain).
