# TpMT: estimating waking-equivalent time from EEG

**Current analysis (V20 V10).** Use these results for **Figure 4 and Supplementary Figure S2**. The original Zhang/Kumral analysis in `code/` and `data/core/` is retained for comparison. The two versions use different models. Do not substitute the earlier predictions for these estimates.

## Check the results without downloading raw EEG

- [33 recording totals](Kumral_v2_records.csv) · [27,750 five-second windows](Kumral_v2_windows.csv) · [Column definitions, provenance and CC BY 4.0 attribution](Kumral_v2_README.md)
- Run `python3 Kumral_v2_export.py --check` from this directory. The check uses the standard library. Recording 035 has 6,725 usable seconds. Summing the calibrated rate gives **32.69 waking-equivalent minutes**, or 22.37 minutes with additional stage weighting. Neither is a measured dream duration.
- The classifier distinguished alert waking and deep propofol sedation with 94.1% balanced accuracy across 32 held-out participants. This is not duration accuracy. The sleep calibration uses 18 reports and was evaluated on 15 other recordings.

## Use the fitted model or rebuild the study

Download the repository and extract [the reproduction kit](TpMT_EEG_v2_reproduction.zip) **in the repository root**. The new directories `tphen_v2/` and `comparison/` should sit beside `data/`. The archive includes its own detailed guide, fitted coefficients, evaluation tables, data sources and checksums. It adds no raw EEG, individual anesthesia records or rendered figures.

```sh
unzip TpMT_EEG_v2_reproduction.zip
shasum -a 256 -c SHA256SUMS.txt
python3.12 -m venv .venv-v2
source .venv-v2/bin/activate
python -m pip install -r tphen_v2/requirements.txt
python -m unittest tphen_v2.ordinal.test_readout tphen_v2.ordinal.tononi.test_run
python -m tphen_v2.ordinal.predict_sleep my_record.edf --out new_sleep
```

See `tphen_v2/QUICKSTART.md` for input formats, `tphen_v2/REPRODUCE.md` for training and `tphen_v2/DATA_CARD.md` for data-use conditions. The scripts retain their historical output names: `FigureS2.png` corresponds to Figure 4, and `FigureS3.png` to Supplementary Figure S2. Research use only; the method does not establish the presence or absence of consciousness.
