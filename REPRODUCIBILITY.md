# Reproduce the EEG estimates

## Check the numbers (no signal downloads)

Run `python3 Kumral_v2_export.py --check` in the repository root. Verify that 33 records and 27,750 windows give 136,160 usable seconds. Recording 035 contributes 1,961.58 s of waking-equivalent time and 1,342.45 s after stage weighting. The separate screen-time reference is 770 s. [Definitions](Kumral_v2_README.md).

## Score EEG

Start with a clean download and follow the [setup instructions](README.md). Use a fresh output directory. `python -m tphen_v2.ordinal.predict_sleep my_record.edf --out new_sleep` needs no stage labels or reports. Supply a stage CSV with `--stages my_stages.csv` for the additional stage-weighted proxy. See `tphen_v2/QUICKSTART.md` for electrode requirements, units and epoch alignment. Inspect `summary.json` and `trajectory.csv`.

## Rebuild and evaluate

1. Extract [the kit](TpMT_EEG_v2_reproduction.zip) at the repository root. Check its internal files with `shasum -a 256 -c SHA256SUMS.txt`.
2. Read `tphen_v2/DATA_CARD.md` and [source terms](THIRD_PARTY_NOTICES.md). Follow `tphen_v2/REPRODUCE.md` in order, including the study-specific acquisition steps. A full rebuild needs approximately 80 GB and separate access to source recordings.
3. Run `python fetch_kumral_inputs.py` for the three reference tables used for alignment, stage predictions, splits and report-based calibration. Use `python fetch_kumral_inputs.py --check` for offline verification.
4. After fitting and evaluating, compare `tphen_v2/ordinal/metrics.csv` (scalar, test), `tphen_v2/ordinal/dose_test.csv` and `tphen_v2/results/test_metrics.csv` with [the reported results](DATA_AND_MODELS.md). Use the [export script](Kumral_v2_export.py) to regenerate both public tables.
5. Generate plots locally after preparing their inputs. For Figure 4 run `python -m tphen_v2.ordinal.figure_s2` (output `FigureS2.png`); for Supplementary Figure S2 run `python -m tphen_v2.figure` (output `FigureS3.png`). Files are written under `tphen_v2/output/pdf/`.

The public tables suffice to check integrals, not to rebuild raw-signal features. No raw waveforms or rendered plots are supplied.
