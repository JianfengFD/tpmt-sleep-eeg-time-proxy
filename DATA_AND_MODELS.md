# Data and models

## Reference states

DOSE-I provides alert waking and deep propofol sedation. We split by participant, using 72 for training (7,578 windows) and 32 for evaluation (2,873 windows). We excluded five other participants from the split. Deep sedation is a lower reference, not a verified absence of experience.

The fitted logistic model combines 40 repetition and scaling features with 25 amplitude, spectral and cross-channel features. Its five-second score `r` is continuous. Thresholding it at 0.5 gives participant-averaged recalls of 95.3% for waking and 92.9% for deep sedation (balanced accuracy 94.1%, participant bootstrap 95% interval 91.0–96.8%). See `tphen_v2/results/test_metrics.csv` and `tphen_v2/results/equation.json` in [the kit](TpMT_EEG_v2_reproduction.zip).

## Waking-equivalent time

The calibrated rate is `f_bar = sigmoid(6*(logit(r)-0.5))`, with the endpoints fixed by continuity. Summing `5*f_bar` gives seconds of waking-equivalent time. One minute of alert waking contributes 56.66 s on average; a minute under deep sedation contributes 3.25 s. The rate uses EEG only. Its input derivations are Fp2−Fp1 and Fz−F7, processed at 100 Hz. See `tphen_v2/ordinal/readout.json`.

## Sleep estimates

Kumral: 18 training recordings from ten participants and 15 test recordings from six others. The separate dream proxy also multiplies each contribution by a recall weight based on the predicted 30 s sleep stage. GSSC estimates the stage, not the time rate. Six estimates of the screen time of each report supply an indirect calibration target, not ground truth. On the test set Pearson correlations with that target are 0.143 for total waking-equivalent time and 0.196 for the weighted proxy. See [the recording table](Kumral_v2_records.csv) and [definitions](Kumral_v2_README.md).

For the source inventory, dataset coverage, independent checks, limitations and units, consult `tphen_v2/DATA_CARD.md` and `tphen_v2/FINDINGS.md` in the kit. The [reproduction guide](REPRODUCIBILITY.md) covers scoring and evaluation.
