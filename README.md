# ANOM_Discriminator_SimpleNet

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `monitoring.anomaly_ood` |
| Learning paradigm (method) | self_supervised (synthetic feature anomalies) |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36: Fashion classes normal, letters anomalous |
| Verdict | **pass** - converged, AUROC above 0.6 |
| Metric | AUROC = **0.9387** (reference: chance / trivial baseline = 0.5) |
| Training loss, first 10 % → last 10 % | 0.37221 → 0.00389 |
| Compute | 0.028 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

SimpleNet (Liu et al. 2023): layer2 + layer3 (3x3 local aggregation), linear feature adaptor, Gaussian feature noise (std 0.5 x feature std) as synthetic anomalies, 2-layer discriminator with truncated L1 (th 0.5); score = max over positions of -D; normal train 7433, test 6699 (4848 anomalies); steps 3000; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ind_anom.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ind_anom.py --model simplenet
python - <<'EOF'
import json; print(json.load(open("runs/ua_simplenet/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
