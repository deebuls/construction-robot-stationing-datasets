# Learned deflection correction for construction-robot stationing

## 1. Goal

The paper *Enhancing Robotic Precision in Construction* (Kindle et al., RA-L 2024) compensates deflection and backlash of a long kinematic chain with a physics-based factor graph that fuses two accelerometers. This work asks a narrower question:

> Can a neural network trained on **joint states (+ IMU)** replace the physics deflection model, and does the IMU actually help it generalise to new floor conditions?

The code builds on the Hilti stationing-datasets repo (`example_handeye.py`) and reimplements the hand-eye baseline with a learned correction. It is **not** the paper's factor-graph method, which is not part of the released code.

## 2. Method

1. **Calibration.** Prism offset `t_ee_prism` is calibrated on `flat`, with the same offset used for labels and inference.
2. **Labels.** For each station, forward-kinematics prism positions are rigidly fitted to the total-station points. The leftover residual, in the base frame, is the deflection label (about 8 mm RMS before correction).
3. **Model.** An MLP ensemble (3 members) predicts a 3D correction `Δp` and a variance (heteroscedastic Gaussian, trained in mm).
4. **Stationing.** The corrected prism positions enter a GTSAM graph as position factors on `T_world_base` (Kabsch init, Levenberg-Marquardt). An optional base-accelerometer gravity ("tilt") factor uses a constant offset calibrated on `flat` (1.35°).
5. **Evaluation.** Leave-one-dataset-out (LODO) over six disturbed datasets, scored by 95% error (xy | z) on held-out evaluation points. Per dataset: 10 usable stations, 3-4 stationing points each.

Feature sets compared: `q` (joint states), `q_phys` (+ column overlaps), `q_tilt` (+ base and relative column tilt).

```bash 

for fs in q q_phys q_tilt; do
  python run_surrogate_acc_eval.py --lodo --feature-set $fs --acc-offset \
         --tilt-sigma 0.005 2>&1 | tee lodo_$fs.txt
done
```
## 3. Issues found and fixed on the way

- Labels used the URDF's nominal prism offset while inference used the calibrated one, so the correction was double-counted.
- The first tilt factor used the raw accelerometer direction. The sensor has a roughly constant 1.35° offset, which inflated z error to 13 mm. After offset calibration the factor no longer hurt.

## 4. Results (pooled over six held-out datasets, 95% error xy | z in mm)

| Model | no tilt factor | + tilt factor |
|---|---|---|
| Rigid kinematics | 17.8 \| 6.0 | 17.1 \| 4.9 |
| NN `q` | 6.1 \| **1.7** | 6.1 \| 2.2 |
| NN `q_phys` | 6.3 \| **1.7** | 6.2 \| 2.2 |
| NN `q_tilt` | **5.9** \| 2.2 | 6.0 \| 2.4 |

95% xy per dataset (NN, no tilt factor):

| Features | pallet | ortho. wood | wood left | seesaw | diagonal | outdoor |
|---|---|---|---|---|---|---|
| `q` | 5.7 | 2.9 | 7.4 | 7.9 | **2.8** | 6.2 |
| `q_tilt` | 6.0 | **1.9** | **6.7** | **5.9** | 7.0 | **3.1** |

## 5. Findings

- **A learned correction cuts error about 3x** (xy 17.8 → ~6 mm, z 6.0 → ~1.7 mm) on every held-out dataset, even from joint states alone. Most of this is a static, configuration-dependent calibration that is shared across floor conditions.
- **Overlap features add nothing** (`q_phys` ≈ `q`).
- **IMU features help on some conditions and hurt on others.** `q_tilt` is much better on `outdoor`, `seesaw` and `orthogonal_wood`, but much worse on `diagonal_wood` (2.8 → 7.0 mm). It fits seen conditions about twice as well but transfers inconsistently, which suggests the network partly recognises datasets from base tilt.
- **The base tilt factor does not help once the NN is used.** It improves the rigid model's z (6.0 → 4.9) but worsens the NN's z by about 0.5 mm, in line with the paper's ablation on the base accelerometer.

## 6. Limitations

- Ten stations per dataset, with strongly correlated points. Differences under about 1 mm are not significant, and there are no seed-variance estimates yet.
- The setup is not comparable to the paper's: here the NN trains on five datasets, stationing selection differs, and the baseline is a rigid model, not the paper's VJM.
- The paper's FG result (3.5 mm xy) is still better than any pooled number here.
- Waypoints are identical across datasets, so LODO tests new floor conditions, not new configurations.

## 7. Next steps

1. Check whether `diagonal_wood` lies outside the tilt range of the training datasets.
2. Add a `q_rel` feature set (relative column tilt only, no base tilt) and rerun LODO.
3. Make the IMU enter physically: `Δp = NN(q) + [δθ]× (p_ee − p_tip)`, using relative tilt only.
4. Move the learned model into the factor graph, with the accelerometer bias as a state and a latent variable replacing the deflection prior factor.
5. Report medians and RMS, run at least 3 seeds, and bootstrap over stations.
