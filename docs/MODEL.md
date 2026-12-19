# Model description

This note summarizes the physics and the data-generation set-up implemented in
`matlab/` and the learning tasks in `python/`. All numerical constants and calibrated
values are in [`matlab/config/default_params.m`](../matlab/config/default_params.m),
which is the authoritative source. The article gives the full derivation and the
references.

Units in the code: length cm, current A, voltage V (results reported in kV rms),
resistance Ohm, surface conductivity S (reported in uS), ESDD/NSDD mg/cm^2.

## 1. Overall flow

```
Ambient conditions (ESDD, NSDD, T/B, RH, fog, rain, temperature, altitude, UV, age)
        |
        v
Hydrophobicity state (STRI HC1-HC7)  -->  pollution-layer surface conductivity sigma(l)
        |                                         |
Insulator geometry r(l), F, kappa  ---------------+
(Module B: FEM / capacitance ladder)              v
                     Critical flashover voltage U50  (static, generalized Obenaus/Wilkins)
                     Leakage-current waveform, flashover time (dynamic Mayr arc model)
                                                  |
                                                  v
          Static dataset / leakage-current time series / synthetic HC images
                                                  |
                                                  v
                     ML / DL surrogates, early warning, image classifiers (Python)
```

## 2. Insulator geometry (`matlab/geometry`)

The creepage path is an (r, z) polyline from the high-voltage to the earth end,
split into segments of at most `dl_max` = 0.5 cm.

* Form factor F = sum dl_i / (2 pi r_i); average diameter D_avg = sum 2 r_i dl_i / L;
  creepage factor CF = L_creep / L_arc.
* Designs: `SiR_composite`, `EPDM_composite` (long rod, alternating sheds, s/p >= 0.75),
  `porcelain_std`, `glass_std` (standard cap-and-pin disc, D ~ 255 mm, H = 146 mm),
  `porcelain_fog`, `glass_fog` (fog-type disc, D ~ 280 mm, deep ribs).
* Creepage distance follows IEC 60815-1: L = RUSCD(SPS) * U_m / sqrt(3), with RUSCD =
  22.0 / 27.8 / 34.7 / 43.3 / 53.7 mm/kV for site-pollution-severity classes a-e;
  number of discs n = max(n_min, ceil(L / L_disc)).
* Arc utilization factor kappa (arc length l = kappa x): composite
  kappa = min(1, 0.6 + 0.4 s/p); discs from rib spacing / depth.
* System voltages 34.5, 154 and 380 kV; grading rings optional at 154 / 380 kV.

## 3. Pollution-layer conductivity (`matlab/environment/layer_conductivity.m`)

sigma_i = sigma_20(ESDD_i) * f_T * w_i * g_N * k_h * eta_wet * eta_mat + sigma_rain,i

| Term | Model |
|---|---|
| Saturated layer (20 C) | sigma_20 [uS] = 369.05 ESDD + 0.42 |
| Temperature | f_T = 1 / (1 - b(theta)(theta - 20)), IEC 60507 polynomial |
| Top / bottom split | ESDD_top = 2 ESDD TB/(1+TB), ESDD_bottom = 2 ESDD/(1+TB) |
| Rain washing | ESDD_top <- ESDD_top exp(-k_wash rain); bottom surfaces sheltered |
| Wetting | w = 1 - (1 - w_RH)(1 - w_fog)(1 - w_rain), logistic w_RH with RH50 = 82 % |
| Non-soluble deposit | g_N = (NSDD / 0.1)^beta_N, beta_N = 0.45 |
| Hydrophobicity | k_h = table(HC), `prm.hc.table_k` (HC7 -> 1) |
| Material wetting efficiency | eta_mat: porcelain 1.0, glass 0.743, **SiR = EPDM = 0.331** |

## 4. Hydrophobicity dynamics (`matlab/environment/hydrophobicity_state.m`)

1. Permanent ageing: HC_p = HC0 + (HCmax - HC0)(1 - exp(-years UV a_E / tau_age)),
   with the local field-stress factor a_E from Module B.
2. Hydrophobicity transfer (silicone only): HC_t = HC_p + (7 - HC_p) exp(-t_dep / tau_tr,eff),
   tau_tr,eff = tau_tr (1 + NSDD/0.2).
3. Temporary loss under continuous wetting: HC = HC_t + (7 - HC_t) dL_wet (1 - exp(-t_wet / tau_w)).

Porcelain and glass are fully hydrophilic (HC = 7); EPDM has no transfer and ages
quickly. `env.HC_override` imposes a measured HC (used by the Bayesian calibration
and by the HC-error study).

## 5. Static critical flashover voltage (`matlab/flashover/critical_flashover.m`)

Arc of length l = kappa x in series with the residual layer resistance R_p(x):
V = A l I^(-n) + R_p(x) I.

* Obenaus criterion: V_ob(x) = (n+1)/n R_p (n A l / R_p)^(1/(n+1)); optional AC
  re-ignition criteria (Rizk, Claverie) are available, the calibrated model uses the
  Obenaus criterion on the crest value.
* Arc-root constriction resistance (Wilkins): R_c(x, I) = ln(pi r(x)/R_a) / (pi sigma(x)),
  R_a = sqrt(I / (1.45 pi)) cm; the minimum over I is found numerically.
* Critical voltage V_c = max_x V(x), smaller of the two electrode starts.
* Altitude: U = U_0 (P/P_0)^m; upper bound by the dry-arc flashover
  U_dry = 600 L / (1 + 0.25 L) kV rms (L arcing distance in m).
* Statistics: U50 with sigma = 8 %; flashover probability P_fo at service voltage.

Calibrated arc constants: AC A = 378.7, n = 0.439; DC A = 183.1, n = 0.52.

## 6. Dynamic arc model (`matlab/flashover/dynamic_flashover.m`)

* Mayr conductance dg/dt = (G_s - g)/tau, G_s = |i|^(n+1) / (A l).
* Circuit i = v(t) / (1/g + R_p(x)); arc propagation dx/dt = mu (E_p - E_arc).
* AC re-ignition is checked at every current zero; an extinguished arc restarts from
  the dry-band width x0.
* Outputs: leakage-current waveform, arc length x(t), flashover flag and time.

## 7. Calibration (`matlab/analysis/calibrate_model.m`)

| Step | Parameter | Target | Source |
|---|---|---|---|
| 1 | AC arc constants A, n (eta_wet = 1) | porcelain standard and fog discs, U_c = (0.12 L + 2.43) ESDD^-0.325 | Topalis et al., IEE Proc.-GTD 148(4), 2001 |
| 2 | glass wetting efficiency | glass 10 % above porcelain of the same geometry | Yang et al., High Voltage, 2019 |
| 3 | polymer wetting efficiency (SiR = EPDM) | hydrophilic (HC7) SiR, ESDD 0.2 / NSDD 1.0: 92 kV/m (84-97) per arcing distance | Nan et al., Energies 14:6491, 2021 |
| 4 | DC arc constant A (n = 0.52) | DC / AC(rms) = 0.9 | Zhang et al., IEEE TPWRD 25(4), 2010 |

The polymer target is applied to a hydrophilic (HC7) surface, which gives
eta_SiR = eta_EPDM = 0.331. All results in this repository use this calibration.

## 8. Electric field (Module B, `matlab/fem`)

* Composite insulators (`fem_composite_field.m`): axisymmetric electrostatics
  -div(r eps_r grad V) = 0 with the PDE Toolbox (eps_r = 4.3 SiR, 3.0 EPDM), optional
  HV grading ring; the fitting-corner singularity is excluded (1 cm inside the ends).
* Disc strings (`disc_string_voltage.m`): capacitance ladder, C = 40 pF, C_e = 4 pF,
  C_h = 0.6 pF (6 pF with grading ring).
* Local ageing acceleration a_E(s) = min(5, 1 + 0.5 (E(s)/4.2)^2), E in kV/cm rms.
* `build_profile_cache.m` stores all design x voltage x SPS class x ring variants in
  `data/processed/profile_cache.mat`.

## 9. Static dataset (Module C1, `matlab/analysis/generate_dataset.m`)

100 000 Latin-hypercube scenarios (seed 2026):

| Group | Range |
|---|---|
| Design | 6 designs x 3 voltages x 5 SPS classes x ring yes/no |
| Pollution | ESDD 0.005-0.6, NSDD 0.02-4 mg/cm^2, T/B 0.1-1 |
| Weather | T 1-40 C; regimes humid (30 %, RH 50-100 %), fog/dew (45 %, RH >= 95 %), rain (25 %, 0.2-25 mm/h, 10-500 uS/cm) |
| Site / voltage | altitude 0-2500 m; DC only at 154 and 380 kV (25 %) |
| Ageing | age 0-30 years, UV 0.6-1.6, deposit age t_dep 0.5-1000 h, wetting time t_wet 0.05-48 h |

Targets: U50, safety margin U50 / (U_m/sqrt(3)), P_fo and the risk class
`high` (< 1.0), `medium` (1.0-1.2), `low` (1.2-1.5), `safe` (>= 1.5).
Column definitions are given in the README.

Static surrogates (`python/static_surrogates`): Ridge/Logistic, random forest,
XGBoost, LightGBM and an MLP (PyTorch) for log U50 (or log creepage stress, target
`ecreep`) regression and risk-class classification, in a *design* scenario (design +
site + weather inputs) and a *monitoring* scenario (plus measured leakage current and
HC), with random and leave-one-voltage-out splits and 0 / 5 % input noise.

## 10. Leakage-current time series and early warning (Module C2)

* `build_leakage_table.m`: the dynamic model at service voltage, 36 scaled
  conductivity levels per variant; features (I_pk, I_rms, h3, h5, arc fraction,
  ignition rate) tabulated against log10 R_total. Dry bands form only if the resistive
  peak current exceeds I_db = 5 mA; dry-band width ~1 cm per disc, ~0.5 cm per shed.
* `simulate_episode.m`, `site_catalog.m`: 21-day episodes with 20-min steps at coastal,
  industrial, desert, rural and continental sites; diurnal temperature + AR(1),
  dew-point deficit -> RH (Magnus), two-state Markov rain, salt/dust storms, deposit
  build-up dE/dt = r_E (1 + v/5)(1 - E/E_sat), rain washing, hydrophobicity recovery.
  The hidden safety margin is computed with the static model at every step.
* `python/early_warning/train_timeseries.py`: from the last 24 h of measurable
  signals, predict whether the margin falls below 1 within 6 h / 24 h. Models:
  threshold alarm, XGBoost (window statistics), LSTM, 1D-CNN (dilated TCN),
  Transformer; episode-level split; ROC-AUC, PR-AUC, F1, lead time, false alarms/day.

## 11. Hydrophobicity image classification (Module D)

* `python/hydrophobicity/hc_image_gen.py`: physically based synthetic spray-test
  images (STRI Guide 92/1, HC1-HC7): spherical-cap droplets from volume and contact
  angle, pinning and elongation at low receding angle, wet areas / water film for
  HC4-HC7, Lambert + Blinn-Phong shading with Schlick Fresnel reflection, refraction,
  camera effects (field of view, rotation, blur, noise, white balance, JPEG).
* `python/hydrophobicity/train_hc_images.py`: hand-crafted features + XGBoost,
  SmallCNN, ResNet-18 and EfficientNet-B0 (all trained from scratch), multi-task
  loss (HC class + wet-area fraction + receding angle); splits `random` (stratified
  70/15/15) and `color` (red-brown surfaces only in test); robustness to blur/noise,
  Grad-CAM.
* `matlab/analysis/hc_error_impact.m`: propagates the test confusion matrices
  P(predicted | true HC) through the physical model to the error in U50 and the
  probability of a wrong risk class, compared with an assumed manual assessment
  (60 % correct, 20 % one class lower / higher).

## 12. Global sensitivity analysis (`matlab/analysis/sensitivity_analysis.m`)

Sobol indices of log10 U50 (`utils/sobol_indices.m`): scrambled Sobol sequence,
Saltelli (2010) first-order estimator with a centered output, Jansen total-effect
estimator, 95 % bootstrap intervals (300 resamples), N = 8192.
(A) 13 ambient inputs for four cases (SiR 34.5 kV, SiR 154 kV, porcelain 154 kV,
SiR 154 kV with fixed ESDD/NSDD); (B) 16 model parameters for two reference scenarios
R1 (fog, moderate pollution) and R2 (heavy pollution, long wetting), plus tornado
bounds and the resulting U50 uncertainty band.

## 13. Bayesian calibration and virtual experiment design (`matlab/analysis/bayes_calibration.m`)

Parameters and priors: A ~ U(100, 800), n ~ U(0.3, 0.8), beta_N ~ U(0.1, 0.9),
eta_SiR ~ logU(0.15, 2), k_h exponent gamma ~ U(0.3, 2), model discrepancy
sigma_m ~ HalfNormal(0.05). Gaussian likelihood on log U50 with variance s_i^2 + sigma_m^2.
Observations: Topalis porcelain discs (2 x 5 points, s = 0.06 sqrt(5/2)), Nan SiR
gradient (s = 0.08), NSDD exponent 0.14 +- 0.02, U50(HC5.5)/U50(HC7) = 1.135-1.21,
U50(HC2)/U50(HC7) ~ 1.3-2. Sampler: affine-invariant ensemble MCMC
(Goodman-Weare stretch move, `utils/ensemble_mcmc.m`), 32 walkers x 4000 steps,
1000 burn-in. Virtual experiments (synthetic data from the nominal model, s = 0.05):
E1 SiR NSDD series, E2 SiR HC series, E3 porcelain string ESDD series.

## 14. Known limitations

* Ice and snow flashover are not modeled; disc ageing (puncture, shattering) is not modeled.
* Near the flashover threshold the model's peak leakage currents (2-3 A) exceed the
  pre-flashover maxima reported in the literature (~0.3-1 A); early-warning results
  are qualitative and absolute alarm thresholds should not be transferred to the field.
* Line tripping and reclosing after flashover are not simulated.
* Some hydrophobicity parameters (tau_age, dL_wet) are taken from literature ranges.
* The Bayesian observations are derived from published fits and ranges, not raw data;
  virtual experiments assume the nominal model is true.
* Module D images are synthetic (no shed curvature, perspective, background, erosion);
  results should be read as synthetic pre-training until tested on real photographs.
* The manual-assessment confusion matrix is an assumption.
