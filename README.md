# Probabilistic RUL Prognostics with Attention and Gating

**Preliminary experiments** on the NASA C-MAPSS FD001 subset. A CNN-based framework predicts the remaining useful life (RUL) of turbofan engines using sensor-axis and temporal-axis Attention and Gating mechanisms. Monte Carlo (MC) Dropout is used to represent predictive uncertainty.

## Files

- `CNN_model.py`: model architectures, training and testing
- `CNN_data_preparation_grouped.py`: input windows and engine IDs
- `metrics_RUL_predictions_tagged.py`: MC predictions and test metrics
- `RUL_prediction_manager.py`: RUL distributions and violin plot
- `evaluate_rul_calibration.py`: accuracy, calibration and reliability diagram
- `Compare_11_models.py`: comparison of 11 model configurations on validation data
- `input_validator.py`: settings checks
- `test_all_saved_models.py` : test-set predictions for all saved models 
- `settings.json`: configuration

## How to run

Tested with Python 3.10 and TensorFlow 2.10.0.

1. Install the dependencies: `pip install -r requirements.txt`
2. Put the normalized input files (not included) in `data/input/`: `nooc_TRAIN_FD001_Input.txt` and `nooc_TEST_FD001_Input.txt`
3. Train: set `training=true` and `testing=false` in `settings.json`, then run `python CNN_model.py`
4. Test all saved models: set `training=false` and `testing=true`, then run `python test_all_saved_models.py`
5. Run `python RUL_prediction_manager.py`
6. Run `python evaluate_rul_calibration.py`
7. Run `python Compare_11_models.py` to compare saved models on validation data.

## Setup

14 sensors, window of 30 cycles, RUL cap of 125, dropout 0.5, engine-wise 80/20 train/validation split (seed 42), 50 MC passes for validation comparison, and 1000 MC passes for each of the 100 test engines.

## Preliminary results

Eleven model configurations were compared on FD001 validation data. Dual Gating achieved the lowest MC-mean validation error (50 MC passes).

| Model | MSE | RMSE | MAE |
|---|---:|---:|---:|
| Dual Gating | 148.53 | 12.19 | 9.44 |
| Temporal Attention | 150.02 | 12.25 | 9.68 |
| Baseline CNN | 162.47 | 12.75 | 10.21 |

On the test set, Dual Gating achieved an RMSE of 12.06 and an MAE of 8.97.

| Interval | Coverage | Mean width |
|---|---:|---:|
| 50% | 0.59 | 15.31 |
| 90% | 0.91 | 36.82 |
| 95% | 0.94 | 43.57 |

## Limitations

These are preliminary results from one run on FD001. Further experiments with different random seeds and evaluation on additional C-MAPSS subsets are needed. Differences between top models are small, so the ranking may change across random seeds.

## Reference

Mitici, M., et al. (2023). Dynamic predictive maintenance for multiple components using data-driven probabilistic RUL prognostics: The case of turbofan engines. *Reliability Engineering & System Safety*, 234, 109199.
