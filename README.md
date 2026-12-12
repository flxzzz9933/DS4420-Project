# Forecasting Delhi's daily mean temperature

DS 4420 Advanced Machine Learning, Fall 2026

Yanchun Zeng and Neil Almeida

Can seven days of weather observations improve on using today's mean temperature as tomorrow's forecast? We compare a vanilla RNN implemented in NumPy and a PyTorch LSTM. Each network predicts either tomorrow's temperature directly or its change from today.

## Reproduce the final report

Use Python 3.11 and run these commands from the repository root in a fresh environment. The two CSV files are included. No Kaggle account, GPU or pretrained model is needed.

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute models/lstm.ipynb --output-dir=output --output=executed.ipynb --ExecutePreprocessor.timeout=600
```

Alternatively, open [models/lstm.ipynb](models/lstm.ipynb) in an editor with Jupyter support, select the environment with the installed dependencies, set the working directory to `models/` and run all cells in order. The command above uses the notebook directory automatically.

- The **Final report** section prints every run, the mean and sample standard deviation of the scores, and the number of runs below persistence. The last section groups errors by the observed size of the daily temperature change.
- `output/final/runs.csv` contains the model, training target, random seed, selected epoch, MAE and RMSE for each of 20 fits.
- `output/final/forecasts.csv` contains the 107 dates, observations, persistence forecasts and predictions for all fits. Column names identify the model, target and seed.
- `output/final/error_by_change.png` reproduces Figure 1. A negative value means the model had a lower MAE than persistence for that group of dates.
- The earlier cells reproduce the EDA, single-seed comparisons and poster diagram. The exploratory change LSTM used weight decay of 0.0001. The final comparison uses no weight decay in any of the four configurations. Numerical results may vary slightly across platforms.

## Data and evaluation

The two [Daily Climate Time Series Data](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data) files from Sumanth Rao (version 3) cover Delhi from January 2013 to April 2017. The notebook keeps the overlapping January 1, 2017 row only in the test set. It rounds readings to three decimals and replaces pressure outside 990 to 1030 hPa with the last valid reading, using 1013.25 hPa if there is no earlier valid reading.

The first 1,168 days are for training, the next 293 for validation and the final 114 for testing. Windows stay within each split, yielding 1,161, 286 and 107 targets. Each window contains seven days of temperature, humidity, wind speed, pressure and two annual sine/cosine features. All scaling statistics come from the training split. Each forecast uses the latest observed values, including previous test observations once available.

[models/rnn.py](models/rnn.py) implements the tanh recurrence, linear output, backpropagation through time and Adam updates with NumPy. The notebook defines the LSTM, shared preprocessing, fitting and evaluation. Both networks have one recurrent layer with 64 hidden units. We train for 50 epochs using Adam, a learning rate of 0.001, batches of 32 and mean squared error. We restore the epoch with the lowest validation loss for each run.

For the change target, we convert the prediction back to degrees Celsius and add the last observed temperature. Predicting zero change in degrees Celsius recovers persistence. All metrics compare reconstructed or direct temperatures with observations on January 8 through April 24, 2017. We calculate each metric separately for seeds 42 through 46, then average scores. The five runs share the same test dates.

## Final results

All errors are in °C. Neural scores are means with sample standard deviations over five seeds. The persistence rule has no fitted parameters.

| Model | Target | MAE | RMSE |
| --- | --- | ---: | ---: |
| Persistence | No change | 1.285 | 1.644 |
| RNN | Temperature | 1.295 ± 0.038 | 1.640 ± 0.063 |
| LSTM | Temperature | 1.365 ± 0.053 | 1.678 ± 0.058 |
| RNN | Daily change | **1.242 ± 0.044** | 1.584 ± 0.049 |
| LSTM | Daily change | 1.269 ± 0.041 | **1.566 ± 0.044** |

Both change models improved on persistence on average. The change RNN had the lowest MAE and the change LSTM had the lowest RMSE. The difference between the two models was small relative to the variation across seeds. This follow-up uses the same test period as the poster, so a separate year would be needed to check generalization.

For Figure 1 we grouped days by the magnitude of the observed temperature change after forecasting. Persistence had the lowest MAE on the 88 days with changes below 2 °C. The direct LSTM had the lowest MAE on the remaining 19 days. Tomorrow's change is unknown when making a forecast, so this breakdown cannot be used to choose a model in advance.
