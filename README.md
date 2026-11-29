# Predicting European Air Quality Index (AQI) Using Weather Parameters Through Machine Learning Models

Course: Applied Machine Learning
Notebook: `Group_Project_AQI_Prediction.ipynb`
Dataset: Kaggle, Weather and Air Quality by City (https://www.kaggle.com/datasets/canerkonuk/weather-and-air-quality-by-city)

---

## 1. Project Overview

The aim of this project is to investigate whether weather conditions can be used to predict the Air Quality Index (AQI) of major cities with machine learning regression models.

The dataset combines daily weather observations and air quality measurements for cities with a population of at least one million. It is updated daily, so the numbers in this document belong to the download used for the final run (see Section 5).

---

## 2. Research Question

Can weather parameters such as temperature, apparent temperature, precipitation and wind speed accurately predict the European Air Quality Index (AQI) of a city?

---

## 3. Objectives

1. Explore the relationship between weather conditions and the European AQI.
2. Preprocess and clean the data and handle dataset-specific problems (numbers stored as text, coverage gaps).
3. Create new features from the weather variables.
4. Compare several machine learning regression models.
5. Evaluate the models with standard regression metrics.
6. Identify the most important weather factors for air quality.
7. Present the findings with high-quality, publication-ready figures.

---

## 4. Tools and Technologies

Only libraries from the Applied Machine Learning course are used.

| Library | Use in this project |
| :--- | :--- |
| NumPy | Numerical computation and array operations |
| Pandas | Loading, cleaning and processing the data |
| SciPy | Correlation tests and hypothesis testing |
| Matplotlib | Figures, saved with `dpi=300` |
| Seaborn | Statistical graphics (heatmap, boxplot) |
| Scikit-learn | Models, pipelines, cross-validation, metrics, feature importance |

---

## 5. Dataset Description

### Data snapshot used for the final run

| Item | Value |
| :--- | :--- |
| Cities | 566 in 105 countries |
| Days | 137 (2026-07-09 to 2026-11-27) |
| Rows in the raw file | 76,754 |
| Rows after cleaning | 76,054 |
| Columns in the file | 26, all stored as text (strings) |

The dataset changes every day. Anyone who downloads it later will get more days and slightly different results. The download date and the date range must be written in the report.

### Which cities are in the data

The dataset contains no Finnish city, because it only includes cities with at least one million people. It is a global dataset: China (177 cities) and India (58 cities) make up a large part of it, and only about 42 of the 566 cities are in European countries (counted by country code, including 14 Russian cities; 28 without Russia). "European AQI" therefore describes the **index scale** (the European Environment Agency scale, the regulatory standard in Europe), not the region. The results describe cities worldwide, not European cities only.

### Data quality of the final download

- **No duplicates:** there are no duplicate (`geoname_id`, `date`) pairs.
- **Missing weather values:** 700 rows have no weather values at all. They come from three dates only (2026-09-26: 100 cities, 2026-11-02: 200 cities, 2026-11-16: 400 cities), when the weather data was empty. These rows are dropped (76,754 - 700 = 76,054). The target and the air quality columns have no missing values.
- **Uneven coverage:** 118 cities have fewer than 137 days, because they appear in the data later than the others (the shortest has 18 days). Missing days are not filled (see Section 6).
- **Extreme AQI values:** `european_aqi_max` has a median of 61, but a maximum of 1,055. 1,195 rows (about 1.6%) are above 168. The highest values come mostly from Riyadh, where very high PM10 values (up to about 2,500 ug/m3) occur, probably during dust storms. These are real pollution events, not sensor errors (see Section 6, step 7).

### Target variable

`european_aqi_max` is the highest European AQI value of the day. The European scale is used instead of the US AQI because it is the regulatory standard in Europe.

### Weather variables (features)

| Variable | Unit |
| :--- | :--- |
| `temperature_2m_max`, `temperature_2m_min`, `temperature_2m_mean` | degrees C |
| `apparent_temperature_max`, `apparent_temperature_min` (combines temperature, humidity, wind and radiation) | degrees C |
| `precipitation_sum`, `rain_sum` | mm |
| `snowfall_sum` | cm |
| `windspeed_10m_max`, `windgusts_10m_max` | km/h |

### Air quality variables (context only, not features)

`pm10_mean`, `pm2_5_mean`, `carbon_monoxide_mean`, `nitrogen_dioxide_mean`, `sulphur_dioxide_mean`, `ozone_mean` (all in ug/m3).

These variables are not used as model features, because the AQI is calculated from them (the AQI correlates about 0.81 with `pm10_mean` and 0.74 with `pm2_5_mean`). Using them would be data leakage and would not answer the research question. `pm2_5_mean` is used only for the washout-effect analysis. `us_aqi_max` is also not used as a feature, because it is another version of the target.

### Location and static variables

`date`, `geoname_id` (stable identifier), `city`, `country`, `country_code`, `population`, `latitude`, `longitude`. These are used for sorting, grouping, the season variable and plots, not as model features.

---

## 6. Data Preprocessing

Literature on data quality and handling gaps in environmental time series is cited in the report to justify these choices.

1. **Data quality check.** Before changing anything, the raw data types, missing values and duplicates are checked.
2. **Type casting.** All numeric columns are converted with `pd.to_numeric(errors="coerce")`. This is done first, because text is sorted letter by letter and "99" would be sorted after "100". Invalid values become `NaN` instead of stopping the program.
3. **Date conversion.** The `date` column is converted with the format `%Y-%m-%d`, and the data is sorted by city and date.
4. **Deduplication.** Duplicates are removed with `geoname_id` + `date` as the key. The city name is not used, because different cities can have the same name (for example two different cities called Taizhou in China) and names can contain non-ASCII characters.
5. **Coverage gaps.** Every city gets a complete daily calendar. Missing days are added and left as `NaN`. They are not forward-filled and not filled with a median, because copied values could create false heatwaves or false pollution trends.
6. **Invalid values.** AQI, precipitation, snowfall and wind speed cannot be negative, so negative values are set to `NaN` (none were found in this download).
7. **Outliers.** Outliers are detected with the IQR method (a value is an outlier if it is below Q1 - k x IQR or above Q3 + k x IQR).
   - Weather outliers are kept, because they are real events such as storms or heatwaves.
   - Extreme AQI values (k = 3, above 168 in our data, with Q1 = 44 and Q3 = 75) are capped at this limit and not removed. Removing them would delete whole polluted cities whose AQI is persistently very high (for example Riyadh), and these are real pollution levels, not sensor errors. Capping keeps these cities in the data, but stops a few extreme days from dominating the error metrics.
8. **Missing values.** Rows with a missing target or missing weather feature are dropped (700 rows, see Section 5). No imputation is used, so no data is invented.

---

## 7. Feature Engineering

1. **Temperature range** = `temperature_2m_max` - `temperature_2m_min`. It shows the daily thermal variation, which is related to atmospheric stability (stable air keeps pollutants close to the ground).
2. **Precipitation indicator.** 1 if `precipitation_sum` > 0, otherwise 0. The idea is the washout effect: rain and snow remove particulate matter (PM2.5 and PM10) from the air.
3. **Apparent temperature.** The dataset has no humidity column, so the apparent temperature columns are used as a proxy for the combined effect of temperature, humidity, wind and radiation.
4. **Season** (Winter, Spring, Summer, Autumn) is derived from the date, with reversed seasons for the southern hemisphere. It is used only for the EDA and the residual analysis, not as a model feature.

Final feature set: the 10 weather variables, `temperature_range` and `precipitation_flag` (12 features). Scaling is done inside a Pipeline (`StandardScaler`), so the scaler learns only from the training data.

---

## 8. Exploratory Data Analysis (EDA)

### Statistical analysis

- Descriptive statistics of the target and the weather variables.
- Pearson and Spearman correlation between each feature and the AQI, with p-values. Spearman is added because the AQI is skewed.
- Mann-Whitney U test: is the PM2.5 on rainy days different from the PM2.5 on dry days? This test is used because PM2.5 is not normally distributed.

### Visualizations (all saved with 300 dpi)

1. Distribution of the European AQI.
2. AQI over time for one city (Berlin) with a 30-day rolling mean.
3. Correlation heatmap of the features and the target, to check multicollinearity.
4. AQI by season.
5. Precipitation vs PM2.5, to check the washout effect.

---

## 9. Machine Learning Models

Literature is cited in the report to justify that ensemble methods usually perform better than linear models on non-linear environmental data.

| Model | Role | Reason |
| :--- | :--- | :--- |
| Mean predictor | Reference | Always predicts the training mean (R² about 0). Any real model must beat it. |
| Linear Regression | Baseline | Simple and interpretable. |
| Random Forest | Advanced | Handles non-linear relations and interactions, robust to outliers, gives feature importance. |
| Gradient Boosting (scikit-learn `GradientBoostingRegressor`) | Advanced | High accuracy on tabular data, each tree corrects the errors of the previous trees. |
| Support Vector Regression (RBF kernel) | Advanced | Kernel method for curved relations. It needs scaled data and is slow, so it is trained on a sample of 10,000 training rows. |

The models use fixed, reasonable settings (for example 100 trees with a minimum of 5 samples per leaf for Random Forest). No hyperparameter search was done (see Section 14).

---

## 10. Validation Methodology

- **Split.** Time-based 80/20 split: the oldest 80% of the dates are used for training and the newest 20% for testing. With a random split the model would see days next to the test days, and the result would be too optimistic. Cutoff date in the final run: 2026-10-30 (60,862 training rows, 15,192 test rows).
- **Cross-validation.** 5-fold `TimeSeriesSplit` on the training set only. Each fold trains on earlier date blocks and validates on the next block, so the model never learns from days after the validation days.
- **Model selection.** The best model is chosen with the lowest cross-validation RMSE, not with the test score, so the test set stays an honest final check.

---

## 11. Evaluation Metrics

| Metric | Meaning |
| :--- | :--- |
| MAE | Average error in AQI points, easy to interpret |
| RMSE | Like MAE, but large errors count more |
| R² | Share of the AQI variance explained (1 is perfect, 0 is as good as the mean, negative is worse than the mean) |

---

## 12. Model Interpretation

- **Feature importance.** Built-in Random Forest importance, and permutation importance on the test set for the best model.
- **Residual analysis.** Residual = actual - predicted (positive means the model underpredicts). Residuals are checked against the predicted values, as a distribution, and by season.
- **Actual vs predicted** plot of the best model.

---

## 13. Results of the Final Run

The numbers below come from the download described in Section 5. They change if the data is downloaded again.

### Model comparison

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean predictor | 20.68 | 28.71 | -0.045 | 19.51 | 26.93 | -0.012 |
| Linear Regression | 18.92 | 26.36 | 0.122 | 21.21 | 28.33 | -0.120 |
| Random Forest (best by CV) | 17.58 | 24.91 | 0.218 | 19.18 | 26.24 | 0.040 |
| Gradient Boosting | 17.86 | 25.30 | 0.193 | 18.87 | 25.92 | 0.063 |
| SVR (RBF) | 18.08 | 25.85 | 0.126 | 19.18 | 26.73 | 0.003 |

Random Forest has the lowest CV RMSE and is therefore the selected model. On the test set Gradient Boosting is slightly better (R² 0.063 vs 0.040), but the difference between the two is small, and the test set must not be used to choose the model.

### Main findings

- **Weather alone is a weak predictor.** The best model explains only about 4% of the AQI variance on the newest period (test R² 0.040). Its test MAE (19.18) is only about 0.3 AQI points better than the mean predictor (19.51). In cross-validation the models do better (Random Forest CV R² 0.218), so weather carries some information, but it does not transfer well to the newest weeks.
- **The relation is probably non-linear.** In cross-validation, Random Forest (R² 0.218) and Gradient Boosting (0.193) clearly beat Linear Regression (0.122). This supports the use of ensemble methods.
- **Distribution shift.** Linear Regression beats the mean predictor in cross-validation (0.122 vs -0.045), but it is worse than the mean predictor on the test set (-0.120 vs -0.012). This means that relations learned from July to October do not hold in the newest period (late October to November). The residuals show the same: the models underpredict in the test period. For this reason the lower test scores should not be read only as a sign of a poor model.
- **Washout effect.** The median PM2.5 is 17.18 on rainy days and 19.74 on dry days (about 13% lower, Mann-Whitney p of about 1e-126). The p-value is extremely small because the sample is very large, so the size of the difference (13%) is more important than the p-value. As a predictor, the precipitation indicator adds almost nothing (Random Forest importance 0.003), because `precipitation_sum` and `rain_sum` already contain this information.
- **Strongest correlations with the AQI (Spearman):** wind speed -0.29, wind gusts -0.29, temperature range +0.28, maximum temperature +0.26, precipitation sum -0.18. Higher wind is linked to lower AQI (pollutants are dispersed), and warmer days with a larger daily temperature range are linked to higher AQI. These correlations are moderate, not strong.
- **Most important features.** The built-in Random Forest importance ranks `temperature_2m_max` (0.23), `windspeed_10m_max` (0.15) and `windgusts_10m_max` (0.10) highest. Permutation importance on the test set also puts maximum temperature and wind speed at the top, but in the opposite order: wind speed first (RMSE increase of about 1.3 AQI points), then maximum temperature (about 1.0), then temperature range (about 0.6). Both methods agree that wind and maximum temperature are the most important weather factors. `temperature_2m_min` and `temperature_2m_mean` have slightly negative permutation importance, because they are highly correlated with the other temperature features and carry almost no extra information.
- **Residuals.** The model underpredicts in autumn (mean residual +8.2) and is close to unbiased in spring (-1.7). The test period contains only some of the seasons, so a winter bias cannot be assessed. The seasons are also mixed with the hemisphere (southern cities have reversed seasons), so the season result should be read with care.

---

## 14. Limitations

- The data covers only about 4.5 months (July to late November), so there is no real northern winter and no full seasonal cycle.
- The test period is only the last weeks of the data, mostly autumn. It behaves differently from the training period (distribution shift), so the test scores are lower than the cross-validation scores.
- The dataset is global, and only about 42 of the 566 cities are in European countries (28 without Russia). The results describe cities worldwide and are not specific to Europe.
- One model is trained for all cities together and has no city or location information, although the average pollution level differs strongly between cities. The test R² of about 4% is therefore a lower bound for what weather can explain: the model has to predict very different cities with the same rules. Adding latitude and longitude as features, or training separate models per region, would be an obvious next step. In this project we kept the weather-only design on purpose, because the research question is about weather.
- The same cities appear in the training and the test period, so the models predict later days of known cities, not unseen cities.
- Extreme AQI values are capped at 168. The limit is calculated on all data, including the test period, and the test target is capped as well. This is a small form of data leakage, and the scores are measured on AQI limited to this value. Extreme dust-storm days (for example in Riyadh) are therefore not predicted at their real size.
- Pollution also depends on traffic, heating and industry, which are not in the dataset. The dataset also has no humidity, boundary layer height or emission data.
- SVR uses a smaller training sample (10,000 rows) than the other models, so it is not fully comparable. No hyperparameter tuning was done for any model, and a tuned model could perform better.
- Cross-validation uses `TimeSeriesSplit`, but the first fold has the least training data, so its score is the weakest.
- Correlated temperature features share their importance, so single temperature features can look less important than the temperature group as a whole.

---

## 15. Deliverables and How to Run

1. **Source code:** one Jupyter notebook. Every step has a text box that explains what is done and why, and the code has comments that explain the reason for each step.
2. **Figures:** 10 labelled figures saved in the `figures` folder (AQI distribution, AQI over time, correlation heatmap, AQI by season, precipitation vs PM2.5, model comparison, feature importance, permutation importance, actual vs predicted, residual analysis).

To run the notebook:

1. Download the dataset from Kaggle and put the parquet file in the same folder as the notebook. The expected name is `weather_air_quality_by_city.parquet`. Rename the file if the download has a different name (for example `weather_air_quality_by_city_1.parquet`), or change `DATA_PATH` in the setup cell.
2. Run all cells from top to bottom. The run takes a few minutes, mostly for Random Forest, Gradient Boosting and SVR.
3. The figures are saved in the `figures` folder.

The results in this document were reproduced by running the notebook on the data snapshot described in Section 5. A different download will give different numbers.

---

Topics for the literature review: data quality and gap handling in environmental time series, the washout effect of precipitation on particulate matter, the influence of temperature, atmospheric stability and wind on air pollution, handling of extreme values (dust storms) in air quality data, and machine learning methods for air quality prediction.