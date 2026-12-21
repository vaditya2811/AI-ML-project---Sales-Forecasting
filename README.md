# Sales Forecasting Using Machine Learning

A Python-based machine learning project that explores restaurant sales
data, performs exploratory data analysis (EDA), compares regression
models, and generates a 365-day sales-quantity forecast.

## Project Overview

This project uses historical restaurant sales records together with item
and restaurant metadata. The data is combined to analyse sales patterns
and train regression models to estimate item demand (`item_count`).

The notebook compares three regression algorithms:

-   Linear Regression
-   Random Forest Regressor
-   XGBoost Regressor

The model comparison uses Root Mean Squared Error (RMSE). The notebook
then uses an XGBoost model to generate a 365-day forecast.

> **Target clarification:** In the current implementation, the model
> predicts `item_count` (the quantity sold), not monetary revenue.
> Revenue is calculated separately during the exploratory analysis as
> `price × item_count`.

## Problem Statement

Restaurant operators need to understand historical item demand to
support decisions around inventory, preparation and operational
planning. This project explores whether historical sales and
calendar-related features can be used to estimate future item
quantities.

## Dataset

The notebook loads three CSV files:

  -----------------------------------------------------------------------
  File                    Purpose                 Fields observed in the
                                                  notebook
  ----------------------- ----------------------- -----------------------
  `sales.csv`             Historical sales        `date`, `item_id`,
                          records                 `price`, `item_count`

  `items.csv`             Item-level information  `id`, `store_id`,
                                                  `name`, `kcal`, `cost`

  `resturants.csv`        Restaurant lookup data  `id`, `name`
  -----------------------------------------------------------------------

The notebook reports the following dataset sizes:

-   Sales: 109,600 rows and 4 columns
-   Items: 100 rows and 5 columns
-   Restaurants: 6 rows and 2 columns

The sales data is joined with item and restaurant information to create
a combined dataset for analysis and modelling.

**Data note:** The code expects the restaurant file to be named exactly
`resturants.csv` (including the spelling shown above). If you rename the
file, update the corresponding filename in the notebook.

## Workflow

1.  **Load the data** -- Read the three CSV files with Pandas.
2.  **Inspect the data** -- Review dataset dimensions, column types,
    descriptive statistics and sample records.
3.  **Prepare and combine data** -- Convert the date column to datetime
    and merge sales, item and restaurant records.
4.  **Feature engineering** -- Extract year, month, day, day of week and
    quarter from the date.
5.  **Explore sales patterns** -- Plot overall daily sales trends and
    examine popular items, popular items by restaurant, restaurant
    revenue and item cost information.
6.  **Prepare the modelling data** -- Use item quantity (`item_count`)
    as the prediction target.
7.  **Split chronologically** -- Train on records up to the date six
    months before the latest date and test on the remaining records.
8.  **Train and compare models** -- Fit Linear Regression, Random Forest
    and XGBoost regressors and compare their RMSE values.
9.  **Generate a future forecast** -- Create 365 future dates and use
    the XGBoost model to produce predicted item quantities.

## Features and Target

The current model uses these input features:

-   `price`
-   `cost`
-   `kcal`
-   `year`
-   `month`
-   `day`
-   `dayofweek`
-   `quarter`

**Target variable:** `item_count`

## Models and Evaluation

The notebook evaluates the models using Root Mean Squared Error (RMSE).
A lower RMSE indicates lower prediction error on the test set.

  Model                            RMSE
  ------------------------- -----------
  Linear Regression           30.227978
  Random Forest Regressor      6.636448
  XGBoost Regressor            6.856011

### Result

Random Forest achieved the lowest RMSE in the recorded comparison
(approximately **6.6364**), followed by XGBoost (approximately
**6.8560**). Linear Regression recorded an RMSE of approximately
**30.2280**.

The notebook subsequently assigns XGBoost as the model used for the
365-day forecast. This is the implementation currently present in the
notebook; it does not select Random Forest based on the lowest RMSE.

## Technologies Used

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   XGBoost
-   Google Colab / Jupyter Notebook

## Repository Structure

The repository should contain the notebook and the input CSV files in
the locations expected by the notebook.

``` text
sales-forecasting/
├── sales.csv
├── items.csv
├── resturants.csv
├── <your-notebook>.ipynb
└── README.md
```

Replace `<your-notebook>.ipynb` with the actual notebook filename in the
repository.

## How to Run

### Option 1: Google Colab

1.  Clone or download this repository.
2.  Open the notebook in Google Colab.
3.  Upload `sales.csv`, `items.csv` and `resturants.csv` to the Colab
    working directory, or mount Google Drive and update the file paths.
4.  Run the notebook cells from top to bottom.

### Option 2: Local Python environment

1.  Clone the repository:

    ``` bash
    git clone https://github.com/vaditya2811/AI-ML-project---Sales-Forecasting.git
    cd AI-ML-project---Sales-Forecasting
    ```

2.  Create and activate a virtual environment (recommended):

    ``` bash
    python -m venv .venv
    ```

    Windows:

    ``` bash
    .venv\Scripts\activate
    ```

    macOS / Linux:

    ``` bash
    source .venv/bin/activate
    ```

3.  Install the libraries:

    ``` bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
    ```

4.  Keep the three CSV files in the working directory used by the
    notebook.

5.  Start Jupyter:

    ``` bash
    jupyter notebook
    ```

6.  Open the project notebook and run the cells in order.

## Current Scope and Limitations

This README describes the implementation visible in the submitted
notebook. The following points are important when interpreting the
forecast:

-   The prediction target is item quantity (`item_count`), rather than
    revenue.
-   The future forecast assigns the historical mean of `price`, `cost`
    and `kcal` to every future date.
-   The model does not currently include item ID, restaurant ID, lagged
    sales, rolling averages, holidays or promotional information as
    model features.
-   The notebook compares Random Forest and XGBoost, but uses XGBoost
    for the future forecast even though Random Forest has a slightly
    lower test RMSE in the recorded results.
-   The notebook reports RMSE only; it does not report MAE, R²,
    confidence intervals or a business-impact evaluation.
-   The notebook's recorded outputs are illustrative of that run and may
    differ if the data or environment changes.

These limitations mean the current forecast is a learning and
experimentation project, not a validated production forecasting system.

## Potential Improvements

-   Select the final model based on a consistent validation strategy and
    documented business requirements.
-   Add lagged demand, rolling statistics, item identifiers and
    restaurant identifiers where appropriate.
-   Compare against simple baselines, such as previous-period demand or
    seasonal averages.
-   Evaluate with additional metrics such as MAE and R², alongside RMSE.
-   Analyse performance separately by restaurant and item.
-   Validate the future-feature assumptions and avoid using constant
    average values where realistic future inputs are available.
-   Save the trained model and build a reusable prediction pipeline.
-   Add forecast visualisations and a simple interface for users to
    explore predictions.

## Author

**Aditya Vardhan Velicheti**

GitHub: [vaditya2811](https://github.com/vaditya2811)

------------------------------------------------------------------------

If you find this project useful, feel free to explore the repository and
share feedback.
