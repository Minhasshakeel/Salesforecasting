# Retail sales forecasting

Estimate daily units sold for a store and product using recent sales and the calendar date. The [Streamlit app](app.py) loads `lightgbm_model.pkl` and produces one estimate per request.

[Explore the forecasting notebook](Sales_Forecasting.ipynb) · [View forecast data](future_sales_forecast.csv) · [App dependencies](requirements.txt)

## Run the app

Use a Python virtual environment and run from the repository root. Only load model files from a trusted source.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Make a prediction

| Input | What to enter |
| --- | --- |
| Store and product | Numeric IDs from the training encoders |
| Lag1 | Units sold for that pair on the previous day |
| Lag7 | Units sold for that pair seven days earlier |
| Date | Day to forecast. The app extracts day of month, month and weekday. |

For example, to forecast a Monday, use Sunday’s sales and the previous Monday’s sales for the same product at the same store. Select **Predict Sales** to see estimated units sold.

The app passes seven features to the model. Other serialized models in this repository may expect different inputs. The interface accepts encoded IDs directly, so you need the training mappings to interpret a store or product correctly.

## Reproduce the analysis

The notebook reads `retail_forecasting_70000.xlsx`, which must be supplied separately. Install Jupyter, openpyxl, Matplotlib and Seaborn alongside the app dependencies. Review the date ordering and lag calculations before retraining. To estimate future performance, reserve a later time period for testing and compare predictions with a baseline such as sales seven days earlier.
