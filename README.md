# Customer Segmentation using K-Means Clustering

An interactive Streamlit web application based on the **Project 3 – ML Algorithms and Model Building (L&T EduTech)** report.

## Features

- Loads the UCI Online Retail dataset (dataset ID: 352).
- Cleans transaction data and creates customer-level RFM features:
  - **Recency:** days since the customer's last purchase.
  - **Frequency:** number of distinct invoices.
  - **Spend:** total customer spend.
- Applies `log1p` transformation and `StandardScaler`.
- Runs K-Means clustering (selectable from 2 to 8 clusters; default is 4).
- Displays RFM distributions, correlations, PCA cluster visualisation and segment summaries.
- Provides targeted marketing recommendations.
- Allows filtering customers and downloading the resulting CSV.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## Deploy from GitHub using Streamlit Community Cloud

1. Create a new public GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md` and `.gitignore` from this folder.
3. Visit [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
4. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
5. Deploy.

Streamlit Community Cloud installs packages from `requirements.txt` and runs `app.py`.

## Dataset and internet access

The application fetches the Online Retail dataset from the UCI Machine Learning Repository at runtime using `ucimlrepo`. An internet connection is therefore required for the first load. Streamlit caching reduces repeated downloads during a session.

## Project methodology

The implementation follows the supplied report's workflow: remove rows without `CustomerID`, exclude non-positive quantities and unit prices, calculate transaction totals, aggregate RFM metrics per customer, apply log transformation and scaling, and cluster with K-Means. The default cluster count is 4, as selected in the report using the elbow curve and silhouette score.

## Notes

- The dataset contains historical retail transactions; segment labels are analytical groupings, not predictions of future behaviour.
- Cluster ordering is arranged using the report's centre-score convention. For cluster counts other than four, the additional groups receive generic segment names.
- The displayed currency symbol follows the report's spend presentation; the source dataset's unit-price currency context should be confirmed before using the figures in a real business setting.
