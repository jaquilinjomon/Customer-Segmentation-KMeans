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

## Dataset and internet access

The application fetches the Online Retail dataset from the UCI Machine Learning Repository at runtime using `ucimlrepo`. An internet connection is therefore required for the first load. Streamlit caching reduces repeated downloads during a session.

## Project methodology

The implementation follows the supplied report's workflow: remove rows without `CustomerID`, exclude non-positive quantities and unit prices, calculate transaction totals, aggregate RFM metrics per customer, apply log transformation and scaling, and cluster with K-Means. The default cluster count is 4, as selected in the report using the elbow curve and silhouette score.

## Notes

- The dataset contains historical retail transactions; segment labels are analytical groupings, not predictions of future behaviour.
- Cluster ordering is arranged using the report's centre-score convention. For cluster counts other than four, the additional groups receive generic segment names.
- The displayed currency symbol follows the report's spend presentation; the source dataset's unit-price currency context should be confirmed before using the figures in a real business setting.
