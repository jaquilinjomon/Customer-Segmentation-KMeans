import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Customer Segmentation | K-Means",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Customer Segmentation using K-Means Clustering")
st.caption("Project 3 – ML Algorithms and Model Building | L&T EduTech")
st.write(
    "Explore customer purchasing behaviour using Recency, Frequency and Spend (RFM) "
    "features, K-Means clustering and interactive business insights."
)

@st.cache_data(show_spinner="Loading the Online Retail dataset from the UCI repository...")
def load_data():
    dataset = fetch_ucirepo(id=352)
    return dataset.data.original.copy()

@st.cache_data(show_spinner="Preparing customer-level RFM data...")
def prepare_data(raw):
    df = raw.copy()
    df = df.dropna(subset=["CustomerID"])
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["Total"] = df["Quantity"] * df["UnitPrice"]

    last_date = df["InvoiceDate"].max()
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (last_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Spend=("Total", "sum")
    )
    return df, rfm

@st.cache_data(show_spinner="Running K-Means clustering...")
def run_clustering(rfm, k):
    features = np.log1p(rfm[["Recency", "Frequency", "Spend"]])
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    # Keep the report's cluster ordering convention:
    # higher frequency/spend and lower recency rank as better customers.
    centers = pd.DataFrame(model.cluster_centers_,
                           columns=["Recency", "Frequency", "Spend"])
    score = -centers["Recency"] + centers["Frequency"] + centers["Spend"]
    order = score.sort_values(ascending=False).index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    labels = pd.Series(labels, index=rfm.index).map(remap)

    result = rfm.copy()
    result["Cluster"] = labels
    pca = PCA(n_components=2)
    points = pca.fit_transform(X)
    pca_df = pd.DataFrame(points, columns=["PC1", "PC2"], index=rfm.index)
    pca_df["Cluster"] = labels.values

    sil = silhouette_score(X, model.labels_)
    return result, pca_df, sil

try:
    raw_df = load_data()
    cleaned_df, rfm = prepare_data(raw_df)
except Exception as exc:
    st.error("The dataset could not be loaded. Please check your internet connection and try again.")
    st.exception(exc)
    st.stop()

st.sidebar.header("Clustering settings")
k = st.sidebar.slider("Number of clusters (k)", min_value=2, max_value=8, value=4)
st.sidebar.info(
    "The project report selects k = 4 based on the elbow curve and silhouette score. "
    "You can change k to explore other segmentations."
)

clustered, pca_df, silhouette = run_clustering(rfm, k)

cluster_names = [
    "Champions", "Loyal customers", "Occasional customers",
    "At-risk customers", "Segment 5", "Segment 6", "Segment 7", "Segment 8"
]
clustered["Segment"] = clustered["Cluster"].map(
    lambda x: cluster_names[int(x)] if int(x) < len(cluster_names) else f"Segment {int(x)+1}"
)

summary = clustered.groupby(["Cluster", "Segment"]).agg(
    customers=("Spend", "size"),
    recency=("Recency", "mean"),
    frequency=("Frequency", "mean"),
    avg_spend=("Spend", "mean"),
    total_spend=("Spend", "sum")
).reset_index()
summary["customers_%"] = summary["customers"] / len(clustered) * 100
summary["revenue_%"] = summary["total_spend"] / clustered["Spend"].sum() * 100

# KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers analysed", f"{len(clustered):,}")
c2.metric("Clean transactions", f"{len(cleaned_df):,}")
c3.metric("Clusters", str(k))
c4.metric("Silhouette score", f"{silhouette:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "🧩 Customer segments", "🔎 Explore customers", "ℹ️ Methodology"]
)

with tab1:
    st.subheader("Customer-level RFM overview")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        rfm[["Recency", "Frequency", "Spend"]].hist(ax=ax) if False else None
        rfm["Recency"].hist(ax=ax, bins=30)
        ax.set_title("Distribution of Recency")
        ax.set_xlabel("Days since last purchase")
        ax.set_ylabel("Customers")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(rfm.corr(), annot=True, cmap="coolwarm", ax=ax, fmt=".2f")
        ax.set_title("Correlation between RFM features")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Cluster visualisation (PCA)")
    plot_df = pca_df.copy()
    plot_df["Segment"] = plot_df["Cluster"].map(
        lambda x: cluster_names[int(x)] if int(x) < len(cluster_names) else f"Segment {int(x)+1}"
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Segment",
                    palette="deep", s=28, alpha=0.75, ax=ax)
    ax.set_title("Customer segments in two-dimensional PCA space")
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.subheader("Segment performance")
    display_summary = summary[[
        "Segment", "customers", "recency", "frequency", "avg_spend",
        "customers_%", "revenue_%"
    ]].copy()
    display_summary.columns = [
        "Segment", "Customers", "Avg. recency (days)", "Avg. orders",
        "Average spend", "Customers (%)", "Revenue (%)"
    ]
    st.dataframe(
        display_summary.style.format({
            "Avg. recency (days)": "{:.1f}",
            "Avg. orders": "{:.1f}",
            "Average spend": "£{:,.2f}",
            "Customers (%)": "{:.1f}%",
            "Revenue (%)": "{:.1f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(summary))
    width = 0.36
    ax.bar(x - width/2, summary["customers_%"], width, label="% of customers")
    ax.bar(x + width/2, summary["revenue_%"], width, label="% of revenue")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["Segment"], rotation=15, ha="right")
    ax.set_ylabel("Percentage")
    ax.set_title("Customer share vs revenue share")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Marketing recommendations")
    recommendations = {
        "Champions": "Loyalty programme, early access to new products, and requests for reviews and referrals.",
        "Loyal customers": "Cross-selling, bundle offers and reward points to encourage higher engagement.",
        "Occasional customers": "Reminder emails, seasonal offers and free shipping above a minimum order.",
        "At-risk customers": "Win-back campaigns, suitable discount coupons and feedback surveys."
    }
    for _, row in summary.iterrows():
        recommendation = recommendations.get(
            row["Segment"],
            "Review this segment's purchasing pattern and create a targeted campaign."
        )
        st.markdown(f"**{row['Segment']}** — {recommendation}")

with tab3:
    st.subheader("Filter customer records")
    selected_segments = st.multiselect(
        "Choose customer segments",
        options=summary["Segment"].tolist(),
        default=summary["Segment"].tolist()
    )
    min_spend = float(clustered["Spend"].min())
    max_spend = float(clustered["Spend"].max())
    spend_range = st.slider(
        "Total spend range",
        min_value=min_spend,
        max_value=max_spend,
        value=(min_spend, max_spend)
    )
    view = clustered[
        clustered["Segment"].isin(selected_segments)
        & clustered["Spend"].between(spend_range[0], spend_range[1])
    ].reset_index()
    st.write(f"Showing **{len(view):,}** customers")
    st.dataframe(view, use_container_width=True, hide_index=True)

    csv = view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered customer segments (CSV)",
        data=csv,
        file_name="customer_segments.csv",
        mime="text/csv"
    )

with tab4:
    st.subheader("Project workflow")
    st.markdown("""
    1. **Data collection:** Load the Online Retail dataset from the UCI Machine Learning Repository.
    2. **Preprocessing:** Remove rows without CustomerID, remove non-positive quantities and prices,
       convert invoice dates, and calculate transaction totals.
    3. **RFM feature engineering:** Calculate Recency, Frequency and Spend for each customer.
    4. **Transformation and scaling:** Apply `log1p` to reduce skewness and standardise the features.
    5. **Model selection:** Use the elbow method and silhouette score to assess cluster counts.
    6. **Clustering:** Apply K-Means and use PCA to visualise the segments.
    7. **Business interpretation:** Summarise customer groups and suggest targeted marketing actions.
    """)
    st.info(
        "The supplied project report uses 4 clusters. Its reported customer groups are "
        "Champions, Loyal customers, Occasional customers and At-risk customers."
    )
    st.caption(
        "Dataset: UCI Online Retail (dataset ID 352). Results can vary slightly with "
        "library versions or changes to the source dataset."
    )

st.divider()
st.caption("Customer Segmentation using K-Means Clustering · Built with Streamlit")
