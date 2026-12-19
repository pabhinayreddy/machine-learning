import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
# import plotly.figure_factory as ff
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Sentiment Analysis ML Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# 1. Sample Data Generation (Cached)
# -----------------------------------------------------------------------------
@st.cache_data
def generate_sample_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = {
        "Electronics": ["Noise-Canceling Headphones", "Smartwatch Pro", "USB-C Hub", "Mechanical Keyboard"],
        "Apparel": ["Running Shoes", "Winter Parka", "Cotton Hoodie", "Denim Jacket"],
        "Home & Kitchen": ["Air Fryer", "Espresso Machine", "Robot Vacuum", "Chef Knife Set"],
        "Beauty": ["Hydrating Serum", "Mineral Sunscreen", "Hair Dryer", "Lip Balm Pack"],
        "Books": ["Data Science Handbook", "Sci-Fi Anthology", "Productivity Guide", "Mystery Novel"],
    }
    platforms = ["Amazon", "Official Website", "Mobile App", "Trustpilot", "Social Media"]
    regions = ["North America", "Europe", "Asia-Pacific", "Latin America", "Middle East"]
    tiers = ["Free", "Standard", "Premium", "VIP"]

    pos_templates = [
        "Absolutely love this {product}! Quality is top-notch and exceeded my expectations.",
        "Fantastic experience with the {product}. Fast shipping, great build, highly recommend!",
        "Best purchase I made this year. The {product} works smoothly and feels very durable.",
        "Superb value for money. Customer support was helpful and the {product} is amazing.",
        "Five stars! The {product} arrived early and performs even better than advertised.",
        "Really impressed by the design and reliability of this {product}. Will buy again.",
    ]
    neu_templates = [
        "The {product} is okay. Does the job as described, nothing extraordinary.",
        "Average experience with the {product}. Delivery was fine, quality is decent for the price.",
        "Mixed feelings about this {product}. Some features are nice, others feel basic.",
        "It works as expected. Not the best {product} I have owned, but certainly usable.",
        "Fair product overall. Packaging was standard and the {product} meets basic needs.",
    ]
    neg_templates = [
        "Very disappointed with this {product}. Stopped working properly after just a few days.",
        "Terrible quality and awful customer service. The {product} is a complete waste of money.",
        "Do not buy this {product}. It arrived damaged, feels cheap, and broke immediately.",
        "Worst experience ever. Shipping was delayed and the {product} does not match the listing.",
        "Overpriced and unreliable. I had to return the {product} because it kept failing.",
        "Poor craftsmanship on this {product}. Very frustrating to set up and use.",
    ]

    end_date = datetime.today()
    start_date = end_date - timedelta(days=365)

    rows = []
    sentiments = ["Positive", "Neutral", "Negative"]
    sentiment_probs = [0.52, 0.20, 0.28]

    for i in range(1, n_samples + 1):
        cat = rng.choice(list(categories.keys()))
        prod = rng.choice(categories[cat])
        platform = rng.choice(platforms)
        region = rng.choice(regions)
        tier = rng.choice(tiers, p=[0.30, 0.35, 0.25, 0.10])
        verified = bool(rng.choice([True, False], p=[0.78, 0.22]))
        sentiment = rng.choice(sentiments, p=sentiment_probs)

        if sentiment == "Positive":
            text = rng.choice(pos_templates).format(product=prod)
            rating = int(rng.choice([4, 5], p=[0.3, 0.7]))
        elif sentiment == "Neutral":
            text = rng.choice(neu_templates).format(product=prod)
            rating = int(rng.choice([2, 3, 4], p=[0.2, 0.6, 0.2]))
        else:
            text = rng.choice(neg_templates).format(product=prod)
            rating = int(rng.choice([1, 2], p=[0.65, 0.35]))

        # Add slight organic variation to text
        extra_notes = [
            "",
            " Ordered via mobile.",
            " Packaging could be improved.",
            " Bought as a gift.",
            " Used it daily for two weeks.",
        ]
        text = text + rng.choice(extra_notes)

        random_days = int(rng.integers(0, 366))
        review_date = (start_date + timedelta(days=random_days)).date()

        rows.append({
            "review_id": f"REV-{10000 + i}",
            "date": review_date,
            "category": cat,
            "product": prod,
            "platform": platform,
            "region": region,
            "customer_tier": tier,
            "verified_purchase": "Verified" if verified else "Unverified",
            "rating": rating,
            "review_text": text,
            "actual_sentiment": sentiment,
            "word_count": len(text.split()),
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


# -----------------------------------------------------------------------------
# 2. Machine Learning Pipeline (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource
def train_sentiment_model(df: pd.DataFrame, model_name: str, max_features: int, ngram_max: int, test_size: float):
    X = df["review_text"]
    y = df["actual_sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    if model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1000, random_state=42)
    elif model_name == "Multinomial Naive Bayes":
        clf = MultinomialNB()
    else:
        clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, ngram_max), stop_words="english")),
        ("clf", clf),
    ])

    pipeline.fit(X_train, y_train)
    y_pred_test = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred_test)
    report = classification_report(y_test, y_pred_test, output_dict=True)
    labels = ["Negative", "Neutral", "Positive"]
    cm = confusion_matrix(y_test, y_pred_test, labels=labels)

    return pipeline, acc, report, cm, labels


# -----------------------------------------------------------------------------
# Initialize Data & Model Controls
# -----------------------------------------------------------------------------
raw_df = generate_sample_data(n_samples=1000)

st.sidebar.title("🎛️ Controls & Filters")

# ML Model Configuration in Sidebar Expander
with st.sidebar.expander("🤖 ML Model Hyperparameters", expanded=False):
    model_choice = st.selectbox(
        "Classifier Algorithm",
        ["Logistic Regression", "Multinomial Naive Bayes", "Random Forest"],
    )
    max_features = st.slider("TF-IDF Max Features", 200, 3000, 1000, step=100)
    ngram_max = st.radio("N-gram Range", [1, 2], format_func=lambda x: "Unigrams (1,1)" if x == 1 else "Unigrams + Bigrams (1,2)")
    test_size = st.slider("Test Split Ratio", 0.10, 0.40, 0.20, step=0.05)

# Train & Score Full Dataset
model, test_acc, class_report, conf_mat, class_labels = train_sentiment_model(
    raw_df, model_choice, max_features, ngram_max, test_size
)

df = raw_df.copy()
df["predicted_sentiment"] = model.predict(df["review_text"])
df["confidence"] = model.predict_proba(df["review_text"]).max(axis=1).round(4)

# -----------------------------------------------------------------------------
# 3. Maximum Sidebar Filters (11 Interactive Filters)
# -----------------------------------------------------------------------------
st.sidebar.markdown("### 🔍 Data Filters")

# Filter 1: Keyword Search
keyword = st.sidebar.text_input("1. Keyword Search (Review Text)", placeholder="e.g., durable, damaged, fast...")

# Filter 2: Date Range
min_date = df["date"].min().date()
max_date = df["date"].max().date()
date_range = st.sidebar.date_input(
    "2. Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# Filter 3: Predicted Sentiment
sel_sentiment = st.sidebar.multiselect(
    "3. Predicted Sentiment",
    options=["Positive", "Neutral", "Negative"],
    default=["Positive", "Neutral", "Negative"],
)

# Filter 4: Product Category
all_categories = sorted(df["category"].unique())
sel_categories = st.sidebar.multiselect(
    "4. Product Category",
    options=all_categories,
    default=all_categories,
)

# Filter 5: Product Name (Cascading based on selected categories)
avail_products = sorted(df[df["category"].isin(sel_categories)]["product"].unique())
sel_products = st.sidebar.multiselect(
    "5. Specific Product",
    options=avail_products,
    default=avail_products,
)

# Filter 6: Platform / Source
all_platforms = sorted(df["platform"].unique())
sel_platforms = st.sidebar.multiselect(
    "6. Review Platform",
    options=all_platforms,
    default=all_platforms,
)

# Filter 7: Region
all_regions = sorted(df["region"].unique())
sel_regions = st.sidebar.multiselect(
    "7. Customer Region",
    options=all_regions,
    default=all_regions,
)

# Filter 8: Customer Tier
all_tiers = ["Free", "Standard", "Premium", "VIP"]
sel_tiers = st.sidebar.multiselect(
    "8. Customer Tier",
    options=all_tiers,
    default=all_tiers,
)

# Filter 9: Verified Purchase Status
sel_verified = st.sidebar.radio(
    "9. Purchase Verification",
    options=["All", "Verified", "Unverified"],
    horizontal=True,
)

# Filter 10: Star Rating Range
rating_range = st.sidebar.slider("10. Star Rating Range", 1, 5, (1, 5))

# Filter 11: Model Confidence & Word Count
conf_range = st.sidebar.slider("11a. Prediction Confidence", 0.0, 1.0, (0.0, 1.0), step=0.05)
min_wc, max_wc = int(df["word_count"].min()), int(df["word_count"].max())
wc_range = st.sidebar.slider("11b. Review Word Count", min_wc, max_wc, (min_wc, max_wc))

# -----------------------------------------------------------------------------
# Apply All Filters
# -----------------------------------------------------------------------------
filtered_df = df.copy()

if keyword.strip():
    filtered_df = filtered_df[filtered_df["review_text"].str.contains(keyword.strip(), case=False, na=False)]

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered_df = filtered_df[(filtered_df["date"] >= start_d) & (filtered_df["date"] <= end_d)]

filtered_df = filtered_df[
    (filtered_df["predicted_sentiment"].isin(sel_sentiment))
    & (filtered_df["category"].isin(sel_categories))
    & (filtered_df["product"].isin(sel_products))
    & (filtered_df["platform"].isin(sel_platforms))
    & (filtered_df["region"].isin(sel_regions))
    & (filtered_df["customer_tier"].isin(sel_tiers))
    & (filtered_df["rating"].between(rating_range[0], rating_range[1]))
    & (filtered_df["confidence"].between(conf_range[0], conf_range[1]))
    & (filtered_df["word_count"].between(wc_range[0], wc_range[1]))
]

if sel_verified != "All":
    filtered_df = filtered_df[filtered_df["verified_purchase"] == sel_verified]

# -----------------------------------------------------------------------------
# Main Header & Navigation Tabs
# -----------------------------------------------------------------------------
st.title("📊 Sentiment Analysis ML Dashboard")
st.caption(f"Active Model: **{model_choice}** | Test Set Accuracy: **{test_acc:.2%}** | Showing **{len(filtered_df):,}** of **{len(df):,}** reviews")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Analytics Overview",
    "🧠 ML Model Evaluation",
    "🔮 Live Sentiment Predictor",
    "📄 Filtered Data Explorer",
])

COLOR_MAP = {"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}

# -----------------------------------------------------------------------------
# TAB 1: Analytics Overview
# -----------------------------------------------------------------------------
with tab1:
    if filtered_df.empty:
        st.warning("No reviews match your current filter selection. Try broadening the sidebar filters.")
    else:
        # KPI Metrics Row
        total = len(filtered_df)
        pos_pct = (filtered_df["predicted_sentiment"] == "Positive").mean() * 100
        neg_pct = (filtered_df["predicted_sentiment"] == "Negative").mean() * 100
        avg_rating = filtered_df["rating"].mean()
        avg_conf = filtered_df["confidence"].mean() * 100

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Filtered Reviews", f"{total:,}")
        k2.metric("Positive Share", f"{pos_pct:.1f}%")
        k3.metric("Negative Share", f"{neg_pct:.1f}%")
        k4.metric("Avg Star Rating", f"{avg_rating:.2f} / 5")
        k5.metric("Avg ML Confidence", f"{avg_conf:.1f}%")

        st.divider()

        # Row 1 Charts: Sentiment Distribution & Time Series
        c1, c2 = st.columns([1, 2])
        with c1:
            sent_counts = filtered_df["predicted_sentiment"].value_counts().reset_index()
            sent_counts.columns = ["Sentiment", "Count"]
            fig_pie = px.pie(
                sent_counts,
                names="Sentiment",
                values="Count",
                hole=0.45,
                color="Sentiment",
                color_discrete_map=COLOR_MAP,
                title="Sentiment Breakdown",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            trend_df = (
                filtered_df.set_index("date")
                .groupby([pd.Grouper(freq="ME"), "predicted_sentiment"])
                .size()
                .reset_index(name="Count")
            )
            fig_trend = px.line(
                trend_df,
                x="date",
                y="Count",
                color="predicted_sentiment",
                color_discrete_map=COLOR_MAP,
                markers=True,
                title="Monthly Sentiment Trend",
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        # Row 2 Charts: By Category & By Platform
        c3, c4 = st.columns(2)
        with c3:
            cat_df = filtered_df.groupby(["category", "predicted_sentiment"]).size().reset_index(name="Count")
            fig_cat = px.bar(
                cat_df,
                x="category",
                y="Count",
                color="predicted_sentiment",
                color_discrete_map=COLOR_MAP,
                barmode="group",
                title="Sentiment by Product Category",
            )
            st.plotly_chart(fig_cat, use_container_width=True)

        with c4:
            plat_df = filtered_df.groupby(["platform", "predicted_sentiment"]).size().reset_index(name="Count")
            fig_plat = px.bar(
                plat_df,
                x="platform",
                y="Count",
                color="predicted_sentiment",
                color_discrete_map=COLOR_MAP,
                barmode="stack",
                title="Sentiment by Platform",
            )
            st.plotly_chart(fig_plat, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 2: ML Model Evaluation
# -----------------------------------------------------------------------------
with tab2:
    st.subheader(f"Model Diagnostics: {model_choice}")

    m1, m2 = st.columns([1, 1])

    with m1:
        st.markdown("**Confusion Matrix (Holdout Test Set)**")
        fig_cm = px.imshow(
            conf_mat,
            x=class_labels,
            y=class_labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
        )
        fig_cm.update_layout(height=400)
        st.plotly_chart(fig_cm, use_container_width=True)

    with m2:
        st.markdown("**Classification Report**")
        report_df = pd.DataFrame(class_report).transpose().round(3)
        st.dataframe(report_df, use_container_width=True, height=300)

        st.info(
            "Adjust the **ML Model Hyperparameters** in the sidebar expander to compare "
            "Logistic Regression, Multinomial Naive Bayes, and Random Forest in real time."
        )

# -----------------------------------------------------------------------------
# TAB 3: Live Sentiment Predictor
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("🔮 Real-Time Sentiment Inference")
    user_text = st.text_area(
        "Enter a customer review to analyze:",
        value="The headphones sound incredible and arrived right on time. Easily worth the price!",
        height=120,
    )

    if st.button("Analyze Sentiment", type="primary"):
        if user_text.strip():
            pred = model.predict([user_text])[0]
            probs = model.predict_proba([user_text])[0]
            classes = model.classes_

            prob_df = pd.DataFrame({"Sentiment": classes, "Probability": probs}).sort_values(
                by="Probability", ascending=False
            )

            col_res, col_chart = st.columns([1, 2])
            with col_res:
                st.metric("Predicted Sentiment", pred)
                st.metric("Confidence Score", f"{probs.max():.2%}")
            with col_chart:
                fig_prob = px.bar(
                    prob_df,
                    x="Probability",
                    y="Sentiment",
                    orientation="h",
                    color="Sentiment",
                    color_discrete_map=COLOR_MAP,
                    range_x=[0, 1],
                    title="Class Probability Distribution",
                )
                st.plotly_chart(fig_prob, use_container_width=True)
        else:
            st.warning("Please enter some text before clicking Analyze.")

    st.divider()
    st.subheader("📂 Batch CSV Scoring")
    uploaded_file = st.file_uploader("Upload a CSV file containing a `review_text` column", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if "review_text" in batch_df.columns:
            batch_df["predicted_sentiment"] = model.predict(batch_df["review_text"].astype(str))
            batch_df["confidence"] = model.predict_proba(batch_df["review_text"].astype(str)).max(axis=1).round(4)
            st.success(f"Scored {len(batch_df):,} rows successfully.")
            st.dataframe(batch_df.head(50), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_reviews.csv",
                mime="text/csv",
            )
        else:
            st.error("Uploaded CSV must contain a column named `review_text`.")

# -----------------------------------------------------------------------------
# TAB 4: Filtered Data Explorer
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Filtered Dataset Preview")
    st.dataframe(
        filtered_df.sort_values(by="date", ascending=False),
        use_container_width=True,
        height=450,
    )
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=csv_bytes,
        file_name="filtered_sentiment_data.csv",
        mime="text/csv",
    )