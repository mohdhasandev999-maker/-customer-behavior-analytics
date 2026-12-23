
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Intelligence | Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "dataset",
    "cleaned_customer_behavior.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "customer_subscription_model.pkl"
)

# =========================================================
# 3. PROFESSIONAL BLUE THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102A56, #174B83);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #123B70;
    margin-bottom: 0px;
}

.sub-title {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 20px;
}

.section-title {
    color: #123B70;
    font-size: 22px;
    font-weight: 700;
    margin-top: 10px;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E1EAF5;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 3px 12px rgba(20, 60, 110, 0.06);
}

[data-testid="stMetricLabel"] {
    color: #64748B;
}

[data-testid="stMetricValue"] {
    color: #164E8A;
    font-weight: 800;
}

.stButton button,
.stFormSubmitButton button {
    background-color: #1769AA;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #0F4C81;
    color: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E1EAF5;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:

    df = load_data()

    if os.path.exists(MODEL_PATH):
        model_package = load_model()
        subscription_model = model_package["model"]
        feature_columns = model_package["feature_columns"]
        model_available = True
    else:
        model_available = False
        subscription_model = None
        feature_columns = []

except Exception as e:

    st.error(f"Application loading error: {e}")
    st.stop()


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("## 📊 CUSTOMER IQ")

    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard Overview",
            "Customer Analytics",
            "Subscription Analysis",
            "Customer Segmentation",
            "Prediction Center",
            "Data Explorer"
        ]
    )

    st.divider()

    st.markdown("### 🔎 DATA FILTERS")

    age_min = int(df["Age"].min())
    age_max = int(df["Age"].max())

    age_range = st.slider(
        "Customer Age",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max)
    )

    gender_options = sorted(
        df["Gender"].dropna().unique().tolist()
    )

    selected_gender = st.multiselect(
        "Gender",
        gender_options,
        default=gender_options
    )

    category_options = sorted(
        df["Category"].dropna().unique().tolist()
    )

    selected_categories = st.multiselect(
        "Product Category",
        category_options,
        default=category_options
    )

    season_options = sorted(
        df["Season"].dropna().unique().tolist()
    )

    selected_seasons = st.multiselect(
        "Season",
        season_options,
        default=season_options
    )

    subscription_options = sorted(
        df["Subscription Status"].dropna().unique().tolist()
    )

    selected_subscription = st.multiselect(
        "Subscription Status",
        subscription_options,
        default=subscription_options
    )

    st.divider()

    st.caption("Customer Behavior Analytics")
    st.caption("Machine Learning Dashboard")

# =========================================================
# 6. APPLY FILTERS
# =========================================================

filtered_df = df[
    (df["Age"] >= age_range[0]) &
    (df["Age"] <= age_range[1]) &
    (df["Gender"].isin(selected_gender)) &
    (df["Category"].isin(selected_categories)) &
    (df["Season"].isin(selected_seasons)) &
    (df["Subscription Status"].isin(selected_subscription))
].copy()


# =========================================================
# 7. DASHBOARD HEADER
# =========================================================

st.markdown(
    '<div class="main-title">Customer Behavior Analytics</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Customer Intelligence • Predictive Analytics • Segmentation'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 8. REUSABLE KPI FUNCTION
# =========================================================

def show_kpis(data):

    total_customers = len(data)

    avg_purchase = (
        data["Purchase Amount (USD)"].mean()
        if total_customers else 0
    )

    avg_rating = (
        data["Review Rating"].mean()
        if total_customers else 0
    )

    subscription_rate = (
        data["Subscription Status"].eq("Yes").mean() * 100
        if total_customers else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Average Purchase",
        f"${avg_purchase:.2f}"
    )

    col3.metric(
        "Average Rating",
        f"{avg_rating:.2f}/5"
    )

    col4.metric(
        "Subscription Rate",
        f"{subscription_rate:.1f}%"
    )


# =========================================================
# 9. CHART HELPER
# =========================================================

BLUE = "#1769AA"
DARK_BLUE = "#123B70"


def style_chart(ax, title, xlabel=None, ylabel=None):

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
        color=DARK_BLUE,
        pad=14
    )

    if xlabel:
        ax.set_xlabel(xlabel)

    if ylabel:
        ax.set_ylabel(ylabel)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.2)


# =========================================================
# 10. DASHBOARD OVERVIEW
# =========================================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="section-title">📈 Executive Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "A high-level view of customer shopping activity "
        "and subscription behavior."
    )

    show_kpis(filtered_df)

    st.divider()

    if filtered_df.empty:

        st.warning("No customers match the selected filters.")

    else:

        col1, col2 = st.columns(2)

        # Age distribution

        with col1:

            st.subheader("Customer Age Distribution")

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.histplot(
                filtered_df["Age"],
                bins=15,
                kde=True,
                color=BLUE,
                ax=ax
            )

            style_chart(
                ax,
                "Age Distribution",
                "Age",
                "Customers"
            )

            st.pyplot(fig)
            plt.close(fig)

        # Purchase distribution

        with col2:

            st.subheader("Purchase Amount Distribution")

            fig, ax = plt.subplots(figsize=(7, 4))

            sns.histplot(
                filtered_df["Purchase Amount (USD)"],
                bins=15,
                kde=True,
                color="#2596BE",
                ax=ax
            )

            style_chart(
                ax,
                "Purchase Amount",
                "Purchase Amount (USD)",
                "Customers"
            )

            st.pyplot(fig)
            plt.close(fig)

        col1, col2 = st.columns(2)

        # Category analysis

        with col1:

            st.subheader("Popular Product Categories")

            category_counts = (
                filtered_df["Category"].value_counts()
            )

            fig, ax = plt.subplots(figsize=(7, 4))

            category_counts.plot(
                kind="bar",
                color=BLUE,
                ax=ax
            )

            style_chart(
                ax,
                "Category Distribution",
                "Category",
                "Customers"
            )

            plt.xticks(rotation=25)

            st.pyplot(fig)
            plt.close(fig)

        # Subscription distribution

        with col2:

            st.subheader("Subscription Distribution")

            subscription_counts = (
                filtered_df["Subscription Status"].value_counts()
            )

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.pie(
                subscription_counts.values,
                labels=subscription_counts.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=["#1769AA", "#38A3D1"]
            )

            ax.set_title(
                "Subscription Status",
                color=DARK_BLUE,
                fontweight="bold"
            )

            st.pyplot(fig)
            plt.close(fig)

        st.divider()

        st.subheader("Recent Customer Records")

        st.dataframe(
            filtered_df.head(10),
            use_container_width=True
        )


# =========================================================
# 11. CUSTOMER ANALYTICS
# =========================================================

elif page == "Customer Analytics":

    st.markdown(
        '<div class="section-title">👥 Customer Analytics</div>',
        unsafe_allow_html=True
    )

    show_kpis(filtered_df)

    if filtered_df.empty:

        st.warning("No customers match the selected filters.")

    else:

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Shopping Frequency")

            frequency_data = (
                filtered_df["Frequency of Purchases"].value_counts()
            )

            fig, ax = plt.subplots(figsize=(7, 4))

            frequency_data.plot(
                kind="bar",
                color=BLUE,
                ax=ax
            )

            style_chart(
                ax,
                "Purchase Frequency",
                "Frequency",
                "Customers"
            )

            plt.xticks(rotation=30)

            st.pyplot(fig)
            plt.close(fig)

        with col2:

            st.subheader("Average Purchase by Season")

            seasonal_data = (
                filtered_df.groupby("Season")[
                    "Purchase Amount (USD)"
                ].mean()
            )

            fig, ax = plt.subplots(figsize=(7, 4))

            seasonal_data.plot(
                kind="bar",
                color="#2596BE",
                ax=ax
            )

            style_chart(
                ax,
                "Seasonal Spending",
                "Season",
                "Average Purchase"
            )

            plt.xticks(rotation=0)

            st.pyplot(fig)
            plt.close(fig)

        st.divider()

        st.subheader("Average Spending by Gender")

        gender_spending = (
            filtered_df.groupby("Gender")[
                "Purchase Amount (USD)"
            ].mean()
        )

        fig, ax = plt.subplots(figsize=(8, 4))

        gender_spending.plot(
            kind="bar",
            color=BLUE,
            ax=ax
        )

        style_chart(
            ax,
            "Gender Spending Comparison",
            "Gender",
            "Average Purchase"
        )

        plt.xticks(rotation=0)

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Customer Behavior Data")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )


# =========================================================
# 12. SUBSCRIPTION ANALYSIS
# =========================================================

elif page == "Subscription Analysis":

    st.markdown(
        '<div class="section-title">📊 Subscription Analysis</div>',
        unsafe_allow_html=True
    )

    if filtered_df.empty:

        st.warning("No customers match the selected filters.")

    else:

        subscribed = filtered_df[
            filtered_df["Subscription Status"] == "Yes"
        ]

        not_subscribed = filtered_df[
            filtered_df["Subscription Status"] == "No"
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Subscribed Customers",
            f"{len(subscribed):,}"
        )

        col2.metric(
            "Non-Subscribers",
            f"{len(not_subscribed):,}"
        )

        col3.metric(
            "Subscription Rate",
            f"{len(subscribed) / len(filtered_df) * 100:.1f}%"
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Subscription by Gender")

            gender_data = pd.crosstab(
                filtered_df["Gender"],
                filtered_df["Subscription Status"]
            )

            fig, ax = plt.subplots(figsize=(7, 4))

            gender_data.plot(
                kind="bar",
                color=["#1769AA", "#38A3D1"],
                ax=ax
            )

            style_chart(
                ax,
                "Subscription by Gender",
                "Gender",
                "Customers"
            )

            plt.xticks(rotation=0)

            st.pyplot(fig)
            plt.close(fig)

        with col2:

            st.subheader("Average Purchase by Subscription")

            purchase_data = filtered_df.groupby(
                "Subscription Status"
            )["Purchase Amount (USD)"].mean()

            fig, ax = plt.subplots(figsize=(7, 4))

            purchase_data.plot(
                kind="bar",
                color=BLUE,
                ax=ax
            )

            style_chart(
                ax,
                "Average Purchase",
                "Subscription Status",
                "Purchase Amount"
            )

            plt.xticks(rotation=0)

            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Subscription by Product Category")

        category_subscription = pd.crosstab(
            filtered_df["Category"],
            filtered_df["Subscription Status"]
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        category_subscription.plot(
            kind="bar",
            color=["#1769AA", "#38A3D1"],
            ax=ax
        )

        style_chart(
            ax,
            "Subscription Across Categories",
            "Category",
            "Customers"
        )

        plt.xticks(rotation=25)

        st.pyplot(fig)
        plt.close(fig)


# =========================================================
# 13. CUSTOMER SEGMENTATION
# =========================================================

elif page == "Customer Segmentation":

    st.markdown(
        '<div class="section-title">🎯 Customer Segmentation</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Reference summary of the two customer groups identified "
        "during the notebook's K-Means analysis."
    )

    if filtered_df.empty:

        st.warning("No customers match the selected filters.")

    else:

        segment_counts = (
            filtered_df["Subscription Status"].value_counts()
        )

        non_subscribers = int(segment_counts.get("No", 0))
        subscribers = int(segment_counts.get("Yes", 0))

        col1, col2 = st.columns(2)

        col1.metric(
            "Non-Subscriber Group",
            f"{non_subscribers:,}"
        )

        col2.metric(
            "Subscriber Group",
            f"{subscribers:,}"
        )

        st.divider()

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.pie(
            [non_subscribers, subscribers],
            labels=[
                "Non-Subscribers",
                "Subscribers"
            ],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#1769AA", "#38A3D1"]
        )

        ax.set_title(
            "Customer Group Distribution",
            color=DARK_BLUE,
            fontweight="bold"
        )

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Segment Behavior Comparison")

        segment_summary = filtered_df.groupby(
            "Subscription Status"
        ).agg(
            Customer_Count=("Age", "count"),
            Average_Age=("Age", "mean"),
            Average_Purchase=("Purchase Amount (USD)", "mean"),
            Average_Rating=("Review Rating", "mean"),
            Average_Previous_Purchases=("Previous Purchases", "mean")
        ).round(2)

        st.dataframe(
            segment_summary,
            use_container_width=True
        )

        st.info(
            "Important: These groups are a dashboard summary based "
            "on subscription status. They are not newly calculated "
            "K-Means cluster assignments. Refer to the notebook "
            "for the original clustering results."
        )


# =========================================================
# 14. PREDICTION CENTER
# =========================================================

elif page == "Prediction Center":

    st.markdown(
        '<div class="section-title">🤖 Customer Prediction Center</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter customer shopping information to estimate "
        "recorded subscription status using the trained Random Forest model."
    )

    if not model_available:

        st.error("Random Forest model file not found.")

    else:

        st.success(
            f"Random Forest model ready | "
            f"{len(feature_columns)} model features"
        )

        st.warning(
            "Experimental model: discount and promotional features "
            "are strongly associated with the recorded subscription "
            "target. This output is not a forecast of future subscription."
        )

        # -------------------------------------------------
        # PREDICTION FORM
        # -------------------------------------------------

        with st.form("professional_prediction_form"):

            st.subheader("Customer Profile")

            col1, col2 = st.columns(2)

            with col1:

                age = st.number_input(
                    "Customer Age",
                    min_value=18,
                    max_value=70,
                    value=30
                )

                gender = st.selectbox(
                    "Gender",
                    sorted(df["Gender"].dropna().unique())
                )

                item = st.selectbox(
                    "Item Purchased",
                    sorted(df["Item Purchased"].dropna().unique())
                )

                category = st.selectbox(
                    "Product Category",
                    sorted(df["Category"].dropna().unique())
                )

                purchase_amount = st.number_input(
                    "Purchase Amount (USD)",
                    min_value=20,
                    max_value=100,
                    value=60
                )

                location = st.selectbox(
                    "Location",
                    sorted(df["Location"].dropna().unique())
                )

                size = st.selectbox(
                    "Size",
                    sorted(df["Size"].dropna().unique())
                )

                color = st.selectbox(
                    "Color",
                    sorted(df["Color"].dropna().unique())
                )

            with col2:

                season = st.selectbox(
                    "Season",
                    sorted(df["Season"].dropna().unique())
                )

                rating = st.slider(
                    "Review Rating",
                    min_value=2.5,
                    max_value=5.0,
                    value=4.0,
                    step=0.1
                )

                previous_purchases = st.number_input(
                    "Previous Purchases",
                    min_value=1,
                    max_value=50,
                    value=20
                )

                discount = st.selectbox(
                    "Discount Applied",
                    ["Yes", "No"]
                )

                promo = st.selectbox(
                    "Promo Code Used",
                    ["Yes", "No"]
                )

                payment_method = st.selectbox(
                    "Payment Method",
                    sorted(df["Payment Method"].dropna().unique())
                )

                preferred_payment = st.selectbox(
                    "Preferred Payment Method",
                    sorted(df["Preferred Payment Method"].dropna().unique())
                )

                shipping = st.selectbox(
                    "Shipping Type",
                    sorted(df["Shipping Type"].dropna().unique())
                )

                frequency = st.selectbox(
                    "Frequency of Purchases",
                    sorted(df["Frequency of Purchases"].dropna().unique())
                )

            predict_button = st.form_submit_button(
                "🚀 Generate Prediction",
                use_container_width=True
            )

        # -------------------------------------------------
        # PREDICTION PROCESSING
        # -------------------------------------------------

        if predict_button:

            try:

                # Original input features
                input_df = pd.DataFrame([{
                    "Age": age,
                    "Gender": gender,
                    "Item Purchased": item,
                    "Category": category,
                    "Purchase Amount (USD)": purchase_amount,
                    "Location": location,
                    "Size": size,
                    "Color": color,
                    "Season": season,
                    "Review Rating": rating,
                    "Subscription Status": "No",
                    "Payment Method": payment_method,
                    "Shipping Type": shipping,
                    "Discount Applied": discount,
                    "Promo Code Used": promo,
                    "Previous Purchases": previous_purchases,
                    "Preferred Payment Method": preferred_payment,
                    "Frequency of Purchases": frequency
                }])

                # -----------------------------------------
                # FEATURE ENGINEERING
                # -----------------------------------------

                prediction_df = input_df.copy()

                prediction_df["Age Group"] = pd.cut(
                    prediction_df["Age"],
                    bins=[17, 25, 35, 45, 55, 70],
                    labels=[
                        "18-25",
                        "26-35",
                        "36-45",
                        "46-55",
                        "56-70"
                    ]
                )

                prediction_df["Purchase History"] = pd.cut(
                    prediction_df["Previous Purchases"],
                    bins=[0, 10, 25, 50],
                    labels=["Low", "Medium", "High"]
                )

                prediction_df["Discount User"] = (
                    prediction_df["Discount Applied"].map({
                        "Yes": 1,
                        "No": 0
                    })
                )

                prediction_df["Promo User"] = (
                    prediction_df["Promo Code Used"].map({
                        "Yes": 1,
                        "No": 0
                    })
                )

                # Reproduce spending groups from the
                # original dataset quantile boundaries.

                _, spending_bins = pd.qcut(
                    df["Purchase Amount (USD)"],
                    q=3,
                    retbins=True,
                    duplicates="drop"
                )

                if len(spending_bins) != 4:
                    raise ValueError(
                        "Could not reproduce the three spending groups. "
                        "Check the original notebook's qcut settings."
                    )

                prediction_df["Spending Group"] = pd.cut(
                    prediction_df["Purchase Amount (USD)"],
                    bins=spending_bins,
                    labels=[
                        "Low Spending",
                        "Medium Spending",
                        "High Spending"
                    ],
                    include_lowest=True
                )

                # Remove target column.
                # Is Subscriber was not included in model training.

                prediction_df.drop(
                    columns=["Subscription Status"],
                    errors="ignore",
                    inplace=True
                )

                # -----------------------------------------
                # ONE-HOT ENCODING
                # -----------------------------------------

                encoded_input = pd.get_dummies(
                    prediction_df
                )

                # Align with original training columns.

                encoded_input = encoded_input.reindex(
                    columns=feature_columns,
                    fill_value=0
                )

                # Verify model input shape.

                if encoded_input.shape[1] != len(feature_columns):
                    raise ValueError(
                        "Input feature count does not match "
                        "the saved model."
                    )

                # -----------------------------------------
                # MODEL PREDICTION
                # -----------------------------------------

                prediction = subscription_model.predict(
                    encoded_input
                )[0]

                predicted_status = (
                    "Subscribed"
                    if prediction == 1
                    else "Not Subscribed"
                )

                # -----------------------------------------
                # PROBABILITY
                # -----------------------------------------

                if not hasattr(
                    subscription_model,
                    "predict_proba"
                ):
                    raise ValueError(
                        "The saved model does not support "
                        "probability predictions."
                    )

                probabilities = subscription_model.predict_proba(
                    encoded_input
                )[0]

                model_classes = list(
                    subscription_model.classes_
                )

                if 1 not in model_classes:
                    raise ValueError(
                        "Subscription class 1 was not found "
                        "in the saved model."
                    )

                subscription_probability = float(
                    probabilities[model_classes.index(1)]
                )

                # -----------------------------------------
                # DISPLAY RESULTS
                # -----------------------------------------

                st.divider()

                st.subheader("📊 Prediction Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Estimated Subscription Status",
                    predicted_status
                )

                col2.metric(
                    "Estimated Subscription Probability",
                    f"{subscription_probability * 100:.2f}%"
                )

                st.write("Subscription Probability")

                st.progress(
                    subscription_probability
                )

                if prediction == 1:

                    st.success(
                        "Model classification: Subscribed"
                    )

                else:

                    st.info(
                        "Model classification: Not Subscribed"
                    )

                st.caption(
                    "This is an experimental model estimate, "
                    "not a guarantee of customer behavior or "
                    "a prediction of future subscription."
                )

                # Show input details

                with st.expander("View Submitted Customer Information"):

                    st.dataframe(
                        input_df.drop(
                            columns=["Subscription Status"]
                        ),
                        use_container_width=True
                    )

            except Exception as prediction_error:

                st.error(
                    f"Prediction Error: {prediction_error}"
                )


# =========================================================
# 15. DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    st.markdown(
        '<div class="section-title">📁 Customer Data Explorer</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore and download customer records using "
        "the selected sidebar filters."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Filtered Customers",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Dataset Columns",
        len(filtered_df.columns)
    )

    col3.metric(
        "Missing Values",
        int(filtered_df.isnull().sum().sum())
    )

    st.divider()

    st.subheader("Customer Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=450
    )

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered Customer Data",
        data=csv_data,
        file_name="filtered_customer_behavior.csv",
        mime="text/csv",
        use_container_width=True
    )


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B; padding:10px;">
        <b>Customer Behavior Analytics & Predictive Segmentation System</b>
        <br>
        Developed using Python, Pandas, Scikit-learn and Streamlit
        <br>
        Experimental analytics dashboard
    </div>
    """,
    unsafe_allow_html=True
)
