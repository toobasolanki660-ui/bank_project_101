import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Page Configuration
st.set_page_config(
    page_title="Bank Customers Analytics Dashboard",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Bank Customers Data Analysis Dashboard")
st.markdown(
    "Interactive analytics dashboard for exploring customer demographics, account balances, "
    "loan distributions, credit scores, account opening trends, and key insights."
)


# 1. Load & Clean Dataset
@st.cache_data
def load_and_clean_data(file_source):
    raw_df = pd.read_csv(file_source)
    df = raw_df.copy()

    # Clean categorical text columns
    df["city_clean"] = df["city"].astype(str).str.strip().str.title()
    df.loc[df["city"].isna() | (df["city_clean"].isin(["", "Nan", "None"])), "city_clean"] = np.nan

    df["gender_clean"] = df["gender"].astype(str).str.strip().str.title()
    df.loc[df["gender"].isna() | (df["gender_clean"].isin(["", "Nan", "None"])), "gender_clean"] = np.nan

    df["account_type_clean"] = df["account_type"].astype(str).str.strip().str.title()
    df.loc[df["account_type"].isna(), "account_type_clean"] = np.nan

    df["status_clean"] = df["status"].astype(str).str.strip().str.title()
    df.loc[df["status"].isna(), "status_clean"] = np.nan

    df["loan_type_clean"] = df["loan_type"].astype(str).str.strip().str.title()
    df.loc[df["loan_type"].isna() | (df["loan_type_clean"].isin(["", "Nan", "None"])), "loan_type_clean"] = "No Loan / Missing"

    # Clean numeric columns (remove 'Rs.', 'PKR', commas, spaces, etc.)
    num_cols = [
        "age",
        "monthly_income",
        "account_balance",
        "credit_score",
        "loan_amount",
        "num_transactions",
    ]
    for col in num_cols:
        df[f"{col}_clean"] = pd.to_numeric(
            df[col].astype(str).str.replace(r"[^0-9.-]", "", regex=True),
            errors="coerce",
        )

    # Filter realistic ages (18 to 100) for clean age analysis
    df["age_valid"] = df["age_clean"].where((df["age_clean"] >= 18) & (df["age_clean"] <= 100))

    # Parse account opening dates
    df["open_date"] = pd.to_datetime(df["account_open_date"], errors="coerce")
    df["open_year"] = df["open_date"].dt.year
    df["open_month"] = df["open_date"].dt.month_name()

    return raw_df, df


# Sidebar: File Upload & Interactive Filters
st.sidebar.header("📂 Data & Filter Controls")

uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:
    raw_df, df = load_and_clean_data(uploaded_file)
else:
    try:
        raw_df, df = load_and_clean_data("messy_bank_customers (1).csv")
    except FileNotFoundError:
        st.warning("Please upload your CSV file using the sidebar uploader to begin.")
        st.stop()

# City Option Selector (Quick Single City / All Cities + Custom Multi-City Selection)
st.sidebar.subheader("🏙️ City Selection Option")
available_cities = sorted(df["city_clean"].dropna().unique().tolist())

city_mode = st.sidebar.radio(
    "Choose City Filter Mode",
    options=["All Cities", "Single City", "Custom Multiple Cities"],
    index=0
)

if city_mode == "All Cities":
    selected_cities = available_cities
elif city_mode == "Single City":
    chosen_city = st.sidebar.selectbox("Select a City", options=available_cities)
    selected_cities = [chosen_city]
else:
    selected_cities = st.sidebar.multiselect(
        "Select One or More Cities",
        options=available_cities,
        default=available_cities[:3] if len(available_cities) >= 3 else available_cities
    )

if not selected_cities:
    st.error("Please select at least one city to display charts and insights.")
    st.stop()

# Optional Account Type & Status Filters
st.sidebar.subheader("⚙️ Additional Filters")
available_acc_types = sorted(df["account_type_clean"].dropna().unique().tolist())
selected_acc_types = st.sidebar.multiselect(
    "Select Account Type",
    options=available_acc_types,
    default=available_acc_types
)

available_statuses = sorted(df["status_clean"].dropna().unique().tolist())
selected_statuses = st.sidebar.multiselect(
    "Select Account Status",
    options=available_statuses,
    default=available_statuses
)

option_remove_dups = st.sidebar.checkbox("Exclude Duplicate Customer IDs", value=False)

# Apply Filters
filtered_df = df[df["city_clean"].isin(selected_cities)].copy()

if selected_acc_types:
    filtered_df = filtered_df[filtered_df["account_type_clean"].isin(selected_acc_types)]

if selected_statuses:
    filtered_df = filtered_df[filtered_df["status_clean"].isin(selected_statuses)]

if option_remove_dups:
    filtered_df = filtered_df.drop_duplicates(subset=["customer_id"])

# Active Selection Banner
city_label = ", ".join(selected_cities) if len(selected_cities) <= 4 else f"All Cities ({len(selected_cities)})"
st.info(f"**City Filter Mode:** {city_mode}  |  **Selected City/Cities:** {city_label}  |  **Filtered Records:** {len(filtered_df):,} rows")

# 2. Executive KPI Metrics
st.subheader("📊 Executive Summary Metrics")
k1, k2, k3, k4, k5 = st.columns(5)

avg_bal = filtered_df["account_balance_clean"].mean()
avg_inc = filtered_df["monthly_income_clean"].mean()
avg_age = filtered_df["age_valid"].mean()
avg_cred = filtered_df["credit_score_clean"].mean()

k1.metric("Total Records", f"{len(filtered_df):,}")
k2.metric("Average Balance", f"PKR {avg_bal:,.0f}" if pd.notna(avg_bal) else "N/A")
k3.metric("Average Monthly Income", f"PKR {avg_inc:,.0f}" if pd.notna(avg_inc) else "N/A")
k4.metric("Average Age (18-100)", f"{avg_age:.1f} yrs" if pd.notna(avg_age) else "N/A")
k5.metric("Average Credit Score", f"{avg_cred:.1f}" if pd.notna(avg_cred) else "N/A")

# 3. Key Insights Section (Dynamic by Selected Cities & Filters)
st.subheader("💡 Key Insights")

top_city_series = filtered_df["city_clean"].value_counts()
top_city_name = top_city_series.idxmax() if not top_city_series.empty else "N/A"
top_city_cnt = int(top_city_series.max()) if not top_city_series.empty else 0

bal_by_acc = filtered_df.groupby("account_type_clean")["account_balance_clean"].mean().dropna().sort_values(ascending=False)
top_acc_type = bal_by_acc.index[0] if not bal_by_acc.empty else "N/A"
top_acc_val = bal_by_acc.iloc[0] if not bal_by_acc.empty else 0.0

loan_counts = filtered_df[filtered_df["loan_type_clean"] != "No Loan / Missing"]["loan_type_clean"].value_counts()
top_loan = f"{loan_counts.idxmax()} ({int(loan_counts.max()):,})" if not loan_counts.empty else "N/A"

corr_val = filtered_df["monthly_income_clean"].corr(filtered_df["account_balance_clean"])
corr_str = f"{corr_val:.2f}" if pd.notna(corr_val) else "N/A"

year_counts = filtered_df["open_year"].dropna().value_counts()
month_counts = filtered_df["open_month"].dropna().value_counts()
peak_year = int(year_counts.idxmax()) if not year_counts.empty else "N/A"
peak_month = month_counts.idxmax() if not month_counts.empty else "N/A"

active_cnt = int((filtered_df["status_clean"] == "Active").sum())
active_pct = (active_cnt / len(filtered_df) * 100) if len(filtered_df) > 0 else 0.0

i_col1, i_col2, i_col3 = st.columns(3)
with i_col1:
    st.markdown(f"""
    - **Leading City in Selection:** **{top_city_name}** accounts for **{top_city_cnt:,}** records in the current selection.
    - **Account Status Health:** **{active_cnt:,}** accounts (**{active_pct:.1f}%**) are marked as **Active**.
    """)
with i_col2:
    st.markdown(f"""
    - **Highest Balance Account Type:** **{top_acc_type}** leads with an average balance of **PKR {top_acc_val:,.2f}**.
    - **Most Popular Loan Category:** **{top_loan}** is the most frequent loan type among filtered records.
    """)
with i_col3:
    st.markdown(f"""
    - **Income vs. Balance Correlation:** The correlation coefficient is **{corr_str}**, showing how monthly income relates to balance.
    - **Peak Account Opening Period:** New accounts peaked in **{peak_year}** and seasonally in **{peak_month}**.
    """)

with st.expander("🧹 Data Cleaning & Quality Notes"):
    st.markdown(f"""
    - **Duplicate Customer IDs (in filtered view):** **{int(filtered_df["customer_id"].duplicated().sum()):,}**
    - **Standardization Applied:** Trimmed extra whitespace and normalized casing for cities, account types, loan types, and account statuses.
    - **Currency & Numeric Parsing:** Stripped currency labels (`Rs.`, `PKR`), commas, and non-numeric symbols before converting values to numbers.
    - **Age & Date Validation:** Filtered realistic customer ages (`18–100`) for age charts/averages and safely parsed account opening dates into years and months.
    """)

st.divider()
sns.set_theme(style="whitegrid")

# 4. Visualizations with Chart-Specific Key Insights
st.subheader("📈 Visual Analytics & Chart Insights")

# Row 1: Age Distribution & City Breakdown
r1_c1, r1_c2 = st.columns(2)
with r1_c1:
    st.markdown("#### 1. Age Distribution (Ages 18–100)")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    age_series = filtered_df["age_valid"].dropna()
    if not age_series.empty:
        sns.histplot(age_series, bins=20, kde=True, color="#2b8cbe", ax=ax)
        ax.set_xlabel("Customer Age (Years)")
        ax.set_ylabel("Number of Customers")
        st.caption(
            f"**Key Insight:** Valid customer ages span from **{age_series.min():.0f}** to **{age_series.max():.0f}** years, "
            f"with a mean of **{age_series.mean():.1f}** and median of **{age_series.median():.1f}**."
        )
    else:
        ax.text(0.5, 0.5, "No valid age data for selection", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No valid age values (18–100) are available for the selected filters.")
    ax.set_title("Age Distribution", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with r1_c2:
    st.markdown("#### 2. Customer Count by Selected Cities")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    city_counts = filtered_df["city_clean"].dropna().value_counts()
    if not city_counts.empty:
        sns.barplot(
            x=city_counts.index,
            y=city_counts.values,
            hue=city_counts.index,
            palette="viridis",
            legend=False,
            ax=ax
        )
        ax.set_xlabel("City")
        ax.set_ylabel("Customer Count")
        ax.tick_params(axis="x", rotation=30)
        st.caption(
            f"**Key Insight:** **{city_counts.index[0]}** has the highest customer volume (**{int(city_counts.iloc[0]):,}**), "
            f"across **{len(city_counts)}** selected city/cities."
        )
    else:
        ax.text(0.5, 0.5, "No city data available", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No city records match the current filter selection.")
    ax.set_title("Customers per Selected City", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Row 2: Average Balance by Account Type & Loan Type Distribution
r2_c1, r2_c2 = st.columns(2)
with r2_c1:
    st.markdown("#### 3. Average Balance by Account Type")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    acc_bal = (
        filtered_df.groupby("account_type_clean")["account_balance_clean"]
        .mean()
        .dropna()
        .sort_values(ascending=False)
    )
    if not acc_bal.empty:
        sns.barplot(
            x=acc_bal.index,
            y=acc_bal.values,
            hue=acc_bal.index,
            palette="Set2",
            legend=False,
            ax=ax
        )
        ax.set_xlabel("Account Type")
        ax.set_ylabel("Average Balance (PKR)")
        st.caption(
            f"**Key Insight:** **{acc_bal.index[0]}** accounts hold the highest average balance at "
            f"**PKR {acc_bal.iloc[0]:,.0f}**, compared to **{acc_bal.index[-1]}** at **PKR {acc_bal.iloc[-1]:,.0f}**."
        )
    else:
        ax.text(0.5, 0.5, "No balance data available", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No account balance values available for the current selection.")
    ax.set_title("Average Account Balance by Type", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with r2_c2:
    st.markdown("#### 4. Loan Type Distribution")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    loan_dist = filtered_df["loan_type_clean"].value_counts()
    if not loan_dist.empty:
        sns.barplot(
            x=loan_dist.index,
            y=loan_dist.values,
            hue=loan_dist.index,
            palette="coolwarm",
            legend=False,
            ax=ax
        )
        ax.set_xlabel("Loan Type")
        ax.set_ylabel("Number of Customers")
        ax.tick_params(axis="x", rotation=25)
        st.caption(
            f"**Key Insight:** The largest category is **{loan_dist.index[0]}** with **{int(loan_dist.iloc[0]):,}** records."
        )
    else:
        ax.text(0.5, 0.5, "No loan data available", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No loan records available for the current selection.")
    ax.set_title("Loan Type Distribution", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Row 3: Monthly Income vs Balance & Credit Score by Status
r3_c1, r3_c2 = st.columns(2)
with r3_c1:
    st.markdown("#### 5. Monthly Income vs. Account Balance")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    scatter_df = filtered_df.dropna(subset=["monthly_income_clean", "account_balance_clean"])
    if not scatter_df.empty:
        sns.scatterplot(
            data=scatter_df,
            x="monthly_income_clean",
            y="account_balance_clean",
            hue="status_clean",
            alpha=0.65,
            ax=ax
        )
        ax.set_xlabel("Monthly Income (PKR)")
        ax.set_ylabel("Account Balance (PKR)")
        c_val = scatter_df["monthly_income_clean"].corr(scatter_df["account_balance_clean"])
        st.caption(
            f"**Key Insight:** Linear correlation between monthly income and account balance is **{c_val:.2f}**, "
            f"indicating {'a positive association' if pd.notna(c_val) and c_val > 0.2 else 'weak or near-zero linear correlation'}."
        )
    else:
        ax.text(0.5, 0.5, "Insufficient income/balance data", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** Insufficient monthly income and balance pairs to plot.")
    ax.set_title("Monthly Income vs. Account Balance", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with r3_c2:
    st.markdown("#### 6. Credit Score by Account Status")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    box_df = filtered_df.dropna(subset=["credit_score_clean", "status_clean"])
    if not box_df.empty:
        sns.boxplot(
            data=box_df,
            x="status_clean",
            y="credit_score_clean",
            hue="status_clean",
            palette="pastel",
            legend=False,
            ax=ax
        )
        ax.set_xlabel("Account Status")
        ax.set_ylabel("Credit Score")
        status_means = box_df.groupby("status_clean")["credit_score_clean"].mean().round(1).to_dict()
        st.caption(f"**Key Insight:** Mean credit scores by status: {status_means}.")
    else:
        ax.text(0.5, 0.5, "No credit score data available", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No credit score data available for the current selection.")
    ax.set_title("Credit Score Distribution by Status", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Row 4: Yearly & Monthly New Accounts Opened
r4_c1, r4_c2 = st.columns(2)
with r4_c1:
    st.markdown("#### 7. Yearly New Accounts Opened")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    yr_series = filtered_df["open_year"].dropna().value_counts().sort_index()
    if not yr_series.empty:
        sns.lineplot(x=yr_series.index.astype(int), y=yr_series.values, marker="o", linewidth=2.5, color="teal", ax=ax)
        ax.set_xticks(yr_series.index.astype(int))
        ax.set_xlabel("Opening Year")
        ax.set_ylabel("New Accounts")
        best_yr = int(yr_series.idxmax())
        best_yr_cnt = int(yr_series.max())
        st.caption(f"**Key Insight:** Account openings peaked in **{best_yr}** with **{best_yr_cnt:,}** new accounts.")
    else:
        ax.text(0.5, 0.5, "No valid opening year data", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No valid opening year records available.")
    ax.set_title("Yearly New Accounts Opened", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with r4_c2:
    st.markdown("#### 8. Monthly New Accounts Opened")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]
    m_counts = filtered_df["open_month"].dropna().value_counts().reindex(month_order).fillna(0)
    if m_counts.sum() > 0:
        sns.barplot(
            x=m_counts.index,
            y=m_counts.values,
            hue=m_counts.index,
            palette="viridis",
            legend=False,
            ax=ax
        )
        ax.set_xlabel("Month")
        ax.set_ylabel("New Accounts")
        ax.tick_params(axis="x", rotation=45)
        best_m = m_counts.idxmax()
        best_m_cnt = int(m_counts.max())
        st.caption(f"**Key Insight:** **{best_m}** recorded the highest monthly account openings (**{best_m_cnt:,}**).")
    else:
        ax.text(0.5, 0.5, "No valid opening month data", ha="center", va="center")
        ax.axis("off")
        st.caption("**Key Insight:** No valid opening month records available.")
    ax.set_title("Monthly New Accounts Opened", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Row 5: Correlation Heatmap
st.markdown("#### 9. Correlation Heatmap of Numeric Features")
fig, ax = plt.subplots(figsize=(8.5, 5))
heatmap_df = filtered_df[[
    "age_valid",
    "monthly_income_clean",
    "account_balance_clean",
    "credit_score_clean",
    "loan_amount_clean",
    "num_transactions_clean",
]].copy()
heatmap_df.columns = [
    "Age",
    "Monthly Income",
    "Account Balance",
    "Credit Score",
    "Loan Amount",
    "Transactions",
]
corr_matrix = heatmap_df.corr()
sns.heatmap(corr_matrix, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5, vmin=-1, vmax=1, ax=ax)
ax.set_title("Numeric Feature Correlation Matrix", fontweight="bold")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption(
    "**Key Insight:** Values near **+1.00** indicate strong positive correlation, near **-1.00** strong negative correlation, "
    "and near **0.00** little to no linear relationship among numeric features."
)

# 5. Detailed City Breakdown Table & Filtered Data Preview
st.divider()
st.subheader("🏙️ City-Level Summary Table")
city_summary = (
    filtered_df.groupby("city_clean", dropna=True)
    .agg(
        Customers=("customer_id", "count"),
        Avg_Age=("age_valid", "mean"),
        Avg_Income_PKR=("monthly_income_clean", "mean"),
        Avg_Balance_PKR=("account_balance_clean", "mean"),
        Avg_Credit_Score=("credit_score_clean", "mean"),
    )
    .sort_values(by="Customers", ascending=False)
)
st.dataframe(
    city_summary.style.format({
        "Customers": "{:,.0f}",
        "Avg_Age": "{:.1f}",
        "Avg_Income_PKR": "{:,.0f}",
        "Avg_Balance_PKR": "{:,.0f}",
        "Avg_Credit_Score": "{:.1f}",
    }),
    use_container_width=True
)

st.subheader("📄 Filtered Records Preview & Download")
display_cols = [
    "customer_id", "name", "age_valid", "gender_clean", "city_clean",
    "account_type_clean", "account_open_date", "monthly_income_clean",
    "account_balance_clean", "credit_score_clean", "loan_type_clean",
    "loan_amount_clean", "num_transactions_clean", "status_clean"
]
st.dataframe(filtered_df[display_cols].head(100), use_container_width=True)

csv_export = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Filtered Data (CSV)",
    data=csv_export,
    file_name="filtered_bank_customers.csv",
    mime="text/csv"
)
