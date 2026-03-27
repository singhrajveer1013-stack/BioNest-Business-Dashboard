import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Eco-Packaging B2B Intelligence App",
    page_icon="📦",
    layout="wide",
)

DATA_FILE = Path(__file__).with_name("biodegradable_packaging_b2b_cleaned_dataset_v2.csv")

RAW_REQUIRED_COLUMNS = [
    "business_type",
    "market_area",
    "years_operating",
    "employee_size",
    "annual_revenue_band",
    "primary_packaging_decision_maker",
    "supplier_change_approver",
    "people_involved_in_supplier_approval",
    "current_packaging_products_used",
    "primary_packaging_material_used",
    "monthly_packaging_spend_band",
    "packaging_order_frequency",
    "typical_order_volume_band",
    "primary_packaging_use_cases",
    "biodegradable_product_interest",
    "non_negotiable_packaging_features",
    "unacceptable_packaging_failures",
    "current_packaging_source",
    "current_supplier_pain_points",
    "maximum_acceptable_lead_time",
    "peak_demand_periods",
    "sustainability_importance",
    "switch_confidence_builders",
    "biggest_switching_barrier",
]

MULTI_COLS = [
    "current_packaging_products_used",
    "primary_packaging_use_cases",
    "biodegradable_product_interest",
    "non_negotiable_packaging_features",
    "unacceptable_packaging_failures",
    "current_supplier_pain_points",
    "peak_demand_periods",
    "switch_confidence_builders",
]

ORDINAL_MAPS = {
    "years_operating": {"Less than 1 year": 1, "1–3 years": 2, "3–5 years": 3, "5–10 years": 4, "More than 10 years": 5},
    "employee_size": {"1–10 employees": 1, "11–25 employees": 2, "26–50 employees": 3, "51–100 employees": 4, "More than 100 employees": 5},
    "annual_revenue_band": {"Less than ₹10 lakh": 1, "₹10–50 lakh": 2, "₹50 lakh–₹1 crore": 3, "₹1–5 crore": 4, "Above ₹5 crore": 5},
    "people_involved_in_supplier_approval": {"1": 1, "2": 2, "3": 3, "4–5": 4, "More than 5": 5},
    "monthly_packaging_spend_band": {"Less than ₹5,000": 1, "₹5,000–₹20,000": 2, "₹20,001–₹50,000": 3, "₹50,001–₹1,00,000": 4, "Above ₹1,00,000": 5},
    "packaging_order_frequency": {"Irregular / as needed": 1, "Once in 2–3 months": 2, "Monthly": 3, "Bi-weekly": 4, "Weekly": 5},
    "typical_order_volume_band": {"Less than 500 units": 1, "500–2,000 units": 2, "2,001–5,000 units": 3, "5,001–10,000 units": 4, "More than 10,000 units": 5},
    "maximum_acceptable_lead_time": {"1–2 days": 1, "3–5 days": 2, "6–7 days": 3, "1–2 weeks": 4, "More than 2 weeks": 5},
    "sustainability_importance": {"Not important at all": 1, "Slightly important": 2, "Moderately important": 3, "Important": 4, "Very important": 5},
    "market_area": {"Tier 3 / smaller town": 1, "Tier 2 city": 2, "Tier 1 city": 3, "Metro city": 4, "Operates across multiple cities": 5},
}

SPEND_MAP = {
    "Less than ₹5,000": (0, 5000, 2500),
    "₹5,000–₹20,000": (5000, 20000, 12500),
    "₹20,001–₹50,000": (20001, 50000, 35000),
    "₹50,001–₹1,00,000": (50001, 100000, 75000),
    "Above ₹1,00,000": (100001, 200000, 150000),
}

REVENUE_MAP = {
    "Less than ₹10 lakh": (0, 1000000, 500000),
    "₹10–50 lakh": (1000000, 5000000, 3000000),
    "₹50 lakh–₹1 crore": (5000000, 10000000, 7500000),
    "₹1–5 crore": (10000000, 50000000, 30000000),
    "Above ₹5 crore": (50000001, 100000000, 75000000),
}

CLASSIFIER_FEATURES = [
    "business_type",
    "market_area",
    "years_operating",
    "employee_size",
    "annual_revenue_band",
    "primary_packaging_decision_maker",
    "supplier_change_approver",
    "people_involved_in_supplier_approval",
    "primary_packaging_material_used",
    "monthly_packaging_spend_band",
    "packaging_order_frequency",
    "typical_order_volume_band",
    "current_packaging_source",
    "maximum_acceptable_lead_time",
    "sustainability_importance",
    "biggest_switching_barrier",
    "current_packaging_products_used_count",
    "primary_packaging_use_cases_count",
    "biodegradable_product_interest_count",
    "non_negotiable_packaging_features_count",
    "unacceptable_packaging_failures_count",
    "current_supplier_pain_points_count",
    "peak_demand_periods_count",
    "switch_confidence_builders_count",
    "annual_revenue_midpoint_inr",
    "monthly_packaging_spend_midpoint_inr",
]

REGRESSION_FEATURES = [
    "business_type",
    "market_area",
    "years_operating",
    "employee_size",
    "annual_revenue_band",
    "primary_packaging_decision_maker",
    "people_involved_in_supplier_approval",
    "primary_packaging_material_used",
    "packaging_order_frequency",
    "typical_order_volume_band",
    "maximum_acceptable_lead_time",
    "sustainability_importance",
    "current_packaging_products_used_count",
    "primary_packaging_use_cases_count",
    "biodegradable_product_interest_count",
    "non_negotiable_packaging_features_count",
    "current_supplier_pain_points_count",
    "switch_confidence_builders_count",
    "annual_revenue_midpoint_inr",
]

CLUSTER_FEATURES = [
    "annual_revenue_band_code",
    "employee_size_code",
    "market_area_code",
    "people_involved_in_supplier_approval_code",
    "monthly_packaging_spend_band_code",
    "packaging_order_frequency_code",
    "typical_order_volume_band_code",
    "maximum_acceptable_lead_time_code",
    "sustainability_importance_code",
    "current_packaging_products_used_count",
    "primary_packaging_use_cases_count",
    "biodegradable_product_interest_count",
    "non_negotiable_packaging_features_count",
    "current_supplier_pain_points_count",
    "switch_confidence_builders_count",
]


def count_items(x):
    if pd.isna(x) or str(x).strip() == "":
        return 0
    return len([i for i in str(x).split("|") if str(i).strip()])


def derive_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()

    if "response_id" not in df.columns:
        df["response_id"] = [f"NEW_{i+1:04d}" for i in range(len(df))]

    for col, mapper in ORDINAL_MAPS.items():
        code_col = f"{col}_code"
        if code_col not in df.columns and col in df.columns:
            df[code_col] = df[col].map(mapper)

    for col in MULTI_COLS:
        count_col = f"{col}_count"
        if count_col not in df.columns and col in df.columns:
            df[count_col] = df[col].apply(count_items)

    if "monthly_packaging_spend_midpoint_inr" not in df.columns and "monthly_packaging_spend_band" in df.columns:
        df["monthly_packaging_spend_min_inr"] = df["monthly_packaging_spend_band"].map(lambda x: SPEND_MAP.get(x, (np.nan, np.nan, np.nan))[0])
        df["monthly_packaging_spend_max_inr"] = df["monthly_packaging_spend_band"].map(lambda x: SPEND_MAP.get(x, (np.nan, np.nan, np.nan))[1])
        df["monthly_packaging_spend_midpoint_inr"] = df["monthly_packaging_spend_band"].map(lambda x: SPEND_MAP.get(x, (np.nan, np.nan, np.nan))[2])

    if "annual_revenue_midpoint_inr" not in df.columns and "annual_revenue_band" in df.columns:
        df["annual_revenue_min_inr"] = df["annual_revenue_band"].map(lambda x: REVENUE_MAP.get(x, (np.nan, np.nan, np.nan))[0])
        df["annual_revenue_max_inr"] = df["annual_revenue_band"].map(lambda x: REVENUE_MAP.get(x, (np.nan, np.nan, np.nan))[1])
        df["annual_revenue_midpoint_inr"] = df["annual_revenue_band"].map(lambda x: REVENUE_MAP.get(x, (np.nan, np.nan, np.nan))[2])

    for col in df.columns:
        if col.endswith("_code") or col.endswith("_count") or col.endswith("_inr"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    return derive_features(df)


def build_preprocessor(feature_list, df):
    categorical = [c for c in feature_list if df[c].dtype == object]
    numeric = [c for c in feature_list if c not in categorical]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
        ]
    )
    return preprocessor, categorical, numeric


@st.cache_resource
def train_assets():
    df = load_data()

    # Classification assets
    Xc = df[CLASSIFIER_FEATURES]
    yc = df["is_likely_adopter"]
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        Xc, yc, test_size=0.2, random_state=42, stratify=yc
    )
    preprocessor_c, cat_c, num_c = build_preprocessor(CLASSIFIER_FEATURES, Xc)

    rf_classifier = Pipeline([
        ("prep", preprocessor_c),
        ("model", RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")),
    ])
    rf_classifier.fit(Xc_train, yc_train)

    logit_classifier = Pipeline([
        ("prep", preprocessor_c),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    logit_classifier.fit(Xc_train, yc_train)

    yc_pred = rf_classifier.predict(Xc_test)
    yc_prob = rf_classifier.predict_proba(Xc_test)[:, 1]
    fpr, tpr, _ = roc_curve(yc_test, yc_prob)
    clf_metrics = {
        "accuracy": accuracy_score(yc_test, yc_pred),
        "precision": precision_score(yc_test, yc_pred, zero_division=0),
        "recall": recall_score(yc_test, yc_pred, zero_division=0),
        "f1": f1_score(yc_test, yc_pred, zero_division=0),
        "roc_auc": roc_auc_score(yc_test, yc_prob),
        "confusion_matrix": confusion_matrix(yc_test, yc_pred),
        "fpr": fpr,
        "tpr": tpr,
    }

    rf_prep = rf_classifier.named_steps["prep"]
    rf_model = rf_classifier.named_steps["model"]
    feature_names = rf_prep.get_feature_names_out()
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_model.feature_importances_,
    }).sort_values("importance", ascending=False)

    # Regression assets
    Xr = df[REGRESSION_FEATURES]
    yr = df["monthly_packaging_spend_midpoint_inr"]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=42)
    preprocessor_r, _, _ = build_preprocessor(REGRESSION_FEATURES, Xr)
    regressor = Pipeline([
        ("prep", preprocessor_r),
        ("model", RandomForestRegressor(n_estimators=250, random_state=42)),
    ])
    regressor.fit(Xr_train, yr_train)
    yr_pred = regressor.predict(Xr_test)
    reg_metrics = {
        "mae": mean_absolute_error(yr_test, yr_pred),
        "rmse": mean_squared_error(yr_test, yr_pred, squared=False),
        "r2": r2_score(yr_test, yr_pred),
    }
    reg_results = pd.DataFrame({"actual": yr_test, "predicted": yr_pred})

    # Clustering assets
    cluster_df = df[CLUSTER_FEATURES].fillna(0)
    scaler = StandardScaler()
    cluster_matrix = scaler.fit_transform(cluster_df)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(cluster_matrix)
    df_clustered = df.copy()
    df_clustered["cluster_id"] = cluster_labels

    cluster_profile = df_clustered.groupby("cluster_id").agg(
        avg_spend=("monthly_packaging_spend_midpoint_inr", "mean"),
        avg_sustainability=("sustainability_importance_code", "mean"),
        avg_adoption=("is_likely_adopter", "mean"),
        avg_volume=("typical_order_volume_band_code", "mean"),
        avg_frequency=("packaging_order_frequency_code", "mean"),
        count=("response_id", "count"),
    ).reset_index()

    cluster_names = {}
    ranked = cluster_profile.sort_values(["avg_adoption", "avg_spend"], ascending=[False, False])
    ordered_ids = ranked["cluster_id"].tolist()
    labels = [
        "Premium eco-conscious buyers",
        "High-volume operational buyers",
        "Price-sensitive trial buyers",
        "Low-intent nurture segment",
    ]
    for cid, label in zip(ordered_ids, labels):
        cluster_names[cid] = label
    df_clustered["cluster_name"] = df_clustered["cluster_id"].map(cluster_names)
    cluster_profile["cluster_name"] = cluster_profile["cluster_id"].map(cluster_names)

    # Association rules assets
    transactions = []
    assoc_cols = [
        "current_packaging_products_used",
        "primary_packaging_use_cases",
        "biodegradable_product_interest",
        "non_negotiable_packaging_features",
        "current_supplier_pain_points",
        "switch_confidence_builders",
    ]
    for _, row in df.iterrows():
        items = []
        items.append(f"business_type={row['business_type']}")
        items.append(f"barrier={row['biggest_switching_barrier']}")
        items.append(f"sustainability={row['sustainability_importance']}")
        for col in assoc_cols:
            items.extend([f"{col}={item.strip()}" for item in str(row[col]).split("|") if item.strip()])
        transactions.append(items)

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    trans_df = pd.DataFrame(te_array, columns=te.columns_)
    frequent_itemsets = apriori(trans_df, min_support=0.06, use_colnames=True)
    if not frequent_itemsets.empty:
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.35)
        rules = rules.sort_values(["lift", "confidence"], ascending=False)
        rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(25).copy()
        rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
        rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
    else:
        rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    return {
        "df": df,
        "df_clustered": df_clustered,
        "classifier": rf_classifier,
        "logit_classifier": logit_classifier,
        "clf_metrics": clf_metrics,
        "feature_importance": feature_importance,
        "regressor": regressor,
        "reg_metrics": reg_metrics,
        "reg_results": reg_results,
        "scaler": scaler,
        "kmeans": kmeans,
        "cluster_profile": cluster_profile,
        "cluster_names": cluster_names,
        "association_rules": rules,
    }


def format_inr(x):
    return f"₹{x:,.0f}"


def get_segment_recommendation(row):
    prob = row["adoption_probability"]
    spend = row["predicted_monthly_spend_inr"]
    cluster = row["predicted_cluster_name"]
    barrier = row["biggest_switching_barrier"]
    bt = row["business_type"]

    if prob >= 0.75 and spend >= 50000:
        priority = "Hot lead"
    elif prob >= 0.60:
        priority = "Warm lead"
    elif prob >= 0.40:
        priority = "Nurture lead"
    else:
        priority = "Low-priority lead"

    if bt in ["Cloud Kitchen", "Restaurant / Dine-in", "Café / Beverage Outlet"]:
        bundle = "Meal trays + food containers + cups/carry bags"
    elif bt == "E-commerce Seller / Brand":
        bundle = "Paper mailers + corrugated boxes + protective inserts"
    elif bt == "Caterer":
        bundle = "Plates + bowls + compartment trays"
    else:
        bundle = "Starter bundle based on current product interest"

    if barrier == "Higher price":
        pricing = "Offer trial discount and volume-based pricing"
        message = "Lead with cost-to-value story, not only sustainability"
    elif barrier in ["Concerns about quality / durability", "Lack of certifications / proof"]:
        pricing = "Maintain price, add samples and certification proof"
        message = "Lead with performance proof, lab testing, and reliability"
    elif barrier == "Existing supplier relationship":
        pricing = "Pilot order with low switching friction"
        message = "Lead with pilot run and replacement guarantee"
    else:
        pricing = "Bundled pricing across 2–3 products"
        message = "Lead with sustainability + operational fit"

    return pd.Series({
        "lead_priority": priority,
        "recommended_bundle": bundle,
        "recommended_pricing_strategy": pricing,
        "recommended_marketing_message": message,
        "recommended_sales_motion": f"{cluster}: targeted outreach with tailored sample kit",
    })


def score_new_customers(upload_df, assets):
    df_new = derive_features(upload_df)
    missing = [c for c in RAW_REQUIRED_COLUMNS if c not in df_new.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    Xc_new = df_new[CLASSIFIER_FEATURES]
    Xr_new = df_new[REGRESSION_FEATURES]
    Xk_new = df_new[CLUSTER_FEATURES].fillna(0)

    probs = assets["classifier"].predict_proba(Xc_new)[:, 1]
    preds = assets["classifier"].predict(Xc_new)
    spend_preds = assets["regressor"].predict(Xr_new)
    cluster_ids = assets["kmeans"].predict(assets["scaler"].transform(Xk_new))

    scored = df_new.copy()
    scored["adoption_probability"] = probs.round(4)
    scored["predicted_is_likely_adopter"] = preds.astype(int)
    scored["predicted_monthly_spend_inr"] = np.round(spend_preds, 0)
    scored["predicted_cluster_id"] = cluster_ids
    scored["predicted_cluster_name"] = scored["predicted_cluster_id"].map(assets["cluster_names"])
    scored = pd.concat([scored, scored.apply(get_segment_recommendation, axis=1)], axis=1)
    return scored


def make_download_button(df, filename, label):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label=label, data=csv, file_name=filename, mime="text/csv")


def page_overview(assets):
    df = assets["df_clustered"]
    st.subheader("Executive overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Respondents", f"{len(df):,}")
    c2.metric("Likely adopter rate", f"{df['is_likely_adopter'].mean()*100:.1f}%")
    c3.metric("Average monthly spend", format_inr(df['monthly_packaging_spend_midpoint_inr'].mean()))
    c4.metric("Average sustainability score", f"{df['sustainability_importance_code'].mean():.2f}/5")

    col1, col2 = st.columns(2)
    business_counts = df["business_type"].value_counts().reset_index()
    business_counts.columns = ["business_type", "count"]
    fig1 = px.bar(business_counts, x="business_type", y="count", title="Respondents by business type")
    col1.plotly_chart(fig1, use_container_width=True)

    adoption_by_type = df.groupby("business_type", as_index=False)["is_likely_adopter"].mean()
    adoption_by_type["is_likely_adopter"] *= 100
    fig2 = px.bar(adoption_by_type, x="business_type", y="is_likely_adopter", title="Likely adopter rate by business type")
    col2.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    spend_by_type = df.groupby("business_type", as_index=False)["monthly_packaging_spend_midpoint_inr"].mean()
    fig3 = px.bar(spend_by_type, x="business_type", y="monthly_packaging_spend_midpoint_inr", title="Average monthly spend by business type")
    col3.plotly_chart(fig3, use_container_width=True)

    pain_counts = (
        df["current_supplier_pain_points"].str.split("|").explode().value_counts().reset_index()
    )
    pain_counts.columns = ["pain_point", "count"]
    fig4 = px.bar(pain_counts.head(10), x="pain_point", y="count", title="Top pain points")
    col4.plotly_chart(fig4, use_container_width=True)


def page_descriptive(assets):
    df = assets["df"]
    st.subheader("Descriptive analysis")

    selected_types = st.multiselect(
        "Filter business types",
        options=sorted(df["business_type"].unique()),
        default=sorted(df["business_type"].unique()),
    )
    filtered = df[df["business_type"].isin(selected_types)].copy()

    col1, col2 = st.columns(2)
    fig1 = px.histogram(filtered, x="monthly_packaging_spend_band", color="business_type", barmode="group", title="Monthly packaging spend band")
    col1.plotly_chart(fig1, use_container_width=True)

    fig2 = px.histogram(filtered, x="sustainability_importance", color="business_type", barmode="group", title="Sustainability importance")
    col2.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    freq = filtered["packaging_order_frequency"].value_counts().reset_index()
    freq.columns = ["frequency", "count"]
    fig3 = px.pie(freq, names="frequency", values="count", title="Ordering frequency mix")
    col3.plotly_chart(fig3, use_container_width=True)

    product_interest = filtered["biodegradable_product_interest"].str.split("|").explode().value_counts().reset_index()
    product_interest.columns = ["product", "count"]
    fig4 = px.bar(product_interest.head(10), x="product", y="count", title="Top biodegradable product interest")
    col4.plotly_chart(fig4, use_container_width=True)

    st.dataframe(filtered.head(25), use_container_width=True)


def page_diagnostic(assets):
    df = assets["df"]
    st.subheader("Diagnostic analysis")

    col1, col2 = st.columns(2)
    adoption_barrier = df.groupby("biggest_switching_barrier", as_index=False)["is_likely_adopter"].mean()
    adoption_barrier["is_likely_adopter"] *= 100
    fig1 = px.bar(adoption_barrier, x="biggest_switching_barrier", y="is_likely_adopter", title="Adoption rate by switching barrier")
    col1.plotly_chart(fig1, use_container_width=True)

    adoption_sus = df.groupby("sustainability_importance", as_index=False)["is_likely_adopter"].mean()
    adoption_sus["is_likely_adopter"] *= 100
    fig2 = px.line(adoption_sus, x="sustainability_importance", y="is_likely_adopter", markers=True, title="Adoption rate by sustainability importance")
    col2.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    pivot = pd.pivot_table(
        df,
        index="business_type",
        columns="market_area",
        values="is_likely_adopter",
        aggfunc="mean",
    ).fillna(0)
    fig3 = px.imshow(pivot * 100, text_auto=True, aspect="auto", title="Adoption heatmap: business type vs market area")
    col3.plotly_chart(fig3, use_container_width=True)

    conf = df.groupby("switch_confidence_builders_count", as_index=False).agg(
        adoption_rate=("is_likely_adopter", "mean"),
        avg_spend=("monthly_packaging_spend_midpoint_inr", "mean"),
    )
    conf["adoption_rate"] *= 100
    fig4 = px.scatter(conf, x="switch_confidence_builders_count", y="adoption_rate", size="avg_spend", title="Confidence builders vs adoption")
    col4.plotly_chart(fig4, use_container_width=True)


def page_classification(assets):
    st.subheader("Predictive analysis — classification")
    metrics = assets["clf_metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    c2.metric("Precision", f"{metrics['precision']:.3f}")
    c3.metric("Recall", f"{metrics['recall']:.3f}")
    c4.metric("F1-score", f"{metrics['f1']:.3f}")
    c5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    col1, col2 = st.columns(2)
    cm = metrics["confusion_matrix"]
    cm_df = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"])
    fig_cm = px.imshow(cm_df, text_auto=True, title="Confusion matrix")
    col1.plotly_chart(fig_cm, use_container_width=True)

    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=metrics["fpr"], y=metrics["tpr"], mode="lines", name="ROC curve"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(dash="dash")))
    roc_fig.update_layout(title="ROC curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    col2.plotly_chart(roc_fig, use_container_width=True)

    fi = assets["feature_importance"].head(20).copy()
    fig_fi = px.bar(fi.sort_values("importance"), x="importance", y="feature", orientation="h", title="Top feature importance")
    st.plotly_chart(fig_fi, use_container_width=True)


def page_clustering(assets):
    st.subheader("Predictive analysis — clustering")
    df = assets["df_clustered"]
    profile = assets["cluster_profile"].copy()
    profile["adoption_rate_pct"] = profile["avg_adoption"] * 100

    fig = px.scatter(
        profile,
        x="avg_spend",
        y="adoption_rate_pct",
        size="count",
        color="cluster_name",
        hover_data=["avg_sustainability", "avg_volume", "avg_frequency"],
        title="Cluster map: spend vs adoption",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(profile[["cluster_name", "count", "avg_spend", "avg_sustainability", "adoption_rate_pct", "avg_volume", "avg_frequency"]], use_container_width=True)

    cluster_mix = df.groupby(["cluster_name", "business_type"]).size().reset_index(name="count")
    fig2 = px.bar(cluster_mix, x="cluster_name", y="count", color="business_type", title="Business type mix by cluster")
    st.plotly_chart(fig2, use_container_width=True)


def page_association(assets):
    st.subheader("Predictive analysis — association rules")
    rules = assets["association_rules"].copy()
    if rules.empty:
        st.warning("No association rules met the current confidence threshold.")
        return
    st.dataframe(rules, use_container_width=True)
    fig = px.scatter(rules, x="confidence", y="lift", size="support", hover_data=["antecedents", "consequents"], title="Association rules by confidence and lift")
    st.plotly_chart(fig, use_container_width=True)


def page_regression(assets):
    st.subheader("Predictive analysis — regression")
    metrics = assets["reg_metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['mae']:.0f}")
    c2.metric("RMSE", f"{metrics['rmse']:.0f}")
    c3.metric("R²", f"{metrics['r2']:.3f}")

    results = assets["reg_results"].copy()
    fig = px.scatter(results, x="actual", y="predicted", trendline="ols", title="Actual vs predicted monthly spend")
    st.plotly_chart(fig, use_container_width=True)


def page_prescriptive(assets):
    st.subheader("Prescriptive analysis")
    df = assets["df_clustered"].copy()
    Xc = df[CLASSIFIER_FEATURES]
    Xr = df[REGRESSION_FEATURES]
    df["adoption_probability"] = assets["classifier"].predict_proba(Xc)[:, 1]
    df["predicted_monthly_spend_inr"] = assets["regressor"].predict(Xr)
    df["predicted_cluster_name"] = df["cluster_name"]

    recs = pd.concat([df, df.apply(get_segment_recommendation, axis=1)], axis=1)
    view = recs[[
        "response_id", "business_type", "market_area", "adoption_probability",
        "predicted_monthly_spend_inr", "predicted_cluster_name", "lead_priority",
        "recommended_bundle", "recommended_pricing_strategy",
        "recommended_marketing_message"
    ]].sort_values(["adoption_probability", "predicted_monthly_spend_inr"], ascending=False)

    st.dataframe(view.head(50), use_container_width=True)
    fig = px.scatter(view, x="adoption_probability", y="predicted_monthly_spend_inr", color="lead_priority", hover_data=["business_type", "predicted_cluster_name"], title="Lead prioritization matrix")
    st.plotly_chart(fig, use_container_width=True)
    make_download_button(view, "lead_prioritization_output.csv", "Download prescriptive output")


def page_upload_scoring(assets):
    st.subheader("Future customer upload and scoring")
    st.markdown("Upload a CSV of new would-be customers using the same raw survey columns. The app will predict adoption, assign a customer cluster, estimate spend, and recommend a strategy.")
    uploaded = st.file_uploader("Upload new customer CSV", type=["csv"])

    sample_df = load_data()[RAW_REQUIRED_COLUMNS].head(10).copy()
    make_download_button(sample_df, "sample_new_customer_template.csv", "Download sample upload template")

    if uploaded is not None:
        try:
            upload_df = pd.read_csv(uploaded)
            scored = score_new_customers(upload_df, assets)
            st.success(f"Scored {len(scored):,} new customers.")
            st.dataframe(scored.head(50), use_container_width=True)
            make_download_button(scored, "scored_new_customers.csv", "Download scored customers")
        except Exception as e:
            st.error(str(e))


def page_methodology():
    st.subheader("Methodology")
    st.markdown(
        """
        **Descriptive analysis** explains the current customer mix, spend, usage patterns, and sustainability attitudes.  
        **Diagnostic analysis** explores why adoption differs across segments using barriers, pain points, and operating needs.  
        **Classification** predicts whether a business is likely to adopt biodegradable packaging.  
        **Clustering** groups businesses into usable go-to-market personas.  
        **Association rules** identify product, usage, and preference combinations using support, confidence, and lift.  
        **Regression** estimates monthly packaging spend so sales can prioritize high-value opportunities.  
        **Prescriptive analysis** converts model outputs into bundles, pricing guidance, and outreach recommendations.
        """
    )


def main():
    st.title("📦 Eco-Packaging B2B Intelligence App")
    st.caption("A founder-focused decision platform for biodegradable packaging in India")

    assets = train_assets()

    page = st.sidebar.radio(
        "Navigate",
        [
            "Executive Overview",
            "Descriptive Analysis",
            "Diagnostic Analysis",
            "Classification",
            "Clustering",
            "Association Rules",
            "Regression",
            "Prescriptive Strategy",
            "Upload & Score New Customers",
            "Methodology",
        ],
    )

    if page == "Executive Overview":
        page_overview(assets)
    elif page == "Descriptive Analysis":
        page_descriptive(assets)
    elif page == "Diagnostic Analysis":
        page_diagnostic(assets)
    elif page == "Classification":
        page_classification(assets)
    elif page == "Clustering":
        page_clustering(assets)
    elif page == "Association Rules":
        page_association(assets)
    elif page == "Regression":
        page_regression(assets)
    elif page == "Prescriptive Strategy":
        page_prescriptive(assets)
    elif page == "Upload & Score New Customers":
        page_upload_scoring(assets)
    else:
        page_methodology()


if __name__ == "__main__":
    main()
