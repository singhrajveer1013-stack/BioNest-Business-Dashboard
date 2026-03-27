# Eco-Packaging B2B Intelligence App

A Streamlit app for descriptive, diagnostic, predictive, and prescriptive analysis of a biodegradable packaging B2B dataset.

## What the app includes
- Executive overview and KPI summaries
- Descriptive and diagnostic analysis
- Classification model with accuracy, precision, recall, F1-score, ROC curve, and feature importance
- K-Means clustering for customer personas
- Association rule mining with support, confidence, and lift
- Regression model for monthly packaging spend prediction
- Prescriptive lead prioritization and strategy recommendations
- CSV upload flow to score future would-be customers

## Files
- `app.py` - main Streamlit application
- `requirements.txt` - deployment dependencies
- `biodegradable_packaging_b2b_cleaned_dataset_v2.csv` - base dataset
- `sample_new_customer_template.csv` - template for future uploads

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud deployment
1. Upload these files to a GitHub repository root.
2. In Streamlit Community Cloud, connect the repo.
3. Set `app.py` as the main file.
4. Deploy.

## Input format for future uploads
The uploaded CSV should contain these raw columns:
- business_type
- market_area
- years_operating
- employee_size
- annual_revenue_band
- primary_packaging_decision_maker
- supplier_change_approver
- people_involved_in_supplier_approval
- current_packaging_products_used
- primary_packaging_material_used
- monthly_packaging_spend_band
- packaging_order_frequency
- typical_order_volume_band
- primary_packaging_use_cases
- biodegradable_product_interest
- non_negotiable_packaging_features
- unacceptable_packaging_failures
- current_packaging_source
- current_supplier_pain_points
- maximum_acceptable_lead_time
- peak_demand_periods
- sustainability_importance
- switch_confidence_builders
- biggest_switching_barrier

Multi-select answers should use `|` between items.
