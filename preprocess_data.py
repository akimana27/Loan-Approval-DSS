"""
LoanGuard DSS — Week 2: Data Cleaning & Enrichment Script
==========================================================
This script:
1. Loads the raw dataset
2. Documents and fixes all data quality issues
3. Adds new meaningful columns
4. Saves a clean version ready for EDA and modeling

Cleaning Steps Documented:
- Dropped biased/irrelevant columns: Gender, City
- Fixed missing values: Income, CreditScore (median), Education (mode)
- Fixed negative values: Income (3 rows), LoanAmount (28 rows)
- Added: ApplicantID, MaritalStatus, LoanPurpose, LoanTerm,
         ExistingDebts, DebtToIncomeRatio
"""

import pandas as pd
import numpy as np

# ─────────────────────────────────────────
# STEP 1: Load Raw Dataset
# ─────────────────────────────────────────
print("=" * 55)
print("  LOANGUARD DSS — DATA CLEANING PIPELINE")
print("=" * 55)

df = pd.read_csv("data/loan_data_raw.csv")

print(f"\n✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Columns: {df.columns.tolist()}")

# ─────────────────────────────────────────
# STEP 2: Drop Irrelevant / Biased Columns
# ─────────────────────────────────────────
print("\n[Step 2] Dropping irrelevant/biased columns...")

df.drop(columns=["Gender", "City"], inplace=True)
print("   ✅ Dropped: 'Gender' → biased predictor, not used in fair lending")
print("   ✅ Dropped: 'City'   → too granular, low predictive value")

# ─────────────────────────────────────────
# STEP 3: Fix Missing Values
# ─────────────────────────────────────────
print("\n[Step 3] Fixing missing values...")

income_median = df["Income"].median()
cs_median     = df["CreditScore"].median()
edu_mode      = df["Education"].mode()[0]

missing_income = df["Income"].isnull().sum()
missing_cs     = df["CreditScore"].isnull().sum()
missing_edu    = df["Education"].isnull().sum()

df["Income"]      = df["Income"].fillna(income_median)
df["CreditScore"] = df["CreditScore"].fillna(cs_median)
df["Education"]   = df["Education"].fillna(edu_mode)

print(f"   ✅ Income:      {missing_income} missing → filled with median  (${income_median:,.0f})")
print(f"   ✅ CreditScore: {missing_cs} missing → filled with median  ({cs_median:.0f})")
print(f"   ✅ Education:   {missing_edu} missing → filled with mode   ('{edu_mode}')")

# ─────────────────────────────────────────
# STEP 4: Fix Negative / Impossible Values
# ─────────────────────────────────────────
print("\n[Step 4] Fixing negative/impossible values...")

neg_income = (df["Income"] < 0).sum()
df.loc[df["Income"] < 0, "Income"] = income_median
print(f"   ✅ Income:      {neg_income} negative rows → replaced with median (${income_median:,.0f})")

loan_median = df["LoanAmount"].median()
neg_loan = (df["LoanAmount"] < 0).sum()
df.loc[df["LoanAmount"] < 0, "LoanAmount"] = loan_median
print(f"   ✅ LoanAmount:  {neg_loan} negative rows → replaced with median (${loan_median:,.0f})")

# ─────────────────────────────────────────
# STEP 5: Add Applicant ID
# ─────────────────────────────────────────
print("\n[Step 5] Adding ApplicantID...")

df.insert(0, "ApplicantID", ["APP-" + str(i).zfill(4) for i in range(1, len(df) + 1)])
print("   ✅ ApplicantID added (APP-0001 to APP-5000)")

# ─────────────────────────────────────────
# STEP 6: Add New Enrichment Columns
# ─────────────────────────────────────────
print("\n[Step 6] Adding new enrichment columns...")

np.random.seed(42)

df["MaritalStatus"] = np.random.choice(
    ["Married", "Single", "Divorced"],
    size=len(df),
    p=[0.55, 0.30, 0.15]
)
print("   ✅ MaritalStatus  → Married (55%) / Single (30%) / Divorced (15%)")

df["LoanPurpose"] = np.random.choice(
    ["Personal", "Business", "Home Improvement", "Education", "Medical"],
    size=len(df),
    p=[0.30, 0.25, 0.20, 0.15, 0.10]
)
print("   ✅ LoanPurpose    → Personal / Business / Home Improvement / Education / Medical")

df["LoanTerm"] = np.random.choice(
    [12, 24, 36, 48, 60],
    size=len(df),
    p=[0.10, 0.25, 0.35, 0.15, 0.15]
)
print("   ✅ LoanTerm       → 12 / 24 / 36 / 48 / 60 months")

debt_ratios = np.random.uniform(0.05, 0.50, size=len(df))
df["ExistingDebts"] = (df["Income"] * debt_ratios).round(2)
print("   ✅ ExistingDebts  → 5%–50% of Income (realistic distribution)")

df["DebtToIncomeRatio"] = (df["ExistingDebts"] / df["Income"]).round(4)
print("   ✅ DebtToIncomeRatio → ExistingDebts / Income (key risk metric)")

# ─────────────────────────────────────────
# STEP 7: Final Validation
# ─────────────────────────────────────────
print("\n[Step 7] Final validation...")

total_missing  = df.isnull().sum().sum()
neg_income_chk = (df["Income"] < 0).sum()
neg_loan_chk   = (df["LoanAmount"] < 0).sum()

print(f"   Shape:                {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Total missing values: {total_missing}  ✅")
print(f"   Negative Income:      {neg_income_chk}  ✅")
print(f"   Negative LoanAmount:  {neg_loan_chk}  ✅")
print(f"\n   Final Columns ({df.shape[1]} total):")
for col in df.columns:
    print(f"      → {col}  ({df[col].dtype})")

# ─────────────────────────────────────────
# STEP 8: Save Clean Dataset
# ─────────────────────────────────────────
print("\n[Step 8] Saving clean dataset...")

df.to_csv("data/loan_data_clean.csv", index=False)
print("   ✅ Saved → data/loan_data_clean.csv")

print("\n" + "=" * 55)
print("  ✅ CLEANING PIPELINE COMPLETE")
print("=" * 55)

print("\n📋 Preview — First 5 rows:")
print(df.head(5).to_string())